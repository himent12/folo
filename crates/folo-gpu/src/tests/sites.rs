//! Candidate-first detection kernels: conv at listed sites vs dense conv (f32, f16, tensor cores),
//! class pass / field lists / decode vs `vision::detect_candidates`, and WARP barrier regression.

use super::coop::coop_ctx;
use super::{
    Rng, conv_desc, draw, empty, f16_dtypes, f16_round, gpu, shuffle, sq, tensor, upload_tensor, zeros,
};
use crate::kernels::conv::{self, Conv2dDesc, ConvInput};
use crate::kernels::detect_sites::{self, DecodeIouLevel, DecodeLevel, SiteLists};
use crate::kernels::vision;
use crate::{DType, GpuContext as Ctx, GpuTensor as T, UnaryOp};

type Rec7 = Vec<[u32; 7]>;

fn upload_u32(ctx: &Ctx, v: &[u32]) -> T {
    tensor(ctx, &v.iter().map(|&u| f32::from_bits(u)).collect::<Vec<_>>(), &[v.len().max(1)])
}
fn bits(t: &T, dt: DType) -> Vec<u32> {
    match dt {
        DType::F32 => t.to_vec().unwrap().into_iter().map(f32::to_bits).collect(),
        DType::F16 => t.to_f16_vec().unwrap().into_iter().map(|h| u32::from(h.to_bits())).collect(),
    }
}
fn dlevel<'a>(
    raw: &'a T,
    sites: &'a T,
    recs: &'a T,
    (cap, w, stride, start): (usize, usize, f32, usize),
) -> DecodeLevel<'a> {
    DecodeLevel { raw: raw.raw(), sites: sites.raw(), recs: recs.raw(), cap, w, stride, start }
}
fn sorted_records(v: &[u32], n: usize) -> Rec7 {
    let mut r: Rec7 = v[..7 * n].as_chunks::<7>().0.to_vec();
    r.sort_unstable();
    r
}
fn cat_levels(parts: &[Vec<f32>], levels: &[(usize, usize, f32)], b: usize, rows: usize) -> Vec<f32> {
    let mut v = Vec::new();
    for (img, r) in (0..b).flat_map(|i| (0..rows).map(move |r| (i, r))) {
        for (l, p) in parts.iter().enumerate() {
            let hw = levels[l].0 * levels[l].1;
            v.extend_from_slice(&p[(img * rows + r) * hw..(img * rows + r + 1) * hw]);
        }
    }
    v
}
fn rnd_dt(rng: &mut Rng, n: usize, lo: f32, hi: f32, dt: DType) -> Vec<f32> {
    let v = rng.vec(n, lo, hi);
    if dt == DType::F16 { f16_round(&v) } else { v }
}
fn rows_to_cls(rows: &[&[f32]]) -> Vec<f32> {
    let (a, nc) = (rows.len(), rows[0].len());
    let mut cls = vec![0f32; nc * a];
    for (p, row) in rows.iter().enumerate() {
        row.iter().enumerate().for_each(|(c, &v)| cls[c * a + p] = v);
    }
    cls
}

fn check_sites_with(ctx: &Ctx, d: &Conv2dDesc, (cap, scatter, seed): (usize, bool, u64), counts: &[usize]) {
    let (mut rng, (kh, kw), (oh, ow)) = (Rng::new(seed), d.win.kernel, d.output().unwrap());
    let up = |rng: &mut Rng, n, s| upload_tensor(ctx, &draw(rng, n, s, d.dtype), d.dtype);
    let (gx, gw, gb, hw) = (
        up(&mut rng, d.n * d.c_in * d.h * d.w, 1.0),
        up(&mut rng, d.c_out * d.c_in * kh * kw, 0.3),
        up(&mut rng, d.c_out, 0.5),
        oh * ow,
    );
    let dense_t = empty(ctx, d.n * d.c_out * hw, d.dtype);
    conv::conv2d(ctx, d, gx.raw(), gw.raw(), Some(gb.raw()), dense_t.raw()).unwrap();
    let dense = bits(&dense_t, d.dtype);

    let pixels: Vec<Vec<u32>> = (0..d.n)
        .map(|i| {
            let mut all: Vec<u32> = (0..hw as u32).collect();
            shuffle(&mut all, &mut rng);
            all.truncate(counts[i % counts.len()].min(hw));
            all
        })
        .collect();
    let srows: Vec<u32> = pixels
        .iter()
        .flat_map(|p| {
            std::iter::once(p.len() as u32)
                .chain(p.iter().copied().take(cap))
                .chain(std::iter::repeat_n(u32::MAX, cap - p.len().min(cap)))
        })
        .collect();
    let (sites, y) = (upload_u32(ctx, &srows), empty(ctx, d.n * d.c_out * cap, d.dtype));
    let at = ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w };
    conv::conv2d_sites(ctx, d, (gx.raw(), at), gw.raw(), Some(gb.raw()), sites.raw(), cap, y.raw()).unwrap();
    let got = bits(&y, d.dtype);
    let got_map = scatter.then(|| {
        let map = zeros(ctx, d.n * d.c_out * hw, d.dtype);
        detect_sites::scatter_sites(ctx, y.raw(), sites.raw(), map.raw(), (d.n, d.c_out, cap, hw), d.dtype)
            .unwrap();
        bits(&map, d.dtype)
    });
    for (img, p) in pixels.iter().enumerate() {
        for (s, &px) in p.iter().take(cap).enumerate() {
            for oc in 0..d.c_out {
                let (di, want) =
                    ((img * d.c_out + oc) * hw + px as usize, dense[(img * d.c_out + oc) * hw + px as usize]);
                assert!(
                    got[(img * d.c_out + oc) * cap + s] == want
                        && got_map.as_ref().is_none_or(|m| m[di] == want)
                );
            }
        }
    }
}

fn shapes(dt: DType) -> [Conv2dDesc; 6] {
    let k3 = sq(3, 1, 1);
    [
        (2, 64, 20, 20, 64, 1, k3),
        (4, 64, 20, 20, 64, 1, k3),
        (1, 64, 80, 80, 64, 1, k3),
        (3, 32, 13, 11, 48, 1, k3),
        (2, 8, 10, 11, 16, 1, sq(3, 2, 1)),
        (2, 64, 9, 7, 64, 1, sq(1, 1, 0)),
    ]
    .map(|c| conv_desc(c, UnaryOp::Silu, dt))
}

fn check_sites(ctx: &Ctx, d: &Conv2dDesc, seed: u64) {
    let (oh, ow) = d.output().unwrap();
    let cap = 37.min(oh * ow);
    check_sites_with(ctx, d, (cap, false, seed), &[cap / 2, cap, cap + 5, 0]);
}

#[test]
fn conv_sites_are_the_dense_values() {
    let ctx = gpu!();
    shapes(DType::F32).iter().enumerate().for_each(|(i, d)| check_sites(&ctx, d, 10 + i as u64));
    if ctx.caps().shader_f16 && !ctx.tensor_cores() {
        shapes(DType::F16).iter().enumerate().for_each(|(i, d)| check_sites(&ctx, d, 20 + i as u64));
    }
}

#[test]
fn conv_sites_on_tensor_cores_and_off() {
    let Some((ctx, _g)) = coop_ctx() else { return };
    for on in [true, false] {
        ctx.set_tensor_cores(on);
        shapes(DType::F16)
            .iter()
            .filter(|d| !on || d.win.kernel != (1, 1))
            .enumerate()
            .for_each(|(i, d)| check_sites(&ctx, d, 30 + i as u64));
        assert_eq!(ctx.tensor_cores(), on, "{}", ctx.tensor_cores_status());
    }
    ctx.set_tensor_cores(true);
}

fn detect_dense(
    ctx: &Ctx,
    (gb, gc, gi): (&T, &T, Option<&T>),
    lv: &[(usize, usize, f32)],
    (b, nc, rm, conf, alpha, dt): (usize, usize, usize, f32, f32, DType),
) -> Vec<Rec7> {
    let a: usize = lv.iter().map(|l| l.0 * l.1).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in lv {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    let (out, ganc) = (empty(ctx, b * (1 + 7 * a), DType::F32), upload_tensor(ctx, &anc, DType::F32));
    if let Some(iou) = gi {
        vision::detect_candidates_with_iou(
            ctx,
            gb.raw(),
            gc.raw(),
            Some(iou.raw()),
            ganc.raw(),
            out.raw(),
            b,
            a,
            nc,
            rm,
            conf,
            alpha,
            dt,
        )
        .unwrap();
    } else {
        vision::detect_candidates(ctx, gb.raw(), gc.raw(), ganc.raw(), out.raw(), b, a, nc, rm, conf, dt)
            .unwrap();
    }
    let dense = bits(&out, DType::F32);
    (0..b)
        .map(|i| {
            let row = &dense[i * (1 + 7 * a)..(i + 1) * (1 + 7 * a)];
            sorted_records(&row[1..], row[0] as usize)
        })
        .collect()
}

fn run_class(ctx: &Ctx, gc: &T, sl: &SiteLists, conf: f32, dt: DType) -> (T, T, T) {
    let e = |n| empty(ctx, n, DType::F32);
    let (s, r, f, m) =
        (e(sl.b * (sl.cap + 1)), e(sl.b * 2 * sl.cap), e(sl.b * (sl.fcap + 1)), e(sl.b * sl.h * sl.w));
    detect_sites::class_sites(ctx, gc.raw(), sl, conf, dt, (s.raw(), r.raw(), f.raw(), m.raw())).unwrap();
    (s, r, f)
}

#[test]
fn class_sites_resets_exact_ranges_before_reusing_lists() {
    const GUARD: u32 = 0x3f80_0001;
    let ctx = super::private_gpu!();
    let nvidia_vk = ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan";
    // On P3 the field count pushes the last word into a workgroup of its own.
    for (b, h, w, cap, small) in [(1, 80, 80, 1024, true), (1, 81, 80, 1024, false), (2, 16, 16, 37, false)] {
        let hw = h * w;
        let l = SiteLists { b, h, w, nc: 2, cap, fcap: (9 * cap).min(hw) };
        let cls = zeros(&ctx, b * hw * l.nc, DType::F32);
        let dirty = |n| upload_u32(&ctx, &vec![GUARD; n + 1]);
        let sites = dirty(b * (cap + 1));
        let field = dirty(b * (l.fcap + 1));
        let mark = dirty(b * hw);
        let recs = dirty(b * 2 * cap);
        let run = |conf| {
            detect_sites::class_sites(
                &ctx,
                cls.raw(),
                &l,
                conf,
                DType::F32,
                (sites.raw(), recs.raw(), field.raw(), mark.raw()),
            )
            .unwrap();
        };
        let ops = super::trace_names(&ctx, || run(0.25));
        if small && nvidia_vk {
            assert_eq!(ops, ["sites_reset", "sites_class"]);
        } else {
            assert_eq!(ops, ["clear", "clear", "clear", "sites_class"]);
        }
        // Every anchor passed, including those beyond cap. Both class logits tied.
        let counts = bits(&sites, DType::F32);
        let records = bits(&recs, DType::F32);
        for i in 0..b {
            assert_eq!(counts[i * (cap + 1)], hw as u32);
        }
        let (pairs, tail) = records.as_chunks::<2>();
        assert_eq!(tail, [GUARD]);
        assert!(pairs.iter().all(|&r| r == [0, 0.5f32.to_bits()]));
        run(0.5);
        for buf in [&sites, &field, &mark] {
            let words = bits(buf, DType::F32);
            let (guard, used) = words.split_last().unwrap();
            assert_eq!(*guard, GUARD);
            assert!(used.iter().all(|&word| word == 0));
        }
    }
}

fn gather_site_boxes(
    sv: &[u32],
    box_l: &[f32],
    iou_l: Option<&[f32]>,
    (b, rm, hw, cap): (usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let (mut raw, mut iou_s) =
        (vec![0f32; b * 4 * rm * cap], vec![0f32; if iou_l.is_some() { b * cap } else { 0 }]);
    for img in 0..b {
        let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
        for s in 0..(row[0] as usize).min(cap) {
            let j = row[1 + s] as usize;
            (0..4 * rm).for_each(|r| raw[(img * 4 * rm + r) * cap + s] = box_l[(img * 4 * rm + r) * hw + j]);
            if let Some(iou) = iou_l {
                iou_s[img * cap + s] = iou[img * hw + j];
            }
        }
    }
    (raw, iou_s)
}

fn iou_pre_conf_ref(conf: f32, alpha: f32) -> f32 {
    if !conf.is_finite() || conf <= 0.0 || conf >= 1.0 || alpha <= 0.0 {
        return conf;
    }
    let bound = f64::from(conf).powf(1.0 / (1.0 - f64::from(alpha))) as f32;
    (bound * (1.0 - 1e-5)).min(bound.next_down()).max(0.0)
}

fn check_decode_multi(ctx: &Ctx, dt: DType, rm: usize, seed: u64, alphas: Option<&[f32]>) {
    let (levels, b, nc, conf) = ([(16usize, 12usize, 8.0f32), (8, 6, 16.0), (4, 3, 32.0)], 3, 5, 0.25f32);
    let (mut rng, (lo, hi)) = (Rng::new(seed), if alphas.is_some() { (-10.0, 1.5) } else { (-14.0, -0.9) });
    let mut cls_l: Vec<_> = levels.iter().map(|l| rnd_dt(&mut rng, b * nc * l.0 * l.1, lo, hi, dt)).collect();
    let p5 = levels[2].0 * levels[2].1;
    if alphas.is_some() {
        for (img, c) in (0..2).flat_map(|i| (0..nc).map(move |c| (i, c))) {
            cls_l[2][(img * nc + c) * p5 + 6..(img * nc + c + 1) * p5].fill(-14.0);
        }
    }
    cls_l[2][2 * nc * p5..2 * nc * p5 + p5].fill(3.0);
    let box_l: Vec<_> =
        levels.iter().map(|l| rnd_dt(&mut rng, b * 4 * rm * l.0 * l.1, -4.0, 4.0, dt)).collect();
    let iou_l: Option<Vec<_>> =
        alphas.map(|_| levels.iter().map(|l| rnd_dt(&mut rng, b * l.0 * l.1, -3.5, 2.5, dt)).collect());
    let (gcls_all, gbox_all) = (
        upload_tensor(ctx, &cat_levels(&cls_l, &levels, b, nc), dt),
        upload_tensor(ctx, &cat_levels(&box_l, &levels, b, 4 * rm), dt),
    );
    let giou_all = iou_l.as_ref().map(|v| upload_tensor(ctx, &cat_levels(v, &levels, b, 1), dt));
    let gcls_lv: Vec<_> = cls_l.iter().map(|c| upload_tensor(ctx, c, dt)).collect();
    let caps = if alphas.is_some() { [192, 48, 8] } else { [40, 16, 8] };

    for &alpha in alphas.unwrap_or(&[0.0]) {
        let want = detect_dense(
            ctx,
            (&gbox_all, &gcls_all, giou_all.as_ref()),
            &levels,
            (b, nc, rm, conf, alpha, dt),
        );
        let pre_conf = if alphas.is_some() { iou_pre_conf_ref(conf, alpha) } else { conf };
        let (mut lists, mut start) = (Vec::new(), 0);
        for (l, &(h, w, stride)) in levels.iter().enumerate() {
            let (cap, hw) = (caps[l], h * w);
            let sl = SiteLists { b, h, w, nc, cap, fcap: (9 * cap).min(hw) };
            let (sites, recs, field) = run_class(ctx, &gcls_lv[l], &sl, pre_conf, dt);
            let sv = bits(&sites, DType::F32);
            let (raw, iou_s) =
                gather_site_boxes(&sv, &box_l[l], iou_l.as_ref().map(|v| v[l].as_slice()), (b, rm, hw, cap));
            if alphas.is_none() {
                let fv = bits(&field, DType::F32);
                for img in 0..b {
                    let (row, mut wf) = (&sv[img * (cap + 1)..(img + 1) * (cap + 1)], Vec::new());
                    for s in 0..(row[0] as usize).min(cap) {
                        let j = row[1 + s] as usize;
                        for yy in (j / w).saturating_sub(1)..(j / w + 2).min(h) {
                            for xx in (j % w).saturating_sub(1)..(j % w + 2).min(w) {
                                wf.push((yy * w + xx) as u32);
                            }
                        }
                    }
                    wf.sort_unstable();
                    wf.dedup();
                    let frow = &fv[img * (sl.fcap + 1)..(img + 1) * (sl.fcap + 1)];
                    let mut gf = frow[1..1 + frow[0] as usize].to_vec();
                    gf.sort_unstable();
                    assert_eq!(gf, wf, "level {l} img {img} field");
                }
            }
            lists.push((
                sites,
                recs,
                upload_tensor(ctx, &raw, dt),
                iou_l.as_ref().map(|_| upload_tensor(ctx, &iou_s, dt)),
                (cap, w, hw, stride, start),
            ));
            start += hw;
        }
        let total = detect_sites::HEADER_WORDS + 7 * caps.iter().sum::<usize>();
        let out = empty(ctx, b * total, DType::F32);
        if alphas.is_some() {
            let dl: Vec<_> = lists
                .iter()
                .enumerate()
                .map(|(l, (s, r, raw, iou_s, (cap, w, hw, stride, start)))| DecodeIouLevel {
                    raw: raw.raw(),
                    sites: s.raw(),
                    recs: r.raw(),
                    iou: iou_s.as_ref().unwrap().raw(),
                    cls: gcls_lv[l].raw(),
                    cap: *cap,
                    w: *w,
                    hw: *hw,
                    nc,
                    stride: *stride,
                    start: *start,
                })
                .collect();
            detect_sites::decode_sites_with_iou(ctx, &dl, b, rm, conf, alpha, dt, out.raw()).unwrap();
        } else {
            let dl: Vec<_> = lists
                .iter()
                .map(|(s, r, raw, _, (cap, w, _, st, beg))| dlevel(raw, s, r, (*cap, *w, *st, *beg)))
                .collect();
            detect_sites::decode_sites(ctx, &dl, b, rm, dt, out.raw()).unwrap();
        }
        let got = bits(&out, DType::F32);
        for img in 0..b {
            let row = &got[img * total..(img + 1) * total];
            if img == 2 {
                assert_eq!(row[1], 1 << 2);
            } else {
                assert!(row[1] == 0 && !want[img].is_empty());
                assert_eq!(sorted_records(&row[2..], row[0] as usize), want[img]);
            }
        }
    }
}

#[test]
fn class_pass_and_decode_match_detect_candidates() {
    let ctx = gpu!();
    f16_dtypes(&ctx)
        .iter()
        .enumerate()
        .for_each(|(i, &dt)| check_decode_multi(&ctx, dt, 16, 1 + i as u64, None));
}

fn run_single_head(
    ctx: &Ctx,
    (cls, b): (&[f32], &[f32]),
    (h, w, nc): (usize, usize, usize),
    (c, dt): (f32, DType),
) -> (Rec7, Rec7) {
    let (a, gcls, gbox) = (h * w, upload_tensor(ctx, cls, dt), upload_tensor(ctx, b, dt));
    let dense =
        detect_dense(ctx, (&gbox, &gcls, None), &[(h, w, 8.0)], (1, nc, 4, c, 0.0, dt)).pop().unwrap();
    let (sites, recs, _) = run_class(ctx, &gcls, &SiteLists { b: 1, h, w, nc, cap: a, fcap: a }, c, dt);
    let sout = empty(ctx, detect_sites::HEADER_WORDS + 7 * a, DType::F32);
    detect_sites::decode_sites(ctx, &[dlevel(&gbox, &sites, &recs, (a, w, 8.0, 0))], 1, 4, dt, sout.raw())
        .unwrap();
    let sb = bits(&sout, DType::F32);
    assert_eq!(sb[1], 0);
    (dense, sorted_records(&sb[2..], sb[0] as usize))
}

fn run_head_both(
    ctx: &Ctx,
    rows: &[&[f32]],
    (h, w): (usize, usize),
    (c, dt): (f32, DType),
) -> Vec<(u32, u32, u32)> {
    let (want, got) =
        run_single_head(ctx, (&rows_to_cls(rows), &vec![0f32; 16 * h * w]), (h, w, rows[0].len()), (c, dt));
    assert_eq!(got, want, "{dt:?}: diverged");
    want.into_iter().map(|r| (r[0], r[1], r[2])).collect()
}

fn check_edge_cases(ctx: &Ctx, dt: DType) {
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    let rows: [&[f32]; 17] = [
        &[20.0, 25.0, -5.0, -5.0, -5.0],
        &[-5.0, 20.0, 10.0, 25.0, 30.0],
        &[-5.0, 20.0, 20.0, 25.0, -5.0],
        &[20.0, inf, -5.0, -5.0, -5.0],
        &[-5.0, inf, inf, -5.0, -5.0],
        &[nan, 5.0, 20.0, inf, 10.0],
        &[-5.0, nan, 3.0, nan, 1.0],
        &[-5.0, 20.0, nan, 25.0, -5.0],
        &[ninf, ninf, 2.0, -5.0, -5.0],
        &[ninf, -100.0, -50.0, -20.0, -10.0],
        &[0.0, -0.0, -1.0, -2.0, -3.0],
        &[-0.0, 0.0, -1.0, -2.0, -3.0],
        &[-5.0, 0.0, 0.0, -1.0, -2.0],
        &[-5.0, 16.0, 16.015625, -5.0, -5.0],
        &[-5.0, -5.0, -5.0, -5.0, 2.0],
        &[2.0, nan, -5.0, -5.0, -5.0],
        &[-5.0, nan, 20.0, 25.0, -5.0],
    ];
    let got = run_head_both(ctx, &rows, (1, rows.len()), (0.25, dt));
    let (as_, cs): (Vec<_>, Vec<_>) = got.iter().map(|&(a, c, _)| (a, c)).unzip();
    assert_eq!(as_, [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(cs, [0, 1, 1, 0, 1, 2, 1, 2, 0, 0, 1, 1, 4, 0, 2]);
    let score = |a: u32| f32::from_bits(got.iter().find(|r| r.0 == a).unwrap().2);
    assert!(
        [0, 1, 2, 3, 4, 7, 16].into_iter().all(|a| score(a) == 1.0)
            && [10, 11, 12].into_iter().all(|a| score(a) == 0.5)
    );
    let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
    assert!([(6, 3.0), (8, 2.0), (14, 2.0)].into_iter().all(|(a, l)| (score(a) - sig(l)).abs() < 1e-6));

    let neg: [&[f32]; 3] = [&[ninf, -100.0, -90.0], &[-100.0, ninf, -90.0], &[nan, -100.0, 5.0]];
    assert_eq!(
        run_head_both(ctx, &neg, (1, 3), (-0.1, dt)),
        [(0, 0, 0.0f32.to_bits()), (1, 0, 0.0f32.to_bits())]
    );
    let one: [&[f32]; 4] = [&[2.0], &[-5.0], &[nan], &[inf]];
    let og = run_head_both(ctx, &one, (2, 2), (0.25, dt));
    assert_eq!(og.iter().map(|&(a, c, _)| (a, c)).collect::<Vec<_>>(), [(0, 0), (3, 0)]);
    assert!(og[1].2 == 1.0f32.to_bits() && run_head_both(ctx, &one, (2, 2), (nan, dt)).is_empty());

    let mut box_bad = vec![0.0f32; 16];
    box_bad[1] = nan;
    let (dr, sr) = run_single_head(ctx, (&[5.0], &box_bad), (1, 1, 1), (0.25, dt));
    let ok =
        |r: &Rec7| r.len() == 1 && f32::from_bits(r[0][3]).is_nan() && f32::from_bits(r[0][4]).is_finite();
    assert!(ok(&dr) && ok(&sr));
}

#[test]
fn detect_and_class_sites_edge_cases() {
    let ctx = gpu!();
    f16_dtypes(&ctx).iter().for_each(|&dt| check_edge_cases(&ctx, dt));
}

#[test]
fn gemm_sites_shader_has_no_early_return_before_barrier() {
    use crate::kernels::gemm::GEMM_SITES;
    use crate::pipeline::{Spec, render};
    let uks =
        ["BM", "BN", "BK", "TM", "TN", "ACT", "BIAS_KIND", "CONV_MODE", "KH", "KW", "SH", "SW", "DH", "DW"];
    let uvs = [64, 64, 16, 4, 4, 0, 1, 1, 3, 3, 1, 1, 1, 1u32];
    let bks = ["VEC_A", "VEC_B", "VEC_C", "TRANS_A", "TRANS_B", "CHECK", "SITES", "SPLIT"];
    for split in [false, true] {
        let s = uks.into_iter().zip(uvs).fold(Spec::new().i32("PH", 1).i32("PW", 1), |s, (k, v)| s.u32(k, v));
        let spec = bks
            .into_iter()
            .zip([true, false, false, false, false, true, true, split])
            .fold(s, |s, (k, v)| s.bool(k, v));
        let wgsl = render(&GEMM_SITES, &spec);
        let body = &wgsl[wgsl.find("fn main(").unwrap()..];
        let pre = &body[..body.find("workgroupBarrier()").unwrap()];
        assert!(!pre.contains("return") && pre.contains("n0 < live"), "split={split}");
    }
}

#[test]
fn conv_sites_retired_workgroups_and_zero_live() {
    let ctx = gpu!();
    for (i, c_in) in [16usize, 32].into_iter().enumerate() {
        let d = conv_desc((4, c_in, 16, 16, 32, 1, sq(3, 1, 1)), UnaryOp::Silu, DType::F32);
        check_sites_with(&ctx, &d, (96, true, 918 + i as u64), &[0, 11, 64, 96]);
    }
}

#[test]
fn class_pass_and_decode_iou_match_detect_candidates_with_iou() {
    let ctx = gpu!();
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let alphas = [0.0f32, 0.3, 0.5, 0.8];
    f16_dtypes(&ctx)
        .iter()
        .enumerate()
        .for_each(|(i, &dt)| check_decode_multi(&ctx, dt, 16, 101 + i as u64, Some(&alphas)));
    check_decode_multi(&ctx, DType::F32, 34, 202, Some(&alphas));
}

fn check_iou_edge_cases(ctx: &Ctx, dt: DType) {
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    let rows: [&[f32]; 11] = [
        &[0.0, 2.0f32.powi(-22), -5.0, -5.0],
        &[20.0, 25.0, -5.0, -5.0],
        &[nan, 5.0, 1.0, 0.0],
        &[-5.0, nan, 0.0, 2.0f32.powi(-22)],
        &[3.0, 4.0, -1.0, -1.0],
        &[-1.0, 2.0, 2.0, -1.0],
        &[2.0, 5.0, -1.0, -1.0],
        &[inf, inf, -5.0, -5.0],
        &[ninf, -100.0, -90.0, -100.0],
        &[0.0, 2.0f32.powi(-25), -5.0, -5.0],
        &[f32::from_bits(0xbe6f463b), f32::from_bits(0xbe6f463a), f32::from_bits(0xbe6f4636), -5.0],
    ];
    let (iou_vals, a, nc, rm) =
        ([0.0f32, 2.0, 2.0, 0.0, nan, inf, ninf, 0.0, 0.0, 0.0, 0.0], rows.len(), 4usize, 4usize);
    let (cls, mut box_v) = (rows_to_cls(&rows), vec![0.0f32; 4 * rm * a]);
    box_v[rm + 1] = nan;
    let (gcls, gbox, giou) =
        (upload_tensor(ctx, &cls, dt), upload_tensor(ctx, &box_v, dt), upload_tensor(ctx, &iou_vals, dt));
    let sl = SiteLists { b: 1, h: 1, w: a, nc, cap: a, fcap: a };

    for conf in [0.25f32, 0.4, -0.1, nan] {
        for alpha in [0.0f32, 0.5, 0.7] {
            let want =
                detect_dense(ctx, (&gbox, &gcls, Some(&giou)), &[(1, a, 8.0)], (1, nc, rm, conf, alpha, dt))
                    .pop()
                    .unwrap();
            let pre_conf = if conf.is_nan() { -0.1 } else { iou_pre_conf_ref(conf, alpha) };
            let (sites, recs, _) = run_class(ctx, &gcls, &sl, pre_conf, dt);
            let (raw, iou_s) =
                gather_site_boxes(&bits(&sites, DType::F32), &box_v, Some(&iou_vals), (1, rm, a, a));
            let (graw, giou_s, out) = (
                upload_tensor(ctx, &raw, dt),
                upload_tensor(ctx, &iou_s, dt),
                empty(ctx, detect_sites::HEADER_WORDS + 7 * a, DType::F32),
            );
            let dl = [DecodeIouLevel {
                raw: graw.raw(),
                sites: sites.raw(),
                recs: recs.raw(),
                iou: giou_s.raw(),
                cls: gcls.raw(),
                cap: a,
                w: a,
                hw: a,
                nc,
                stride: 8.0,
                start: 0,
            }];
            detect_sites::decode_sites_with_iou(ctx, &dl, 1, rm, conf, alpha, dt, out.raw()).unwrap();
            let sb = bits(&out, DType::F32);
            assert_eq!(sb[1], 0);
            let got = sorted_records(&sb[2..], sb[0] as usize);
            assert_eq!(got, want, "edge dt={dt:?} conf={conf} alpha={alpha}");
            if dt == DType::F32 && conf == 0.25 && alpha == 0.5 {
                assert_eq!(
                    (got.iter().find(|r| r[0] == 0).unwrap()[1], got.iter().find(|r| r[0] == 3).unwrap()[1]),
                    (0, 2)
                );
            }
            if conf == -0.1 && alpha == 0.5 {
                let r6 = got.iter().find(|r| r[0] == 6).unwrap();
                assert_eq!((r6[1], r6[2]), (0, 0.0f32.to_bits()));
            }
        }
    }
}

#[test]
fn decode_sites_iou_edge_cases_match_detect_candidates_with_iou() {
    let ctx = gpu!();
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    f16_dtypes(&ctx).iter().for_each(|&dt| check_iou_edge_cases(&ctx, dt));
}
