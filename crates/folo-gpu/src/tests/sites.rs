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

fn check_sites_with(ctx: &Ctx, d: &Conv2dDesc, (cap, scatter, seed): (usize, bool, u64), counts: &[usize]) {
    let (mut rng, (kh, kw), (oh, ow)) = (Rng::new(seed), d.win.kernel, d.output().unwrap());
    let up = |rng: &mut Rng, n, s| upload_tensor(ctx, &draw(rng, n, s, d.dtype), d.dtype);
    let gx = up(&mut rng, d.n * d.c_in * d.h * d.w, 1.0);
    let (gw, gb, hw) = (up(&mut rng, d.c_out * d.c_in * kh * kw, 0.3), up(&mut rng, d.c_out, 0.5), oh * ow);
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
            let tail = std::iter::repeat_n(u32::MAX, cap - p.len().min(cap));
            std::iter::once(p.len() as u32).chain(p.iter().copied().take(cap)).chain(tail)
        })
        .collect();
    let (sites, y) = (upload_u32(ctx, &srows), empty(ctx, d.n * d.c_out * cap, d.dtype));
    let at = ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w };
    conv::conv2d_sites(ctx, d, (gx.raw(), at), gw.raw(), Some(gb.raw()), sites.raw(), cap, y.raw()).unwrap();
    let got = bits(&y, d.dtype);
    let got_map = scatter.then(|| {
        let map = zeros(ctx, d.n * d.c_out * hw, d.dtype);
        let dims = (d.n, d.c_out, cap, hw);
        detect_sites::scatter_sites(ctx, y.raw(), sites.raw(), map.raw(), dims, d.dtype).unwrap();
        bits(&map, d.dtype)
    });
    for (img, p) in pixels.iter().enumerate() {
        for (s, &px) in p.iter().take(cap).enumerate() {
            for oc in 0..d.c_out {
                let (di, want) =
                    ((img * d.c_out + oc) * hw + px as usize, dense[(img * d.c_out + oc) * hw + px as usize]);
                assert_eq!(got[(img * d.c_out + oc) * cap + s], want);
                assert!(got_map.as_ref().is_none_or(|m| m[di] == want));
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
        for (i, d) in shapes(DType::F16).iter().filter(|d| !on || d.win.kernel != (1, 1)).enumerate() {
            check_sites(&ctx, d, 30 + i as u64);
        }
        assert_eq!(ctx.tensor_cores(), on, "{}", ctx.tensor_cores_status());
    }
    ctx.set_tensor_cores(true);
}

fn sorted_records(v: &[u32], n: usize) -> Vec<[u32; 7]> {
    let mut r: Vec<[u32; 7]> = v[..7 * n].as_chunks::<7>().0.to_vec();
    r.sort_unstable();
    r
}

type DetCfg = (usize, usize, usize, f32, DType);
fn detect_dense(
    ctx: &Ctx,
    (gb, gc): (&T, &T),
    lv: &[(usize, usize, f32)],
    (b, nc, rm, conf, dt): DetCfg,
) -> Vec<Vec<[u32; 7]>> {
    let a: usize = lv.iter().map(|l| l.0 * l.1).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in lv {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    let (out, ganc) = (empty(ctx, b * (1 + 7 * a), DType::F32), upload_tensor(ctx, &anc, DType::F32));
    vision::detect_candidates(ctx, gb.raw(), gc.raw(), ganc.raw(), out.raw(), b, a, nc, rm, conf, dt)
        .unwrap();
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
    let (s, r) = (e(sl.b * (sl.cap + 1)), e(sl.b * 2 * sl.cap));
    let (f, m) = (e(sl.b * (sl.fcap + 1)), e(sl.b * sl.h * sl.w));
    detect_sites::class_sites(ctx, gc.raw(), sl, conf, dt, (s.raw(), r.raw(), f.raw(), m.raw())).unwrap();
    (s, r, f)
}

fn check_decode(ctx: &Ctx, dt: DType, seed: u64) {
    let (levels, b, nc, rm, conf) =
        ([(16usize, 12usize, 8.0f32), (8, 6, 16.0), (4, 3, 32.0)], 3, 5, 16, 0.25);
    let mut rng = Rng::new(seed);
    let rnd = |rng: &mut Rng, n, lo, hi| {
        let v = rng.vec(n, lo, hi);
        if dt == DType::F16 { f16_round(&v) } else { v }
    };
    let mut cls_l: Vec<_> = levels.iter().map(|l| rnd(&mut rng, b * nc * l.0 * l.1, -14.0, -0.9)).collect();
    let p5 = levels[2].0 * levels[2].1;
    cls_l[2][2 * nc * p5..2 * nc * p5 + p5].fill(3.0);
    let box_l: Vec<_> = levels.iter().map(|l| rnd(&mut rng, b * 4 * rm * l.0 * l.1, -4.0, 4.0)).collect();
    let cat = |parts: &[Vec<f32>], rows: usize| {
        let mut v = Vec::new();
        for (img, r) in (0..b).flat_map(|i| (0..rows).map(move |r| (i, r))) {
            for (l, p) in parts.iter().enumerate() {
                let hw = levels[l].0 * levels[l].1;
                v.extend_from_slice(&p[(img * rows + r) * hw..(img * rows + r + 1) * hw]);
            }
        }
        v
    };
    let (gcls, gbox) =
        (upload_tensor(ctx, &cat(&cls_l, nc), dt), upload_tensor(ctx, &cat(&box_l, 4 * rm), dt));
    let want = detect_dense(ctx, (&gbox, &gcls), &levels, (b, nc, rm, conf, dt));

    let (caps, mut lists, mut start) = ([40, 16, 8], Vec::new(), 0);
    for (l, &(h, w, stride)) in levels.iter().enumerate() {
        let (cap, hw) = (caps[l], h * w);
        let sl = SiteLists { b, h, w, nc, cap, fcap: (9 * cap).min(hw) };
        let (sites, recs, field) = run_class(ctx, &upload_tensor(ctx, &cls_l[l], dt), &sl, conf, dt);
        let (sv, fv) = (bits(&sites, DType::F32), bits(&field, DType::F32));
        let mut raw = vec![0f32; b * 4 * rm * cap];
        for img in 0..b {
            let (row, mut wf) = (&sv[img * (cap + 1)..(img + 1) * (cap + 1)], Vec::new());
            for s in 0..(row[0] as usize).min(cap) {
                let j = row[1 + s] as usize;
                (0..4 * rm)
                    .for_each(|r| raw[(img * 4 * rm + r) * cap + s] = box_l[l][(img * 4 * rm + r) * hw + j]);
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
        lists.push((sites, recs, upload_tensor(ctx, &raw, dt), (cap, w, stride, start)));
        start += hw;
    }
    let total = detect_sites::HEADER_WORDS + 7 * caps.iter().sum::<usize>();
    let out = empty(ctx, b * total, DType::F32);
    let dl: Vec<_> = lists.iter().map(|&(ref s, ref r, ref raw, meta)| dlevel(raw, s, r, meta)).collect();
    detect_sites::decode_sites(ctx, &dl, b, rm, dt, out.raw()).unwrap();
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

#[test]
fn class_pass_and_decode_match_detect_candidates() {
    let ctx = gpu!();
    f16_dtypes(&ctx).iter().enumerate().for_each(|(i, &dt)| check_decode(&ctx, dt, 1 + i as u64));
}

type Rec7 = Vec<[u32; 7]>;
fn run_single_head(
    ctx: &Ctx,
    (cls, b): (&[f32], &[f32]),
    (h, w, nc): (usize, usize, usize),
    (c, dt): (f32, DType),
) -> (Rec7, Rec7) {
    let (a, gcls, gbox) = (h * w, upload_tensor(ctx, cls, dt), upload_tensor(ctx, b, dt));
    let dense = detect_dense(ctx, (&gbox, &gcls), &[(h, w, 8.0)], (1, nc, 4, c, dt)).pop().unwrap();
    let (sites, recs, _) = run_class(ctx, &gcls, &SiteLists { b: 1, h, w, nc, cap: a, fcap: a }, c, dt);
    let sout = empty(ctx, detect_sites::HEADER_WORDS + 7 * a, DType::F32);
    let dl = [dlevel(&gbox, &sites, &recs, (a, w, 8.0, 0))];
    detect_sites::decode_sites(ctx, &dl, 1, 4, dt, sout.raw()).unwrap();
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
    let (a, nc) = (h * w, rows[0].len());
    let mut cls = vec![0f32; nc * a];
    for (p, row) in rows.iter().enumerate() {
        row.iter().enumerate().for_each(|(c, &v)| cls[c * a + p] = v);
    }
    let (want, got) = run_single_head(ctx, (&cls, &vec![0f32; 16 * a]), (h, w, nc), (c, dt));
    assert_eq!(got, want, "{dt:?}: sites_class+decode diverged from detect_candidates");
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
    assert!([0, 1, 2, 3, 4, 7, 16].into_iter().all(|a| score(a) == 1.0));
    assert!([10, 11, 12].into_iter().all(|a| score(a) == 0.5));
    let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
    assert!([(6, 3.0), (8, 2.0), (14, 2.0)].into_iter().all(|(a, l)| (score(a) - sig(l)).abs() < 1e-6));

    let neg: [&[f32]; 3] = [&[ninf, -100.0, -90.0], &[-100.0, ninf, -90.0], &[nan, -100.0, 5.0]];
    let z = 0.0f32.to_bits();
    assert_eq!(run_head_both(ctx, &neg, (1, 3), (-0.1, dt)), [(0, 0, z), (1, 0, z)]);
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
        let bvs = [true, false, false, false, false, true, true, split];
        let wgsl = render(&GEMM_SITES, &bks.into_iter().zip(bvs).fold(s, |s, (k, v)| s.bool(k, v)));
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

fn iou_pre_conf_ref(conf: f32, alpha: f32) -> f32 {
    if !conf.is_finite() || conf <= 0.0 || conf >= 1.0 || alpha <= 0.0 {
        return conf;
    }
    let bound = (f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32;
    (bound * (1.0 - 1e-5)).min(bound.next_down()).max(0.0)
}

type DetIouCfg = (usize, usize, usize, f32, f32, DType);
fn detect_dense_iou(
    ctx: &Ctx,
    (gb, gc, gi): (&T, &T, &T),
    lv: &[(usize, usize, f32)],
    (b, nc, rm, conf, alpha, dt): DetIouCfg,
) -> Vec<Vec<[u32; 7]>> {
    let a: usize = lv.iter().map(|l| l.0 * l.1).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in lv {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    let (out, ganc) = (empty(ctx, b * (1 + 7 * a), DType::F32), upload_tensor(ctx, &anc, DType::F32));
    vision::detect_candidates_with_iou(
        ctx,
        gb.raw(),
        gc.raw(),
        Some(gi.raw()),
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
    let dense = bits(&out, DType::F32);
    (0..b)
        .map(|i| {
            let row = &dense[i * (1 + 7 * a)..(i + 1) * (1 + 7 * a)];
            sorted_records(&row[1..], row[0] as usize)
        })
        .collect()
}

fn check_decode_iou(ctx: &Ctx, dt: DType, rm: usize, seed: u64) {
    let (levels, b, nc, conf) = ([(16usize, 12usize, 8.0f32), (8, 6, 16.0), (4, 3, 32.0)], 3, 5, 0.25f32);
    let mut rng = Rng::new(seed);
    let rnd = |rng: &mut Rng, n, lo, hi| {
        let v = rng.vec(n, lo, hi);
        if dt == DType::F16 { f16_round(&v) } else { v }
    };
    let mut cls_l: Vec<_> = levels.iter().map(|l| rnd(&mut rng, b * nc * l.0 * l.1, -10.0, 1.5)).collect();
    let p5 = levels[2].0 * levels[2].1;
    // Keep images 0..2 safely below P5's `cap = 8` even at `alpha = 0.8`, while overflowing image 2.
    for img in 0..2 {
        for c in 0..nc {
            cls_l[2][(img * nc + c) * p5 + 6..(img * nc + c + 1) * p5].fill(-14.0);
        }
    }
    cls_l[2][2 * nc * p5..2 * nc * p5 + p5].fill(3.0);
    let box_l: Vec<_> = levels.iter().map(|l| rnd(&mut rng, b * 4 * rm * l.0 * l.1, -4.0, 4.0)).collect();
    let iou_l: Vec<_> = levels.iter().map(|l| rnd(&mut rng, b * l.0 * l.1, -3.5, 2.5)).collect();
    let cat = |parts: &[Vec<f32>], rows: usize| {
        let mut v = Vec::new();
        for (img, r) in (0..b).flat_map(|i| (0..rows).map(move |r| (i, r))) {
            for (l, p) in parts.iter().enumerate() {
                let hw = levels[l].0 * levels[l].1;
                v.extend_from_slice(&p[(img * rows + r) * hw..(img * rows + r + 1) * hw]);
            }
        }
        v
    };
    let gcls_all = upload_tensor(ctx, &cat(&cls_l, nc), dt);
    let gbox_all = upload_tensor(ctx, &cat(&box_l, 4 * rm), dt);
    let giou_all = upload_tensor(ctx, &cat(&iou_l, 1), dt);
    let gcls_levels: Vec<_> = cls_l.iter().map(|c| upload_tensor(ctx, c, dt)).collect();

    for &alpha in &[0.0f32, 0.3, 0.5, 0.8] {
        let want =
            detect_dense_iou(ctx, (&gbox_all, &gcls_all, &giou_all), &levels, (b, nc, rm, conf, alpha, dt));
        let pre_conf = iou_pre_conf_ref(conf, alpha);
        let (caps, mut lists, mut start) = ([192, 48, 8], Vec::new(), 0);
        for (l, &(h, w, stride)) in levels.iter().enumerate() {
            let (cap, hw) = (caps[l], h * w);
            let sl = SiteLists { b, h, w, nc, cap, fcap: (9 * cap).min(hw) };
            let (sites, recs, _) = run_class(ctx, &gcls_levels[l], &sl, pre_conf, dt);
            let sv = bits(&sites, DType::F32);
            let mut raw = vec![0f32; b * 4 * rm * cap];
            let mut iou_s = vec![0f32; b * cap];
            for img in 0..b {
                let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
                for s in 0..(row[0] as usize).min(cap) {
                    let j = row[1 + s] as usize;
                    for r in 0..4 * rm {
                        raw[(img * 4 * rm + r) * cap + s] = box_l[l][(img * 4 * rm + r) * hw + j];
                    }
                    iou_s[img * cap + s] = iou_l[l][img * hw + j];
                }
            }
            lists.push((
                sites,
                recs,
                upload_tensor(ctx, &raw, dt),
                upload_tensor(ctx, &iou_s, dt),
                (cap, w, hw, stride, start),
            ));
            start += hw;
        }
        let total = detect_sites::HEADER_WORDS + 7 * caps.iter().sum::<usize>();
        let out = empty(ctx, b * total, DType::F32);
        let dl: Vec<DecodeIouLevel<'_>> = lists
            .iter()
            .enumerate()
            .map(|(l, (sites, recs, raw, iou_s, (cap, w, hw, stride, start)))| DecodeIouLevel {
                raw: raw.raw(),
                sites: sites.raw(),
                recs: recs.raw(),
                iou: iou_s.raw(),
                cls: gcls_levels[l].raw(),
                cap: *cap,
                w: *w,
                hw: *hw,
                nc,
                stride: *stride,
                start: *start,
            })
            .collect();
        detect_sites::decode_sites_with_iou(ctx, &dl, b, rm, conf, alpha, dt, out.raw()).unwrap();
        let got = bits(&out, DType::F32);
        for img in 0..b {
            let row = &got[img * total..(img + 1) * total];
            if img == 2 {
                assert_eq!(row[1], 1 << 2, "dt={dt:?} rm={rm} alpha={alpha}: expected P5 overflow bit");
            } else {
                assert_eq!(row[1], 0, "dt={dt:?} rm={rm} alpha={alpha} img={img}: unexpected overflow");
                assert!(!want[img].is_empty(), "dt={dt:?} rm={rm} alpha={alpha} img={img}: expected hits");
                assert_eq!(
                    sorted_records(&row[2..], row[0] as usize),
                    want[img],
                    "dt={dt:?} rm={rm} alpha={alpha} img={img}: sites_decode_iou diverged from detect.wgsl"
                );
            }
        }
    }
}

#[test]
fn class_pass_and_decode_iou_match_detect_candidates_with_iou() {
    let ctx = gpu!();
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    for (i, &dt) in f16_dtypes(&ctx).iter().enumerate() {
        check_decode_iou(&ctx, dt, 16, 101 + i as u64);
    }
    // Also exercise the dynamic `R == 0` loop (`rm > MAX_REG_MAX`).
    check_decode_iou(&ctx, DType::F32, 34, 202);
}

fn check_iou_edge_cases(ctx: &Ctx, dt: DType) {
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    let cls_rows: [[f32; 4]; 11] = [
        [0.0, 2.0f32.powi(-22), -5.0, -5.0],
        [20.0, 25.0, -5.0, -5.0],
        [nan, 5.0, 1.0, 0.0],
        [-5.0, nan, 0.0, 2.0f32.powi(-22)],
        [3.0, 4.0, -1.0, -1.0],
        [-1.0, 2.0, 2.0, -1.0],
        [2.0, 5.0, -1.0, -1.0],
        [inf, inf, -5.0, -5.0],
        [ninf, -100.0, -90.0, -100.0],
        [0.0, 2.0f32.powi(-25), -5.0, -5.0],
        // Adjacent logits can tie across an intervening lower rounded sigmoid.
        [f32::from_bits(0xbe6f463b), f32::from_bits(0xbe6f463a), f32::from_bits(0xbe6f4636), -5.0],
    ];
    let iou_vals = [0.0f32, 2.0, 2.0, 0.0, nan, inf, ninf, 0.0, 0.0, 0.0, 0.0];
    let (a, nc, rm) = (cls_rows.len(), 4usize, 4usize);
    let mut cls = vec![0.0f32; nc * a];
    for (p, row) in cls_rows.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            cls[c * a + p] = v;
        }
    }
    let mut box_v = vec![0.0f32; 4 * rm * a];
    box_v[rm + 1] = nan;
    let gcls = upload_tensor(ctx, &cls, dt);
    let gbox = upload_tensor(ctx, &box_v, dt);
    let giou = upload_tensor(ctx, &iou_vals, dt);
    let sl = SiteLists { b: 1, h: 1, w: a, nc, cap: a, fcap: a };

    for &conf in &[0.25f32, 0.4, -0.1, nan] {
        for &alpha in &[0.0f32, 0.5, 0.7] {
            let want =
                detect_dense_iou(ctx, (&gbox, &gcls, &giou), &[(1, a, 8.0)], (1, nc, rm, conf, alpha, dt))
                    .pop()
                    .unwrap();
            let pre_conf = if conf.is_nan() { -0.1 } else { iou_pre_conf_ref(conf, alpha) };
            let (sites, recs, _) = run_class(ctx, &gcls, &sl, pre_conf, dt);
            let sv = bits(&sites, DType::F32);
            let mut raw = vec![0.0f32; 4 * rm * a];
            let mut iou_s = vec![0.0f32; a];
            for s in 0..(sv[0] as usize).min(a) {
                let j = sv[1 + s] as usize;
                for r in 0..4 * rm {
                    raw[r * a + s] = box_v[r * a + j];
                }
                iou_s[s] = iou_vals[j];
            }
            let graw = upload_tensor(ctx, &raw, dt);
            let giou_s = upload_tensor(ctx, &iou_s, dt);
            let out = empty(ctx, detect_sites::HEADER_WORDS + 7 * a, DType::F32);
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
            assert_eq!(
                got, want,
                "edge dt={dt:?} conf={conf} alpha={alpha}: sites_decode_iou diverged from detect.wgsl"
            );
            if dt == DType::F32 && conf == 0.25 && alpha == 0.5 {
                let r0 = got.iter().find(|r| r[0] == 0).expect("anchor 0");
                assert_eq!(r0[1], 0, "post-fusion sqrt tie must resolve to class 0");
                let r3 = got.iter().find(|r| r[0] == 3).expect("anchor 3");
                assert_eq!(r3[1], 2, "post-fusion sqrt tie past NaN at c=1 must resolve to class 2");
            }
            if conf == -0.1 && alpha == 0.5 {
                let r6 = got.iter().find(|r| r[0] == 6).expect("anchor 6 with p_iou == 0.0");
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
