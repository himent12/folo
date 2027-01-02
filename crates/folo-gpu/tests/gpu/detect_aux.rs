//! Integration tests for fused GPU auxiliary detection losses directly on `folo_gpu::detect::Assignment`:
//! `iou_quality_loss` and `go_lsd_loss`.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Tensor};
use folo_gpu::GpuContext;
use folo_gpu::detect::{
    AnchorTable, Assignment, ImageGt, detection_loss_with_assignment, go_lsd_loss, iou_quality_loss,
};

use crate::{
    TEST_LOCK, assert_all_zero, assert_ops, assert_registered, check_grad, close, cpu_dfl_side, f32s,
    gpu_vec, leaf, leaf_vec, loss_settings, make_grid_anchors, private_no_f16_dev, quant_f16, rounded,
    shared_gpu_locked, sigmoid_cpu, to_dev, trace_ops,
};

struct DetFixture {
    b: usize,
    a: usize,
    rm: usize,
    pts: Vec<[f32; 2]>,
    strs: Vec<f32>,
    gtb: Vec<Vec<[f32; 4]>>,
    gtl: Vec<Vec<u32>>,
    box_c: Tensor,
    cls_c: Tensor,
    iou_c: Tensor,
    early_c: Tensor,
}

impl DetFixture {
    fn new(b: usize, rm: usize, seed: u64) -> Self {
        let (pts, strs) = make_grid_anchors(64, &[8, 16, 32]);
        let (a, mut rng) = (pts.len(), Rng::seed(seed));
        let (mut gtb, mut gtl) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for img in 0..b {
            if img % 3 == 2 {
                gtb.push(Vec::new());
                gtl.push(Vec::new());
            } else {
                gtb.push(vec![[4.0, 6.0, 44.0, 46.0], [20.0, 16.0, 60.0, 58.0]]);
                gtl.push(vec![img as u32 % 3, (img as u32 + 1) % 3]);
            }
        }
        Self {
            b,
            a,
            rm,
            pts,
            strs,
            gtb,
            gtl,
            box_c: Tensor::randn([b, 4 * rm, a], 0.0, 1.1, &mut rng),
            cls_c: Tensor::randn([b, 3, a], -0.5, 1.0, &mut rng),
            iou_c: Tensor::randn([b, 1, a], 0.0, 1.3, &mut rng),
            early_c: Tensor::randn([b, 4 * rm, a], 0.0, 1.2, &mut rng),
        }
    }
    fn assign(&self, dev: Device, gts: &[ImageGt<'_>]) -> (Tensor, Assignment) {
        let anc = AnchorTable { points: &self.pts, strides: &self.strs };
        let (l, asg) = detection_loss_with_assignment(
            &self.box_c.to_device(dev).unwrap(),
            &self.cls_c.to_device(dev).unwrap(),
            &anc,
            gts,
            &loss_settings(self.rm, 4, false),
        )
        .unwrap();
        (l.stats, asg)
    }
    fn run_assign(&self, dev: Device) -> (Tensor, Assignment) {
        let gts: Vec<_> = self
            .gtb
            .iter()
            .zip(&self.gtl)
            .map(|(boxes, labels)| ImageGt { boxes, labels, ..Default::default() })
            .collect();
        self.assign(dev, &gts)
    }
    fn pos_slots(&self, asg: &Assignment) -> Vec<(usize, usize, usize, f32)> {
        let (pk, sl, g, k) =
            (asg.picks.to_vec::<u32>().unwrap(), asg.slots.to_vec::<u32>().unwrap(), asg.desc.g, asg.desc.k);
        (0..asg.desc.slots())
            .filter(|&s| sl[2 * s + 1] == 1)
            .map(|s| ((s / k) / g, (s / k) % g, pk[3 * s] as usize, f32::from_bits(sl[2 * s])))
            .collect()
    }
}

fn dt_pairs(f16: bool) -> &'static [(DType, DType)] {
    if f16 {
        &[
            (DType::F32, DType::F32),
            (DType::F16, DType::F32),
            (DType::F32, DType::F16),
            (DType::F16, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32)]
    }
}

#[track_caller]
fn assert_zero_lg(loss: &Tensor, lf: &Tensor) {
    assert_eq!(loss.item::<f32>().unwrap(), 0.0);
    assert_all_zero(loss.backward().unwrap().get(lf).unwrap(), "zero grad");
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn check_aux(
    (ctx, dev): (&GpuContext, Device),
    (ac, bc): (&Tensor, &Tensor),
    (ad, bd): (DType, DType),
    (rv, rg, sh): (f32, Vec<f32>, [usize; 3]),
    (up, vt, gt): (f32, f32, f32),
    (fk, bk): (&str, &str),
    run: impl Fn(&Tensor, &Tensor) -> Tensor,
) {
    let (ag, bg, all32) = (leaf(ac, dev, ad), leaf(bc, dev, bd), (ad, bd) == (DType::F32, DType::F32));
    let loss =
        if all32 { assert_ops(ctx, &[fk, "det_aux_reduce"], fk, || run(&ag, &bg)) } else { run(&ag, &bg) };
    assert_eq!(loss.dtype(), DType::F32);
    let gv = loss.item::<f32>().unwrap();
    assert!((gv - rv).abs() <= vt + 1e-3 * rv.abs(), "{fk}: {gv} vs {rv}");
    let (gs, bops) =
        trace_ops(ctx, || loss.backward_with(&Tensor::scalar(up).to_device(dev).unwrap()).unwrap());
    assert!(gs.get(&bg).is_none());
    let da = gs.get(&ag).unwrap();
    assert_eq!(da.dtype(), ad);
    assert!(!all32 || bops.iter().any(|o| o.name == bk));
    close(da, &Tensor::from_vec(rg, sh).unwrap(), gt, bk);
}

fn ref_iou(
    f: &DetFixture,
    asg: &Assignment,
    iv: &[f32],
    bv: &[f32],
    (gain, up): (f32, f32),
) -> (f32, Vec<f32>) {
    let pos = f.pos_slots(asg);
    let sc = (f.b as f64) * f64::from(gain) / pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let (mut tot, mut grad) = (0.0f64, vec![0.0f32; f.b * f.a]);
    for (img, gi, an, w) in pos {
        let (s, [px, py], [gx1, gy1, gx2, gy2]) =
            (f.strs[an], f.pts[an], f.gtb[img][gi].map(|v| v / f.strs[an]));
        let _ = s;
        let d: [f32; 4] = std::array::from_fn(|sd| {
            let base = (img * 4 + sd) * f.rm * f.a + an;
            cpu_dfl_side(&(0..f.rm).map(|r| bv[base + r * f.a]).collect::<Vec<_>>()).0
        });
        let (x1, y1, x2, y2) = (px - d[0], py - d[1], px + d[2], py + d[3]);
        let inter = (x2.min(gx2) - x1.max(gx1)).max(0.0) * (y2.min(gy2) - y1.max(gy1)).max(0.0);
        let (ap, ag) = ((x2 - x1).max(0.0) * (y2 - y1).max(0.0), (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0));
        let (tiou, z) = ((inter / ((ap + ag - inter).max(0.0) + 1e-7)).clamp(0.0, 1.0), iv[img * f.a + an]);
        let sp = if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() };
        tot += sc * f64::from(w) * f64::from(sp - z * tiou);
        grad[img * f.a + an] = (f64::from(up) * sc * f64::from(w) * f64::from(sigmoid_cpu(z) - tiou)) as f32;
    }
    (tot as f32, grad)
}

fn ref_golsd(
    f: &DetFixture,
    asg: &Assignment,
    ev: &[f32],
    fv: &[f32],
    (temp, wt, up): (f32, f32, f32),
) -> (f32, Vec<f32>) {
    let pos = f.pos_slots(asg);
    let tss = pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let (fs, bs, inv) = (
        (f.b as f64) * f64::from(wt) * f64::from(temp * temp) / (4.0 * tss),
        f64::from(up) * (f.b as f64) * f64::from(wt) * f64::from(temp) / (4.0 * tss),
        1.0 / temp,
    );
    let (mut tot, mut grad) = (0.0f64, vec![0.0f32; f.b * 4 * f.rm * f.a]);
    for (img, _, an, w) in pos {
        let mut kl = 0.0f64;
        for sd in 0..4 {
            let base = (img * 4 + sd) * f.rm * f.a + an;
            let (mut mt, mut ms) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            (0..f.rm).for_each(|r| {
                mt = mt.max(fv[base + r * f.a] * inv);
                ms = ms.max(ev[base + r * f.a] * inv);
            });
            let et: Vec<f64> = (0..f.rm).map(|r| f64::from((fv[base + r * f.a] * inv - mt).exp())).collect();
            let es: Vec<f64> = (0..f.rm).map(|r| f64::from((ev[base + r * f.a] * inv - ms).exp())).collect();
            let (st, ss) = (et.iter().sum::<f64>(), es.iter().sum::<f64>());
            let (lt, ls) = (st.ln(), ss.ln());
            for r in 0..f.rm {
                let (pt, ps) = (et[r] / st, es[r] / ss);
                if pt > 0.0 {
                    kl += pt
                        * ((f64::from(fv[base + r * f.a] * inv - mt) - lt)
                            - (f64::from(ev[base + r * f.a] * inv - ms) - ls));
                }
                grad[base + r * f.a] = (bs * f64::from(w) * (ps - pt)) as f32;
            }
        }
        tot += fs * f64::from(w) * kl;
    }
    (tot as f32, grad)
}

#[track_caller]
fn check_bad_inplace(
    dev: Device,
    (ac, ad, bd, sh): (&Tensor, &Tensor, &Tensor, [usize; 3]),
    (bat, gat, bads, delta, req_nan): (usize, usize, &[f32], f32, bool),
    stats: &Tensor,
    run: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor,
) {
    for &bad in bads {
        let mut v = f32s(ac);
        v[bat] = bad;
        let ag = leaf_vec(v, sh, dev, DType::F32);
        let lb = run(&ag, bd, stats);
        let lv = lb.item::<f32>().unwrap();
        assert!(if req_nan { lv.is_nan() } else { !lv.is_finite() });
        if req_nan || bad.is_nan() {
            assert!(f32s(lb.backward().unwrap().get(&ag).unwrap())[gat].is_nan());
        }
    }
    let mut sv = stats.to_vec::<f32>().unwrap();
    sv[6] = 1.0;
    let al = ad.detach().requires_grad_();
    let ls = run(&al, bd, &gpu_vec(sv, [12], dev, DType::F32));
    assert!(
        ls.item::<f32>().unwrap().is_nan() && f32s(ls.backward().unwrap().get(&al).unwrap())[gat].is_nan()
    );
    let bm = bd.mul_scalar(1.0).unwrap();
    let lm = run(&ad.detach().requires_grad_(), &bm, stats);
    bm.copy_from(&bd.add_scalar(delta).unwrap()).unwrap();
    assert!(lm.backward().is_err());
}

#[track_caller]
fn check_nof16(
    (ac, bc): (&Tensor, &Tensor),
    (sh, vt, gt, tag): ([usize; 3], f32, f32, &str),
    f: &DetFixture,
    rf: impl Fn(&Assignment, &[f32], &[f32]) -> (f32, Vec<f32>),
    gf: impl Fn(&Tensor, &Tensor, &Assignment, &Tensor) -> Tensor,
) {
    let Some((dnf, cnf)) = private_no_f16_dev() else { return };
    let (snf, anf) = f.run_assign(dnf);
    let (rv, rg) = rf(&anf, &f32s(&quant_f16(ac)), &f32s(&quant_f16(bc)));
    let (a16, b16) = (leaf(ac, dnf, DType::F16), to_dev(bc, dnf, DType::F16));
    let l16 = gf(&a16, &b16, &anf, &snf);
    assert!((l16.item::<f32>().unwrap() - rv).abs() < vt, "{tag}");
    let da = l16.backward().unwrap().get(&a16).unwrap().clone();
    assert_eq!(da.dtype(), DType::F16);
    close(&da, &Tensor::from_vec(rg, sh).unwrap(), gt, tag);
    assert_registered(&cnf, tag);
}

#[test]
fn detect_aux_iou_quality_and_golsd_parity_fd_f16_and_edges() {
    let _read = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let f16 = ctx.caps().shader_f16;

    // 1. iou_quality_loss parity, FD, F16 upstream, zero-gain/empty-GT/zero-pos, bg-NaN, bad/inplace, !f16.
    for &rm in &[4usize, 16, 32] {
        let f = DetFixture::new(3, rm, 100 + rm as u64);
        let (st, asg) = f.run_assign(dev);
        for &(id, bd) in dt_pairs(f16) {
            let (rv, rg) =
                ref_iou(&f, &asg, &f32s(&rounded(&f.iou_c, id)), &f32s(&rounded(&f.box_c, bd)), (1.25, 1.75));
            let (vt, gt) = if id == DType::F16 || bd == DType::F16 { (5e-3, 5e-3) } else { (1e-4, 1e-5) };
            check_aux(
                (&ctx, dev),
                (&f.iou_c, &f.box_c),
                (id, bd),
                (rv, rg, [f.b, 1, f.a]),
                (1.75, vt, gt),
                ("det_iou_fwd", "det_iou_bwd"),
                |i, b| iou_quality_loss(i, b, &asg, &st, 1.25).unwrap(),
            );
        }
    }
    let f = DetFixture::new(2, 8, 202);
    let ((st, asg), (bd, id)) =
        (f.run_assign(dev), (f.box_c.to_device(dev).unwrap(), f.iou_c.to_device(dev).unwrap()));
    grad_check_with(
        |v| iou_quality_loss(&v[0].to_device(dev)?, &bd, &asg, &st, 1.5)?.to_device(Device::Cpu),
        std::slice::from_ref(&f.iou_c),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 17 },
    )
    .unwrap();
    let il = id.detach().requires_grad_();
    let lc = iou_quality_loss(&il, &bd, &asg, &st, 1.5).unwrap();
    assert!(matches!(lc.backward_with(&Tensor::scalar(1.0f32)), Err(CoreError::DeviceMismatch { .. })));
    if f16 {
        let g32 = lc.backward_with(&Tensor::scalar(2.5f32).to_device(dev).unwrap()).unwrap();
        let il2 = id.detach().requires_grad_();
        let g16 = iou_quality_loss(&il2, &bd, &asg, &st, 1.5)
            .unwrap()
            .backward_with(&to_dev(&Tensor::scalar(2.5f32), dev, DType::F16))
            .unwrap();
        check_grad(&g16, &g32, &il2, &il, 1e-5, 1e-5, "iou f16 up");
    }
    let mut ni = f32s(&f.iou_c);
    ni[0] = f32::NAN;
    let nig = leaf_vec(ni, [f.b, 1, f.a], dev, DType::F32);
    assert_zero_lg(&iou_quality_loss(&nig, &bd, &asg, &st, 0.0).unwrap(), &nig);
    let (ste, asge) = f.assign(dev, &vec![ImageGt::default(); f.b]);
    let ile = id.detach().requires_grad_();
    assert_zero_lg(&iou_quality_loss(&ile, &bd, &asge, &ste, 1.0).unwrap(), &ile);
    let (fb, fl) = ([[1000.0f32, 1000.0, 1020.0, 1020.0]], [0u32]);
    let (stf, asgf) = f.assign(dev, &vec![ImageGt { boxes: &fb, labels: &fl, ..Default::default() }; f.b]);
    let ilf = nig.detach().requires_grad_();
    assert_zero_lg(&iou_quality_loss(&ilf, &bd, &asgf, &stf, 1.0).unwrap(), &ilf);
    let pos = f.pos_slots(&asg);
    let pidx = pos[0].0 * f.a + pos[0].2;
    let bgidx = (0..f.b * f.a).find(|&i| !pos.iter().any(|p| p.0 * f.a + p.2 == i)).unwrap();
    let mut bgv = f32s(&f.iou_c);
    bgv[bgidx] = f32::NAN;
    let bgi = leaf_vec(bgv, [f.b, 1, f.a], dev, DType::F32);
    let lbg = iou_quality_loss(&bgi, &bd, &asg, &st, 1.0).unwrap();
    assert!(
        lbg.item::<f32>().unwrap().is_finite()
            && f32s(lbg.backward().unwrap().get(&bgi).unwrap()).iter().all(|v| v.is_finite())
    );
    check_bad_inplace(
        dev,
        (&f.iou_c, &id, &bd, [f.b, 1, f.a]),
        (pidx, pidx, &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 0.5, false),
        &st,
        |a, b, s| iou_quality_loss(a, b, &asg, s, 1.0).unwrap(),
    );
    check_nof16(
        (&f.iou_c, &f.box_c),
        ([f.b, 1, f.a], 5e-3, 5e-3, "iou !f16"),
        &f,
        |a, iq, bq| ref_iou(&f, a, iq, bq, (1.0, 1.0)),
        |i, b, a, s| iou_quality_loss(i, b, a, s, 1.0).unwrap(),
    );

    // 2. go_lsd_loss parity, identical=0, FD, zero-weight/invalid/empty-GT, extremes, bad/inplace, !f16.
    for &(rm, temp) in &[(4usize, 1.0f32), (16, 2.0), (32, 4.0)] {
        let fg = DetFixture::new(3, rm, 300 + rm as u64);
        let (stg, asgg) = fg.run_assign(dev);
        for &(ed, fd) in dt_pairs(f16) {
            let (rv, rg) = ref_golsd(
                &fg,
                &asgg,
                &f32s(&rounded(&fg.early_c, ed)),
                &f32s(&rounded(&fg.box_c, fd)),
                (temp, 0.75, 1.5),
            );
            let (vt, gt) = if ed == DType::F16 || fd == DType::F16 { (1e-2, 5e-3) } else { (2e-4, 2e-5) };
            check_aux(
                (&ctx, dev),
                (&fg.early_c, &fg.box_c),
                (ed, fd),
                (rv, rg, [fg.b, 4 * rm, fg.a]),
                (1.5, vt, gt),
                ("det_golsd_fwd", "det_golsd_bwd"),
                |e, fin| go_lsd_loss(e, fin, &asgg, &stg, temp, 0.75).unwrap(),
            );
        }
    }
    let fg = DetFixture::new(2, 8, 404);
    let ((stg, asgg), (find, ed)) =
        (fg.run_assign(dev), (fg.box_c.to_device(dev).unwrap(), fg.early_c.to_device(dev).unwrap()));
    let sl = find.detach().requires_grad_();
    let ls = go_lsd_loss(&sl, &find, &asgg, &stg, 2.0, 0.5).unwrap();
    assert!(
        ls.item::<f32>().unwrap().abs() < 1e-5
            && f32s(ls.backward().unwrap().get(&sl).unwrap()).iter().all(|v| v.abs() < 1e-5)
    );
    grad_check_with(
        |v| go_lsd_loss(&v[0].to_device(dev)?, &find, &asgg, &stg, 2.0, 0.6)?.to_device(Device::Cpu),
        std::slice::from_ref(&fg.early_c),
        &GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 28, seed: 29 },
    )
    .unwrap();
    let el0 = ed.detach().requires_grad_();
    assert_zero_lg(&go_lsd_loss(&el0, &find, &asgg, &stg, 2.0, 0.0).unwrap(), &el0);
    for (t, w) in [(0.0f32, 0.5f32), (2e6, 0.5), (2.0, -0.1)] {
        assert!(go_lsd_loss(&el0, &find, &asgg, &stg, t, w).is_err());
    }
    let (ste2, asge2) = fg.assign(dev, &vec![ImageGt::default(); fg.b]);
    let ele = ed.detach().requires_grad_();
    assert_zero_lg(&go_lsd_loss(&ele, &find, &asge2, &ste2, 2.0, 0.5).unwrap(), &ele);

    let posg = fg.pos_slots(&asgg);
    let pb = (posg[0].0 * 4 * fg.rm) * fg.a + posg[0].2;
    let bgan = (0..fg.a).find(|&an| !posg.iter().any(|p| p.0 == 0 && p.2 == an)).unwrap();
    let (mut exe, mut exf) = (f32s(&fg.early_c), f32s(&fg.box_c));
    (exe[pb], exe[pb + fg.a], exf[pb], exf[pb + fg.a], exe[bgan]) =
        (500.0, f32::NEG_INFINITY, 500.0, f32::NEG_INFINITY, f32::NAN);
    let exeg = leaf_vec(exe, [fg.b, 4 * fg.rm, fg.a], dev, DType::F32);
    let lex =
        go_lsd_loss(&exeg, &gpu_vec(exf, [fg.b, 4 * fg.rm, fg.a], dev, DType::F32), &asgg, &stg, 2.0, 0.5)
            .unwrap();
    assert!(
        lex.item::<f32>().unwrap().is_finite()
            && f32s(lex.backward().unwrap().get(&exeg).unwrap()).iter().all(|v| v.is_finite())
    );
    check_bad_inplace(
        dev,
        (&fg.early_c, &ed, &find, [fg.b, 4 * fg.rm, fg.a]),
        (pb + 2 * fg.a, pb, &[f32::NAN, f32::INFINITY], 0.25, true),
        &stg,
        |e, fin, s| go_lsd_loss(e, fin, &asgg, s, 2.0, 0.5).unwrap(),
    );
    check_nof16(
        (&fg.early_c, &fg.box_c),
        ([fg.b, 4 * fg.rm, fg.a], 1e-2, 5e-3, "golsd !f16"),
        &fg,
        |a, eq, fq| ref_golsd(&fg, a, eq, fq, (2.0, 0.5, 1.0)),
        |e, fin, a, s| go_lsd_loss(e, fin, a, s, 2.0, 0.5).unwrap(),
    );
    assert_registered(&ctx, "detect_aux");
}
