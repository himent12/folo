//! Integration tests for fused GPU auxiliary detection losses directly on `folo_gpu::detect::Assignment`:
//! `iou_quality_loss` and `go_lsd_loss` (parity across `F32`/`F16`/mixed/`!shader_f16`, FD grad check,
//! detached targets, zero gain/weight/GTs/positives, extreme logits, `NaN`/`±Inf`, `STATS[6] != 0`,
//! `ModifiedInPlace`, dispatch counts, and precompile registry coverage).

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
    reg_max: usize,
    pts: Vec<[f32; 2]>,
    strides: Vec<f32>,
    gt_boxes: Vec<Vec<[f32; 4]>>,
    gt_labels: Vec<Vec<u32>>,
    box_cpu: Tensor,
    cls_cpu: Tensor,
    iou_cpu: Tensor,
    early_cpu: Tensor,
}

impl DetFixture {
    fn new(b: usize, reg_max: usize, seed: u64) -> Self {
        let (pts, strides) = make_grid_anchors(64, &[8, 16, 32]);
        let (a, nc, mut rng) = (pts.len(), 3usize, Rng::seed(seed));
        let box_cpu = Tensor::randn([b, 4 * reg_max, a], 0.0, 1.1, &mut rng);
        let cls_cpu = Tensor::randn([b, nc, a], -0.5, 1.0, &mut rng);
        let iou_cpu = Tensor::randn([b, 1, a], 0.0, 1.3, &mut rng);
        let early_cpu = Tensor::randn([b, 4 * reg_max, a], 0.0, 1.2, &mut rng);
        let (mut gt_boxes, mut gt_labels) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for img in 0..b {
            if img % 3 == 2 {
                gt_boxes.push(Vec::new());
                gt_labels.push(Vec::new());
            } else {
                gt_boxes.push(vec![[4.0, 6.0, 44.0, 46.0], [20.0, 16.0, 60.0, 58.0]]);
                gt_labels.push(vec![img as u32 % nc as u32, (img as u32 + 1) % nc as u32]);
            }
        }
        Self { b, a, reg_max, pts, strides, gt_boxes, gt_labels, box_cpu, cls_cpu, iou_cpu, early_cpu }
    }

    fn assign_with(&self, dev: Device, gts: &[ImageGt<'_>]) -> (Tensor, Assignment) {
        let (bx, cl) = (self.box_cpu.to_device(dev).unwrap(), self.cls_cpu.to_device(dev).unwrap());
        let anc = AnchorTable { points: &self.pts, strides: &self.strides };
        let (loss, asg) =
            detection_loss_with_assignment(&bx, &cl, &anc, gts, &loss_settings(self.reg_max, 4, false))
                .unwrap();
        (loss.stats, asg)
    }

    fn run_assign(&self, dev: Device) -> (Tensor, Assignment) {
        let gts: Vec<_> = self
            .gt_boxes
            .iter()
            .zip(&self.gt_labels)
            .map(|(boxes, labels)| ImageGt { boxes, labels, weights: None })
            .collect();
        self.assign_with(dev, &gts)
    }

    fn positive_slots(&self, asg: &Assignment) -> Vec<(usize, usize, usize, f32)> {
        let (picks, slots, g, k) =
            (asg.picks.to_vec::<u32>().unwrap(), asg.slots.to_vec::<u32>().unwrap(), asg.desc.g, asg.desc.k);
        (0..asg.desc.slots())
            .filter(|&s| slots[2 * s + 1] == 1)
            .map(|s| ((s / k) / g, (s / k) % g, picks[3 * s] as usize, f32::from_bits(slots[2 * s])))
            .collect()
    }
}

fn dtype_pairs(has_f16: bool) -> &'static [(DType, DType)] {
    if has_f16 {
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

fn with_bad_stats6(stats: &Tensor, dev: Device) -> Tensor {
    let mut v = stats.to_vec::<f32>().unwrap();
    v[6] = 1.0;
    gpu_vec(v, [12], dev, DType::F32)
}

#[track_caller]
fn assert_zero_loss_and_grad(loss: &Tensor, leaf_t: &Tensor, label: &str) {
    assert_eq!(loss.item::<f32>().unwrap(), 0.0, "{label} loss");
    assert_all_zero(loss.backward().unwrap().get(leaf_t).unwrap(), label);
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn check_aux_pair(
    (ctx, dev): (&GpuContext, Device),
    (a_cpu, b_cpu): (&Tensor, &Tensor),
    (a_dt, b_dt): (DType, DType),
    (rv, rg, g_shape): (f32, Vec<f32>, [usize; 3]),
    (up, vtol, gtol): (f32, f32, f32),
    (fwd_k, bwd_k, tag): (&str, &str, &str),
    run: impl Fn(&Tensor, &Tensor) -> Tensor,
) {
    let (ag, bg) = (leaf(a_cpu, dev, a_dt), leaf(b_cpu, dev, b_dt));
    let all_f32 = (a_dt, b_dt) == (DType::F32, DType::F32);
    let loss = if all_f32 {
        assert_ops(ctx, &[fwd_k, "det_aux_reduce"], tag, || run(&ag, &bg))
    } else {
        run(&ag, &bg)
    };
    assert_eq!(loss.dtype(), DType::F32);
    let got_v = loss.item::<f32>().unwrap();
    assert!((got_v - rv).abs() <= vtol + 1e-3 * rv.abs(), "{tag}: {got_v} vs {rv}");
    let (grads, bwd_ops) =
        trace_ops(ctx, || loss.backward_with(&Tensor::scalar(up).to_device(dev).unwrap()).unwrap());
    assert!(grads.get(&bg).is_none());
    let da = grads.get(&ag).unwrap();
    assert_eq!(da.dtype(), a_dt);
    if all_f32 {
        assert!(bwd_ops.iter().any(|o| o.name == bwd_k));
    }
    close(da, &Tensor::from_vec(rg, g_shape).unwrap(), gtol, tag);
}

fn ref_iou_quality(
    f: &DetFixture,
    asg: &Assignment,
    iou_v: &[f32],
    box_v: &[f32],
    (gain, up): (f32, f32),
) -> (f32, Vec<f32>) {
    let pos = f.positive_slots(asg);
    let scale = (f.b as f64) * f64::from(gain) / pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let (mut total, mut grad) = (0.0f64, vec![0.0f32; f.b * f.a]);
    for (img, gt_i, an, w) in pos {
        let (s, [px, py], gt) = (f.strides[an], f.pts[an], f.gt_boxes[img][gt_i]);
        let (gx1, gy1, gx2, gy2) = (gt[0] / s, gt[1] / s, gt[2] / s, gt[3] / s);
        let ltrb: [f32; 4] = std::array::from_fn(|side| {
            let base = (img * 4 + side) * f.reg_max * f.a + an;
            cpu_dfl_side(&(0..f.reg_max).map(|r| box_v[base + r * f.a]).collect::<Vec<_>>()).0
        });
        let (pd_x1, pd_y1, pd_x2, pd_y2) = (px - ltrb[0], py - ltrb[1], px + ltrb[2], py + ltrb[3]);
        let inter = (pd_x2.min(gx2) - pd_x1.max(gx1)).max(0.0) * (pd_y2.min(gy2) - pd_y1.max(gy1)).max(0.0);
        let (ap, ag) = (
            (pd_x2 - pd_x1).max(0.0) * (pd_y2 - pd_y1).max(0.0),
            (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0),
        );
        let tiou = (inter / ((ap + ag - inter).max(0.0) + 1e-7)).clamp(0.0, 1.0);
        let z = iou_v[img * f.a + an];
        let sp = if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() };
        total += scale * f64::from(w) * f64::from(sp - z * tiou);
        grad[img * f.a + an] =
            (f64::from(up) * scale * f64::from(w) * f64::from(sigmoid_cpu(z) - tiou)) as f32;
    }
    (total as f32, grad)
}

fn ref_golsd(
    f: &DetFixture,
    asg: &Assignment,
    early_v: &[f32],
    final_v: &[f32],
    (temp, weight, up): (f32, f32, f32),
) -> (f32, Vec<f32>) {
    let pos = f.positive_slots(asg);
    let tss = pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let (fwd_s, bwd_s, inv_t) = (
        (f.b as f64) * f64::from(weight) * f64::from(temp * temp) / (4.0 * tss),
        f64::from(up) * (f.b as f64) * f64::from(weight) * f64::from(temp) / (4.0 * tss),
        1.0 / temp,
    );
    let (mut total, mut grad) = (0.0f64, vec![0.0f32; f.b * 4 * f.reg_max * f.a]);
    for (img, _, an, w) in pos {
        let mut kl = 0.0f64;
        for side in 0..4 {
            let base = (img * 4 + side) * f.reg_max * f.a + an;
            let (mut mt, mut ms) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for r in 0..f.reg_max {
                (mt, ms) = (mt.max(final_v[base + r * f.a] * inv_t), ms.max(early_v[base + r * f.a] * inv_t));
            }
            let et: Vec<f64> =
                (0..f.reg_max).map(|r| f64::from((final_v[base + r * f.a] * inv_t - mt).exp())).collect();
            let es: Vec<f64> =
                (0..f.reg_max).map(|r| f64::from((early_v[base + r * f.a] * inv_t - ms).exp())).collect();
            let (st, ss) = (et.iter().sum::<f64>(), es.iter().sum::<f64>());
            let (lt, ls) = (st.ln(), ss.ln());
            for r in 0..f.reg_max {
                let (pt, ps) = (et[r] / st, es[r] / ss);
                if pt > 0.0 {
                    kl += pt
                        * ((f64::from(final_v[base + r * f.a] * inv_t - mt) - lt)
                            - (f64::from(early_v[base + r * f.a] * inv_t - ms) - ls));
                }
                grad[base + r * f.a] = (bwd_s * f64::from(w) * (ps - pt)) as f32;
            }
        }
        total += fwd_s * f64::from(w) * kl;
    }
    (total as f32, grad)
}

#[test]
fn detect_aux_iou_quality_parity_fd_f16_no_f16_and_edges() {
    let _read = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let has_f16 = ctx.caps().shader_f16;

    // 1. Parity across reg_max in {4, 16, 32}, B = 3 (with empty image), F32 / F16 / mixed.
    for &rm in &[4usize, 16, 32] {
        let f = DetFixture::new(3, rm, 100 + rm as u64);
        let (stats, asg) = f.run_assign(dev);
        assert!(!f.positive_slots(&asg).is_empty(), "rm={rm}: expected positives");
        for &(i_dt, b_dt) in dtype_pairs(has_f16) {
            let (rv, rg) = ref_iou_quality(
                &f,
                &asg,
                &f32s(&rounded(&f.iou_cpu, i_dt)),
                &f32s(&rounded(&f.box_cpu, b_dt)),
                (1.25, 1.75),
            );
            let (vt, gt) = if i_dt == DType::F16 || b_dt == DType::F16 { (5e-3, 5e-3) } else { (1e-4, 1e-5) };
            check_aux_pair(
                (&ctx, dev),
                (&f.iou_cpu, &f.box_cpu),
                (i_dt, b_dt),
                (rv, rg, [f.b, 1, f.a]),
                (1.75, vt, gt),
                ("det_iou_fwd", "det_iou_bwd", &format!("iou rm={rm} {i_dt:?}/{b_dt:?}")),
                |i, b| iou_quality_loss(i, b, &asg, &stats, 1.25).unwrap(),
            );
        }
    }

    // 2. Finite-difference grad_check_with on F32 GPU + F16 upstream grad + CPU device mismatch.
    let f = DetFixture::new(2, 8, 202);
    let (stats, asg) = f.run_assign(dev);
    let (box_d, iou_d) = (f.box_cpu.to_device(dev).unwrap(), f.iou_cpu.to_device(dev).unwrap());
    grad_check_with(
        |v| iou_quality_loss(&v[0].to_device(dev)?, &box_d, &asg, &stats, 1.5)?.to_device(Device::Cpu),
        std::slice::from_ref(&f.iou_cpu),
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 17 },
    )
    .unwrap();

    let iou_leaf = iou_d.detach().requires_grad_();
    let l_check = iou_quality_loss(&iou_leaf, &box_d, &asg, &stats, 1.5).unwrap();
    assert!(matches!(l_check.backward_with(&Tensor::scalar(1.0f32)), Err(CoreError::DeviceMismatch { .. })));
    if has_f16 {
        let g32 = l_check.backward_with(&Tensor::scalar(2.5f32).to_device(dev).unwrap()).unwrap();
        let iou_leaf2 = iou_d.detach().requires_grad_();
        let g16 = iou_quality_loss(&iou_leaf2, &box_d, &asg, &stats, 1.5)
            .unwrap()
            .backward_with(&to_dev(&Tensor::scalar(2.5f32), dev, DType::F16))
            .unwrap();
        check_grad(&g16, &g32, &iou_leaf2, &iou_leaf, 1e-5, 1e-5, "iou f16 upstream");
    }

    // 3. gain == 0.0, slots == 0, and slots > 0 with 0 positives.
    let mut nan_iou = f32s(&f.iou_cpu);
    nan_iou[0] = f32::NAN;
    let nan_iou_g = leaf_vec(nan_iou, [f.b, 1, f.a], dev, DType::F32);
    assert_zero_loss_and_grad(
        &iou_quality_loss(&nan_iou_g, &box_d, &asg, &stats, 0.0).unwrap(),
        &nan_iou_g,
        "iou gain=0",
    );

    let (st_e, asg_e) = f.assign_with(dev, &vec![ImageGt { boxes: &[], labels: &[], weights: None }; f.b]);
    assert_eq!(asg_e.desc.slots(), 0);
    let il_e = iou_d.detach().requires_grad_();
    assert_zero_loss_and_grad(
        &iou_quality_loss(&il_e, &box_d, &asg_e, &st_e, 1.0).unwrap(),
        &il_e,
        "iou empty GTs",
    );

    let (far_b, far_l) = ([[1000.0f32, 1000.0, 1020.0, 1020.0]], [0u32]);
    let (st_far, asg_far) =
        f.assign_with(dev, &vec![ImageGt { boxes: &far_b, labels: &far_l, weights: None }; f.b]);
    assert!(asg_far.desc.slots() > 0 && f.positive_slots(&asg_far).is_empty());
    let il_f = nan_iou_g.detach().requires_grad_();
    assert_zero_loss_and_grad(
        &iou_quality_loss(&il_f, &box_d, &asg_far, &st_far, 1.0).unwrap(),
        &il_f,
        "iou zero pos",
    );

    // 4. NaN / ±Inf propagation, STATS[6] != 0, ModifiedInPlace.
    let pos = f.positive_slots(&asg);
    let p_idx = pos[0].0 * f.a + pos[0].2;
    let bg_idx = (0..f.b * f.a).find(|&i| !pos.iter().any(|p| p.0 * f.a + p.2 == i)).unwrap();

    let mut bg_vec = f32s(&f.iou_cpu);
    bg_vec[bg_idx] = f32::NAN;
    let bg_iou = leaf_vec(bg_vec, [f.b, 1, f.a], dev, DType::F32);
    let l_bg = iou_quality_loss(&bg_iou, &box_d, &asg, &stats, 1.0).unwrap();
    assert!(
        l_bg.item::<f32>().unwrap().is_finite()
            && f32s(l_bg.backward().unwrap().get(&bg_iou).unwrap()).iter().all(|v| v.is_finite())
    );

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut pv = f32s(&f.iou_cpu);
        pv[p_idx] = bad;
        let pi = leaf_vec(pv, [f.b, 1, f.a], dev, DType::F32);
        let lb = iou_quality_loss(&pi, &box_d, &asg, &stats, 1.0).unwrap();
        assert!(!lb.item::<f32>().unwrap().is_finite());
        if bad.is_nan() {
            assert!(f32s(lb.backward().unwrap().get(&pi).unwrap())[p_idx].is_nan());
        }
    }

    let pi_s = iou_d.detach().requires_grad_();
    let ls = iou_quality_loss(&pi_s, &box_d, &asg, &with_bad_stats6(&stats, dev), 1.0).unwrap();
    assert!(
        ls.item::<f32>().unwrap().is_nan()
            && f32s(ls.backward().unwrap().get(&pi_s).unwrap())[p_idx].is_nan()
    );

    let box_mut = box_d.mul_scalar(1.0).unwrap();
    let lm = iou_quality_loss(&iou_d.detach().requires_grad_(), &box_mut, &asg, &stats, 1.0).unwrap();
    box_mut.copy_from(&box_d.add_scalar(0.5).unwrap()).unwrap();
    assert!(lm.backward().is_err());
    assert_registered(&ctx, "detect_aux iou");

    // 5. !shader_f16 fallback.
    check_aux_nof16(
        (&f.iou_cpu, &f.box_cpu),
        ([f.b, 1, f.a], 5e-3, 5e-3, "iou !shader_f16"),
        &f,
        |asg, iq, bq| ref_iou_quality(&f, asg, iq, bq, (1.0, 1.0)),
        |i, b, asg, st| iou_quality_loss(i, b, asg, st, 1.0).unwrap(),
    );
}

#[track_caller]
fn check_aux_nof16(
    (a_cpu, b_cpu): (&Tensor, &Tensor),
    (shape, vtol, gtol, tag): ([usize; 3], f32, f32, &str),
    f: &DetFixture,
    ref_fn: impl Fn(&Assignment, &[f32], &[f32]) -> (f32, Vec<f32>),
    run_fn: impl Fn(&Tensor, &Tensor, &Assignment, &Tensor) -> Tensor,
) {
    let Some((dev_nf, ctx_nf)) = private_no_f16_dev() else { return };
    assert!(!ctx_nf.caps().shader_f16);
    let (st_nf, asg_nf) = f.run_assign(dev_nf);
    let (rv, rg) = ref_fn(&asg_nf, &f32s(&quant_f16(a_cpu)), &f32s(&quant_f16(b_cpu)));
    let (a16, b16) = (leaf(a_cpu, dev_nf, DType::F16), to_dev(b_cpu, dev_nf, DType::F16));
    let l16 = run_fn(&a16, &b16, &asg_nf, &st_nf);
    assert!((l16.item::<f32>().unwrap() - rv).abs() < vtol, "{tag} val");
    let da = l16.backward().unwrap().get(&a16).unwrap().clone();
    assert_eq!(da.dtype(), DType::F16);
    close(&da, &Tensor::from_vec(rg, shape).unwrap(), gtol, tag);
    assert_registered(&ctx_nf, tag);
}

#[test]
fn detect_aux_golsd_parity_fd_f16_extremes_and_edges() {
    let _read = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let has_f16 = ctx.caps().shader_f16;

    // 1. Parity across reg_max in {4, 16, 32}, temperatures, and F32 / F16 / mixed.
    for &(rm, temp) in &[(4usize, 1.0f32), (16, 2.0), (32, 4.0)] {
        let f = DetFixture::new(3, rm, 300 + rm as u64);
        let (stats, asg) = f.run_assign(dev);
        assert!(!f.positive_slots(&asg).is_empty(), "rm={rm}: expected positives");
        for &(e_dt, f_dt) in dtype_pairs(has_f16) {
            let (rv, rg) = ref_golsd(
                &f,
                &asg,
                &f32s(&rounded(&f.early_cpu, e_dt)),
                &f32s(&rounded(&f.box_cpu, f_dt)),
                (temp, 0.75, 1.5),
            );
            let (vt, gt) = if e_dt == DType::F16 || f_dt == DType::F16 { (1e-2, 5e-3) } else { (2e-4, 2e-5) };
            check_aux_pair(
                (&ctx, dev),
                (&f.early_cpu, &f.box_cpu),
                (e_dt, f_dt),
                (rv, rg, [f.b, 4 * rm, f.a]),
                (1.5, vt, gt),
                ("det_golsd_fwd", "det_golsd_bwd", &format!("golsd rm={rm} {e_dt:?}/{f_dt:?}")),
                |e, fin| go_lsd_loss(e, fin, &asg, &stats, temp, 0.75).unwrap(),
            );
        }
    }

    // 2. Identical logits -> 0 loss & 0 grad; FD grad_check_with on F32 GPU.
    let f = DetFixture::new(2, 8, 404);
    let (stats, asg) = f.run_assign(dev);
    let (final_d, early_d) = (f.box_cpu.to_device(dev).unwrap(), f.early_cpu.to_device(dev).unwrap());
    let same_leaf = final_d.detach().requires_grad_();
    let l_same = go_lsd_loss(&same_leaf, &final_d, &asg, &stats, 2.0, 0.5).unwrap();
    assert!(
        l_same.item::<f32>().unwrap().abs() < 1e-5
            && f32s(l_same.backward().unwrap().get(&same_leaf).unwrap()).iter().all(|v| v.abs() < 1e-5)
    );

    grad_check_with(
        |v| go_lsd_loss(&v[0].to_device(dev)?, &final_d, &asg, &stats, 2.0, 0.6)?.to_device(Device::Cpu),
        std::slice::from_ref(&f.early_cpu),
        &GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 28, seed: 29 },
    )
    .unwrap();

    // 3. weight == 0.0, invalid temp/weight, 0 GTs.
    let el0 = early_d.detach().requires_grad_();
    assert_zero_loss_and_grad(
        &go_lsd_loss(&el0, &final_d, &asg, &stats, 2.0, 0.0).unwrap(),
        &el0,
        "golsd weight=0",
    );
    for (t, w) in [(0.0f32, 0.5f32), (2e6, 0.5), (2.0, -0.1)] {
        assert!(go_lsd_loss(&el0, &final_d, &asg, &stats, t, w).is_err());
    }
    let (st_e, asg_e) = f.assign_with(dev, &vec![ImageGt { boxes: &[], labels: &[], weights: None }; f.b]);
    let el_e = early_d.detach().requires_grad_();
    assert_zero_loss_and_grad(
        &go_lsd_loss(&el_e, &final_d, &asg_e, &st_e, 2.0, 0.5).unwrap(),
        &el_e,
        "golsd empty GTs",
    );

    // 4. Extreme logits, NaN/+Inf propagation, STATS[6]!=0, ModifiedInPlace.
    let pos = f.positive_slots(&asg);
    let p_base = (pos[0].0 * 4 * f.reg_max) * f.a + pos[0].2;
    let bg_an = (0..f.a).find(|&an| !pos.iter().any(|p| p.0 == 0 && p.2 == an)).unwrap();

    let (mut ex_e, mut ex_f) = (f32s(&f.early_cpu), f32s(&f.box_cpu));
    (ex_e[p_base], ex_e[p_base + f.a], ex_f[p_base], ex_f[p_base + f.a], ex_e[bg_an]) =
        (500.0, f32::NEG_INFINITY, 500.0, f32::NEG_INFINITY, f32::NAN);
    let (ex_eg, ex_fg) = (
        leaf_vec(ex_e, [f.b, 4 * f.reg_max, f.a], dev, DType::F32),
        gpu_vec(ex_f, [f.b, 4 * f.reg_max, f.a], dev, DType::F32),
    );
    let l_ex = go_lsd_loss(&ex_eg, &ex_fg, &asg, &stats, 2.0, 0.5).unwrap();
    assert!(
        l_ex.item::<f32>().unwrap().is_finite()
            && f32s(l_ex.backward().unwrap().get(&ex_eg).unwrap()).iter().all(|v| v.is_finite())
    );

    for bad in [f32::NAN, f32::INFINITY] {
        let mut bv = f32s(&f.early_cpu);
        bv[p_base + 2 * f.a] = bad;
        let bg = leaf_vec(bv, [f.b, 4 * f.reg_max, f.a], dev, DType::F32);
        let lb = go_lsd_loss(&bg, &final_d, &asg, &stats, 2.0, 0.5).unwrap();
        assert!(
            lb.item::<f32>().unwrap().is_nan()
                && f32s(lb.backward().unwrap().get(&bg).unwrap())[p_base].is_nan()
        );
    }

    let es = early_d.detach().requires_grad_();
    let ls = go_lsd_loss(&es, &final_d, &asg, &with_bad_stats6(&stats, dev), 2.0, 0.5).unwrap();
    assert!(
        ls.item::<f32>().unwrap().is_nan() && f32s(ls.backward().unwrap().get(&es).unwrap())[p_base].is_nan()
    );

    let final_mut = final_d.mul_scalar(1.0).unwrap();
    let lm = go_lsd_loss(&early_d.detach().requires_grad_(), &final_mut, &asg, &stats, 2.0, 0.5).unwrap();
    final_mut.copy_from(&final_d.add_scalar(0.25).unwrap()).unwrap();
    assert!(lm.backward().is_err());
    assert_registered(&ctx, "detect_aux golsd");

    // 5. !shader_f16 fallback.
    check_aux_nof16(
        (&f.early_cpu, &f.box_cpu),
        ([f.b, 4 * f.reg_max, f.a], 1e-2, 5e-3, "golsd !shader_f16"),
        &f,
        |asg, eq, fq| ref_golsd(&f, asg, eq, fq, (2.0, 0.5, 1.0)),
        |e, fin, asg, st| go_lsd_loss(e, fin, asg, st, 2.0, 0.5).unwrap(),
    );
}
