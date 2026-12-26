//! Integration tests for fused GPU auxiliary detection losses directly on `folo_gpu::detect::Assignment`:
//! - `iou_quality_loss`: scalar reference parity (`F32`, `F16`, mixed, `!shader_f16`), FD grad check,
//!   detached `box_raw`, `gain = 0`, 0 GTs / 0 positives, `F16` upstream grad, `NaN`/`±Inf`,
//!   `STATS[6] != 0`, `ModifiedInPlace`, dispatch count, and precompile registry coverage.
//! - `go_lsd_loss`: scalar reference parity (`F32`, `F16`, mixed, `!shader_f16`), FD grad check,
//!   detached `final_box_raw`, identical logits, `weight = 0`, 0 GTs / 0 positives, extreme logits,
//!   `NaN`/`±Inf`, `STATS[6] != 0`, `ModifiedInPlace`, dispatch count, and precompile registry coverage.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Tensor};
use folo_gpu::detect::{
    AnchorTable, Assignment, BoxLossKind, ClsLossKind, ImageGt, LossSettings, TalSettings,
    detection_loss_with_assignment, go_lsd_loss, iou_quality_loss,
};

use crate::{
    TEST_LOCK, assert_close, assert_registered, f32s, private_no_f16_dev, quant_f16, shared_gpu_locked,
    trace_ops,
};

fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn default_loss_settings(reg_max: usize) -> LossSettings {
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk: 4,
            topk2: None,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free: false,
            nwd_weight: 0.0,
            stal_min_px: 0.0,
        },
        mal_gamma: 0.0,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: 0.0,
        dfl_crps_weight: 0.0,
    }
}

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
        let mut pts = Vec::new();
        let mut strides = Vec::new();
        for &(grid, s) in &[(8usize, 8.0f32), (4, 16.0), (2, 32.0)] {
            for y in 0..grid {
                for x in 0..grid {
                    pts.push([x as f32 + 0.5, y as f32 + 0.5]);
                    strides.push(s);
                }
            }
        }
        let a = pts.len();
        let nc = 3usize;
        let mut rng = Rng::seed(seed);
        let box_cpu = Tensor::randn([b, 4 * reg_max, a], 0.0, 1.1, &mut rng);
        let cls_cpu = Tensor::randn([b, nc, a], -0.5, 1.0, &mut rng);
        let iou_cpu = Tensor::randn([b, 1, a], 0.0, 1.3, &mut rng);
        let early_cpu = Tensor::randn([b, 4 * reg_max, a], 0.0, 1.2, &mut rng);
        let mut gt_boxes = Vec::with_capacity(b);
        let mut gt_labels = Vec::with_capacity(b);
        for img in 0..b {
            if img % 3 == 2 {
                // Deliberately empty image in multi-image batches.
                gt_boxes.push(Vec::new());
                gt_labels.push(Vec::new());
            } else {
                gt_boxes.push(vec![[4.0, 6.0, 44.0, 46.0], [20.0, 16.0, 60.0, 58.0]]);
                gt_labels.push(vec![img as u32 % nc as u32, (img as u32 + 1) % nc as u32]);
            }
        }
        Self { b, a, reg_max, pts, strides, gt_boxes, gt_labels, box_cpu, cls_cpu, iou_cpu, early_cpu }
    }

    fn anchors(&self) -> AnchorTable<'_> {
        AnchorTable { points: &self.pts, strides: &self.strides }
    }

    fn gts(&self) -> Vec<ImageGt<'_>> {
        self.gt_boxes
            .iter()
            .zip(&self.gt_labels)
            .map(|(boxes, labels)| ImageGt { boxes, labels, weights: None })
            .collect()
    }

    fn run_assign(&self, dev: Device) -> (Tensor, Assignment) {
        let bx = self.box_cpu.to_device(dev).unwrap();
        let cx = self.cls_cpu.to_device(dev).unwrap();
        let (loss, asg) = detection_loss_with_assignment(
            &bx,
            &cx,
            &self.anchors(),
            &self.gts(),
            &default_loss_settings(self.reg_max),
        )
        .unwrap();
        (loss.stats, asg)
    }

    fn positive_slots(&self, asg: &Assignment) -> Vec<(usize, usize, usize, f32)> {
        let picks = asg.picks.to_vec::<u32>().unwrap();
        let slots = asg.slots.to_vec::<u32>().unwrap();
        let (g, k) = (asg.desc.g, asg.desc.k);
        let mut out = Vec::new();
        for s in 0..asg.desc.slots() {
            if slots[2 * s + 1] == 1 {
                let gi = s / k;
                let img = gi / g;
                let gt_i = gi % g;
                let an = picks[3 * s] as usize;
                let w = f32::from_bits(slots[2 * s]);
                out.push((img, gt_i, an, w));
            }
        }
        out
    }
}

fn ref_iou_quality(
    f: &DetFixture,
    asg: &Assignment,
    iou_vals: &[f32],
    box_vals: &[f32],
    gain: f32,
    upstream: f32,
) -> (f32, Vec<f32>) {
    let pos = f.positive_slots(asg);
    let tss = pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let scale = (f.b as f64) * f64::from(gain) / tss;
    let mut total = 0.0f64;
    let mut grad = vec![0.0f32; f.b * f.a];
    for (img, gt_i, an, w) in pos {
        let s = f.strides[an];
        let [px, py] = f.pts[an];
        let gt = f.gt_boxes[img][gt_i];
        let (gx1, gy1, gx2, gy2) = (gt[0] / s, gt[1] / s, gt[2] / s, gt[3] / s);
        let mut ltrb = [0.0f32; 4];
        for (side, out_edge) in ltrb.iter_mut().enumerate() {
            let base = (img * 4 * f.reg_max + side * f.reg_max) * f.a + an;
            let mut m = f32::NEG_INFINITY;
            for r in 0..f.reg_max {
                m = m.max(box_vals[base + r * f.a]);
            }
            let (mut z, mut e) = (0.0f32, 0.0f32);
            for r in 0..f.reg_max {
                let p = (box_vals[base + r * f.a] - m).exp();
                z += p;
                e += p * r as f32;
            }
            *out_edge = e / z;
        }
        let (pd_x1, pd_y1, pd_x2, pd_y2) = (px - ltrb[0], py - ltrb[1], px + ltrb[2], py + ltrb[3]);
        let iw = (pd_x2.min(gx2) - pd_x1.max(gx1)).max(0.0);
        let ih = (pd_y2.min(gy2) - pd_y1.max(gy1)).max(0.0);
        let inter = iw * ih;
        let area_pd = (pd_x2 - pd_x1).max(0.0) * (pd_y2 - pd_y1).max(0.0);
        let area_gt = (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0);
        let target_iou = (inter / ((area_pd + area_gt - inter).max(0.0) + 1e-7)).clamp(0.0, 1.0);
        let z = iou_vals[img * f.a + an];
        let sp = if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() };
        total += scale * f64::from(w) * f64::from(sp - z * target_iou);
        grad[img * f.a + an] =
            (f64::from(upstream) * scale * f64::from(w) * f64::from(sigmoid_f32(z) - target_iou)) as f32;
    }
    (total as f32, grad)
}

fn ref_golsd(
    f: &DetFixture,
    asg: &Assignment,
    early_vals: &[f32],
    final_vals: &[f32],
    temp: f32,
    weight: f32,
    upstream: f32,
) -> (f32, Vec<f32>) {
    let pos = f.positive_slots(asg);
    let tss = pos.iter().map(|p| f64::from(p.3)).sum::<f64>().max(1.0);
    let fwd_scale = (f.b as f64) * f64::from(weight) * f64::from(temp) * f64::from(temp) / (4.0 * tss);
    let bwd_scale = f64::from(upstream) * (f.b as f64) * f64::from(weight) * f64::from(temp) / (4.0 * tss);
    let inv_t = 1.0 / temp;
    let mut total = 0.0f64;
    let mut grad = vec![0.0f32; f.b * 4 * f.reg_max * f.a];
    for (img, _, an, w) in pos {
        let mut kl = 0.0f64;
        for side in 0..4 {
            let base = (img * 4 * f.reg_max + side * f.reg_max) * f.a + an;
            let (mut mt, mut ms) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for r in 0..f.reg_max {
                mt = mt.max(final_vals[base + r * f.a] * inv_t);
                ms = ms.max(early_vals[base + r * f.a] * inv_t);
            }
            let (mut st, mut ss) = (0.0f64, 0.0f64);
            let mut et = vec![0.0f64; f.reg_max];
            let mut es = vec![0.0f64; f.reg_max];
            for r in 0..f.reg_max {
                et[r] = f64::from((final_vals[base + r * f.a] * inv_t - mt).exp());
                es[r] = f64::from((early_vals[base + r * f.a] * inv_t - ms).exp());
                st += et[r];
                ss += es[r];
            }
            let (lt, ls) = (st.ln(), ss.ln());
            for r in 0..f.reg_max {
                let pt = et[r] / st;
                let ps = es[r] / ss;
                if pt > 0.0 {
                    let log_pt = f64::from(final_vals[base + r * f.a] * inv_t - mt) - lt;
                    let log_ps = f64::from(early_vals[base + r * f.a] * inv_t - ms) - ls;
                    kl += pt * (log_pt - log_ps);
                }
                grad[base + r * f.a] = (bwd_scale * f64::from(w) * (ps - pt)) as f32;
            }
        }
        total += fwd_scale * f64::from(w) * kl;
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
        let combos: Vec<(DType, DType)> = if has_f16 {
            vec![
                (DType::F32, DType::F32),
                (DType::F16, DType::F32),
                (DType::F16, DType::F16),
                (DType::F32, DType::F16),
            ]
        } else {
            vec![(DType::F32, DType::F32)]
        };
        for (iou_dt, box_dt) in combos {
            let eff_iou = if iou_dt == DType::F16 { quant_f16(&f.iou_cpu) } else { f.iou_cpu.clone() };
            let eff_box = if box_dt == DType::F16 { quant_f16(&f.box_cpu) } else { f.box_cpu.clone() };
            let (ref_val, ref_grad) = ref_iou_quality(
                &f,
                &asg,
                &eff_iou.to_vec::<f32>().unwrap(),
                &eff_box.to_vec::<f32>().unwrap(),
                1.25,
                1.75,
            );
            let iou_g = f.iou_cpu.to_device(dev).unwrap().to_dtype(iou_dt).unwrap().detach().requires_grad_();
            let box_g = f.box_cpu.to_device(dev).unwrap().to_dtype(box_dt).unwrap().detach().requires_grad_();
            let (loss, fwd_ops) =
                trace_ops(&ctx, || iou_quality_loss(&iou_g, &box_g, &asg, &stats, 1.25).unwrap());
            assert_eq!(loss.dtype(), DType::F32);
            if iou_dt == DType::F32 && box_dt == DType::F32 {
                let names: Vec<_> = fwd_ops.iter().map(|o| o.name).collect();
                assert_eq!(names, vec!["det_iou_fwd", "det_aux_reduce"], "unexpected fwd dispatches");
            }
            let got_val = loss.item::<f32>().unwrap();
            let vtol = if iou_dt == DType::F16 || box_dt == DType::F16 { 5e-3 } else { 1e-4 };
            assert!(
                (got_val - ref_val).abs() <= vtol + 1e-3 * ref_val.abs(),
                "rm={rm} ({iou_dt:?},{box_dt:?}): {got_val} vs {ref_val}"
            );

            let up = Tensor::scalar(1.75f32).to_device(dev).unwrap();
            let (grads, bwd_ops) = trace_ops(&ctx, || loss.backward_with(&up).unwrap());
            assert!(grads.get(&box_g).is_none(), "box_raw must be strictly detached");
            let d_iou = grads.get(&iou_g).unwrap();
            assert_eq!(d_iou.dtype(), iou_dt);
            if iou_dt == DType::F32 && box_dt == DType::F32 {
                let names: Vec<_> = bwd_ops.iter().map(|o| o.name).collect();
                assert!(names.contains(&"det_iou_bwd"), "missing det_iou_bwd: {names:?}");
            }
            let gtol = if iou_dt == DType::F16 || box_dt == DType::F16 { 5e-3 } else { 1e-5 };
            let want_t = Tensor::from_vec(ref_grad, [f.b, 1, f.a]).unwrap();
            assert_close(d_iou, &want_t, gtol, gtol, &format!("iou rm={rm} {iou_dt:?}/{box_dt:?}"));
        }
    }

    // 2. Finite-difference grad_check_with on F32 GPU + F16 upstream grad + CPU device mismatch.
    let f = DetFixture::new(2, 8, 202);
    let (stats, asg) = f.run_assign(dev);
    let box_d = f.box_cpu.to_device(dev).unwrap();
    let iou_d = f.iou_cpu.to_device(dev).unwrap();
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
        let l2 = iou_quality_loss(&iou_leaf2, &box_d, &asg, &stats, 1.5).unwrap();
        let g16 = l2
            .backward_with(&Tensor::scalar(2.5f32).to_device(dev).unwrap().to_dtype(DType::F16).unwrap())
            .unwrap();
        assert_close(
            g16.get(&iou_leaf2).unwrap(),
            g32.get(&iou_leaf).unwrap(),
            1e-5,
            1e-5,
            "iou f16 upstream",
        );
    }

    // 3. gain == 0.0 (even with NaN in iou_raw), slots == 0 (empty GTs), and slots > 0 with 0 positives.
    let mut nan_iou = f32s(&f.iou_cpu);
    nan_iou[0] = f32::NAN;
    let nan_iou_g =
        Tensor::from_vec(nan_iou, [f.b, 1, f.a]).unwrap().to_device(dev).unwrap().requires_grad_();
    let l0 = iou_quality_loss(&nan_iou_g, &box_d, &asg, &stats, 0.0).unwrap();
    assert_eq!(l0.item::<f32>().unwrap(), 0.0);
    let g0 = l0.backward().unwrap().get(&nan_iou_g).unwrap().to_vec::<f32>().unwrap();
    assert!(g0.iter().all(|&v| v == 0.0), "gain=0 must yield exact zero grad");

    let empty_gts = vec![ImageGt { boxes: &[], labels: &[], weights: None }; f.b];
    let (st_empty, asg_empty) = detection_loss_with_assignment(
        &box_d,
        &f.cls_cpu.to_device(dev).unwrap(),
        &f.anchors(),
        &empty_gts,
        &default_loss_settings(f.reg_max),
    )
    .unwrap();
    assert_eq!(asg_empty.desc.slots(), 0);
    let il_e = iou_d.detach().requires_grad_();
    let l_e = iou_quality_loss(&il_e, &box_d, &asg_empty, &st_empty.stats, 1.0).unwrap();
    assert_eq!(l_e.item::<f32>().unwrap(), 0.0);
    assert!(l_e.backward().unwrap().get(&il_e).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    let far_box = [[1000.0f32, 1000.0, 1020.0, 1020.0]];
    let far_lbl = [0u32];
    let far_gts = vec![ImageGt { boxes: &far_box, labels: &far_lbl, weights: None }; f.b];
    let (st_far, asg_far) = detection_loss_with_assignment(
        &box_d,
        &f.cls_cpu.to_device(dev).unwrap(),
        &f.anchors(),
        &far_gts,
        &default_loss_settings(f.reg_max),
    )
    .unwrap();
    assert!(asg_far.desc.slots() > 0 && f.positive_slots(&asg_far).is_empty());
    let il_f = nan_iou_g.detach().requires_grad_();
    let l_f = iou_quality_loss(&il_f, &box_d, &asg_far, &st_far.stats, 1.0).unwrap();
    assert_eq!(l_f.item::<f32>().unwrap(), 0.0);
    assert!(l_f.backward().unwrap().get(&il_f).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    // 4. NaN / ±Inf propagation on positive vs background anchor, and STATS[6] != 0 propagation.
    let pos = f.positive_slots(&asg);
    let (p_img, _, p_an, _) = pos[0];
    let p_idx = p_img * f.a + p_an;
    let bg_idx = (0..f.b * f.a).find(|&i| !pos.iter().any(|p| p.0 * f.a + p.2 == i)).unwrap();

    // Background NaN must NOT poison.
    let mut bg_vec = f32s(&f.iou_cpu);
    bg_vec[bg_idx] = f32::NAN;
    let bg_iou = Tensor::from_vec(bg_vec, [f.b, 1, f.a]).unwrap().to_device(dev).unwrap().requires_grad_();
    let l_bg = iou_quality_loss(&bg_iou, &box_d, &asg, &stats, 1.0).unwrap();
    assert!(l_bg.item::<f32>().unwrap().is_finite());
    assert!(
        l_bg.backward().unwrap().get(&bg_iou).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
    );

    // Positive NaN / +Inf / -Inf must propagate non-finite loss.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut pv = f32s(&f.iou_cpu);
        pv[p_idx] = bad;
        let pi = Tensor::from_vec(pv, [f.b, 1, f.a]).unwrap().to_device(dev).unwrap().requires_grad_();
        let lb = iou_quality_loss(&pi, &box_d, &asg, &stats, 1.0).unwrap();
        let lv = lb.item::<f32>().unwrap();
        assert!(!lv.is_finite(), "bad iou={bad} must produce non-finite loss, got {lv}");
        if bad.is_nan() {
            let gb = lb.backward().unwrap().get(&pi).unwrap().to_vec::<f32>().unwrap();
            assert!(gb[p_idx].is_nan(), "NaN iou must produce NaN grad");
        }
    }

    // STATS[6] != 0 -> NaN forward and NaN backward on positive slots.
    let mut bad_st_v = stats.to_vec::<f32>().unwrap();
    bad_st_v[6] = 1.0;
    let bad_st = Tensor::from_vec(bad_st_v, [12]).unwrap().to_device(dev).unwrap();
    let pi_s = iou_d.detach().requires_grad_();
    let ls = iou_quality_loss(&pi_s, &box_d, &asg, &bad_st, 1.0).unwrap();
    assert!(ls.item::<f32>().unwrap().is_nan(), "STATS[6]=1 must propagate NaN forward");
    let gs = ls.backward().unwrap().get(&pi_s).unwrap().to_vec::<f32>().unwrap();
    assert!(gs[p_idx].is_nan(), "STATS[6]=1 must propagate NaN backward");

    // ModifiedInPlace guard on box_raw.
    let box_mut = box_d.mul_scalar(1.0).unwrap();
    let pi_m = iou_d.detach().requires_grad_();
    let lm = iou_quality_loss(&pi_m, &box_mut, &asg, &stats, 1.0).unwrap();
    box_mut.copy_from(&box_d.add_scalar(0.5).unwrap()).unwrap();
    assert!(lm.backward().is_err(), "mutating box_raw before backward must fail");

    assert_registered(&ctx, "detect_aux iou");

    // 5. !shader_f16 fallback preserves F16 autograd cleanly.
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let (st_nf, asg_nf) = f.run_assign(dev_nf);
        let eff_iou = quant_f16(&f.iou_cpu);
        let eff_box = quant_f16(&f.box_cpu);
        let (rv, rg) = ref_iou_quality(
            &f,
            &asg_nf,
            &eff_iou.to_vec::<f32>().unwrap(),
            &eff_box.to_vec::<f32>().unwrap(),
            1.0,
            1.0,
        );
        let i16 =
            f.iou_cpu.to_dtype(DType::F16).unwrap().to_device(dev_nf).unwrap().detach().requires_grad_();
        let b16 = f.box_cpu.to_dtype(DType::F16).unwrap().to_device(dev_nf).unwrap();
        let l16 = iou_quality_loss(&i16, &b16, &asg_nf, &st_nf, 1.0).unwrap();
        assert!((l16.item::<f32>().unwrap() - rv).abs() < 5e-3);
        let g16 = l16.backward().unwrap();
        let di = g16.get(&i16).unwrap();
        assert_eq!(di.dtype(), DType::F16);
        assert_close(di, &Tensor::from_vec(rg, [f.b, 1, f.a]).unwrap(), 5e-3, 5e-3, "iou !shader_f16");
        assert_registered(&ctx_nf, "detect_aux iou !shader_f16");
    }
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
        let combos: Vec<(DType, DType)> = if has_f16 {
            vec![
                (DType::F32, DType::F32),
                (DType::F16, DType::F32),
                (DType::F32, DType::F16),
                (DType::F16, DType::F16),
            ]
        } else {
            vec![(DType::F32, DType::F32)]
        };
        for (e_dt, f_dt) in combos {
            let eff_e = if e_dt == DType::F16 { quant_f16(&f.early_cpu) } else { f.early_cpu.clone() };
            let eff_f = if f_dt == DType::F16 { quant_f16(&f.box_cpu) } else { f.box_cpu.clone() };
            let (ref_val, ref_grad) = ref_golsd(
                &f,
                &asg,
                &eff_e.to_vec::<f32>().unwrap(),
                &eff_f.to_vec::<f32>().unwrap(),
                temp,
                0.75,
                1.5,
            );
            let early_g =
                f.early_cpu.to_device(dev).unwrap().to_dtype(e_dt).unwrap().detach().requires_grad_();
            let final_g = f.box_cpu.to_device(dev).unwrap().to_dtype(f_dt).unwrap().detach().requires_grad_();
            let (loss, fwd_ops) =
                trace_ops(&ctx, || go_lsd_loss(&early_g, &final_g, &asg, &stats, temp, 0.75).unwrap());
            assert_eq!(loss.dtype(), DType::F32);
            if e_dt == DType::F32 && f_dt == DType::F32 {
                let names: Vec<_> = fwd_ops.iter().map(|o| o.name).collect();
                assert_eq!(names, vec!["det_golsd_fwd", "det_aux_reduce"]);
            }
            let got_val = loss.item::<f32>().unwrap();
            let vtol = if e_dt == DType::F16 || f_dt == DType::F16 { 1e-2 } else { 2e-4 };
            assert!(
                (got_val - ref_val).abs() <= vtol + 1e-3 * ref_val.abs(),
                "golsd rm={rm} T={temp} ({e_dt:?},{f_dt:?}): {got_val} vs {ref_val}"
            );

            let up = Tensor::scalar(1.5f32).to_device(dev).unwrap();
            let (grads, bwd_ops) = trace_ops(&ctx, || loss.backward_with(&up).unwrap());
            assert!(grads.get(&final_g).is_none(), "final_box_raw must receive None gradient");
            let d_early = grads.get(&early_g).unwrap();
            assert_eq!(d_early.dtype(), e_dt);
            if e_dt == DType::F32 && f_dt == DType::F32 {
                assert!(bwd_ops.iter().any(|o| o.name == "det_golsd_bwd"));
            }
            let gtol = if e_dt == DType::F16 || f_dt == DType::F16 { 5e-3 } else { 2e-5 };
            let want_t = Tensor::from_vec(ref_grad, [f.b, 4 * rm, f.a]).unwrap();
            assert_close(d_early, &want_t, gtol, gtol, &format!("golsd rm={rm} {e_dt:?}/{f_dt:?}"));
        }
    }

    // 2. Identical logits -> 0 loss & 0 grad; finite-difference grad_check_with on F32 GPU.
    let f = DetFixture::new(2, 8, 404);
    let (stats, asg) = f.run_assign(dev);
    let final_d = f.box_cpu.to_device(dev).unwrap();
    let early_d = f.early_cpu.to_device(dev).unwrap();

    let same_leaf = final_d.detach().requires_grad_();
    let l_same = go_lsd_loss(&same_leaf, &final_d, &asg, &stats, 2.0, 0.5).unwrap();
    assert!(l_same.item::<f32>().unwrap().abs() < 1e-5);
    let g_same = l_same.backward().unwrap().get(&same_leaf).unwrap().to_vec::<f32>().unwrap();
    assert!(g_same.iter().all(|v| v.abs() < 1e-5));

    grad_check_with(
        |v| go_lsd_loss(&v[0].to_device(dev)?, &final_d, &asg, &stats, 2.0, 0.6)?.to_device(Device::Cpu),
        std::slice::from_ref(&f.early_cpu),
        &GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 28, seed: 29 },
    )
    .unwrap();

    // 3. weight == 0.0, 0 GTs (slots == 0), 0 positives (slots > 0), and invalid temp/weight rejection.
    let el0 = early_d.detach().requires_grad_();
    let l0 = go_lsd_loss(&el0, &final_d, &asg, &stats, 2.0, 0.0).unwrap();
    assert_eq!(l0.item::<f32>().unwrap(), 0.0);
    assert!(l0.backward().unwrap().get(&el0).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    assert!(go_lsd_loss(&el0, &final_d, &asg, &stats, 0.0, 0.5).is_err());
    assert!(go_lsd_loss(&el0, &final_d, &asg, &stats, 2e6, 0.5).is_err());
    assert!(go_lsd_loss(&el0, &final_d, &asg, &stats, 2.0, -0.1).is_err());

    let empty_gts = vec![ImageGt { boxes: &[], labels: &[], weights: None }; f.b];
    let (st_e, asg_e) = detection_loss_with_assignment(
        &final_d,
        &f.cls_cpu.to_device(dev).unwrap(),
        &f.anchors(),
        &empty_gts,
        &default_loss_settings(f.reg_max),
    )
    .unwrap();
    let el_e = early_d.detach().requires_grad_();
    let le = go_lsd_loss(&el_e, &final_d, &asg_e, &st_e.stats, 2.0, 0.5).unwrap();
    assert_eq!(le.item::<f32>().unwrap(), 0.0);
    assert!(le.backward().unwrap().get(&el_e).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    // 4. Extreme logits (+-500, single -Inf bin guarded against 0*(-Inf)), NaN/+Inf propagation, STATS[6]!=0.
    let pos = f.positive_slots(&asg);
    let (p_img, _, p_an, _) = pos[0];
    let p_base = (p_img * 4 * f.reg_max) * f.a + p_an;
    let bg_an = (0..f.a).find(|&an| !pos.iter().any(|p| p.0 == 0 && p.2 == an)).unwrap();

    // Extreme finite logits & matched -Inf bin -> finite KL and finite grad!
    let mut ex_e = f32s(&f.early_cpu);
    let mut ex_f = f32s(&f.box_cpu);
    ex_e[p_base] = 500.0;
    ex_e[p_base + f.a] = -500.0;
    ex_f[p_base] = 500.0;
    ex_f[p_base + f.a] = f32::NEG_INFINITY;
    ex_e[p_base + f.a] = f32::NEG_INFINITY;
    // Background NaN must not poison!
    ex_e[bg_an] = f32::NAN;
    let ex_eg =
        Tensor::from_vec(ex_e, [f.b, 4 * f.reg_max, f.a]).unwrap().to_device(dev).unwrap().requires_grad_();
    let ex_fg = Tensor::from_vec(ex_f, [f.b, 4 * f.reg_max, f.a]).unwrap().to_device(dev).unwrap();
    let l_ex = go_lsd_loss(&ex_eg, &ex_fg, &asg, &stats, 2.0, 0.5).unwrap();
    assert!(l_ex.item::<f32>().unwrap().is_finite(), "extreme + matched -Inf should stay finite");
    let g_ex = l_ex.backward().unwrap().get(&ex_eg).unwrap().to_vec::<f32>().unwrap();
    assert!(g_ex.iter().all(|v| v.is_finite()), "extreme grad should stay finite");

    // NaN or +Inf on a positive slot bin -> NaN loss & NaN grad.
    for bad in [f32::NAN, f32::INFINITY] {
        let mut bv = f32s(&f.early_cpu);
        bv[p_base + 2 * f.a] = bad;
        let bg =
            Tensor::from_vec(bv, [f.b, 4 * f.reg_max, f.a]).unwrap().to_device(dev).unwrap().requires_grad_();
        let lb = go_lsd_loss(&bg, &final_d, &asg, &stats, 2.0, 0.5).unwrap();
        assert!(lb.item::<f32>().unwrap().is_nan(), "early={bad} must give NaN");
        let gb = lb.backward().unwrap().get(&bg).unwrap().to_vec::<f32>().unwrap();
        assert!(gb[p_base].is_nan(), "early={bad} must give NaN grad on that side");
    }

    // STATS[6] != 0 -> NaN forward and NaN backward.
    let mut bad_st_v = stats.to_vec::<f32>().unwrap();
    bad_st_v[6] = 1.0;
    let bad_st = Tensor::from_vec(bad_st_v, [12]).unwrap().to_device(dev).unwrap();
    let es = early_d.detach().requires_grad_();
    let ls = go_lsd_loss(&es, &final_d, &asg, &bad_st, 2.0, 0.5).unwrap();
    assert!(ls.item::<f32>().unwrap().is_nan());
    let gs = ls.backward().unwrap().get(&es).unwrap().to_vec::<f32>().unwrap();
    assert!(gs[p_base].is_nan());

    // ModifiedInPlace guard on final_box_raw.
    let final_mut = final_d.mul_scalar(1.0).unwrap();
    let em = early_d.detach().requires_grad_();
    let lm = go_lsd_loss(&em, &final_mut, &asg, &stats, 2.0, 0.5).unwrap();
    final_mut.copy_from(&final_d.add_scalar(0.25).unwrap()).unwrap();
    assert!(lm.backward().is_err());

    assert_registered(&ctx, "detect_aux golsd");

    // 5. !shader_f16 fallback.
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        let (st_nf, asg_nf) = f.run_assign(dev_nf);
        let eff_e = quant_f16(&f.early_cpu);
        let eff_f = quant_f16(&f.box_cpu);
        let (rv, rg) = ref_golsd(
            &f,
            &asg_nf,
            &eff_e.to_vec::<f32>().unwrap(),
            &eff_f.to_vec::<f32>().unwrap(),
            2.0,
            0.5,
            1.0,
        );
        let e16 =
            f.early_cpu.to_dtype(DType::F16).unwrap().to_device(dev_nf).unwrap().detach().requires_grad_();
        let f16_t = f.box_cpu.to_dtype(DType::F16).unwrap().to_device(dev_nf).unwrap();
        let l16 = go_lsd_loss(&e16, &f16_t, &asg_nf, &st_nf, 2.0, 0.5).unwrap();
        assert!((l16.item::<f32>().unwrap() - rv).abs() < 1e-2);
        let de = l16.backward().unwrap().get(&e16).unwrap().clone();
        assert_eq!(de.dtype(), DType::F16);
        assert_close(
            &de,
            &Tensor::from_vec(rg, [f.b, 4 * f.reg_max, f.a]).unwrap(),
            5e-3,
            5e-3,
            "golsd !shader_f16",
        );
        assert_registered(&ctx_nf, "detect_aux golsd !shader_f16");
    }
}
