//! Paired A/B timing + peak/tape VRAM benchmark for fused GPU `iou_quality_loss` and `go_lsd_loss`
//! (2 Looped-FDR loops) on device `Assignment` vs the legacy host-unpack + CPU index-build + `index_select`
//! composite path at realistic 640p (`A=8400`) and 800p (`A=13125`) `B=64, reg_max=16` training shapes.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_gpu::GpuContext;
use folo_gpu::detect::{
    AnchorTable, Assignment, BoxLossKind, ClsLossKind, ImageGt, LossSettings, TalSettings,
    detection_loss_with_assignment, go_lsd_loss, iou_quality_loss,
};

fn make_anchors(imgsz: usize) -> (Vec<[f32; 2]>, Vec<f32>) {
    let mut pts = Vec::new();
    let mut strides = Vec::new();
    for &s in &[8usize, 16, 32] {
        let g = imgsz / s;
        for y in 0..g {
            for x in 0..g {
                pts.push([x as f32 + 0.5, y as f32 + 0.5]);
                strides.push(s as f32);
            }
        }
    }
    (pts, strides)
}

fn loss_settings(reg_max: usize) -> LossSettings {
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk: 10,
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

/// Legacy host-unpack + CPU index construction + GPU `index_select` composite matching pre-PR-34
/// `iou_quality_loss` + 2× `go_lsd_loss_for_assignment`.
#[allow(clippy::too_many_arguments)]
fn legacy_host_iou_and_golsd2(
    ctx: &GpuContext,
    dev: Device,
    iou_raw: &Tensor,
    box_raw: &Tensor,
    early0: &Tensor,
    early1: &Tensor,
    asg: &Assignment,
    pts: &[[f32; 2]],
    strides: &[f32],
    gt_boxes: &[Vec<[f32; 4]>],
    reg_max: usize,
    iou_gain: f32,
    golsd_temp: f32,
    golsd_weight: f32,
) -> Tensor {
    let (b, a, g, k) = (asg.desc.b, asg.desc.a, asg.desc.g, asg.desc.k);
    let ch = 4 * reg_max;
    // Blocking mid-step GPU->CPU readback of picks & slots.
    let mut dls = folo_gpu::download_many(ctx, &[&asg.picks, &asg.slots]).unwrap();
    let slots = dls.pop().unwrap().to_vec::<u32>().unwrap();
    let picks = dls.pop().unwrap().to_vec::<u32>().unwrap();
    let mut fg: Vec<(usize, usize, f32, [f32; 4])> = (0..b * g * k)
        .filter(|&s| slots[2 * s + 1] == 1)
        .map(|s| {
            let (img, gi) = (s / (g * k), (s / k) % g);
            (img, picks[3 * s] as usize, f32::from_bits(slots[2 * s]), gt_boxes[img][gi])
        })
        .collect();
    fg.sort_by_key(|e| (e.0, e.1));
    let n_fg = fg.len();
    let tss = fg.iter().map(|e| f64::from(e.2)).sum::<f64>().max(1.0) as f32;

    // 1. Legacy IoU quality loss (CPU packed upload + index_select + tensor ops).
    let mut idx_buf = Vec::with_capacity(n_fg * (1 + ch));
    let mut packed = vec![0.0f32; 8 * n_fg + reg_max];
    for (idx, &(img, an, w, gt)) in fg.iter().enumerate() {
        idx_buf.push((img * a + an) as u32);
        let s = strides[an];
        let [px, py] = pts[an];
        let (gx1, gy1, gx2, gy2) = (gt[0] / s, gt[1] / s, gt[2] / s, gt[3] / s);
        let vals = [px, py, gx1, gy1, gx2, gy2, (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0), w];
        vals.into_iter().enumerate().for_each(|(row, v)| packed[row * n_fg + idx] = v);
    }
    for r in 0..reg_max {
        packed[8 * n_fg + r] = r as f32;
    }
    for side in 0..4 {
        for &(img, an, _, _) in &fg {
            let base = img * ch * a + side * reg_max * a + an;
            for r in 0..reg_max {
                idx_buf.push((base + r * a) as u32);
            }
        }
    }
    let all_idx = Tensor::from_vec(idx_buf, [n_fg * (1 + ch)]).unwrap().to_device(dev).unwrap();
    let packed_t = Tensor::from_vec(packed, [8 * n_fg + reg_max]).unwrap().to_device(dev).unwrap();
    let iou_f32 =
        if iou_raw.dtype() == DType::F32 { iou_raw.clone() } else { iou_raw.to_dtype(DType::F32).unwrap() };
    let iou_idx = all_idx.narrow(0, 0, n_fg).unwrap();
    let iou_logits = iou_f32.reshape([b * a]).unwrap().index_select(0, &iou_idx).unwrap();
    let target_iou = {
        let _g = no_grad();
        let bins = packed_t.narrow(0, 8 * n_fg, reg_max).unwrap().reshape([1, 1, reg_max]).unwrap();
        let box_idx = all_idx.narrow(0, n_fg, n_fg * ch).unwrap();
        let gathered = box_raw
            .contiguous()
            .unwrap()
            .reshape([b * ch * a])
            .unwrap()
            .index_select(0, &box_idx)
            .unwrap()
            .reshape([4, n_fg, reg_max])
            .unwrap();
        let fg_box =
            if gathered.dtype() == DType::F32 { gathered } else { gathered.to_dtype(DType::F32).unwrap() };
        let ltrb = fg_box.softmax(-1).unwrap().mul(&bins).unwrap().sum(2, false).unwrap();
        let row = |r: usize| packed_t.narrow(0, r * n_fg, n_fg).unwrap();
        let side = |s: usize| ltrb.narrow(0, s, 1).unwrap().squeeze(0).unwrap();
        let (px, py) = (row(0), row(1));
        let (gx1, gy1, gx2, gy2, area_gt) = (row(2), row(3), row(4), row(5), row(6));
        let (pd_x1, pd_y1) = (px.sub(&side(0)).unwrap(), py.sub(&side(1)).unwrap());
        let (pd_x2, pd_y2) = (px.add(&side(2)).unwrap(), py.add(&side(3)).unwrap());
        let iw = pd_x2.minimum(&gx2).unwrap().sub(&pd_x1.maximum(&gx1).unwrap()).unwrap().relu().unwrap();
        let ih = pd_y2.minimum(&gy2).unwrap().sub(&pd_y1.maximum(&gy1).unwrap()).unwrap().relu().unwrap();
        let inter = iw.mul(&ih).unwrap();
        let area_pd = pd_x2
            .sub(&pd_x1)
            .unwrap()
            .relu()
            .unwrap()
            .mul(&pd_y2.sub(&pd_y1).unwrap().relu().unwrap())
            .unwrap();
        let uni =
            area_pd.add(&area_gt).unwrap().sub(&inter).unwrap().relu().unwrap().add_scalar(1e-7).unwrap();
        inter.div(&uni).unwrap().clamp(0.0, 1.0).unwrap()
    };
    let bce = iou_logits.softplus().unwrap().sub(&iou_logits.mul(&target_iou).unwrap()).unwrap();
    let w_t = packed_t.narrow(0, 7 * n_fg, n_fg).unwrap();
    let l_iou = bce.mul(&w_t).unwrap().sum_all().unwrap().mul_scalar((b as f32) * iou_gain / tss).unwrap();

    // 2. Legacy 2× GO-LSD (each loop rebuilds idx_box on CPU + casts full early to F32 + index_select).
    let per_w = golsd_weight / 2.0;
    let inv_t = 1.0 / golsd_temp;
    let scale = (b as f32) * per_w * (golsd_temp * golsd_temp) / (4.0 * tss);
    let mut total = l_iou;
    for early in [early0, early1] {
        let mut idx_box = Vec::with_capacity(n_fg * ch);
        for &(img, an, _, _) in &fg {
            let base = img * ch * a + an;
            for c in 0..ch {
                idx_box.push((base + c * a) as u32);
            }
        }
        let idx_t = Tensor::from_vec(idx_box, [n_fg * ch]).unwrap().to_device(dev).unwrap();
        let w_scores: Vec<f32> = fg.iter().map(|e| e.2).collect();
        let w_g = Tensor::from_slice(&w_scores, [n_fg]).unwrap().to_device(dev).unwrap();
        let early_f32 =
            if early.dtype() == DType::F32 { early.clone() } else { early.to_dtype(DType::F32).unwrap() };
        let early_fg = early_f32
            .contiguous()
            .unwrap()
            .reshape([b * ch * a])
            .unwrap()
            .index_select(0, &idx_t)
            .unwrap()
            .reshape([n_fg, 4, reg_max])
            .unwrap()
            .mul_scalar(inv_t)
            .unwrap();
        let log_ps = early_fg.log_softmax(2).unwrap();
        let (pt, log_pt) = {
            let _g = no_grad();
            let final_f32 = if box_raw.dtype() == DType::F32 {
                box_raw.detach()
            } else {
                box_raw.to_dtype(DType::F32).unwrap().detach()
            };
            let final_fg = final_f32
                .contiguous()
                .unwrap()
                .reshape([b * ch * a])
                .unwrap()
                .index_select(0, &idx_t)
                .unwrap()
                .reshape([n_fg, 4, reg_max])
                .unwrap()
                .mul_scalar(inv_t)
                .unwrap();
            (final_fg.softmax(2).unwrap(), final_fg.log_softmax(2).unwrap())
        };
        let kl = pt.mul(&log_pt.sub(&log_ps).unwrap()).unwrap().sum(2, false).unwrap().sum(1, false).unwrap();
        let lg = kl.mul(&w_g).unwrap().sum_all().unwrap().mul_scalar(scale).unwrap();
        total = total.add(&lg).unwrap();
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn fused_iou_and_golsd2(
    iou_raw: &Tensor,
    box_raw: &Tensor,
    early0: &Tensor,
    early1: &Tensor,
    asg: &Assignment,
    stats: &Tensor,
    iou_gain: f32,
    golsd_temp: f32,
    golsd_weight: f32,
) -> Tensor {
    let per_w = golsd_weight / 2.0;
    let l_iou = iou_quality_loss(iou_raw, box_raw, asg, stats, iou_gain).unwrap();
    let l_g0 = go_lsd_loss(early0, box_raw, asg, stats, golsd_temp, per_w).unwrap();
    let l_g1 = go_lsd_loss(early1, box_raw, asg, stats, golsd_temp, per_w).unwrap();
    l_iou.add(&l_g0).unwrap().add(&l_g1).unwrap()
}

fn measure_vram_mb(ctx: &GpuContext, f: impl FnOnce() -> Tensor, seed: &Tensor) -> (f64, f64, u64) {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let ws0 = ctx.work_stats();
    ctx.reset_peak_memory();
    let loss = f();
    let tape_bytes = ctx.vram_stats().live_bytes.saturating_sub(base);
    let grads = loss.backward_with(seed).unwrap();
    let ws1 = ctx.work_stats();
    ctx.sync().unwrap();
    let peak_bytes = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    drop(grads);
    drop(loss);
    ctx.sync().unwrap();
    let mid_waits = (ws1.spin_waits + ws1.blocked_waits) - (ws0.spin_waits + ws0.blocked_waits);
    (tape_bytes as f64 / (1024.0 * 1024.0), peak_bytes as f64 / (1024.0 * 1024.0), mid_waits)
}

fn time_ab_ms(
    ctx: &GpuContext,
    repeats: usize,
    mut legacy: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64) {
    const PAIRS: usize = 5;
    let (mut s_l, mut s_f) = (Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS));
    for i in 0..PAIRS {
        for j in 0..2 {
            let run_fused = (i + j) % 2 == 1;
            for _ in 0..2 {
                if run_fused { fused() } else { legacy() }
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                if run_fused { fused() } else { legacy() }
            }
            ctx.sync().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
            if run_fused { s_f.push(ms) } else { s_l.push(ms) }
        }
    }
    (common::median(s_l), common::median(s_f))
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("detect_aux") else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
    let seed = Tensor::full_with([], 1.0, DType::F32, dev).unwrap();
    let reg_max = 16usize;

    println!("\n=== Fused GPU iou_quality_loss + 2x go_lsd_loss vs Legacy Host-Unpack + index_select ===");
    println!(
        "{:<28} {:<4} {:>8} {:>8} {:>7} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6}",
        "config",
        "dt",
        "leg_ms",
        "fus_ms",
        "speedup",
        "leg_tpMB",
        "fus_tpMB",
        "leg_pkMB",
        "fus_pkMB",
        "leg_wt",
        "fus_wt"
    );

    for &(label, b, imgsz, gts_per_img, repeats) in &[
        ("640p B=64 A=8400 (5 GT/img)", 64usize, 640usize, 5usize, 6usize),
        ("800p B=64 A=13125 (5 GT/img)", 64usize, 800usize, 5usize, 4usize),
    ] {
        let (pts, strides) = make_anchors(imgsz);
        let a = pts.len();
        let nc = 80usize;
        let mut rng = Rng::seed(2026 + imgsz as u64);
        let box_f32 = Tensor::randn([b, 4 * reg_max, a], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let cls_f32 = Tensor::randn([b, nc, a], -2.0, 1.0, &mut rng).to_device(dev).unwrap();
        let mut gt_boxes = Vec::with_capacity(b);
        let mut gt_labels = Vec::with_capacity(b);
        for img in 0..b {
            let mut bs = Vec::with_capacity(gts_per_img);
            let mut ls = Vec::with_capacity(gts_per_img);
            for g in 0..gts_per_img {
                let cx = ((img * 37 + g * 113) % (imgsz - 120) + 60) as f32;
                let cy = ((img * 53 + g * 97) % (imgsz - 120) + 60) as f32;
                let hw = 40.0 + ((img + g) % 4) as f32 * 20.0;
                bs.push([
                    (cx - hw).max(1.0),
                    (cy - hw).max(1.0),
                    (cx + hw).min(imgsz as f32 - 1.0),
                    (cy + hw).min(imgsz as f32 - 1.0),
                ]);
                ls.push(((img + g) % nc) as u32);
            }
            gt_boxes.push(bs);
            gt_labels.push(ls);
        }
        let gts: Vec<ImageGt<'_>> = gt_boxes
            .iter()
            .zip(&gt_labels)
            .map(|(boxes, labels)| ImageGt { boxes, labels, weights: None })
            .collect();
        let anchors = AnchorTable { points: &pts, strides: &strides };
        let (dev_loss, asg) =
            detection_loss_with_assignment(&box_f32, &cls_f32, &anchors, &gts, &loss_settings(reg_max))
                .unwrap();
        drop(cls_f32);

        for &dt in dtypes {
            let mk = |shape: &[usize], rng: &mut Rng| {
                let t = Tensor::randn(shape, 0.0, 1.0, rng).to_device(dev).unwrap();
                let t = if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t };
                t.detach().requires_grad_()
            };
            let iou_t = mk(&[b, 1, a], &mut rng);
            let early0 = mk(&[b, 4 * reg_max, a], &mut rng);
            let early1 = mk(&[b, 4 * reg_max, a], &mut rng);

            // Warmup & numerical parity check.
            let l_leg = legacy_host_iou_and_golsd2(
                &ctx, dev, &iou_t, &box_f32, &early0, &early1, &asg, &pts, &strides, &gt_boxes, reg_max, 1.0,
                2.0, 0.5,
            );
            let _ = l_leg.backward_with(&seed).unwrap();
            let l_fus = fused_iou_and_golsd2(
                &iou_t,
                &box_f32,
                &early0,
                &early1,
                &asg,
                &dev_loss.stats,
                1.0,
                2.0,
                0.5,
            );
            let _ = l_fus.backward_with(&seed).unwrap();
            let (vl, vf) = (l_leg.item::<f32>().unwrap(), l_fus.item::<f32>().unwrap());
            assert!((vl - vf).abs() <= 5e-2 * vl.abs() + 1e-2, "{label} {dt:?}: legacy={vl} vs fused={vf}");
            drop((l_leg, l_fus));
            ctx.release_memory().unwrap();

            let (l_tp, l_pk, l_wt) = measure_vram_mb(
                &ctx,
                || {
                    legacy_host_iou_and_golsd2(
                        &ctx, dev, &iou_t, &box_f32, &early0, &early1, &asg, &pts, &strides, &gt_boxes,
                        reg_max, 1.0, 2.0, 0.5,
                    )
                },
                &seed,
            );
            let (f_tp, f_pk, f_wt) = measure_vram_mb(
                &ctx,
                || {
                    fused_iou_and_golsd2(
                        &iou_t,
                        &box_f32,
                        &early0,
                        &early1,
                        &asg,
                        &dev_loss.stats,
                        1.0,
                        2.0,
                        0.5,
                    )
                },
                &seed,
            );
            let (l_ms, f_ms) = time_ab_ms(
                &ctx,
                repeats,
                || {
                    let l = legacy_host_iou_and_golsd2(
                        &ctx, dev, &iou_t, &box_f32, &early0, &early1, &asg, &pts, &strides, &gt_boxes,
                        reg_max, 1.0, 2.0, 0.5,
                    );
                    let _ = l.backward_with(&seed).unwrap();
                },
                || {
                    let l = fused_iou_and_golsd2(
                        &iou_t,
                        &box_f32,
                        &early0,
                        &early1,
                        &asg,
                        &dev_loss.stats,
                        1.0,
                        2.0,
                        0.5,
                    );
                    let _ = l.backward_with(&seed).unwrap();
                },
            );
            println!(
                "{label:<28} {:<4} {:>8.2} {:>8.2} {:>6.2}x {:>9.1} {:>9.2} {:>9.1} {:>9.1} {:>6} {:>6}",
                if dt == DType::F16 { "F16" } else { "F32" },
                l_ms,
                f_ms,
                l_ms / f_ms,
                l_tp,
                f_tp,
                l_pk,
                f_pk,
                l_wt,
                f_wt,
            );
            drop((iou_t, early0, early1));
            ctx.release_memory().unwrap();
        }
    }
}
