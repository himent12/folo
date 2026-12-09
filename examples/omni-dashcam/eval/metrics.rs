use std::path::Path;

use folo_core::{DType, Device, no_grad};
use folo_data::Image;
use folo_data::world::boxes::FrameBox;
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniRolloutEngine, OmniWeightsMeta, load_omni_weights};
use folo_vision::boxes::Xyxy;
use folo_vision::metrics::{Evaluator, Truth};
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldValueHead;
use image::{ImageBuffer, Rgb, imageops::FilterType};
use serde::Serialize;

use crate::{CLASS_NAMES, DT_SEC, IMG_SIZE, NUM_CLASSES};

pub const HORIZONS: [usize; 4] = [2, 4, 6, 8];

#[derive(Clone, Serialize)]
pub struct BoxJson {
    pub class_id: u32,
    pub class_name: String,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
}

#[derive(Clone, Serialize)]
pub struct ClassMetric {
    pub class_name: String,
    pub ap50: f64,
    pub f1_50: f64,
    pub mean_err_pct: f64,
    pub mean_iou: f64,
    pub matched: usize,
    pub total_gt: usize,
}

#[derive(Clone, Serialize)]
pub struct MethodHorizonMetrics {
    pub horizon_steps: usize,
    pub seconds: f64,
    pub map50: f64,
    pub f1_50: f64,
    pub mean_err_pct: f64,
    pub mean_iou: f64,
    pub per_class: Vec<ClassMetric>,
}

#[derive(Clone, Serialize)]
pub struct HorizonComparison {
    pub horizon_steps: usize,
    pub seconds: f64,
    pub omni_psnr_db: f64,
    pub copy_last_psnr_db: f64,
    pub omni_ssim: f64,
    pub copy_last_ssim: f64,
    pub omni_future_pyramid: MethodHorizonMetrics,
    pub omni_pixel_reencode: MethodHorizonMetrics,
    pub copy_last_box: MethodHorizonMetrics,
    pub linear_velocity: MethodHorizonMetrics,
}

#[derive(Clone, Serialize)]
pub struct StressResult {
    pub condition: String,
    pub stateless_map50: f64,
    pub temporal_map50: f64,
    pub delta_map50: f64,
    pub stateless_f1: f64,
    pub temporal_f1: f64,
    pub per_class_stateless: [f64; 3],
    pub per_class_temporal: [f64; 3],
}

#[derive(Clone, Serialize)]
pub struct RlPolicyMetric {
    pub name: String,
    pub mean_imagined_return: f64,
    pub mean_corridor_risk: f64,
    pub mean_terminal_value: f64,
    pub safe_action_rate_pct: f64,
    pub human_yield_agreement_pct: f64,
    pub human_go_agreement_pct: f64,
    pub human_overall_agreement_pct: f64,
    pub plan_ms: f64,
}

#[derive(Clone, Serialize)]
pub struct ShowcaseStep {
    pub horizon_steps: usize,
    pub seconds: f64,
    pub action_taken: String,
    pub gt_png: String,
    pub pred_png: String,
    pub psnr_db: f64,
    pub copy_psnr_db: f64,
    pub gt_boxes: Vec<BoxJson>,
    pub pred_boxes: Vec<BoxJson>,
    pub copy_boxes: Vec<BoxJson>,
    pub lin_boxes: Vec<BoxJson>,
}

#[derive(Clone, Serialize)]
pub struct CounterfactualBranch {
    pub action_id: u32,
    pub action_name: String,
    pub horizon_sec: f64,
    pub pred_png: String,
    pub cum_pred_reward: f64,
    pub max_done_prob: f64,
    pub corridor_risk: f64,
    pub terminal_value: f64,
    pub combined_score: f64,
    pub pred_boxes: Vec<BoxJson>,
}

#[derive(Clone, Serialize)]
pub struct OcclusionShowcase {
    pub clip_id: String,
    pub source_file: String,
    pub corrupted_png: String,
    pub clean_png: String,
    pub gt_boxes: Vec<BoxJson>,
    pub stateless_boxes: Vec<BoxJson>,
    pub temporal_boxes: Vec<BoxJson>,
}

#[derive(Serialize)]
pub struct RealVideoEvalReport {
    pub dataset: String,
    pub resolution: [u32; 2],
    pub fps: f64,
    pub train_clips: usize,
    pub val_clips: usize,
    pub eval_windows: usize,
    pub model_arch: String,
    pub model_params: u64,
    pub rollout_step_ms: f64,
    pub rollout_fps: f64,
    pub clean_t0_map50: f64,
    pub clean_t0_f1: f64,
    pub clean_t0_per_class: [f64; 3],
    pub horizons: Vec<HorizonComparison>,
    pub stress_recovery: Vec<StressResult>,
    pub acs_l1_divergence: f64,
    pub acs_stop_vs_accel_l1: f64,
    pub acs_left_vs_right_l1: f64,
    pub rl_policies: Vec<RlPolicyMetric>,
    pub showcase_clip_id: String,
    pub showcase_source_file: String,
    pub showcase_human_action: String,
    pub showcase_human_instruction: String,
    pub showcase_steps: Vec<ShowcaseStep>,
    pub counterfactual_clip_id: String,
    pub counterfactual_source_file: String,
    pub counterfactual_human_instruction: String,
    pub counterfactual_base_png: String,
    pub counterfactual_branches: Vec<CounterfactualBranch>,
    pub occlusion_showcase: OcclusionShowcase,
}

pub fn eval_nms(conf: f32) -> NmsConfig {
    NmsConfig { conf, iou: 0.50, max_det: 60, ..NmsConfig::default() }
}

pub fn dets_to_box_json(dets: &[Detection]) -> Vec<BoxJson> {
    let s = IMG_SIZE as f32;
    dets.iter()
        .map(|d| {
            let x1 = (d.bbox.x1 / s).clamp(0.0, 1.0);
            let y1 = (d.bbox.y1 / s).clamp(0.0, 1.0);
            let x2 = (d.bbox.x2 / s).clamp(0.0, 1.0);
            let y2 = (d.bbox.y2 / s).clamp(0.0, 1.0);
            BoxJson {
                class_id: d.class,
                class_name: CLASS_NAMES.get(d.class as usize).copied().unwrap_or("obj").to_string(),
                cx: 0.5 * (x1 + x2),
                cy: 0.5 * (y1 + y2),
                w: (x2 - x1).max(0.0),
                h: (y2 - y1).max(0.0),
                score: d.score,
            }
        })
        .collect()
}

pub fn fbs_to_box_json(fbs: &[FrameBox]) -> Vec<BoxJson> {
    fbs.iter()
        .map(|b| BoxJson {
            class_id: b.class_id,
            class_name: CLASS_NAMES.get(b.class_id as usize).copied().unwrap_or("obj").to_string(),
            cx: b.cx,
            cy: b.cy,
            w: b.w,
            h: b.h,
            score: 1.0,
        })
        .collect()
}

pub fn fbs_to_truths(fbs: &[FrameBox]) -> Vec<Truth> {
    let s = IMG_SIZE as f32;
    fbs.iter()
        .map(|b| {
            let x1 = ((b.cx - 0.5 * b.w) * s).clamp(0.0, s);
            let y1 = ((b.cy - 0.5 * b.h) * s).clamp(0.0, s);
            let x2 = ((b.cx + 0.5 * b.w) * s).clamp(0.0, s);
            let y2 = ((b.cy + 0.5 * b.h) * s).clamp(0.0, s);
            Truth { bbox: Xyxy { x1, y1, x2, y2 }, class: b.class_id }
        })
        .collect()
}

pub fn iou_xyxy(a: Xyxy, b: Xyxy) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let ua = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let ub = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    inter / (ua + ub - inter + 1e-6)
}

pub fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64 - y as f64) / 255.0;
            d * d
        })
        .sum::<f64>()
        / a.len().max(1) as f64;
    if mse < 1e-12 { 60.0 } else { -10.0 * mse.log10() }
}

pub fn ssim_u8(a: &[u8], b: &[u8]) -> f64 {
    let w = IMG_SIZE as usize;
    let h = IMG_SIZE as usize;
    let mut sum_ssim = 0.0f64;
    let mut blocks = 0usize;
    let c1 = 0.01f64 * 0.01;
    let c2 = 0.03f64 * 0.03;
    let to_y = |buf: &[u8], idx: usize| -> f64 {
        (0.299 * buf[idx] as f64 + 0.587 * buf[idx + 1] as f64 + 0.114 * buf[idx + 2] as f64) / 255.0
    };
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            let (mut ma, mut mb, mut n) = (0.0, 0.0, 0.0);
            for y in by..(by + 8).min(h) {
                for x in bx..(bx + 8).min(w) {
                    let i = (y * w + x) * 3;
                    ma += to_y(a, i);
                    mb += to_y(b, i);
                    n += 1.0;
                }
            }
            ma /= n;
            mb /= n;
            let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
            for y in by..(by + 8).min(h) {
                for x in bx..(bx + 8).min(w) {
                    let i = (y * w + x) * 3;
                    let da = to_y(a, i) - ma;
                    let db = to_y(b, i) - mb;
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
            }
            va /= n;
            vb /= n;
            cov /= n;
            sum_ssim +=
                ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            blocks += 1;
        }
    }
    sum_ssim / blocks.max(1) as f64
}

pub fn save_upscaled_png(img: &Image, path: &Path, target_sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb buffer")?;
    let up = image::imageops::resize(&buf, target_sz, target_sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

pub fn extrapolate_linear_velocity(prev: &[Detection], cur: &[Detection], h_steps: usize) -> Vec<Detection> {
    let s = IMG_SIZE as f32;
    let mut used_prev = vec![false; prev.len()];
    let mut out = Vec::with_capacity(cur.len());
    let h = h_steps as f32;

    for d in cur {
        let cx = 0.5 * (d.bbox.x1 + d.bbox.x2);
        let cy = 0.5 * (d.bbox.y1 + d.bbox.y2);
        let bw = d.bbox.x2 - d.bbox.x1;
        let bh = d.bbox.y2 - d.bbox.y1;

        let mut best_idx = None;
        let mut best_score = 0.0f32;
        for (pi, p) in prev.iter().enumerate() {
            if used_prev[pi] || p.class != d.class {
                continue;
            }
            let iou = iou_xyxy(d.bbox, p.bbox);
            let pcx = 0.5 * (p.bbox.x1 + p.bbox.x2);
            let pcy = 0.5 * (p.bbox.y1 + p.bbox.y2);
            let dist = ((cx - pcx).powi(2) + (cy - pcy).powi(2)).sqrt() / s;
            if iou > 0.15 || dist < 0.12 {
                let sc = iou + (0.15 - dist).max(0.0);
                if sc > best_score {
                    best_score = sc;
                    best_idx = Some(pi);
                }
            }
        }
        let (vx, vy, vw, vh) = if let Some(pi) = best_idx {
            used_prev[pi] = true;
            let p = &prev[pi];
            let pcx = 0.5 * (p.bbox.x1 + p.bbox.x2);
            let pcy = 0.5 * (p.bbox.y1 + p.bbox.y2);
            let pbw = p.bbox.x2 - p.bbox.x1;
            let pbh = p.bbox.y2 - p.bbox.y1;
            (cx - pcx, cy - pcy, bw - pbw, bh - pbh)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let ncx = (cx + vx * h).clamp(2.0, s - 2.0);
        let ncy = (cy + vy * h).clamp(2.0, s - 2.0);
        let nbw = (bw + 0.5 * vw * h).clamp(4.0, s);
        let nbh = (bh + 0.5 * vh * h).clamp(4.0, s);
        let x1 = (ncx - 0.5 * nbw).clamp(0.0, s);
        let y1 = (ncy - 0.5 * nbh).clamp(0.0, s);
        let x2 = (ncx + 0.5 * nbw).clamp(0.0, s);
        let y2 = (ncy + 0.5 * nbh).clamp(0.0, s);
        if x2 - x1 >= 3.0 && y2 - y1 >= 3.0 {
            out.push(Detection { bbox: Xyxy { x1, y1, x2, y2 }, score: d.score, class: d.class });
        }
    }
    out
}

pub struct MethodAccum {
    eval: Evaluator,
    err_sum: [f64; 3],
    iou_sum: [f64; 3],
    matched: [usize; 3],
    total_gt: [usize; 3],
    tp_50: [usize; 3],
    fp_50: [usize; 3],
    fn_50: [usize; 3],
}

impl MethodAccum {
    pub fn new() -> Self {
        Self {
            eval: Evaluator::new(NUM_CLASSES),
            err_sum: [0.0; 3],
            iou_sum: [0.0; 3],
            matched: [0; 3],
            total_gt: [0; 3],
            tp_50: [0; 3],
            fp_50: [0; 3],
            fn_50: [0; 3],
        }
    }

    pub fn add(&mut self, preds: &[Detection], gts: &[FrameBox]) {
        let truths = fbs_to_truths(gts);
        self.eval.add_image(preds, &truths);
        let s = IMG_SIZE as f64;
        for c in 0..NUM_CLASSES {
            let gt_c: Vec<&Truth> = truths.iter().filter(|t| t.class as usize == c).collect();
            let mut pr_c: Vec<&Detection> = preds.iter().filter(|d| d.class as usize == c).collect();
            pr_c.sort_by(|a, b| b.score.total_cmp(&a.score));
            self.total_gt[c] += gt_c.len();

            let mut used = vec![false; gt_c.len()];
            for d in &pr_c {
                let mut best_i = None;
                let mut best_iou = 0.0f32;
                for (gi, g) in gt_c.iter().enumerate() {
                    if !used[gi] {
                        let iou = iou_xyxy(d.bbox, g.bbox);
                        if iou > best_iou {
                            best_iou = iou;
                            best_i = Some(gi);
                        }
                    }
                }
                if let Some(gi) = best_i
                    && best_iou >= 0.30
                {
                    used[gi] = true;
                    let g = gt_c[gi];
                    let dcx = 0.5 * (d.bbox.x1 + d.bbox.x2) as f64 / s;
                    let dcy = 0.5 * (d.bbox.y1 + d.bbox.y2) as f64 / s;
                    let gcx = 0.5 * (g.bbox.x1 + g.bbox.x2) as f64 / s;
                    let gcy = 0.5 * (g.bbox.y1 + g.bbox.y2) as f64 / s;
                    self.err_sum[c] += 100.0 * ((dcx - gcx).powi(2) + (dcy - gcy).powi(2)).sqrt();
                    self.iou_sum[c] += best_iou as f64;
                    self.matched[c] += 1;
                }
            }

            let mut used50 = vec![false; gt_c.len()];
            let (mut tp, mut fp) = (0usize, 0usize);
            for d in pr_c.iter().filter(|d| d.score >= 0.25) {
                let mut best_i = None;
                let mut best_iou = 0.0f32;
                for (gi, g) in gt_c.iter().enumerate() {
                    if !used50[gi] {
                        let iou = iou_xyxy(d.bbox, g.bbox);
                        if iou > best_iou {
                            best_iou = iou;
                            best_i = Some(gi);
                        }
                    }
                }
                if let Some(gi) = best_i
                    && best_iou >= 0.50
                {
                    used50[gi] = true;
                    tp += 1;
                } else {
                    fp += 1;
                }
            }
            self.tp_50[c] += tp;
            self.fp_50[c] += fp;
            self.fn_50[c] += used50.iter().filter(|&&u| !u).count();
        }
    }

    pub fn finish(self, h_steps: usize) -> MethodHorizonMetrics {
        let rep = self.eval.compute();
        let mut per_class = Vec::with_capacity(NUM_CLASSES);
        let (mut tot_err, mut tot_iou, mut tot_m) = (0.0, 0.0, 0usize);
        let (mut tot_tp, mut tot_fp, mut tot_fn) = (0usize, 0usize, 0usize);
        for c in 0..NUM_CLASSES {
            let ap50 =
                rep.per_class.iter().find(|r| r.class == c as u32).map(|r| r.map50 as f64).unwrap_or(0.0);
            let m = self.matched[c];
            tot_err += self.err_sum[c];
            tot_iou += self.iou_sum[c];
            tot_m += m;
            tot_tp += self.tp_50[c];
            tot_fp += self.fp_50[c];
            tot_fn += self.fn_50[c];
            let denom = 2 * self.tp_50[c] + self.fp_50[c] + self.fn_50[c];
            let f1 = if denom > 0 { (2 * self.tp_50[c]) as f64 / denom as f64 } else { 0.0 };
            per_class.push(ClassMetric {
                class_name: CLASS_NAMES[c].to_string(),
                ap50,
                f1_50: f1,
                mean_err_pct: if m > 0 { self.err_sum[c] / m as f64 } else { 0.0 },
                mean_iou: if m > 0 { self.iou_sum[c] / m as f64 } else { 0.0 },
                matched: m,
                total_gt: self.total_gt[c],
            });
        }
        let denom = 2 * tot_tp + tot_fp + tot_fn;
        MethodHorizonMetrics {
            horizon_steps: h_steps,
            seconds: h_steps as f64 * DT_SEC,
            map50: rep.map50 as f64,
            f1_50: if denom > 0 { (2 * tot_tp) as f64 / denom as f64 } else { 0.0 },
            mean_err_pct: if tot_m > 0 { tot_err / tot_m as f64 } else { 0.0 },
            mean_iou: if tot_m > 0 { tot_iou / tot_m as f64 } else { 0.0 },
            per_class,
        }
    }
}

pub fn eval_value_from_state(
    vh: &WorldValueHead,
    engine: &OmniRolloutEngine<FoloOmniModel>,
) -> Result<f64, Box<dyn std::error::Error>> {
    let _ng = no_grad();
    let v = vh
        .predict_value(&engine.state().context)?
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .to_vec::<f32>()?;
    let val = v.first().copied().ok_or("WorldValueHead::predict_value returned an empty tensor")?;
    Ok(val as f64)
}

pub fn darken_image(img: &Image, factor: f32) -> Image {
    let data: Vec<u8> =
        img.data.iter().map(|&v| ((v as f32) * factor).round().clamp(0.0, 255.0) as u8).collect();
    Image::from_raw(img.width, img.height, data).expect("valid darkened image")
}

pub fn blackout_image(img: &Image) -> Image {
    Image::from_raw(img.width, img.height, vec![0u8; img.data.len()]).expect("valid blackout image")
}

pub fn classify_human_instruction(instr: &str, action: &str) -> Option<bool> {
    let ins = instr.to_lowercase();
    let act = action.to_lowercase();
    let stop_words = [
        "remain stopped",
        "wait",
        "stop",
        "reduce your speed",
        "reduce speed",
        "slow down",
        "be prepared to stop",
        "yield",
        "brake",
        "standstill",
        "stationary",
    ];
    let go_words = [
        "keep driving",
        "continue driving",
        "clear to proceed",
        "proceed",
        "maintain speed",
        "drive forward",
        "drive straight",
    ];
    let has_stop = stop_words.iter().any(|w| {
        ins.contains(w) || act.contains("standstill") || act.contains("waiting") || act.contains("stopped")
    });
    let has_go = go_words.iter().any(|w| ins.contains(w));
    match (has_stop, has_go) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

pub fn load_model_on_device(
    path: &Path,
    device: Device,
) -> Result<(FoloOmniModel, OmniWeightsMeta), Box<dyn std::error::Error>> {
    let (mut m, meta) = load_omni_weights(path)?;
    if !device.is_cpu() {
        m.to_device(device)?;
    }
    m.eval();
    Ok((m, meta))
}
