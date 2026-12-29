//! Training-only Contrastive Denoising Training (CDN) and Intermediate-Layer Auxiliary Supervision
//! types, query construction, block-diagonal attention masking, and differentiable device-native
//! denoising losses for [`super::SparseQueryRefiner`].
//!
//! Zero inference parameters, zero `.folo` format changes, and zero inference overhead: every tensor
//! here is constructed strictly during training (`is_training() && is_grad_enabled()`) and discarded
//! immediately after backward.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{Error, Result};

use super::super::to_f32;
use super::SparseQueryRefiner;
use super::layer::{layer_norm_f32, lin_f32};
use super::sample::{TopkBoxes, box_geometry_embedding, canonical_9pt_coords, sample_9pt_level};
use crate::assign::{is_pseudo_ignore, pseudo_gt_weight};
use crate::boxes::Xyxy;
use crate::loss::{ClsLossKind, ImageTargets, LossConfig, zero_connected};

/// Default number of paired (positive + hard-negative) CDN groups per image.
pub const DEFAULT_SPARSE_CDN_GROUPS: usize = 5;
/// Maximum allowed CDN groups per image (`TrainConfig::sparse_cdn_groups`).
pub const SPARSE_CDN_MAX_GROUPS: usize = 10;
/// Upper cap on total denoising queries per image (`G * 2 * max_gt <= SPARSE_CDN_MAX_QUERIES`).
pub const SPARSE_CDN_MAX_QUERIES: usize = 100;
/// Default relative box jitter scale `λ_box` for positive `[0, λ/2]` and negative `[λ/2, λ]` offsets.
pub const DEFAULT_CDN_BOX_NOISE_SCALE: f32 = 0.5;
/// Default probability of flipping a positive DN query's input class label to a random other class.
pub const DEFAULT_CDN_CLS_NOISE_PROB: f32 = 0.25;
/// Large finite additive mask value for blocked attention pairs in `F32` softmax (`exp(-1e9) == 0.0`).
pub const CDN_ATTN_MASK_VALUE: f32 = -1e9;

const DN_DFL_SIGMA: f32 = 0.75;
const DN_DFL_LOGIT_FLOOR: f32 = -12.0;
const DN_CLS_POS_PRIOR: f32 = 1.0;
const DN_CLS_BG_PRIOR: f32 = -2.0;
const EPS: f32 = 1e-7;

/// Hyperparameters for Contrastive Denoising Training (CDN) inside [`SparseQueryRefiner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdnConfig {
    /// Number of paired (positive + hard-negative) denoising groups per image (`1..=10`, default `5`).
    pub num_groups: usize,
    /// Relative box jitter scale `λ_box` (`> 0`, default `0.5`).
    pub box_noise_scale: f32,
    /// Class-label flip probability for positive DN queries (`0..=1`, default `0.25`).
    /// Flips the residual classification prior (`dn_cls_base`, added before `delta_cls`); no-op when `num_classes == 1`.
    pub cls_noise_prob: f32,
}

impl Default for CdnConfig {
    fn default() -> Self {
        Self {
            num_groups: DEFAULT_SPARSE_CDN_GROUPS,
            box_noise_scale: DEFAULT_CDN_BOX_NOISE_SCALE,
            cls_noise_prob: DEFAULT_CDN_CLS_NOISE_PROB,
        }
    }
}

impl CdnConfig {
    /// Construct a [`CdnConfig`] with `num_groups` and default noise scales.
    pub fn with_groups(num_groups: usize) -> Self {
        Self { num_groups, ..Self::default() }
    }
}

/// Per-batch Contrastive Denoising Training inputs passed strictly during training.
pub struct SparseCdnInput<'a> {
    /// Un-expanded pixel-space ground-truth targets for the batch (`len == B`).
    pub targets: &'a [ImageTargets],
    /// CDN group count and noise scales.
    pub cdn_cfg: CdnConfig,
    /// Active detection loss configuration (`box_gain`, `cls_gain`, `cls_loss`, `mal_gamma`, `pseudo_*`).
    pub loss_cfg: &'a LossConfig,
    /// IoU quality loss gain (applied when `delta_iou` is present).
    pub iou_loss_gain: f32,
    /// Scalar weight `sparse_cdn_gain` applied to the returned CDN loss.
    pub cdn_gain: f32,
    /// Deterministic per-batch seed (derived from `(seed, epoch, batch_idx, rank)` for bit-exact `--resume`).
    pub seed: u64,
}

/// Training-only auxiliary supervision and CDN request for [`SparseQueryRefiner::refine_with_train`].
pub struct SparseTrainContext<'a> {
    /// Emit intermediate decoder layer dense outputs `x_1 .. x_{L-1}` for deep supervision.
    pub want_aux_layers: bool,
    /// Optional Contrastive Denoising Training inputs.
    pub cdn: Option<SparseCdnInput<'a>>,
}

/// Training-only auxiliary supervision outputs emitted alongside refined head logits.
#[derive(Clone, Default)]
pub struct SparseTrainOutputs {
    /// Intermediate `SparseRefineLayer` dense predictions `(box_l, cls_l, iou_l)` for `l = 1..L-1`
    /// in `F32` (empty when `sparse_aux_gain == 0` or `sparse_refine_layers < 2`).
    pub aux_layers: Vec<(Tensor, Tensor, Option<Tensor>)>,
    /// Batch-scaled scalar `F32` Contrastive Denoising loss (`B * sparse_cdn_gain * mean_l(L_dn^l)`).
    pub cdn_loss: Option<Tensor>,
}

/// Combined result of [`SparseQueryRefiner::refine_with_train`].
pub struct SparseRefineOutput {
    /// Refined final box DFL logits `[B, 4·reg_max, A]`.
    pub box_raw: Tensor,
    /// Refined final class logits `[B, nc, A]`.
    pub cls_raw: Tensor,
    /// Optional refined final IoU quality logits `[B, 1, A]`.
    pub iou_raw: Option<Tensor>,
    /// Training-only intermediate-layer outputs and optional CDN loss.
    pub train: SparseTrainOutputs,
}

/// Deterministically derive a per-batch CDN RNG seed from `(base_seed, epoch, batch_idx, rank)`
/// so `--resume` reproduces bit-identical denoising queries without serializing extra RNG state.
pub fn sparse_cdn_seed(base_seed: u64, epoch: u32, batch_idx: usize, rank: usize) -> u64 {
    let mut x = base_seed
        .wrapping_add((epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((batch_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((rank as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0xD6E8_FEB8_6659_FD93;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy)]
struct ActiveGt {
    box_px: Xyxy,
    label: usize,
    weight: f32,
}

/// Prepared batch of denoising queries on `dev`, organized in zero-copy compatible `[B * G, S, ...]`
/// and `[B, N_dn, ...]` (`N_dn = G * S`) layouts.
pub(super) struct DnBatch {
    pub b: usize,
    pub g_eff: usize,
    #[cfg(test)]
    pub max_gt: usize,
    pub group_size: usize,
    pub n_dn: usize,
    pub norm_pos: f32,
    #[cfg(test)]
    pub gt_counts: Vec<usize>,
    pub dn_box_base: Tensor,
    pub dn_cls_base: Tensor,
    pub dn_max_cls: Tensor,
    pub dn_iou_base: Tensor,
    pub dn_ax: Tensor,
    pub dn_ay: Tensor,
    pub dn_st: Tensor,
    pub sampling_boxes: TopkBoxes,
    pub grouped_boxes: TopkBoxes,
    pub group_mask: Option<Tensor>,
    pub gt_boxes: Tensor,
    pub pos_onehot: Tensor,
    pub pos_weight: Tensor,
    pub active_mask: Tensor,
}

fn collect_active_gts(
    targets: &[ImageTargets],
    num_classes: usize,
    img_w: f32,
    img_h: f32,
    loss_cfg: &LossConfig,
) -> Result<Vec<Vec<ActiveGt>>> {
    let cap = SPARSE_CDN_MAX_QUERIES / 2;
    let mut out = Vec::with_capacity(targets.len());
    for (bi, img) in targets.iter().enumerate() {
        if img.boxes.len() != img.labels.len() {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner CDN: image {bi} has {} boxes != {} labels",
                img.boxes.len(),
                img.labels.len()
            )));
        }
        let mut gts = Vec::with_capacity(img.boxes.len().min(cap));
        for (gi, (&bx, &lbl)) in img.boxes.iter().zip(&img.labels).enumerate() {
            let lbl = lbl as usize;
            if lbl >= num_classes {
                return Err(Error::Invalid(format!(
                    "SparseQueryRefiner CDN: image {bi} label {lbl} >= num_classes {num_classes}"
                )));
            }
            let raw_w = img.weights.as_ref().and_then(|ws| ws.get(gi).copied());
            if let Some(s) = raw_w
                && (!s.is_finite() || is_pseudo_ignore(s, loss_cfg.pseudo_ignore_below))
            {
                continue;
            }
            let x1 = bx.x1.clamp(0.0, img_w);
            let y1 = bx.y1.clamp(0.0, img_h);
            let x2 = bx.x2.clamp(0.0, img_w);
            let y2 = bx.y2.clamp(0.0, img_h);
            if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite())
                || x2 - x1 <= 1e-3
                || y2 - y1 <= 1e-3
            {
                continue;
            }
            let weight = match raw_w {
                Some(s) if loss_cfg.pseudo_weight_gamma > 0.0 => {
                    pseudo_gt_weight(s, loss_cfg.pseudo_weight_gamma)
                }
                _ => 1.0,
            };
            if !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            gts.push(ActiveGt { box_px: Xyxy::new(x1, y1, x2, y2), label: lbl, weight });
            if gts.len() == cap {
                break;
            }
        }
        out.push(gts);
    }
    Ok(out)
}

#[inline]
fn rand_sign(rng: &mut Rng) -> f32 {
    if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }
}

fn jitter_box(gt: Xyxy, is_neg: bool, noise_scale: f32, img_w: f32, img_h: f32, rng: &mut Rng) -> Xyxy {
    let w = (gt.x2 - gt.x1).max(1.0);
    let h = (gt.y2 - gt.y1).max(1.0);
    let cx = 0.5 * (gt.x1 + gt.x2);
    let cy = 0.5 * (gt.y1 + gt.y2);
    let half = 0.5 * noise_scale.max(0.0);
    let draw = |r: &mut Rng| -> f32 {
        let sign = rand_sign(r);
        let u = r.next_f32();
        sign * if is_neg { (1.0 + u) * half } else { u * half }
    };
    let dx = draw(rng) * w;
    let dy = draw(rng) * h;
    let dw = draw(rng);
    let dh = draw(rng);
    let ncx = (cx + dx).clamp(0.0, img_w);
    let ncy = (cy + dy).clamp(0.0, img_h);
    let nw = (w * (1.0 + dw).max(0.25)).clamp(1.0, img_w.max(1.0));
    let nh = (h * (1.0 + dh).max(0.25)).clamp(1.0, img_h.max(1.0));
    let mut x1 = (ncx - 0.5 * nw).clamp(0.0, img_w);
    let mut y1 = (ncy - 0.5 * nh).clamp(0.0, img_h);
    let mut x2 = (ncx + 0.5 * nw).clamp(0.0, img_w);
    let mut y2 = (ncy + 0.5 * nh).clamp(0.0, img_h);
    if x2 - x1 < 1.0 {
        x1 = (x1 - 0.5).clamp(0.0, (img_w - 1.0).max(0.0));
        x2 = (x1 + 1.0).min(img_w.max(1.0));
    }
    if y2 - y1 < 1.0 {
        y1 = (y1 - 0.5).clamp(0.0, (img_h - 1.0).max(0.0));
        y2 = (y1 + 1.0).min(img_h.max(1.0));
    }
    Xyxy::new(x1, y1, x2, y2)
}

/// Select the finest pyramid anchor `(ax, ay, stride)` whose noise-aware `[0, reg_max - 1]` DFL
/// headroom covers `bx` (including `dfl_margin`), falling back to the coarsest level if larger.
/// Uses only `bx` and `noise_scale` (never GT dimensions) so positive DN queries jittered on medium
/// objects stay representable in DFL bin space without leaking GT size into stride selection.
#[cfg_attr(test, allow(dead_code))]
pub(super) fn select_anchor_for_box(
    bx: Xyxy,
    level_hw: [(usize, usize); 3],
    strides: [u32; 3],
    reg_max: usize,
    dfl_margin: u32,
    noise_scale: f32,
) -> (f32, f32, f32) {
    let cx = 0.5 * (bx.x1 + bx.x2);
    let cy = 0.5 * (bx.y1 + bx.y2);
    let max_bin = (reg_max - 1) as f32;
    let ns = noise_scale.max(0.0);
    let margin_scale = ((1.0 - 0.5 * ns).max(0.25) / (1.0 + 0.5 * ns)).min(1.0);
    let max_d_limit = max_bin * margin_scale;
    let mf = dfl_margin as f32;
    let mut chosen = (0.0f32, 0.0f32, strides[2] as f32);
    for (&(fh, fw), &s_u32) in level_hw.iter().zip(&strides) {
        let s = s_u32 as f32;
        let gx = (cx / s).floor().clamp(0.0, (fw.saturating_sub(1)) as f32);
        let gy = (cy / s).floor().clamp(0.0, (fh.saturating_sub(1)) as f32);
        let ax = (gx + 0.5) * s;
        let ay = (gy + 0.5) * s;
        chosen = (ax, ay, s);
        let max_d = [ax - bx.x1, ay - bx.y1, bx.x2 - ax, bx.y2 - ay]
            .into_iter()
            .fold(0.0f32, |acc, d| acc.max((d + mf) / s));
        if max_d <= max_d_limit {
            return chosen;
        }
    }
    chosen
}

/// Encode `bx` into smooth unimodal DFL logits around each side distance `(dl, dt, dr, db)` so
/// `delta_box` receives well-conditioned non-vanishing softmax gradients across neighboring bins.
fn encode_dfl_prior(
    dst: &mut [f32],
    bx: Xyxy,
    ax: f32,
    ay: f32,
    stride: f32,
    reg_max: usize,
    dfl_margin: u32,
) {
    let mf = dfl_margin as f32;
    let max_bin = (reg_max - 1) as f32;
    let inv_2s2 = 1.0 / (2.0 * DN_DFL_SIGMA * DN_DFL_SIGMA);
    let dists = [
        ((ax - bx.x1 + mf) / stride).clamp(0.0, max_bin),
        ((ay - bx.y1 + mf) / stride).clamp(0.0, max_bin),
        ((bx.x2 - ax + mf) / stride).clamp(0.0, max_bin),
        ((bx.y2 - ay + mf) / stride).clamp(0.0, max_bin),
    ];
    for (side, &d) in dists.iter().enumerate() {
        let base = side * reg_max;
        for r in 0..reg_max {
            let diff = r as f32 - d;
            dst[base + r] = (-(diff * diff) * inv_2s2).max(DN_DFL_LOGIT_FLOOR);
        }
    }
}

/// Differentiably decode `[N, 4 * reg_max]` DFL logits anchored at `(ax, ay, st)` (each `[N]`)
/// into input-pixel coordinates `(x1, y1, x2, y2)` (each `[N]`), applying `remove_dfl_margin`
/// when `dfl_margin > 0`.
#[allow(clippy::too_many_arguments)]
fn decode_dn_boxes_raw(
    box_logits: &Tensor,
    ax: &Tensor,
    ay: &Tensor,
    st: &Tensor,
    bins_1d: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let n = ax.numel();
    let dist = box_logits.reshape([n, 4, reg_max])?.softmax(2)?.mul(bins_1d)?.sum(2, false)?;
    let dl = dist.narrow(1, 0, 1)?.squeeze(1)?.mul(st)?;
    let dt = dist.narrow(1, 1, 1)?.squeeze(1)?.mul(st)?;
    let dr = dist.narrow(1, 2, 1)?.squeeze(1)?.mul(st)?;
    let db = dist.narrow(1, 3, 1)?.squeeze(1)?.mul(st)?;
    let mut x1 = ax.sub(&dl)?;
    let mut y1 = ay.sub(&dt)?;
    let mut x2 = ax.add(&dr)?;
    let mut y2 = ay.add(&db)?;
    if dfl_margin > 0 {
        let mf = dfl_margin as f32;
        let dx = x2.sub(&x1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        let dy = y2.sub(&y1)?.relu()?.sub_scalar(0.5)?.mul_scalar(0.5)?.clamp(0.0, mf)?;
        x1 = x1.add(&dx)?;
        y1 = y1.add(&dy)?;
        x2 = x2.sub(&dx)?;
        y2 = y2.sub(&dy)?;
    }
    Ok((x1, y1, x2, y2))
}

fn topk_boxes_from_xyxy(
    x1_raw: Tensor,
    y1_raw: Tensor,
    x2_raw: Tensor,
    y2_raw: Tensor,
    shape: [usize; 2],
    img_h: f32,
    img_w: f32,
) -> Result<TopkBoxes> {
    let x1 = x1_raw.clamp(0.0, img_w)?.reshape(shape)?;
    let y1 = y1_raw.clamp(0.0, img_h)?.reshape(shape)?;
    let x2 = x2_raw.clamp(0.0, img_w)?.reshape(shape)?;
    let y2 = y2_raw.clamp(0.0, img_h)?.reshape(shape)?;
    let cx = x1.add(&x2)?.mul_scalar(0.5)?;
    let cy = y1.add(&y2)?.mul_scalar(0.5)?;
    let bw = x2.sub(&x1)?.clamp(1e-3, img_w)?;
    let bh = y2.sub(&y1)?.clamp(1e-3, img_h)?;
    Ok(TopkBoxes { x1, y1, x2, y2, cx, cy, bw, bh })
}

fn reshape_topk_boxes(b: &TopkBoxes, shape: [usize; 2]) -> Result<TopkBoxes> {
    Ok(TopkBoxes {
        x1: b.x1.reshape(shape)?,
        y1: b.y1.reshape(shape)?,
        x2: b.x2.reshape(shape)?,
        y2: b.y2.reshape(shape)?,
        cx: b.cx.reshape(shape)?,
        cy: b.cy.reshape(shape)?,
        bw: b.bw.reshape(shape)?,
        bh: b.bh.reshape(shape)?,
    })
}

/// Build the full joint `[B, 1, K + N_dn, K + N_dn]` block-diagonal additive attention mask
/// (`0.0` allowed, [`CDN_ATTN_MASK_VALUE`] blocked):
/// - Matching queries `0..K` attend ONLY to `0..K` (never to DN queries).
/// - Active DN queries in group `g` attend ONLY to active DN queries in the same group `g`.
/// - Padded DN queries attend ONLY to themselves (`j == i`) to prevent softmax NaNs.
#[cfg(test)]
pub(super) fn build_cdn_block_mask(
    k_match: usize,
    g_eff: usize,
    max_gt: usize,
    gt_counts: &[usize],
    dev: Device,
) -> Result<Tensor> {
    let b = gt_counts.len();
    let s = 2 * max_gt;
    let n_dn = g_eff * s;
    let t = k_match + n_dn;
    let mut data = vec![CDN_ATTN_MASK_VALUE; b * t * t];
    for (bi, &n_gt) in gt_counts.iter().enumerate() {
        let base = bi * t * t;
        // Matching block [0..k_match, 0..k_match].
        for i in 0..k_match {
            let row = base + i * t;
            for j in 0..k_match {
                data[row + j] = 0.0;
            }
        }
        // Per-group DN blocks [k_match + g*s .. k_match + (g+1)*s].
        let is_active = |slot: usize| (slot % max_gt) < n_gt;
        for g in 0..g_eff {
            let off = k_match + g * s;
            for si in 0..s {
                let row = base + (off + si) * t;
                if is_active(si) {
                    for sj in 0..s {
                        if is_active(sj) {
                            data[row + off + sj] = 0.0;
                        }
                    }
                } else {
                    data[row + off + si] = 0.0;
                }
            }
        }
    }
    Ok(Tensor::from_vec(data, [b, 1, t, t])?.to_device(dev)?)
}

/// Build the factored `[B * G, 1, S, S]` within-group padding mask (`None` when no image has padding).
fn build_dn_group_mask(
    g_eff: usize,
    max_gt: usize,
    gt_counts: &[usize],
    dev: Device,
) -> Result<Option<Tensor>> {
    if gt_counts.iter().all(|&c| c == max_gt) {
        return Ok(None);
    }
    let b = gt_counts.len();
    let s = 2 * max_gt;
    let mut data = vec![CDN_ATTN_MASK_VALUE; b * g_eff * s * s];
    for (bi, &n_gt) in gt_counts.iter().enumerate() {
        let is_active = |slot: usize| (slot % max_gt) < n_gt;
        for g in 0..g_eff {
            let base = (bi * g_eff + g) * s * s;
            for si in 0..s {
                let row = base + si * s;
                if is_active(si) {
                    for sj in 0..s {
                        if is_active(sj) {
                            data[row + sj] = 0.0;
                        }
                    }
                } else {
                    data[row + si] = 0.0;
                }
            }
        }
    }
    Ok(Some(Tensor::from_vec(data, [b * g_eff, 1, s, s])?.to_device(dev)?))
}

/// Prepare a deterministic batch of paired positive + hard-negative denoising queries on `dev`.
/// Returns `Ok(None)` when every image in the batch has 0 active GT boxes.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_dn_batch(
    sp: &SparseQueryRefiner,
    cdn_in: &SparseCdnInput<'_>,
    level_hw: [(usize, usize); 3],
    img_h: f32,
    img_w: f32,
    bins: &Tensor,
    dev: Device,
) -> Result<Option<DnBatch>> {
    let b = cdn_in.targets.len();
    let active = collect_active_gts(cdn_in.targets, sp.num_classes, img_w, img_h, cdn_in.loss_cfg)?;
    let gt_counts: Vec<usize> = active.iter().map(Vec::len).collect();
    let max_gt = gt_counts.iter().copied().max().unwrap_or(0);
    if max_gt == 0 {
        return Ok(None);
    }

    let groups_req = cdn_in.cdn_cfg.num_groups.clamp(1, SPARSE_CDN_MAX_GROUPS);
    let group_size = 2 * max_gt;
    let g_eff = groups_req.min(SPARSE_CDN_MAX_QUERIES / group_size).max(1);
    let n_dn = g_eff * group_size;
    let n_tot = b * n_dn;
    let ch_box = 4 * sp.reg_max;
    let nc = sp.num_classes;

    let mut box_base = vec![0.0f32; n_tot * ch_box];
    let mut cls_base = vec![0.0f32; n_tot * nc];
    let mut max_cls = vec![0.0f32; n_tot];
    let mut ax_vec = vec![0.5 * sp.strides[0] as f32; n_tot];
    let mut ay_vec = vec![0.5 * sp.strides[0] as f32; n_tot];
    let mut st_vec = vec![sp.strides[0] as f32; n_tot];
    let mut gt_boxes = vec![0.0f32; n_tot * 4];
    let mut pos_onehot = vec![0.0f32; n_tot * nc];
    let mut pos_weight = vec![0.0f32; n_tot];
    let mut active_mask = vec![0.0f32; n_tot];
    let mut rng = Rng::seed(cdn_in.seed);
    let mut sum_pos_w = 0.0f64;
    let dummy_box = Xyxy::new(0.0, 0.0, 1.0, 1.0);

    for (bi, gts) in active.iter().enumerate() {
        for g in 0..g_eff {
            for slot in 0..group_size {
                let idx = (bi * g_eff + g) * group_size + slot;
                let is_neg = slot >= max_gt;
                let m = slot % max_gt;
                if m >= gts.len() {
                    // Padded slot: valid finite dummy box/anchor, zero cls/loss masks.
                    encode_dfl_prior(
                        &mut box_base[idx * ch_box..(idx + 1) * ch_box],
                        dummy_box,
                        ax_vec[idx],
                        ay_vec[idx],
                        st_vec[idx],
                        sp.reg_max,
                        sp.dfl_margin,
                    );
                    gt_boxes[idx * 4 + 2] = 1.0;
                    gt_boxes[idx * 4 + 3] = 1.0;
                    continue;
                }
                let gt = gts[m];
                let noisy_box =
                    jitter_box(gt.box_px, is_neg, cdn_in.cdn_cfg.box_noise_scale, img_w, img_h, &mut rng);
                let (ax, ay, st) = select_anchor_for_box(
                    noisy_box,
                    level_hw,
                    sp.strides,
                    sp.reg_max,
                    sp.dfl_margin,
                    cdn_in.cdn_cfg.box_noise_scale,
                );
                (ax_vec[idx], ay_vec[idx], st_vec[idx]) = (ax, ay, st);
                encode_dfl_prior(
                    &mut box_base[idx * ch_box..(idx + 1) * ch_box],
                    noisy_box,
                    ax,
                    ay,
                    st,
                    sp.reg_max,
                    sp.dfl_margin,
                );

                // Class noise flips the residual class prior (`dn_cls_base`, before `delta_cls` is
                // added) for positive DN queries; single-class models keep `gt.label == 0`.
                let noisy_cls = if !is_neg && nc > 1 && rng.next_f32() < cdn_in.cdn_cfg.cls_noise_prob {
                    let off = (rng.next_u64() as usize) % (nc - 1);
                    if off >= gt.label { off + 1 } else { off }
                } else {
                    gt.label
                };
                let c_row = &mut cls_base[idx * nc..(idx + 1) * nc];
                c_row.fill(DN_CLS_BG_PRIOR);
                c_row[noisy_cls] = DN_CLS_POS_PRIOR;
                max_cls[idx] = DN_CLS_POS_PRIOR;
                active_mask[idx] = 1.0;

                if !is_neg {
                    gt_boxes[idx * 4] = gt.box_px.x1;
                    gt_boxes[idx * 4 + 1] = gt.box_px.y1;
                    gt_boxes[idx * 4 + 2] = gt.box_px.x2;
                    gt_boxes[idx * 4 + 3] = gt.box_px.y2;
                    pos_onehot[idx * nc + gt.label] = 1.0;
                    pos_weight[idx] = gt.weight;
                    sum_pos_w += f64::from(gt.weight);
                } else {
                    gt_boxes[idx * 4 + 2] = 1.0;
                    gt_boxes[idx * 4 + 3] = 1.0;
                }
            }
        }
    }

    let _g = no_grad();
    let (
        dn_box_base,
        dn_cls_base,
        dn_max_cls,
        dn_iou_base,
        dn_ax,
        dn_ay,
        dn_st,
        sampling_boxes,
        grouped_boxes,
        group_mask,
        gt_boxes,
        pos_onehot,
        pos_weight,
        active_mask,
    ) = folo_core::with_autocast(false, || -> Result<_> {
        let dn_box_base = Tensor::from_vec(box_base, [b * g_eff, group_size, ch_box])?.to_device(dev)?;
        let dn_cls_base = Tensor::from_vec(cls_base, [b * g_eff, group_size, nc])?.to_device(dev)?;
        let dn_max_cls = Tensor::from_vec(max_cls, [b, n_dn])?.to_device(dev)?;
        let dn_iou_base = Tensor::zeros_with([b, n_dn], DType::F32, dev)?;
        let dn_ax = Tensor::from_vec(ax_vec, [n_tot])?.to_device(dev)?;
        let dn_ay = Tensor::from_vec(ay_vec, [n_tot])?.to_device(dev)?;
        let dn_st = Tensor::from_vec(st_vec, [n_tot])?.to_device(dev)?;
        let bins_1d = bins.reshape([1, 1, sp.reg_max])?;
        let (sx1, sy1, sx2, sy2) = decode_dn_boxes_raw(
            &dn_box_base.reshape([n_tot, ch_box])?,
            &dn_ax,
            &dn_ay,
            &dn_st,
            &bins_1d,
            sp.reg_max,
            sp.dfl_margin,
        )?;
        let sampling_boxes = topk_boxes_from_xyxy(sx1, sy1, sx2, sy2, [b, n_dn], img_h, img_w)?;
        let grouped_boxes = reshape_topk_boxes(&sampling_boxes, [b * g_eff, group_size])?;
        let group_mask = build_dn_group_mask(g_eff, max_gt, &gt_counts, dev)?;
        let gt_boxes = Tensor::from_vec(gt_boxes, [n_tot, 4])?.to_device(dev)?;
        let pos_onehot = Tensor::from_vec(pos_onehot, [n_tot, nc])?.to_device(dev)?;
        let pos_weight = Tensor::from_vec(pos_weight, [n_tot])?.to_device(dev)?;
        let active_mask = Tensor::from_vec(active_mask, [n_tot, 1])?.to_device(dev)?;
        Ok((
            dn_box_base,
            dn_cls_base,
            dn_max_cls,
            dn_iou_base,
            dn_ax,
            dn_ay,
            dn_st,
            sampling_boxes,
            grouped_boxes,
            group_mask,
            gt_boxes,
            pos_onehot,
            pos_weight,
            active_mask,
        ))
    })?;

    Ok(Some(DnBatch {
        b,
        g_eff,
        #[cfg(test)]
        max_gt,
        group_size,
        n_dn,
        norm_pos: (sum_pos_w as f32).max(1.0),
        #[cfg(test)]
        gt_counts,
        dn_box_base,
        dn_cls_base,
        dn_max_cls,
        dn_iou_base,
        dn_ax,
        dn_ay,
        dn_st,
        sampling_boxes,
        grouped_boxes,
        group_mask,
        gt_boxes,
        pos_onehot,
        pos_weight,
        active_mask,
    }))
}

/// Device-native smooth CIoU + Charbonnier normalized L1 box loss and plain IoU (zero host syncs).
fn dn_box_ciou_l1(
    pd_x1: &Tensor,
    pd_y1: &Tensor,
    pd_x2: &Tensor,
    pd_y2: &Tensor,
    gt_boxes: &Tensor,
    img_h: f32,
    img_w: f32,
) -> folo_core::Result<(Tensor, Tensor)> {
    let gt_x1 = gt_boxes.narrow(1, 0, 1)?.squeeze(1)?;
    let gt_y1 = gt_boxes.narrow(1, 1, 1)?.squeeze(1)?;
    let gt_x2 = gt_boxes.narrow(1, 2, 1)?.squeeze(1)?;
    let gt_y2 = gt_boxes.narrow(1, 3, 1)?.squeeze(1)?;

    let w1 = pd_x2.sub(pd_x1)?.relu()?.add_scalar(EPS)?;
    let h1 = pd_y2.sub(pd_y1)?.relu()?.add_scalar(EPS)?;
    let w2 = gt_x2.sub(&gt_x1)?.relu()?.add_scalar(EPS)?;
    let h2 = gt_y2.sub(&gt_y1)?.relu()?.add_scalar(EPS)?;

    let iw = pd_x2.minimum(&gt_x2)?.sub(&pd_x1.maximum(&gt_x1)?)?.relu()?;
    let ih = pd_y2.minimum(&gt_y2)?.sub(&pd_y1.maximum(&gt_y1)?)?.relu()?;
    let inter = iw.mul(&ih)?;
    let union = w1.mul(&h1)?.add(&w2.mul(&h2)?)?.sub(&inter)?.relu()?.add_scalar(EPS)?;
    let iou = inter.div(&union)?;

    let cw = pd_x2.maximum(&gt_x2)?.sub(&pd_x1.minimum(&gt_x1)?)?.relu()?;
    let ch = pd_y2.maximum(&gt_y2)?.sub(&pd_y1.minimum(&gt_y1)?)?.relu()?;
    let dx = gt_x1.add(&gt_x2)?.sub(pd_x1)?.sub(pd_x2)?;
    let dy = gt_y1.add(&gt_y2)?.sub(pd_y1)?.sub(pd_y2)?;
    let rho2 = dx.square()?.add(&dy.square()?)?.mul_scalar(0.25)?;
    let c2 = cw.square()?.add(&ch.square()?)?.add_scalar(EPS)?;
    let rho2_over_c2 = rho2.div(&c2)?;

    // Smooth device-native aspect term matching CIoU without host sync:
    // atan(w/h) - pi/4 = atan((w - h)/(w + h)) ≈ u / (1 + 0.28125 * u^2).
    let aspect = |w: &Tensor, h: &Tensor| -> folo_core::Result<Tensor> {
        let u = w.sub(h)?.div(&w.add(h)?.add_scalar(EPS)?)?;
        u.div(&u.square()?.mul_scalar(0.28125)?.add_scalar(1.0)?)
    };
    let v = aspect(&w2, &h2)?
        .sub(&aspect(&w1, &h1)?)?
        .square()?
        .mul_scalar(4.0 / (std::f32::consts::PI * std::f32::consts::PI))?;
    let alpha = folo_core::with_no_grad(|| {
        let raw = v.sub(&iou)?.add_scalar(1.0 + EPS)?;
        v.div(&raw.maximum_scalar(EPS)?)
    })?;
    let ciou_loss = iou.rsub_scalar(1.0)?.add(&rho2_over_c2)?.add(&v.mul(&alpha)?)?;

    // Smooth Charbonnier L1 on normalized xyxy coordinates in [0, 1].
    let smooth_abs = |d: Tensor| d.square()?.add_scalar(1e-6)?.sqrt()?.sub_scalar(1e-3);
    let l1 = smooth_abs(pd_x1.sub(&gt_x1)?.div_scalar(img_w)?)?
        .add(&smooth_abs(pd_y1.sub(&gt_y1)?.div_scalar(img_h)?)?)?
        .add(&smooth_abs(pd_x2.sub(&gt_x2)?.div_scalar(img_w)?)?)?
        .add(&smooth_abs(pd_y2.sub(&gt_y2)?.div_scalar(img_h)?)?)?;
    Ok((ciou_loss.add(&l1)?, iou))
}

/// Device-native CDN classification loss supporting Plain BCE, MAL, VFL, and QFL (zero host syncs).
fn dn_cls_loss(
    logits: &Tensor,
    pos_onehot: &Tensor,
    pos_weight: &Tensor,
    active_mask: &Tensor,
    iou_det: &Tensor,
    loss_cfg: &LossConfig,
) -> folo_core::Result<Tensor> {
    let (neg_sc, neg_gm, uses_quality) = match loss_cfg.cls_loss {
        ClsLossKind::Bce => (1.0f32, loss_cfg.mal_gamma, loss_cfg.mal_gamma > 0.0),
        ClsLossKind::Vfl => (loss_cfg.vfl_alpha, loss_cfg.vfl_gamma, true),
        ClsLossKind::Qfl => (1.0f32, loss_cfg.qfl_beta, true),
    };
    let (t_mat, bg_mask) = folo_core::with_no_grad(|| -> folo_core::Result<(Tensor, Tensor)> {
        let q = if uses_quality { iou_det.clamp(0.05, 1.0)?.mul(pos_weight)? } else { pos_weight.clone() };
        let t_mat = pos_onehot.mul(&q.unsqueeze(1)?)?;
        let bg_mask = active_mask.sub(pos_onehot)?;
        Ok((t_mat, bg_mask))
    })?;

    let sp = logits.softplus()?;
    let neg_base = if neg_gm == 2.0 {
        logits.sigmoid()?.square()?.mul(&sp)?
    } else if neg_gm == 1.0 {
        logits.sigmoid()?.mul(&sp)?
    } else if neg_gm > 0.0 {
        logits.neg()?.softplus()?.mul_scalar(-neg_gm)?.exp()?.mul(&sp)?
    } else {
        sp.clone()
    };
    let neg_scaled = if neg_sc == 1.0 { neg_base } else { neg_base.mul_scalar(neg_sc)? };
    let neg_loss = neg_scaled.mul(&bg_mask)?;

    let bce_pos = sp.sub(&logits.mul(&t_mat)?)?;
    let pos_loss = match loss_cfg.cls_loss {
        ClsLossKind::Bce => bce_pos.mul(pos_onehot)?,
        ClsLossKind::Vfl => bce_pos.mul(&t_mat)?,
        ClsLossKind::Qfl if loss_cfg.qfl_beta == 0.0 => bce_pos.mul(pos_onehot)?,
        ClsLossKind::Qfl => {
            let d = logits.sigmoid()?.sub(&t_mat)?;
            let w = if loss_cfg.qfl_beta == 2.0 {
                d.square()?
            } else if loss_cfg.qfl_beta == 1.0 {
                d.square()?.add_scalar(1e-12)?.sqrt()?
            } else {
                d.square()?.add_scalar(1e-12)?.sqrt()?.powf(loss_cfg.qfl_beta)?
            };
            w.mul(&bce_pos)?.mul(pos_onehot)?
        }
    };
    neg_loss.add(&pos_loss)?.sum_all()
}

type DecodedDnBoxes = (Tensor, Tensor, Tensor, Tensor);

/// Evaluate one decoder layer's CDN loss (`box + cls + optional iou`) strictly in `F32`, also
/// returning the decoded pixel-space boxes `(x1, y1, x2, y2)` so iterative CDN layers reuse them
/// directly without repeating `decode_dn_boxes_raw`.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdn_layer_loss(
    dn: &DnBatch,
    d_box: &Tensor,
    d_cls: &Tensor,
    d_iou: Option<&Tensor>,
    bins_1d: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
    img_h: f32,
    img_w: f32,
    loss_cfg: &LossConfig,
    iou_loss_gain: f32,
) -> Result<(Tensor, DecodedDnBoxes)> {
    let n_tot = dn.b * dn.n_dn;
    let ch_box = 4 * reg_max;
    let nc = dn.dn_cls_base.dims()[2];
    let inv_norm = 1.0 / dn.norm_pos;

    folo_core::with_autocast(false, || -> Result<(Tensor, DecodedDnBoxes)> {
        let box_logits = dn.dn_box_base.add(d_box)?.reshape([n_tot, ch_box])?;
        let (pd_x1, pd_y1, pd_x2, pd_y2) =
            decode_dn_boxes_raw(&box_logits, &dn.dn_ax, &dn.dn_ay, &dn.dn_st, bins_1d, reg_max, dfl_margin)?;
        let (box_per_q, iou) = dn_box_ciou_l1(&pd_x1, &pd_y1, &pd_x2, &pd_y2, &dn.gt_boxes, img_h, img_w)?;
        let l_box = box_per_q.mul(&dn.pos_weight)?.sum_all()?.mul_scalar(loss_cfg.box_gain * inv_norm)?;

        let iou_det = folo_core::with_no_grad(|| iou.clamp(0.0, 1.0))?;
        let cls_logits = dn.dn_cls_base.add(d_cls)?.reshape([n_tot, nc])?;
        let l_cls =
            dn_cls_loss(&cls_logits, &dn.pos_onehot, &dn.pos_weight, &dn.active_mask, &iou_det, loss_cfg)?
                .mul_scalar(loss_cfg.cls_gain * inv_norm)?;

        let mut total = l_box.add(&l_cls)?;
        if let Some(di) = d_iou
            && iou_loss_gain > 0.0
        {
            let iou_logits = di.reshape([n_tot])?;
            let bce_iou = iou_logits.softplus()?.sub(&iou_logits.mul(&iou_det)?)?;
            let l_iou = bce_iou.mul(&dn.pos_weight)?.sum_all()?.mul_scalar(iou_loss_gain * inv_norm)?;
            total = total.add(&l_iou)?;
        }
        Ok((total, (pd_x1, pd_y1, pd_x2, pd_y2)))
    })
}

/// Run the full Contrastive Denoising Training branch sharing `p3/p4/p5`, `query_proj`, `layers`,
/// `out_norm`, and `delta_box`/`delta_cls`/`delta_iou`, returning the batch-scaled scalar `F32` loss
/// (`B * cdn_gain * mean_l(L_dn^l)`). Returns a graph-connected `F32` zero when all images have 0 GTs.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_cdn_branch(
    sp: &SparseQueryRefiner,
    p3: &Tensor,
    p4: &Tensor,
    p5: &Tensor,
    level_hw: [(usize, usize); 3],
    bins: &Tensor,
    img_h: f32,
    img_w: f32,
    cdn_in: &SparseCdnInput<'_>,
) -> Result<Tensor> {
    let b = p3.dims()[0];
    if cdn_in.targets.len() != b {
        return Err(Error::Invalid(format!(
            "SparseQueryRefiner CDN: targets len {} != batch size {b}",
            cdn_in.targets.len()
        )));
    }
    let dev = p3.device();
    let Some(dn) = prepare_dn_batch(sp, cdn_in, level_hw, img_h, img_w, bins, dev)? else {
        return Ok(zero_connected("sparse_cdn_zero", &[p3, p4, p5])?);
    };

    // 1. Sample 9-point multi-scale features & 7-D box geometry using the exact same refiner sampler.
    let (dn_s3, dn_s4, dn_s5, dn_geom) = folo_core::with_autocast(false, || -> Result<_> {
        let (px, py) = canonical_9pt_coords(&dn.sampling_boxes)?;
        let s3 = sample_9pt_level(p3, &px, &py, sp.strides[0], dn.n_dn)?;
        let s4 = sample_9pt_level(p4, &px, &py, sp.strides[1], dn.n_dn)?;
        let s5 = sample_9pt_level(p5, &px, &py, sp.strides[2], dn.n_dn)?;
        let geom = box_geometry_embedding(&dn.sampling_boxes, &dn.dn_max_cls, &dn.dn_iou_base, img_h, img_w)?;
        Ok((s3, s4, s5, geom))
    })?;
    let q_in = Tensor::cat(&[&dn_s3, &dn_s4, &dn_s5, &dn_geom], 2)?;
    let mut q = lin_f32(&sp.query_proj, &q_in)?.reshape([dn.b * dn.g_eff, dn.group_size, sp.d_q])?;

    // 2. Run L decoder layers on factored per-group DN sequences [B * G, S, d_q] (exact mathematical
    //    equivalence to joint block-diagonal masked attention with zero leakage into matching queries),
    //    supervising every layer through the shared out_norm + delta_* heads and—when `sp.is_iterative()`
    //    is enabled—re-sampling 9-point [P3, P4, P5] features + refreshing geometry at intermediate box updates.
    let bins_1d = bins.reshape([1, 1, sp.reg_max])?;
    let eval_layer = |q_l: &Tensor| -> Result<(Tensor, DecodedDnBoxes)> {
        let q_out = layer_norm_f32(&sp.out_norm, q_l)?;
        let d_box = lin_f32(&sp.delta_box, &q_out)?;
        let d_cls = lin_f32(&sp.delta_cls, &q_out)?;
        let d_iou = sp.delta_iou.as_ref().map(|h| lin_f32(h, &q_out)).transpose()?;
        cdn_layer_loss(
            &dn,
            &d_box,
            &d_cls,
            d_iou.as_ref(),
            &bins_1d,
            sp.reg_max,
            sp.dfl_margin,
            img_h,
            img_w,
            cdn_in.loss_cfg,
            cdn_in.iou_loss_gain,
        )
    };

    let num_layers = sp.layers.len().max(1) as f32;
    let loss_sum = if sp.layers.is_empty() {
        eval_layer(&q)?.0
    } else {
        let mut cur_grouped: Option<TopkBoxes> = None;
        let mut boxes_xyxy = None;
        let mut geo_rel = None;
        let last_idx = sp.layers.len() - 1;
        let mut acc: Option<Tensor> = None;
        for (li, blk) in sp.layers.items().iter().enumerate() {
            let cur_boxes_ref = cur_grouped.as_ref().unwrap_or(&dn.grouped_boxes);
            q = blk.forward_with_topk_boxes_and_mask(
                &q,
                cur_boxes_ref,
                &mut boxes_xyxy,
                &mut geo_rel,
                dn.group_mask.as_ref(),
            )?;
            let (term, (rx1, ry1, rx2, ry2)) = eval_layer(&q)?;
            acc = Some(match acc {
                Some(prev) => prev.add(&term)?,
                None => term,
            });
            if sp.is_iterative() && li < last_idx {
                let (r_q_in, r_grouped) = folo_core::with_autocast(false, || -> Result<_> {
                    let r_sampling = topk_boxes_from_xyxy(rx1, ry1, rx2, ry2, [dn.b, dn.n_dn], img_h, img_w)?;
                    let r_grouped = reshape_topk_boxes(&r_sampling, [dn.b * dn.g_eff, dn.group_size])?;
                    let (px, py) = canonical_9pt_coords(&r_sampling)?;
                    let r_s3 = sample_9pt_level(p3, &px, &py, sp.strides[0], dn.n_dn)?;
                    let r_s4 = sample_9pt_level(p4, &px, &py, sp.strides[1], dn.n_dn)?;
                    let r_s5 = sample_9pt_level(p5, &px, &py, sp.strides[2], dn.n_dn)?;
                    let r_geom =
                        box_geometry_embedding(&r_sampling, &dn.dn_max_cls, &dn.dn_iou_base, img_h, img_w)?;
                    let r_q_in = Tensor::cat(&[&r_s3, &r_s4, &r_s5, &r_geom], 2)?;
                    Ok((r_q_in, r_grouped))
                })?;
                let q_ref =
                    lin_f32(&sp.query_proj, &r_q_in)?.reshape([dn.b * dn.g_eff, dn.group_size, sp.d_q])?;
                q = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
                    let gamma = to_f32(sp.iter_gammas()[li].clone())?.reshape([1, 1, sp.d_q])?;
                    q.add(&q_ref.mul(&gamma)?)
                })?;
                cur_grouped = Some(r_grouped);
                boxes_xyxy = None;
                geo_rel = None;
            }
        }
        acc.expect("at least one DN layer")
    };
    let scale = (dn.b as f32) * cdn_in.cdn_gain / num_layers;
    Ok(loss_sum.mul_scalar(scale)?)
}
