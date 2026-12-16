//! Variance-reduced diverse multi-future Rectified Flow sampling (`Antithetic`, `Orthogonal`, and
//! `AntitheticOrthogonal` noise ensembles) for [`OmniModel`].
//!
//! At real-time ensemble budgets (`K = 4` or `K = 8`), standard i.i.d. Gaussian noise suffers from
//! small-sample Monte-Carlo clumping where multiple draws collapse into the same mode. Structuring
//! the initial noise tensor `[K, C, H, W]` into antithetic pairs `(z, -z)` and/or Gram-Schmidt
//! orthogonalized Gaussian vectors widens angular coverage and lowers Monte-Carlo estimator
//! variance for linear, monotonic, and many smooth nonlinear functionals (note that purely even
//! functionals such as `f(z) = z_0^2` do not benefit from antithetic pairing). In exact arithmetic
//! with ideal Gaussian draws, retaining each row's radial norm `||g_k||_2` preserves marginal
//! `N(0, I)` statistics blockwise (subject in practice to `f32`/`f64` rounding and collinearity
//! fallbacks).
//!
//! Pure deterministic IEEE arithmetic (zero `libm` dependency, zero `unsafe`, `wasm32`-clean;
//! standalone [`sample_diverse_noise`] and CPU rollouts work on `wasm32`, while synchronous GPU
//! readback in [`sample_diverse_futures`] rejects browser WebGPU just like other sync engines).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_vision::nms::{Detection, NmsConfig, NmsKind};
use folo_world::{SampleConfig, WorldActionConfig};
use serde::{Deserialize, Serialize};

use crate::error::{
    OmniError, Result, bail_omni, builder_setters, check_ge1, check_prob_f32, check_range_usize, ensure_omni,
};

use super::helpers::{
    check_wasm_gpu_readback, checked_shape_bytes, done_and_alive_probs_f64, empty_action_history,
    encode_context_frames, encode_prev_n3_from_context, future_pyramid_pixel_hw, init_memory, neg_one_to_u8,
    prepare_action_batch_tensor, tile_batch, validate_omni_model_codec,
};
use super::sampler::sample_next_frame_omni_cached_cfg;
use super::{OmniModel, cast_dtype_device, decode_symlog_rewards, download_pair_f32, validate_memory_out};

/// Minimum L2 norm accepted before redrawing or falling back to an orthogonal standard basis vector.
const ORTHO_NORM_EPS: f64 = 1e-12;
/// Maximum Gaussian redraw attempts for a degenerate near-zero or collinear draw.
const MAX_ORTHO_REDRAWS: usize = 8;
/// Domain-separation salt mixed into per-step RNG seeds for [`sample_diverse_futures`].
const DIVERSE_STEP_SEED_SALT: u64 = 0x4449_5645; // "DIVE"

/// Variance-reduction noise ensemble strategy for multi-future Rectified Flow rollouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiverseNoiseStrategy {
    /// Standard i.i.d. `N(0, I)` Gaussian noise across all `K` branches.
    #[default]
    Independent,
    /// Antithetic pairs `(z, -z)` across branches; if `K` is odd, the final branch is an
    /// independent `N(0, I)` draw.
    Antithetic,
    /// Gram-Schmidt orthonormalized Gaussian rows across flattened `[C * H * W]` vectors in blocks
    /// of up to `D = C * H * W`, each rescaled by its original finite i.i.d. Gaussian L2 norm
    /// `||g_k||_2` so every branch preserves marginal `N(0, I)` radial statistics in exact arithmetic
    /// (subject to float rounding and degenerate-direction fallbacks) while any two branches in the
    /// same block satisfy `cos(z_i, z_j) == 0`.
    Orthogonal,
    /// Combines [`Self::Antithetic`] and [`Self::Orthogonal`]: generates `m = K.div_ceil(2)`
    /// blockwise orthogonal Gaussian vectors via [`Self::Orthogonal`] and pairs each `v_i` with
    /// `-v_i` to fill `K` slots — yielding exact zero sample mean for even `K` and orthogonality
    /// across distinct pairs within each block of up to `D` base vectors.
    AntitheticOrthogonal,
}

/// Configuration for [`sample_diverse_futures`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiverseFutureConfig {
    /// Number of parallel future trajectories `K` to roll out in a single batch (`1..=64`, default `4`).
    pub num_futures: usize,
    /// Autoregressive rollout horizon in environment steps (`1..=64`, default `1`).
    pub horizon: usize,
    /// Initial noise correlation strategy across the `K` branches (default
    /// [`DiverseNoiseStrategy::AntitheticOrthogonal`]).
    pub strategy: DiverseNoiseStrategy,
    /// Base RNG seed for deterministic noise generation (default `0`).
    pub seed: u64,
    /// Whether to decode RGB frames via `model.codec()` in addition to detections (default `false`).
    pub decode_frames: bool,
}

impl Default for DiverseFutureConfig {
    fn default() -> Self {
        Self {
            num_futures: 4,
            horizon: 1,
            strategy: DiverseNoiseStrategy::AntitheticOrthogonal,
            seed: 0,
            decode_frames: false,
        }
    }
}

impl DiverseFutureConfig {
    builder_setters! {
        /// Set the number of parallel futures `K` (`1..=64`).
        with_num_futures(num_futures: usize);
        /// Set the autoregressive rollout horizon (`1..=64`).
        with_horizon(horizon: usize);
        /// Set the variance-reduction [`DiverseNoiseStrategy`].
        with_strategy(strategy: DiverseNoiseStrategy);
        /// Set the deterministic base RNG seed.
        with_seed(seed: u64);
        /// Toggle RGB frame decoding (`decode_frames`).
        with_decode_frames(decode_frames: bool);
    }

    /// Validate that `num_futures` and `horizon` lie in `1..=64`.
    pub fn validate(&self) -> Result<()> {
        check_range_usize("DiverseFutureConfig", "num_futures", self.num_futures, 1, 64)?;
        check_range_usize("DiverseFutureConfig", "horizon", self.horizon, 1, 64)?;
        Ok(())
    }
}

/// Dispersion and angular-diversity diagnostics measured across the `K` sampled futures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiverseFutureMetrics {
    /// Mean pairwise L2 distance between the `K` final-step predicted state tensors in `F32`
    /// (`0.0` when `K == 1`).
    pub mean_pairwise_l2: f32,
    /// Mean absolute cosine similarity across all unordered pairs `(i, j)` (`i < j`) of initial
    /// step-0 noise draws (`0.0` when `K == 1`).
    ///
    /// For [`DiverseNoiseStrategy::Orthogonal`] (`K <= D`) this is `~0.0`; for
    /// [`DiverseNoiseStrategy::AntitheticOrthogonal`] (`K.div_ceil(2) <= D`) cross-pair cosines
    /// are `0.0` while the `K / 2` antithetic pairs have `cos = -1.0` (`|cos| = 1.0`), yielding
    /// `(K / 2) / (K * (K - 1) / 2)`.
    pub mean_noise_abs_cosine: f32,
    /// Mean symmetric pairwise nearest-box centroid L2 distance (in pixel coordinates) across the
    /// `K` branches' final-step detections (`0.0` when `K == 1` or when no pair has detections in
    /// both branches).
    pub box_centroid_dispersion: f32,
}

/// Result of a variance-reduced multi-future rollout from [`sample_diverse_futures`].
#[derive(Debug, Clone)]
pub struct DiverseFutureResult {
    /// Variance-reduction noise strategy used to generate the ensemble.
    pub strategy: DiverseNoiseStrategy,
    /// Predicted object detections indexed as `[branch][horizon_step]` in pixel coordinates.
    pub branch_detections: Vec<Vec<Vec<Detection>>>,
    /// Optional predicted scalar rewards indexed as `[branch][horizon_step]` when the model has a
    /// reward/done head.
    pub branch_rewards: Option<Vec<Vec<f32>>>,
    /// Optional predicted termination probabilities `P(terminated)` in `[0, 1]` indexed as
    /// `[branch][horizon_step]` when the model has a reward/done head.
    pub branch_done_probs: Option<Vec<Vec<f32>>>,
    /// Optional decoded RGB frames indexed as `[branch][horizon_step]` when
    /// [`DiverseFutureConfig::decode_frames`] is `true`.
    pub branch_frames: Option<Vec<Vec<Image>>>,
    /// Dispersion and angular-diversity diagnostics across the `K` futures.
    pub metrics: DiverseFutureMetrics,
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm_f64(a: &[f64]) -> f64 {
    a.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Apply two-pass Modified Gram-Schmidt (DGKS re-orthogonalization) to `v` against the first
/// `count` orthonormal rows stored densely in `q_buf` (`row * d .. (row + 1) * d`).
fn mgs_project_out(v: &mut [f64], q_buf: &[f64], count: usize, d: usize) {
    for _pass in 0..2 {
        for prev in 0..count {
            let q = &q_buf[prev * d..(prev + 1) * d];
            let dot = dot_f64(v, q);
            for (vi, &qi) in v.iter_mut().zip(q) {
                *vi -= dot * qi;
            }
        }
    }
}

/// Deterministic fallback finding the standard basis vector `e_idx` with the largest residual
/// norm orthogonal to `q_buf[0..count]` (guaranteed `>= 1 / sqrt(d) > 0` whenever `count < d`).
fn fallback_orthogonal_unit(v: &mut [f64], q_buf: &[f64], count: usize, d: usize) {
    let mut best_norm = -1.0f64;
    let mut best_vec = vec![0.0f64; d];
    for basis_idx in 0..d {
        v.fill(0.0);
        v[basis_idx] = 1.0;
        mgs_project_out(v, q_buf, count, d);
        let n = norm_f64(v);
        if n > best_norm {
            best_norm = n;
            best_vec.copy_from_slice(v);
            if n > 0.5 {
                break;
            }
        }
    }
    let inv = if best_norm > 0.0 { 1.0 / best_norm } else { 1.0 };
    for (dst, &src) in v.iter_mut().zip(&best_vec) {
        *dst = src * inv;
    }
}

/// Draw a Gaussian vector of length `d` into `draw_f32` and promote it to `dst_f64`, returning its
/// exact `f64` L2 norm.
fn draw_gaussian_f64(draw_f32: &mut [f32], dst_f64: &mut [f64], rng: &mut Rng) -> f64 {
    rng.fill_normal(draw_f32, 0.0, 1.0);
    let mut sum_sq = 0.0f64;
    for (dst, &src) in dst_f64.iter_mut().zip(draw_f32.iter()) {
        let val = f64::from(src);
        *dst = val;
        sum_sq += val * val;
    }
    sum_sq.sqrt()
}

/// Generate `k` rows of length `d` using blockwise orthogonalized Gaussian sampling in `f32`,
/// preserving each row's exact Gaussian L2 norm `||g_i||_2` so every row keeps exact marginal
/// `N(0, I_d)` distribution while rows in each block of size `<= d` are mutually orthogonal.
fn generate_orthogonal_f32(k: usize, d: usize, rng: &mut Rng) -> Vec<f32> {
    let mut out = vec![0.0f32; k * d];
    let max_block = k.min(d);
    let mut q_buf = vec![0.0f64; max_block * d];
    let mut work = vec![0.0f64; d];
    let mut draw_f32 = vec![0.0f32; d];
    let fallback_radius = (d as f64).sqrt();

    let mut start = 0usize;
    while start < k {
        let block = (k - start).min(d);
        for row in 0..block {
            // Capture the original finite chi(d) radial norm ||g_i||_2 (preserving exact finite
            // near-zero radii while still computing a valid unit direction for `q_buf`).
            let mut radius = draw_gaussian_f64(&mut draw_f32, &mut work, rng);
            let mut attempts = 0usize;
            while !radius.is_finite() && attempts < MAX_ORTHO_REDRAWS {
                radius = draw_gaussian_f64(&mut draw_f32, &mut work, rng);
                attempts += 1;
            }
            if !radius.is_finite() {
                radius = fallback_radius;
            }

            // Orthogonalize against previous unit vectors in this block (2-pass MGS in f64).
            let mut ortho_attempts = 0usize;
            let mut residual_norm;
            loop {
                if norm_f64(&work) <= ORTHO_NORM_EPS {
                    if ortho_attempts >= MAX_ORTHO_REDRAWS {
                        fallback_orthogonal_unit(&mut work, &q_buf, row, d);
                        break;
                    }
                    let _ = draw_gaussian_f64(&mut draw_f32, &mut work, rng);
                    ortho_attempts += 1;
                    continue;
                }
                mgs_project_out(&mut work, &q_buf, row, d);
                residual_norm = norm_f64(&work);
                if residual_norm.is_finite() && residual_norm > ORTHO_NORM_EPS {
                    let inv = 1.0 / residual_norm;
                    for val in &mut work {
                        *val *= inv;
                    }
                    break;
                }
                if ortho_attempts >= MAX_ORTHO_REDRAWS {
                    fallback_orthogonal_unit(&mut work, &q_buf, row, d);
                    break;
                }
                let _ = draw_gaussian_f64(&mut draw_f32, &mut work, rng);
                ortho_attempts += 1;
            }

            q_buf[row * d..(row + 1) * d].copy_from_slice(&work);
            let dst = &mut out[(start + row) * d..(start + row + 1) * d];
            for (o, &q_val) in dst.iter_mut().zip(&work) {
                *o = (q_val * radius) as f32;
            }
        }
        start += block;
    }
    out
}

/// Generate a flat CPU `F32` buffer of length `k * d` according to `strategy`.
fn generate_diverse_noise_cpu_f32(
    k: usize,
    d: usize,
    strategy: DiverseNoiseStrategy,
    rng: &mut Rng,
) -> Vec<f32> {
    match strategy {
        DiverseNoiseStrategy::Independent => {
            let mut out = vec![0.0f32; k * d];
            rng.fill_normal(&mut out, 0.0, 1.0);
            out
        }
        DiverseNoiseStrategy::Antithetic => {
            let mut out = vec![0.0f32; k * d];
            let pairs = k / 2;
            for p in 0..pairs {
                let first_start = (2 * p) * d;
                let second_start = first_start + d;
                rng.fill_normal(&mut out[first_start..second_start], 0.0, 1.0);
                let (left, right) = out.split_at_mut(second_start);
                let src = &left[first_start..second_start];
                let dst = &mut right[..d];
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = -v;
                }
            }
            if k % 2 == 1 {
                rng.fill_normal(&mut out[(k - 1) * d..k * d], 0.0, 1.0);
            }
            out
        }
        DiverseNoiseStrategy::Orthogonal => generate_orthogonal_f32(k, d, rng),
        DiverseNoiseStrategy::AntitheticOrthogonal => {
            let m = k.div_ceil(2);
            let base = generate_orthogonal_f32(m, d, rng);
            let mut out = vec![0.0f32; k * d];
            let pairs = k / 2;
            for p in 0..pairs {
                let src = &base[p * d..(p + 1) * d];
                let even_start = (2 * p) * d;
                let odd_start = even_start + d;
                out[even_start..odd_start].copy_from_slice(src);
                for (o, &v) in out[odd_start..odd_start + d].iter_mut().zip(src) {
                    *o = -v;
                }
            }
            if k % 2 == 1 {
                out[(k - 1) * d..k * d].copy_from_slice(&base[(m - 1) * d..m * d]);
            }
            out
        }
    }
}

fn validate_ortho_scratch(k: usize, d: usize, strategy: DiverseNoiseStrategy, caller: &str) -> Result<()> {
    if matches!(strategy, DiverseNoiseStrategy::Orthogonal | DiverseNoiseStrategy::AntitheticOrthogonal) {
        let eff_k = if strategy == DiverseNoiseStrategy::AntitheticOrthogonal { k.div_ceil(2) } else { k };
        let max_block = eff_k.min(d);
        let ok = max_block
            .checked_mul(d)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
            .is_some_and(|b| b <= isize::MAX as usize);
        ensure_omni!(ok, "{caller}: orthogonal f64 scratch buffer [{max_block}, {d}] overflows");
    }
    Ok(())
}

fn validate_nms_config(nms: &NmsConfig, caller: &str) -> Result<()> {
    check_prob_f32(caller, "nms.conf", nms.conf)?;
    check_prob_f32(caller, "nms.iou", nms.iou)?;
    check_prob_f32(caller, "nms.fusion_iou", nms.fusion_iou)?;
    if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = nms.nms_kind {
        ensure_omni!(
            sigma.is_finite() && sigma > 0.0,
            "{caller}: nms sigma must be finite and > 0, got {sigma}"
        );
    }
    if let Some(ref map) = nms.per_class_conf {
        for (&cls, &thr) in map {
            ensure_omni!(
                thr.is_finite() && (0.0..=1.0).contains(&thr),
                "{caller}: nms.per_class_conf[{cls}] must be finite in [0, 1], got {thr}"
            );
        }
    }
    Ok(())
}

/// Generate a deterministic variance-reduced noise tensor of shape `[k, c, h, w]` on `device`
/// with element type `dtype` (`F32` or `F16`).
///
/// All orthogonalization and antithetic pairing runs deterministically on CPU in `F32`/`F64` using
/// pure IEEE arithmetic (zero `libm`, zero `unsafe`, `wasm32`-clean) and uploads once to `device`.
#[allow(clippy::too_many_arguments)]
pub fn sample_diverse_noise(
    k: usize,
    c: usize,
    h: usize,
    w: usize,
    strategy: DiverseNoiseStrategy,
    rng: &mut Rng,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    check_ge1("sample_diverse_noise", "k", k)?;
    check_ge1("sample_diverse_noise", "c", c)?;
    check_ge1("sample_diverse_noise", "h", h)?;
    check_ge1("sample_diverse_noise", "w", w)?;
    ensure_omni!(
        dtype.is_float(),
        "sample_diverse_noise: dtype must be floating-point (F32/F16), got {dtype}"
    );
    checked_shape_bytes(&[k, c, h, w], DType::F32, "sample_diverse_noise")?;

    let d = c.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or_else(|| {
        OmniError::Invalid("sample_diverse_noise: feature dimension c*h*w overflows".into())
    })?;
    validate_ortho_scratch(k, d, strategy, "sample_diverse_noise")?;
    let buf = generate_diverse_noise_cpu_f32(k, d, strategy, rng);
    let _ng = no_grad();
    let t = Tensor::from_vec(buf, [k, c, h, w])?;
    cast_dtype_device(t, dtype, device)
}

/// Mean absolute cosine similarity across all unordered pairs `(i, j)` (`0 <= i < j < k`) of
/// flattened rows in `buf` (`k * d`). Returns `0.0` for `k <= 1`.
fn compute_mean_abs_cosine(buf: &[f32], k: usize, d: usize) -> f32 {
    if k <= 1 || d == 0 {
        return 0.0;
    }
    let norms: Vec<f64> = (0..k)
        .map(|i| {
            let row = &buf[i * d..(i + 1) * d];
            row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
        })
        .collect();
    let mut sum = 0.0f64;
    let mut pairs = 0usize;
    for i in 0..k {
        let ri = &buf[i * d..(i + 1) * d];
        for j in (i + 1)..k {
            let denom = norms[i] * norms[j];
            if denom > 0.0 {
                let rj = &buf[j * d..(j + 1) * d];
                let dot: f64 = ri.iter().zip(rj).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                sum += (dot / denom).abs().min(1.0);
            }
            pairs += 1;
        }
    }
    if pairs == 0 { 0.0 } else { (sum / pairs as f64) as f32 }
}

/// Mean pairwise L2 distance across all unordered pairs `(i, j)` (`0 <= i < j < k`) of flattened
/// rows in `buf` (`k * d`). Returns `0.0` for `k <= 1`.
fn compute_mean_pairwise_l2(buf: &[f32], k: usize, d: usize) -> Result<f32> {
    ensure_omni!(
        buf.len() == k.saturating_mul(d),
        "sample_diverse_futures: state buffer len {} != {} * {}",
        buf.len(),
        k,
        d
    );
    ensure_omni!(
        buf.iter().all(|v| v.is_finite()),
        "sample_diverse_futures: final predicted state contains non-finite values"
    );
    if k <= 1 || d == 0 {
        return Ok(0.0);
    }
    let mut sum = 0.0f64;
    let mut pairs = 0usize;
    for i in 0..k {
        let ri = &buf[i * d..(i + 1) * d];
        for j in (i + 1)..k {
            let rj = &buf[j * d..(j + 1) * d];
            let sq: f64 = ri
                .iter()
                .zip(rj)
                .map(|(&a, &b)| {
                    let diff = f64::from(a) - f64::from(b);
                    diff * diff
                })
                .sum();
            sum += sq.sqrt();
            pairs += 1;
        }
    }
    let mean = if pairs == 0 { 0.0 } else { (sum / pairs as f64) as f32 };
    ensure_omni!(mean.is_finite(), "sample_diverse_futures: mean_pairwise_l2 overflowed finite f32 range");
    Ok(mean)
}

/// Mean symmetric pairwise nearest-box centroid L2 distance (pixels) across branches' final
/// detections. Pairs where either branch has zero finite detections are skipped; returns `0.0`
/// when `k <= 1` or no pair has detections in both branches.
fn compute_box_centroid_dispersion(branch_final_dets: &[&[Detection]]) -> f32 {
    let k = branch_final_dets.len();
    if k <= 1 {
        return 0.0;
    }
    let centroids: Vec<Vec<[f64; 2]>> = branch_final_dets
        .iter()
        .map(|dets| {
            dets.iter()
                .filter_map(|d| {
                    let cx = 0.5 * (f64::from(d.bbox.x1) + f64::from(d.bbox.x2));
                    let cy = 0.5 * (f64::from(d.bbox.y1) + f64::from(d.bbox.y2));
                    (cx.is_finite() && cy.is_finite()).then_some([cx, cy])
                })
                .collect()
        })
        .collect();

    let directed_mean_nn = |src: &[[f64; 2]], dst: &[[f64; 2]]| -> f64 {
        let mut total = 0.0f64;
        for &[sx, sy] in src {
            let mut best_sq = f64::INFINITY;
            for &[dx, dy] in dst {
                let vx = sx - dx;
                let vy = sy - dy;
                let sq = vx * vx + vy * vy;
                if sq < best_sq {
                    best_sq = sq;
                }
            }
            total += best_sq.sqrt();
        }
        total / (src.len() as f64)
    };

    let mut sum = 0.0f64;
    let mut valid_pairs = 0usize;
    for i in 0..k {
        if centroids[i].is_empty() {
            continue;
        }
        for j in (i + 1)..k {
            if centroids[j].is_empty() {
                continue;
            }
            let d_ij = directed_mean_nn(&centroids[i], &centroids[j]);
            let d_ji = directed_mean_nn(&centroids[j], &centroids[i]);
            sum += 0.5 * (d_ij + d_ji);
            valid_pairs += 1;
        }
    }
    if valid_pairs == 0 { 0.0 } else { (sum / valid_pairs as f64) as f32 }
}

fn validate_action_slice(action_cfg: &WorldActionConfig, actions: &[Action], caller: &str) -> Result<()> {
    for (step, act) in actions.iter().enumerate() {
        match (action_cfg, act) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
                ensure_omni!(
                    (*idx as usize) < *num_actions,
                    "{caller}: actions[{step}] discrete action {idx} out of range 0..{num_actions}"
                );
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                ensure_omni!(
                    vals.len() == *dim,
                    "{caller}: actions[{step}] continuous length {} != expected dim {dim}",
                    vals.len()
                );
                ensure_omni!(
                    vals.iter().all(|v| v.is_finite()),
                    "{caller}: actions[{step}] contains non-finite value"
                );
            }
            (cfg, other) => {
                bail_omni!("{caller}: actions[{step}] {other:?} does not match model action config {cfg:?}");
            }
        }
    }
    Ok(())
}

fn null_action_batch_tensor(
    action_cfg: &WorldActionConfig,
    batch_size: usize,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            if use_history {
                Ok(Tensor::full_with([batch_size, 1], num_actions as f64, DType::U32, device)?)
            } else {
                Ok(Tensor::full_with([batch_size], num_actions as f64, DType::U32, device)?)
            }
        }
        WorldActionConfig::Continuous { dim } => {
            if use_history {
                Ok(Tensor::zeros_with([batch_size, 1, dim + 1], dtype, device)?)
            } else {
                Ok(Tensor::zeros_with([batch_size, dim + 1], dtype, device)?)
            }
        }
    }
}

fn decode_rgb_f32_batch_to_images(vals: &[f32], k: usize, h: usize, w: usize) -> Vec<Image> {
    let plane = h * w;
    let stride = 3 * plane;
    let mut images = Vec::with_capacity(k);
    for chunk in vals.chunks_exact(stride) {
        let (r, rest) = chunk.split_at(plane);
        let (g, bl) = rest.split_at(plane);
        let mut rgb = vec![0u8; stride];
        for i in 0..plane {
            rgb[i * 3] = neg_one_to_u8(r[i]);
            rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
            rgb[i * 3 + 2] = neg_one_to_u8(bl[i]);
        }
        images.push(Image { width: w as u32, height: h as u32, data: rgb });
    }
    images
}

/// Sample `cfg.num_futures` variance-reduced parallel future trajectories over `cfg.horizon` steps
/// in a single batched pass per horizon step on `model.device()` (CPU or GPU).
///
/// - Uses [`sample_diverse_noise`] with `cfg.strategy` at each horizon step (`sample_cfg.deterministic_init`
///   is ignored because initial noise is always supplied by the diverse ensemble generator).
/// - Shares `B = 1` root perception on step 0 (`broadcast_root = true`) and carries cached
///   `prev_n3`, rolling `action_history`, and optional recurrent `SpatialMemoryCell` state across
///   every horizon step.
/// - Supports both action-conditioned rollouts (`actions = Some(&[...])`, length `cfg.horizon`) and
///   passive unconditioned rollouts (`actions = None`, using the model's null action token).
/// - Decodes detections for all `K` branches directly from [`crate::FuturePyramid`] in one batched
///   head pass (zero pixel decoding unless `cfg.decode_frames == true`).
pub fn sample_diverse_futures<M: OmniModel>(
    model: &M,
    context_frames: &[Image],
    actions: Option<&[Action]>,
    cfg: &DiverseFutureConfig,
    sample_cfg: &SampleConfig,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<DiverseFutureResult> {
    const CALLER: &str = "sample_diverse_futures";
    cfg.validate()?;
    sample_cfg.validate()?;
    ensure_omni!(
        cfg.num_futures == 1
            || !sample_cfg.antithetic_mean
            || !matches!(
                cfg.strategy,
                DiverseNoiseStrategy::Antithetic | DiverseNoiseStrategy::AntitheticOrthogonal
            ),
        "{CALLER}: antithetic_mean would duplicate opposite future branches. Choose independent or orthogonal futures or disable averaging"
    );
    validate_nms_config(nms, CALLER)?;
    check_prob_f32(CALLER, "iou_alpha", iou_alpha)?;
    ensure_omni!(!context_frames.is_empty(), "{CALLER}: context_frames must not be empty");

    let model_cfg = model.config();
    if let Some(acts) = actions {
        ensure_omni!(
            acts.len() == cfg.horizon,
            "{CALLER}: actions.len() ({}) != horizon ({})",
            acts.len(),
            cfg.horizon
        );
        validate_action_slice(&model_cfg.action, acts, CALLER)?;
    }

    let device = model.device();
    let dtype = model.weight_dtype();
    check_wasm_gpu_readback(device, CALLER)?;
    let (c_z, _, latent_h, latent_w) = validate_omni_model_codec(model, CALLER)?;

    let k = cfg.num_futures;
    let horizon = cfg.horizon;
    let context_len = model_cfg.context_len;
    let codec = model.codec();
    let is_pixel_identity = codec.is_pixel_identity();
    let omni = model.omni_model();
    let has_memory = model.memory_shape(k, [latent_h, latent_w]).is_some();
    let has_rd = model_cfg.predict_reward_done && omni.dynamics.has_reward_done();
    let use_history = model.supports_action_history() && context_len > 1;

    let ctx_c = c_z
        .checked_mul(context_len)
        .ok_or_else(|| OmniError::Invalid(format!("{CALLER}: context channels overflow")))?;
    checked_shape_bytes(&[k, ctx_c, latent_h, latent_w], dtype, CALLER)?;
    checked_shape_bytes(&[k, c_z, latent_h, latent_w], DType::F32, CALLER)?;
    let state_dim_check = c_z
        .checked_mul(latent_h)
        .and_then(|v| v.checked_mul(latent_w))
        .ok_or_else(|| OmniError::Invalid(format!("{CALLER}: state dimension overflows")))?;
    validate_ortho_scratch(k, state_dim_check, cfg.strategy, CALLER)?;

    // Passive unconditioned rollouts (`actions = None`) already pass 100% null action tokens;
    // bypassing CFG avoids 2x batch duplication and F16/rescale drift between identical halves.
    let eff_sample_cfg = if actions.is_none() && sample_cfg.uses_cfg() {
        SampleConfig { cfg_scale: 1.0, cfg_rescale: 0.0, ..*sample_cfg }
    } else {
        *sample_cfg
    };

    let _ng = no_grad();
    with_autocast(false, || -> Result<DiverseFutureResult> {
        let single_ctx = encode_context_frames(model, context_frames, device, dtype)?;
        let mut context = tile_batch(&single_ctx, k)?;
        let (_, _, h, w) = context.dims4()?;
        // Keep `prev_n3` at batch 1 for step 0 (`broadcast_root = true` tiles the resulting `next_prev_n3`).
        let mut prev_n3 = encode_prev_n3_from_context(model, &single_ctx, dtype)?;
        let mut memory = init_memory(model, k, [h, w], dtype, device, CALLER)?;
        let mut action_history = use_history
            .then(|| empty_action_history(&model_cfg.action, k, context_len, dtype, device))
            .transpose()?;
        let null_step_action = actions
            .is_none()
            .then(|| null_action_batch_tensor(&model_cfg.action, k, use_history, dtype, device))
            .transpose()?;

        let mut branch_detections: Vec<Vec<Vec<Detection>>> =
            (0..k).map(|_| Vec::with_capacity(horizon)).collect();
        let mut branch_rewards: Option<Vec<Vec<f32>>> =
            has_rd.then(|| (0..k).map(|_| Vec::with_capacity(horizon)).collect());
        let mut branch_done_probs: Option<Vec<Vec<f32>>> =
            has_rd.then(|| (0..k).map(|_| Vec::with_capacity(horizon)).collect());
        let mut branch_frames: Option<Vec<Vec<Image>>> =
            cfg.decode_frames.then(|| (0..k).map(|_| Vec::with_capacity(horizon)).collect());

        let state_dim = c_z * h * w;
        let mut mean_noise_abs_cosine = 0.0f32;
        let mut final_state_f32: Option<Vec<f32>> = None;
        let mut final_state_tensor: Option<Tensor> = None;

        for step_idx in 0..horizon {
            let mut step_rng =
                Rng::seed(folo_data::mix_seed(&[cfg.seed, step_idx as u64, DIVERSE_STEP_SEED_SALT]));
            let z0_cpu = generate_diverse_noise_cpu_f32(k, state_dim, cfg.strategy, &mut step_rng);
            if step_idx == 0 {
                mean_noise_abs_cosine = compute_mean_abs_cosine(&z0_cpu, k, state_dim);
            }
            let z0 = cast_dtype_device(Tensor::from_vec(z0_cpu, [k, c_z, h, w])?, dtype, device)?;

            let step_action = match actions {
                Some(acts) => {
                    let single_act = prepare_action_batch_tensor(
                        &model_cfg.action,
                        std::slice::from_ref(&acts[step_idx]),
                        1,
                        use_history,
                        dtype,
                        device,
                        CALLER,
                    )?;
                    tile_batch(&single_act, k)?
                }
                None => null_step_action.as_ref().expect("null action prebuilt").clone(),
            };
            let full_action = if let Some(ref mut hist) = action_history {
                let tail = hist.narrow(1, 1, context_len - 1)?;
                let next_hist = Tensor::cat(&[tail, step_action], 1)?;
                *hist = next_hist.clone();
                next_hist
            } else {
                step_action
            };

            let (sampled, next_prev_n3) = sample_next_frame_omni_cached_cfg(
                model,
                &context,
                &full_action,
                &z0,
                memory.as_ref(),
                None,
                prev_n3.as_ref(),
                &eff_sample_cfg,
                true,
                step_idx == 0,
                actions.is_some(),
            )?;

            // Validate pre-clamp `raw_frame` finiteness on EVERY step before carrying state forward
            // or decoding RGB so pixel clamping can never mask ±Inf/NaN divergence.
            let raw_host = sampled.raw_frame.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?;
            ensure_omni!(
                raw_host.iter().all(|v| v.is_finite()),
                "{CALLER}: predicted raw_frame at step {step_idx} contains non-finite values"
            );

            let fp = sampled.future_pyramid.as_ref().ok_or_else(|| {
                OmniError::Invalid(format!("{CALLER}: sampler omitted future_pyramid at step {step_idx}"))
            })?;
            let input_hw = future_pyramid_pixel_hw(fp, omni)?;
            let step_dets = omni.decode_future_detections_planned(fp, input_hw, nms, iou_alpha, None)?;
            ensure_omni!(
                step_dets.len() == k,
                "{CALLER}: expected {k} detection batches, got {}",
                step_dets.len()
            );
            for (branch, dets) in step_dets.into_iter().enumerate() {
                branch_detections[branch].push(dets);
            }

            if has_rd {
                let (rew_host, done_host) =
                    download_pair_f32(sampled.reward.as_ref(), sampled.done_logits.as_ref())?;
                let rews = rew_host.ok_or_else(|| {
                    OmniError::Invalid(format!("{CALLER}: reward head omitted output at step {step_idx}"))
                })?;
                let decoded = decode_symlog_rewards(&rews, CALLER)?;
                ensure_omni!(
                    decoded.len() == k,
                    "{CALLER}: expected {k} reward values, got {}",
                    decoded.len()
                );
                let rew_dst = branch_rewards.as_mut().expect("reward vec allocated");
                for (branch, r) in decoded.into_iter().enumerate() {
                    rew_dst[branch].push(r);
                }

                let dones = done_host.ok_or_else(|| {
                    OmniError::Invalid(format!("{CALLER}: done head omitted output at step {step_idx}"))
                })?;
                ensure_omni!(
                    dones.len() == k * 2,
                    "{CALLER}: expected {} done logits, got {}",
                    k * 2,
                    dones.len()
                );
                let done_dst = branch_done_probs.as_mut().expect("done vec allocated");
                for (branch, &[l0, l1]) in dones.as_chunks::<2>().0.iter().enumerate() {
                    let (p_done, _) = done_and_alive_probs_f64(l0, l1, CALLER)?;
                    done_dst[branch].push(p_done as f32);
                }
            }

            let is_last = step_idx + 1 == horizon;
            if let Some(ref mut frames_out) = branch_frames {
                let rgb_neg1 = if is_pixel_identity {
                    sampled.frame.clone()
                } else {
                    codec.decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
                };
                let (fb, fc, fh, fw) = rgb_neg1.dims4()?;
                ensure_omni!(
                    fb == k && fc == 3 && fh > 0 && fw > 0,
                    "{CALLER}: decoded RGB frame shape [{fb}, {fc}, {fh}, {fw}] invalid"
                );
                let vals = rgb_neg1.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?;
                ensure_omni!(
                    vals.iter().all(|v| v.is_finite()),
                    "{CALLER}: decoded RGB frame at step {step_idx} contains non-finite values"
                );
                let step_imgs = decode_rgb_f32_batch_to_images(&vals, k, fh, fw);
                for (branch, img) in step_imgs.into_iter().enumerate() {
                    frames_out[branch].push(img);
                }
                if is_last && is_pixel_identity {
                    final_state_f32 = Some(vals);
                }
            }

            memory = validate_memory_out(
                has_memory,
                sampled.memory,
                dtype,
                true,
                "sample_diverse_futures: stateful model omitted memory_out",
            )?;
            prev_n3 = next_prev_n3;

            if is_last {
                if final_state_f32.is_none() {
                    if !is_pixel_identity || !eff_sample_cfg.clamp_output {
                        final_state_f32 = Some(raw_host);
                    } else {
                        final_state_tensor = Some(sampled.frame);
                    }
                }
            } else if context_len > 1 {
                let tail = context.narrow(1, c_z, c_z * (context_len - 1))?;
                context = Tensor::cat(&[tail, sampled.frame], 1)?;
            } else {
                context = sampled.frame;
            }
        }

        let final_vals = match final_state_f32 {
            Some(v) => v,
            None => final_state_tensor
                .expect("final state tensor recorded")
                .to_device(Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec::<f32>()?,
        };
        let mean_pairwise_l2 = compute_mean_pairwise_l2(&final_vals, k, state_dim)?;
        let final_det_refs: Vec<&[Detection]> =
            branch_detections.iter().map(|hist| hist[horizon - 1].as_slice()).collect();
        let box_centroid_dispersion = compute_box_centroid_dispersion(&final_det_refs);

        Ok(DiverseFutureResult {
            strategy: cfg.strategy,
            branch_detections,
            branch_rewards,
            branch_done_probs,
            branch_frames,
            metrics: DiverseFutureMetrics {
                mean_pairwise_l2,
                mean_noise_abs_cosine,
                box_centroid_dispersion,
            },
        })
    })
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device};
    use folo_vision::boxes::Xyxy;
    use folo_vision::nms::Detection;

    use super::{
        DiverseFutureConfig, DiverseNoiseStrategy, compute_box_centroid_dispersion, compute_mean_abs_cosine,
        compute_mean_pairwise_l2, sample_diverse_noise,
    };

    #[test]
    fn config_defaults_and_serde_roundtrip() {
        let cfg = DiverseFutureConfig::default();
        assert_eq!(cfg.num_futures, 4);
        assert_eq!(cfg.horizon, 1);
        assert_eq!(cfg.strategy, DiverseNoiseStrategy::AntitheticOrthogonal);
        assert_eq!(cfg.seed, 0);
        assert!(!cfg.decode_frames);
        cfg.validate().unwrap();

        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"antithetic_orthogonal\""));
        let round: DiverseFutureConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(round, cfg);
    }

    #[test]
    fn metric_helpers_handle_single_branch_nonfinite_overflow_and_geometry() {
        assert_eq!(compute_mean_abs_cosine(&[1.0, 2.0, 3.0], 1, 3), 0.0);
        assert_eq!(compute_mean_pairwise_l2(&[1.0, 2.0, 3.0], 1, 3).unwrap(), 0.0);
        assert!(compute_mean_pairwise_l2(&[f32::NAN, 0.0, 0.0], 1, 3).is_err());
        assert!(compute_mean_pairwise_l2(&[2e38f32, -2e38f32], 2, 1).is_err());
        let ortho = [1.0f32, 0.0, 0.0, 1.0];
        assert!(compute_mean_abs_cosine(&ortho, 2, 2) < 1e-6);
        assert!((compute_mean_pairwise_l2(&ortho, 2, 2).unwrap() - 2.0f32.sqrt()).abs() < 1e-6);

        let d0 = vec![Detection { bbox: Xyxy::new(0.0, 0.0, 10.0, 10.0), score: 0.9, class: 0 }];
        let d1 = vec![Detection { bbox: Xyxy::new(3.0, 4.0, 13.0, 14.0), score: 0.9, class: 0 }];
        let empty: Vec<Detection> = Vec::new();
        assert_eq!(compute_box_centroid_dispersion(&[d0.as_slice()]), 0.0);
        assert_eq!(compute_box_centroid_dispersion(&[d0.as_slice(), empty.as_slice()]), 0.0);
        assert!((compute_box_centroid_dispersion(&[d0.as_slice(), d1.as_slice()]) - 5.0).abs() < 1e-5);
    }

    #[test]
    fn sample_diverse_noise_rejects_zero_dims_and_non_float_dtype() {
        let mut rng = Rng::seed(1);
        for (k, c, h, w, dt) in [
            (0, 3, 4, 4, DType::F32),
            (2, 0, 4, 4, DType::F32),
            (2, 3, 0, 4, DType::F32),
            (2, 3, 4, 0, DType::F32),
            (2, 3, 4, 4, DType::U32),
        ] {
            assert!(
                sample_diverse_noise(k, c, h, w, DiverseNoiseStrategy::Orthogonal, &mut rng, Device::Cpu, dt)
                    .is_err()
            );
        }
    }
}
