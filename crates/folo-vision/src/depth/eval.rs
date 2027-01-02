//! Depth metrics: absolute and squared relative error, RMSE, log errors and the δ accuracies (Eigen et al. 2014).
//! [`depth_maps`] turns the output of the network into the depth maps that they compare.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_data::dataset::depth::DepthMap;
use folo_data::dataset::task::Unreadable;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::DepthRange;
use crate::error::{Error, Result};
use crate::task_head::host_f32;

pub_structs! {
    /// How [`DepthEvaluator`] compares depths.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct DepthEvalConfig {
        #[serde(flatten)] pub range: DepthRange => "Measured depths outside this range do not count, and predictions are clipped to it.",
        pub median_scaling: bool => "Multiplies each prediction by the median of the measured depths over the median of the predicted ones, before clipping. For models that predict depth up to an unknown scale. A prediction whose median is not finite and above 0 has no such scale and stays as it is.",
    }
    /// The usual depth metrics. Lower is better for all but the three accuracies.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct DepthMetrics {
        pub abs_rel: f64 => "Mean of `|p - t| / t`.", pub sq_rel: f64 => "Mean of `(p - t)^2 / t`.",
        pub rmse: f64 => "Root of the mean of `(p - t)^2`.", pub rmse_log: f64 => "Root of the mean of `d^2`, where `d = ln(p) - ln(t)`.",
        pub silog: f64 => "`100 * sqrt(mean(d^2) - mean(d)^2)`, as on the KITTI benchmark. A wrong overall scale does not change it.",
        pub delta1: f64 => "Fraction of the pixels where `max(p / t, t / p) < 1.25`.",
        pub delta2: f64 => "The same with `1.25^2`.", pub delta3: f64 => "The same with `1.25^3`.",
    }
    /// What [`DepthEvaluator::compute`] returns.
    #[derive(Clone, Debug, Default, PartialEq, Serialize)]
    pub struct DepthReport {
        pub metrics: DepthMetrics => "Each metric, averaged over the images. All 0 when there are none.",
        pub images: usize => "Images that count.", pub skipped: usize => "Images without a usable measured depth.",
        pub in_range_share: f64 => "Fraction of all measured depths that are in the range, so that count. Few of them make the metrics say little.",
        pub unreadable: Vec<Unreadable> => "Images that could not be read.",
    }
}

impl DepthMetrics {
    fn from_array(v: [f64; 8]) -> Self {
        let [abs_rel, sq_rel, rmse, rmse_log, silog, delta1, delta2, delta3] = v;
        DepthMetrics { abs_rel, sq_rel, rmse, rmse_log, silog, delta1, delta2, delta3 }
    }

    fn to_array(self) -> [f64; 8] {
        let DepthMetrics { abs_rel, sq_rel, rmse, rmse_log, silog, delta1, delta2, delta3 } = self;
        [abs_rel, sq_rel, rmse, rmse_log, silog, delta1, delta2, delta3]
    }
}

/// Collects depth metrics image by image. Every image has the same weight, however many depths were measured in it.
#[derive(Clone, Debug)]
pub struct DepthEvaluator {
    cfg: DepthEvalConfig,
    sums: [f64; 8],
    images: usize,
    skipped: usize,
    /// Measured depths, and those of them in the range.
    measured: [u64; 2],
}

/// The median, or the mean of the middle two of an even number of values.
fn median(values: &mut [f32]) -> f64 {
    let (half, odd) = (values.len() / 2, values.len() % 2 == 1);
    let (below, &mut upper, _) = values.select_nth_unstable_by(half, f32::total_cmp);
    if odd {
        return f64::from(upper);
    }
    let lower = below.iter().copied().max_by(f32::total_cmp).expect("two or more values");
    (f64::from(lower) + f64::from(upper)) / 2.0
}

impl DepthEvaluator {
    /// An evaluator without images.
    pub fn new(cfg: DepthEvalConfig) -> Result<Self> {
        cfg.range.check()?;
        Ok(DepthEvaluator { cfg, sums: [0.0; 8], images: 0, skipped: 0, measured: [0; 2] })
    }

    /// Adds an image and returns its metrics, or `None` when none of its measured depths is usable. Both maps must have
    /// the same size.
    ///
    /// Metrics are NaN when a prediction that counts is NaN.
    pub fn add_image(&mut self, pred: &DepthMap, truth: &DepthMap) -> Result<Option<DepthMetrics>> {
        config_error_if!(
            (pred.width, pred.height) != (truth.width, truth.height) || pred.data.len() != truth.data.len(),
            "the predicted depth map is {}x{}, but the measured one {}x{}",
            pred.width,
            pred.height,
            truth.width,
            truth.height
        );
        let pairs = pred.data.iter().zip(&truth.data).filter(|&(_, &t)| self.cfg.range.contains(t));
        self.measured[0] += truth.num_valid() as u64;
        let (pred, truth): (Vec<f32>, Vec<f32>) = pairs.map(|(&p, &t)| (p, t)).unzip();
        self.measured[1] += truth.len() as u64;
        if truth.is_empty() {
            self.skipped += 1;
            return Ok(None);
        }
        // The medians reorder their values, so they get copies.
        let predicted = if self.cfg.median_scaling { median(&mut pred.clone()) } else { 0.0 };
        let scale = if predicted > 0.0 && predicted.is_finite() {
            median(&mut truth.clone()) / predicted
        } else {
            1.0
        };
        let metrics = self.metrics(&pred, &truth, scale);
        self.sums.iter_mut().zip(metrics.to_array()).for_each(|(s, v)| *s += v);
        self.images += 1;
        Ok(Some(metrics))
    }

    /// The metrics of one or more usable pixels.
    fn metrics(&self, pred: &[f32], truth: &[f32], scale: f64) -> DepthMetrics {
        let [min, max] = [self.cfg.range.min_depth, self.cfg.range.max_depth].map(f64::from);
        let mut sums = [0.0; 8];
        for (&p, &t) in pred.iter().zip(truth) {
            let (p, t) = ((f64::from(p) * scale).clamp(min, max), f64::from(t));
            if p.is_nan() {
                return DepthMetrics::from_array([f64::NAN; 8]);
            }
            let (off, log, ratio) = (p - t, (p / t).ln(), (p / t).max(t / p));
            let within = |power: i32| f64::from(u8::from(ratio < 1.25f64.powi(power)));
            let terms =
                [off.abs() / t, off * off / t, off * off, log * log, log, within(1), within(2), within(3)];
            sums.iter_mut().zip(terms).for_each(|(s, v)| *s += v);
        }
        let [abs_rel, sq_rel, square, log_square, log, delta1, delta2, delta3] =
            sums.map(|s| s / truth.len() as f64);
        // Rounding can make the variance of equal errors slightly negative.
        let silog = 100.0 * (log_square - log * log).max(0.0).sqrt();
        let (rmse, rmse_log) = (square.sqrt(), log_square.sqrt());
        DepthMetrics { abs_rel, sq_rel, rmse, rmse_log, silog, delta1, delta2, delta3 }
    }

    /// The means over the images so far.
    pub fn compute(&self) -> DepthReport {
        let n = self.images.max(1) as f64;
        DepthReport {
            metrics: DepthMetrics::from_array(self.sums.map(|s| s / n)),
            images: self.images,
            skipped: self.skipped,
            in_range_share: self.measured[1] as f64 / self.measured[0].max(1) as f64,
            unreadable: Vec::new(),
        }
    }
}

/// The depth of every pixel of the original images, given the depths `[B, 1, h, w]` that
/// [`FoloDepthModel::forward`](super::FoloDepthModel::forward) predicts for their letterboxed versions. Depths between
/// two cells are interpolated, and padding is never read.
///
/// `Letterbox::orig` is the size of a map. It may differ from the size of the image, for a coarser or finer map. A map
/// without pixels is empty, and one that does not fit in memory is an error.
pub fn depth_maps(depths: &Tensor, letterboxes: &[Letterbox]) -> Result<Vec<DepthMap>> {
    let dims = depths.dims();
    config_error_if!(
        dims.len() != 4 || dims[0] != letterboxes.len() || dims[1] != 1 || dims[2] * dims[3] == 0,
        "depth_maps: expected depths [{}, 1, h, w], got {}",
        letterboxes.len(),
        depths.shape()
    );
    let usable = |lb: &Letterbox| {
        lb.out.iter().chain(&lb.resized).all(|&v| v > 0)
            && lb.pad.iter().all(|v| v.is_finite())
            && map_fits(lb.orig, isize::MAX as u64)
    };
    if let Some(lb) = letterboxes.iter().find(|lb| !usable(lb)) {
        return Err(Error::Config(format!("depth_maps: {lb:?} gives no depth map")));
    }
    let cells = [dims[3], dims[2]];
    let depths = host_f32(depths)?;
    let maps = depths.chunks_exact(cells[0] * cells[1]).zip(letterboxes);
    maps.map(|(depths, lb)| unletterbox(depths, cells, lb, lb.orig)).collect()
}

/// Whether a map of `[width, height]` pixels takes at most `limit` bytes. Counts in `u64`, because `usize` has 32 bits in
/// wasm: there, 4 bytes times the width can overflow although the height is 0.
pub(super) fn map_fits([width, height]: [u32; 2], limit: u64) -> bool {
    u64::from(width) * u64::from(height) <= limit / size_of::<f32>() as u64
}

/// An empty vector with room for `len` values. Running out of memory is an error: in the browser, it would otherwise end
/// the module.
fn with_room<T>(len: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::Config(format!("depth_maps: cannot allocate {len} values")))?;
    Ok(values)
}

/// Where one output row or column reads from: the first cell, the second one and its weight.
type Tap = (usize, usize, f32);

/// The taps of `size` output pixels over the cells that the picture covers on one axis of a letterboxed prediction.
pub(super) fn taps(lb: &Letterbox, axis: usize, cells: usize, size: u32) -> Result<Vec<Tap>> {
    let stride = lb.out[axis] as f32 / cells as f32;
    let (start, len) = (lb.pad[axis] / stride, lb.resized[axis] as f32 / stride);
    // Cells whose centres are on the picture. A very thin picture can lie between two centres.
    let (first, end) = ((start - 0.5).ceil().max(0.0), (start + len - 0.5).ceil().min(cells as f32));
    let (first, last) = if first < end {
        (first, end - 1.0)
    } else {
        let only = (start + len / 2.0).floor().clamp(0.0, cells as f32 - 1.0);
        (only, only)
    };
    // `f32` does not hold every number above 2^24, so the last cell can come out as one past it.
    let cell = |at: f32| (at as usize).min(cells - 1);
    let tap = |i: u32| {
        let at = (start + (i as f32 + 0.5) * len / size as f32 - 0.5).clamp(first, last);
        let low = at.floor();
        (cell(low), cell((low + 1.0).min(last)), at - low)
    };
    let mut taps = with_room(size as usize)?;
    taps.extend((0..size).map(tap));
    Ok(taps)
}

/// Maps a letterboxed prediction of `cells = [columns, rows]` depths back to a picture of `size = [width, height]`
/// pixels, interpolating between cells. Padding is never read.
pub(crate) fn unletterbox(
    pred: &[f32],
    cells: [usize; 2],
    lb: &Letterbox,
    size: [u32; 2],
) -> Result<DepthMap> {
    let [width, height] = size;
    if width == 0 || height == 0 {
        return Ok(DepthMap { width, height, data: Vec::new() });
    }
    let (cols, rows) = (taps(lb, 0, cells[0], width)?, taps(lb, 1, cells[1], height)?);
    let mut data = with_room(cols.len() * rows.len())?;
    data.resize(cols.len() * rows.len(), 0.0);
    data.par_chunks_mut(cols.len()).zip(&rows).for_each(|(out, &(y0, y1, fy))| {
        let line = |y: usize| &pred[y * cells[0]..(y + 1) * cells[0]];
        let (upper, lower) = (line(y0), line(y1));
        for (o, &(x0, x1, fx)) in out.iter_mut().zip(&cols) {
            let mix = |l: &[f32]| l[x0] + (l[x1] - l[x0]) * fx;
            let (a, b) = (mix(upper), mix(lower));
            *o = a + (b - a) * fy;
        }
    });
    Ok(DepthMap { width, height, data })
}
