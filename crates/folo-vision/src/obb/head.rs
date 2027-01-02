//! The angle branch of the OBB head, and the raw outputs it adds to a detector's.

use folo_core::Tensor;
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Module, Result, init};
use std::f32::consts::PI;

use crate::decode::{Anchors, sigmoid, softmax_expectation};
use crate::model::HeadMode;
use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::head::LEVELS;
use crate::tasks::host_f32;

use super::{ObbBox, ObbDetection, ObbNmsConfig, obb_nms};

/// Bias of the angle output: `sigmoid(ANGLE_BIAS) = 1/4`, an angle of 0, so a new head predicts upright boxes.
const ANGLE_BIAS: f64 = -1.098_612_288_668_109_8;

/// The angle, in radians, of one output of the angle branch: `(sigmoid(logit) - 1/4) · π`, in `(-π/4, 3π/4)`.
#[inline]
pub fn angle_from_logit(logit: f32) -> f32 {
    (sigmoid(logit) - 0.25) * PI
}

/// The box whose sides are `ltrb` (left, top, right, bottom) away from `anchor`, measured in a frame turned by `angle`.
/// Distances and the anchor are in grid units and the result is in pixels.
#[inline]
pub fn dist2rbox(ltrb: [f32; 4], angle: f32, anchor: [f32; 2], stride: f32) -> ObbBox {
    let [l, t, r, b] = ltrb;
    let (s, c) = angle.sin_cos();
    let (x, y) = (0.5 * (r - l), 0.5 * (b - t));
    ObbBox::new(
        (anchor[0] + x * c - y * s) * stride,
        (anchor[1] + x * s + y * c) * stride,
        (l + r) * stride,
        (t + b) * stride,
        angle,
    )
}

/// The distances from `anchor` to the sides of `b` in the frame of `b.angle`: the inverse of [`dist2rbox`]. Negative
/// when the anchor is outside the box.
#[inline]
pub fn rbox2dist(b: &ObbBox, anchor: [f32; 2], stride: f32) -> [f32; 4] {
    let (s, c) = b.angle.sin_cos();
    let (dx, dy) = (anchor[0] * stride - b.cx, anchor[1] * stride - b.cy);
    let (u, v) = (dx * c + dy * s, dy * c - dx * s);
    [0.5 * b.w + u, 0.5 * b.h + v, 0.5 * b.w - u, 0.5 * b.h - v].map(|d| d / stride)
}

crate::pub_structs! {
    /// The angle branch of one level: two 3×3 convolutions and a 1×1 output with one channel.
    /// Tensor names: `conv0.*`, `conv1.*`, `out.{weight, bias}`.
    pub struct AngleBranch {
        pub conv0: ConvBnAct => "First 3×3 convolution, from the feature pyramid.",
        pub conv1: ConvBnAct => "Second 3×3 convolution.",
        pub out: Conv2d => "`Conv2d(c → 1, 1×1)` with bias.",
    }
    /// The angle branches of the three levels (`p3.*`, `p4.*`, `p5.*`).
    pub struct AngleHead {
        pub levels: [AngleBranch; 3] => "One branch per level.",
    }
}

impl_module_children!(AngleBranch => conv0, conv1, out);
impl_fuse!(AngleBranch => conv0, conv1);

impl AngleHead {
    /// Angle branches for level inputs of `channels` channels. All levels are `channels[0] / 4` wide.
    pub fn new(channels: [usize; 3], init: &mut Init) -> Result<Self> {
        let c = (channels[0] / 4).max(1);
        let levels = channels.map(|c_in| AngleBranch {
            conv0: init.conv(c_in, c, 3, 1),
            conv1: init.conv(c, c, 3, 1),
            out: Conv2d::new(Conv2dConfig::new(c, 1, 1), init.rng),
        });
        for bias in levels.iter().filter_map(|l| l.out.bias.as_ref()) {
            init::constant_(bias, ANGLE_BIAS as f32)?;
        }
        Ok(AngleHead { levels })
    }

    /// Angle logits `[B, 1, A]`, with the anchors in the order of the box and class outputs.
    pub fn forward(&self, feats: &[Tensor; 3]) -> Result<Tensor> {
        let mut outs = Vec::with_capacity(3);
        for (l, x) in self.levels.iter().zip(feats) {
            let (b, _, h, w) = x.dims4()?;
            let y = l.out.forward(&l.conv1.forward(&l.conv0.forward(x)?)?)?;
            outs.push(y.reshape([b, 1, h * w])?);
        }
        Ok(Tensor::cat(&[&outs[0], &outs[1], &outs[2]], 2)?)
    }
}

impl Module for AngleHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (l, name) in self.levels.iter().zip(LEVELS) {
            f(name, l);
        }
    }
}

impl Fuse for AngleHead {
    fn fuse_(&mut self) -> Result<()> {
        self.levels.iter_mut().try_for_each(Fuse::fuse_)
    }
}

crate::pub_structs! {
    /// The raw outputs of one OBB branch.
    #[derive(Clone)]
    pub struct ObbBranch {
        pub box_raw: Tensor => "`[B, 4·reg_max, A]`: DFL logits of the distances to the box's own left, top, right and bottom sides.",
        pub cls_raw: Tensor => "`[B, nc, A]`: class logits.",
        pub angle_raw: Tensor => "`[B, 1, A]`: angle logits ([`angle_from_logit`]).",
    }
    /// The output of [`FoloObbModel`](super::FoloObbModel).
    #[derive(Clone)]
    pub struct ObbOutput {
        pub main: ObbBranch => "The branch [`ObbOutput::mode`] names. In training mode, the one-to-many branch.",
        pub o2o: Option<ObbBranch> => "In training mode, the one-to-one branch of a `head = \"o2o\"` model.",
        pub mode: HeadMode => "Which branch `main` is. It also picks the post-processing of [`ObbOutput::detections`].",
        pub anchors: Anchors => "The anchor points of this input size.",
        pub reg_max: usize => "DFL bins per side.",
        pub num_classes: usize => "Number of classes.",
    }
}

/// Host copies of one branch's outputs, for reading single anchors.
pub(super) struct HostBranch {
    boxes: Vec<f32>,
    classes: Vec<f32>,
    angles: Vec<f32>,
    pub(super) batch: usize,
    pub(super) n_a: usize,
    nc: usize,
    reg_max: usize,
}

/// A class score of one anchor.
struct Hit {
    anchor: u32,
    class: u32,
    score: f32,
}

/// Rejects an anchor table that does not go with the outputs of `n_a` anchors.
pub(super) fn check_anchors(anchors: &Anchors, n_a: usize) -> Result<()> {
    let usable = anchors.points.len() == n_a
        && anchors.strides.len() == n_a
        && anchors.strides.iter().all(|s| s.is_finite() && *s > 0.0)
        && anchors.points.iter().zip(&anchors.strides).all(|(p, s)| p.iter().all(|v| (v * s).is_finite()));
    if !usable {
        return Err(folo_nn::Error::Invalid(format!(
            "an OBB output of {n_a} anchors needs as many finite points and positive strides, got {} and {}",
            anchors.points.len(),
            anchors.strides.len()
        )));
    }
    Ok(())
}

/// A logit that every score of at least `conf` exceeds, so that most anchors need no exponential. Rounding moves a
/// score by less than a millionth, but near 1 that is a wide range of logits.
fn logit_floor(conf: f32) -> f32 {
    let p = conf as f64 * (1.0 - 1e-6);
    if p > 0.0 { ((p / (1.0 - p)).ln() - 1e-3) as f32 } else { f32::NEG_INFINITY }
}

impl HostBranch {
    pub(super) fn read(branch: &ObbBranch, reg_max: usize) -> Result<Self> {
        if !(2..=usize::MAX / 4).contains(&reg_max) {
            return Err(folo_nn::Error::Invalid(format!("an OBB output cannot have {reg_max} DFL bins")));
        }
        let (batch, nc, n_a) = branch.cls_raw.dims3()?;
        for (name, t, want) in
            [("box_raw", &branch.box_raw, 4 * reg_max), ("angle_raw", &branch.angle_raw, 1)]
        {
            if t.dims() != [batch, want, n_a] {
                return Err(folo_nn::Error::Invalid(format!(
                    "OBB output {name} must be {:?}, got {:?}",
                    [batch, want, n_a],
                    t.dims()
                )));
            }
        }
        Ok(HostBranch {
            boxes: host_f32(&branch.box_raw)?,
            classes: host_f32(&branch.cls_raw)?,
            angles: host_f32(&branch.angle_raw)?,
            batch,
            n_a,
            nc,
            reg_max,
        })
    }

    crate::short_fns! {
        #[inline] pub(super) fn class_row(&self, b: usize, c: usize) -> &[f32] => &self.classes[(b * self.nc + c) * self.n_a..][..self.n_a] => "Class logits of image `b` and class `c`, one per anchor.";
        #[inline] pub(super) fn angle_logit(&self, b: usize, a: usize) -> f32 => self.angles[b * self.n_a + a] => "Angle logit of image `b` and anchor `a`.";
        #[inline] pub(super) fn box_logits(&self, b: usize, a: usize, out: &mut [f32]) => { let row = &self.boxes[b * 4 * self.reg_max * self.n_a..]; out.iter_mut().enumerate().for_each(|(k, o)| *o = row[k * self.n_a + a]); } => "Copies the box logits of one anchor into `out`, `[4 · reg_max]`.";
        #[inline] pub(super) fn decode(&self, b: usize, a: usize, anchors: &Anchors, scratch: &mut [f32]) -> ObbBox => { self.box_logits(b, a, scratch); let ltrb = std::array::from_fn(|k| softmax_expectation(&scratch[k * self.reg_max..(k + 1) * self.reg_max])); dist2rbox(ltrb, angle_from_logit(self.angle_logit(b, a)), anchors.points[a], anchors.strides[a]) } => "The box anchor `a` of image `b` predicts. `scratch` holds `4 · reg_max` values.";
    }

    /// The best class of each anchor of image `b` among those that `allowed` accepts, where its score reaches `conf`, in
    /// anchor order.
    fn best_class(&self, b: usize, conf: f32, allowed: impl Fn(u32) -> bool) -> Vec<Hit> {
        let mut best = vec![(f32::NEG_INFINITY, 0u32); self.n_a];
        for c in (0..self.nc as u32).filter(|&c| allowed(c)) {
            for (top, &x) in best.iter_mut().zip(self.class_row(b, c as usize)) {
                if x > top.0 {
                    *top = (x, c);
                }
            }
        }
        let floor = logit_floor(conf);
        (0u32..)
            .zip(best)
            .filter(|(_, (x, _))| *x >= floor)
            .map(|(anchor, (x, top))| {
                let score = sigmoid(x);
                // Different logits can round to one score. The first class wins then, as in the detectors.
                let same = |&c: &u32| sigmoid(self.class_row(b, c as usize)[anchor as usize]) >= score;
                let first = (0..top).filter(|&c| allowed(c)).find(same);
                Hit { anchor, class: first.unwrap_or(top), score }
            })
            .filter(|h| h.score >= conf && allowed(h.class))
            .collect()
    }

    /// Every class that `allowed` accepts of every anchor of image `b`, where its score reaches `conf`, by anchor and then
    /// by class.
    fn every_class(&self, b: usize, conf: f32, allowed: impl Fn(u32) -> bool) -> Vec<Hit> {
        let floor = logit_floor(conf);
        let mut hits = Vec::new();
        for class in (0..self.nc as u32).filter(|&c| allowed(c)) {
            let row = (0u32..).zip(self.class_row(b, class as usize)).filter(|(_, x)| **x >= floor);
            hits.extend(row.map(|(anchor, &x)| Hit { anchor, class, score: sigmoid(x) }));
        }
        hits.retain(|h| h.score >= conf);
        hits.sort_unstable_by_key(|h| (h.anchor, h.class));
        hits
    }
}

impl ObbOutput {
    /// Every anchor's box and class scores for each image: boxes in pixels, and scores as `[A, nc]`.
    pub fn decode_images(&self) -> Result<Vec<(Vec<ObbBox>, Vec<f32>)>> {
        let h = HostBranch::read(&self.main, self.reg_max)?;
        check_anchors(&self.anchors, h.n_a)?;
        let mut scratch = vec![0.0; 4 * self.reg_max];
        Ok((0..h.batch)
            .map(|b| {
                let boxes =
                    (0..h.n_a).map(|a| h.decode(b, a, &self.anchors, &mut scratch).canonical()).collect();
                let mut scores = vec![0.0; h.n_a * h.nc];
                for c in 0..h.nc {
                    for (a, &x) in h.class_row(b, c).iter().enumerate() {
                        scores[a * h.nc + c] = sigmoid(x);
                    }
                }
                (boxes, scores)
            })
            .collect())
    }

    /// The detections of each image, best first, with angles in `[0, π/2)`.
    ///
    /// A one-to-many output goes through [`obb_nms`]. A one-to-one output has one box per object already, so it gives
    /// the `max_det` best anchors, each with its best class. With [`ObbNmsConfig::multi_label`] it gives the `max_det`
    /// best (anchor, class) pairs of those anchors, as the detectors do for mAP (docs/MODEL.md §6.6) and as the ONNX
    /// graph does.
    pub fn detections(&self, cfg: &ObbNmsConfig) -> crate::Result<Vec<Vec<ObbDetection>>> {
        self.detections_of(None, cfg)
    }

    /// [`ObbOutput::detections`] of some `classes` alone, or of all with `None`. Boxes of other classes go before NMS and
    /// before every limit of `cfg`, so they neither suppress a wanted box nor take its place.
    ///
    /// An anchor names its best class of all, and gives no box when that is not a wanted one. With
    /// [`ObbNmsConfig::multi_label`] it names the wanted classes. The detectors do the same (docs/MODEL.md §6.6).
    pub fn detections_of(
        &self,
        classes: Option<&[u32]>,
        cfg: &ObbNmsConfig,
    ) -> crate::Result<Vec<Vec<ObbDetection>>> {
        cfg.validate()?;
        let wanted = |class: u32| classes.is_none_or(|some| some.contains(&class));
        let h = HostBranch::read(&self.main, self.reg_max)?;
        check_anchors(&self.anchors, h.n_a)?;
        let mut scratch = vec![0.0; 4 * self.reg_max];
        Ok((0..h.batch)
            .map(|b| {
                let best_class = || {
                    let mut hits = h.best_class(b, cfg.conf, |c| !cfg.multi_label || wanted(c));
                    hits.retain(|h| wanted(h.class));
                    hits
                };
                let hits = match self.mode {
                    HeadMode::O2m if cfg.multi_label => h.every_class(b, cfg.conf, wanted),
                    HeadMode::O2m => best_class(),
                    HeadMode::O2o => {
                        // Never more rows than anchors, with several classes per anchor too.
                        let k = cfg.max_det.min(h.n_a);
                        let best_first = |hits: &mut Vec<Hit>| {
                            hits.sort_by(|x, y| y.score.total_cmp(&x.score));
                            hits.truncate(k);
                        };
                        let mut hits = best_class();
                        best_first(&mut hits);
                        if cfg.multi_label {
                            let pairs = hits.iter().flat_map(|top| {
                                let score = |c: u32| sigmoid(h.class_row(b, c as usize)[top.anchor as usize]);
                                let classes = (0..h.nc as u32).filter(|&c| wanted(c));
                                classes.map(move |c| Hit { class: c, score: score(c), ..*top })
                            });
                            hits = pairs.filter(|p| p.score >= cfg.conf).collect();
                            best_first(&mut hits);
                        }
                        hits
                    }
                };
                let mut last: Option<(u32, ObbBox)> = None;
                let mut dets = Vec::with_capacity(hits.len());
                for Hit { anchor, class, score } in hits {
                    let bbox = match last {
                        Some((prev, bbox)) if prev == anchor => bbox,
                        _ => h.decode(b, anchor as usize, &self.anchors, &mut scratch).canonical(),
                    };
                    last = Some((anchor, bbox));
                    dets.push(ObbDetection { bbox, score, class });
                }
                if self.mode == HeadMode::O2m {
                    return obb_nms(&dets, cfg);
                }
                dets.retain(|d| d.bbox.is_valid());
                dets
            })
            .collect())
    }
}
