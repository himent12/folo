//! Fusion of the detections several models found in one image.

use super::{EnsembleConfig, EnsembleFusion};
use crate::boxes::{IouKind, Xyxy, box_iou, iou};
use crate::error::Result;
use crate::fusion::BoxFusion;
use crate::nms::{Detection, NmsConfig, NmsKind, batched_nms_with_kind, nms_detections};

/// Fuse the detections of several models for one image, `dets[i]` being those of model `i`. The result has the highest
/// score first.
///
/// [`super::EnsemblePredictor`] does this after running its models. Call it directly for detections from elsewhere,
/// all in the same pixels and with the same class ids. Every model counts as looking for every class. With a single
/// model there is nothing to fuse: its detections only pass `conf`, `classes` and `max_det`.
pub fn merge_ensemble_detections(dets: &[Vec<Detection>], cfg: &EnsembleConfig) -> Result<Vec<Detection>> {
    cfg.validate(dets.len())?;
    let mut all = ClassWeight::default();
    (0..dets.len()).for_each(|i| all.add(cfg.weight(i)));
    Ok(fuse(&dets.iter().map(Vec::as_slice).collect::<Vec<_>>(), cfg, |_| all))
}

/// The weights of the models that look for a class.
#[derive(Clone, Copy, Default)]
pub(super) struct ClassWeight {
    sum: f64,
    max: f64,
}

impl ClassWeight {
    pub(super) fn add(&mut self, weight: f64) {
        self.sum += weight;
        self.max = self.max.max(weight);
    }
}

/// [`merge_ensemble_detections`] with valid settings and the weights for each class.
pub(super) fn fuse(
    dets: &[&[Detection]],
    cfg: &EnsembleConfig,
    class_weight: impl Fn(u32) -> ClassWeight,
) -> Vec<Detection> {
    let usable = |d: &&Detection| {
        d.score.is_finite() && d.score > 0.0 && d.bbox.is_finite() && cfg.keeps_class(d.class)
    };
    let mut out = match (dets, cfg.fusion) {
        ([only], _) => {
            let mut dets: Vec<Detection> = only.iter().filter(usable).copied().collect();
            // Stable, so that a list in order stays as it is.
            dets.sort_by(|a, b| b.score.total_cmp(&a.score));
            dets
        }
        (_, EnsembleFusion::Wbf) => {
            let boxes = dets.iter().enumerate().flat_map(|(model, dets)| {
                dets.iter().filter(usable).map(move |&det| Weighted { det, model, weight: cfg.weight(model) })
            });
            weighted_boxes(boxes.collect(), cfg, class_weight)
        }
        (_, EnsembleFusion::Nms { nms_kind, box_fusion }) => {
            // Across classes only one scale for all scores keeps the ratio of the weights.
            let heaviest = (0..dets.len()).map(|i| cfg.weight(i)).fold(0.0, f64::max);
            let top = |class| if cfg.agnostic { heaviest } else { class_weight(class).max };
            let scaled = dets.iter().enumerate().flat_map(|(model, dets)| {
                let weight = cfg.weight(model);
                dets.iter().filter(usable).map(move |d| (d, weight))
            });
            let mut scaled: Vec<Detection> = scaled
                .map(|(d, weight)| {
                    let score = (f64::from(d.score) * (weight / top(d.class))) as f32;
                    Detection { score, ..*d }
                })
                .collect();
            let nms = NmsConfig {
                // `cfg.conf` applies below. Boxes under it still refine others.
                conf: 0.0,
                iou: cfg.iou,
                max_det: cfg.max_det,
                agnostic: cfg.agnostic,
                fusion: box_fusion,
                // NMS suppresses above `iou`, and the box fusion takes suppressed boxes from `fusion_iou` on.
                fusion_iou: cfg.iou.next_up().min(1.0),
                nms_kind,
                ..NmsConfig::default()
            };
            if scaled.len() > nms.max_candidates {
                // The best ones, as in `nms_detections`: of equal scores the first.
                scaled.sort_by(|a, b| b.score.total_cmp(&a.score));
                scaled.truncate(nms.max_candidates);
            }
            match box_fusion {
                BoxFusion::Vote | BoxFusion::Dfl => nms_with_voting(&scaled, cfg, nms_kind),
                BoxFusion::None | BoxFusion::Sebf | BoxFusion::W2 => nms_detections(&scaled, &nms),
            }
        }
    };
    out.retain(|d| d.score > cfg.conf);
    out.truncate(cfg.max_det);
    out
}

/// NMS, then each box of the result becomes the average of itself and the boxes it suppressed, weighted by score.
///
/// In [`nms_detections`] the kept boxes vote for each other too. After DIoU-NMS and Soft-NMS they can overlap by more
/// than `iou`, and would then move to the same place.
fn nms_with_voting(dets: &[Detection], cfg: &EnsembleConfig, kind: NmsKind) -> Vec<Detection> {
    let boxes: Vec<Xyxy> = dets.iter().map(|d| d.bbox).collect();
    let scores: Vec<f32> = dets.iter().map(|d| d.score).collect();
    let classes: Vec<u32> = dets.iter().map(|d| d.class).collect();
    let mut kept =
        batched_nms_with_kind(&boxes, &scores, &classes, cfg.iou, cfg.conf, cfg.max_det, cfg.agnostic, kind);
    kept.retain(|&(_, score)| score > cfg.conf);
    let mut suppressed = vec![true; dets.len()];
    kept.iter().for_each(|&(k, _)| suppressed[k] = false);
    let overlap = if kind == NmsKind::Diou { IouKind::Diou } else { IouKind::Iou };
    let vote = |&det: &Detection| Weighted { det, model: 0, weight: 1.0 };
    kept.into_iter()
        .map(|(k, score)| {
            let own = &dets[k];
            let mut votes = Cluster::new(&vote(own));
            for (d, _) in dets.iter().zip(&suppressed).filter(|&(_, &suppressed)| suppressed) {
                if (cfg.agnostic || d.class == own.class) && iou(&own.bbox, &d.bbox, overlap) > cfg.iou {
                    votes.add(&vote(d));
                }
            }
            Detection { bbox: votes.bbox, score, class: own.class }
        })
        .collect()
}

struct Weighted {
    det: Detection,
    model: usize,
    weight: f64,
}

impl Weighted {
    fn mass(&self) -> f64 {
        self.weight * f64::from(self.det.score)
    }
}

/// The boxes of one object.
struct Cluster {
    class: u32,
    /// The average of the boxes so far, which the next ones are compared with.
    bbox: Xyxy,
    /// Sum of the edges, each times the mass of its box.
    edges: [f64; 4],
    mass: f64,
    weight: f64,
    models: Vec<usize>,
    /// Weight of `models`.
    found_by: f64,
}

impl Cluster {
    fn new(first: &Weighted) -> Self {
        let mut cluster = Self {
            class: first.det.class,
            bbox: first.det.bbox,
            edges: [0.0; 4],
            mass: 0.0,
            weight: 0.0,
            models: Vec::new(),
            found_by: 0.0,
        };
        cluster.add(first);
        cluster
    }

    fn add(&mut self, b: &Weighted) {
        let mass = b.mass();
        self.mass += mass;
        self.weight += b.weight;
        for (sum, edge) in self.edges.iter_mut().zip(b.det.bbox.to_array()) {
            *sum += mass * f64::from(edge);
        }
        let [x1, y1, x2, y2] = self.edges.map(|sum| (sum / self.mass) as f32);
        self.bbox = Xyxy::new(x1, y1, x2, y2);
        if !self.models.contains(&b.model) {
            self.models.push(b.model);
            self.found_by += b.weight;
        }
    }
}

/// Weighted Boxes Fusion: from the heaviest box down, each joins the cluster whose average it overlaps most, or
/// starts one. The order does not depend on that of the models.
fn weighted_boxes(
    mut boxes: Vec<Weighted>,
    cfg: &EnsembleConfig,
    class_weight: impl Fn(u32) -> ClassWeight,
) -> Vec<Detection> {
    boxes.sort_by(|a, b| b.mass().total_cmp(&a.mass()).then_with(|| Detection::cmp_desc(&a.det, &b.det)));
    let mut clusters: Vec<Cluster> = Vec::new();
    for b in &boxes {
        let mut best: Option<(f32, usize)> = None;
        for (i, cluster) in clusters.iter().enumerate() {
            if cfg.agnostic || cluster.class == b.det.class {
                let iou = box_iou(&cluster.bbox, &b.det.bbox);
                if iou > best.map_or(cfg.iou, |(iou, _)| iou) {
                    best = Some((iou, i));
                }
            }
        }
        match best {
            Some((_, i)) => clusters[i].add(b),
            None => clusters.push(Cluster::new(b)),
        }
    }
    let mut out: Vec<Detection> = clusters
        .iter()
        .map(|c| Detection {
            bbox: c.bbox,
            score: (c.mass / c.weight * (c.found_by / class_weight(c.class).sum).min(1.0)) as f32,
            class: c.class,
        })
        .collect();
    out.sort_by(Detection::cmp_desc);
    out
}
