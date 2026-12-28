//! Canvas selection and accounting for validation.

use super::*;
use crate::predict::{AutoSize, area_canvas};

/// Number of images evaluated at each detector input `[width, height]` after trimming.
pub type CanvasCounts = BTreeMap<[u32; 2], usize>;

/// Choose one canvas per image, matching [`crate::Predictor::predict_auto_size`].
/// Requires batch one. [`Detector::max_auto_size`] replaces `cfg.imgsz` as the
/// area bound. A requested horizontal flip reuses the canvas. The returned
/// histogram counts each image once at its actual trimmed size.
pub fn validate_auto_size_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    refine_edges: bool,
) -> Result<(ValResult, CanvasCounts)> {
    if cfg.batch != 1 {
        return Err(Error::Config("auto-size requires batch size 1".into()));
    }
    let policy = AutoSize::for_model(model)?;
    let cfg = ValConfig { imgsz: policy.max_size(), ..cfg.clone() };
    let mut counts = CanvasCounts::new();
    let mode = Views::Auto { policy, refine_edges, counts: &mut counts };
    let (result, _, _) = validate_views(ValModel::from_detector(model), ds, &cfg, mode)?;
    Ok((result, counts))
}

pub(super) enum Views<'a> {
    Single,
    Edges,
    Rect { refine_edges: bool },
    Area { refine_edges: bool },
    Auto { policy: AutoSize, refine_edges: bool, counts: &'a mut CanvasCounts },
    Multi(ViewSet),
}

impl Views<'_> {
    /// Optional multi-view schedule, retained RGB pixels and stride trimming.
    pub(super) fn settings(&self) -> (Option<ViewSet>, bool, bool) {
        match *self {
            Self::Single => (None, false, false),
            Self::Edges => (None, true, false),
            Self::Rect { refine_edges } | Self::Area { refine_edges } | Self::Auto { refine_edges, .. } => {
                (None, refine_edges, true)
            }
            Self::Multi(v) => (Some(v), false, false),
        }
    }

    pub(super) fn loader(&self, ds: Arc<dyn Dataset>, cfg: LoaderConfig) -> folo_data::Result<DataLoader> {
        match *self {
            Self::Area { .. } => {
                let size = cfg.imgsz;
                let targets = (0..ds.len())
                    .map(|i| ds.image_size(i).map_or([size; 2], |(w, h)| area_canvas(w, h, size)))
                    .collect();
                DataLoader::new_val_canvases(ds, cfg, targets)
            }
            Self::Auto { policy, .. } => DataLoader::new_val_by_image(ds, cfg, move |img| policy.target(img)),
            _ => DataLoader::new(ds, cfg),
        }
    }

    pub(super) fn record(&mut self, batch: &Batch) {
        if let Self::Auto { counts, .. } = self {
            let [n, _, h, w] = batch.shape;
            *counts.entry([w as u32, h as u32]).or_default() += n;
        }
    }
}
