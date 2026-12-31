//! Several detectors on one image, with their detections fused into one list (`docs/VISION.md`, "Model ensembles").

mod fuse;

use folo_data::Image;
use serde::{Deserialize, Serialize};

use fuse::ClassWeight;
pub use fuse::merge_ensemble_detections;

use super::{ImageView, PredictConfig, Prediction, Predictor, Timing, ms, validate_nms_rules};
use crate::Instant;
use crate::error::{Error, Result};
use crate::fusion::{BoxFusion, ScoreRule};
use crate::model::class_transfer::match_class_indices;
use crate::nms::NmsKind;

/// How an ensemble makes one detection of the boxes its models found for one object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum EnsembleFusion {
    /// Weighted Boxes Fusion (Solovyev et al. 2021): the box and the score are averages over the boxes that overlap.
    ///
    /// Each box counts by its score times the weight of its model. The average score is then multiplied by the
    /// weight of the models that found the object, as a share of the weight of all models that look for its class:
    /// an object that one of two equal models finds keeps half of its score.
    #[default]
    Wbf,
    /// NMS over the boxes of all models: the best-scoring box suppresses those it overlaps, or lowers their scores.
    ///
    /// Scores are first multiplied by the weight of their model over the largest weight of the models that look for
    /// the class, or of all models with [`EnsembleConfig::agnostic`]. Equal weights leave them unchanged.
    Nms {
        /// The suppression rule: plain, DIoU, Soft-NMS or Matrix-NMS.
        #[serde(default)]
        nms_kind: NmsKind,
        /// Refine each box of the result from those it suppressed: they overlap it by more than
        /// [`EnsembleConfig::iou`] and are not in the result themselves. Boxes with a score that is not above
        /// [`EnsembleConfig::conf`] count too.
        ///
        /// [`BoxFusion::Dfl`] works as [`BoxFusion::Vote`] here, because the side distributions of the heads are gone
        /// by then. [`BoxFusion::Sebf`] and [`BoxFusion::W2`] are an error with Soft-NMS and Matrix-NMS.
        #[serde(default)]
        box_fusion: BoxFusion,
    },
}

/// Settings of an [`EnsemblePredictor`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnsembleConfig {
    /// How the detections of the models become one list.
    pub fusion: EnsembleFusion,
    /// Weight of each model, in their order: finite and above zero. `None` weights them equally.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f32>>,
    /// Keep detections whose score after the fusion is above this.
    ///
    /// The score a box needs to enter the fusion is the `conf` of its own model. Give the models a lower one than
    /// the ensemble, so that a model that is unsure still supports the box of another one.
    ///
    /// [`EnsembleFusion::Wbf`] lowers the score of an object that some models miss. With two equal models, one that only
    /// one of them finds needs more than twice this value: more than 0.5 by default.
    pub conf: f32,
    /// Boxes that overlap by more than this IoU are one object, also when one model found both. Below the NMS `iou` of
    /// the models (0.7 by default, as here) the fusion joins boxes that a model kept apart.
    pub iou: f32,
    /// Detections kept per image. Each model hands over at most its own `max_det`.
    pub max_det: usize,
    /// Keep only these class ids of [`EnsemblePredictor::classes`]. The models look for nothing else either, so
    /// other classes do not use up their `max_det`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<u32>>,
    /// Fuse boxes of different classes too, and run the NMS of every model class-agnostic. The best-scoring box
    /// gives the class.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub agnostic: bool,
}

impl Default for EnsembleConfig {
    fn default() -> Self {
        Self {
            fusion: EnsembleFusion::Wbf,
            weights: None,
            conf: 0.25,
            iou: 0.7,
            max_det: 300,
            classes: None,
            agnostic: false,
        }
    }
}

impl EnsembleConfig {
    fn validate(&self, models: usize) -> Result<()> {
        config_error_if!(models == 0, "an ensemble needs at least one model");
        if let Some(weights) = &self.weights {
            config_error_if!(
                weights.len() != models,
                "ensemble weights must have one value per model, got {} for {models} models",
                weights.len()
            );
            config_error_if!(
                !weights.iter().all(|w| w.is_finite() && *w > 0.0),
                "ensemble weights must be finite and above 0, got {weights:?}"
            );
        }
        config_error_if!(
            !(0.0..=1.0).contains(&self.conf) || !(0.0..=1.0).contains(&self.iou),
            "ensemble conf and iou must be in 0..=1, got {} and {}",
            self.conf,
            self.iou
        );
        config_error_if!(self.max_det == 0, "ensemble max_det must be at least 1");
        match self.fusion {
            EnsembleFusion::Wbf => Ok(()),
            EnsembleFusion::Nms { nms_kind, box_fusion } => {
                validate_nms_rules(nms_kind, ScoreRule::None, box_fusion)
            }
        }
    }

    fn weight(&self, model: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |w| f64::from(w[model]))
    }

    fn keeps_class(&self, class: u32) -> bool {
        self.classes.as_ref().is_none_or(|c| c.contains(&class))
    }
}

/// What the ensemble changes about a model it runs.
struct Membership {
    /// The settings the model came with.
    own: PredictConfig,
    /// The ensemble's id of each of the model's classes, unless both number them alike.
    class_ids: Option<Vec<u32>>,
}

impl Membership {
    fn class_id(&self, class: u32) -> u32 {
        self.class_ids.as_ref().map_or(class, |ids| ids[class as usize])
    }

    /// Whether the model reports its class `class` under the settings of the ensemble.
    fn looks_for(&self, class: u32, cfg: &EnsembleConfig) -> bool {
        self.own.classes.as_ref().is_none_or(|c| c.contains(&class)) && cfg.keeps_class(self.class_id(class))
    }

    fn settings(&self, cfg: &EnsembleConfig, num_classes: u32) -> PredictConfig {
        let filtered = self.own.classes.is_some() || cfg.classes.is_some();
        PredictConfig {
            classes: filtered.then(|| (0..num_classes).filter(|&c| self.looks_for(c, cfg)).collect()),
            agnostic: self.own.agnostic || cfg.agnostic,
            ..self.own.clone()
        }
    }
}

/// Runs several detectors on the same image and fuses what they find.
///
/// The models can differ in architecture, size, input size, precision and device, as long as they detect the same
/// classes. They run one after another, each with the settings it was opened with, except for
/// [`EnsembleConfig::classes`] and [`EnsembleConfig::agnostic`], which hold for every model.
///
/// ```no_run
/// use folo_vision::{EnsembleConfig, EnsemblePredictor, PredictConfig, Predictor};
///
/// # fn main() -> folo_vision::Result<()> {
/// // A low `conf` lets a model support what another one is sure of.
/// let small = Predictor::open("folo-s.folo", PredictConfig { conf: 0.05, ..Default::default() })?;
/// let large = Predictor::open("folo2-l.folo", PredictConfig { conf: 0.05, imgsz: 960, ..Default::default() })?;
/// let cfg = EnsembleConfig { weights: Some(vec![1.0, 2.0]), ..Default::default() };
/// let ensemble = EnsemblePredictor::new(vec![small, large], cfg)?;
/// let found = ensemble.predict(&folo_data::read_image("street.jpg".as_ref())?)?;
/// # Ok(())
/// # }
/// ```
pub struct EnsemblePredictor {
    models: Vec<Predictor>,
    memberships: Vec<Membership>,
    /// Weights of the models that look for each class.
    class_weights: Vec<ClassWeight>,
    cfg: EnsembleConfig,
}

impl EnsemblePredictor {
    /// An ensemble of `models`, which must detect the same classes. Their order may differ: classes are matched by
    /// name, and the first model gives the ids. One model alone keeps its detections as they are.
    pub fn new(models: Vec<Predictor>, cfg: EnsembleConfig) -> Result<Self> {
        let memberships = models
            .iter()
            .enumerate()
            .map(|(i, model)| {
                let class_ids = match_classes(&models[0], model, i + 1)?;
                Ok(Membership { own: model.config().clone(), class_ids })
            })
            .collect::<Result<_>>()?;
        let mut ensemble =
            Self { models, memberships, class_weights: Vec::new(), cfg: EnsembleConfig::default() };
        ensemble.set_config(cfg)?;
        Ok(ensemble)
    }

    /// The models, in order, with the settings the ensemble runs them with.
    pub fn models(&self) -> &[Predictor] {
        &self.models
    }

    /// Class names. Detections and [`EnsembleConfig::classes`] use their indices.
    pub fn classes(&self) -> &[String] {
        self.models[0].classes()
    }

    /// The settings.
    pub fn config(&self) -> &EnsembleConfig {
        &self.cfg
    }

    /// Change the settings. After an error the old ones still hold.
    pub fn set_config(&mut self, cfg: EnsembleConfig) -> Result<()> {
        cfg.validate(self.models.len())?;
        let num_classes = self.classes().len() as u32;
        if let Some(id) = cfg.classes.iter().flatten().find(|&&id| id >= num_classes) {
            return Err(Error::Config(format!(
                "ensemble class {id} is out of range for {num_classes} classes"
            )));
        }
        for (model, membership) in self.models.iter_mut().zip(&self.memberships) {
            model.set_config(membership.settings(&cfg, num_classes))?;
        }
        self.class_weights = vec![ClassWeight::default(); num_classes as usize];
        for (i, membership) in self.memberships.iter().enumerate() {
            for class in (0..num_classes).filter(|&c| membership.looks_for(c, &cfg)) {
                self.class_weights[membership.class_id(class) as usize].add(cfg.weight(i));
            }
        }
        self.cfg = cfg;
        Ok(())
    }

    /// Predict one image.
    pub fn predict(&self, img: &Image) -> Result<Prediction> {
        self.predict_view(ImageView::from(img))
    }

    /// [`Self::predict`] from borrowed pixels, with the same detections. All models read the same view.
    pub fn predict_view(&self, view: ImageView<'_>) -> Result<Prediction> {
        Ok(self.predict_batch_views(&[view])?.pop().expect("one image"))
    }

    /// Predict a batch of images, in input order.
    pub fn predict_batch(&self, imgs: &[Image]) -> Result<Vec<Prediction>> {
        self.predict_batch_views(&imgs.iter().map(ImageView::from).collect::<Vec<_>>())
    }

    /// [`Self::predict_batch`] from borrowed pixels.
    ///
    /// The timing of a prediction is the sum over the models, with the fusion in `postprocess_ms`.
    pub fn predict_batch_views(&self, views: &[ImageView<'_>]) -> Result<Vec<Prediction>> {
        let mut found = Vec::with_capacity(self.models.len());
        for (model, membership) in self.models.iter().zip(&self.memberships) {
            let mut predictions = model.predict_batch_views(views)?;
            for d in predictions.iter_mut().flat_map(|p| &mut p.detections) {
                d.class = membership.class_id(d.class);
            }
            found.push(predictions.into_iter());
        }
        Ok(views
            .iter()
            .map(|view| {
                let of_image: Vec<Prediction> =
                    found.iter_mut().map(|p| p.next().expect("one prediction per image")).collect();
                let start = Instant::now();
                let dets: Vec<_> = of_image.iter().map(|p| p.detections.as_slice()).collect();
                let detections = fuse::fuse(&dets, &self.cfg, |class| self.class_weights[class as usize]);
                let sum = |part: fn(&Timing) -> f64| of_image.iter().map(|p| part(&p.timing)).sum::<f64>();
                let [width, height] = view.size();
                let timing = Timing::new(
                    sum(|t| t.preprocess_ms),
                    sum(|t| t.inference_ms),
                    sum(|t| t.postprocess_ms) + ms(start),
                );
                Prediction { width, height, detections, timing }
            })
            .collect())
    }
}

/// The id in `first` of each class of `model`, or `None` when both have the same list.
fn match_classes(first: &Predictor, model: &Predictor, position: usize) -> Result<Option<Vec<u32>>> {
    let (want, have) = (first.classes(), model.classes());
    if want == have {
        return Ok(None);
    }
    let differs = |what: String| {
        Err(Error::Config(format!(
            "the models of an ensemble must detect the same classes, but model {position} ({}) {what} model 1 ({})",
            model.arch(),
            first.arch()
        )))
    };
    if want.len() != have.len() {
        return differs(format!("has {} classes, unlike the {} of", have.len(), want.len()));
    }
    let mut ids = vec![None; have.len()];
    let mut taken = vec![false; want.len()];
    for (class, id) in match_class_indices(want, have) {
        if !std::mem::replace(&mut taken[id], true) {
            ids[class] = Some(id as u32);
        }
    }
    match ids.iter().position(Option::is_none) {
        Some(class) => differs(format!("has a class {:?} that does not match one of", have[class])),
        None => Ok(Some(ids.into_iter().flatten().collect())),
    }
}
