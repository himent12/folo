//! [`Classifier`]: the class of a whole image.

use std::mem::take;

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::classify::FoloClassifier;
use folo_vision::{TileRect, Timing};
use serde::{Deserialize, Serialize};

use super::TaskInfo;
use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime};
use crate::detector::{Backend, Instant, LoadOptions, err, ms, network_input};
use crate::simd::{RgbaScratch, crop_rgba_tile};

/// Default of [`ClassifyOptions::top_k`].
const TOP_K: usize = 5;

/// Options of [`Classifier::predict`]. `None` stands for the default. (JS: `FoloClassifyOptions`; camelCase, unknown
/// fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ClassifyOptions {
    /// Classes returned, at least 1 (default 5). A model with fewer classes returns them all.
    pub top_k: Option<usize>,
}

/// A class and its probability. (JS: `FoloClassScore`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ClassScore {
    /// Class id.
    pub class: u32,
    /// Class name.
    pub name: String,
    /// Probability of the class. Those of all classes add up to 1.
    pub score: f32,
}

/// What [`Classifier::predict`] returns.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ClassifyResult {
    /// [`LoadOptions::model_id`].
    pub model_id: String,
    /// Size of the image.
    pub image: folo_api::ImageSize,
    /// The most likely classes, best first. Equal ones are in id order.
    pub top: Vec<ClassScore>,
    /// Time taken by the stages.
    pub timing: folo_api::Timing,
    /// Device of the model.
    pub device: String,
    /// Backend of the model.
    pub backend: Backend,
}

/// A loaded classification model.
pub struct Classifier(TaskRuntime<FoloClassifier>);

impl TaskNet for FoloClassifier {
    const TASK: &'static str = "classify";
    type Output = Tensor;

    fn read(file: &FoloFile) -> folo_vision::Result<Self> {
        let mut model = Self::from_file(file, Purpose::Inference)?;
        model.fuse()?;
        Ok(model)
    }

    fn describe(&self) -> NetInfo {
        NetInfo {
            arch: self.arch(),
            classes: self.classes().to_vec(),
            imgsz: self.imgsz(),
            ..Default::default()
        }
    }

    /// The central square of the image, as in [`FoloClassifier::predict`].
    fn input(
        rgba: &[u8],
        [width, height]: [u32; 2],
        imgsz: u32,
        _rect: bool,
        scratch: &mut RgbaScratch,
    ) -> Result<(Tensor, Letterbox), String> {
        let side = width.min(height);
        if width == height {
            return network_input(rgba, [side; 2], imgsz, false, scratch);
        }
        let square = TileRect { x: (width - side) / 2, y: (height - side) / 2, width: side, height: side };
        let mut pixels = take(&mut scratch.rgba_work);
        crop_rgba_tile(rgba, width, height, square, &mut pixels);
        let input = network_input(&pixels, [side; 2], imgsz, false, scratch);
        scratch.rgba_work = pixels;
        input
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<Tensor> {
        Ok(self.forward(input)?)
    }

    fn tensors(logits: &mut Tensor) -> Vec<&mut Tensor> {
        vec![logits]
    }
}

impl Classifier {
    /// Reads a `.folo` file with a classification model and places it on the chosen backend. The precision is `f32` or
    /// `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend, model and class details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Classifies the central square of an RGBA image (`width * height * 4` bytes, alpha ignored).
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: ClassifyOptions,
    ) -> Result<ClassifyResult, String> {
        let top_k = opts.top_k.unwrap_or(TOP_K);
        if top_k == 0 {
            return Err("top_k must be at least 1".into());
        }
        let Outputs { net: logits, preprocess_ms, inference_ms, .. } =
            self.0.run(rgba, width, height, false).await?;
        let start = Instant::now();
        let probs = logits.softmax(1).and_then(|p| p.to_vec::<f32>()).map_err(err)?;
        let info = self.info();
        let top = best_classes(&probs, &info.classes, top_k)?;
        Ok(ClassifyResult {
            model_id: info.model_id.clone(),
            image: folo_api::ImageSize { width, height },
            top,
            timing: Timing::new(preprocess_ms, inference_ms, ms(start)).to_api(),
            device: info.device.clone(),
            backend: info.backend,
        })
    }
}

/// The `k` most likely classes, best first and equal ones in id order. A network that overflows has no answer.
fn best_classes(probs: &[f32], names: &[String], k: usize) -> Result<Vec<ClassScore>, String> {
    if probs.iter().any(|p| !p.is_finite()) {
        return Err("the network's scores are not finite numbers".into());
    }
    let mut all: Vec<_> = (0u32..).zip(probs).zip(names).collect();
    all.sort_by(|a, b| b.0.1.total_cmp(a.0.1));
    all.truncate(k);
    let score =
        |((class, &score), name): ((u32, &f32), &String)| ClassScore { class, name: name.clone(), score };
    Ok(all.into_iter().map(score).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_classes_come_first_and_equal_ones_by_id() {
        let names = ["a", "b", "c", "d"].map(String::from);
        let ids = |probs: &[f32], k| -> Vec<u32> {
            best_classes(probs, &names, k).unwrap().iter().map(|c| c.class).collect()
        };
        assert_eq!(ids(&[0.1, 0.4, 0.1, 0.4], 3), [1, 3, 0]);
        assert_eq!(ids(&[0.1, 0.2, 0.3, 0.4], 9), [3, 2, 1, 0]);
        assert!(best_classes(&[0.5, f32::NAN, 0.5, 0.0], &names, 1).unwrap_err().contains("not finite"));
    }
}
