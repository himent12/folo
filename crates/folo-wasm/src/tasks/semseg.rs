//! [`SemSegmenter`]: the class of every pixel, and pictures of it.

use folo_core::Tensor;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Timing;
use folo_vision::semseg::{ClassMask, FoloSemSegModel, TASK, class_masks};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

use super::TaskInfo;
use super::paint::{PaintOptions, css_colors};
use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime};
use super::segment::{MASK_SIZE, grid_size, resized};
use crate::detector::{Backend, Instant, LoadOptions, err, ms, validate_rgba};

/// Options of [`SemSegmenter::predict`]. `None` stands for the default. (JS: `FoloSemSegOptions`; camelCase, unknown
/// fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SemSegOptions {
    /// Pad the image only to the next multiple of 32 (default `true`), which is faster than to a square.
    pub rect: Option<bool>,
    /// Longest side of the mask, in `32..=8192` (default 2048). Images up to that size get one value per pixel. Larger
    /// ones get a coarser mask, which bounds the time and memory it takes.
    pub mask_size: Option<u32>,
}

/// How much of an image a class covers. (JS: `FoloClassShare`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ClassShare {
    /// Class id.
    pub class: u32,
    /// Class name.
    pub name: String,
    /// Pixels of the mask with this class.
    pub pixels: u64,
    /// Their part of the mask, in `0..=1`.
    pub fraction: f64,
}

/// What [`SemSegmenter::predict`] returns.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SemSegResult {
    /// [`LoadOptions::model_id`].
    pub model_id: String,
    /// Size of the image.
    pub image: folo_api::ImageSize,
    /// The class of every pixel. Serialized without the values, which JS gets as a `Uint8Array`.
    #[serde(serialize_with = "size_of_mask")]
    pub mask: ClassMask,
    /// The classes in the mask, largest first. Equal ones are in id order.
    pub classes: Vec<ClassShare>,
    /// Time taken by the stages.
    pub timing: folo_api::Timing,
    /// Device of the model.
    pub device: String,
    /// Backend of the model.
    pub backend: Backend,
}

fn size_of_mask<S: Serializer>(mask: &ClassMask, to: S) -> Result<S::Ok, S::Error> {
    let mut size = to.serialize_struct("ClassMask", 2)?;
    size.serialize_field("width", &mask.width())?;
    size.serialize_field("height", &mask.height())?;
    size.end()
}

/// A loaded semantic segmentation model.
pub struct SemSegmenter(TaskRuntime<FoloSemSegModel>);

impl TaskNet for FoloSemSegModel {
    const TASK: &'static str = TASK;
    type Output = Tensor;

    fn read(file: &FoloFile) -> folo_vision::Result<Self> {
        let mut model = Self::from_file(file, Purpose::Inference)?;
        if !model.is_fused() {
            model.fuse()?;
        }
        Ok(model)
    }

    fn describe(&self) -> NetInfo {
        let classes = self.detector.classes().to_vec();
        NetInfo {
            arch: self.detector.arch(),
            imgsz: self.detector.imgsz(),
            colors: Some(css_colors(classes.len())),
            classes,
            ..Default::default()
        }
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<Tensor> {
        self.forward(input)
    }

    fn tensors(logits: &mut Tensor) -> Vec<&mut Tensor> {
        vec![logits]
    }
}

impl SemSegmenter {
    /// Reads a `.folo` file with a semantic segmentation model and places it on the chosen backend. The precision is
    /// `f32` or `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend, model and class details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Gives every pixel of an RGBA image (`width * height * 4` bytes, alpha ignored) a class.
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: SemSegOptions,
    ) -> Result<SemSegResult, String> {
        let grid = grid_size([width, height], opts.mask_size.unwrap_or(MASK_SIZE))?;
        let Outputs { net: logits, letterbox, preprocess_ms, inference_ms } =
            self.0.run(rgba, width, height, opts.rect.unwrap_or(true)).await?;
        let start = Instant::now();
        // A network that overflows has no answer, and its pixels would all get class 0.
        if !logits.with_f32_slice(|v| v.iter().all(|v| v.is_finite())).map_err(err)? {
            return Err("the network's scores are not finite numbers".into());
        }
        let mask = class_masks(&logits, &[resized(&letterbox, grid)]).map_err(err)?;
        let mask = mask.into_iter().next().ok_or("the network returned no mask")?;
        let info = self.info();
        let classes = class_shares(&mask, &info.classes);
        Ok(SemSegResult {
            model_id: info.model_id.clone(),
            image: folo_api::ImageSize { width, height },
            mask,
            classes,
            timing: Timing::new(preprocess_ms, inference_ms, ms(start)).to_api(),
            device: info.device.clone(),
            backend: info.backend,
        })
    }

    /// A picture of a mask in the colours of its classes: RGBA bytes, four for each pixel of the mask, to lay over the
    /// image.
    pub fn colorize(&self, mask: &ClassMask, opts: &PaintOptions) -> Result<Vec<u8>, String> {
        opts.colorize(mask, &self.info().classes)
    }

    /// Blends the colours of a mask into the RGBA pixels of an image, over which the mask is stretched. Keeps the
    /// image's alpha.
    pub fn overlay(
        &self,
        mask: &ClassMask,
        rgba: &mut [u8],
        width: u32,
        height: u32,
        opts: &PaintOptions,
    ) -> Result<(), String> {
        validate_rgba(rgba, width, height)?;
        opts.overlay(mask, &self.info().classes, rgba, width as usize)
    }
}

/// The classes that appear in `mask`, largest first and equal ones in id order.
fn class_shares(mask: &ClassMask, names: &[String]) -> Vec<ClassShare> {
    let mut pixels = [0u64; 256];
    mask.data().iter().for_each(|&c| pixels[usize::from(c)] += 1);
    let share = |((class, name), &pixels): ((u32, &String), &u64)| ClassShare {
        class,
        name: name.clone(),
        pixels,
        fraction: pixels as f64 / mask.data().len() as f64,
    };
    let mut all: Vec<_> =
        (0u32..).zip(names).zip(&pixels).filter(|(_, pixels)| **pixels > 0).map(share).collect();
    all.sort_by_key(|c| std::cmp::Reverse(c.pixels));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_come_by_size_and_equal_ones_by_id() {
        let names = ["a", "b", "c", "d"].map(String::from);
        // Class 3 is absent, and 255 is no class.
        let mask = ClassMask::from_raw(4, 2, vec![2, 1, 2, 1, 0, 255, 255, 255]).unwrap();
        let share =
            |class, name: &str, pixels, fraction| ClassShare { class, name: name.into(), pixels, fraction };
        assert_eq!(
            class_shares(&mask, &names),
            [share(1, "b", 2, 0.25), share(2, "c", 2, 0.25), share(0, "a", 1, 0.125)]
        );
    }
}
