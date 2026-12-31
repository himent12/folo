//! [`Segmenter`]: objects and their masks, as outlines or run lengths.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_data::dataset::seg::BitMask;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::segment::{
    FoloSegmentModel, SegDetection, SegOutput, SegPredictConfig, TASK, mask_polygons, postprocess,
};
use folo_vision::{Prediction, Timing};
use serde::{Deserialize, Serialize};

use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime, detector_tensors};
use super::{TaskInfo, TaskOptions, TaskResult};
use crate::detector::{Instant, LoadOptions, err, ms};

/// Default of [`SegmentOptions::mask_size`], [`super::SemSegOptions::mask_size`] and [`super::DepthOptions::map_size`].
const MASK_SIZE: u32 = 2048;
/// Largest value of the same options.
const MAX_MASK_SIZE: u32 = 8192;
/// Memory that the masks of one call may take, if it finds as many objects as it may keep.
const MAX_MASK_BYTES: u64 = 512 << 20;

/// How a mask is returned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaskFormat {
    /// Outlines ([`SegmentBox::polygons`]).
    #[default]
    Polygons,
    /// Run lengths ([`SegmentBox::rle`]).
    Rle,
}

/// Options of [`Segmenter::predict`]. `None` stands for the default. (JS: `FoloSegmentOptions`; camelCase, unknown
/// fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SegmentOptions {
    /// Thresholds, classes, NMS and padding.
    #[serde(flatten)]
    pub common: TaskOptions,
    /// How masks are returned (default [`MaskFormat::Polygons`]).
    pub masks: Option<MaskFormat>,
    /// A pixel belongs to the object when its probability is above this, in `0..=1` (default 0.5).
    pub mask_threshold: Option<f32>,
    /// Longest side of the grid that masks are drawn on, in `32..=8192` (default 2048). Images up to that size get masks
    /// with one cell per pixel. Larger ones get coarser masks, which bounds the memory they take.
    pub mask_size: Option<u32>,
}

/// A mask as COCO's uncompressed run lengths: the cells column by column, as alternating counts of cells outside and
/// inside the object, outside first.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MaskRle {
    /// `[height, width]` of the grid.
    pub size: [usize; 2],
    /// The run lengths. Their sum is `height * width`.
    pub counts: Vec<u32>,
}

/// A detected object with its mask. (JS: `FoloSegmentBox`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SegmentBox {
    /// Class, score and box.
    #[serde(flatten)]
    pub detection: folo_api::ScoredBox,
    /// Area of the mask in image pixels.
    pub area: f64,
    /// The mask's outlines in image pixels, largest first, each as `[x0, y0, x1, y1, ..]`. A hole is an outline of its
    /// own: filling all with the even-odd rule gives the mask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polygons: Option<Vec<Vec<f32>>>,
    /// The mask's run lengths.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rle: Option<MaskRle>,
}

/// What [`Segmenter::predict`] returns.
pub type SegmentResult = TaskResult<SegmentBox>;

/// A loaded segmentation model.
pub struct Segmenter(TaskRuntime<FoloSegmentModel>);

impl TaskNet for FoloSegmentModel {
    const TASK: &'static str = TASK;
    type Output = SegOutput;

    fn read(file: &FoloFile) -> folo_vision::Result<Self> {
        let mut model = Self::from_file(file, Purpose::Inference)?;
        if !model.is_fused() {
            model.fuse()?;
        }
        Ok(model)
    }

    fn describe(&self) -> NetInfo {
        NetInfo {
            arch: self.detector.arch(),
            classes: self.detector.classes().to_vec(),
            imgsz: self.detector.imgsz(),
            num_protos: Some(self.num_protos()),
            ..Default::default()
        }
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<SegOutput> {
        self.forward(input)
    }

    fn tensors(out: &mut SegOutput) -> Vec<&mut Tensor> {
        detector_tensors(&mut out.detect).chain([&mut out.coef_raw, &mut out.protos]).collect()
    }
}

impl Segmenter {
    /// Reads a `.folo` file with a segmentation model and places it on the chosen backend. The precision is `f32` or
    /// `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend, model and class details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Finds and outlines objects in an RGBA image (`width * height * 4` bytes, alpha ignored).
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: SegmentOptions,
    ) -> Result<SegmentResult, String> {
        let def = SegPredictConfig::default();
        let cfg = SegPredictConfig {
            nms: opts.common.nms(&self.info().classes, &def.nms)?,
            mask_threshold: opts.mask_threshold.unwrap_or(def.mask_threshold),
            ..def
        };
        if !(0.0..=1.0).contains(&cfg.mask_threshold) {
            return Err(format!("mask_threshold must be in 0..=1, got {}", cfg.mask_threshold));
        }
        let grid = mask_grid([width, height], opts.mask_size, cfg.nms.max_det)?;
        let Outputs { net, letterbox, preprocess_ms, inference_ms } =
            self.0.run(rgba, width, height, opts.common.rect()).await?;
        let start = Instant::now();
        let on_grid = resized(&letterbox, grid);
        let on_image = ToImage::new(letterbox.orig, grid);
        let format = opts.masks.unwrap_or_default();
        // Each mask is freed as soon as it is converted.
        let (detections, masks) = postprocess(&net, &[on_grid], &cfg)
            .map_err(err)?
            .into_iter()
            .flatten()
            .map(|SegDetection { mut detection, mask, .. }| {
                let b = &mut detection.bbox;
                [b.x1, b.y1] = on_image.point([b.x1, b.y1]);
                [b.x2, b.y2] = on_image.point([b.x2, b.y2]);
                (detection, convert(&mask, format, &on_image))
            })
            .unzip();
        let timing = Timing::new(preprocess_ms, inference_ms, ms(start));
        let found = Prediction { width, height, detections, timing };
        Ok(TaskResult::new(self.info(), found, masks, |detection, (area, polygons, rle)| SegmentBox {
            detection,
            area,
            polygons,
            rle,
        }))
    }
}

/// The size of the grid for the masks or the depth map of an image: the image's own, unless its longest side is above
/// `limit`, which the option called `name` gives.
pub(super) fn grid_size(image: [u32; 2], name: &str, limit: Option<u32>) -> Result<[u32; 2], String> {
    let limit = limit.unwrap_or(MASK_SIZE);
    if !(32..=MAX_MASK_SIZE).contains(&limit) {
        return Err(format!("{name} must be in 32..={MAX_MASK_SIZE}, got {limit}"));
    }
    let longest = image[0].max(image[1]);
    let scale = (f64::from(limit) / f64::from(longest)).min(1.0);
    Ok(image.map(|v| ((f64::from(v) * scale).round() as u32).max(1)))
}

/// [`grid_size`], unless `max_det` masks of that size take too much memory.
fn mask_grid(image: [u32; 2], limit: Option<u32>, max_det: usize) -> Result<[u32; 2], String> {
    let grid @ [w, h] = grid_size(image, "mask_size", limit)?;
    let bytes = u64::from(w.div_ceil(64)) * 8 * u64::from(h);
    if bytes.saturating_mul(max_det as u64) > MAX_MASK_BYTES {
        return Err(format!(
            "{max_det} masks of {w}x{h} can take more than {} MiB; lower max_det or mask_size",
            MAX_MASK_BYTES >> 20
        ));
    }
    Ok(grid)
}

/// `lb` for the same image resized to `size`.
pub(super) fn resized(lb: &Letterbox, size: [u32; 2]) -> Letterbox {
    let ratio = [0, 1]
        .map(|i| if size[i] == lb.orig[i] { lb.ratio[i] } else { lb.resized[i] as f32 / size[i] as f32 });
    Letterbox { orig: size, ratio, ..*lb }
}

/// The way from the grid of the masks to the pixels of the image.
struct ToImage {
    /// Size of a grid cell in image pixels.
    cell: [f32; 2],
    image: [f32; 2],
}

impl ToImage {
    fn new(image: [u32; 2], grid: [u32; 2]) -> Self {
        let image = image.map(|v| v as f32);
        Self { cell: [0, 1].map(|i| image[i] / grid[i] as f32), image }
    }

    /// A point of the grid in image pixels. Rounding would put some points of the far edges just outside the image.
    fn point(&self, p: [f32; 2]) -> [f32; 2] {
        [0, 1].map(|i| (p[i] * self.cell[i]).min(self.image[i]))
    }
}

/// Area, outlines and run lengths of a mask.
fn convert(
    mask: &BitMask,
    format: MaskFormat,
    on_image: &ToImage,
) -> (f64, Option<Vec<Vec<f32>>>, Option<MaskRle>) {
    let area = mask.count() as f64 * f64::from(on_image.cell[0]) * f64::from(on_image.cell[1]);
    match format {
        MaskFormat::Polygons => {
            let flat = |p: Vec<[f32; 2]>| p.into_iter().flat_map(|p| on_image.point(p)).collect();
            (area, Some(mask_polygons(mask).into_iter().map(flat).collect()), None)
        }
        MaskFormat::Rle => (area, None, Some(run_lengths(mask))),
    }
}

fn run_lengths(mask: &BitMask) -> MaskRle {
    let (w, h) = (mask.width(), mask.height());
    let (mut counts, mut inside, mut run) = (Vec::new(), false, 0);
    let mut add = |value: bool, cells: usize| {
        if cells == 0 {
            return;
        }
        if value != inside {
            counts.push(run);
            (inside, run) = (value, 0);
        }
        run += cells as u32;
    };
    match mask.bounds() {
        Some([left, top, right, bottom]) => {
            add(false, left * h);
            for x in left..right {
                add(false, top);
                (top..bottom).for_each(|y| add(mask.get(x, y), 1));
                add(false, h - bottom);
            }
            add(false, (w - right) * h);
        }
        None => add(false, w * h),
    }
    counts.push(run);
    MaskRle { size: [h, w], counts }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_on_the_edge_of_the_grid_stay_on_the_image() {
        let image = [2560, 173];
        let grid = mask_grid(image, None, 1).unwrap();
        let corner = grid.map(|v| v as f32);
        let on_image = ToImage::new(image, grid);
        assert!(corner[1] * on_image.cell[1] > 173.0, "needs a size that rounds up: {grid:?}");
        assert_eq!(on_image.point(corner), [2560.0, 173.0]);
        assert_eq!(on_image.point([0.0, 0.0]), [0.0, 0.0]);
        assert_eq!(ToImage::new(image, image).point([12.3, 172.9]), [12.3, 172.9]);
    }
}
