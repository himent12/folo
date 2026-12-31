//! [`DepthEstimator`]: how far away every pixel is, and pictures of it.

use folo_core::Tensor;
use folo_data::dataset::depth::DepthMap;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Timing;
use folo_vision::depth::{Colormap, FoloDepthModel, TASK, depth_maps};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::TaskInfo;
use super::paint::{Blend, OPACITY, blend, layer, opacity, rgba_pixel};
use super::runtime::{NetInfo, Outputs, TaskNet, TaskRuntime};
use super::segment::{grid_size, resized};
use crate::detector::{Backend, Instant, LoadOptions, err, ms, validate_rgba};

/// Options of [`DepthEstimator::predict`]. `None` stands for the default. (JS: `FoloDepthOptions`; camelCase, unknown
/// fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DepthOptions {
    /// Pad the image only to the next multiple of 32 (default `true`), which is faster than to a square.
    pub rect: Option<bool>,
    /// Longest side of the depth map, in `32..=8192` (default 2048). Images up to that size get one depth per pixel.
    /// Larger ones get a coarser map, which bounds the time and memory it takes.
    pub map_size: Option<u32>,
}

/// A depth map and what is in it. (JS: `FoloDepthMap`; camelCase.)
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DepthPrediction {
    /// The depth of every pixel, in the unit of the model's training data. Serialized as `width` and `height`, without
    /// the values, which JS gets as a `Float32Array`.
    #[serde(flatten, serialize_with = "size_of_map")]
    pub map: DepthMap,
    /// Smallest depth of the map.
    pub min_depth: f64,
    /// Largest depth of the map.
    pub max_depth: f64,
    /// Mean depth of the map.
    pub mean_depth: f64,
}

fn size_of_map<S: Serializer>(map: &DepthMap, to: S) -> Result<S::Ok, S::Error> {
    let mut size = to.serialize_struct("DepthMap", 2)?;
    size.serialize_field("width", &map.width)?;
    size.serialize_field("height", &map.height)?;
    size.end()
}

impl DepthPrediction {
    /// Sums up a map with at least one depth, all finite.
    fn new(map: DepthMap) -> Self {
        let start = (f32::INFINITY, f32::NEG_INFINITY, 0.0);
        let (min, max, sum) =
            map.data.iter().fold(start, |(min, max, sum), &d| (d.min(min), d.max(max), sum + f64::from(d)));
        let mean_depth = sum / map.data.len() as f64;
        DepthPrediction { map, min_depth: min.into(), max_depth: max.into(), mean_depth }
    }
}

/// What [`DepthEstimator::predict`] returns.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DepthResult {
    /// [`LoadOptions::model_id`].
    pub model_id: String,
    /// Size of the image.
    pub image: folo_api::ImageSize,
    /// The depth map.
    pub depth: DepthPrediction,
    /// Time taken by the stages.
    pub timing: folo_api::Timing,
    /// Device of the model.
    pub device: String,
    /// Backend of the model.
    pub backend: Backend,
}

/// A loaded monocular depth model.
pub struct DepthEstimator(TaskRuntime<FoloDepthModel>);

impl TaskNet for FoloDepthModel {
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
        let range = self.range();
        NetInfo {
            arch: self.arch(),
            imgsz: self.imgsz(),
            depth_range: Some([range.min_depth, range.max_depth]),
            ..Default::default()
        }
    }

    fn run(&self, input: &Tensor) -> folo_vision::Result<Tensor> {
        self.forward(input)
    }

    fn tensors(depths: &mut Tensor) -> Vec<&mut Tensor> {
        vec![depths]
    }
}

impl DepthEstimator {
    /// Reads a `.folo` file with a monocular depth model and places it on the chosen backend. The precision is `f32` or
    /// `f16`.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        TaskRuntime::load(bytes, opts).await.map(Self)
    }

    /// Backend and model details.
    pub fn info(&self) -> &TaskInfo {
        &self.0.info
    }

    /// Estimates the depth of every pixel of an RGBA image (`width * height * 4` bytes, alpha ignored).
    pub async fn predict(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: DepthOptions,
    ) -> Result<DepthResult, String> {
        let grid = grid_size([width, height], "map_size", opts.map_size)?;
        let Outputs { net: depths, letterbox, preprocess_ms, inference_ms } =
            self.0.run(rgba, width, height, opts.rect.unwrap_or(true)).await?;
        let start = Instant::now();
        if !depths.with_f32_slice(|v| v.iter().all(|v| v.is_finite())).map_err(err)? {
            return Err("the network's depths are not finite numbers".into());
        }
        let map = depth_maps(&depths, &[resized(&letterbox, grid)]).map_err(err)?;
        let depth = DepthPrediction::new(map.into_iter().next().ok_or("the network returned no depth map")?);
        let info = self.info();
        Ok(DepthResult {
            model_id: info.model_id.clone(),
            image: folo_api::ImageSize { width, height },
            depth,
            timing: Timing::new(preprocess_ms, inference_ms, ms(start)).to_api(),
            device: info.device.clone(),
            backend: info.backend,
        })
    }
}

/// How to paint a depth map, in the colours of [`folo_vision::depth::colorize`]. `None` stands for the default. (JS:
/// `FoloDepthPaintOptions`; camelCase, unknown fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DepthPaintOptions {
    /// The colours (default [`Colormap::Turbo`]).
    pub colormap: Option<Colormap>,
    /// `[near, far]`: the depths that get the last and the first colour of the map, as do those beyond them. Default:
    /// the smallest and the largest depth of the map. A fixed range paints the frames of a video alike.
    #[serde(deserialize_with = "near_and_far")]
    pub range: Option<[f32; 2]>,
    /// Strength of the colours, from 0 (invisible) to 1. Default 1 for [`Self::colorize`] and 0.5 for
    /// [`Self::overlay`].
    pub opacity: Option<f32>,
}

/// Reads [`DepthPaintOptions::range`], with an error that names it.
fn near_and_far<'de, D: Deserializer<'de>>(value: D) -> Result<Option<[f32; 2]>, D::Error> {
    Deserialize::deserialize(value)
        .map_err(|_| serde::de::Error::custom("range must be [near, far], two numbers"))
}

impl DepthPaintOptions {
    /// What `of` makes of the colour of each depth of `map`, and of `None` for a value that is no depth
    /// ([`DepthMap::is_valid`]).
    fn painter<P: Copy>(
        &self,
        map: &DepthMap,
        of: impl Fn(Option<[u8; 3]>) -> P,
    ) -> Result<impl Fn(f32) -> P, String> {
        let &DepthMap { width, height, ref data } = map;
        if data.len() as u64 != u64::from(width) * u64::from(height) {
            return Err(format!("a {width}x{height} depth map cannot have {} values", data.len()));
        }
        let [near, far] = match self.range {
            Some([near, far]) if near < far && (far - near).is_finite() => [near, far],
            Some([near, far]) => {
                return Err(format!(
                    "range must be [near, far] with near < far and a finite span, got [{near}, {far}]"
                ));
            }
            None => {
                let depths = data.iter().copied().filter(|&d| DepthMap::is_valid(d));
                depths.fold([f32::INFINITY, 0.0], |[near, far], d| [near.min(d), far.max(d)])
            }
        };
        let span = far - near;
        let table = self.colormap.unwrap_or_default().table().map(|color| of(Some(color)));
        let none = of(None);
        Ok(move |depth| {
            if !DepthMap::is_valid(depth) {
                return none;
            }
            // A map with one depth everywhere is all near.
            let closeness = if span > 0.0 { (far - depth) / span } else { 1.0 };
            // Rounds like `Colormap::rgb`. wasm has no instruction for `f32::round`, and adding 0.5 would round the
            // number just below 0.5 up.
            table[(closeness.clamp(0.0, 1.0) * 255.0 + 0.5f32.next_down()) as usize]
        })
    }

    /// A picture of a depth map: RGBA bytes, four for each pixel of the map. Values that are no depth are transparent.
    pub fn colorize(&self, map: &DepthMap) -> Result<Vec<u8>, String> {
        let opacity = opacity(self.opacity, 1.0)?;
        layer(&map.data, self.painter(map, |color| rgba_pixel(color, opacity))?)
    }

    /// Blends the colours of a depth map into the RGBA pixels of an image, over which the map is stretched. Keeps the
    /// image's alpha, and pixels whose value is no depth.
    pub fn overlay(&self, map: &DepthMap, rgba: &mut [u8], width: u32, height: u32) -> Result<(), String> {
        validate_rgba(rgba, width, height)?;
        let opacity = opacity(self.opacity, OPACITY)?;
        let of = self.painter(map, |color| Blend::new(color, opacity))?;
        if map.data.is_empty() {
            return Err(format!("the depth map is empty ({}x{})", map.width, map.height));
        }
        blend(&map.data, map.width as usize, rgba, width as usize, of)
    }
}
