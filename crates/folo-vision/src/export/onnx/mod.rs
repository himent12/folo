//! ONNX export (opset 17, IR version 8) of a fused [`FoloModel`] or [`crate::model::v2::FoloV2Model`].

pub mod proto;

mod blocks;
mod decode;
mod depth;
mod graph;
mod obb_classify;
mod semseg;
mod task;
mod v2;
mod v2_convnext;
mod v2_frontier;

use std::collections::BTreeMap;
use std::path::Path;

use crate::model::v2::FoloV2Model;
use folo_nn::Module;
use folo_nn::io::{ModelFile, Purpose};

use crate::model::{Detector, FoloModel, HeadMode};
use crate::{Error, Result};
use graph::Graph;
use proto::{DataType, Dim};
pub use v2::{export_v2, export_v2_with_axes};

/// The ONNX opset the exporter targets.
pub const OPSET: i64 = 17;
/// The IR version that goes with [`OPSET`].
pub const IR_VERSION: i64 = 8;
/// The input's name.
pub const INPUT: &str = "images";

/// Independent control over symbolic batch and spatial (`height`, `width`) ONNX dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicAxes {
    /// Emit symbolic `"batch"` dimension instead of fixed [`OnnxOptions::batch`].
    pub batch: bool,
    /// Emit symbolic `"height"`, `"width"` (and `"anchors"` / `"max_det"`) and dynamic anchor grids.
    pub hw: bool,
}

impl DynamicAxes {
    /// Fixed batch, height, and width.
    pub const STATIC: Self = DynamicAxes { batch: false, hw: false };
    /// Dynamic batch only; fixed height and width.
    pub const BATCH: Self = DynamicAxes { batch: true, hw: false };
    /// Dynamic height and width only; fixed batch size.
    pub const HW: Self = DynamicAxes { batch: false, hw: true };
    /// Dynamic batch, height, and width.
    pub const ALL: Self = DynamicAxes { batch: true, hw: true };

    /// Construct from explicit `(batch, hw)` flags.
    pub const fn new(batch: bool, hw: bool) -> Self {
        DynamicAxes { batch, hw }
    }

    /// Map [`OnnxOptions::dynamic`] (`true` → [`Self::ALL`], `false` → [`Self::STATIC`]).
    pub const fn from_dynamic(dynamic: bool) -> Self {
        DynamicAxes { batch: dynamic, hw: dynamic }
    }

    /// True if either batch or spatial dimensions are symbolic.
    pub const fn is_any(self) -> bool {
        self.batch || self.hw
    }

    pub(super) fn input_dims(self, opts: &OnnxOptions) -> (Dim, Dim, Dim) {
        let bdim = if self.batch { Dim::Param("batch".into()) } else { Dim::Value(opts.batch) };
        let (hdim, wdim) = if self.hw {
            (Dim::Param("height".into()), Dim::Param("width".into()))
        } else {
            (Dim::Value(opts.height as usize), Dim::Value(opts.width as usize))
        };
        (bdim, hdim, wdim)
    }
}

/// ONNX export options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxOptions {
    /// Input height in pixels (positive multiple of 32).
    pub height: u32,
    /// Input width in pixels (positive multiple of 32).
    pub width: u32,
    /// Fixed batch size (ignored with dynamic `batch`).
    pub batch: usize,
    /// Symbolic batch, height and width (`DynamicAxes::ALL`).
    pub dynamic: bool,
    /// `F16` weights, input, activations and outputs.
    pub half: bool,
    /// Decode inside the graph (`detections: [B, A, 4 + nc]` or `[B, K, 6]` for `o2o`).
    pub decode: bool,
    /// `o2o` head with `decode`: detections per image (`K = min(max_det, A)`).
    pub max_det: usize,
    /// [`export_file`]: head branch to export (`None` uses the file's mode).
    pub head: Option<HeadMode>,
    /// Extra `metadata_props` (exporter-owned keys always win).
    pub metadata: BTreeMap<String, String>,
}

/// `[width, height]` of a graph at `imgsz`. Without a `frame` it is a square. With the `[width, height]` of a camera's
/// pictures it is the canvas that [`crate::Predictor`] puts such a picture on: its longer side is `imgsz`, and the other
/// one ends at the next multiple of 32 after the picture.
pub fn graph_size(imgsz: u32, frame: Option<[u32; 2]>) -> [u32; 2] {
    frame.map_or([imgsz; 2], |[width, height]| crate::predict::rect_canvas(width, height, imgsz, true))
}

impl OnnxOptions {
    /// Square `imgsz × imgsz`, batch 1, `F32`, raw-output export.
    pub fn new(imgsz: u32) -> Self {
        OnnxOptions {
            height: imgsz,
            width: imgsz,
            batch: 1,
            dynamic: false,
            half: false,
            decode: false,
            max_det: 300,
            head: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Resolve [`DynamicAxes`] implied by `self.dynamic`.
    pub const fn dynamic_axes(&self) -> DynamicAxes {
        DynamicAxes::from_dynamic(self.dynamic)
    }

    pub(super) fn validate(&self, stride: u32) -> Result<()> {
        for (what, v) in [("height", self.height), ("width", self.width)] {
            config_error_if!(
                v == 0 || !v.is_multiple_of(stride),
                "ONNX export: {what} {v} must be a positive multiple of {stride}"
            );
        }
        config_error_if!(self.batch == 0, "ONNX export: batch must be at least 1");
        config_error_if!(self.max_det == 0, "ONNX export: max_det must be at least 1");
        Ok(())
    }
}

/// A graph input or output: name, element type and shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxValue {
    /// Value name.
    pub name: String,
    /// `float` or `float16`.
    pub dtype: &'static str,
    /// Shape; symbolic dimensions are named.
    pub shape: Vec<Dim>,
}

/// Encoded ONNX model and summary metadata.
pub struct OnnxExport {
    /// Serialized `ModelProto`.
    pub bytes: Vec<u8>,
    /// Graph inputs (`images`).
    pub inputs: Vec<OnnxValue>,
    /// Graph outputs (`box_raw`, `cls_raw`, `iou_raw`, or `detections`).
    pub outputs: Vec<OnnxValue>,
    /// Op type of every node, in graph order.
    pub ops: Vec<String>,
    /// Number of initializers.
    pub initializers: usize,
    /// `metadata_props` written.
    pub metadata: BTreeMap<String, String>,
}

impl OnnxExport {
    /// Write the model to `path`, replacing it atomically via a fresh temporary sibling file.
    pub fn write_to(&self, path: impl AsRef<Path>) -> Result<()> {
        use std::io::Write;
        let path = path.as_ref();
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(format!(".{}", std::process::id()));
        let (tmp, f) = (0u32..)
            .find_map(|n| {
                let mut nm = name.clone();
                nm.push(format!(".{n}.tmp"));
                let p = path.with_file_name(nm);
                match std::fs::OpenOptions::new().write(true).create_new(true).open(&p) {
                    Ok(f) => Some(Ok((p, f))),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                    Err(e) => Some(Err(Error::io(&p, e))),
                }
            })
            .expect("some temporary name is free")?;
        let res = (|| {
            let mut f = f;
            f.write_all(&self.bytes)?;
            f.sync_all()
        })()
        .and_then(|()| folo_nn::io::rename_over(&tmp, path));
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error::io(path, e));
        }
        Ok(())
    }
}

impl FoloModel {
    /// Export this fused v1 model as an ONNX graph, deriving dynamic axes from `opts.dynamic`.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        export(self, opts)
    }

    /// Export this fused v1 model as an ONNX graph with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        export_with_axes(self, opts, axes)
    }
}

impl Detector {
    /// Export this fused detector (`folo-*` or `folo2-*`) as an ONNX graph.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        export_detector(self, opts)
    }

    /// Export this fused detector as an ONNX graph with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        export_detector_with_axes(self, opts, axes)
    }
}

/// Build the ONNX model of a fused [`Detector`], deriving dynamic axes from `opts.dynamic`.
pub fn export_detector(model: &Detector, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_detector_with_axes(model, opts, opts.dynamic_axes())
}

/// Build the ONNX model of a fused [`Detector`] with independent [`DynamicAxes`].
pub fn export_detector_with_axes(
    model: &Detector,
    opts: &OnnxOptions,
    axes: DynamicAxes,
) -> Result<OnnxExport> {
    build_export(model.into(), opts, axes, false, None)
}

/// Export a fused F32 detector with each top-down 1×1 projection split across resolutions.
///
/// The graph reuses the coarse contribution at its four destinations. Changing the order of
/// floating-point sums can affect rounding. Benchmark the graph on the intended runtime.
/// Pass the same `axes` as for [`export_detector_with_axes`].
pub fn export_projected(model: &Detector, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    check_projection_precision(opts)?;
    build_export(model.into(), opts, axes, true, None)
}

fn check_projection_precision(opts: &OnnxOptions) -> Result<()> {
    if opts.half {
        return Err(Error::Config("ONNX export: projecting before resize requires an F32 graph".into()));
    }
    Ok(())
}

// The family-specific entry points already borrow their model. Avoid cloning a detector
// or threading dispatch callbacks through every stage of graph construction.
#[derive(Clone, Copy)]
enum ExportModel<'a> {
    V1(&'a FoloModel),
    V2(&'a FoloV2Model),
}

impl<'a> From<&'a Detector> for ExportModel<'a> {
    fn from(model: &'a Detector) -> Self {
        match model {
            Detector::V1(m) => Self::V1(m),
            Detector::V2(m) => Self::V2(m),
        }
    }
}

/// Load a `.folo` file for inference on CPU, fuse it, and export to ONNX.
pub fn export_file(file: &ModelFile, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_file_with_axes(file, opts, opts.dynamic_axes())
}

/// [`export_file`] with independent [`DynamicAxes`].
pub fn export_file_with_axes(file: &ModelFile, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    export_detector_with_axes(&load_for_export(file, opts)?, opts, axes)
}

/// Load and fuse the selected head of a detector file as for [`export_file_with_axes`], then
/// emit the F32 graph described in [`export_projected`].
pub fn export_projected_file(file: &ModelFile, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    check_projection_precision(opts)?;
    build_export((&load_for_export(file, opts)?).into(), opts, axes, true, None)
}

fn load_for_export(file: &ModelFile, opts: &OnnxOptions) -> Result<Detector> {
    let (mut model, _) = Detector::from_file(file, Purpose::Inference)?;
    if let Some(h) = opts.head {
        model.set_head_mode(h).map_err(|e| Error::Config(format!("ONNX export: {e}")))?;
    }
    model.fuse()?;
    Ok(model)
}

/// Build the ONNX model of a fused v1 `model`, deriving dynamic axes from `opts.dynamic`.
pub fn export(model: &FoloModel, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_with_axes(model, opts, opts.dynamic_axes())
}

// Graph values for one level or the concatenated detector outputs.
struct HeadNames {
    boxes: String,
    classes: String,
    iou: Option<String>,
}

fn onnx_val(name: impl Into<String>, dtype: DataType, shape: Vec<Dim>) -> OnnxValue {
    OnnxValue { name: name.into(), dtype: dtype.name(), shape }
}

/// Build the ONNX model of a fused v1 `model` with independent [`DynamicAxes`].
pub fn export_with_axes(model: &FoloModel, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    build_export(ExportModel::V1(model), opts, axes, false, None)
}

/// Write the common `folo.onnx.*` graph properties (excluding `names` and `strides`).
pub(super) fn add_common_onnx_props(
    m: &mut BTreeMap<String, String>,
    opts: &OnnxOptions,
    axes: DynamicAxes,
    kind: &str,
    outputs: &[OnnxValue],
) {
    let output_names: Vec<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
    for (k, v) in [
        ("folo.onnx.outputs", kind.to_string()),
        ("folo.onnx.output_names", serde_json::json!(output_names).to_string()),
        ("folo.onnx.imgsz", serde_json::json!([opts.height, opts.width]).to_string()),
        ("folo.onnx.batch", if axes.batch { "dynamic".into() } else { opts.batch.to_string() }),
        ("folo.onnx.dynamic", axes.is_any().to_string()),
        ("folo.onnx.dynamic_batch", axes.batch.to_string()),
        ("folo.onnx.dynamic_hw", axes.hw.to_string()),
        ("folo.onnx.opset", OPSET.to_string()),
    ] {
        m.insert(k.into(), v);
    }
}

/// Write the JSON `"names"` class-index map (`{"0":"...", ...}`) into `m`.
pub(super) fn add_class_names(m: &mut BTreeMap<String, String>, classes: &[String]) {
    let names: serde_json::Map<String, serde_json::Value> =
        classes.iter().enumerate().map(|(i, c)| (i.to_string(), c.clone().into())).collect();
    m.insert("names".into(), serde_json::Value::Object(names).to_string());
}

/// Verify that every tensor in `tensors` was emitted into `g` or is explicitly ignored by `unused`.
fn check_mapped(
    g: &Graph,
    tensors: impl IntoIterator<Item = folo_nn::NamedTensor>,
    unused: impl Fn(&str) -> bool,
) -> Result<()> {
    for t in tensors {
        if !g.used.contains(&t.name) && !unused(&t.name) {
            return Err(Error::Unsupported(format!("ONNX export: tensor `{}` is not mapped", t.name)));
        }
    }
    Ok(())
}

/// Describes a graph and its classes in the metadata of its file.
fn add_graph_metadata(
    m: &mut BTreeMap<String, String>,
    opts: &OnnxOptions,
    axes: DynamicAxes,
    kind: &str,
    strides: &[u32],
    classes: &[String],
    outputs: &[OnnxValue],
) {
    add_class_names(m, classes);
    add_common_onnx_props(m, opts, axes, kind, outputs);
    m.insert("folo.onnx.strides".into(), serde_json::json!(strides).to_string());
}

fn build_export(
    model: ExportModel<'_>,
    opts: &OnnxOptions,
    axes: DynamicAxes,
    project_neck: bool,
    task: Option<&dyn task::TaskHead>,
) -> Result<OnnxExport> {
    let (mut meta, head_mode, reg_max, named_tensors) = match model {
        ExportModel::V1(m) => {
            if !m.is_fused() {
                return Err(Error::Unsupported(
                    "ONNX export needs a fused model (Conv+BN folded): call FoloModel::fuse first".into(),
                ));
            }
            (m.metadata()?, m.head_mode(), m.head.reg_max, m.named_tensors())
        }
        ExportModel::V2(m) => {
            if !m.is_fused() {
                return Err(Error::Unsupported(
                    "ONNX export needs a fused model (WS-QARepConv3x3 and Conv+BN folded): call FoloV2Model::fuse first".into(),
                ));
            }
            config_error_if!(
                m.head_mode() == HeadMode::O2o && !m.has_o2o(),
                "ONNX export: {} has no one-to-one head branch",
                m.arch()
            );
            (m.metadata()?, m.head_mode(), m.head.reg_max, m.named_tensors())
        }
    };
    let nc = meta.config.num_classes;
    let strides = &meta.config.strides;
    opts.validate(*strides.iter().max().expect("three strides"))?;
    let elem = if opts.half { DataType::Float16 } else { DataType::Float };
    let mut g = Graph::new(elem);
    let (bdim, hdim, wdim) = axes.input_dims(opts);
    let input = onnx_val(INPUT, elem, vec![bdim.clone(), Dim::Value(meta.config.in_channels), hdim, wdim]);

    let (feats, head) = match model {
        ExportModel::V1(m) => {
            let feats = g.body(m, INPUT, project_neck)?;
            let head = g.head(m, &feats, !opts.decode)?;
            (feats, head)
        }
        ExportModel::V2(m) => {
            let feats = g.body_v2(m, INPUT, project_neck)?;
            let head = g.head_v2(m, &feats, !opts.decode)?;
            (feats, head)
        }
    };
    let extra = task.map(|t| t.nodes(&mut g, &feats, &bdim, axes, opts)).transpose()?;
    let e2e = head_mode == HeadMode::O2o;
    let anchors = (!axes.hw).then(|| crate::decode::make_anchors(opts.height, opts.width, strides, 0.5));
    let a = match &anchors {
        Some(a) => Dim::Value(a.len()),
        None => Dim::Param("anchors".into()),
    };
    let mut outputs = if opts.decode {
        let all = g.decode(&meta.config, reg_max, anchors.as_ref(), &feats, &head, e2e);
        if e2e {
            let k = match &a {
                Dim::Value(a) => Dim::Value(opts.max_det.min(*a)),
                Dim::Param(_) => Dim::Param("max_det".into()),
            };
            g.topk(&all, 4, nc, opts);
            vec![onnx_val("detections", DataType::Float, vec![bdim, k, Dim::Value(6)])]
        } else if let (Some(t), Some(extra)) = (task, &extra) {
            let columns = t.decode(&mut g, &extra.anchors);
            let all = g.concat("decode.all_channels", &[&all, &columns], 1);
            g.transpose(task::DECODED, &all, &[0, 2, 1]);
            vec![onnx_val(task::DECODED, elem, vec![bdim, a, Dim::Value(4 + nc + extra.channels)])]
        } else {
            g.transpose("detections", &all, &[0, 2, 1]);
            vec![onnx_val("detections", elem, vec![bdim, a, Dim::Value(4 + nc)])]
        }
    } else {
        let raw = |name, channels| onnx_val(name, elem, vec![bdim.clone(), Dim::Value(channels), a.clone()]);
        let mut outs = vec![raw(head.boxes, 4 * reg_max), raw(head.classes, nc)];
        if let Some(iou) = head.iou {
            outs.push(raw(iou, 1));
        }
        if let Some(extra) = &extra {
            outs.push(raw(extra.anchors.clone(), extra.channels));
        }
        outs
    };
    outputs.extend(extra.into_iter().flat_map(|e| e.others));

    drop(anchors);
    check_mapped(
        &g,
        named_tensors.into_iter().chain(task.map(|t| t.tensors()).unwrap_or_default()),
        |name| match (e2e, model) {
            (false, _) => name.starts_with("head.o2o."),
            (true, ExportModel::V1(_)) => name.starts_with("head.box.") || name.starts_with("head.cls."),
            (true, ExportModel::V2(_)) => {
                name.starts_with("head.cls.") || name.starts_with("head.fdr.cls_delta.")
            }
        },
    )?;

    let mut m = opts.metadata.clone();
    meta.dtype = if opts.half { folo_nn::io::FloatDType::F16 } else { folo_nn::io::FloatDType::F32 };
    meta.fused = true;
    match task {
        Some(t) => {
            let mut own = t.metadata()?;
            (own.dtype, own.fused) = (meta.dtype, true);
            m.retain(|k, _| k != "folo.classes" && k != "folo.imgsz");
            m.extend(own.to_map());
        }
        None => m.extend(meta.to_map()),
    }
    let kind = match (opts.decode, e2e) {
        (false, _) => "raw",
        (true, false) => "decoded",
        (true, true) => "end2end",
    };
    for k in
        ["folo.onnx.max_det", "folo.onnx.iou_head", "folo.onnx.iou_fusion_alpha", "folo.onnx.project_neck"]
    {
        m.remove(k);
    }
    if project_neck {
        m.insert("folo.onnx.project_neck".into(), "true".into());
    }
    add_graph_metadata(&mut m, opts, axes, kind, strides, &meta.classes, &outputs);
    m.insert("folo.onnx.head".into(), head_mode.as_str().into());
    m.insert("folo.onnx.reg_max".into(), reg_max.to_string());
    if opts.decode && e2e {
        m.insert("folo.onnx.max_det".into(), opts.max_det.to_string());
    }
    match model {
        ExportModel::V1(_) => m.retain(|k, _| !k.starts_with("folo.v2.")),
        ExportModel::V2(model) => v2::add_metadata(&mut m, model, opts.decode),
    }
    g.finish(input, outputs, m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use folo_nn::{Activation, ConvBnAct};

    fn fused(scale: &str, nc: usize, o2o: bool) -> FoloModel {
        let mut cfg = ModelConfig::new(scale, nc).unwrap();
        if o2o {
            cfg.head = "o2o".into();
        }
        let mut m = FoloModel::new(cfg).unwrap();
        m.fuse().unwrap();
        m
    }

    fn initializer_dtypes(model_bytes: &[u8]) -> BTreeMap<String, i64> {
        fn varint(buf: &[u8], pos: &mut usize) -> u64 {
            let (mut val, mut shift) = (0u64, 0);
            loop {
                let b = buf[*pos];
                *pos += 1;
                val |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    return val;
                }
                shift += 7;
            }
        }
        fn for_fields<'a>(buf: &'a [u8], mut f: impl FnMut(u64, u64, &'a [u8], u64)) {
            let mut pos = 0;
            while pos < buf.len() {
                let tag = varint(buf, &mut pos);
                match tag & 7 {
                    0 => f(tag >> 3, 0, &[], varint(buf, &mut pos)),
                    1 => pos += 8,
                    2 => {
                        let len = varint(buf, &mut pos) as usize;
                        f(tag >> 3, 2, &buf[pos..pos + len], 0);
                        pos += len;
                    }
                    5 => pos += 4,
                    w => panic!("unexpected wire type {w}"),
                }
            }
        }
        let mut graph = None;
        for_fields(model_bytes, |n, w, s, _| {
            if (n, w) == (7, 2) {
                graph = Some(s);
            }
        });
        let mut out = BTreeMap::new();
        for_fields(graph.expect("ModelProto graph field"), |n, w, tensor, _| {
            if (n, w) == (5, 2) {
                let (mut dtype, mut name) = (0i64, String::new());
                for_fields(tensor, |tn, tw, ts, tv| match (tn, tw) {
                    (2, 0) => dtype = tv as i64,
                    (8, 2) => name = std::str::from_utf8(ts).unwrap().to_string(),
                    _ => {}
                });
                out.insert(name, dtype);
            }
        });
        out
    }

    #[test]
    fn raw_half_decoded_dynamic_and_error_cases() {
        let unfused = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
        assert!(unfused.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string().contains("fused"));

        let mut m = fused("n", 3, false);
        for (h, w, b) in [(0, 64, 1), (64, 100, 1), (64, 64, 0)] {
            let opts = OnnxOptions { height: h, width: w, batch: b, ..OnnxOptions::new(64) };
            assert!(matches!(m.to_onnx(&opts), Err(Error::Config(_))));
        }
        m.set_classes(["a", "b", "c"].map(Into::into).to_vec()).unwrap();
        let x = m.to_onnx(&OnnxOptions { batch: 2, ..OnnxOptions::new(64) }).unwrap();
        let a = 8 * 8 + 4 * 4 + 2 * 2;
        assert_eq!(x.inputs[0].shape, [2, 3, 64, 64].map(Dim::Value));
        assert_eq!((x.outputs[0].name.as_str(), x.outputs[1].name.as_str()), ("box_raw", "cls_raw"));
        assert_eq!(
            (&x.outputs[0].shape[..], &x.outputs[1].shape[..]),
            (&[2, 64, a].map(Dim::Value)[..], &[2, 3, a].map(Dim::Value)[..])
        );
        for (k, v) in [
            ("names", r#"{"0":"a","1":"b","2":"c"}"#),
            ("folo.classes", r#"["a","b","c"]"#),
            ("folo.onnx.outputs", "raw"),
            ("folo.fused", "true"),
        ] {
            assert_eq!(x.metadata[k], v);
        }
        const KNOWN: &[&str] = &[
            "Conv",
            "Sigmoid",
            "Mul",
            "MaxPool",
            "Resize",
            "Concat",
            "Split",
            "Add",
            "Reshape",
            "Transpose",
            "MatMul",
            "Softmax",
            "Shape",
        ];
        assert!(x.ops.iter().all(|o| KNOWN.contains(&o.as_str())));
        assert_eq!(
            x.ops.iter().filter(|o| *o == "Conv").count(),
            m.named_tensors().iter().filter(|t| t.name.ends_with(".weight")).count()
        );
        assert!(x.initializers >= m.named_tensors().len() && x.bytes.len() > 4 * m.num_parameters());

        let m2 = fused("n", 2, false);
        let (f, h) = (
            m2.to_onnx(&OnnxOptions::new(64)).unwrap(),
            m2.to_onnx(&OnnxOptions { half: true, ..OnnxOptions::new(64) }).unwrap(),
        );
        assert!(h.outputs[0].dtype == "float16" && h.metadata["folo.dtype"] == "F16");
        assert!((0.45..0.6).contains(&(h.bytes.len() as f64 / f.bytes.len() as f64)));

        let m4 = fused("n", 4, false);
        let dec = m4.to_onnx(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }).unwrap();
        assert!(dec.outputs.len() == 1 && dec.outputs[0].name == "detections");
        assert!(dec.outputs[0].shape == [1, 189, 8].map(Dim::Value) && !dec.ops.iter().any(|o| o == "Range"));
        let dyn_x = m4.to_onnx(&OnnxOptions { decode: true, dynamic: true, ..OnnxOptions::new(96) }).unwrap();
        let p = |s: &str| Dim::Param(s.into());
        assert_eq!(dyn_x.inputs[0].shape, [p("batch"), Dim::Value(3), p("height"), p("width")]);
        assert_eq!(dyn_x.outputs[0].shape, [p("batch"), p("anchors"), Dim::Value(8)]);
        assert!(dyn_x.ops.iter().any(|o| o == "Range") && dyn_x.metadata["folo.onnx.batch"] == "dynamic");

        let mut broken = fused("n", 2, false);
        broken.backbone.down2 =
            ConvBnAct::new(16, 32, 3, 2, 1, Activation::Silu, &mut folo_core::rng::Rng::seed(0));
        let err = broken.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string();
        assert!(err.contains("backbone.down2") && err.contains("BatchNorm"));
    }

    #[test]
    fn o2o_and_half_decode_f32_invariants() {
        let mut m = fused("n", 4, true);
        let o2m = fused("n", 4, false).to_onnx(&OnnxOptions::new(96)).unwrap();
        let raw = m.to_onnx(&OnnxOptions::new(96)).unwrap();
        assert_eq!(
            (
                raw.initializers,
                raw.metadata["folo.onnx.head"].as_str(),
                raw.metadata["folo.onnx.outputs"].as_str()
            ),
            (o2m.initializers, "o2o", "raw")
        );
        for (half, max_det, k) in [(false, 300, 189), (true, 300, 189), (false, 20, 20)] {
            let x = m.to_onnx(&OnnxOptions { decode: true, half, max_det, ..OnnxOptions::new(96) }).unwrap();
            assert_eq!((x.outputs[0].name.as_str(), x.outputs[0].dtype), ("detections", "float"));
            assert_eq!(x.outputs[0].shape, [1, k, 6].map(Dim::Value));
            let topk = x.ops.iter().filter(|op| *op == "TopK").count();
            assert_eq!(
                (x.metadata["folo.onnx.outputs"].as_str(), x.metadata["folo.onnx.max_det"].as_str(), topk),
                ("end2end", max_det.to_string().as_str(), 2)
            );
        }
        let d = m.to_onnx(&OnnxOptions { decode: true, dynamic: true, ..OnnxOptions::new(96) }).unwrap();
        assert_eq!(
            d.outputs[0].shape,
            [Dim::Param("batch".into()), Dim::Param("max_det".into()), Dim::Value(6)]
        );
        m.set_head_mode(HeadMode::O2m).unwrap();
        let x = m.to_onnx(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }).unwrap();
        assert_eq!(
            (x.outputs[0].shape[2].clone(), x.metadata["folo.onnx.head"].as_str()),
            (Dim::Value(8), "o2m")
        );
        assert!(OnnxOptions { max_det: 0, ..OnnxOptions::new(96) }.validate(32).is_err());

        let m3 = fused("n", 3, false);
        let static_keys = ["decode.dfl_bins", "decode.anchors", "decode.strides"];
        let dyn_keys =
            ["decode.dfl_bins", "decode.half", "decode.p3.stride", "decode.p4.stride", "decode.p5.stride"];
        for (dynamic, f32_keys) in [(false, &static_keys[..]), (true, &dyn_keys[..])] {
            let opts = OnnxOptions { decode: true, half: true, dynamic, ..OnnxOptions::new(64) };
            let x = m3.to_onnx(&opts).unwrap();
            let dt = initializer_dtypes(&x.bytes);
            assert!(f32_keys.iter().all(|&k| dt.get(k) == Some(&DataType::Float.code())));
            assert_eq!(dt.get("backbone.stem.conv.weight"), Some(&DataType::Float16.code()));
            assert!(x.ops.iter().filter(|op| *op == "Cast").count() >= 2);
        }
    }
}
