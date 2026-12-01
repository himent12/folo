//! ONNX export (opset 17, IR version 8) of a fused [`FoloModel`] or [`crate::model::v2::FoloV2Model`].

pub mod proto;

mod blocks;
mod decode;
mod graph;
mod v2;

use std::collections::BTreeMap;
use std::path::Path;

use folo_nn::io::{Metadata, ModelFile, Purpose};
use folo_nn::{Module, NamedTensor};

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
            if v == 0 || !v.is_multiple_of(stride) {
                return Err(Error::Config(format!(
                    "ONNX export: {what} {v} must be a positive multiple of {stride}"
                )));
            }
        }
        if self.batch == 0 {
            return Err(Error::Config("ONNX export: batch must be at least 1".into()));
        }
        if self.max_det == 0 {
            return Err(Error::Config("ONNX export: max_det must be at least 1".into()));
        }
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
        if let Err(e) = write_closed(f, &self.bytes).and_then(|()| folo_nn::io::rename_over(&tmp, path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error::io(path, e));
        }
        Ok(())
    }
}

fn write_closed(mut f: std::fs::File, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    f.write_all(bytes)?;
    f.sync_all()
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
    match model {
        Detector::V1(m) => export_with_axes(m, opts, axes),
        Detector::V2(m) => export_v2_with_axes(m, opts, axes),
    }
}

/// Load a `.folo` file for inference on CPU, fuse it, and export to ONNX.
pub fn export_file(file: &ModelFile, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_file_with_axes(file, opts, opts.dynamic_axes())
}

/// [`export_file`] with independent [`DynamicAxes`].
pub fn export_file_with_axes(file: &ModelFile, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    let (mut model, _) = Detector::from_file(file, Purpose::Inference)?;
    if let Some(h) = opts.head {
        model.set_head_mode(h).map_err(|e| Error::Config(format!("ONNX export: {e}")))?;
    }
    model.fuse()?;
    export_detector_with_axes(&model, opts, axes)
}

/// Build the ONNX model of a fused v1 `model`, deriving dynamic axes from `opts.dynamic`.
pub fn export(model: &FoloModel, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_with_axes(model, opts, opts.dynamic_axes())
}

/// Build the ONNX model of a fused v1 `model` with independent [`DynamicAxes`].
pub fn export_with_axes(model: &FoloModel, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    if !model.is_fused() {
        return Err(Error::Unsupported(
            "ONNX export needs a fused model (Conv+BN folded): call FoloModel::fuse first".into(),
        ));
    }
    let e2e = model.head_mode() == HeadMode::O2o;
    build_export(
        opts,
        axes,
        model.config().in_channels,
        model.strides(),
        model.head.reg_max,
        model.num_classes(),
        model.head_mode(),
        || model.anchors(opts.height as usize, opts.width as usize).len(),
        model.metadata()?,
        model.classes(),
        &model.named_tensors(),
        |n| {
            if e2e {
                n.starts_with("head.box.") || n.starts_with("head.cls.")
            } else {
                n.starts_with("head.o2o.")
            }
        },
        |g| {
            let feats = g.body(model, INPUT)?;
            let (box_raw, cls_raw) = g.head(model, &feats, !opts.decode)?;
            Ok((feats, box_raw, cls_raw, None))
        },
        |m| {
            m.retain(|k, _| !k.starts_with("folo.v2."));
        },
    )
}

/// Shared v1/v2 ONNX graph assembly, decode/e2e wiring, tensor coverage verification, and metadata encoding.
#[allow(clippy::too_many_arguments)]
fn build_export(
    opts: &OnnxOptions,
    axes: DynamicAxes,
    in_channels: usize,
    strides: [u32; 3],
    reg_max: usize,
    nc: usize,
    head_mode: HeadMode,
    static_anchors: impl FnOnce() -> usize,
    mut model_meta: Metadata,
    classes: &[String],
    named_tensors: &[NamedTensor],
    is_dropped: impl Fn(&str) -> bool,
    emit_body_head: impl FnOnce(&mut Graph) -> Result<([String; 3], String, String, Option<String>)>,
    customize_meta: impl FnOnce(&mut BTreeMap<String, String>),
) -> Result<OnnxExport> {
    let stride = *strides.iter().max().expect("three strides");
    opts.validate(stride)?;

    let elem = if opts.half { DataType::Float16 } else { DataType::Float };
    let mut g = Graph::new(elem);
    let (bdim, hdim, wdim) = axes.input_dims(opts);
    let input = OnnxValue {
        name: INPUT.into(),
        dtype: elem.name(),
        shape: vec![bdim.clone(), Dim::Value(in_channels), hdim, wdim],
    };

    let (feats, box_raw, cls_raw, iou_raw) = emit_body_head(&mut g)?;
    let e2e = head_mode == HeadMode::O2o;
    let a = if axes.hw { Dim::Param("anchors".into()) } else { Dim::Value(static_anchors()) };
    let outputs = if opts.decode && e2e {
        let k = match &a {
            Dim::Value(a) => Dim::Value(opts.max_det.min(*a)),
            Dim::Param(_) => Dim::Param("max_det".into()),
        };
        let all =
            g.decode(&strides, reg_max, opts, axes, &feats, &box_raw, &cls_raw, iou_raw.as_deref(), true)?;
        g.topk(&all, nc, opts, true);
        vec![OnnxValue {
            name: "detections".into(),
            dtype: DataType::Float.name(),
            shape: vec![bdim, k, Dim::Value(6)],
        }]
    } else if opts.decode {
        let all =
            g.decode(&strides, reg_max, opts, axes, &feats, &box_raw, &cls_raw, iou_raw.as_deref(), false)?;
        g.transpose("detections", &all, &[0, 2, 1]);
        vec![OnnxValue {
            name: "detections".into(),
            dtype: elem.name(),
            shape: vec![bdim, a, Dim::Value(4 + nc)],
        }]
    } else {
        let mut outs = vec![
            OnnxValue {
                name: box_raw,
                dtype: elem.name(),
                shape: vec![bdim.clone(), Dim::Value(4 * reg_max), a.clone()],
            },
            OnnxValue {
                name: cls_raw,
                dtype: elem.name(),
                shape: vec![bdim.clone(), Dim::Value(nc), a.clone()],
            },
        ];
        if let Some(iou_name) = iou_raw {
            outs.push(OnnxValue { name: iou_name, dtype: elem.name(), shape: vec![bdim, Dim::Value(1), a] });
        }
        outs
    };

    for t in named_tensors {
        if !g.used.contains(&t.name) && !is_dropped(&t.name) {
            return Err(Error::Unsupported(format!("ONNX export: tensor `{}` is not mapped", t.name)));
        }
    }

    let mut m = opts.metadata.clone();
    model_meta.dtype = if opts.half { folo_nn::io::FloatDType::F16 } else { folo_nn::io::FloatDType::F32 };
    model_meta.fused = true;
    m.extend(model_meta.to_map());
    let names: serde_json::Map<String, serde_json::Value> =
        classes.iter().enumerate().map(|(i, c)| (i.to_string(), c.clone().into())).collect();
    m.insert("names".into(), serde_json::Value::Object(names).to_string());
    let kind = match (opts.decode, e2e) {
        (false, _) => "raw",
        (true, false) => "decoded",
        (true, true) => "end2end",
    };
    for k in ["folo.onnx.max_det", "folo.onnx.iou_head", "folo.onnx.iou_fusion_alpha"] {
        m.remove(k);
    }
    for (k, v) in [
        ("folo.onnx.outputs", kind.to_string()),
        ("folo.onnx.head", head_mode.as_str().into()),
        (
            "folo.onnx.output_names",
            serde_json::Value::from(outputs.iter().map(|o| o.name.clone()).collect::<Vec<_>>()).to_string(),
        ),
        ("folo.onnx.imgsz", serde_json::json!([opts.height, opts.width]).to_string()),
        ("folo.onnx.batch", if axes.batch { "dynamic".into() } else { opts.batch.to_string() }),
        ("folo.onnx.dynamic", axes.is_any().to_string()),
        ("folo.onnx.dynamic_batch", axes.batch.to_string()),
        ("folo.onnx.dynamic_hw", axes.hw.to_string()),
        ("folo.onnx.opset", OPSET.to_string()),
        ("folo.onnx.strides", serde_json::json!(strides).to_string()),
        ("folo.onnx.reg_max", reg_max.to_string()),
    ] {
        m.insert(k.into(), v);
    }
    if opts.decode && e2e {
        m.insert("folo.onnx.max_det".into(), opts.max_det.to_string());
    }
    customize_meta(&mut m);

    let ops = g.nodes.iter().map(|n| n.op.to_string()).collect();
    let initializers = g.inits.len();
    let bytes = g.finish(&input, &outputs, &m);
    Ok(OnnxExport { bytes, inputs: vec![input], outputs, ops, initializers, metadata: m })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use folo_nn::{Activation, ConvBnAct};

    fn fused(scale: &str, nc: usize) -> FoloModel {
        let mut m = FoloModel::new(ModelConfig::new(scale, nc).unwrap()).unwrap();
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
                let (num, wire) = (tag >> 3, tag & 7);
                match wire {
                    0 => f(num, wire, &[], varint(buf, &mut pos)),
                    1 => pos += 8,
                    2 => {
                        let len = varint(buf, &mut pos) as usize;
                        f(num, wire, &buf[pos..pos + len], 0);
                        pos += len;
                    }
                    5 => pos += 4,
                    _ => panic!("unexpected wire type {wire}"),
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

        let mut m = fused("n", 3);
        for (h, w, b) in [(0, 64, 1), (64, 100, 1), (64, 64, 0)] {
            assert!(matches!(
                m.to_onnx(&OnnxOptions { height: h, width: w, batch: b, ..OnnxOptions::new(64) }),
                Err(Error::Config(_))
            ));
        }
        m.set_classes(vec!["a".into(), "b".into(), "c".into()]).unwrap();
        let x = m.to_onnx(&OnnxOptions { batch: 2, ..OnnxOptions::new(64) }).unwrap();
        let a = 8 * 8 + 4 * 4 + 2 * 2;
        assert_eq!(x.inputs[0].shape, [2, 3, 64, 64].map(Dim::Value));
        assert_eq!((x.outputs[0].name.as_str(), x.outputs[1].name.as_str()), ("box_raw", "cls_raw"));
        assert_eq!(
            (&x.outputs[0].shape, &x.outputs[1].shape),
            (&[2, 64, a].map(Dim::Value).to_vec(), &[2, 3, a].map(Dim::Value).to_vec())
        );
        assert_eq!(x.metadata["names"], r#"{"0":"a","1":"b","2":"c"}"#);
        assert_eq!(
            (
                x.metadata["folo.classes"].as_str(),
                x.metadata["folo.onnx.outputs"].as_str(),
                x.metadata["folo.fused"].as_str()
            ),
            (r#"["a","b","c"]"#, "raw", "true")
        );
        let known = [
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
        assert!(x.ops.iter().all(|o| known.contains(&o.as_str())));
        assert_eq!(
            x.ops.iter().filter(|o| *o == "Conv").count(),
            m.named_tensors().iter().filter(|t| t.name.ends_with(".weight")).count()
        );
        assert!(x.initializers >= m.named_tensors().len() && x.bytes.len() > 4 * m.num_parameters());

        let m2 = fused("n", 2);
        let (f, h) = (
            m2.to_onnx(&OnnxOptions::new(64)).unwrap(),
            m2.to_onnx(&OnnxOptions { half: true, ..OnnxOptions::new(64) }).unwrap(),
        );
        assert!(h.outputs[0].dtype == "float16" && h.metadata["folo.dtype"] == "F16");
        assert!((0.45..0.6).contains(&(h.bytes.len() as f64 / f.bytes.len() as f64)));

        let m4 = fused("n", 4);
        let dec = m4.to_onnx(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }).unwrap();
        assert!(
            dec.outputs.len() == 1
                && dec.outputs[0].name == "detections"
                && dec.outputs[0].shape == [1, 189, 8].map(Dim::Value)
                && !dec.ops.contains(&"Range".to_string())
        );
        let dyn_x = m4.to_onnx(&OnnxOptions { decode: true, dynamic: true, ..OnnxOptions::new(96) }).unwrap();
        let p = |s: &str| Dim::Param(s.into());
        assert_eq!(dyn_x.inputs[0].shape, [p("batch"), Dim::Value(3), p("height"), p("width")]);
        assert_eq!(dyn_x.outputs[0].shape, [p("batch"), p("anchors"), Dim::Value(8)]);
        assert!(dyn_x.ops.contains(&"Range".to_string()) && dyn_x.metadata["folo.onnx.batch"] == "dynamic");

        let mut broken = fused("n", 2);
        broken.backbone.down2 =
            ConvBnAct::new(16, 32, 3, 2, 1, Activation::Silu, &mut folo_core::rng::Rng::seed(0));
        let err = broken.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string();
        assert!(err.contains("backbone.down2") && err.contains("BatchNorm"));
    }

    #[test]
    fn o2o_and_half_decode_f32_invariants() {
        let mut cfg = ModelConfig::new("n", 4).unwrap();
        cfg.head = "o2o".into();
        let mut m = FoloModel::new(cfg).unwrap();
        m.fuse().unwrap();
        let (o2m, raw) = (
            fused("n", 4).to_onnx(&OnnxOptions::new(96)).unwrap(),
            m.to_onnx(&OnnxOptions::new(96)).unwrap(),
        );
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
            assert_eq!(
                (x.outputs[0].name.as_str(), x.outputs[0].dtype, &x.outputs[0].shape),
                ("detections", "float", &[1, k, 6].map(Dim::Value).to_vec())
            );
            assert_eq!(
                (
                    x.metadata["folo.onnx.outputs"].as_str(),
                    x.metadata["folo.onnx.max_det"].as_str(),
                    x.ops.iter().filter(|op| *op == "TopK").count()
                ),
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

        let m3 = fused("n", 3);
        let sf16 = m3.to_onnx(&OnnxOptions { decode: true, half: true, ..OnnxOptions::new(64) }).unwrap();
        let dt = initializer_dtypes(&sf16.bytes);
        assert_eq!(
            (dt.get("decode.dfl_bins"), dt.get("decode.anchors"), dt.get("decode.strides")),
            (Some(&DataType::Float.code()), Some(&DataType::Float.code()), Some(&DataType::Float.code()))
        );
        assert!(
            dt.get("backbone.stem.conv.weight") == Some(&DataType::Float16.code())
                && sf16.ops.iter().filter(|op| *op == "Cast").count() >= 2
        );
        let df16 = m3
            .to_onnx(&OnnxOptions { decode: true, half: true, dynamic: true, ..OnnxOptions::new(64) })
            .unwrap();
        let dtd = initializer_dtypes(&df16.bytes);
        assert_eq!(
            (dtd.get("decode.dfl_bins"), dtd.get("decode.half")),
            (Some(&DataType::Float.code()), Some(&DataType::Float.code()))
        );
        for lvl in ["p3", "p4", "p5"] {
            assert_eq!(dtd.get(&format!("decode.{lvl}.stride")), Some(&DataType::Float.code()));
        }
    }
}
