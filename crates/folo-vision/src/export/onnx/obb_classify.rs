//! ONNX export of the oriented-box and classification models, from the detectors' node emitters.

use std::collections::BTreeMap;
use std::f32::consts::PI;

use folo_nn::io::FileMetadata;
use folo_nn::{Module, NamedTensor};

use super::graph::Graph;
use super::proto::{DataType, Dim};
use super::{
    DynamicAxes, INPUT, OnnxExport, OnnxOptions, OnnxValue, add_class_names, add_common_onnx_props,
    check_mapped, onnx_val,
};
use crate::classify::{ClassifierBackbone, FoloClassifier};
use crate::model::head::LEVELS;
use crate::model::{Detector, HeadMode};
use crate::obb::FoloObbModel;
use crate::{Error, Result};

impl FoloObbModel {
    /// The ONNX graph of this fused model (opset 17, input `images: [B, 3, H, W]` in `0..1`).
    ///
    /// - Raw outputs: `box_raw [B, 4·reg_max, A]`, `cls_raw [B, nc, A]` and `angle_raw [B, 1, A]`.
    /// - With [`OnnxOptions::decode`]: `detections [B, A, 5 + nc]`, each row `cx, cy, w, h, angle` in pixels and radians
    ///   (in `[-π/4, 3π/4]`) and then the class scores, for rotated NMS outside the graph. A one-to-one head needs no
    ///   NMS and gives `[B, K, 7]`: box, score and class of the `K` best.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloObbModel::to_onnx`] with independent dynamic axes.
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        let cfg = self.config()?;
        let max_stride = *cfg.strides.iter().max().expect("three strides");
        let mut task = TaskGraph::new(self, self.is_fused(), max_stride, cfg.in_channels, opts, axes, None)?;
        let (b, elem) = (task.take_batch(), task.elem);
        let (g, mode) = (&mut task.g, self.head_mode());
        let (feats, head) = match &self.detector {
            Detector::V1(m) => {
                let feats = g.body(m, INPUT, false)?;
                let head = g.head(m, &feats, !opts.decode)?;
                (feats, head)
            }
            Detector::V2(m) => {
                let feats = g.body_v2(m, INPUT, false)?;
                let head = g.head_v2(m, &feats, !opts.decode)?;
                (feats, head)
            }
        };
        let own = mode == HeadMode::O2o && self.o2o_angle.is_some();
        let root = if own { "o2o_angle" } else { "angle" };
        let mut angles = Vec::with_capacity(3);
        for ((l, name), x) in self.angle_head(mode).levels.iter().zip(LEVELS).zip(&feats) {
            let p = format!("{root}.{name}");
            let y = g.conv(&format!("{p}.conv0"), &l.conv0, x)?;
            let y = g.conv(&format!("{p}.conv1"), &l.conv1, &y)?;
            let y = g.conv2d(&format!("{p}.out"), &l.out, &y)?;
            angles.push(g.reshape(&format!("{p}.flat"), &y, &[0, 1, -1]));
        }
        let angle = g.concat(if opts.decode { "head.angle_raw" } else { "angle_raw" }, &angles, 2);

        let (reg_max, nc, e2e) = (self.detector.reg_max(), self.num_classes(), mode == HeadMode::O2o);
        let anchors =
            (!axes.hw).then(|| crate::decode::make_anchors(opts.height, opts.width, &cfg.strides, 0.5));
        let a = anchors.as_ref().map_or(Dim::Param("anchors".into()), |a| Dim::Value(a.len()));
        let outputs = if opts.decode {
            let dist = g.distances(reg_max, &head.boxes);
            let (points, strides) = g.anchors(&cfg.strides, anchors.as_ref(), &feats);
            let boxes = g.rotated_boxes(&dist, &angle, &points, &strides);
            let logits = g.cast_if_half("decode.cls_f32", &head.classes, DataType::Float);
            let scores = g.op("Sigmoid", "decode.scores", &[&logits]);
            let all = g.concat("decode.channels", &[&boxes, &scores], 1);
            let shape = if e2e {
                g.topk(&all, 5, nc, opts);
                let k = match &a {
                    Dim::Value(a) => Dim::Value(opts.max_det.min(*a)),
                    Dim::Param(_) => Dim::Param("max_det".into()),
                };
                vec![b, k, Dim::Value(7)]
            } else {
                g.transpose("detections", &all, &[0, 2, 1]);
                vec![b, a, Dim::Value(5 + nc)]
            };
            vec![onnx_val("detections", DataType::Float, shape)]
        } else {
            let raw =
                |name: &str, channels| onnx_val(name, elem, vec![b.clone(), Dim::Value(channels), a.clone()]);
            vec![raw("box_raw", 4 * reg_max), raw("cls_raw", nc), raw("angle_raw", 1)]
        };

        let v2 = self.detector.is_v2();
        let unused = |name: &str| match (e2e, v2) {
            (false, _) => name.starts_with("head.o2o.") || name.starts_with("o2o_angle."),
            (true, false) => ["head.box.", "head.cls.", "angle."].iter().any(|p| name.starts_with(p)),
            (true, true) => name.starts_with("head.cls."),
        };
        let mut extra = vec![
            ("folo.onnx.head", mode.as_str().to_string()),
            ("folo.onnx.strides", serde_json::json!(cfg.strides).to_string()),
            ("folo.onnx.reg_max", reg_max.to_string()),
        ];
        if opts.decode && e2e {
            extra.push(("folo.onnx.max_det", opts.max_det.to_string()));
        }
        let kind = match (opts.decode, e2e) {
            (false, _) => "raw",
            (true, false) => "decoded",
            (true, true) => "end2end",
        };
        task.finish(
            self,
            || Ok(self.metadata()?),
            MetaFilter::KeepAll,
            Some(self.classes()),
            outputs,
            kind,
            unused,
            extra,
        )
    }
}

impl FoloClassifier {
    /// The ONNX graph of this fused model (opset 17): `images: [B, 3, H, W]` in `0..1` to `logits: [B, nc]`. With
    /// [`OnnxOptions::decode`] the output is `probs: [B, nc]`, their softmax.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloClassifier::to_onnx`] with independent dynamic axes.
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        let cfg = self.config();
        let max_stride = *cfg.strides.iter().max().expect("three strides");
        let mut task = TaskGraph::new(self, self.is_fused(), max_stride, cfg.in_channels, opts, axes, None)?;
        let g = &mut task.g;
        let p5 = match &self.backbone {
            ClassifierBackbone::V1(b) => {
                let [_, _, p5] = g.backbone(b, INPUT)?;
                p5
            }
            ClassifierBackbone::V2(b) => {
                let ([_, _, _, p5], _) = g.backbone_v2(b, INPUT, false)?;
                p5
            }
        };
        let y = g.conv("head.conv", &self.head.conv, &p5)?;
        let y = g.reduce_mean("head.pool", &y, &[2, 3], false);
        let y = g.linear_f32("head", ["linear", "linear_f16", "linear_f32"], &self.head.linear, &y)?;
        let (name, kind) = if opts.decode { ("probs", "decoded") } else { ("logits", "raw") };
        if opts.decode {
            g.node("Softmax", name, &[&y], &[("axis", super::proto::AttrValue::Int(1))]);
        } else {
            g.op("Identity", name, &[&y]);
        }
        let shape = vec![task.take_batch(), Dim::Value(self.num_classes())];
        let outputs = vec![onnx_val(name, DataType::Float, shape)];
        task.finish(
            self,
            || Ok(self.metadata()?),
            MetaFilter::KeepAll,
            Some(self.classes()),
            outputs,
            kind,
            |_| false,
            Vec::new(),
        )
    }
}

impl Graph {
    /// `[B, 5, A]`: `cx, cy, w, h` in pixels and the angle, from side distances and anchors in grid units.
    fn rotated_boxes(&mut self, dist: &str, angle: &str, points: &str, strides: &str) -> String {
        let [lt, rb] = self.split_n("decode.ltrb", dist, &[2, 2], 1);
        let angle = self.cast_if_half("decode.angle_f32", angle, DataType::Float);
        let turn = self.op("Sigmoid", "decode.turn", &[&angle]);
        let quarter = self.f32_init("decode.quarter", &[], &[0.25]);
        let pi = self.f32_init("decode.pi", &[], &[PI]);
        let turn = self.sub("decode.turn_offset", &turn, &quarter);
        let theta = self.mul("decode.theta", &turn, &pi);
        let (cos, sin) = (self.op("Cos", "decode.cos", &[&theta]), self.op("Sin", "decode.sin", &[&theta]));

        let half = self.f32_init("decode.one_half", &[], &[0.5]);
        let diff = self.sub("decode.offset2", &rb, &lt);
        let offset = self.mul("decode.offset", &diff, &half);
        let [x, y] = self.split_n("decode.offset_xy", &offset, &[1, 1], 1);
        let (xc, ys) = (self.mul("decode.x_cos", &x, &cos), self.mul("decode.y_sin", &y, &sin));
        let (xs, yc) = (self.mul("decode.x_sin", &x, &sin), self.mul("decode.y_cos", &y, &cos));
        let (dx, dy) = (self.sub("decode.dx", &xc, &ys), self.add("decode.dy", &xs, &yc));
        let turned = self.concat("decode.turned", &[&dx, &dy], 1);
        let center = self.add("decode.center_cells", points, &turned);
        let center = self.mul("decode.center", &center, strides);
        let size = self.add("decode.size_cells", &lt, &rb);
        let size = self.mul("decode.size", &size, strides);
        self.concat("decode.boxes", &[&center, &size, &theta], 1)
    }
}

/// Which caller-supplied `opts.metadata` keys a task ONNX exporter strips before merging model metadata.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MetaFilter {
    /// Keep all caller metadata keys (OBB and classifier exporters).
    KeepAll,
    /// Strip `folo.classes`, `folo.imgsz`, and `folo.onnx.*` (depth exporter).
    Depth,
    /// Strip `folo.classes*`, `folo.imgsz*`, `folo.onnx.*`, and `folo.v2.*` (semseg exporter).
    SemSeg,
}

/// A graph being built for a task model, with what every export writes around it.
pub(super) struct TaskGraph<'a> {
    /// Underlying ONNX graph builder.
    pub(super) g: Graph,
    opts: &'a OnnxOptions,
    axes: DynamicAxes,
    input: OnnxValue,
    /// Cached model tensors when `new` already enumerated them for BN validation.
    tensors: Option<Vec<NamedTensor>>,
    /// Batch dimension of the graph input, moved out once via [`Self::take_batch`] to avoid an extra clone.
    batch: Option<Dim>,
    /// Element dtype (`Float` or `Float16`) of the graph tensors.
    pub(super) elem: DataType,
}

impl<'a> TaskGraph<'a> {
    /// Validate fusion and ONNX options and initialize the input value and graph builder.
    ///
    /// When `unfused_err` is `None`, also verifies no `.bn.` tensors remain and caches the tensor list for
    /// [`Self::finish`]; when `Some(msg)`, checks `fused` only and returns `msg` if unfused.
    pub(super) fn new(
        model: &dyn Module,
        fused: bool,
        max_stride: u32,
        in_channels: usize,
        opts: &'a OnnxOptions,
        axes: DynamicAxes,
        unfused_err: Option<&str>,
    ) -> Result<Self> {
        let tensors = match unfused_err {
            Some(msg) => {
                if !fused {
                    return Err(Error::Unsupported(msg.into()));
                }
                None
            }
            None => {
                let ts = if fused { Some(model.named_tensors()) } else { None };
                if ts.as_ref().is_none_or(|ts| ts.iter().any(|t| t.name.contains(".bn."))) {
                    return Err(Error::Unsupported(
                        "ONNX export needs a fused model: call fuse first".into(),
                    ));
                }
                ts
            }
        };
        opts.validate(max_stride)?;
        let elem = if opts.half { DataType::Float16 } else { DataType::Float };
        let (batch, h, w) = axes.input_dims(opts);
        let input = onnx_val(INPUT, elem, vec![batch.clone(), Dim::Value(in_channels), h, w]);
        Ok(TaskGraph { g: Graph::new(elem), opts, axes, input, tensors, batch: Some(batch), elem })
    }

    /// Move out the batch dimension once for output shapes without cloning a dynamic `Dim::Param` a second time.
    pub(super) fn take_batch(&mut self) -> Dim {
        self.batch.take().expect("TaskGraph::take_batch called once")
    }

    /// Checks that every tensor of the model is in the graph or `unused`, then builds and merges metadata.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        self,
        model: &dyn Module,
        meta: impl FnOnce() -> Result<FileMetadata>,
        filter: MetaFilter,
        classes: Option<&[String]>,
        outputs: Vec<OnnxValue>,
        kind: &str,
        unused: impl Fn(&str) -> bool,
        extra: Vec<(&str, String)>,
    ) -> Result<OnnxExport> {
        let (opts, axes) = (self.opts, self.axes);
        let tensors = self.tensors.unwrap_or_else(|| model.named_tensors());
        check_mapped(&self.g, tensors, unused)?;
        let mut meta = meta()?;
        let mut m: BTreeMap<String, String> = opts.metadata.clone();
        match filter {
            MetaFilter::KeepAll => {}
            MetaFilter::Depth => {
                m.retain(|k, _| k != "folo.classes" && k != "folo.imgsz" && !k.starts_with("folo.onnx."));
            }
            MetaFilter::SemSeg => {
                let owned = ["folo.classes", "folo.imgsz", "folo.onnx.", "folo.v2."];
                m.retain(|k, _| !owned.iter().any(|o| k.starts_with(o)));
            }
        }
        if filter != MetaFilter::KeepAll
            && let FileMetadata::Custom(c) = &mut meta
        {
            c.dtype = if opts.half { folo_nn::io::FloatDType::F16 } else { folo_nn::io::FloatDType::F32 };
        }
        m.extend(meta.to_map());
        if let Some(classes) = classes {
            add_class_names(&mut m, classes);
        }
        if filter == MetaFilter::KeepAll {
            m.insert("folo.dtype".into(), if opts.half { "F16" } else { "F32" }.into());
        }
        add_common_onnx_props(&mut m, opts, axes, kind, &outputs);
        m.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
        self.g.finish(self.input, outputs, m)
    }
}
