//! The extra heads of segmentation and pose models as ONNX graph nodes.

use folo_nn::io::CustomMetadata;
use folo_nn::{Module, NamedTensor};

use super::decode::{ANCHORS, STRIDES};
use super::graph::Graph;
use super::proto::{DataType, Dim};
use super::{DynamicAxes, OnnxExport, OnnxOptions, OnnxValue, build_export, onnx_val};
use crate::Result;
use crate::model::head::LEVELS;
use crate::pose::FoloPoseModel;
use crate::segment::FoloSegmentModel;
use crate::task_head::AnchorBranch;

/// Name of the decoded per-anchor output of a model with an extra head.
pub(super) const DECODED: &str = "det_out";

/// The nodes of an extra head.
pub(super) struct HeadNodes {
    /// Raw outputs `[B, channels, A]` per anchor.
    pub anchors: String,
    pub channels: usize,
    /// Outputs that do not belong to anchors.
    pub others: Vec<OnnxValue>,
}

/// A head that is exported next to the detection head.
pub(super) trait TaskHead {
    /// The model's metadata, which replaces the detector's.
    fn metadata(&self) -> Result<CustomMetadata>;
    /// The head's tensors. The graph must use them all.
    fn tensors(&self) -> Vec<NamedTensor>;
    /// Adds the head's nodes over the neck features.
    fn nodes(
        &self,
        g: &mut Graph,
        feats: &[String; 3],
        batch: &Dim,
        axes: DynamicAxes,
        opts: &OnnxOptions,
    ) -> Result<HeadNodes>;
    /// Turns the raw per-anchor outputs into the columns of the decoded output, after the anchor grid was added.
    fn decode(&self, g: &mut Graph, raw: &str) -> String;
}

fn prefixed(prefix: &str, m: &dyn Module) -> Vec<NamedTensor> {
    let mut tensors = m.named_tensors();
    tensors.iter_mut().for_each(|t| t.name = format!("{prefix}.{}", t.name));
    tensors
}

impl Graph {
    fn anchor_branch(
        &mut self,
        p: &str,
        output: &str,
        b: &AnchorBranch,
        feats: &[String; 3],
    ) -> Result<String> {
        let mut flat = Vec::with_capacity(feats.len());
        for ((level, name), x) in b.levels.iter().zip(LEVELS).zip(feats) {
            let p = format!("{p}.{name}");
            let y = self.conv(&format!("{p}.conv0"), &level.conv0, x)?;
            let y = self.conv(&format!("{p}.conv1"), &level.conv1, &y)?;
            let y = self.conv2d(&format!("{p}.out"), &level.out, &y)?;
            flat.push(self.reshape(&format!("{p}.flat"), &y, &[0, b.outputs() as i64, -1]));
        }
        Ok(self.concat(output, &flat, 2))
    }
}

impl TaskHead for FoloSegmentModel {
    fn metadata(&self) -> Result<CustomMetadata> {
        FoloSegmentModel::metadata(self)
    }

    fn tensors(&self) -> Vec<NamedTensor> {
        [prefixed("proto", &self.proto), prefixed("coef", &self.coef)].concat()
    }

    fn nodes(
        &self,
        g: &mut Graph,
        feats: &[String; 3],
        batch: &Dim,
        axes: DynamicAxes,
        opts: &OnnxOptions,
    ) -> Result<HeadNodes> {
        let y = g.conv("proto.cv1", &self.proto.cv1, &feats[0])?;
        let y = g.upsample("proto.up", &y);
        let y = g.conv("proto.cv2", &self.proto.cv2, &y)?;
        let out = g.conv2d_inits("proto.out", &self.proto.out)?;
        let protos = g.conv2d_with_inits("proto_out", &out, &y);
        let side = |pixels: u32, name: &str| {
            if axes.hw { Dim::Param(name.into()) } else { Dim::Value(pixels as usize / 4) }
        };
        let shape = vec![
            batch.clone(),
            Dim::Value(self.num_protos()),
            side(opts.height, "proto_height"),
            side(opts.width, "proto_width"),
        ];
        Ok(HeadNodes {
            anchors: g.anchor_branch("coef", "coef_raw", &self.coef, feats)?,
            channels: self.num_protos(),
            others: vec![onnx_val(protos, g.elem, shape)],
        })
    }

    fn decode(&self, _: &mut Graph, raw: &str) -> String {
        raw.into()
    }
}

impl TaskHead for FoloPoseModel {
    fn metadata(&self) -> Result<CustomMetadata> {
        FoloPoseModel::metadata(self)
    }

    fn tensors(&self) -> Vec<NamedTensor> {
        prefixed("kpt", &self.kpt)
    }

    fn nodes(
        &self,
        g: &mut Graph,
        feats: &[String; 3],
        _: &Dim,
        _: DynamicAxes,
        _: &OnnxOptions,
    ) -> Result<HeadNodes> {
        Ok(HeadNodes {
            anchors: g.anchor_branch("kpt", "kpt_raw", &self.kpt, feats)?,
            channels: self.kpt.outputs(),
            others: Vec::new(),
        })
    }

    /// [`crate::pose::decode_point`] and the sigmoid of the visibility, in `F32` like the boxes.
    fn decode(&self, g: &mut Graph, raw: &str) -> String {
        let [k, d] = self.layout().kpt_shape.map(|n| n as i64);
        let raw = g.cast_if_half("pose.raw_f32", raw, DataType::Float);
        let points = g.reshape("pose.points", &raw, &[0, k, d, -1]);
        let xy = g.slice_axis("pose.xy_raw", &points, 2, 0, 2);
        let two = g.f32_init("pose.two", &[], &[2.0]);
        let half = g.f32_init("pose.half", &[], &[0.5]);
        let xy = g.mul("pose.xy_scaled", &xy, &two);
        let xy = g.sub("pose.xy_offset", &xy, &half);
        let xy = g.add("pose.xy_cells", &xy, ANCHORS);
        let mut out = g.mul("pose.xy", &xy, STRIDES);
        if d == 3 {
            let v = g.slice_axis("pose.visibility_raw", &points, 2, 2, 3);
            let v = g.op("Sigmoid", "pose.visibility", &[&v]);
            out = g.concat("pose.keypoints", &[&out, &v], 2);
        }
        let out = g.reshape("pose.columns", &out, &[0, k * d, -1]);
        let elem = g.elem;
        g.cast_if_half("pose.columns_f16", &out, elem)
    }
}

impl FoloSegmentModel {
    /// Exports this fused model as an ONNX graph.
    ///
    /// Raw outputs are those of the detector (`box_raw`, `cls_raw`, and `iou_raw` with an IoU head), then `coef_raw`
    /// `[B, M, A]` and `proto_out` `[B, M, H / 4, W / 4]`. With [`OnnxOptions::decode`], they are `det_out`
    /// `[B, A, 4 + classes + M]`, whose columns are the box in input pixels, the class scores and the mask
    /// coefficients, and `proto_out`.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloSegmentModel::to_onnx`] with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        build_export((&self.detector).into(), opts, axes, false, Some(self))
    }
}

impl FoloPoseModel {
    /// Exports this fused model as an ONNX graph.
    ///
    /// Raw outputs are those of the detector (`box_raw`, `cls_raw`, and `iou_raw` with an IoU head), then `kpt_raw`
    /// `[B, K * D, A]`. With [`OnnxOptions::decode`], the only output is `det_out` `[B, A, 4 + classes + K * D]`,
    /// whose columns are the box in input pixels, the class scores, and for each keypoint its position in input
    /// pixels and, when `D` is 3, its visibility in `0..=1`.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloPoseModel::to_onnx`] with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        build_export((&self.detector).into(), opts, axes, false, Some(self))
    }
}
