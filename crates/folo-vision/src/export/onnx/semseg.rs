//! Semantic segmentation models as ONNX graphs.

use folo_nn::io::FileMetadata;

use super::graph::Graph;
use super::obb_classify::{MetaFilter, TaskGraph};
use super::proto::{AttrValue, Dim};
use super::{DynamicAxes, INPUT, OnnxExport, OnnxOptions, onnx_val};
use crate::error::Result;
use crate::model::Detector;
use crate::semseg::FoloSemSegModel;

impl Graph {
    /// Bilinear upsampling as in [`crate::semseg::upsample_bilinear2x`], for any whole factor.
    fn upsample_linear(&mut self, name: &str, x: &str, factor: u32) -> String {
        let f = factor as f32;
        let scales = self.f32_init(&format!("const.f32.linear_scales{factor}"), &[4], &[1.0, 1.0, f, f]);
        let attrs = [
            ("mode", AttrValue::Str("linear".into())),
            ("coordinate_transformation_mode", AttrValue::Str("half_pixel".into())),
        ];
        self.node("Resize", name, &[x, "", &scales], &attrs)
    }
}

impl FoloSemSegModel {
    /// Exports this fused model as an ONNX graph with one output `[B, classes, H, W]`.
    ///
    /// The raw output is `logits`, a quarter (v2) or an eighth (v1) of the input's size. With [`OnnxOptions::decode`]
    /// it is `scores`, the probabilities of the classes for every input pixel.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloSemSegModel::to_onnx`] with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        let max_stride = *self.detector.strides().iter().max().expect("three strides");
        let mut task = TaskGraph::new(
            self,
            self.is_fused(),
            max_stride,
            self.detector.in_channels(),
            opts,
            axes,
            Some("ONNX export needs a fused model (Conv+BN folded): call FoloSemSegModel::fuse first"),
        )?;
        let g = &mut task.g;
        let feats = match &self.detector {
            Detector::V1(m) => g.body(m, INPUT, false)?,
            Detector::V2(m) => g.body_v2(m, INPUT, false)?,
        };
        let levels: Vec<String> = g.p2.take().into_iter().chain(feats).collect();

        let mut y: Option<String> = None;
        for (i, (lateral, x)) in self.decoder.laterals.iter().zip(&levels).enumerate().rev() {
            let side = g.conv(&format!("decoder.lateral{i}"), lateral, x)?;
            y = Some(match y {
                Some(coarse) => {
                    let up = g.upsample_linear(&format!("decoder.up{i}"), &coarse, 2);
                    g.add(&format!("decoder.sum{i}"), &up, &side)
                }
                None => side,
            });
        }
        let y = g.conv("decoder.fuse", &self.decoder.fuse, &y.expect("a decoder has levels"))?;
        let out = g.conv2d_inits("decoder.out", &self.decoder.out)?;
        let mut output = g.conv2d_with_inits("logits", &out, &y);
        let mut stride = self.stride();
        if opts.decode {
            let full = g.upsample_linear("decoder.full", &output, stride);
            output = g.softmax("scores", &full, 1);
            stride = 1;
        }

        let side = |pixels: u32, in_name: &str, out_name: &str| {
            if !axes.hw {
                Dim::Value((pixels / stride) as usize)
            } else if stride > 1 {
                Dim::Param(out_name.into())
            } else {
                Dim::Param(in_name.into())
            }
        };
        let shape = vec![
            task.batch.clone(),
            Dim::Value(self.num_classes()),
            side(opts.height, "height", "logits_height"),
            side(opts.width, "width", "logits_width"),
        ];
        let outputs = vec![onnx_val(output, task.elem, shape)];
        let kind = if opts.decode { "decoded" } else { "raw" };
        let extra = vec![("folo.onnx.strides", serde_json::json!([self.stride()]).to_string())];
        task.finish(
            self,
            || Ok(FileMetadata::Custom(self.metadata()?)),
            MetaFilter::SemSeg,
            Some(self.detector.classes()),
            outputs,
            kind,
            |_| false,
            extra,
        )
    }
}
