//! Semantic segmentation models as ONNX graphs.

use folo_nn::Module;

use super::graph::Graph;
use super::proto::{AttrValue, DataType, Dim};
use super::{DynamicAxes, INPUT, OnnxExport, OnnxOptions, add_graph_metadata, onnx_val};
use crate::error::{Error, Result};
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
        if !self.is_fused() {
            return Err(Error::Unsupported(
                "ONNX export needs a fused model (Conv+BN folded): call FoloSemSegModel::fuse first".into(),
            ));
        }
        opts.validate(*self.detector.strides().iter().max().expect("three strides"))?;
        let elem = if opts.half { DataType::Float16 } else { DataType::Float };
        let mut g = Graph::new(elem);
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
        if let Some(t) = self.named_tensors().iter().find(|t| !g.used.contains(&t.name)) {
            return Err(Error::Unsupported(format!("ONNX export: tensor `{}` is not mapped", t.name)));
        }

        let (batch, height, width) = axes.input_dims(opts);
        let side = |input: &Dim, name: &str| match input {
            Dim::Value(v) => Dim::Value(v / stride as usize),
            Dim::Param(_) if stride > 1 => Dim::Param(name.into()),
            Dim::Param(_) => input.clone(),
        };
        let shape = vec![
            batch.clone(),
            Dim::Value(self.num_classes()),
            side(&height, "logits_height"),
            side(&width, "logits_width"),
        ];
        let outputs = vec![onnx_val(output, elem, shape)];
        let channels = Dim::Value(self.detector.in_channels());
        let input = onnx_val(INPUT, elem, vec![batch, channels, height, width]);

        let mut own = self.metadata()?;
        own.dtype = if opts.half { folo_nn::io::FloatDType::F16 } else { folo_nn::io::FloatDType::F32 };
        let mut metadata = opts.metadata.clone();
        let owned = ["folo.classes", "folo.imgsz", "folo.onnx.", "folo.v2."];
        metadata.retain(|k, _| !owned.iter().any(|o| k.starts_with(o)));
        metadata.extend(own.to_map());
        let kind = if opts.decode { "decoded" } else { "raw" };
        add_graph_metadata(
            &mut metadata,
            opts,
            axes,
            kind,
            &[self.stride()],
            self.detector.classes(),
            &outputs,
        );
        g.finish(input, outputs, metadata)
    }
}
