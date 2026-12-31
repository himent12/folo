//! Depth models as ONNX graphs.

use folo_nn::Module;

use super::graph::Graph;
use super::proto::{DataType, Dim};
use super::{DynamicAxes, INPUT, OPSET, OnnxExport, OnnxOptions, onnx_val};
use crate::depth::{DEPTH_STRIDE, DepthDecoder, FoloDepthModel};
use crate::model::Detector;
use crate::{Error, Result};

/// The output's name.
const OUTPUT: &str = "depth";

impl Graph {
    /// [`FoloDepthModel::forward_logits`] after the backbone and the neck, for levels from coarse to fine.
    fn depth_logits(&mut self, d: &DepthDecoder, levels: &[&str]) -> Result<String> {
        let mut y = self.conv("depth.entry", &d.entry, levels[0])?;
        for (i, (stage, level)) in d.stages.iter().zip(&levels[1..]).enumerate() {
            let p = format!("depth.stage{i}");
            let up = self.upsample(&format!("{p}.up"), &y);
            let skip = self.conv(&format!("{p}.lateral"), &stage.lateral, level)?;
            let sum = self.add(&format!("{p}.skip"), &up, &skip);
            let fused = self.conv(&format!("{p}.fuse"), &stage.fuse, &sum)?;
            y = self.add(&format!("{p}.sum"), &fused, &sum);
        }
        if d.upsamples_last() {
            y = self.upsample("depth.up", &y);
        }
        let y = self.conv("depth.refine", &d.refine, &y)?;
        self.conv2d("depth.out", &d.out, &y)
    }
}

impl FoloDepthModel {
    /// Exports this fused model as an ONNX graph.
    ///
    /// Its only output is `depth` `[B, 1, H / 4, W / 4]`, what [`FoloDepthModel::forward`] returns: depths between
    /// `min_depth` and `max_depth`. The options for detections (`decode`, `max_det` and `head`) have no effect.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        self.to_onnx_with_axes(opts, opts.dynamic_axes())
    }

    /// [`FoloDepthModel::to_onnx`] with independent [`DynamicAxes`].
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        if !self.is_fused() {
            return Err(Error::Unsupported(
                "ONNX export needs a fused model (Conv+BN folded): call FoloDepthModel::fuse first".into(),
            ));
        }
        opts.validate(self.stride())?;
        let range = self.range();
        config_error_if!(
            opts.half && range.max_depth > f32::from(folo_core::f16::MAX),
            "a max_depth of {} does not fit into F16: export without `half`",
            range.max_depth
        );
        let elem = if opts.half { DataType::Float16 } else { DataType::Float };
        let mut g = Graph::new(elem);
        let ([p3, p4, p5], p2) = match self.detector() {
            Detector::V1(m) => (g.body(m, INPUT, false)?, None),
            Detector::V2(m) => {
                let feats = g.body_v2(m, INPUT, false)?;
                (feats, Some(g.p2.clone().expect("a v2 body has P2")))
            }
        };
        let levels: Vec<&str> = [&p5, &p4, &p3].into_iter().chain(&p2).map(String::as_str).collect();
        let logits = g.depth_logits(self.decoder(), &levels)?;
        // In `F32`, like the forward pass.
        let logits = g.cast_if_half("depth.logits_f32", &logits, DataType::Float);
        let unit = g.op("Sigmoid", "depth.unit", &[&logits]);
        let span = g.f32_init("depth.span", &[], &[range.max_depth - range.min_depth]);
        let min = g.f32_init("depth.min", &[], &[range.min_depth]);
        let scaled = g.mul("depth.scaled", &unit, &span);
        if g.is_half() {
            let depth = g.add("depth.depth_f32", &scaled, &min);
            g.cast(OUTPUT, &depth, elem);
        } else {
            g.add(OUTPUT, &scaled, &min);
        }
        if let Some(t) = self.named_tensors().iter().find(|t| !g.used.contains(&t.name)) {
            return Err(Error::Unsupported(format!("ONNX export: tensor `{}` is not mapped", t.name)));
        }

        let (batch, height, width) = axes.input_dims(opts);
        let side = |pixels: u32, name: &str| {
            if axes.hw { Dim::Param(name.into()) } else { Dim::Value((pixels / DEPTH_STRIDE) as usize) }
        };
        let shape = vec![
            batch.clone(),
            Dim::Value(1),
            side(opts.height, "depth_height"),
            side(opts.width, "depth_width"),
        ];
        let channels = Dim::Value(self.detector().in_channels());
        let input = onnx_val(INPUT, elem, vec![batch, channels, height, width]);

        let mut meta = self.metadata()?;
        meta.dtype = if opts.half { folo_nn::io::FloatDType::F16 } else { folo_nn::io::FloatDType::F32 };
        let mut m = opts.metadata.clone();
        m.retain(|k, _| k != "folo.classes" && k != "folo.imgsz" && !k.starts_with("folo.onnx."));
        m.extend(meta.to_map());
        for (k, v) in [
            ("folo.onnx.outputs", OUTPUT.to_string()),
            ("folo.onnx.output_names", serde_json::json!([OUTPUT]).to_string()),
            ("folo.onnx.imgsz", serde_json::json!([opts.height, opts.width]).to_string()),
            ("folo.onnx.batch", if axes.batch { "dynamic".into() } else { opts.batch.to_string() }),
            ("folo.onnx.dynamic", axes.is_any().to_string()),
            ("folo.onnx.dynamic_batch", axes.batch.to_string()),
            ("folo.onnx.dynamic_hw", axes.hw.to_string()),
            ("folo.onnx.opset", OPSET.to_string()),
            ("folo.onnx.depth_stride", DEPTH_STRIDE.to_string()),
        ] {
            m.insert(k.into(), v);
        }
        g.finish(input, vec![onnx_val(OUTPUT, elem, shape)], m)
    }
}
