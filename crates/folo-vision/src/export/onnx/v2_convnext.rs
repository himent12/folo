//! ONNX opset-17 emission of [`ConvNeXtBackbone`] and the backbone part of a FOLO v2 graph.

use folo_nn::LayerNorm;

use super::graph::Graph;
use super::proto::DataType;
use crate::model::v2::{ConvNeXtBackbone, ConvNeXtBlock, V2Backbone};
use crate::{Error, Result};

const TO_NHWC: [i64; 4] = [0, 2, 3, 1];
const TO_NCHW: [i64; 4] = [0, 3, 1, 2];

/// The names of the P2, P3, P4 and P5 features, and of the scene vector `[B, c_p5 / 2]` in `F32` when it was asked for.
pub(super) type BackboneNames = ([String; 4], Option<String>);

impl Graph {
    /// The backbone. `scene` asks for the scene vector that the FullPAD gates read.
    pub(super) fn backbone_v2(&mut self, b: &V2Backbone, x: &str, scene: bool) -> Result<BackboneNames> {
        match b {
            V2Backbone::Cnn(b) => self.cnn_backbone(b, x, scene),
            V2Backbone::ConvNeXt(b) => self.convnext_backbone(b, x, scene),
            V2Backbone::Vit(_) => {
                Err(Error::Unsupported("ONNX export is not yet supported for FOLO v2 ViT backbones".into()))
            }
        }
    }

    /// LayerNorm of the NHWC map `x` (`F32`), then back to an NCHW map in the graph's dtype.
    fn normed_nchw(&mut self, p: &str, norm: &LayerNorm, x: &str) -> Result<String> {
        let y = self.layer_norm_f32(p, norm, x)?;
        let y = self.cast_if_half(&format!("{p}.half"), &y, DataType::Float16);
        Ok(self.transpose(&format!("{p}.nchw"), &y, &TO_NCHW))
    }

    /// The NCHW map `x` as an `F32` NHWC map.
    fn nhwc_f32(&mut self, p: &str, x: &str) -> String {
        let y = self.transpose(&format!("{p}.nhwc"), x, &TO_NHWC);
        self.cast_if_half(&format!("{p}.f32"), &y, DataType::Float)
    }

    /// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`: the GELU that the FOLO kernels compute. Opset 17 has no `Gelu`.
    fn gelu_f32(&mut self, p: &str, x: &str) -> String {
        let k = |g: &mut Graph, name: &str, v: f32| g.f32_init(&format!("{p}.{name}"), &[], &[v]);
        let (one, half) = (k(self, "one", 1.0), k(self, "half", 0.5));
        let (c1, c2) = (k(self, "c1", (2.0 / std::f64::consts::PI).sqrt() as f32), k(self, "c2", 0.044_715));
        let sq = self.mul(&format!("{p}.sq"), x, x);
        let cubic = self.mul(&format!("{p}.cubic"), &sq, &c2);
        let poly = self.add(&format!("{p}.poly"), &cubic, &one);
        let arg = self.mul(&format!("{p}.arg"), x, &poly);
        let arg = self.mul(&format!("{p}.arg_scaled"), &arg, &c1);
        let th = self.op("Tanh", &format!("{p}.tanh"), &[&arg]);
        let gate = self.add(&format!("{p}.gate"), &th, &one);
        let y = self.mul(&format!("{p}.gated"), x, &gate);
        self.mul(p, &y, &half)
    }

    /// One block on an `F32` NHWC map.
    fn convnext_block(&mut self, p: &str, blk: &ConvNeXtBlock, x: &str) -> Result<String> {
        let half = self.cast_if_half(&format!("{p}.half"), x, DataType::Float16);
        let nchw = self.transpose(&format!("{p}.nchw"), &half, &TO_NCHW);
        let y = self.conv2d(&format!("{p}.dwconv"), &blk.dwconv, &nchw)?;
        let y = self.nhwc_f32(&format!("{p}.dwconv"), &y);
        let y = self.layer_norm_f32(&format!("{p}.norm"), &blk.norm, &y)?;
        let y = self.linear_f32(p, ["pwconv1", "pwconv1_in", "pwconv1_f32"], &blk.pwconv1, &y)?;
        let y = self.gelu_f32(&format!("{p}.gelu"), &y);
        let y = self.linear_f32(p, ["pwconv2", "pwconv2_in", "pwconv2_f32"], &blk.pwconv2, &y)?;
        // `[C]` broadcasts over the last axis of the NHWC map.
        let gamma = self.weight(&format!("{p}.gamma"), &blk.gamma)?;
        let gamma = self.cast_if_half(&format!("{p}.gamma_f32"), &gamma, DataType::Float);
        let y = self.mul(&format!("{p}.scaled"), &y, &gamma);
        Ok(self.add(&format!("{p}.out"), x, &y))
    }

    fn convnext_backbone(&mut self, b: &ConvNeXtBackbone, x: &str, scene: bool) -> Result<BackboneNames> {
        let stem = "backbone.cnx_stem";
        let y = self.conv2d(&format!("{stem}.conv"), &b.stem.conv, x)?;
        let y = self.nhwc_f32(stem, &y);
        let mut y = self.layer_norm_f32(&format!("{stem}.norm"), &b.stem.norm, &y)?;
        let mut pyramid = Vec::with_capacity(4);
        for (k, stage) in b.stages.iter().enumerate() {
            for (j, blk) in stage.items().iter().enumerate() {
                y = self.convnext_block(&format!("backbone.cnx_stage{k}.block{j}"), blk, &y)?;
            }
            let down = b.downs.get(k);
            let p = format!("backbone.cnx_down{}", k + 1);
            let map = match down {
                Some(d) => self.normed_nchw(&format!("{p}.norm"), &d.norm, &y)?,
                None => self.normed_nchw("backbone.cnx_norm", &b.norm, &y)?,
            };
            pyramid.push(self.conv(&format!("backbone.cnx_p{}", k + 2), &b.laterals[k], &map)?);
            if let Some(d) = down {
                let z = self.conv2d(&format!("{p}.conv"), &d.conv, &map)?;
                y = self.nhwc_f32(&p, &z);
            }
        }
        let [p2, p3, p4, p5] = <[String; 4]>::try_from(pyramid).expect("one map per stage");
        let c_p5 = b.out_channels[3];
        let g_scene = scene.then(|| {
            let p = "backbone.cnx_scene";
            let f = self.cast_if_half(&format!("{p}.f32"), &p5, DataType::Float);
            let gap = self.reduce_mean(&format!("{p}.gap"), &f, &[2, 3], false);
            let pairs = self.reshape(&format!("{p}.pairs"), &gap, &[0, (c_p5 / 2) as i64, 2]);
            self.reduce_mean(&format!("{p}.mean"), &pairs, &[2], false)
        });
        Ok(([p2, p3, p4, p5], g_scene))
    }
}
