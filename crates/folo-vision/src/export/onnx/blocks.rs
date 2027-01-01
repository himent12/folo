//! FOLO v1 blocks as ONNX graph nodes, mirroring [`FoloModel::forward`].

use folo_nn::ConvBnAct;

use super::HeadNames;
use super::graph::Graph;
use super::proto::{AttrValue, DataType};
use crate::Result;
use crate::model::blocks::{Attention, Bottleneck, C2Psa, C3k, C3k2, C3k2Block, PsaBlock, Sppf};
use crate::model::head::LEVELS;
use crate::model::{FoloModel, HeadMode};

impl Graph {
    fn bottleneck(&mut self, p: &str, b: &Bottleneck, x: &str) -> Result<String> {
        let y = self.conv(&format!("{p}.cv1"), &b.cv1, x)?;
        let y = self.conv(&format!("{p}.cv2"), &b.cv2, &y)?;
        Ok(if b.residual { self.add(&format!("{p}.add"), x, &y) } else { y })
    }

    fn c3k(&mut self, p: &str, c: &C3k, x: &str) -> Result<String> {
        let mut a = self.conv(&format!("{p}.cv1"), &c.cv1, x)?;
        for (j, b) in c.blocks.iter().enumerate() {
            a = self.bottleneck(&format!("{p}.block{j}"), b, &a)?;
        }
        let b = self.conv(&format!("{p}.cv2"), &c.cv2, x)?;
        let cat = self.concat(&format!("{p}.cat"), &[&a, &b], 1);
        self.conv(&format!("{p}.cv3"), &c.cv3, &cat)
    }

    fn c3k2(&mut self, p: &str, c: &C3k2, x: &str) -> Result<String> {
        let y = self.conv(&format!("{p}.cv1"), &c.cv1, x)?;
        self.c3k2_after_projection(p, c, &y)
    }

    fn c3k2_after_projection(&mut self, p: &str, c: &C3k2, y: &str) -> Result<String> {
        self.csp_after_projection(p, &c.cv1, &c.cv2, c.blocks.items(), y)
    }

    /// `cv2(cat(y, b_1, .., b_n))` of a stage whose `blocks` run in a chain on the second half of `cv1`'s output `y`.
    pub(super) fn csp_after_projection(
        &mut self,
        p: &str,
        cv1: &ConvBnAct,
        cv2: &ConvBnAct,
        blocks: &[C3k2Block],
        y: &str,
    ) -> Result<String> {
        let half = (out_channels(cv1) / 2) as i64;
        let mut parts = Vec::from(self.split_n(&format!("{p}.split"), y, &[half, half], 1));
        for (i, b) in blocks.iter().enumerate() {
            let (prev, q) = (parts.last().expect("two halves"), format!("{p}.block{i}"));
            parts.push(match b {
                C3k2Block::Bottleneck(b) => self.bottleneck(&q, b, prev)?,
                C3k2Block::C3k(b) => self.c3k(&q, b, prev)?,
            });
        }
        let cat = self.concat(&format!("{p}.cat"), &parts, 1);
        self.conv(&format!("{p}.cv2"), cv2, &cat)
    }

    pub(super) fn sppf(&mut self, p: &str, s: &Sppf, x: &str) -> Result<String> {
        let mut ys = vec![self.conv(&format!("{p}.cv1"), &s.cv1, x)?];
        let (k, pad) = (s.k as i64, (s.k / 2) as i64);
        for i in 1..=3 {
            ys.push(self.maxpool(&format!("{p}.pool{i}"), &ys[i - 1], k, pad));
        }
        let cat = self.concat(&format!("{p}.cat"), &ys, 1);
        self.conv(&format!("{p}.cv2"), &s.cv2, &cat)
    }

    fn attention(&mut self, p: &str, at: &Attention, x: &str) -> Result<String> {
        let (heads, kd, hd) = (at.heads as i64, at.key_dim as i64, at.head_dim as i64);
        let qkv = self.conv(&format!("{p}.qkv"), &at.qkv, x)?;
        let qkv = self.reshape(&format!("{p}.qkv_heads"), &qkv, &[0, heads, 2 * kd + hd, -1]);
        let [q, k, v] = self.split_n(&format!("{p}.qkv_split"), &qkv, &[kd, kd, hd], 2);
        let qt = self.transpose(&format!("{p}.q_t"), &q, &[0, 1, 3, 2]);
        let logits = self.op("MatMul", &format!("{p}.qk"), &[&qt, &k]);
        let scale = self.float_init(&format!("{p}.scale"), &[], &[(kd as f64).powf(-0.5) as f32]);
        let logits = self.mul(&format!("{p}.qk_scaled"), &logits, &scale);
        let attn = self.softmax(&format!("{p}.softmax"), &logits, -1);
        let at_t = self.transpose(&format!("{p}.attn_t"), &attn, &[0, 1, 3, 2]);
        let o = self.op("MatMul", &format!("{p}.av"), &[&v, &at_t]);
        let shape = self.op("Shape", &format!("{p}.shape"), &[x]);
        let o = self.op("Reshape", &format!("{p}.o"), &[&o, &shape]);
        let v = self.op("Reshape", &format!("{p}.v"), &[&v, &shape]);
        let pe = self.conv(&format!("{p}.pe"), &at.pe, &v)?;
        let sum = self.add(&format!("{p}.o_pe"), &o, &pe);
        self.conv(&format!("{p}.proj"), &at.proj, &sum)
    }

    fn psa_block(&mut self, p: &str, b: &PsaBlock, x: &str) -> Result<String> {
        let a = self.attention(&format!("{p}.attn"), &b.attn, x)?;
        let x = self.add(&format!("{p}.attn_add"), x, &a);
        let y = self.conv(&format!("{p}.ffn1"), &b.ffn1, &x)?;
        let y = self.conv(&format!("{p}.ffn2"), &b.ffn2, &y)?;
        Ok(self.add(&format!("{p}.ffn_add"), &x, &y))
    }

    fn c2psa(&mut self, p: &str, c: &C2Psa, x: &str) -> Result<String> {
        Ok(self.c2psa_with_scene(p, c, x, false)?.0)
    }

    /// `C2PSA` and, when `scene`, the mean over all places of its attended half (`[B, c]` in `f32`).
    pub(super) fn c2psa_with_scene(
        &mut self,
        p: &str,
        c: &C2Psa,
        x: &str,
        scene: bool,
    ) -> Result<(String, Option<String>)> {
        let y = self.conv(&format!("{p}.cv1"), &c.cv1, x)?;
        let half = (out_channels(&c.cv1) / 2) as i64;
        let [a, mut b] = self.split_n(&format!("{p}.split"), &y, &[half, half], 1);
        for (i, blk) in c.blocks.iter().enumerate() {
            b = self.psa_block(&format!("{p}.block{i}"), blk, &b)?;
        }
        let g_scene = scene.then(|| {
            let b = self.cast_if_half(&format!("{p}.b_f32"), &b, DataType::Float);
            self.reduce_mean(&format!("{p}.g_scene"), &b, &[2, 3], false)
        });
        let cat = self.concat(&format!("{p}.cat"), &[&a, &b], 1);
        Ok((self.conv(&format!("{p}.cv2"), &c.cv2, &cat)?, g_scene))
    }

    pub(super) fn upsample(&mut self, name: &str, x: &str) -> String {
        let scales = self.f32_init("const.f32.upsample_scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
        let a = &[
            ("mode", AttrValue::Str("nearest".into())),
            ("coordinate_transformation_mode", AttrValue::Str("asymmetric".into())),
            ("nearest_mode", AttrValue::Str("floor".into())),
        ];
        self.node("Resize", name, &[x, "", &scales], a)
    }

    // For a pointwise projection, W [up(x), y] + b = up(W0 x) + (W1 y + b).
    // Keep one ordinary weight initializer so consumers can fold the constant split.
    pub(super) fn project_neck(
        &mut self,
        p: &str,
        c: &ConvBnAct,
        coarse: &str,
        width: usize,
        detail: &[&str],
    ) -> Result<String> {
        let cfg = c.conv.config();
        if c.bn.is_some()
            || (cfg.kernel, cfg.stride, cfg.padding, cfg.dilation, cfg.groups) != (1, 1, 0, 1, 1)
            || width == 0
            || width >= cfg.in_channels
            || detail.is_empty()
        {
            return Err(crate::Error::Unsupported(format!("ONNX export: invalid pointwise join at {p}")));
        }
        let w = self.weight(&format!("{p}.conv.weight"), &c.conv.weight)?;
        let sizes = [width as i64, (cfg.in_channels - width) as i64];
        let [lo, hi] = self.split_n(&format!("{p}.channels"), &w, &sizes, 1);
        let reduced = self.op("Conv", &format!("{p}.coarse"), &[coarse, &lo]);
        let fine =
            if let [x] = detail { x.to_string() } else { self.concat(&format!("{p}.detail_cat"), detail, 1) };
        let bias = c.conv.bias.as_ref().map(|t| self.weight(&format!("{p}.conv.bias"), t)).transpose()?;
        let inputs = [fine.as_str(), hi.as_str(), bias.as_deref().unwrap_or("")];
        let projected = self.op("Conv", &format!("{p}.detail"), &inputs[..2 + usize::from(bias.is_some())]);
        let expanded = self.upsample(&format!("{p}.expand"), &reduced);
        let y = self.add(&format!("{p}.conv"), &expanded, &projected);
        self.act(p, c.act, &y)
    }

    pub(super) fn body(&mut self, m: &FoloModel, x: &str, project_neck: bool) -> Result<[String; 3]> {
        let (b, n) = (&m.backbone, &m.neck);
        let y = self.conv("backbone.stem", &b.stem, x)?;
        let y = self.conv("backbone.down2", &b.down2, &y)?;
        let y = self.c3k2("backbone.stage2", &b.stage2, &y)?;
        let y = self.conv("backbone.down3", &b.down3, &y)?;
        let x4 = self.c3k2("backbone.stage3", &b.stage3, &y)?;
        let y = self.conv("backbone.down4", &b.down4, &x4)?;
        let x6 = self.c3k2("backbone.stage4", &b.stage4, &y)?;
        let y = self.conv("backbone.down5", &b.down5, &x6)?;
        let y = self.c3k2("backbone.stage5", &b.stage5, &y)?;
        let y = self.sppf("backbone.sppf", &b.sppf, &y)?;
        let x10 = self.c2psa("backbone.psa", &b.psa, &y)?;
        let (x13, x16) = if project_neck {
            let y = self.project_neck("neck.td4.cv1", &n.td4.cv1, &x10, out_channels(&b.psa.cv2), &[&x6])?;
            let x13 = self.c3k2_after_projection("neck.td4", &n.td4, &y)?;
            let y =
                self.project_neck("neck.out3.cv1", &n.out3.cv1, &x13, out_channels(&n.td4.cv2), &[&x4])?;
            (x13, self.c3k2_after_projection("neck.out3", &n.out3, &y)?)
        } else {
            let y = self.upsample("neck.up11", &x10);
            let y = self.concat("neck.cat12", &[&y, &x6], 1);
            let x13 = self.c3k2("neck.td4", &n.td4, &y)?;
            let y = self.upsample("neck.up14", &x13);
            let y = self.concat("neck.cat15", &[&y, &x4], 1);
            (x13, self.c3k2("neck.out3", &n.out3, &y)?)
        };
        let y = self.conv("neck.down3", &n.down3, &x16)?;
        let y = self.concat("neck.cat18", &[&y, &x13], 1);
        let x19 = self.c3k2("neck.out4", &n.out4, &y)?;
        let y = self.conv("neck.down4", &n.down4, &x19)?;
        let y = self.concat("neck.cat21", &[&y, &x10], 1);
        let x22 = self.c3k2("neck.out5", &n.out5, &y)?;
        Ok([x16, x19, x22])
    }

    pub(super) fn head(
        &mut self,
        m: &FoloModel,
        feats: &[String; 3],
        are_outputs: bool,
    ) -> Result<HeadNames> {
        let h = &m.head;
        let (r4, nc) = ((4 * h.reg_max) as i64, h.num_classes as i64);
        let (levels, root) = match (&h.o2o, m.head_mode()) {
            (Some(o2o), HeadMode::O2o) => (o2o, "head.o2o"),
            _ => (&h.levels, "head"),
        };
        let (mut boxes, mut classes) = (vec![], vec![]);
        for ((l, name), x) in levels.iter().zip(LEVELS).zip(feats) {
            let p = format!("{root}.box.{name}");
            let bb = &l.box_branch;
            let y = self.conv(&format!("{p}.conv0"), &bb.conv0, x)?;
            let y = self.conv(&format!("{p}.conv1"), &bb.conv1, &y)?;
            let y = self.conv2d(&format!("{p}.out"), &bb.out, &y)?;
            boxes.push(self.reshape(&format!("{p}.flat"), &y, &[0, r4, -1]));

            let p = format!("{root}.cls.{name}");
            let cb = &l.cls_branch;
            let y = self.conv(&format!("{p}.dw0"), &cb.dw0, x)?;
            let y = self.conv(&format!("{p}.pw0"), &cb.pw0, &y)?;
            let y = self.conv(&format!("{p}.dw1"), &cb.dw1, &y)?;
            let y = self.conv(&format!("{p}.pw1"), &cb.pw1, &y)?;
            let y = self.conv2d(&format!("{p}.out"), &cb.out, &y)?;
            classes.push(self.reshape(&format!("{p}.flat"), &y, &[0, nc, -1]));
        }
        Ok(self.concat_head(are_outputs, &boxes, &classes, None))
    }

    pub(super) fn concat_head(
        &mut self,
        are_outputs: bool,
        boxes: &[String],
        classes: &[String],
        ious: Option<&[String]>,
    ) -> HeadNames {
        let names = if are_outputs {
            ["box_raw", "cls_raw", "iou_raw"]
        } else {
            ["head.box_raw", "head.cls_raw", "head.iou_raw"]
        };
        HeadNames {
            boxes: self.concat(names[0], boxes, 2),
            classes: self.concat(names[1], classes, 2),
            iou: ious.map(|xs| self.concat(names[2], xs, 2)),
        }
    }
}

fn out_channels(c: &ConvBnAct) -> usize {
    c.conv.weight.dims()[0]
}
