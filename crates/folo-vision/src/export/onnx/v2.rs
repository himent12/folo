//! ONNX export (opset 17) of a fused [`FoloV2Model`] (`folo2-n/s/m/l/x`, `docs/MODEL.md` §11).

use folo_nn::Module;

use super::graph::{Graph, attrs, ints};
use super::proto::{AttrValue, DataType};
use super::{DynamicAxes, ExportSpec, INPUT, OnnxExport, OnnxOptions, build_export};
use crate::model::HeadMode;
use crate::model::head::LEVELS;
use crate::model::v2::{
    ClsBranchV2, DEFAULT_IOU_FUSION_ALPHA, FoloBlock, FoloV2Model, FullPadGate, HyperContext, PeakSuppress,
    StemV2, WsQARepConv3x3,
};
use crate::{Error, Result};

impl FoloV2Model {
    /// Export this FOLO v2 model as an ONNX graph (opset 17), resolving dynamic axes from `opts.dynamic`.
    pub fn to_onnx(&self, opts: &OnnxOptions) -> Result<OnnxExport> {
        export_v2(self, opts)
    }

    /// Export this FOLO v2 model as an ONNX graph with independent [`DynamicAxes`], overriding `opts.dynamic`.
    pub fn to_onnx_with_axes(&self, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
        export_v2_with_axes(self, opts, axes)
    }
}

/// Build the ONNX model of a fused [`FoloV2Model`], deriving dynamic axes from `opts.dynamic`.
pub fn export_v2(model: &FoloV2Model, opts: &OnnxOptions) -> Result<OnnxExport> {
    export_v2_with_axes(model, opts, opts.dynamic_axes())
}

/// Build the ONNX model of a fused [`FoloV2Model`] with explicit [`DynamicAxes`], overriding `opts.dynamic`.
pub fn export_v2_with_axes(model: &FoloV2Model, opts: &OnnxOptions, axes: DynamicAxes) -> Result<OnnxExport> {
    export_v2_layout(model, opts, axes, false)
}

pub(super) fn export_v2_layout(
    model: &FoloV2Model,
    opts: &OnnxOptions,
    axes: DynamicAxes,
    project_neck: bool,
) -> Result<OnnxExport> {
    if !model.is_fused() {
        return Err(Error::Unsupported(
            "ONNX export needs a fused model (WS-QARepConv3x3 and Conv+BN folded): call FoloV2Model::fuse first".into(),
        ));
    }
    let (cfg, e2e) = (model.config(), model.head_mode() == HeadMode::O2o);
    if e2e && !model.has_o2o() {
        return Err(Error::Config(format!("ONNX export: {} has no one-to-one head branch", model.arch())));
    }
    let spec = ExportSpec {
        in_channels: cfg.in_channels,
        project_neck,
        strides: model.strides(),
        reg_max: model.head.reg_max,
        nc: model.num_classes(),
        head_mode: model.head_mode(),
        model_meta: model.metadata()?,
        classes: model.classes(),
        named_tensors: model.named_tensors(),
    };
    build_export(
        opts,
        axes,
        spec,
        || model.anchors(opts.height as usize, opts.width as usize).len(),
        |n| if e2e { n.starts_with("head.cls.") } else { n.starts_with("head.o2o.") },
        |g| {
            let feats = g.body_v2(model, INPUT, project_neck)?;
            let (box_raw, cls_raw, iou_raw) = g.head_v2(model, &feats, !opts.decode)?;
            Ok((feats, box_raw, cls_raw, iou_raw))
        },
        |m| {
            for (k, v) in [
                ("folo.head", model.head_mode().as_str().into()),
                ("folo.v2.plus", cfg.plus.to_string()),
                ("folo.v2.spd_stem", cfg.spd_stem.to_string()),
                ("folo.v2.fullpad", cfg.fullpad.to_string()),
                ("folo.v2.iou_head", model.head.has_iou_head.to_string()),
            ] {
                m.insert(k.into(), v);
            }
            if model.head.has_iou_head {
                m.insert("folo.onnx.iou_head".into(), "true".into());
                if opts.decode {
                    m.insert("folo.onnx.iou_fusion_alpha".into(), DEFAULT_IOU_FUSION_ALPHA.to_string());
                }
            }
        },
    )
}

impl Graph {
    fn space_to_depth_2x2(&mut self, name: &str, x: &str) -> String {
        self.node("SpaceToDepth", name, &[x], attrs([("blocksize", AttrValue::Int(2))]))
    }

    fn stem_v2(&mut self, p: &str, s: &StemV2, x: &str) -> Result<String> {
        let inp = if s.spd { self.space_to_depth_2x2(&format!("{p}.spd"), x) } else { x.to_string() };
        self.conv(&format!("{p}.conv"), &s.conv, &inp)
    }

    fn ws_qarep(&mut self, p: &str, c: &WsQARepConv3x3, x: &str) -> Result<String> {
        let Some(conv) = &c.fused else {
            return Err(Error::Unsupported(format!(
                "ONNX export: `{p}` is not fused (WsQARepConv3x3 still has branches/BatchNorm)"
            )));
        };
        if c.bn.is_some() || c.branches.is_some() {
            return Err(Error::Unsupported(format!(
                "ONNX export: `{p}` still has unfused branches or BatchNorm"
            )));
        }
        let y = self.conv2d(&format!("{p}.conv"), conv, x)?;
        self.act(p, c.act, &y)
    }

    fn folo_block(&mut self, p: &str, blk: &FoloBlock, xs: &[&str]) -> Result<String> {
        let inp = if xs.len() == 1 { xs[0].to_string() } else { self.concat(&format!("{p}.in_cat"), xs, 1) };
        let y = self.conv(&format!("{p}.cv1"), &blk.cv1, &inp)?;
        self.folo_after_projection(p, blk, &y)
    }

    fn folo_after_projection(&mut self, p: &str, blk: &FoloBlock, y: &str) -> Result<String> {
        let (c_mid, m) = (blk.c_mid as i64, blk.reps.len());
        let mid_idx = (m >= 3).then(|| m / 2 - 1);
        let mut cur = self.slice_axis(&format!("{p}.half"), y, 1, c_mid, 2 * c_mid);
        let mut mid_tap = None;
        for (j, rep) in blk.reps.iter().enumerate() {
            cur = self.ws_qarep(&format!("{p}.rep{j}"), rep, &cur)?;
            if mid_idx == Some(j) {
                mid_tap = Some(cur.clone());
            }
        }
        let cat = match &mid_tap {
            Some(mid) => self.concat(&format!("{p}.cat"), &[y, mid, &cur], 1),
            None => self.concat(&format!("{p}.cat"), &[y, &cur], 1),
        };
        self.conv(&format!("{p}.cv2"), &blk.cv2, &cat)
    }

    fn hyper_context(
        &mut self,
        p: &str,
        hc: &HyperContext,
        x: &str,
        need_scene: bool,
    ) -> Result<(String, Option<String>)> {
        let (m, cg) = (hc.m_edges as i64, hc.c_g as i64);
        let av = self.conv(&format!("{p}.av_proj"), &hc.av_proj, x)?;
        let [a_sp, v_sp] = self.split_n(&format!("{p}.av_split"), &av, &[m, cg], 1);
        let a_flat = self.reshape(&format!("{p}.a_flat"), &a_sp, &[0, m, -1]);
        let v_flat = self.reshape(&format!("{p}.v_flat"), &v_sp, &[0, cg, -1]);
        let a_f32 = self.cast_if_half(&format!("{p}.a_f32"), &a_flat, DataType::Float);
        let v_f32 = self.cast_if_half(&format!("{p}.v_f32"), &v_flat, DataType::Float);

        let a_gather = self.softmax(&format!("{p}.a_gather"), &a_f32, -1);
        let a_bcast = self.softmax(&format!("{p}.a_bcast"), &a_f32, 1);
        let a_gather_t = self.transpose(&format!("{p}.a_gather_t"), &a_gather, &[0, 2, 1]);
        let e = self.op("MatMul", &format!("{p}.gather"), &[&v_f32, &a_gather_t]);
        let e_t = self.transpose(&format!("{p}.e_t"), &e, &[0, 2, 1]);

        let h1 = self.linear_f32(
            &format!("{p}.ffn1"),
            &hc.ffn1,
            &e_t,
            &format!("{p}.ffn1_in"),
            &format!("{p}.h1_f32"),
        )?;
        let h1 = self.act(&format!("{p}.ffn_act"), folo_nn::Activation::Silu, &h1)?;
        let e_ffn = self.linear_f32(
            &format!("{p}.ffn2"),
            &hc.ffn2,
            &h1,
            &format!("{p}.ffn2_in"),
            &format!("{p}.e_ffn_f32"),
        )?;

        let e_prime_t = self.add(&format!("{p}.e_res"), &e_t, &e_ffn);
        let g_scene = need_scene.then(|| {
            self.node(
                "ReduceMean",
                &format!("{p}.g_scene"),
                &[&e_prime_t],
                attrs([("axes", ints(&[1])), ("keepdims", AttrValue::Int(0))]),
            )
        });
        let e_prime = self.transpose(&format!("{p}.e_prime"), &e_prime_t, &[0, 2, 1]);
        let y_flat = self.op("MatMul", &format!("{p}.bcast"), &[&e_prime, &a_bcast]);
        let v_shape = self.op("Shape", &format!("{p}.v_shape"), &[&v_sp]);
        let y_ctx = self.op("Reshape", &format!("{p}.y_ctx"), &[&y_flat, &v_shape]);
        let y_ctx = self.cast_if_half(&format!("{p}.y_ctx_f16"), &y_ctx, DataType::Float16);
        let proj = self.conv(&format!("{p}.out_proj"), &hc.out_proj, &y_ctx)?;
        Ok((self.add(&format!("{p}.out_add"), x, &proj), g_scene))
    }

    fn fullpad_gate(&mut self, p: &str, gate: &FullPadGate, feat: &str, g_scene: &str) -> Result<String> {
        let raw_f32 = self.linear_f32(
            &format!("{p}.proj"),
            &gate.proj,
            g_scene,
            &format!("{p}.g_in"),
            &format!("{p}.raw_f32"),
        )?;
        let th = self.op("Tanh", &format!("{p}.tanh"), &[&raw_f32]);
        let one = self.f32_init(&format!("{p}.one"), &[], &[1.0]);
        let g = self.add(&format!("{p}.scale"), &th, &one);
        let g_4d = self.reshape(&format!("{p}.scale_4d"), &g, &[0, gate.c_tgt as i64, 1, 1]);
        let feat_in = self.cast_if_half(&format!("{p}.feat_f32"), feat, DataType::Float);
        let mul =
            self.mul(&format!("{p}.{}", if self.is_half() { "mul_f32" } else { "mul" }), &feat_in, &g_4d);
        Ok(self.cast_if_half(&format!("{p}.out"), &mul, DataType::Float16))
    }

    fn body_v2(&mut self, m: &FoloV2Model, x: &str, project_neck: bool) -> Result<[String; 3]> {
        let (b, n) = (&m.backbone, &m.neck);
        let y = self.stem_v2("backbone.stem", &b.stem, x)?;
        let y = self.conv("backbone.down2", &b.down2, &y)?;
        let p2 = match &b.stage2 {
            crate::model::v2::Stage2V2::Folo(fb) => self.folo_block("backbone.stage2", fb, &[&y])?,
            crate::model::v2::Stage2V2::RepList(list) => {
                let mut cur = y;
                for (j, rep) in list.iter().enumerate() {
                    cur = self.ws_qarep(&format!("backbone.stage2.rep{j}"), rep, &cur)?;
                }
                cur
            }
        };
        let y = self.conv("backbone.down3", &b.down3, &p2)?;
        let p3 = self.folo_block("backbone.stage3", &b.stage3, &[&y])?;
        let y = self.conv("backbone.down4", &b.down4, &p3)?;
        let p4 = self.folo_block("backbone.stage4", &b.stage4, &[&y])?;
        let y = self.conv("backbone.down5", &b.down5, &p4)?;
        let y = self.folo_block("backbone.stage5", &b.stage5, &[&y])?;
        let y = self.sppf("backbone.sppf", &b.sppf, &y)?;
        let (p5, g_scene) =
            self.hyper_context("backbone.hyper", &b.hyper, &y, n.pad_p3.is_some() || n.pad_p4.is_some())?;

        let td4 = if project_neck {
            let width = b.hyper.out_proj.conv.config().out_channels;
            let y = self.project_neck("neck.td4.cv1", &n.td4.cv1, &p5, width, &[&p4])?;
            self.folo_after_projection("neck.td4", &n.td4, &y)?
        } else {
            let up11 = self.upsample("neck.up11", &p5);
            self.folo_block("neck.td4", &n.td4, &[&up11, &p4])?
        };
        let up14 = (!project_neck).then(|| self.upsample("neck.up14", &td4));
        let p2_s2d = self.space_to_depth_2x2("neck.p2_spd", &p2);
        let p2_spd = self.conv("neck.p2_proj", &n.p2_proj, &p2_s2d)?;
        let out3_raw = if let Some(up) = up14 {
            self.folo_block("neck.out3", &n.out3, &[&up, &p3, &p2_spd])?
        } else {
            let width = n.td4.cv2.conv.config().out_channels;
            let y = self.project_neck("neck.out3.cv1", &n.out3.cv1, &td4, width, &[&p3, &p2_spd])?;
            self.folo_after_projection("neck.out3", &n.out3, &y)?
        };

        let nd3 = self.conv("neck.down3", &n.down3, &out3_raw)?;
        let out4_raw = self.folo_block("neck.out4", &n.out4, &[&nd3, &td4])?;
        let nd4 = self.conv("neck.down4", &n.down4, &out4_raw)?;
        let out5 = self.folo_block("neck.out5", &n.out5, &[&nd4, &p5])?;

        let opt_pad = |g: &mut Self, p: &str, gate: &Option<FullPadGate>, feat: String| -> Result<String> {
            match gate {
                Some(gate) => g.fullpad_gate(p, gate, &feat, g_scene.as_deref().expect("g_scene")),
                None => Ok(feat),
            }
        };
        let p3_head = opt_pad(self, "neck.pad_p3", &n.pad_p3, out3_raw)?;
        let p4_head = opt_pad(self, "neck.pad_p4", &n.pad_p4, out4_raw)?;
        Ok([p3_head, p4_head, out5])
    }

    fn cls_branch_v2(&mut self, p: &str, cb: &ClsBranchV2, x: &str) -> Result<(String, String)> {
        let h = match &cb.align {
            Some(a) => self.conv(&format!("{p}.align"), a, x)?,
            None => x.to_string(),
        };
        let feat = self.ws_qarep(&format!("{p}.conv0"), &cb.conv0, &h)?;
        Ok((self.conv2d(&format!("{p}.out"), &cb.out, &feat)?, feat))
    }

    fn peak_suppress(&mut self, p: &str, sup: &PeakSuppress, logits: &str, feat: &str) -> Result<String> {
        let g = self.conv2d(&format!("{p}.gate"), &sup.gate, feat)?;
        let g = self.op("Sigmoid", &format!("{p}.gate_sig"), &[&g]);
        let alpha_raw = self.weight(&format!("{p}.alpha_raw"), &sup.alpha_raw)?;
        let a_in = self.cast_if_half(&format!("{p}.alpha_f32"), &alpha_raw, DataType::Float);
        let sp = self.op("Softplus", &format!("{p}.alpha_sp"), &[&a_in]);
        let alpha = self.cast_if_half(&format!("{p}.alpha_f16"), &sp, DataType::Float16);
        let alpha = self.reshape(&format!("{p}.alpha_4d"), &alpha, &[1, sup.num_classes as i64, 1, 1]);
        let z_max = self.maxpool(&format!("{p}.maxpool"), logits, 3, 1);
        let diff = self.sub(&format!("{p}.diff"), &z_max, logits);
        let pen = self.mul(&format!("{p}.pen_g"), &diff, &g);
        let pen = self.mul(&format!("{p}.pen"), &pen, &alpha);
        Ok(self.sub(&format!("{p}.out"), logits, &pen))
    }

    fn head_v2(
        &mut self,
        m: &FoloV2Model,
        feats: &[String; 3],
        are_outputs: bool,
    ) -> Result<(String, String, Option<String>)> {
        let h = &m.head;
        let ((r4, nc), e2e) =
            (((4 * h.reg_max) as i64, h.num_classes as i64), m.head_mode() == HeadMode::O2o);
        let (mut boxes, mut classes, mut ious) = (vec![], vec![], vec![]);
        for (i, ((l, name), x)) in h.levels.iter().zip(LEVELS).zip(feats).enumerate() {
            let (bp, bb) = (format!("head.box.{name}"), &l.box_branch);
            let y = self.ws_qarep(&format!("{bp}.conv0"), &bb.conv0, x)?;
            let feat = self.ws_qarep(&format!("{bp}.conv1"), &bb.conv1, &y)?;
            let bx = self.conv2d(&format!("{bp}.out"), &bb.out, &feat)?;
            boxes.push(self.reshape(&format!("{bp}.flat"), &bx, &[0, r4, -1]));
            if let Some(iou_out) = &bb.iou_out {
                let iou = self.conv2d(&format!("{bp}.iou_out"), iou_out, &feat)?;
                ious.push(self.reshape(&format!("{bp}.iou_flat"), &iou, &[0, 1, -1]));
            }
            let (cp, out) = if e2e {
                let (ol, op) = (&h.o2o_cls.as_ref().expect("o2o branch")[i], format!("head.o2o.{name}"));
                let (logits, cls_feat) = self.cls_branch_v2(&format!("{op}.cls"), &ol.cls_branch, x)?;
                let z = self.peak_suppress(&format!("{op}.suppress"), &ol.suppress, &logits, &cls_feat)?;
                (op, z)
            } else {
                let cp = format!("head.cls.{name}");
                let (logits, _) = self.cls_branch_v2(&cp, &l.cls_branch, x)?;
                (cp, logits)
            };
            classes.push(self.reshape(&format!("{cp}.flat"), &out, &[0, nc, -1]));
        }
        let names = if are_outputs {
            ["box_raw", "cls_raw", "iou_raw"]
        } else {
            ["head.box_raw", "head.cls_raw", "head.iou_raw"]
        };
        let box_raw = self.concat_owned(names[0], &boxes, 2);
        let cls_raw = self.concat_owned(names[1], &classes, 2);
        let iou_raw = h.has_iou_head.then(|| self.concat_owned(names[2], &ious, 2));
        Ok((box_raw, cls_raw, iou_raw))
    }
}
