//! ONNX export (opset 17) of a fused [`FoloV2Model`] (`folo2-n/s/m/l/x`, `docs/MODEL.md` §11).

use std::collections::BTreeMap;

use super::graph::{ConvInit, Graph};
use super::proto::{AttrValue, DataType};
use super::{DynamicAxes, ExportModel, HeadNames, OnnxExport, OnnxOptions, build_export};
use crate::model::HeadMode;
use crate::model::head::LEVELS;
use crate::model::v2::{
    BirkhoffNeckMix, ClsBranchV2, DEFAULT_IOU_FUSION_ALPHA, FoloBlock, FoloV2Model, FullPadGate,
    HyperContext, LoopedFdrHead, PeakSuppress, SINKHORN_STEPS, StemV2, WsQARepConv3x3,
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
    build_export(ExportModel::V2(model), opts, axes, false)
}

pub(super) fn add_metadata(m: &mut BTreeMap<String, String>, model: &FoloV2Model, decode: bool) {
    let cfg = model.config();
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
        if decode {
            m.insert("folo.onnx.iou_fusion_alpha".into(), DEFAULT_IOU_FUSION_ALPHA.to_string());
        }
    }
    if cfg.fdr_loops > 0 {
        m.insert("folo.v2.fdr_loops".into(), cfg.fdr_loops.to_string());
    }
    for (key, enabled) in [
        ("folo.v2.mhc_neck", cfg.mhc_neck),
        ("folo.v2.wide_p5", cfg.wide_p5),
        ("folo.v2.spatial_pe", cfg.spatial_pe),
        ("folo.v2.area_attn", cfg.area_attn),
        ("folo.v2.fdr_cls_ctx", cfg.fdr_loops > 0 && cfg.fdr_cls_ctx),
        ("folo.v2.fdr_edge_sample", cfg.fdr_loops > 0 && cfg.fdr_edge_sample),
        ("folo.v2.sparse_refine_iter", cfg.sparse_refine_iter),
    ] {
        if enabled {
            m.insert(key.into(), "true".into());
        }
    }
    if cfg.aifi_layers > 0 {
        m.insert("folo.v2.aifi_layers".into(), cfg.aifi_layers.to_string());
    }
    if let Some(vit) = &cfg.vit_backbone {
        m.insert("folo.v2.vit_backbone".into(), vit.clone());
    }
    if cfg.sparse_refine_k > 0 {
        m.insert("folo.v2.sparse_refine_k".into(), cfg.sparse_refine_k.to_string());
    }
    if cfg.sparse_refine_layers > 0 {
        m.insert("folo.v2.sparse_refine_layers".into(), cfg.sparse_refine_layers.to_string());
    }
}

impl Graph {
    fn space_to_depth_2x2(&mut self, name: &str, x: &str) -> String {
        self.node("SpaceToDepth", name, &[x], &[("blocksize", AttrValue::Int(2))])
    }

    fn stem_v2(&mut self, p: &str, s: &StemV2, x: &str) -> Result<String> {
        let inp = if s.spd { self.space_to_depth_2x2(&format!("{p}.spd"), x) } else { x.to_string() };
        self.conv(&format!("{p}.conv"), &s.conv, &inp)
    }

    fn ws_qarep(&mut self, p: &str, c: &WsQARepConv3x3, x: &str) -> Result<String> {
        let conv = c.fused.as_ref().filter(|_| c.bn.is_none() && c.branches.is_none()).ok_or_else(|| {
            Error::Unsupported(format!(
                "ONNX export: `{p}` is not fused (WsQARepConv3x3 still has branches or BatchNorm)"
            ))
        })?;
        let y = self.conv2d(&format!("{p}.conv"), conv, x)?;
        self.act(p, c.act, &y)
    }

    fn folo_block(&mut self, p: &str, blk: &FoloBlock, xs: &[&str]) -> Result<String> {
        let inp = if xs.len() == 1 { xs[0].to_string() } else { self.concat(&format!("{p}.in_cat"), xs, 1) };
        let y = self.conv(&format!("{p}.cv1"), &blk.cv1, &inp)?;
        self.folo_after_projection(p, blk, &y)
    }

    fn folo_after_projection(&mut self, p: &str, blk: &FoloBlock, y: &str) -> Result<String> {
        if !blk.deep.is_empty() {
            return self.csp_after_projection(p, &blk.cv1, &blk.cv2, blk.deep.items(), y);
        }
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

        let h1 = self.linear_f32(p, ["ffn1", "ffn1_in", "h1_f32"], &hc.ffn1, &e_t)?;
        let h1 = self.act(&format!("{p}.ffn_act"), folo_nn::Activation::Silu, &h1)?;
        let e_ffn = self.linear_f32(p, ["ffn2", "ffn2_in", "e_ffn_f32"], &hc.ffn2, &h1)?;

        let e_prime_t = self.add(&format!("{p}.e_res"), &e_t, &e_ffn);
        let g_scene = need_scene.then(|| self.reduce_mean(&format!("{p}.g_scene"), &e_prime_t, &[1], false));
        let e_prime = self.transpose(&format!("{p}.e_prime"), &e_prime_t, &[0, 2, 1]);
        let y_flat = self.op("MatMul", &format!("{p}.bcast"), &[&e_prime, &a_bcast]);
        let v_shape = self.op("Shape", &format!("{p}.v_shape"), &[&v_sp]);
        let mut y_ctx = self.op("Reshape", &format!("{p}.y_ctx"), &[&y_flat, &v_shape]);
        if let Some(pe) = &hc.pe {
            let pe_out = self.conv(&format!("{p}.pe"), pe, &v_sp)?;
            let pe_f32 = self.cast_if_half(&format!("{p}.pe_f32"), &pe_out, DataType::Float);
            y_ctx = self.add(&format!("{p}.pe_add"), &y_ctx, &pe_f32);
        }
        let y_ctx = self.cast_if_half(&format!("{p}.y_ctx_f16"), &y_ctx, DataType::Float16);
        let proj = self.conv(&format!("{p}.out_proj"), &hc.out_proj, &y_ctx)?;
        Ok((self.add(&format!("{p}.out_add"), x, &proj), g_scene))
    }

    fn fullpad_gate(&mut self, p: &str, gate: &FullPadGate, feat: &str, g_scene: &str) -> Result<String> {
        let raw_f32 = self.linear_f32(p, ["proj", "g_in", "raw_f32"], &gate.proj, g_scene)?;
        let th = self.op("Tanh", &format!("{p}.tanh"), &[&raw_f32]);
        let one = self.f32_init(&format!("{p}.one"), &[], &[1.0]);
        let g = self.add(&format!("{p}.scale"), &th, &one);
        let g_4d = self.reshape(&format!("{p}.scale_4d"), &g, &[0, gate.c_tgt as i64, 1, 1]);
        let feat_in = self.cast_if_half(&format!("{p}.feat_f32"), feat, DataType::Float);
        let mul =
            self.mul(&format!("{p}.{}", if self.is_half() { "mul_f32" } else { "mul" }), &feat_in, &g_4d);
        Ok(self.cast_if_half(&format!("{p}.out"), &mul, DataType::Float16))
    }

    fn birkhoff_neck_mix(
        &mut self,
        p: &str,
        mix: &BirkhoffNeckMix,
        feats: [String; 3],
    ) -> Result<[String; 3]> {
        let l_raw = self.weight(&format!("{p}.mix_logits"), &mix.mix_logits)?;
        let l_f32 = self.cast_if_half(&format!("{p}.mix_logits_f32"), &l_raw, DataType::Float);
        let l_3x3 = self.reshape(&format!("{p}.mix_logits_3x3"), &l_f32, &[3, 3]);
        let eps = self.f32_init(&format!("{p}.sinkhorn_eps"), &[], &[1e-7]);
        let one = self.f32_init(&format!("{p}.one"), &[], &[1.0]);
        let eps_comp = self.f32_init(&format!("{p}.comp_eps"), &[], &[1e-12]);
        let mut h = self.softmax(&format!("{p}.sk_init"), &l_3x3, 1);
        for step in 0..SINKHORN_STEPS {
            for (axis, tag) in [(0, "c"), (1, "r")] {
                let prefix = format!("{p}.sk{step}.{tag}");
                let sum = self.reduce_sum(&format!("{prefix}s"), &h, &[axis], true);
                let denom = self.add(&format!("{prefix}s_e"), &sum, &eps);
                h = self.div(&format!("{prefix}div"), &h, &denom);
            }
        }
        // Exact Birkhoff marginal completion matching `sinkhorn_knopp_3x3`.
        for (axis, tag) in [(1, "r"), (0, "c")] {
            let prefix = format!("{p}.comp.{tag}");
            let sum = self.reduce_sum(&format!("{prefix}s"), &h, &[axis], true);
            let cap = self.op("Max", &format!("{prefix}cap"), &[&sum, &one]);
            h = self.div(&format!("{prefix}div"), &h, &cap);
        }
        let mut margin = |tag: &str, axis: i64, out_tag: &str| {
            let s = self.reduce_sum(&format!("{p}.comp.{tag}s2"), &h, &[axis], true);
            let raw = self.sub(&format!("{p}.comp.{out_tag}_raw"), &one, &s);
            self.op("Relu", &format!("{p}.comp.{out_tag}"), &[&raw])
        };
        let (u, v) = (margin("r", 1, "u"), margin("c", 0, "v"));
        let s_raw = self.reduce_sum(&format!("{p}.comp.s_raw"), &u, &[0, 1], false);
        let s = self.add(&format!("{p}.comp.s"), &s_raw, &eps_comp);
        let uv = self.op("MatMul", &format!("{p}.comp.uv"), &[&u, &v]);
        let fill = self.div(&format!("{p}.comp.fill"), &uv, &s);
        h = self.add(&format!("{p}.comp.out"), &h, &fill);

        let project = |g: &mut Graph, name: &str, l: &folo_nn::Linear, x: &str| {
            g.linear_f32(p, [name, &format!("{name}.in"), &format!("{name}.f32")], l, x)
        };
        let (mut f_f32, mut zs) = (Vec::with_capacity(3), Vec::with_capacity(3));
        for (l, (feat, name)) in feats.iter().zip(LEVELS).enumerate() {
            let ff = self.cast_if_half(&format!("{p}.{name}.f32"), feat, DataType::Float);
            let pooled = self.reduce_mean(&format!("{p}.{name}.pool"), &ff, &[2, 3], false);
            let z = project(self, &format!("in_{name}"), &mix.proj_in[l], &pooled)?;
            let z = self.act(&format!("{p}.in_{name}.act"), folo_nn::Activation::Silu, &z)?;
            zs.push(self.unsqueeze(&format!("{p}.{name}.z_unsq"), &z, 1));
            f_f32.push(ff);
        }
        let z_stack = self.concat(&format!("{p}.z_stack"), &zs, 1);
        let z_mix = self.op("MatMul", &format!("{p}.z_mix"), &[&h, &z_stack]);
        let mut outs = Vec::with_capacity(3);
        for (l, name) in LEVELS.iter().enumerate() {
            let zl = self.slice_axis(&format!("{p}.{name}.zl_slice"), &z_mix, 1, l as i64, l as i64 + 1);
            let zl = self.reshape(&format!("{p}.{name}.zl"), &zl, &[0, mix.d_ctx as i64]);
            let raw = project(self, &format!("out_{name}"), &mix.proj_out[l], &zl)?;
            let th = self.op("Tanh", &format!("{p}.{name}.tanh"), &[&raw]);
            let sc = self.add(&format!("{p}.{name}.scale"), &th, &one);
            let sc4 = self.reshape(&format!("{p}.{name}.scale_4d"), &sc, &[0, mix.channels[l] as i64, 1, 1]);
            let m_out = self.mul(&format!("{p}.{name}.mul"), &f_f32[l], &sc4);
            outs.push(self.cast_if_half(&format!("{p}.{name}.out"), &m_out, DataType::Float16));
        }
        Ok(outs.try_into().expect("3 mixed features"))
    }

    pub(super) fn body_v2(&mut self, m: &FoloV2Model, x: &str, project_neck: bool) -> Result<[String; 3]> {
        let b = m.backbone.as_cnn().ok_or_else(|| {
            Error::Unsupported("ONNX export is not yet supported for FOLO v2 ViT backbones".into())
        })?;
        let n = &m.neck;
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
        let p4 = match &b.area_attn {
            Some(aa) => self.area_attention_block("backbone.area_attn", aa, &p4)?,
            None => p4,
        };
        let y = self.conv("backbone.down5", &b.down5, &p4)?;
        let y = self.folo_block("backbone.stage5", &b.stage5, &[&y])?;
        let y = self.sppf("backbone.sppf", &b.sppf, &y)?;
        let scene = n.pad_p3.is_some() || n.pad_p4.is_some();
        let (mut p5, g_scene) = match (&b.hyper, &b.psa) {
            (Some(h), None) => self.hyper_context("backbone.hyper", h, &y, scene)?,
            (None, Some(p)) => self.c2psa_with_scene("backbone.psa", p, &y, scene)?,
            _ => {
                return Err(
                    folo_nn::Error::Invalid("BackboneV2 needs one of `hyper` and `psa`".into()).into()
                );
            }
        };
        if !b.aifi.is_empty() {
            let pe = self.aifi_2d_sincos_pe("backbone.aifi", &p5, b.aifi.items()[0].channels)?;
            for (k, blk) in b.aifi.items().iter().enumerate() {
                p5 = self.aifi_block(&format!("backbone.aifi{k}"), blk, &p5, &pe)?;
            }
        }

        let td4 = if project_neck {
            let width = b.sppf.cv2.conv.config().out_channels;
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
        let feats = [p3_head, p4_head, out5];
        match &n.mhc_mix {
            Some(mix) => self.birkhoff_neck_mix("neck.mhc_mix", mix, feats),
            None => Ok(feats),
        }
    }

    fn cls_branch_v2(&mut self, p: &str, cb: &ClsBranchV2, x: &str) -> Result<(String, String)> {
        if let Some([dw0, pw0, dw1, pw1]) = &cb.light {
            let y = self.conv(&format!("{p}.dw0"), dw0, x)?;
            let y = self.conv(&format!("{p}.pw0"), pw0, &y)?;
            let y = self.conv(&format!("{p}.dw1"), dw1, &y)?;
            let feat = self.conv(&format!("{p}.pw1"), pw1, &y)?;
            return Ok((self.conv2d(&format!("{p}.out"), &cb.out, &feat)?, feat));
        }
        let h = match &cb.align {
            Some(a) => self.conv(&format!("{p}.align"), a, x)?,
            None => x.to_string(),
        };
        let conv0 = cb.conv0.as_ref().expect("a class branch is dense or light");
        let feat = self.ws_qarep(&format!("{p}.conv0"), conv0, &h)?;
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

    fn prepare_fdr_inits(&mut self, fdr: &LoopedFdrHead, e2e: bool) -> Result<FdrOnnxInits> {
        let p = "head.fdr";
        let in_proj = self.conv2d_inits(&format!("{p}.in_proj"), &fdr.in_proj)?;
        let cls_proj =
            fdr.cls_proj.as_ref().map(|c| self.conv2d_inits(&format!("{p}.cls_proj"), c)).transpose()?;
        let edge_in =
            fdr.edge_in.as_ref().map(|c| self.conv2d_inits(&format!("{p}.edge_in"), c)).transpose()?;
        let edge_proj =
            fdr.edge_proj.as_ref().map(|c| self.conv2d_inits(&format!("{p}.edge_proj"), c)).transpose()?;
        let dw_conv = self.conv2d_inits(&format!("{p}.dw_conv"), &fdr.dw_conv)?;
        let box_delta = self.conv2d_inits(&format!("{p}.box_delta"), &fdr.box_delta)?;
        let cls_delta =
            (!e2e).then(|| self.conv2d_inits(&format!("{p}.cls_delta"), &fdr.cls_delta)).transpose()?;
        let iou_delta =
            fdr.iou_delta.as_ref().map(|c| self.conv2d_inits(&format!("{p}.iou_delta"), c)).transpose()?;
        let one = self.f32_init(&format!("{p}.one"), &[], &[1.0]);
        let mut steps = Vec::with_capacity(fdr.loops);
        for (k, st) in fdr.steps.items().iter().enumerate() {
            let g_w = self.weight(&format!("{p}.step{k}.step_gamma"), &st.step_gamma)?;
            let g_f32 = self.cast_if_half(&format!("{p}.step{k}.gamma_f32"), &g_w, DataType::Float);
            let g_th = self.op("Tanh", &format!("{p}.step{k}.tanh"), &[&g_f32]);
            let g_sc = self.add(&format!("{p}.step{k}.scale"), &g_th, &one);
            let g_4d = self.reshape(&format!("{p}.step{k}.scale_4d"), &g_sc, &[1, fdr.c_box as i64, 1, 1]);
            let b_w = self.weight(&format!("{p}.step{k}.bias"), &st.bias)?;
            let b_f32 = self.cast_if_half(&format!("{p}.step{k}.bias_f32"), &b_w, DataType::Float);
            let b_4d = self.reshape(&format!("{p}.step{k}.bias_4d"), &b_f32, &[1, fdr.c_box as i64, 1, 1]);
            steps.push((g_4d, b_4d));
        }
        let bins_data: Vec<f32> = (0..fdr.reg_max).map(|r| r as f32 / (fdr.reg_max - 1) as f32).collect();
        let bins_norm = self.f32_init(&format!("{p}.bins_norm"), &[1, 1, fdr.reg_max, 1], &bins_data);
        let inv_log_r = self.f32_init(&format!("{p}.inv_log_r"), &[], &[-1.0f32 / (fdr.reg_max as f32).ln()]);
        let zero_f32 = self.f32_init(&format!("{p}.zero"), &[], &[0.0]);
        let edge_scale = fdr
            .edge_in
            .as_ref()
            .map(|_| self.f32_init(&format!("{p}.edge_scale"), &[], &[(fdr.reg_max - 1) as f32]));
        Ok(FdrOnnxInits {
            loops: fdr.loops,
            reg_max: fdr.reg_max,
            c_edge: fdr.c_edge,
            in_proj,
            cls_proj,
            edge_in,
            edge_proj,
            dw_conv,
            box_delta,
            cls_delta,
            iou_delta,
            steps,
            bins_norm,
            inv_log_r,
            zero_f32,
            one_f32: one,
            edge_scale,
        })
    }

    fn refine_fdr_level(
        &mut self,
        tag: &str,
        inits: &FdrOnnxInits,
        feat: &str,
        cls_feat: &str,
        head: &mut HeadNames,
    ) -> Result<()> {
        let cls_ctx = inits
            .cls_proj
            .as_ref()
            .map(|init| self.conv2d_with_inits(&format!("{tag}.cls_proj"), init, cls_feat));
        let shape = self.op("Shape", &format!("{tag}.feat_shape"), &[feat]);
        let (z0, z1, z2, z4, c8) = (
            self.i64_const(&[0], false),
            self.i64_const(&[1], false),
            self.i64_const(&[2], false),
            self.i64_const(&[4], false),
            self.i64_const(&[8], false),
        );
        let b_dim = self.op("Slice", &format!("{tag}.b_dim"), &[&shape, &z0, &z1]);
        let hw_dim = self.op("Slice", &format!("{tag}.hw_dim"), &[&shape, &z2, &z4]);
        let sum_shape = self.concat(&format!("{tag}.sum_shape"), &[&b_dim, &c8, &hw_dim], 0);
        let edge_ctx = inits.edge_in.as_ref().map(|ei| {
            let ef = self.conv2d_with_inits(&format!("{tag}.edge_in"), ei, feat);
            self.prepare_fdr_edge_level(tag, &ef, &shape, &b_dim, inits.c_edge)
        });
        for k in 0..inits.loops {
            let sp = format!("{tag}.k{k}");
            let bx_f32 = self.cast_if_half(&format!("{sp}.bx_f32"), &head.boxes, DataType::Float);
            let l4 = self.reshape(&format!("{sp}.l4"), &bx_f32, &[0, 4, inits.reg_max as i64, -1]);
            let prob = self.softmax(&format!("{sp}.prob"), &l4, 2);
            let log_p = self.log_softmax(&format!("{sp}.log_p"), &l4, 2);
            let pw = self.mul(&format!("{sp}.pw"), &prob, &inits.bins_norm);
            let dist = self.reduce_sum(&format!("{sp}.dist"), &pw, &[2], false);
            let p_pos = self.op("Greater", &format!("{sp}.p_pos"), &[&prob, &inits.zero_f32]);
            let safe_log_p =
                self.op("Where", &format!("{sp}.safe_log_p"), &[&p_pos, &log_p, &inits.zero_f32]);
            let pl = self.mul(&format!("{sp}.pl"), &prob, &safe_log_p);
            let ent_raw = self.reduce_sum(&format!("{sp}.ent_raw"), &pl, &[2], false);
            let ent = self.mul(&format!("{sp}.ent"), &ent_raw, &inits.inv_log_r);
            let sum_flat = self.concat(&format!("{sp}.sum_flat"), &[&dist, &ent], 1);
            let sum_4d = self.op("Reshape", &format!("{sp}.sum_4d"), &[&sum_flat, &sum_shape]);
            let sum_in = self.cast_if_half(&format!("{sp}.sum_in"), &sum_4d, DataType::Float16);
            let inp = self.concat(&format!("{sp}.inp"), &[feat, &sum_in], 1);
            let mut h = self.conv2d_with_inits(&format!("{sp}.in_proj"), &inits.in_proj, &inp);
            if let Some(cc) = &cls_ctx {
                h = self.add(&format!("{sp}.cls_ctx_add"), &h, cc);
            }
            if let (Some(ec), Some(ep), Some(sc)) = (&edge_ctx, &inits.edge_proj, &inits.edge_scale) {
                let sampled = self.fdr_edge_sample_step(&sp, ec, &dist, sc, &inits.zero_f32, &inits.one_f32);
                let edge_delta = self.conv2d_with_inits(&format!("{sp}.edge_proj"), ep, &sampled);
                h = self.add(&format!("{sp}.edge_add"), &h, &edge_delta);
            }
            let h = self.act(&format!("{sp}.in_act"), folo_nn::Activation::Silu, &h)?;
            let h = self.conv2d_with_inits(&format!("{sp}.dw"), &inits.dw_conv, &h);
            let h_f32 = self.cast_if_half(&format!("{sp}.h_f32"), &h, DataType::Float);
            let h_sc = self.mul(&format!("{sp}.film_mul"), &h_f32, &inits.steps[k].0);
            let h_sh = self.add(&format!("{sp}.film_add"), &h_sc, &inits.steps[k].1);
            let h_act = self.act(&format!("{sp}.film_act"), folo_nn::Activation::Silu, &h_sh)?;
            let h_mod = self.cast_if_half(&format!("{sp}.h_mod"), &h_act, DataType::Float16);

            let mut refine = |name: &str, init: &ConvInit, value: &mut String| {
                let delta = self.conv2d_with_inits(&format!("{sp}.d_{name}"), init, &h_mod);
                *value = self.add(&format!("{sp}.{name}_add"), value, &delta);
            };
            refine("bx", &inits.box_delta, &mut head.boxes);
            if let Some(init) = &inits.cls_delta {
                refine("cls", init, &mut head.classes);
            }
            if let (Some(init), Some(value)) = (&inits.iou_delta, &mut head.iou) {
                refine("iou", init, value);
            }
        }
        Ok(())
    }

    pub(super) fn head_v2(
        &mut self,
        m: &FoloV2Model,
        feats: &[String; 3],
        are_outputs: bool,
    ) -> Result<HeadNames> {
        let h = &m.head;
        if h.sparse.is_some() {
            return Err(Error::Unsupported(
                "ONNX export: SparseQueryRefiner (sparse_refine_k > 0) is not yet supported in ONNX opset 17"
                    .into(),
            ));
        }
        let ((r4, nc), e2e) =
            (((4 * h.reg_max) as i64, h.num_classes as i64), m.head_mode() == HeadMode::O2o);
        let fdr_inits = h.fdr.as_ref().map(|f| self.prepare_fdr_inits(f, e2e)).transpose()?;
        let (mut boxes, mut classes, mut ious) = (vec![], vec![], vec![]);
        for (i, ((l, name), x)) in h.levels.iter().zip(LEVELS).zip(feats).enumerate() {
            let (bp, bb) = (format!("head.box.{name}"), &l.box_branch);
            let y = self.ws_qarep(&format!("{bp}.conv0"), &bb.conv0, x)?;
            let feat = self.ws_qarep(&format!("{bp}.conv1"), &bb.conv1, &y)?;
            let bx = self.conv2d(&format!("{bp}.out"), &bb.out, &feat)?;
            let iou =
                bb.iou_out.as_ref().map(|m| self.conv2d(&format!("{bp}.iou_out"), m, &feat)).transpose()?;
            let mut flatten_boxes = |g: &mut Graph, boxes_raw: &str, iou: Option<&str>| {
                boxes.push(g.reshape(&format!("{bp}.flat"), boxes_raw, &[0, r4, -1]));
                if let Some(iou) = iou {
                    ious.push(g.reshape(&format!("{bp}.iou_flat"), iou, &[0, 1, -1]));
                }
            };
            // Legacy graphs flatten the boxes before classification. FDR must first refine
            // them using the class features, so only that path defers the Reshapes.
            if fdr_inits.is_none() {
                flatten_boxes(self, &bx, iou.as_deref());
            }
            let (cp, classes_raw, cls_feat) = if e2e {
                let ol = &h.o2o_cls.as_ref().expect("o2o branch")[i];
                let op = format!("head.o2o.{name}");
                let (logits, feat) = self.cls_branch_v2(&format!("{op}.cls"), &ol.cls_branch, x)?;
                let out = self.peak_suppress(&format!("{op}.suppress"), &ol.suppress, &logits, &feat)?;
                (op, out, feat)
            } else {
                let cp = format!("head.cls.{name}");
                let (logits, feat) = self.cls_branch_v2(&cp, &l.cls_branch, x)?;
                (cp, logits, feat)
            };
            let mut head = HeadNames { boxes: bx, classes: classes_raw, iou };
            if let Some(inits) = &fdr_inits {
                self.refine_fdr_level(&format!("head.fdr.{name}"), inits, &feat, &cls_feat, &mut head)?;
                flatten_boxes(self, &head.boxes, head.iou.as_deref());
            }
            classes.push(self.reshape(&format!("{cp}.flat"), &head.classes, &[0, nc, -1]));
        }
        Ok(self.concat_head(are_outputs, &boxes, &classes, h.has_iou_head.then_some(ious.as_slice())))
    }
}

struct FdrOnnxInits {
    loops: usize,
    reg_max: usize,
    c_edge: usize,
    in_proj: ConvInit,
    cls_proj: Option<ConvInit>,
    edge_in: Option<ConvInit>,
    edge_proj: Option<ConvInit>,
    dw_conv: ConvInit,
    box_delta: ConvInit,
    cls_delta: Option<ConvInit>,
    iou_delta: Option<ConvInit>,
    steps: Vec<(String, String)>,
    bins_norm: String,
    inv_log_r: String,
    zero_f32: String,
    one_f32: String,
    edge_scale: Option<String>,
}
