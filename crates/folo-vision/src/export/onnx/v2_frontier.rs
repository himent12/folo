//! ONNX opset-17 emission for FOLO v2 frontier extensions: [`AreaAttentionBlock`] (P4 `A2`) and
//! [`AifiBlock`] (P5 2-D sinusoidal-PE Transformer Encoder).

use folo_nn::LayerNorm;

use super::graph::Graph;
use super::proto::{AttrValue, DataType};
use crate::Result;
use crate::model::v2::{AifiBlock, AreaAttentionBlock};

/// Per-level dynamic coordinate & shape tensors for ONNX opset-17 `LoopedFdrHead` 4-edge bilinear sampling.
pub(super) struct FdrEdgeLevelCtx {
    ef_flat: String,
    x_f_flat: String,
    y_f_flat: String,
    x_i_flat: String,
    y_w_flat: String,
    w_sc: String,
    w_m1_i: String,
    h_m1_i: String,
    w_m1_f: String,
    h_m1_f: String,
    idx_expand_shape: String,
    out_5d_shape: String,
    out_4d_shape: String,
}

impl Graph {
    // Area attention and AIFI use different layouts but the same scaled dot-product readout.
    fn attention_f32(&mut self, p: &str, q: &str, kt: &str, v: &str, hd: usize) -> String {
        let scale = self.f32_init(&format!("{p}.scale"), &[], &[(hd as f64).powf(-0.5) as f32]);
        let scores = self.op("MatMul", &format!("{p}.scores"), &[q, kt]);
        let scaled = self.mul(&format!("{p}.scaled"), &scores, &scale);
        let weights = self.softmax(&format!("{p}.attn_w"), &scaled, -1);
        self.op("MatMul", &format!("{p}.attn_v"), &[&weights, v])
    }

    /// Emit `AreaAttentionBlock` (P4 `A2` with `DWConv7×7` PE and zero-init LayerScale `gamma1`/`gamma2`).
    ///
    /// Uses `Reshape([0, C, A, -1])` so both static and `DynamicAxes::ALL` graphs split any valid detector
    /// P4 feature map (`H, W` even ⇒ `H·W % 4 == 0`) into `areas` horizontal strips identically to Rust.
    pub(super) fn area_attention_block(
        &mut self,
        p: &str,
        aa: &AreaAttentionBlock,
        x: &str,
    ) -> Result<String> {
        if aa.channels == 0 || aa.heads == 0 || aa.areas == 0 || !aa.channels.is_multiple_of(aa.heads) {
            return Err(folo_nn::Error::Invalid(format!(
                "ONNX area_attention_block `{p}`: invalid channels={}, heads={}, areas={}",
                aa.channels, aa.heads, aa.areas
            ))
            .into());
        }
        let (c, heads, hd, a) = (aa.channels as i64, aa.heads as i64, aa.head_dim() as i64, aa.areas as i64);
        let qkv = self.conv(&format!("{p}.qkv"), &aa.qkv, x)?;
        let [q_sp, k_sp, v_sp] = self.split_n(&format!("{p}.qkv_split"), &qkv, &[c, c, c], 1);
        let x_shape = self.op("Shape", &format!("{p}.x_shape"), &[x]);

        // Attention in F32 over [B, A, heads, L, hd].
        let mut prep_qkv = |tag: &str, sp: &str, transpose_last: bool| -> String {
            let f = self.cast_if_half(&format!("{p}.{tag}_f32"), sp, DataType::Float);
            let r1 = self.reshape(&format!("{p}.{tag}_cal"), &f, &[0, c, a, -1]);
            let t1 = self.transpose(&format!("{p}.{tag}_acl"), &r1, &[0, 2, 1, 3]);
            let r2 = self.reshape(&format!("{p}.{tag}_5d"), &t1, &[0, a, heads, hd, -1]);
            if transpose_last { self.transpose(&format!("{p}.{tag}_5dt"), &r2, &[0, 1, 2, 4, 3]) } else { r2 }
        };
        let q5 = prep_qkv("q", &q_sp, true);
        let k5 = prep_qkv("k", &k_sp, false);
        let v5 = prep_qkv("v", &v_sp, true);

        let o5 = self.attention_f32(p, &q5, &k5, &v5, aa.head_dim());
        let o5t = self.transpose(&format!("{p}.o_5dt"), &o5, &[0, 1, 2, 4, 3]);
        let o_acl = self.reshape(&format!("{p}.o_acl"), &o5t, &[0, a, c, -1]);
        let o_cal = self.transpose(&format!("{p}.o_cal"), &o_acl, &[0, 2, 1, 3]);
        let attn_nchw = self.op("Reshape", &format!("{p}.attn_nchw"), &[&o_cal, &x_shape]);

        let pe = self.conv(&format!("{p}.pe"), &aa.pe, &v_sp)?;
        let pe_f32 = self.cast_if_half(&format!("{p}.pe_f32"), &pe, DataType::Float);
        let comb_f32 = self.add(&format!("{p}.comb"), &attn_nchw, &pe_f32);
        let comb = self.cast_if_half(&format!("{p}.comb_f16"), &comb_f32, DataType::Float16);
        let proj = self.conv(&format!("{p}.proj"), &aa.proj, &comb)?;

        let mid = self.layerscale_res_4d(p, "gamma1", &aa.gamma1, x, &proj, c)?;
        let f1 = self.conv(&format!("{p}.ffn1"), &aa.ffn1, &mid)?;
        let f2 = self.conv(&format!("{p}.ffn2"), &aa.ffn2, &f1)?;
        self.layerscale_res_4d(p, "gamma2", &aa.gamma2, &mid, &f2, c)
    }

    fn layerscale_res_4d(
        &mut self,
        p: &str,
        gname: &str,
        gamma: &folo_core::Tensor,
        x: &str,
        delta: &str,
        c: i64,
    ) -> Result<String> {
        let gw = self.weight(&format!("{p}.{gname}"), gamma)?;
        let gf = self.cast_if_half(&format!("{p}.{gname}_f32"), &gw, DataType::Float);
        let g4 = self.reshape(&format!("{p}.{gname}_4d"), &gf, &[1, c, 1, 1]);
        let xf = self.cast_if_half(&format!("{p}.{gname}_xf32"), x, DataType::Float);
        let df = self.cast_if_half(&format!("{p}.{gname}_df32"), delta, DataType::Float);
        let sc = self.mul(&format!("{p}.{gname}_mul"), &df, &g4);
        let sum = self.add(&format!("{p}.{gname}_add"), &xf, &sc);
        Ok(self.cast_if_half(&format!("{p}.{gname}_out"), &sum, DataType::Float16))
    }

    /// Emit dynamic ONNX opset-17 analytical 2-D sinusoidal PE `[1, H·W, C]` (`F32`) matching
    /// [`crate::model::v2::build_2d_sincos_pe_vec`] for any static or dynamic `(H, W)` (`channels` must be a
    /// positive multiple of 4).
    pub(super) fn aifi_2d_sincos_pe(&mut self, p: &str, x: &str, channels: usize) -> Result<String> {
        if channels == 0 || !channels.is_multiple_of(4) {
            return Err(folo_nn::Error::Invalid(format!(
                "ONNX aifi_2d_sincos_pe `{p}`: channels ({channels}) must be a positive multiple of 4"
            ))
            .into());
        }
        let pos_dim = channels / 4;
        let omega_vals: Vec<f32> =
            (0..pos_dim).map(|i| (1.0 / 10_000.0_f64.powf(i as f64 / pos_dim as f64)) as f32).collect();
        let omega = self.f32_init(&format!("{p}.omega"), &[1, 1, pos_dim], &omega_vals);

        let shape = self.op("Shape", &format!("{p}.shape"), &[x]);
        let (i2, i3, i4) =
            (self.i64_const(&[2], false), self.i64_const(&[3], false), self.i64_const(&[4], false));
        let h_1d = self.op("Slice", &format!("{p}.h_1d"), &[&shape, &i2, &i3]);
        let w_1d = self.op("Slice", &format!("{p}.w_1d"), &[&shape, &i3, &i4]);
        let empty = self.i64_const(&[], false);
        let h_sc = self.op("Reshape", &format!("{p}.h_sc"), &[&h_1d, &empty]);
        let w_sc = self.op("Reshape", &format!("{p}.w_sc"), &[&w_1d, &empty]);

        let zero = self.i64_const(&[0], true);
        let one = self.i64_const(&[1], true);
        let one_1d = self.i64_const(&[1], false);
        let hw1_shape = self.concat(&format!("{p}.hw1_shape"), &[&h_1d, &w_1d, &one_1d], 0);

        let xr = self.op("Range", &format!("{p}.x_range"), &[&zero, &w_sc, &one]);
        let yr = self.op("Range", &format!("{p}.y_range"), &[&zero, &h_sc, &one]);
        let xf = self.cast(&format!("{p}.x_f32"), &xr, DataType::Float);
        let yf = self.cast(&format!("{p}.y_f32"), &yr, DataType::Float);
        let x_row = self.reshape(&format!("{p}.x_row"), &xf, &[1, -1, 1]);
        let y_col = self.reshape(&format!("{p}.y_col"), &yf, &[-1, 1, 1]);
        let x_grid = self.op("Expand", &format!("{p}.x_grid"), &[&x_row, &hw1_shape]);
        let y_grid = self.op("Expand", &format!("{p}.y_grid"), &[&y_col, &hw1_shape]);

        let ax = self.mul(&format!("{p}.ang_x"), &x_grid, &omega);
        let ay = self.mul(&format!("{p}.ang_y"), &y_grid, &omega);
        let sx = self.op("Sin", &format!("{p}.sin_x"), &[&ax]);
        let cx = self.op("Cos", &format!("{p}.cos_x"), &[&ax]);
        let sy = self.op("Sin", &format!("{p}.sin_y"), &[&ay]);
        let cy = self.op("Cos", &format!("{p}.cos_y"), &[&ay]);
        let pe_hwc = self.concat(&format!("{p}.pe_hwc"), &[&sx, &cx, &sy, &cy], 2);
        Ok(self.reshape(&format!("{p}.pe"), &pe_hwc, &[1, -1, channels as i64]))
    }

    pub(super) fn layer_norm_f32(&mut self, p: &str, norm: &LayerNorm, x_f32: &str) -> Result<String> {
        let mean = self.reduce_mean(&format!("{p}.mean"), x_f32, &[-1], true);
        let diff = self.sub(&format!("{p}.diff"), x_f32, &mean);
        let sq = self.mul(&format!("{p}.sq"), &diff, &diff);
        let var = self.reduce_mean(&format!("{p}.var"), &sq, &[-1], true);
        let eps = self.f32_init(&format!("{p}.eps"), &[], &[norm.epsilon() as f32]);
        let var_e = self.add(&format!("{p}.var_eps"), &var, &eps);
        let std = self.op("Sqrt", &format!("{p}.std"), &[&var_e]);
        let mut y = self.div(&format!("{p}.norm"), &diff, &std);
        if let Some(w) = &norm.weight {
            let ww = self.weight(&format!("{p}.weight"), w)?;
            let wf = self.cast_if_half(&format!("{p}.w_f32"), &ww, DataType::Float);
            y = self.mul(&format!("{p}.scale"), &y, &wf);
        }
        if let Some(b) = &norm.bias {
            let bb = self.weight(&format!("{p}.bias"), b)?;
            let bf = self.cast_if_half(&format!("{p}.b_f32"), &bb, DataType::Float);
            y = self.add(&format!("{p}.shift"), &y, &bf);
        }
        Ok(y)
    }

    /// Emit one `AifiBlock` (Pre-Norm LayerNorm + 2-D sinusoidal PE attention + `2×` SiLU MLP + LayerScale).
    pub(super) fn aifi_block(&mut self, p: &str, blk: &AifiBlock, x: &str, pe: &str) -> Result<String> {
        let (c, heads, hd) = (blk.channels as i64, blk.heads as i64, blk.head_dim() as i64);
        let x_shape = self.op("Shape", &format!("{p}.x_shape"), &[x]);
        let x_f32 = self.cast_if_half(&format!("{p}.x_f32"), x, DataType::Float);
        let x_cn = self.reshape(&format!("{p}.x_cn"), &x_f32, &[0, c, -1]);
        let t0 = self.transpose(&format!("{p}.t0"), &x_cn, &[0, 2, 1]);

        let h1 = self.layer_norm_f32(&format!("{p}.norm1"), &blk.norm1, &t0)?;
        let qkv = self.linear_f32(p, ["qkv", "qkv_in", "qkv_f32"], &blk.qkv, &h1)?;
        let [q_raw, k_raw, v_raw] = self.split_n(&format!("{p}.qkv_split"), &qkv, &[c, c, c], 2);
        let q_pe = self.add(&format!("{p}.q_pe"), &q_raw, pe);
        let k_pe = self.add(&format!("{p}.k_pe"), &k_raw, pe);

        let mut to_heads = |tag: &str, t: &str| -> String {
            let r = self.reshape(&format!("{p}.{tag}_4d"), t, &[0, -1, heads, hd]);
            self.transpose(&format!("{p}.{tag}_bhnd"), &r, &[0, 2, 1, 3])
        };
        let q = to_heads("q", &q_pe);
        let k = to_heads("k", &k_pe);
        let v = to_heads("v", &v_raw);

        let kt = self.transpose(&format!("{p}.kt"), &k, &[0, 1, 3, 2]);
        let o4 = self.attention_f32(p, &q, &kt, &v, blk.head_dim());
        let o_bnhd = self.transpose(&format!("{p}.o_bnhd"), &o4, &[0, 2, 1, 3]);
        let o_bnc = self.reshape(&format!("{p}.o_bnc"), &o_bnhd, &[0, -1, c]);

        let proj = self.linear_f32(p, ["proj", "proj_in", "proj_f32"], &blk.proj, &o_bnc)?;
        let residual =
            |g: &mut Graph, i: usize, gamma: &folo_core::Tensor, x: &str, delta: &str| -> Result<String> {
                let weight = g.weight(&format!("{p}.gamma{i}"), gamma)?;
                let gain = g.cast_if_half(&format!("{p}.gamma{i}_f32"), &weight, DataType::Float);
                let gain = g.reshape(&format!("{p}.gamma{i}_3d"), &gain, &[1, 1, c]);
                let scaled = g.mul(&format!("{p}.sc{i}"), delta, &gain);
                Ok(g.add(&format!("{p}.res{i}"), x, &scaled))
            };
        let t1 = residual(self, 1, &blk.gamma1, &t0, &proj)?;

        let h2 = self.layer_norm_f32(&format!("{p}.norm2"), &blk.norm2, &t1)?;
        let f1_pre = self.linear_f32(p, ["ffn1", "ffn1_in", "ffn1_f32"], &blk.ffn1, &h2)?;
        let f1 = self.act(&format!("{p}.ffn_act"), folo_nn::Activation::Silu, &f1_pre)?;
        let f2 = self.linear_f32(p, ["ffn2", "ffn2_in", "ffn2_f32"], &blk.ffn2, &f1)?;
        let t2 = residual(self, 2, &blk.gamma2, &t1, &f2)?;

        let y_cn = self.transpose(&format!("{p}.y_cn"), &t2, &[0, 2, 1]);
        let y_f32 = self.op("Reshape", &format!("{p}.y_nchw"), &[&y_cn, &x_shape]);
        Ok(self.cast_if_half(&format!("{p}.out"), &y_f32, DataType::Float16))
    }

    /// Precompute per-level dynamic coordinate grids and `GatherElements` target shapes for ONNX opset-17
    /// 4-edge bilinear feature sampling (`fdr_edge_sample`).
    pub(super) fn prepare_fdr_edge_level(
        &mut self,
        p: &str,
        edge_feat: &str,
        feat_shape: &str,
        b_dim: &str,
        c_edge: usize,
    ) -> FdrEdgeLevelCtx {
        let ce = c_edge as i64;
        let ef_f32 = self.cast_if_half(&format!("{p}.ef_f32"), edge_feat, DataType::Float);
        let ef_flat = self.reshape(&format!("{p}.ef_flat"), &ef_f32, &[0, ce, -1]);

        let (i2, i3, i4, empty) = (
            self.i64_const(&[2], false),
            self.i64_const(&[3], false),
            self.i64_const(&[4], false),
            self.i64_const(&[], false),
        );
        let h_1d = self.op("Slice", &format!("{p}.eh_1d"), &[feat_shape, &i2, &i3]);
        let w_1d = self.op("Slice", &format!("{p}.ew_1d"), &[feat_shape, &i3, &i4]);
        let h_sc = self.op("Reshape", &format!("{p}.eh_sc"), &[&h_1d, &empty]);
        let w_sc = self.op("Reshape", &format!("{p}.ew_sc"), &[&w_1d, &empty]);

        let zero_i = self.i64_const(&[0], true);
        let one_i = self.i64_const(&[1], true);
        let h_m1_i = self.sub(&format!("{p}.eh_m1_i"), &h_sc, &one_i);
        let w_m1_i = self.sub(&format!("{p}.ew_m1_i"), &w_sc, &one_i);
        let h_m1_f = self.cast(&format!("{p}.eh_m1_f"), &h_m1_i, DataType::Float);
        let w_m1_f = self.cast(&format!("{p}.ew_m1_f"), &w_m1_i, DataType::Float);

        let xr = self.op("Range", &format!("{p}.ex_range"), &[&zero_i, &w_sc, &one_i]);
        let yr = self.op("Range", &format!("{p}.ey_range"), &[&zero_i, &h_sc, &one_i]);
        let hw_shape = self.concat(&format!("{p}.ehw_shape"), &[&h_1d, &w_1d], 0);
        let x_row = self.reshape(&format!("{p}.ex_row"), &xr, &[1, -1]);
        let y_col = self.reshape(&format!("{p}.ey_col"), &yr, &[-1, 1]);
        let x_2d = self.op("Expand", &format!("{p}.ex_2d"), &[&x_row, &hw_shape]);
        let y_2d = self.op("Expand", &format!("{p}.ey_2d"), &[&y_col, &hw_shape]);
        let x_i_flat = self.reshape(&format!("{p}.ex_i_flat"), &x_2d, &[1, 1, -1]);
        let y_i_flat = self.reshape(&format!("{p}.ey_i_flat"), &y_2d, &[1, 1, -1]);
        let x_f_flat = self.cast(&format!("{p}.ex_f_flat"), &x_i_flat, DataType::Float);
        let y_f_flat = self.cast(&format!("{p}.ey_f_flat"), &y_i_flat, DataType::Float);
        let y_w_flat = self.mul(&format!("{p}.ey_w_flat"), &y_i_flat, &w_sc);

        let ce_1d = self.i64_const(&[ce], false);
        let ce4_1d = self.i64_const(&[4 * ce], false);
        let four_1d = self.i64_const(&[4], false);
        let hw_1d = self.mul(&format!("{p}.ehw_1d"), &h_1d, &w_1d);
        let hw4_1d = self.mul(&format!("{p}.ehw4_1d"), &hw_1d, &four_1d);
        let idx_expand_shape = self.concat(&format!("{p}.eidx_shape"), &[b_dim, &ce_1d, &hw4_1d], 0);
        let out_5d_shape =
            self.concat(&format!("{p}.eo5_shape"), &[b_dim, &ce_1d, &four_1d, &h_1d, &w_1d], 0);
        let out_4d_shape = self.concat(&format!("{p}.eo4_shape"), &[b_dim, &ce4_1d, &h_1d, &w_1d], 0);

        FdrEdgeLevelCtx {
            ef_flat,
            x_f_flat,
            y_f_flat,
            x_i_flat,
            y_w_flat,
            w_sc,
            w_m1_i,
            h_m1_i,
            w_m1_f,
            h_m1_f,
            idx_expand_shape,
            out_5d_shape,
            out_4d_shape,
        }
    }

    /// Emit one FDR step's 4-edge bilinear feature sample `[B, 4·C_e, H, W]` in `F32` (cast to `Float16` if half)
    /// from `dist_norm: [B, 4, HW]` (`F32`) using universal ONNX opset-17 `Clip` + `Floor` + `GatherElements`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fdr_edge_sample_step(
        &mut self,
        sp: &str,
        ctx: &FdrEdgeLevelCtx,
        dist_norm: &str,
        edge_scale: &str,
        zero_f32: &str,
        one_f32: &str,
    ) -> String {
        let dist_px = self.mul(&format!("{sp}.edge_dist_px"), dist_norm, edge_scale);
        let [d_l, d_t, d_r, d_b] = self.split_n(&format!("{sp}.edge_split"), &dist_px, &[1, 1, 1, 1], 1);
        let one_i = self.i64_const(&[1], true);

        let mut side_taps = |tag: &str, d: &str, horiz: bool, minus: bool| -> (String, String, String) {
            let base = if horiz { &ctx.x_f_flat } else { &ctx.y_f_flat };
            let raw = if minus {
                self.sub(&format!("{sp}.e_{tag}_raw"), base, d)
            } else {
                self.add(&format!("{sp}.e_{tag}_raw"), base, d)
            };
            let max_f = if horiz { &ctx.w_m1_f } else { &ctx.h_m1_f };
            let max_i = if horiz { &ctx.w_m1_i } else { &ctx.h_m1_i };
            let u = self.op("Clip", &format!("{sp}.e_{tag}_u"), &[&raw, zero_f32, max_f]);
            let c0_f = self.op("Floor", &format!("{sp}.e_{tag}_c0f"), &[&u]);
            let w1 = self.sub(&format!("{sp}.e_{tag}_w1"), &u, &c0_f);
            let c0 = self.cast(&format!("{sp}.e_{tag}_c0"), &c0_f, DataType::Int64);
            let c0_p1 = self.add(&format!("{sp}.e_{tag}_c0p1"), &c0, &one_i);
            let c1 = self.op("Min", &format!("{sp}.e_{tag}_c1"), &[&c0_p1, max_i]);
            let (p0, p1) = if horiz {
                (
                    self.add(&format!("{sp}.e_{tag}_p0"), &ctx.y_w_flat, &c0),
                    self.add(&format!("{sp}.e_{tag}_p1"), &ctx.y_w_flat, &c1),
                )
            } else {
                let r0 = self.mul(&format!("{sp}.e_{tag}_r0"), &c0, &ctx.w_sc);
                let r1 = self.mul(&format!("{sp}.e_{tag}_r1"), &c1, &ctx.w_sc);
                (
                    self.add(&format!("{sp}.e_{tag}_p0"), &r0, &ctx.x_i_flat),
                    self.add(&format!("{sp}.e_{tag}_p1"), &r1, &ctx.x_i_flat),
                )
            };
            (p0, p1, w1)
        };

        let (p0_l, p1_l, w1_l) = side_taps("l", &d_l, true, true);
        let (p0_t, p1_t, w1_t) = side_taps("t", &d_t, false, true);
        let (p0_r, p1_r, w1_r) = side_taps("r", &d_r, true, false);
        let (p0_b, p1_b, w1_b) = side_taps("b", &d_b, false, false);

        let p0_cat = self.concat(&format!("{sp}.edge_p0_cat"), &[&p0_l, &p0_t, &p0_r, &p0_b], 2);
        let p1_cat = self.concat(&format!("{sp}.edge_p1_cat"), &[&p1_l, &p1_t, &p1_r, &p1_b], 2);
        let w1_cat = self.concat(&format!("{sp}.edge_w1_cat"), &[&w1_l, &w1_t, &w1_r, &w1_b], 2);
        let w0_cat = self.sub(&format!("{sp}.edge_w0_cat"), one_f32, &w1_cat);

        let p0_exp = self.op("Expand", &format!("{sp}.edge_p0_exp"), &[&p0_cat, &ctx.idx_expand_shape]);
        let p1_exp = self.op("Expand", &format!("{sp}.edge_p1_exp"), &[&p1_cat, &ctx.idx_expand_shape]);
        let v0 = self.node(
            "GatherElements",
            &format!("{sp}.edge_v0"),
            &[&ctx.ef_flat, &p0_exp],
            &[("axis", AttrValue::Int(2))],
        );
        let v1 = self.node(
            "GatherElements",
            &format!("{sp}.edge_v1"),
            &[&ctx.ef_flat, &p1_exp],
            &[("axis", AttrValue::Int(2))],
        );
        let t0 = self.mul(&format!("{sp}.edge_t0"), &w0_cat, &v0);
        let t1 = self.mul(&format!("{sp}.edge_t1"), &w1_cat, &v1);
        let lerp = self.add(&format!("{sp}.edge_lerp"), &t0, &t1);
        let l5 = self.op("Reshape", &format!("{sp}.edge_l5"), &[&lerp, &ctx.out_5d_shape]);
        let l5t = self.transpose(&format!("{sp}.edge_l5t"), &l5, &[0, 2, 1, 3, 4]);
        let out_f32 = self.op("Reshape", &format!("{sp}.edge_out_f32"), &[&l5t, &ctx.out_4d_shape]);
        self.cast_if_half(&format!("{sp}.edge_out"), &out_f32, DataType::Float16)
    }
}
