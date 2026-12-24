//! ONNX opset-17 emission for FOLO v2 frontier extensions: [`AreaAttentionBlock`] (P4 `A2`) and
//! [`AifiBlock`] (P5 2-D sinusoidal-PE Transformer Encoder).

use folo_nn::LayerNorm;

use super::graph::{Graph, attrs, ints};
use super::proto::{AttrValue, DataType};
use crate::Result;
use crate::model::v2::{AifiBlock, AreaAttentionBlock};

impl Graph {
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

        let scale = self.f32_init(&format!("{p}.scale"), &[], &[(aa.head_dim() as f64).powf(-0.5) as f32]);
        let scores = self.op("MatMul", &format!("{p}.scores"), &[&q5, &k5]);
        let scaled = self.mul(&format!("{p}.scaled"), &scores, &scale);
        let attn_w = self.softmax(&format!("{p}.attn_w"), &scaled, -1);
        let o5 = self.op("MatMul", &format!("{p}.attn_v"), &[&attn_w, &v5]);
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

    fn layer_norm_f32(&mut self, p: &str, norm: &LayerNorm, x_f32: &str) -> Result<String> {
        let mean = self.node(
            "ReduceMean",
            &format!("{p}.mean"),
            &[x_f32],
            attrs([("axes", ints(&[-1])), ("keepdims", AttrValue::Int(1))]),
        );
        let diff = self.sub(&format!("{p}.diff"), x_f32, &mean);
        let sq = self.mul(&format!("{p}.sq"), &diff, &diff);
        let var = self.node(
            "ReduceMean",
            &format!("{p}.var"),
            &[&sq],
            attrs([("axes", ints(&[-1])), ("keepdims", AttrValue::Int(1))]),
        );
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
        let qkv = self.linear_f32(
            &format!("{p}.qkv"),
            &blk.qkv,
            &h1,
            &format!("{p}.qkv_in"),
            &format!("{p}.qkv_f32"),
        )?;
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
        let scale = self.f32_init(&format!("{p}.scale"), &[], &[(blk.head_dim() as f64).powf(-0.5) as f32]);
        let scores = self.op("MatMul", &format!("{p}.scores"), &[&q, &kt]);
        let scaled = self.mul(&format!("{p}.scaled"), &scores, &scale);
        let attn_w = self.softmax(&format!("{p}.attn_w"), &scaled, -1);
        let o4 = self.op("MatMul", &format!("{p}.attn_v"), &[&attn_w, &v]);
        let o_bnhd = self.transpose(&format!("{p}.o_bnhd"), &o4, &[0, 2, 1, 3]);
        let o_bnc = self.reshape(&format!("{p}.o_bnc"), &o_bnhd, &[0, -1, c]);

        let proj = self.linear_f32(
            &format!("{p}.proj"),
            &blk.proj,
            &o_bnc,
            &format!("{p}.proj_in"),
            &format!("{p}.proj_f32"),
        )?;
        let g1w = self.weight(&format!("{p}.gamma1"), &blk.gamma1)?;
        let g1f = self.cast_if_half(&format!("{p}.gamma1_f32"), &g1w, DataType::Float);
        let g1_3d = self.reshape(&format!("{p}.gamma1_3d"), &g1f, &[1, 1, c]);
        let sc1 = self.mul(&format!("{p}.sc1"), &proj, &g1_3d);
        let t1 = self.add(&format!("{p}.res1"), &t0, &sc1);

        let h2 = self.layer_norm_f32(&format!("{p}.norm2"), &blk.norm2, &t1)?;
        let f1_pre = self.linear_f32(
            &format!("{p}.ffn1"),
            &blk.ffn1,
            &h2,
            &format!("{p}.ffn1_in"),
            &format!("{p}.ffn1_f32"),
        )?;
        let f1 = self.act(&format!("{p}.ffn_act"), folo_nn::Activation::Silu, &f1_pre)?;
        let f2 = self.linear_f32(
            &format!("{p}.ffn2"),
            &blk.ffn2,
            &f1,
            &format!("{p}.ffn2_in"),
            &format!("{p}.ffn2_f32"),
        )?;
        let g2w = self.weight(&format!("{p}.gamma2"), &blk.gamma2)?;
        let g2f = self.cast_if_half(&format!("{p}.gamma2_f32"), &g2w, DataType::Float);
        let g2_3d = self.reshape(&format!("{p}.gamma2_3d"), &g2f, &[1, 1, c]);
        let sc2 = self.mul(&format!("{p}.sc2"), &f2, &g2_3d);
        let t2 = self.add(&format!("{p}.res2"), &t1, &sc2);

        let y_cn = self.transpose(&format!("{p}.y_cn"), &t2, &[0, 2, 1]);
        let y_f32 = self.op("Reshape", &format!("{p}.y_nchw"), &[&y_cn, &x_shape]);
        Ok(self.cast_if_half(&format!("{p}.out"), &y_f32, DataType::Float16))
    }
}
