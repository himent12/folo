//! Terms of the opt-in ViT + STA and ConvNeXt backbones.

use super::{ModelStats, add, mul, mul3};
use crate::model::v2::{ConvNeXtSpec, VitBackboneSpec, resolve_window_grid};

impl ModelStats {
    pub(super) fn vit_sta_backbone(
        &mut self,
        spec: VitBackboneSpec,
        in_ch: usize,
        [c_p2, c_p3, c_p4, c_p5]: [usize; 4],
        imgsz: usize,
        grad_checkpoint: bool,
    ) {
        let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
        let g = imgsz / spec.patch_size;
        let dim = spec.dim;
        let toks = g.saturating_mul(g).saturating_add(spec.num_register_tokens);
        self.conv2d_bias(in_ch, dim, spec.patch_size, g);
        let pos_elems = mul3(spec.base_grid as u64, spec.base_grid as u64, dim as u64);
        let reg_elems = mul(spec.num_register_tokens as u64, dim as u64);
        self.add_params(0, add(add(pos_elems, reg_elems), mul(dim as u64, 2)), pos_elems.max(dim as u64), 0);
        let hidden = dim * spec.mlp_ratio;
        let f32_tok = mul3(toks as u64, dim as u64, 4);
        let (wh, ww) = resolve_window_grid(g, g, spec.window_size);
        let win_padded = !g.is_multiple_of(wh) || !g.is_multiple_of(ww);
        let windows = g.div_ceil(wh.max(1)).saturating_mul(g.div_ceil(ww.max(1)));
        let first_pad_blk = (0..spec.depth).find(|&i| !spec.is_global_layer(i));
        let (pad_tr, pad_ev, pad_one) = if win_padded {
            let nw = g.div_ceil(wh).saturating_mul(g.div_ceil(ww)) as u64;
            let sw = wh.saturating_mul(ww).saturating_add(spec.num_register_tokens) as u64;
            let attn_e = mul3(mul(nw, spec.heads as u64), sw, sw);
            let pad_qkv = mul3(mul(nw, sw).saturating_sub(toks as u64), (3 * dim) as u64, self.elem());
            let probs_b = mul(attn_e, if self.amp { 6 } else { 4 });
            let one = mul(attn_e, 4).max(mul3(mul(nw, sw), (3 * dim) as u64, self.elem()));
            (add(probs_b, mul(pad_qkv, 2)), mul(attn_e, 4), one)
        } else {
            (0, 0, 0)
        };
        for block_idx in 0..spec.depth {
            let full = !grad_checkpoint || block_idx == 0;
            self.add_params(0, mul(dim as u64, 6), dim as u64, 0);
            // Per-block checkpointing retains only the block boundary input (plus upstream grad
            // headroom) while one block rematerializes at a time; params and eval cost are unchanged.
            self.add_act(mul(f32_tok, if full { 8 } else { 2 }), mul(f32_tok, 4), f32_tok);
            if win_padded && !spec.is_global_layer(block_idx) {
                let pad_full = !grad_checkpoint || first_pad_blk == Some(block_idx);
                self.add_act(if pad_full { pad_tr } else { 0 }, pad_ev, pad_one);
            }
            if spec.is_global_layer(block_idx) {
                self.attention(1, toks, dim);
            } else {
                self.attention(windows, wh.saturating_mul(ww).saturating_add(spec.num_register_tokens), dim);
            }
            self.linear_bias_inner(dim, 3 * dim, toks, full);
            self.linear_bias_inner(dim, dim, toks, full);
            self.linear_bias_inner(dim, hidden, toks, full);
            self.linear_bias_inner(hidden, dim, toks, full);
        }
        let [cs4, cs8, cs16] = spec.sta_channels;
        self.conv(in_ch, cs4, 3, 1, h2);
        self.conv(cs4, cs4, 3, 1, h4);
        self.conv(cs4, cs8, 3, 1, h8);
        self.conv(cs8, cs16, 3, 1, h16);
        self.pw(cs4, c_p2, h4);
        // Upsampled ViT P3 tap and STA channel concatenations (significant on dim=768/1024 backbones).
        self.add_cat(dim, h8);
        self.add_cat(dim + cs8, h8);
        self.pw(dim + cs8, c_p3, h8);
        self.add_cat(dim + cs16, h16);
        self.pw(dim + cs16, c_p4, h16);
        self.conv(dim, dim, 3, dim, h32);
        self.pw(dim, c_p5, h32);
    }

    /// Rich-STA blocks (`dw 5×5`, `1×1` to `2·c`, `1×1` back) and the gated stride-4 to stride-8 injection.
    pub(super) fn rich_sta(&mut self, [c4, c8, c16]: [usize; 3], imgsz: usize) {
        for (c, h) in [(c4, imgsz / 4), (c8, imgsz / 8), (c16, imgsz / 16)] {
            self.conv(c, c, 5, c, h);
            self.pw(c, 2 * c, h);
            self.pw(2 * c, c, h);
            self.scaled_residual(c, h);
        }
        let h = imgsz / 8;
        self.add_cat(4 * c4, h);
        self.pw(4 * c4, c8, h);
        self.conv2d_bias(c8, c8, 1, h);
        // Sigmoid gate and its product with the detail.
        let map = self.sq_bytes(c8, h);
        self.add_act(mul(map, 4), mul(map, 2), map);
        self.scaled_residual(c8, h);
    }

    crate::short_fns!(
        fn scaled_residual(&mut self, c: usize, h: usize) => { self.add_params(0, c as u64, c as u64, 0); let f32_map = mul(mul3(c as u64, h as u64, h as u64), 4); self.add_act(mul(f32_map, 4), mul(f32_map, 2), f32_map); } => "`x + gamma ⊙ delta` on a `c × h × h` map: `gamma`, and `F32` operands and results with their gradients.";
    );

    pub(super) fn convnext_backbone(
        &mut self,
        spec: ConvNeXtSpec,
        in_ch: usize,
        out: [usize; 4],
        imgsz: usize,
        grad_checkpoint: bool,
    ) {
        let d = spec.dims;
        self.conv2d_bias(in_ch, d[0], 4, imgsz / 4);
        self.layer_norm_tokens(d[0], imgsz / 4);
        for (k, (&dim, &out_c)) in d.iter().zip(&out).enumerate() {
            let h = imgsz >> (k + 2);
            for j in 0..spec.depths[k] {
                self.convnext_block(dim, h, !grad_checkpoint || j == 0);
            }
            // The LayerNorm of the next downsampler (or the final one) also feeds the lateral.
            self.layer_norm_tokens(dim, h);
            self.pw(dim, out_c, h);
            if let Some(&next) = d.get(k + 1) {
                self.conv2d_bias(dim, next, 2, h / 2);
            }
        }
    }

    crate::short_fns!(
        fn layer_norm_tokens(&mut self, c: usize, h: usize) => { self.add_params(0, mul(c as u64, 2), c as u64, 0); let elems = mul3(c as u64, h as u64, h as u64); let f32_tok = mul(elems, 4); self.add_act(add(mul(f32_tok, 3), mul(elems, self.elem())), mul(f32_tok, 2), f32_tok); } => "LayerNorm parameters, and the `F32` tokens and the NCHW copy on either side of it.";
    );

    /// One ConvNeXt block. With checkpointing only the first block of a stage counts in `full`: it stands for the
    /// block that is recomputed at any one time, and the others keep their `F32` input.
    fn convnext_block(&mut self, dim: usize, h: usize, full: bool) {
        let toks = h.saturating_mul(h);
        let dw = mul(dim as u64, 49);
        // Depthwise weight and bias, LayerNorm weight and bias, LayerScale.
        self.add_params(dw, mul(dim as u64, 4), dw, 0);
        self.push_conv(dim, dim, 7, dim, h);
        let f32_tok = mul3(toks as u64, dim as u64, 4);
        self.add_act(mul(f32_tok, if full { 8 } else { 2 }), mul(f32_tok, 4), f32_tok);
        self.linear_bias_inner(dim, 4 * dim, toks, full);
        self.linear_bias_inner(4 * dim, dim, toks, full);
    }
}
