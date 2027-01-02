//! Building blocks for [`super::DiTWorldModel`]: SwiGLU feed-forward network ([`SwiGluFfn`]),
//! AdaLN-Zero + 2-D RoPE Transformer block ([`DiTBlock`]), and token-pooled auxiliary symlog reward
//! & terminal (`done`) head ([`DiTRewardDoneHead`]).

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{
    AdaLNZero, DiffMultiHeadAttention, DiffMultiHeadAttentionConfig, Forward, KvCache, LayerNorm, Linear,
    ManifoldHyperConnect, ManifoldHyperConnectConfig, Module, MultiHeadAttention, MultiHeadAttentionConfig,
    RoPE, RoPE2d,
};

use super::super::blocks::max_reduce_safe;
use super::super::{fused_ops, match_dtype, match_dtype_into, project_reward_done, world_to_nn_err};
use crate::error::{Result, WorldError, pub_accessors};

folo_data::data_structs! {
    /// Bias-free SwiGLU feed-forward network (`w_down(silu(gate) * up)` with fused `w_gate_up`).
    ///
    /// Tensor names: `w_gate_up.weight`, `w_down.weight`.
    @bare SwiGluFfn {
        pub w_gate_up: Linear => "Fused gate and value projection `Linear(dim, 2 * hidden_dim, bias = false)`.",
        pub w_down: Linear => "Output projection `Linear(hidden_dim, dim, bias = false)`.",
        dim: usize,
        hidden_dim: usize,
    }
}

impl SwiGluFfn {
    /// Construct a [`SwiGluFfn`] with embedding width `dim` and SwiGLU inner width `hidden_dim`.
    pub fn new(dim: usize, hidden_dim: usize, rng: &mut Rng) -> Result<Self> {
        invalid_if!(
            dim == 0 || hidden_dim == 0,
            "SwiGluFfn: dim ({dim}) and hidden_dim ({hidden_dim}) must be > 0"
        );
        let two_hidden = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| WorldError::Invalid("SwiGluFfn: 2 * hidden_dim overflow".into()))?;
        let w_gate_up = Linear::new(dim, two_hidden, false, rng);
        let w_down = Linear::new(hidden_dim, dim, false, rng);
        Ok(Self { w_gate_up, w_down, dim, hidden_dim })
    }

    pub_accessors! {
        const dim(&self) -> usize => self.dim => "Embedding width `D`.";
        const hidden_dim(&self) -> usize => self.hidden_dim => "Inner SwiGLU width `H`.";
    }

    /// Apply SwiGLU to `x` (`[..., dim] -> [..., dim]`).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        invalid_if!(x.rank() < 2, "SwiGluFfn: expected rank >= 2 input, got {:?}", x.dims());
        #[cfg(not(target_arch = "wasm32"))]
        if self.w_gate_up.bias.is_none()
            && self.w_down.bias.is_none()
            && let Some(out) = folo_core::cpu::try_swiglu_ffn(x, &self.w_gate_up.weight, &self.w_down.weight)?
        {
            return Ok(out);
        }
        let proj = self.w_gate_up.forward(x)?;
        let h = proj.swiglu_split()?;
        drop(proj);
        Ok(self.w_down.forward(&h)?)
    }
}

folo_nn::impl_module_children!(SwiGluFfn => w_gate_up, w_down);

/// Self-attention backend inside [`DiTBlock`]: standard [`MultiHeadAttention`] (default) or
/// opt-in [`DiffMultiHeadAttention`] (`DiTWorldConfig::diff_attn = true`).
pub enum DiTAttention {
    /// Standard QK-RMSNorm multi-head self-attention.
    Standard(MultiHeadAttention),
    /// Differential multi-head self-attention with paired Q/K subspaces and per-head `subln`.
    Differential(DiffMultiHeadAttention),
}

impl DiTAttention {
    /// Run attention with optional 1-D/2-D RoPE, KV cache (standard attention only), and mask.
    pub fn forward_with(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        rope2d: Option<(&RoPE2d, usize, usize)>,
        kv_cache: Option<&mut KvCache>,
        attn_mask: Option<&Tensor>,
    ) -> folo_nn::Result<Tensor> {
        match self {
            Self::Standard(a) => a.forward_with(x, rope, rope2d, kv_cache, attn_mask),
            Self::Differential(a) => {
                if kv_cache.is_some() {
                    return Err(folo_nn::Error::Invalid(
                        "DiTAttention::Differential does not support KvCache".into(),
                    ));
                }
                a.forward_with(x, rope, rope2d, attn_mask)
            }
        }
    }

    fn forward_rope2d(&self, x: &Tensor, rope2d: &RoPE2d, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        match self {
            Self::Standard(a) => fused_ops::mha_rope2d_tokens(a, x, rope2d, grid_h, grid_w),
            Self::Differential(a) => fused_ops::diff_attn_rope2d_tokens(a, x, rope2d, grid_h, grid_w),
        }
    }

    fn forward_rope2d_for_residual(
        &self,
        x: &Tensor,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Tensor, Option<&Tensor>)> {
        match self {
            Self::Standard(a) => fused_ops::mha_rope2d_tokens_for_residual(a, x, rope2d, grid_h, grid_w),
            Self::Differential(a) => {
                fused_ops::diff_attn_rope2d_tokens_for_residual(a, x, rope2d, grid_h, grid_w)
            }
        }
    }
}

folo_data::data_structs! {
    /// Diffusion Transformer block with zero-initialised AdaLN-Zero conditioning, QK-RMSNorm 2-D RoPE
    /// self-attention (standard or Differential), SwiGLU feed-forward network, and optional
    /// Birkhoff-constrained [`ManifoldHyperConnect`] multi-stream residual routing.
    ///
    /// Forward pass on token sequence `x: [B, H_p * W_p, D]` and conditioning `cond: [B, cond_dim]`:
    /// 1. `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = adaln(cond)`
    /// 2. `x = x + gate_msa * attn(modulate(norm1(x), shift_msa, scale_msa), rope2d)`
    /// 3. `x = x + gate_mlp * ffn(modulate(norm2(x), shift_mlp, scale_mlp))`
    ///
    /// When `mhc_streams >= 2`, operates on `[B, S, H_p * W_p, D]` via `mhc_attn` and `mhc_mlp`
    /// (`X_out = H_res @ X + H_post * gate * branch(H_pre @ X)` with `H_post = 1.0` and `gate = 0.0`
    /// at step 0, preserving exact step-0 identity without a zero-times-zero gradient saddle point).
    ///
    /// Tensor names: `adaln.*`, `attn.*`, `ffn.*`, plus optional `mhc_attn.*` and `mhc_mlp.*`
    /// (`norm1` and `norm2` have `affine = false`).
    @bare DiTBlock {
        pub adaln: AdaLNZero => "Zero-initialised AdaLN-Zero projection (`cond_dim -> 6 * embed_dim`).",
        pub norm1: LayerNorm => "Pre-attention non-affine layer normalisation.",
        pub attn: DiTAttention => "Multi-head self-attention (`Standard` or `Differential`, both with `qk_norm = true`).",
        pub norm2: LayerNorm => "Pre-FFN non-affine layer normalisation.",
        pub ffn: SwiGluFfn => "SwiGLU feed-forward network.",
        pub mhc_attn: Option<ManifoldHyperConnect> => "Optional Birkhoff hyper-connection router wrapping the attention sub-layer (`mhc_streams >= 2`).",
        pub mhc_mlp: Option<ManifoldHyperConnect> => "Optional Birkhoff hyper-connection router wrapping the SwiGLU FFN sub-layer (`mhc_streams >= 2`).",
    }
}

fn new_dit_mhc(streams: usize, embed_dim: usize, rng: &mut Rng) -> Result<ManifoldHyperConnect> {
    let mut mhc =
        ManifoldHyperConnect::try_new(ManifoldHyperConnectConfig::new(streams).dynamic(embed_dim), rng)?;
    // Set `post_bias = atanh(0.5)` so `H_post = 2 * tanh(post_bias) = 1.0` at step 0.
    // Because `AdaLNZero`'s `gate_msa`/`gate_mlp` are already zero-initialised, setting `H_post = 1.0`
    // preserves exact step-0 identity (`H_res @ X + 1 * 0 = H_res @ X ≈ X`) while avoiding a
    // `0 * 0` gradient deadlock on `gate_*` and `post_bias` at step 0.
    let unit_write_logit = 0.5_f64.atanh() as f32;
    mhc.post_bias = Tensor::full([streams], unit_write_logit).requires_grad_();
    Ok(mhc)
}

impl DiTBlock {
    /// Construct a standard single-stream [`DiTBlock`] with embedding width `embed_dim`,
    /// conditioning width `cond_dim`, `num_heads` attention heads, and SwiGLU hidden width
    /// `ffn_hidden_dim`.
    pub fn new(
        embed_dim: usize,
        cond_dim: usize,
        num_heads: usize,
        ffn_hidden_dim: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new_configured(embed_dim, cond_dim, num_heads, ffn_hidden_dim, false, 0, 0, rng)
    }

    /// Construct a [`DiTBlock`] with optional Differential Attention (`diff_attn`), optional
    /// multi-stream [`ManifoldHyperConnect`] (`mhc_streams = 0` or `2..=8`), and 0-based
    /// `layer_idx` (used for depth-scheduled Differential Attention `lambda_init`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_configured(
        embed_dim: usize,
        cond_dim: usize,
        num_heads: usize,
        ffn_hidden_dim: usize,
        diff_attn: bool,
        mhc_streams: usize,
        layer_idx: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        invalid_if!(
            mhc_streams != 0 && !(2..=8).contains(&mhc_streams),
            "DiTBlock: mhc_streams must be 0 (disabled) or in 2..=8, got {mhc_streams}"
        );
        let adaln = AdaLNZero::new(cond_dim, embed_dim)?;
        let norm1 = LayerNorm::new(embed_dim)?.affine(false);
        let attn = if diff_attn {
            DiTAttention::Differential(DiffMultiHeadAttention::try_new(
                DiffMultiHeadAttentionConfig::new(embed_dim, num_heads).qk_norm(true).layer_index(layer_idx),
                rng,
            )?)
        } else {
            DiTAttention::Standard(MultiHeadAttention::try_new(
                MultiHeadAttentionConfig::new(embed_dim, num_heads).qk_norm(true),
                rng,
            )?)
        };
        let norm2 = LayerNorm::new(embed_dim)?.affine(false);
        let ffn = SwiGluFfn::new(embed_dim, ffn_hidden_dim, rng)?;
        let (mhc_attn, mhc_mlp) = if mhc_streams >= 2 {
            (Some(new_dit_mhc(mhc_streams, embed_dim, rng)?), Some(new_dit_mhc(mhc_streams, embed_dim, rng)?))
        } else {
            (None, None)
        };
        Ok(Self { adaln, norm1, attn, norm2, ffn, mhc_attn, mhc_mlp })
    }

    /// Run one single-stream DiT block on `x: [B, grid_h * grid_w, D]` conditioned on
    /// `cond: [B, cond_dim]` with 2-D rotary embeddings `rope2d` over spatial grid `(grid_h, grid_w)`.
    pub fn forward(
        &self,
        x: &Tensor,
        cond: &Tensor,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        invalid_if!(
            self.mhc_attn.is_some() || self.mhc_mlp.is_some(),
            "DiTBlock::forward called on mHC-enabled block; use forward_streams on [B, S, N, D]"
        );
        validate_batch_cond(x, cond, 3, "DiTBlock")?;
        self.forward_projected(x, self.adaln.forward(cond)?, rope2d, grid_h, grid_w)
    }

    /// Run one multi-stream mHC DiT block on `streams: [B, S, grid_h * grid_w, D]` conditioned on
    /// `cond: [B, cond_dim]` with 2-D rotary embeddings `rope2d`.
    pub fn forward_streams(
        &self,
        streams: &Tensor,
        cond: &Tensor,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        validate_batch_cond(streams, cond, 4, "DiTBlock::forward_streams")?;
        self.forward_streams_projected(streams, self.adaln.forward(cond)?, rope2d, grid_h, grid_w)
    }

    fn attn_branch(
        &self,
        x: &Tensor,
        m: &folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let mut h = self.norm1.forward_adaln(x, Some(&m.scale_msa), Some(&m.shift_msa))?;
        h = self.attn.forward_rope2d(&h, rope2d, grid_h, grid_w)?;
        Ok(AdaLNZero::gate(&h, &m.gate_msa)?)
    }

    fn ffn_branch(&self, x: &Tensor, m: &folo_nn::AdaLNZeroMod) -> Result<Tensor> {
        let mut h = self.norm2.forward_adaln(x, Some(&m.scale_mlp), Some(&m.shift_mlp))?;
        h = self.ffn.forward(&h)?;
        Ok(AdaLNZero::gate(&h, &m.gate_mlp)?)
    }

    pub(super) fn forward_projected(
        &self,
        x: &Tensor,
        m: folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        self.forward_projected_owned(x.clone(), m, rope2d, grid_h, grid_w)
    }

    pub(super) fn forward_projected_owned(
        &self,
        mut x: Tensor,
        m: folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        if fused_ops::fused_world_ops_enabled()
            && !folo_core::is_grad_enabled()
            && folo_core::autocast_dtype().is_none()
            && x.device().is_gpu()
        {
            let (x_out, _) = self.forward_projected_pipelined(x, None, m, None, rope2d, grid_h, grid_w)?;
            return Ok(x_out.expect("standalone block always writes residual"));
        }
        {
            let attn_gated = self.attn_branch(&x, &m, rope2d, grid_h, grid_w)?;
            x = match_dtype_into(x, attn_gated.dtype())?.add(&attn_gated)?;
        }
        let ffn_gated = self.ffn_branch(&x, &m)?;
        Ok(match_dtype_into(x, ffn_gated.dtype())?.add(&ffn_gated)?)
    }

    /// Pipelined GPU inference block pass fusing `out_proj.bias + gate_msa + residual + norm2_adaln`
    /// into one dispatch and fusing `gate_mlp + residual` directly into an optional following
    /// `(next_norm, next_scale, next_shift, write_x)` dispatch (next block's `norm1` or `final_norm`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_projected_pipelined(
        &self,
        x: Tensor,
        pre_normed: Option<Tensor>,
        m: folo_nn::AdaLNZeroMod,
        next_norm: Option<(&LayerNorm, &Tensor, &Tensor, bool)>,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let h1 = match pre_normed {
            Some(h) => h,
            None => self.norm1.forward_adaln(&x, Some(&m.scale_msa), Some(&m.shift_msa))?,
        };
        let (attn_delta, attn_bias) = self.attn.forward_rope2d_for_residual(&h1, rope2d, grid_h, grid_w)?;
        drop(h1);
        let (x_mid, h2) = fused_ops::dit_gated_residual_adaln(
            &x,
            &attn_delta,
            attn_bias,
            &m.gate_msa,
            &self.norm2,
            &m.scale_mlp,
            &m.shift_mlp,
            true,
        )?;
        drop((x, attn_delta));
        let x = x_mid.expect("norm2 fused residual always writes x_out");
        let ffn_delta = self.ffn.forward(&h2)?;
        drop(h2);
        match next_norm {
            Some((norm_next, sc_next, sh_next, write_x)) => {
                let (x_next, h_next) = fused_ops::dit_gated_residual_adaln(
                    &x,
                    &ffn_delta,
                    None,
                    &m.gate_mlp,
                    norm_next,
                    sc_next,
                    sh_next,
                    write_x,
                )?;
                Ok((x_next, Some(h_next)))
            }
            None => {
                let x_next = fused_ops::dit_gated_residual_add(&x, &ffn_delta, None, &m.gate_mlp)?;
                Ok((Some(x_next), None))
            }
        }
    }

    pub(super) fn forward_streams_projected(
        &self,
        streams: &Tensor,
        m: folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        self.forward_streams_projected_owned(streams.clone(), m, rope2d, grid_h, grid_w)
    }

    pub(super) fn forward_streams_projected_owned(
        &self,
        mut streams: Tensor,
        m: folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let (Some(mhc_attn), Some(mhc_mlp)) = (&self.mhc_attn, &self.mhc_mlp) else {
            return Err(WorldError::Invalid("DiTBlock::forward_streams requires mhc_streams >= 2".into()));
        };
        streams = mhc_attn.forward_tokens(&streams, |x_in| {
            self.attn_branch(x_in, &m, rope2d, grid_h, grid_w).map_err(world_to_nn_err)
        })?;
        Ok(mhc_mlp.forward_tokens(&streams, |x_in| self.ffn_branch(x_in, &m).map_err(world_to_nn_err))?)
    }
}

impl Module for DiTBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("adaln", &self.adaln);
        f("norm1", &self.norm1);
        match &self.attn {
            DiTAttention::Standard(a) => f("attn", a),
            DiTAttention::Differential(a) => f("attn", a),
        }
        f("norm2", &self.norm2);
        f("ffn", &self.ffn);
        if let Some(mhc) = &self.mhc_attn {
            f("mhc_attn", mhc);
        }
        if let Some(mhc) = &self.mhc_mlp {
            f("mhc_mlp", mhc);
        }
    }
}

folo_data::data_structs! {
    /// Auxiliary symlog reward and 2-class terminal (`done`) head over DiT token representations.
    ///
    /// Pools token features (`mean` + `max` over token dimension `N`, yielding `[B, 2 * embed_dim]`),
    /// concatenates conditioning `cond` (`[B, cond_dim]`), and projects through
    /// `Linear(2 * embed_dim + cond_dim -> embed_dim) -> GELU` into separate contiguous `reward_out`
    /// (`[B, 1]`) and `done_out` (`[B, 2]`) linear heads so [`folo_gpu::ForwardPlans::run_many`]
    /// records distinct output buffers.
    @bare DiTRewardDoneHead {
        pub fc1: Linear => "Fusion hidden projection `Linear(2 * embed_dim + cond_dim, embed_dim)`.",
        pub reward_out: Linear => "Scalar symlog reward output `Linear(embed_dim, 1)`.",
        pub done_out: Linear => "2-class termination logits output `Linear(embed_dim, 2)` (`[running, done]`).",
    }
}

impl DiTRewardDoneHead {
    /// Construct a [`DiTRewardDoneHead`] consuming `[B, N, embed_dim]` tokens and `[B, cond_dim]`
    /// conditioning vectors.
    pub fn new(embed_dim: usize, cond_dim: usize, rng: &mut Rng) -> Result<Self> {
        invalid_if!(
            embed_dim == 0 || cond_dim == 0,
            "DiTRewardDoneHead: embed_dim ({embed_dim}) and cond_dim ({cond_dim}) must be > 0"
        );
        let in_dim = embed_dim
            .checked_mul(2)
            .and_then(|d2| d2.checked_add(cond_dim))
            .ok_or_else(|| WorldError::Invalid("DiTRewardDoneHead: input dimension overflow".into()))?;
        let fc1 = Linear::new(in_dim, embed_dim, true, rng);
        let reward_out = Linear::new(embed_dim, 1, true, rng);
        let done_out = Linear::new(embed_dim, 2, true, rng);
        Ok(Self { fc1, reward_out, done_out })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])` from `tokens [B, N, D]` and `cond [B, cond_dim]`.
    pub fn forward(&self, tokens: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        validate_batch_cond(tokens, cond, 3, "DiTRewardDoneHead")?;
        let tok_mean = tokens.mean([1], false)?;
        let target_dt = tok_mean.dtype();
        let tok_max = max_reduce_safe(tokens, [1], target_dt)?;
        let cond_c = match_dtype(cond, target_dt)?;
        let joined = Tensor::cat(&[tok_mean, tok_max, cond_c], 1)?;
        project_reward_done(&self.fc1, &self.reward_out, &self.done_out, &joined)
    }
}

fn validate_batch_cond(x: &Tensor, cond: &Tensor, rank: usize, op: &str) -> Result<()> {
    let (shape, kind) = if rank == 3 { ("[B, N, D]", "tokens") } else { ("[B, S, N, D]", "streams") };
    invalid_if!(x.rank() != rank, "{op}: expected {shape} {kind}, got {:?}", x.dims());
    let bx = x.dims()[0];
    let (bc, _) = expect_dims!(cond, dims2, "{op}: expected [B, cond_dim] cond")?;
    invalid_if!(bx != bc, "{op}: batch mismatch ({kind} {bx}, cond {bc})");
    Ok(())
}

folo_nn::impl_module_children!(DiTRewardDoneHead => fc1, reward_out, done_out);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn swiglu_uses_the_full_graph_for_gradients_and_replaced_biased_layers() -> Result<()> {
        let mut rng = Rng::seed(6902);
        let mut ffn = SwiGluFfn::new(128, 344, &mut rng)?;
        let x = Tensor::randn([1, 64, 128], 0., 0.5, &mut rng).requires_grad_();
        let out = ffn.forward(&x)?;
        assert!(out.requires_grad());
        let gradients = out.sum_all()?.backward()?;
        assert!(gradients.get(&x).is_some());
        assert!(gradients.get(&ffn.w_gate_up.weight).is_some());
        assert!(gradients.get(&ffn.w_down.weight).is_some());

        let _ng = folo_core::no_grad();
        let eval = |f: &SwiGluFfn| -> Result<Vec<f32>> {
            let gate = f.w_gate_up.forward(&x)?.swiglu_split()?;
            let reference = f.w_down.forward(&gate)?;
            let got = f.forward(&x)?;
            assert_eq!(got.dims(), x.dims());
            assert!(!got.requires_grad());
            let y = got.to_vec::<f32>()?;
            assert_eq!(y, reference.to_vec::<f32>()?);
            Ok(y)
        };
        let plain = eval(&ffn)?;
        ffn.w_gate_up.bias = Some(Tensor::full([688], 0.25));
        assert_ne!(plain, eval(&ffn)?);
        ffn.w_gate_up.bias = None;
        ffn.w_down.bias = Some(Tensor::full([128], 0.125));
        assert_ne!(plain, eval(&ffn)?);
        Ok(())
    }
}
