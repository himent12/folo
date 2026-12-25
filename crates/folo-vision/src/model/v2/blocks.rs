//! FOLO v2 hardware-co-designed building blocks:
//! - [`space_to_depth_2x2`]: lossless 2×2 spatial-to-channel folding (ONNX opset-17 `SpaceToDepth`).
//! - [`WsQARepConv3x3`]: weight-space quantization-aware reparameterized 3×3 convolution with
//!   `3×3 + 1×3 + 3×1 + 1×1 + γ_id·I` branches folded into a single `W_eff` before one Post-BN during
//!   training and algebraically collapsed into one dense `3×3` conv at inference.
//! - [`FoloBlock`]: `ceil16`-aligned QARep-CSP / Rep-ELAN block with `≤ 3` zero-copy `forward_cat` parts.
//! - [`HyperContext`]: linear `O(N·M)` P5 hypergraph global context (`HyperACE-Lite`).
//! - [`FullPadGate`]: zero-init residual FiLM gate injecting P5 scene context into `f32` head inputs.

use std::cell::RefCell;
use std::sync::RwLock;

use folo_core::cpu::gemm::{Strided, gemm};
use folo_core::cpu::q8::{self, Grid};
use folo_core::{Conv2dParams, DType, Device, Tensor, is_grad_enabled, no_grad};
use folo_nn::{
    Activation, BatchNorm2d, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, Linear, Module, ModuleList,
    Result, TensorKind, fuse_conv_bn, init,
};

use crate::model::attn_simd::{self, BorrowedF32, is_cpu_f32, with_stack_or_heap};
use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::v2::mhc::{scale_f32_plane, scale_feature_with_f32_gate};

thread_local! {
    /// Reusable per-thread flat scratch slab for [`HyperContext`] (`a_gather`, `a_bcast`, `e_t`, `h1`,
    /// `e_ffn`, `mx`, `sum`, plus optional `y_ctx` when fusing directly into C4 `u8`).
    static HYPER_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

const MAX_HYPER_TLS_ELEMS: usize = 1 << 20;

const CONV3X3_S1_P1: Conv2dParams =
    Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };

/// Lossless `2×2` space-to-depth transform matching ONNX opset-17 `SpaceToDepth(blocksize=2)`:
/// maps `[B, C, H, W]` (with even `H, W`) to `[B, 4·C, H/2, W/2]` by concatenating the four sub-pixel
/// phases `(0,0), (0,1), (1,0), (1,1)` along the channel axis.
pub fn space_to_depth_2x2(x: &Tensor) -> Result<Tensor> {
    let (_, _, h, w) = x
        .dims4()
        .map_err(|_| Error::Invalid(format!("space_to_depth_2x2: expected NCHW, got {:?}", x.dims())))?;
    if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(Error::Invalid(format!("space_to_depth_2x2: spatial dims ({h}, {w}) must be even")));
    }
    Ok(x.space_to_depth_2x2()?)
}

/// Lossless `SPD(2×2)` + `Conv1×1(4·c_in → c_out)` stem (or standard `Conv3×3 s=2` when `spd == false`).
pub struct StemV2 {
    /// The convolution after optional `SPD(2×2)`.
    pub conv: ConvBnAct,
    /// Whether `space_to_depth_2x2` runs before `conv`.
    pub spd: bool,
}

impl StemV2 {
    /// Build a v2 stem (`SPD + 1×1` when `spd`, else standard `3×3 s=2`).
    pub fn new(c_in: usize, c_out: usize, spd: bool, init: &mut Init) -> Self {
        let conv = if spd { init.conv(4 * c_in, c_out, 1, 1) } else { init.conv(c_in, c_out, 3, 2) };
        StemV2 { conv, spd }
    }
}

impl_module_children!(StemV2 => conv);
impl_fuse!(StemV2 => conv);

impl Forward for StemV2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.spd {
            let cfg = self.conv.conv.config();
            if !is_grad_enabled()
                && self.conv.is_fused()
                && self.conv.act == Activation::Silu
                && (cfg.kernel, cfg.stride, cfg.padding, cfg.dilation, cfg.groups) == (1, 1, 0, 1, 1)
                && let Some(y) = folo_core::cpu::try_stem_spd12_silu(
                    x,
                    &self.conv.conv.weight,
                    self.conv.conv.bias.as_ref(),
                )?
            {
                return Ok(y);
            }
            let s = space_to_depth_2x2(x)?;
            self.conv.forward(&s)
        } else {
            self.conv.forward(x)
        }
    }
}

/// Training-time branches of [`WsQARepConv3x3`].
pub struct QARepBranches {
    /// Isotropic `3×3` branch weight, `[Cout, Cin, 3, 3]`.
    pub w3x3: Tensor,
    /// Horizontal strip `1×3` branch weight, `[Cout, Cin, 1, 3]`.
    pub w1x3: Tensor,
    /// Vertical strip `3×1` branch weight, `[Cout, Cin, 3, 1]`.
    pub w3x1: Tensor,
    /// Pointwise `1×1` branch weight, `[Cout, Cin, 1, 1]`.
    pub w1x1: Tensor,
    /// Per-channel learnable identity scale `[Cout]` (present iff `Cin == Cout`, initialized to `1.0`).
    pub gamma_id: Option<Tensor>,
    /// Cached `[C, C]` identity matrix on the active `(device, dtype)` (never a saved buffer).
    eye_cache: Option<RwLock<Tensor>>,
}

impl QARepBranches {
    fn eye_on(&self, dev: Device, dt: DType, c: usize) -> Result<Tensor> {
        let lock = self.eye_cache.as_ref().expect("eye_cache present iff gamma_id is Some");
        {
            let guard = lock.read().expect("eye_cache lock");
            if guard.device() == dev && guard.dtype() == dt {
                return Ok(guard.clone());
            }
        }
        let fresh = no_grad();
        let eye = Tensor::eye(c).to_device(dev)?.to_dtype(dt)?;
        drop(fresh);
        let mut guard = lock.write().expect("eye_cache lock");
        *guard = eye.clone();
        Ok(eye)
    }
}

/// Weight-Space Quantization-Aware Reparameterized `3×3` convolution (`WS-QARepConv3x3`).
///
/// During training, the five linear branches (`3×3`, `1×3`, `3×1`, `1×1`, and per-channel identity
/// `γ_id · I` when `c_in == c_out`) sum **in weight space** into a single effective `3×3` kernel `W_eff`
/// before one shared post-sum BatchNorm + SiLU:
///
/// ```text
/// W_eff = W_3x3 + pad(W_1x3) + pad(W_3x1) + pad(W_1x1) + diag_3x3(γ_id)
/// y = act(BN_post(conv3x3(x, W_eff)))
/// ```
///
/// Forward outputs and gradients are algebraically identical to running 5 separate branches in activation
/// space and summing before `BN_post`, at 1× activation compute/VRAM. Calling [`Fuse::fuse_`] folds
/// `W_eff` and `BN_post` into one standard dense `Conv2d(3×3)` + bias + activation (zero residual `Add`s).
pub struct WsQARepConv3x3 {
    /// Active multi-branch training parameters (`None` after [`Fuse::fuse_`]).
    pub branches: Option<QARepBranches>,
    /// Single post-sum BatchNorm (`None` after [`Fuse::fuse_`]).
    pub bn: Option<BatchNorm2d>,
    /// Fused inference dense `3×3` conv (`Some` after [`Fuse::fuse_`]).
    pub fused: Option<Conv2d>,
    /// Post-BN activation (SiLU by default).
    pub act: Activation,
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
}

impl WsQARepConv3x3 {
    /// Construct a `WS-QARepConv3x3(c_in → c_out)` with SiLU activation.
    ///
    /// Each of the four conv branches is Kaiming-uniform initialised with variance scaled by `1/4`
    /// (`bound = 0.5 / sqrt(fan_in_branch)`) so the summed `W_eff` starts at unit variance alongside `γ_id = 1`.
    pub fn new(c_in: usize, c_out: usize, init_ctx: &mut Init) -> Self {
        Self::with_act(c_in, c_out, Activation::Silu, init_ctx)
    }

    /// Construct a `WS-QARepConv3x3(c_in → c_out)` with an explicit activation.
    pub fn with_act(c_in: usize, c_out: usize, act: Activation, init_ctx: &mut Init) -> Self {
        let mut mk_w = |kh: usize, kw: usize, fan: usize| {
            init::uniform([c_out, c_in, kh, kw], 0.5 * init::default_conv_bound(fan), init_ctx.rng)
                .requires_grad_()
        };
        let w3x3 = mk_w(3, 3, c_in * 9);
        let w1x3 = mk_w(1, 3, c_in * 3);
        let w3x1 = mk_w(3, 1, c_in * 3);
        let w1x1 = mk_w(1, 1, c_in);
        let (gamma_id, eye_cache) = if c_in == c_out {
            (Some(Tensor::ones([c_out]).requires_grad_()), Some(RwLock::new(Tensor::eye(c_out))))
        } else {
            (None, None)
        };
        let bn = BatchNorm2d::with_options(c_out, init_ctx.bn_eps, init_ctx.bn_momentum);
        WsQARepConv3x3 {
            branches: Some(QARepBranches { w3x3, w1x3, w3x1, w1x1, gamma_id, eye_cache }),
            bn: Some(bn),
            fused: None,
            act,
            in_channels: c_in,
            out_channels: c_out,
        }
    }

    /// True once [`Fuse::fuse_`] has collapsed all branches and `BN_post` into a single `Conv2d`.
    pub fn is_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// Assemble the effective `3×3` weight tensor `W_eff` in weight space (differentiable during training).
    pub fn effective_weight(&self) -> Result<Tensor> {
        if let Some(conv) = &self.fused {
            return Ok(conv.weight.clone());
        }
        let b = self
            .branches
            .as_ref()
            .ok_or_else(|| Error::Invalid("WsQARepConv3x3: missing branches and fused conv".into()))?;
        if b.w3x3.device().is_gpu()
            && let Some(w) =
                folo_gpu::try_ws_repconv_fold(&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1, b.gamma_id.as_ref())?
        {
            return Ok(w);
        }
        let mut w = b.w3x3.clone();
        w = w.add(&b.w1x3.pad(&[(1, 1), (0, 0)], 0.0)?)?;
        w = w.add(&b.w3x1.pad(&[(0, 0), (1, 1)], 0.0)?)?;
        w = w.add(&b.w1x1.pad(&[(1, 1), (1, 1)], 0.0)?)?;
        if let Some(gamma_id) = &b.gamma_id {
            let c = self.out_channels;
            let eye = b.eye_on(gamma_id.device(), gamma_id.dtype(), c)?;
            let id_1x1 = gamma_id.reshape([c, 1])?.mul(&eye)?.reshape([c, c, 1, 1])?;
            w = w.add(&id_1x1.pad(&[(1, 1), (1, 1)], 0.0)?)?;
        }
        Ok(w)
    }

    /// Explicit 5-branch activation-space reference forward (for algebraic equivalence verification in tests).
    pub fn forward_explicit_branches(&self, x: &Tensor) -> Result<Tensor> {
        let b = self.branches.as_ref().ok_or_else(|| {
            Error::Invalid("WsQARepConv3x3::forward_explicit_branches: already fused".into())
        })?;
        let bn = self
            .bn
            .as_ref()
            .ok_or_else(|| Error::Invalid("WsQARepConv3x3::forward_explicit_branches: missing bn".into()))?;
        let mut z = x.conv2d_with(&b.w3x3, None, &CONV3X3_S1_P1)?;
        for (w, padding) in [(&b.w1x3, [0, 1]), (&b.w3x1, [1, 0]), (&b.w1x1, [0, 0])] {
            let p = Conv2dParams { stride: [1, 1], padding, dilation: [1, 1], groups: 1 };
            z = z.add(&x.conv2d_with(w, None, &p)?)?;
        }
        if let Some(gamma_id) = &b.gamma_id {
            let scale = gamma_id.reshape([1, self.out_channels, 1, 1])?;
            z = z.add(&x.mul(&scale)?)?;
        }
        bn.forward_act(&z, self.act)
    }
}

impl Module for WsQARepConv3x3 {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        if let Some(b) = &self.branches {
            f("w3x3", &b.w3x3, TensorKind::Parameter);
            f("w1x3", &b.w1x3, TensorKind::Parameter);
            f("w3x1", &b.w3x1, TensorKind::Parameter);
            f("w1x1", &b.w1x1, TensorKind::Parameter);
            if let Some(g) = &b.gamma_id {
                f("gamma_id", g, TensorKind::Parameter);
            }
        }
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        if let Some(bn) = &self.bn {
            f("bn", bn);
        }
        if let Some(conv) = &self.fused {
            f("conv", conv);
        }
    }
}

impl Forward for WsQARepConv3x3 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let act = self.act.unary_op();
        if let Some(conv) = &self.fused {
            return Ok(x.conv2d_act(&conv.weight, conv.bias.as_ref(), &CONV3X3_S1_P1, act)?);
        }
        let bn = self.bn.as_ref().expect("unfused WsQARepConv3x3 has bn");
        let w_eff = self.effective_weight()?;
        if bn.is_training() {
            let z = x.conv2d_with(&w_eff, None, &CONV3X3_S1_P1)?;
            bn.forward_act(&z, self.act)
        } else if !x.device().is_cpu() || !is_grad_enabled() {
            let (scale, shift) = bn.eval_scale_shift()?;
            let w_f = w_eff.mul(&scale.reshape([self.out_channels, 1, 1, 1])?)?;
            Ok(x.conv2d_act(&w_f, Some(&shift), &CONV3X3_S1_P1, act)?)
        } else {
            let z = x.conv2d_with(&w_eff, None, &CONV3X3_S1_P1)?;
            self.act.forward(&bn.forward(&z)?)
        }
    }
}

impl Fuse for WsQARepConv3x3 {
    fn fuse_(&mut self) -> Result<()> {
        if self.fused.is_some() {
            return Ok(());
        }
        let w_eff = {
            let _g = no_grad();
            self.effective_weight()?
        };
        let bn = self.bn.as_ref().expect("unfused WsQARepConv3x3 has bn");
        let dtype = w_eff.dtype();
        let (w, b) =
            fuse_conv_bn(&w_eff, None, &bn.weight, &bn.bias, &bn.running_mean, &bn.running_var, bn.eps)?;
        let (w, b) = (w.to_dtype(dtype)?, b.to_dtype(dtype)?);
        let cfg = Conv2dConfig::new(self.in_channels, self.out_channels, 3).stride(1).padding(1);
        let fused = Conv2d::from_tensors(cfg, w, Some(b))?;
        self.fused = Some(fused);
        self.bn = None;
        self.branches = None;
        Ok(())
    }
}

/// Hardware-aligned QARep-CSP / Rep-ELAN block (`FoloBlock`).
///
/// Enforces two hardware invariants:
/// 1. Every `c_mid` is a multiple of 16 (`≥ 16` on `n`, `≥ 32` on `s`).
/// 2. `cv2` reads at most 3 concat parts (`[cv1_out, (y_mid), y_last]`), staying inside `MAX_CAT_PARTS = 4`
///    for zero-copy `forward_cat`.
pub struct FoloBlock {
    /// `Conv(c1 → 2·c_mid, 1×1)` with SiLU.
    pub cv1: ConvBnAct,
    /// `m` sequential [`WsQARepConv3x3`] layers (`c_mid → c_mid`).
    pub reps: ModuleList<WsQARepConv3x3>,
    /// `Conv((2 + taps)·c_mid → c2, 1×1)` with SiLU (`taps = 1` for `m <= 2`, else `2`).
    pub cv2: ConvBnAct,
    /// Mid-branch width (`% 16 == 0`).
    pub c_mid: usize,
}

impl FoloBlock {
    /// Build `FoloBlock(c1 → c2, m, c_mid)`.
    pub fn new(c1: usize, c2: usize, m: usize, c_mid: usize, init: &mut Init) -> Self {
        assert!(m >= 1, "FoloBlock requires m >= 1");
        let taps = if m <= 2 { 1 } else { 2 };
        let cv1 = init.conv(c1, 2 * c_mid, 1, 1);
        let reps = (0..m).map(|_| WsQARepConv3x3::new(c_mid, c_mid, init)).collect();
        let cv2 = init.conv((2 + taps) * c_mid, c2, 1, 1);
        FoloBlock { cv1, reps: ModuleList::with_prefix("rep", reps), cv2, c_mid }
    }

    /// Forward reading concatenated inputs `xs` without materialising `cat(xs)` when fused.
    pub fn forward_cat(&self, xs: &[&Tensor]) -> Result<Tensor> {
        self.finish(self.cv1.forward_cat(xs)?)
    }

    pub(super) fn forward_upcat(
        &self,
        low: &Tensor,
        skip: &Tensor,
        detail: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.finish(crate::model::blocks::project_neck(&self.cv1, low, skip, detail)?)
    }

    fn finish(&self, y: Tensor) -> Result<Tensor> {
        let m = self.reps.len();
        let mid_idx = if m >= 3 { Some(m / 2 - 1) } else { None };
        let mut cur = y.narrow(1, self.c_mid, self.c_mid)?;
        let mut mid_tap = None;
        for (j, rep) in self.reps.iter().enumerate() {
            cur = rep.forward(&cur)?;
            if mid_idx == Some(j) {
                mid_tap = Some(cur.clone());
            }
        }
        match &mid_tap {
            Some(mid) => self.cv2.forward_cat(&[&y, mid, &cur]),
            None => self.cv2.forward_cat(&[&y, &cur]),
        }
    }
}

impl_module_children!(FoloBlock => cv1, (flat reps), cv2);
impl_fuse!(FoloBlock => cv1, reps, cv2);

impl Forward for FoloBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_cat(&[x])
    }
}

/// Linear `O(N·M)` hypergraph global context at P5 (`HyperACE-Lite`), replacing `C2PSA`.
///
/// Aggregates `N = H·W` spatial tokens into `M` semantic hyperedges (`M = 16/32`), refines the `M`
/// hyperedges with a compact FFN, broadcasts back to `P5` with a residual skip, and returns the
/// pooled scene summary `g_scene ∈ [B, C_g]` for relocated [`FullPadGate`] head-input modulation.
pub struct HyperContext {
    /// Fused `Conv(c5 → m_edges + c_g, 1×1, act=none)`.
    pub av_proj: ConvBnAct,
    /// Optional fused-friendly `DWConv5×5(c_g → c_g, g=c_g, act=Identity)` residual PE on `V` (`spatial_pe`).
    pub pe: Option<ConvBnAct>,
    /// First hyperedge FFN projection (`c_g → c_g`).
    pub ffn1: Linear,
    /// Second hyperedge FFN projection (`c_g → c_g`).
    pub ffn2: Linear,
    /// Output projection `Conv(c_g → c5, 1×1, act=none)`.
    pub out_proj: ConvBnAct,
    /// Number of hyperedges `M`.
    pub m_edges: usize,
    /// Hyperedge channel width `c_g = c5 / 2`.
    pub c_g: usize,
}

fn to_f32_if_needed(t: Tensor) -> folo_core::Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t) } else { t.to_dtype(DType::F32) }
}

fn cast_if_no_autocast(t: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    if t.dtype() != target && folo_core::autocast_dtype().is_none() {
        t.to_dtype(target)
    } else {
        Ok(t.clone())
    }
}

impl HyperContext {
    /// Build `HyperContext(c5, m_edges)` without spatial positional encoding.
    pub fn new(c5: usize, m_edges: usize, init_ctx: &mut Init) -> Self {
        Self::new_with_pe(c5, m_edges, false, init_ctx)
    }

    /// Build `HyperContext(c5, m_edges)`, adding `DWConv5×5` PE on `V` when `spatial_pe == true`.
    pub fn new_with_pe(c5: usize, m_edges: usize, spatial_pe: bool, init_ctx: &mut Init) -> Self {
        let c_g = c5 / 2;
        HyperContext {
            av_proj: init_ctx.conv_with(c5, m_edges + c_g, 1, 1, 1, Activation::Identity),
            ffn1: Linear::new(c_g, c_g, true, init_ctx.rng),
            ffn2: Linear::new(c_g, c_g, true, init_ctx.rng),
            out_proj: init_ctx.conv_with(c_g, c5, 1, 1, 1, Activation::Identity),
            pe: spatial_pe.then(|| init_ctx.conv_with(c_g, c_g, 5, 1, c_g, Activation::Identity)),
            m_edges,
            c_g,
        }
    }

    fn apply_pe(&self, av: &Tensor, y_ctx: Tensor) -> Result<Tensor> {
        let Some(pe) = &self.pe else { return Ok(y_ctx) };
        let v_sp = av.narrow(1, self.m_edges, self.c_g)?;
        let pe_out = to_f32_if_needed(pe.forward(&cast_if_no_autocast(&v_sp, pe.conv.weight.dtype())?)?)?;
        Ok(to_f32_if_needed(y_ctx)?.add(&pe_out)?)
    }

    /// Run the hypergraph gather, hyperedge FFN, scene pooling, and broadcast from `av = av_proj(x)`
    /// (`[b, m_edges + c_g, h, w]`), returning `(y_ctx [b, c_g, h, w], g_scene [b, c_g])`.
    ///
    /// Shared by [`HyperContext::forward_with_scene`] and the quantised graph walk (`model::quant::walk`).
    pub(crate) fn attend_and_scene(
        &self,
        av: &Tensor,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, Tensor)> {
        if let Some((y_ctx, g_scene)) = self.attend_and_scene_cpu_fast(av, b, h, w)? {
            return Ok((self.apply_pe(av, y_ctx)?, g_scene));
        }
        let n = h * w;
        let a_logits = to_f32_if_needed(av.narrow(1, 0, self.m_edges)?.reshape([b, self.m_edges, n])?)?;
        let v = to_f32_if_needed(av.narrow(1, self.m_edges, self.c_g)?.reshape([b, self.c_g, n])?)?;
        let a_gather = a_logits.softmax(-1)?; // [B, M, N] in F32
        let a_bcast = a_logits.softmax(1)?; // [B, M, N] in F32
        let e_t_f32 = to_f32_if_needed(v.matmul(&a_gather.transpose(1, 2)?)?.transpose(1, 2)?)?;
        let h1 =
            to_f32_if_needed(self.ffn1.forward(&cast_if_no_autocast(&e_t_f32, self.ffn1.weight.dtype())?)?)?
                .silu()?;
        let e_ffn_f32 =
            to_f32_if_needed(self.ffn2.forward(&cast_if_no_autocast(&h1, self.ffn2.weight.dtype())?)?)?;
        let e_prime_t = e_t_f32.add(&e_ffn_f32)?; // [B, M, C_g] in F32
        let g_scene = e_prime_t.mean(1, false)?; // [B, C_g] in F32
        let y_ctx = e_prime_t.transpose(1, 2)?.matmul(&a_bcast)?.reshape([b, self.c_g, h, w])?;
        Ok((self.apply_pe(av, y_ctx)?, g_scene))
    }

    fn cpu_fast_eligible(&self, av: &Tensor, b: usize, h: usize, w: usize) -> Option<usize> {
        let (m, cg) = (self.m_edges, self.c_g);
        let n = h.checked_mul(w)?;
        let ok = !is_grad_enabled()
            && b > 0
            && m > 0
            && cg > 0
            && n > 0
            && is_cpu_f32(av, &[b, m + cg, h, w])
            && is_cpu_f32(&self.ffn1.weight, &[cg, cg])
            && is_cpu_f32(&self.ffn2.weight, &[cg, cg])
            && self.ffn1.bias.as_ref().is_none_or(|t| is_cpu_f32(t, &[cg]))
            && self.ffn2.bias.as_ref().is_none_or(|t| is_cpu_f32(t, &[cg]));
        ok.then_some(n)
    }

    /// Borrow `av`, `ffn1.{weight,bias}`, and `ffn2.{weight,bias}` zero-copy when distinct from `av` and each
    /// other (snapshotting only any aliased storage to prevent `RwLock` self-deadlock).
    fn with_av_and_ffn<R>(
        &self,
        av: &Tensor,
        mut f: impl FnMut(&[f32], &[f32], Option<&[f32]>, &[f32], Option<&[f32]>) -> R,
    ) -> Result<R> {
        let (w1_t, b1_t) = (&self.ffn1.weight, self.ffn1.bias.as_ref());
        let (w2_t, b2_t) = (&self.ffn2.weight, self.ffn2.bias.as_ref());
        let w1 = BorrowedF32::prepare(w1_t, &[av])?;
        let b1 = BorrowedF32::prepare_opt(b1_t, &[av, w1_t])?;
        let prev = [av, w1_t, b1_t.unwrap_or(av), w2_t];
        let w2 = BorrowedF32::prepare(w2_t, &prev[..3])?;
        let b2 = BorrowedF32::prepare_opt(b2_t, &prev)?;
        Ok(av.with_f32_slice(|av_s| {
            w1.with_slice(|w1_s| {
                BorrowedF32::with_opt_slice(b1.as_ref(), |b1_s| {
                    w2.with_slice(|w2_s| {
                        BorrowedF32::with_opt_slice(b2.as_ref(), |b2_s| Ok(f(av_s, w1_s, b1_s, w2_s, b2_s)))
                    })
                })
            })
        })??)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_attend_and_scene_slices(
        &self,
        av_s: &[f32],
        w1: &[f32],
        b1: Option<&[f32]>,
        w2: &[f32],
        b2: Option<&[f32]>,
        b: usize,
        n: usize,
        work: &mut [f32],
        y_ctx: &mut [f32],
        g_scene: &mut [f32],
    ) {
        let (m, cg) = (self.m_edges, self.c_g);
        let mn = m * n;
        let mcg = m * cg;
        let (a_gather, rest) = work.split_at_mut(mn);
        let (a_bcast, rest) = rest.split_at_mut(mn);
        let (e_t, rest) = rest.split_at_mut(mcg);
        let (h1, rest) = rest.split_at_mut(mcg);
        let (e_ffn, rest) = rest.split_at_mut(mcg);
        let (mx_buf, sum_buf) = rest.split_at_mut(n);

        let av_stride = (m + cg) * n;
        let inv_m = 1.0 / m as f32;

        for bi in 0..b {
            let a_off = bi * av_stride;
            let v_off = a_off + mn;
            let a_slice = &av_s[a_off..a_off + mn];

            // 1. a_gather = softmax(a_logits, dim=-1) over n for each hyperedge row (AVX2).
            for r in 0..m {
                attn_simd::softmax_row_copy(&a_slice[r * n..(r + 1) * n], &mut a_gather[r * n..(r + 1) * n]);
            }

            // 2. a_bcast = softmax(a_logits, dim=1) over m (row-major contiguous AVX2).
            attn_simd::softmax_cols_row_major(a_slice, a_bcast, m, n, mx_buf, sum_buf);

            // 3. e_t[m, cg] = a_gather[m, n] @ v[cg, n]^T (direct without transpose copy!).
            let ga = Strided::lhs(a_gather, 0, n, 1);
            let vb = Strided::rhs(av_s, v_off, 1, n);
            gemm(m, cg, n, &ga, &vb, e_t, cg, false, true);

            // 4. h1[m, cg] = silu(e_t @ w1^T + b1)
            let et_a = Strided::lhs(e_t, 0, cg, 1);
            let w1_b = Strided::rhs(w1, 0, 1, cg);
            gemm(m, cg, cg, &et_a, &w1_b, h1, cg, false, true);
            if let Some(bs) = b1 {
                for row in h1.chunks_exact_mut(cg) {
                    for (x, &bv) in row.iter_mut().zip(bs) {
                        *x = folo_core::cpu::silu(*x + bv);
                    }
                }
            } else {
                for x in h1.iter_mut() {
                    *x = folo_core::cpu::silu(*x);
                }
            }

            // 5. e_ffn[m, cg] = h1 @ w2^T + b2; e_prime_t = e_t + e_ffn; g_scene = mean_m(e_prime_t)
            let h1_a = Strided::lhs(h1, 0, cg, 1);
            let w2_b = Strided::rhs(w2, 0, 1, cg);
            gemm(m, cg, cg, &h1_a, &w2_b, e_ffn, cg, false, true);
            let gs_out = &mut g_scene[bi * cg..(bi + 1) * cg];
            gs_out.fill(0.0);
            for r in 0..m {
                let row_et = &mut e_t[r * cg..(r + 1) * cg];
                let row_ffn = &e_ffn[r * cg..(r + 1) * cg];
                match b2 {
                    Some(bs) => {
                        for c in 0..cg {
                            let ep = row_et[c] + (row_ffn[c] + bs[c]);
                            row_et[c] = ep;
                            gs_out[c] += ep;
                        }
                    }
                    None => {
                        for c in 0..cg {
                            let ep = row_et[c] + row_ffn[c];
                            row_et[c] = ep;
                            gs_out[c] += ep;
                        }
                    }
                }
            }
            for g in gs_out.iter_mut() {
                *g *= inv_m;
            }

            // 6. y_ctx[cg, n] = e_prime_t^T[cg, m] @ a_bcast[m, n]
            let ep_a = Strided::lhs(e_t, 0, 1, cg);
            let ab_b = Strided::rhs(a_bcast, 0, n, 1);
            let dst_y = &mut y_ctx[bi * cg * n..(bi + 1) * cg * n];
            gemm(cg, n, m, &ep_a, &ab_b, dst_y, n, false, true);
        }
    }

    fn run_attend_and_scene_fast<R>(
        &self,
        av: &Tensor,
        b: usize,
        n: usize,
        extra_scratch: usize,
        f: impl FnOnce(
            &mut [f32],
            &mut [f32],
            &mut [f32],
            &[f32],
            &[f32],
            Option<&[f32]>,
            &[f32],
            Option<&[f32]>,
        ) -> R,
    ) -> Result<(R, Tensor)> {
        let (m, cg) = (self.m_edges, self.c_g);
        let work_len = 2 * m * n + 3 * m * cg + 2 * n;
        let mut g_scene = folo_core::cpu::take_buffer(b * cg);
        let res = attn_simd::with_tls_f32_scratch(
            &HYPER_SCRATCH,
            work_len + extra_scratch,
            MAX_HYPER_TLS_ELEMS,
            |scratch| {
                let (work, extra) = scratch.split_at_mut(work_len);
                let mut f = Some(f);
                self.with_av_and_ffn(av, |av_s, w1, b1, w2, b2| {
                    f.take().unwrap()(work, extra, &mut g_scene, av_s, w1, b1, w2, b2)
                })
            },
        )?;
        Ok((res, Tensor::from_vec(g_scene, [b, cg])?))
    }

    fn attend_and_scene_cpu_fast(
        &self,
        av: &Tensor,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some(n) = self.cpu_fast_eligible(av, b, h, w) else { return Ok(None) };
        let mut y_ctx = folo_core::cpu::take_buffer(b * self.c_g * n);
        let ((), g_scene) =
            self.run_attend_and_scene_fast(av, b, n, 0, |work, _, gs, av_s, w1, b1, w2, b2| {
                self.compute_attend_and_scene_slices(av_s, w1, b1, w2, b2, b, n, work, &mut y_ctx, gs);
            })?;
        Ok(Some((Tensor::from_vec(y_ctx, [b, self.c_g, h, w])?, g_scene)))
    }

    /// Fused `attend_and_scene` writing `y_ctx` straight into C4 `u8` codes (`out_u32` of length
    /// `>= b * (c_g / 4) * h * w`) using TLS scratch (zero `y_ctx` `Tensor` allocation), returning
    /// `Some(g_scene)` when executed on the fast CPU path or `None` to fall back.
    pub(crate) fn attend_and_scene_into_c4(
        &self,
        av: &Tensor,
        b: usize,
        h: usize,
        w: usize,
        grids: &[Grid],
        out_u32: &mut [u32],
    ) -> Result<Option<Tensor>> {
        if self.pe.is_some() {
            return Ok(None);
        }
        let Some(n) = self.cpu_fast_eligible(av, b, h, w) else { return Ok(None) };
        let cg = self.c_g;
        if !cg.is_multiple_of(4) || grids.len() != cg || out_u32.len() < b * (cg / 4) * n {
            return Ok(None);
        }
        let y_len = b * cg * n;
        let ((), g_scene) =
            self.run_attend_and_scene_fast(av, b, n, y_len, |work, y_ctx, gs, av_s, w1, b1, w2, b2| {
                self.compute_attend_and_scene_slices(
                    av_s,
                    w1,
                    b1,
                    w2,
                    b2,
                    b,
                    n,
                    work,
                    &mut y_ctx[..y_len],
                    gs,
                );
                q8::quantize_per_channel(&y_ctx[..y_len], b, cg, n, grids, out_u32);
            })?;
        Ok(Some(g_scene))
    }

    /// Run P5 hypergraph context; returns `(y_p5 [B, C5, H, W], g_scene [B, C_g])`.
    ///
    /// Softmax attention weights, FFN `silu`, hyperedge residual addition, and global scene pooling (`g_scene`)
    /// always execute in `F32` (both under AMP `autocast()` and in explicit `F16` inference) so high-magnitude
    /// logits and reductions over `M` hyperedges never overflow or quantize in `F16`.
    pub fn forward_with_scene(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, _, h, w) = x.dims4()?;
        let av = self.av_proj.forward(x)?;
        let (y_ctx, g_scene) = self.attend_and_scene(&av, b, h, w)?;
        let inp = cast_if_no_autocast(&y_ctx, self.out_proj.conv.weight.dtype())?;
        let out = if !is_grad_enabled()
            && folo_core::autocast_dtype().is_none()
            && self.out_proj.is_fused()
            && self.out_proj.act == Activation::Identity
            && inp.dtype() == x.dtype()
            && inp.dtype() == self.out_proj.conv.weight.dtype()
            && x.is_contiguous()
            && x.layout().offset() == 0
        {
            inp.conv2d_add(
                &self.out_proj.conv.weight,
                self.out_proj.conv.bias.as_ref(),
                x,
                &self.out_proj.conv.config().params(),
            )?
        } else {
            let proj = self.out_proj.forward(&inp)?;
            let proj = if proj.dtype() != x.dtype() { proj.to_dtype(x.dtype())? } else { proj };
            x.add(&proj)?
        };
        Ok((out, g_scene))
    }
}

impl_module_children!(HyperContext => av_proj, (opt "pe": pe), ffn1, ffn2, out_proj);
impl_fuse!(HyperContext => av_proj, pe, out_proj);

impl Forward for HyperContext {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_with_scene(x)?.0)
    }
}

/// Zero-initialised global-context FiLM gate (`FullPAD-Lite`) applied strictly at `f32` head inputs
/// (after `neck.down3`/`neck.down4` taps so the CPU int8 neck has zero float barriers).
///
/// Computes `feat * (1 + tanh(proj(g_scene)))`. With `proj` zero-initialised, step 0 is exact identity.
pub struct FullPadGate {
    /// Linear projection `c_g → c_tgt`, zero-initialised for exact identity start.
    pub proj: Linear,
    /// Target feature channel count.
    pub c_tgt: usize,
}

impl FullPadGate {
    /// Build a zero-initialised `FullPadGate(c_g → c_tgt)`.
    pub fn new(c_g: usize, c_tgt: usize, init_ctx: &mut Init) -> Result<Self> {
        let proj = Linear::new(c_g, c_tgt, true, init_ctx.rng);
        init::constant_(&proj.weight, 0.0)?;
        if let Some(b) = &proj.bias {
            init::constant_(b, 0.0)?;
        }
        Ok(FullPadGate { proj, c_tgt })
    }

    /// Compute `out[bi * c + ch] = 1.0 + tanh(proj(g_scene)[bi, ch])` directly on CPU `F32` slices with
    /// zero tensor allocations or Rayon dispatch overhead. Returns `Ok(true)` if computed, `Ok(false)` if
    /// inputs are not eligible for the CPU `F32` `no_grad` fast path.
    pub(crate) fn gate_values_cpu(
        &self,
        g_scene: &Tensor,
        b: usize,
        c: usize,
        out: &mut [f32],
    ) -> Result<bool> {
        let (w_t, b_t) = (&self.proj.weight, self.proj.bias.as_ref());
        let ok = !is_grad_enabled()
            && b > 0
            && c > 0
            && out.len() >= b * c
            && g_scene.device().is_cpu()
            && g_scene.dtype() == DType::F32
            && g_scene.dims().len() == 2
            && g_scene.dims()[0] == b
            && is_cpu_f32(w_t, &[c, g_scene.dims()[1]])
            && b_t.is_none_or(|bias| is_cpu_f32(bias, &[c]));
        if !ok {
            return Ok(false);
        }
        let cg = g_scene.dims()[1];
        let w = BorrowedF32::prepare(w_t, &[g_scene])?;
        let bias = BorrowedF32::prepare_opt(b_t, &[g_scene, w_t])?;
        g_scene.with_f32_slice(|gs| {
            w.with_slice(|ws| {
                BorrowedF32::with_opt_slice(bias.as_ref(), |bs| {
                    for bi in 0..b {
                        attn_simd::fullpad_gate_values_row(
                            ws,
                            bs,
                            &gs[bi * cg..(bi + 1) * cg],
                            c,
                            cg,
                            &mut out[bi * c..(bi + 1) * c],
                        );
                    }
                    Ok(())
                })
            })
        })??;
        Ok(true)
    }

    /// Compute the `[B, C_tgt]` `F32` gate tensor `1 + tanh(proj(g_scene))`.
    pub(crate) fn gate_tensor_f32(&self, g_scene: &Tensor) -> Result<Tensor> {
        let raw_f32 =
            to_f32_if_needed(self.proj.forward(&cast_if_no_autocast(g_scene, self.proj.weight.dtype())?)?)?;
        Ok(raw_f32.tanh()?.add_scalar(1.0)?)
    }

    /// Modulate `feat [B, C_tgt, H, W]` with `g_scene [B, C_g]`.
    ///
    /// Computes `feat * (1 + tanh(proj(g_scene)))` in `F32` before casting the modulated result back to
    /// `feat.dtype()`, so small gate updates near zero initialisation are not rounded away before multiplication
    /// under `F16` AMP or half-precision inference.
    pub fn forward(&self, feat: &Tensor, g_scene: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = feat.dims4()?;
        // Fused single-pass CPU F32 path under `no_grad` (zero `proj` tensor allocs, no storage guard across Rayon).
        if !is_grad_enabled() && h > 0 && w > 0 && feat.device().is_cpu() && feat.dtype() == DType::F32 {
            let fast = with_stack_or_heap::<f32, 512, Result<Option<Tensor>>>(b * c, 0.0, |gates| {
                if !self.gate_values_cpu(g_scene, b, c, gates)? {
                    return Ok(None);
                }
                let hw = h * w;
                let mut out = folo_core::cpu::take_buffer(b * c * hw);
                feat.with_f32_slice(|fs| {
                    for (idx, dst) in out.chunks_exact_mut(hw).enumerate() {
                        scale_f32_plane(&fs[idx * hw..(idx + 1) * hw], gates[idx], dst);
                    }
                })?;
                Ok(Some(Tensor::from_vec(out, [b, c, h, w])?))
            })?;
            if let Some(out) = fast {
                return Ok(out);
            }
        }
        let gate_bc = self.gate_tensor_f32(g_scene)?;
        scale_feature_with_f32_gate(feat, &gate_bc)
    }
}

impl_module_children!(FullPadGate => proj);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::blocks::{PsaBlock, Sppf};
    use folo_core::rng::Rng;

    #[test]
    fn sppf_fused_max_pool_bit_exact_and_psa_hyper_conv_add_parity() {
        let mut rng = Rng::seed(4041);
        // 1. Sppf L1-hot single-pass CPU max pool bit-exact parity (small + parallel >= 16_384, -0.0, +0.0, NaN)
        for &(b, c, h, w) in &[(1usize, 8usize, 5usize, 7usize), (2, 32, 17, 19)] {
            let mut sppf = Sppf::new(c, c, 5, &mut Init::new(&mut rng));
            sppf.eval();
            sppf.fuse_().unwrap();
            let mut data: Vec<f32> = (0..b * c * h * w).map(|_| rng.uniform(-2.0, 2.0)).collect();
            if b == 1 {
                data[0] = -0.0;
                data[1] = 0.0;
                data[h * w + 3] = f32::NAN;
            }
            let x = Tensor::from_vec(data, [b, c, h, w]).unwrap();
            // Compare training-path (3x max_pool2d) vs eval no_grad path (sppf_max_pool_f32)
            let y_ref = sppf.forward(&x).unwrap();
            let y_fast = {
                let _g = no_grad();
                sppf.forward(&x).unwrap()
            };
            let rb: Vec<u32> = y_ref.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let fb: Vec<u32> = y_fast.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            for (i, (&r, &f)) in rb.iter().zip(&fb).enumerate() {
                let (rf, ff) = (f32::from_bits(r), f32::from_bits(f));
                assert!(
                    (rf.is_nan() && ff.is_nan()) || r == f,
                    "sppf bit mismatch {b}x{c}x{h}x{w} idx={i}: ref={rf:?} ({r:#x}) fast={ff:?} ({f:#x})"
                );
            }
        }

        // 2. PsaBlock and HyperContext conv2d_add parity on CPU + GPU (F32 & F16)
        let mut psa = PsaBlock::new(32, &mut Init::new(&mut rng)).unwrap();
        let mut hyper = HyperContext::new(32, 4, &mut Init::new(&mut rng));
        psa.eval();
        psa.fuse_().unwrap();
        hyper.eval();
        hyper.fuse_().unwrap();
        let x = Tensor::rand_uniform([2, 32, 8, 8], -1.0, 1.0, &mut rng);
        let psa_ref = psa.forward(&x).unwrap().to_vec::<f32>().unwrap();
        let psa_inf = {
            let _g = no_grad();
            psa.forward(&x).unwrap().to_vec::<f32>().unwrap()
        };
        let (hyp_ref, _) = hyper.forward_with_scene(&x).unwrap();
        let hyp_ref_v = hyp_ref.to_vec::<f32>().unwrap();
        let (hyp_inf, _) = {
            let _g = no_grad();
            hyper.forward_with_scene(&x).unwrap()
        };
        for (a, b) in psa_inf.iter().zip(&psa_ref) {
            assert!((a - b).abs() < 1e-5, "cpu psa mismatch: {a} vs {b}");
        }
        for (a, b) in hyp_inf.to_vec::<f32>().unwrap().iter().zip(&hyp_ref_v) {
            assert!((a - b).abs() < 1e-5, "cpu hyper mismatch: {a} vs {b}");
        }
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };
        psa.to_device(dev).unwrap();
        hyper.to_device(dev).unwrap();
        let xg = x.to_device(dev).unwrap();
        let psa_g = {
            let _g = no_grad();
            psa.forward(&xg).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
        };
        let (hyp_g, _) = {
            let _g = no_grad();
            hyper.forward_with_scene(&xg).unwrap()
        };
        for (a, b) in psa_g.iter().zip(&psa_ref) {
            assert!((a - b).abs() < 2e-4, "gpu f32 psa mismatch: {a} vs {b}");
        }
        for (a, b) in hyp_g.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap().iter().zip(&hyp_ref_v) {
            assert!((a - b).abs() < 2e-4, "gpu f32 hyper mismatch: {a} vs {b}");
        }
        if ctx.caps().shader_f16 {
            psa.to_dtype(DType::F16).unwrap();
            hyper.to_dtype(DType::F16).unwrap();
            let x16 = xg.to_dtype(DType::F16).unwrap();
            let psa_16 = {
                let _g = no_grad();
                psa.forward(&x16).unwrap()
            };
            let (hyp_16, _) = {
                let _g = no_grad();
                hyper.forward_with_scene(&x16).unwrap()
            };
            assert_eq!(psa_16.dtype(), DType::F16);
            assert_eq!(hyp_16.dtype(), DType::F16);
            for (a, b) in psa_16
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(&psa_ref)
            {
                assert!((a - b).abs() < 1e-2, "gpu f16 psa mismatch: {a} vs {b}");
            }
            for (a, b) in hyp_16
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(&hyp_ref_v)
            {
                assert!((a - b).abs() < 1e-2, "gpu f16 hyper mismatch: {a} vs {b}");
            }
        }
    }
}
