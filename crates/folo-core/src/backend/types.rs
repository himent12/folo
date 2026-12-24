//! View, op descriptions, parameter structs, and optimizer/detector descriptors for [`super::Backend`].

use std::sync::Arc;

use crate::storage::Derived;
use crate::{Layout, Shape, Storage};

pub use crate::ops::muon::{MAX_MUON_STEPS, MuonItem, MuonSettings};

/// A storage plus the layout to read it with.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    /// The buffer.
    pub storage: &'a Storage,
    /// How to read it.
    pub layout: &'a Layout,
    /// Storage's derived cache and owner pointer (in case the public `storage` field was reassigned).
    derived: Option<(&'a Derived, &'a Storage)>,
}

impl<'a> View<'a> {
    /// Pair a storage with a layout.
    pub fn new(storage: &'a Storage, layout: &'a Layout) -> Self {
        View { storage, layout, derived: None }
    }
    pub(crate) fn of_cell(storage: &'a Storage, layout: &'a Layout, derived: &'a Derived) -> Self {
        View { storage, layout, derived: Some((derived, storage)) }
    }
    /// Value derived from this view's data, cached on the storage until its next write.
    pub(crate) fn derived<T: std::any::Any + Send + Sync>(
        &self,
        key: u64,
        make: impl FnOnce() -> T,
    ) -> Arc<T> {
        match self.derived {
            Some((d, owner)) if std::ptr::eq(self.storage, owner) => d.get_or_make(key, make),
            _ => Arc::new(make()),
        }
    }
    /// The logical shape.
    pub fn shape(&self) -> &'a Shape {
        self.layout.shape()
    }
}

macro_rules! named_op_enum {
    ($(#[$em:meta])* pub enum $name:ident { $($var:ident $(($($ty:ty),*))? => $s:literal $(, $doc:literal)?;)* }) => {
        $(#[$em])*
        #[non_exhaustive]
        pub enum $name { $($(#[doc = $doc])? $var $(($($ty),*))?,)* }
        impl $name {
            /// Stable op name used in errors and graph dumps.
            pub fn name(self) -> &'static str { match self { $($name::$var { .. } => $s,)* } }
        }
    };
}

named_op_enum! {
    /// Elementwise ops on one `F32` tensor.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum UnaryOp {
        Neg => "neg"; Abs => "abs"; Exp => "exp"; Log => "log";
        Sqrt => "sqrt"; Rsqrt => "rsqrt"; Recip => "recip"; Square => "square";
        Sin => "sin"; Cos => "cos"; Tanh => "tanh";
        Atan => "atan", "Arctangent in `(-pi/2, pi/2)`.";
        Asin => "asin", "Arcsine of `x` in `[-1, 1]`.";
        Acos => "acos", "Arccosine of `x` in `[-1, 1]`.";
        Erf => "erf", "Error function `2/sqrt(pi) * integral_0^x e^(-t^2) dt`.";
        Sigmoid => "sigmoid";
        Silu => "silu", "`x * sigmoid(x)`.";
        Gelu => "gelu", "Gaussian error linear unit (tanh approximation).";
        Relu => "relu";
        LeakyRelu(f32) => "leaky_relu", "`x` for `x > 0`, else `slope * x`.";
        Hardswish => "hardswish", "`x * relu6(x + 3) / 6`.";
        Softplus => "softplus", "`ln(1 + e^x)`, computed stably.";
        Clamp(f32, f32) => "clamp", "`min(max(x, min), max)`.";
        PowScalar(f32) => "pow_scalar", "`x^p` for scalar `p`.";
        AddScalar(f32) => "add_scalar", "`x + c`.";
        MulScalar(f32) => "mul_scalar", "`x * c`.";
        RSubScalar(f32) => "rsub_scalar", "`c - x`.";
        RDivScalar(f32) => "rdiv_scalar", "`c / x`.";
        DivScalar(f32) => "div_scalar", "`x / c`.";
        MaxScalar(f32) => "max_scalar", "`max(x, c)`.";
        MinScalar(f32) => "min_scalar", "`min(x, c)`.";
        Floor => "floor"; Ceil => "ceil"; Round => "round";
        Sign => "sign", "`-1`, `0`, or `1`.";
    }
}

named_op_enum! {
    /// Elementwise ops on two broadcast-aligned tensors (comparisons produce 0/1 masks).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum BinaryOp {
        Add => "add"; Sub => "sub"; Mul => "mul"; Div => "div";
        Pow => "pow"; Maximum => "maximum"; Minimum => "minimum";
        Atan2 => "atan2", "`atan2(y = a, x = b)` in `[-pi, pi]`.";
        Eq => "eq"; Ne => "ne"; Gt => "gt"; Ge => "ge"; Lt => "lt"; Le => "le";
    }
}

impl BinaryOp {
    /// True for comparisons (0/1 masks without gradient).
    pub fn is_comparison(self) -> bool {
        matches!(self, Self::Eq | Self::Ne | Self::Gt | Self::Ge | Self::Lt | Self::Le)
    }
}

/// Reductions over one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
    /// Index of the first maximum, as `I64`.
    ArgMax,
    /// Index of the first minimum, as `I64`.
    ArgMin,
}

/// Fused post-normalisation activation for [`crate::Tensor::group_norm_act`] and
/// [`crate::Tensor::group_norm_film_act`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NormAct {
    /// Identity (no activation).
    #[default]
    None,
    /// Gaussian error linear unit (tanh approximation, matching [`crate::Tensor::gelu`]).
    Gelu,
    /// Sigmoid linear unit `x * sigmoid(x)` (matching [`crate::Tensor::silu`]).
    Silu,
}

fn out_axis(i: usize, k: usize, s: usize, p: usize, d: usize) -> Option<usize> {
    let eff = d.checked_mul(k.checked_sub(1)?)?.checked_add(1)?;
    i.checked_add(p.checked_mul(2)?)?.checked_sub(eff).map(|v| v / s + 1)
}

/// Geometry of a 2-D convolution (NCHW input, OIHW weight).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2dParams {
    /// Stride `[h, w]`.
    pub stride: [usize; 2],
    /// Zero padding `[h, w]` on both sides.
    pub padding: [usize; 2],
    /// Dilation `[h, w]`.
    pub dilation: [usize; 2],
    /// Number of groups (`C_in` and `C_out` are divisible by it).
    pub groups: usize,
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 }
    }
}

impl Conv2dParams {
    /// Output spatial size `[oh, ow]`, or `None` if empty or arithmetic overflows.
    pub fn output_hw(&self, h: usize, w: usize, kh: usize, kw: usize) -> Option<[usize; 2]> {
        Some([
            out_axis(h, kh, self.stride[0], self.padding[0], self.dilation[0])?,
            out_axis(w, kw, self.stride[1], self.padding[1], self.dilation[1])?,
        ])
    }
}

/// Geometry of a 2-D pooling window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool2dParams {
    /// Window `[h, w]`.
    pub kernel: [usize; 2],
    /// Stride `[h, w]`.
    pub stride: [usize; 2],
    /// Implicit padding `[h, w]` on both sides.
    pub padding: [usize; 2],
}

impl Pool2dParams {
    /// Output spatial size `[oh, ow]`, or `None` if empty or arithmetic overflows.
    pub fn output_hw(&self, h: usize, w: usize) -> Option<[usize; 2]> {
        Some([
            out_axis(h, self.kernel[0], self.stride[0], self.padding[0], 1)?,
            out_axis(w, self.kernel[1], self.stride[1], self.padding[1], 1)?,
        ])
    }
}

/// Settings of [`super::Backend::detect_class_sites`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassSites {
    /// Score threshold (`score > conf`).
    pub conf: f32,
    /// Candidate slots per image.
    pub cap: usize,
}

/// One level of [`super::Backend::detect_decode_sites`].
#[derive(Clone, Copy)]
pub struct SiteLevel<'a> {
    /// Box logits at the slots, `[B, 4*reg_max, cap]`.
    pub raw: View<'a>,
    /// `sites` from [`super::Backend::detect_class_sites`].
    pub sites: View<'a>,
    /// `recs` from [`super::Backend::detect_class_sites`].
    pub recs: View<'a>,
    /// Map width.
    pub width: usize,
    /// Level stride.
    pub stride: f32,
    /// First anchor index of this level.
    pub start: usize,
}

/// One image of [`super::Backend::letterbox_rgb8`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LetterboxImage {
    /// Source `[width, height]`.
    pub src: [usize; 2],
    /// Resized `[width, height]` inside canvas.
    pub resized: [usize; 2],
    /// Top-left `[x, y]` in canvas.
    pub pad: [usize; 2],
    /// Box-prefilter factors `[fx, fy]` (`[1, 1]` = none).
    pub prefilter: [usize; 2],
    /// Offset in `taps` of `x0, x1, wx, y0, y1, wy`.
    pub taps: usize,
}

/// Settings of [`super::Backend::detect_candidates`] and [`super::Backend::detect_candidates_with_iou`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectDecode {
    /// DFL bins per box side.
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
    /// Score threshold (`score > conf`).
    pub conf: f32,
}

/// Words per record of [`super::Backend::detect_candidates`] / [`super::Backend::detect_candidates_with_iou`]:
/// anchor, class, score, x1, y1, x2, y2.
pub const DETECT_RECORD_WORDS: usize = 7;

/// Per-element `f32` update applied by [`super::Backend::optimizer_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum OptimStep {
    /// Coupled-WD SGD (with optional momentum / Nesterov).
    Sgd { lr: f32, momentum: f32, weight_decay: f32, nesterov: bool },
    /// Decoupled or cautious-decoupled SGD (momentum accumulates raw `g`; decay `wd_step * p` gated by `u*p > 0` if `cautious`).
    SgdDecoupled { lr: f32, momentum: f32, wd_step: f32, nesterov: bool, cautious: bool },
    /// Cautious-masked coupled-WD SGD (`same_sign(u, d)` with `n / max(active, 1)` rescaling).
    SgdCautious { lr: f32, momentum: f32, weight_decay: f32, nesterov: bool },
    /// Cautious-masked decoupled SGD (`same_sign(u, g)` with `n / max(active, 1)` rescaling and optional `cautious_wd`).
    SgdDecoupledCautious { lr: f32, momentum: f32, wd_step: f32, nesterov: bool, cautious_wd: bool },
    /// AdamW with optional decoupled weight decay factor `decay = 1 - lr * wd`.
    AdamW {
        decay: Option<f32>,
        beta1: f32,
        one_minus_beta1: f32,
        beta2: f32,
        one_minus_beta2: f32,
        step_size: f32,
        bc2_sqrt: f32,
        eps: f32,
    },
    /// `p = p * a + g * b` (EMA update).
    Axpby { a: f32, b: f32 },
}

/// Reduction kind for [`super::Backend::norm_partials_many`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NormReduce {
    /// Largest `|x|` (NaN propagating).
    AbsMax,
    /// Sum of `((x * h) * h)^2`.
    ScaledSquares,
}

/// One parameter entry for [`super::Backend::optimizer_step_many`].
#[derive(Debug)]
pub struct OptimItem<'a> {
    /// Parameter (`grad.numel()` elements contiguous from 0).
    pub param: &'a mut Storage,
    /// Its gradient.
    pub grad: View<'a>,
    /// State buffers matching `step`.
    pub state: Vec<&'a mut Storage>,
}

/// Running statistics updated in place by [`super::Backend::batch_norm_act`].
#[derive(Debug)]
pub struct RunningUpdate<'a> {
    /// Running mean `[C]` contiguous.
    pub mean: &'a mut Storage,
    /// Running (unbiased) variance `[C]` contiguous.
    pub var: &'a mut Storage,
    /// Batch statistic weight.
    pub momentum: f32,
}

/// 2-D spatial rotary tables `(cos_h, sin_h, cos_w, sin_w)` for [`super::Backend::qkv_qk_norm_rope2d`].
#[derive(Clone, Copy, Debug)]
pub struct Rope2dViews<'a> {
    /// Y-axis cosine table `[grid_h, head_dim / 4]`.
    pub cos_h: View<'a>,
    /// Y-axis sine table `[grid_h, head_dim / 4]`.
    pub sin_h: View<'a>,
    /// X-axis cosine table `[grid_w, head_dim / 4]`.
    pub cos_w: View<'a>,
    /// X-axis sine table `[grid_w, head_dim / 4]`.
    pub sin_w: View<'a>,
    /// Spatial grid height (`grid_h * grid_w == N`).
    pub grid_h: usize,
    /// Spatial grid width (`grid_h * grid_w == N`).
    pub grid_w: usize,
}

/// Parameters for [`super::Backend::qkv_qk_norm_rope2d`] and [`super::Backend::qkv_qk_norm_rope2d_backward`].
#[derive(Clone, Copy, Debug)]
pub struct QkvNormRopeParams<'a> {
    /// Number of attention heads `H` (`3 * D` input has `D = H * head_dim`).
    pub num_heads: usize,
    /// Apply per-head RMSNorm to Q and K before optional 2-D RoPE.
    pub qk_norm: bool,
    /// Optional per-head RMSNorm scale `[head_dim]` for Q.
    pub w_q: Option<View<'a>>,
    /// Optional per-head RMSNorm scale `[head_dim]` for K.
    pub w_k: Option<View<'a>>,
    /// RMSNorm epsilon for Q.
    pub eps_q: f32,
    /// RMSNorm epsilon for K.
    pub eps_k: f32,
    /// Optional 2-D spatial RoPE tables applied to Q and K.
    pub rope2d: Option<Rope2dViews<'a>>,
    /// Save `[2, B, H, N]` F32 `(rstd_q, rstd_k)` for backward (ignored when `!qk_norm`).
    pub save_rstd: bool,
}

/// Parameters for [`super::Backend::flash_attn`] and [`super::Backend::flash_attn_backward`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAttnParams {
    /// Attention score scale (typically `1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Apply causal lower-triangular masking (`k_pos <= past_len + q_pos`).
    pub causal: bool,
    /// Number of cached prefix keys preceding query index 0 (`0` for full self-attention).
    pub past_len: usize,
    /// Output (and backward `grad`) layout: `false` = `[B, H, N_q, head_dim]`, `true` = `[B, N_q, H, head_dim]`.
    pub out_bnhd: bool,
    /// Save `[B, H, N_q]` F32 logsumexp `L` for backward.
    pub save_lse: bool,
}
