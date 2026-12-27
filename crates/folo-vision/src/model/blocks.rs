//! The building blocks of docs/MODEL.md §2: Bottleneck, C3k, C3k2, SPPF, Attention, PSABlock and C2PSA, on top
//! of folo-nn's `ConvBnAct` (MODEL.md's `Conv`).
//!
//! Every block reports its children in canonical order (MODEL.md §5) and draws its initial weights in that
//! same order, so `named_parameters()` gives the documented `.folo` names and one seed gives one model.

use std::cell::RefCell;

use folo_core::Tensor;
use folo_core::cpu::q8::Grid;
use folo_core::rng::Rng;
use folo_nn::{
    Activation, BN_EPS, BN_MOMENTUM, Conv2dConfig, ConvBnAct, Error, Forward, Module, ModuleList, Result,
};
use rayon::prelude::*;

use crate::model::attn_simd::{self, BorrowedF32, is_cpu_f32};

thread_local! {
    /// Reusable per-thread `[b * heads, n, hd]` scratch buffer for [`Attention::attend_and_pe_cpu_fast`] and
    /// [`Attention::attend_and_pe_into_c4`], eliminating both the `O(n²)` `scores` buffer and per-call heap
    /// allocations on hot CPU inference.
    static ATTN_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Cap retained TLS attention scratch vectors (4 MiB per thread) so oversized test shapes do not linger.
const MAX_ATTN_TLS_ELEMS: usize = 1 << 20;

/// Construction context: the model's RNG stream and the BatchNorm options of its config.
pub struct Init<'a> {
    /// The seeded stream every conv weight draws from, in canonical order.
    pub rng: &'a mut Rng,
    /// BatchNorm ε (`folo.config.bn_eps`).
    pub bn_eps: f64,
    /// BatchNorm momentum (`folo.config.bn_momentum`).
    pub bn_momentum: f64,
}

impl<'a> Init<'a> {
    /// docs/MODEL.md's BatchNorm defaults (`eps = 1e-3`, `momentum = 0.03`).
    pub fn new(rng: &'a mut Rng) -> Self {
        Init { rng, bn_eps: BN_EPS, bn_momentum: BN_MOMENTUM }
    }

    /// `Conv(c1→c2, k, s, g, act)` (MODEL.md §2.1).
    pub fn conv_with(
        &mut self,
        c1: usize,
        c2: usize,
        k: usize,
        s: usize,
        g: usize,
        act: Activation,
    ) -> ConvBnAct {
        let cfg = Conv2dConfig::new(c1, c2, k).stride(s).groups(g);
        ConvBnAct::with_config(cfg, act, self.bn_eps, self.bn_momentum, self.rng)
    }

    /// `Conv(c1→c2, k, s)` with SiLU.
    pub fn conv(&mut self, c1: usize, c2: usize, k: usize, s: usize) -> ConvBnAct {
        self.conv_with(c1, c2, k, s, 1, Activation::Silu)
    }
}

/// Fold every BatchNorm of a block into its conv, in place (docs/MODEL.md §9.1).
pub trait Fuse {
    /// Fuse in place; a no-op for parts already fused.
    fn fuse_(&mut self) -> Result<()>;
}

impl Fuse for ConvBnAct {
    fn fuse_(&mut self) -> Result<()> {
        ConvBnAct::fuse_(self)
    }
}

impl<M: Fuse> Fuse for Option<M> {
    fn fuse_(&mut self) -> Result<()> {
        if let Some(m) = self {
            m.fuse_()?;
        }
        Ok(())
    }
}

impl<M: Fuse> Fuse for ModuleList<M> {
    fn fuse_(&mut self) -> Result<()> {
        self.items_mut().iter_mut().try_for_each(Fuse::fuse_)
    }
}

/// Implement [`Module::visit_children`] in canonical field order for a struct.
macro_rules! impl_module_children {
    ($ty:ty => $($item:tt),+ $(,)?) => {
        impl folo_nn::Module for $ty {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn folo_nn::Module)) {
                $(crate::model::blocks::impl_module_children!(@visit self, f, $item);)+
            }
        }
    };
    (@visit $self:ident, $f:ident, (opt $name:literal: $field:ident)) => {
        if let Some(child) = &$self.$field {
            $f($name, child);
        }
    };
    (@visit $self:ident, $f:ident, (flat $field:ident)) => {
        $self.$field.visit_children($f);
    };
    (@visit $self:ident, $f:ident, ($name:literal: $field:ident)) => {
        $f($name, &$self.$field);
    };
    (@visit $self:ident, $f:ident, $field:ident) => {
        $f(stringify!($field), &$self.$field);
    };
}
pub(crate) use impl_module_children;

/// Implement [`Fuse::fuse_`] by fusing each listed field in order.
macro_rules! impl_fuse {
    ($ty:ty => $($field:ident),+ $(,)?) => {
        impl crate::model::blocks::Fuse for $ty {
            fn fuse_(&mut self) -> folo_nn::Result<()> {
                $(self.$field.fuse_()?;)+
                Ok(())
            }
        }
    };
}
pub(crate) use impl_fuse;

/// `int(c · e)` of MODEL.md (truncation).
fn hidden(c: usize, e: f64) -> usize {
    (c as f64 * e) as usize
}

/// docs/MODEL.md §2.2: `Bottleneck(c1→c2, k=(3,3), e, shortcut=true)`. Residual when `c1 == c2`.
/// Tensor names: `cv1.*`, `cv2.*`.
pub struct Bottleneck {
    /// `Conv(c1→h, 3, 1)`.
    pub cv1: ConvBnAct,
    /// `Conv(h→c2, 3, 1)`.
    pub cv2: ConvBnAct,
    /// Whether the input is added to the output.
    pub residual: bool,
}

impl Bottleneck {
    /// `Bottleneck(c1→c2, k=(3,3), e)` with the shortcut on (it applies only when `c1 == c2`).
    pub fn new(c1: usize, c2: usize, e: f64, init: &mut Init) -> Self {
        let h = hidden(c2, e);
        let cv1 = init.conv(c1, h, 3, 1);
        let cv2 = init.conv(h, c2, 3, 1);
        Bottleneck { cv1, cv2, residual: c1 == c2 }
    }
}

impl_module_children!(Bottleneck => cv1, cv2);
impl_fuse!(Bottleneck => cv1, cv2);

impl Forward for Bottleneck {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.cv2.forward(&self.cv1.forward(x)?)?;
        Ok(if self.residual { y.add_into_unique(x)? } else { y })
    }
}

/// docs/MODEL.md §2.3: `C3k(c1→c2, n=2, e=0.5)`. Tensor names: `cv1.*`, `cv2.*`, `cv3.*`, `block{j}.*`.
pub struct C3k {
    /// `Conv(c1→h, 1, 1)`, the bottleneck path.
    pub cv1: ConvBnAct,
    /// `Conv(c1→h, 1, 1)`, the bypass.
    pub cv2: ConvBnAct,
    /// `Conv(2h→c2, 1, 1)`.
    pub cv3: ConvBnAct,
    /// `n` bottlenecks `h→h`, `e = 1.0`.
    pub blocks: ModuleList<Bottleneck>,
}

impl C3k {
    /// `C3k(c1→c2, n, e)`.
    pub fn new(c1: usize, c2: usize, n: usize, e: f64, init: &mut Init) -> Self {
        let h = hidden(c2, e);
        let cv1 = init.conv(c1, h, 1, 1);
        let cv2 = init.conv(c1, h, 1, 1);
        let cv3 = init.conv(2 * h, c2, 1, 1);
        let blocks = (0..n).map(|_| Bottleneck::new(h, h, 1.0, init)).collect();
        C3k { cv1, cv2, cv3, blocks: ModuleList::with_prefix("block", blocks) }
    }
}

impl_module_children!(C3k => cv1, cv2, cv3, (flat blocks));
impl_fuse!(C3k => cv1, cv2, cv3, blocks);

impl Forward for C3k {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.blocks.forward(&self.cv1.forward(x)?)?;
        let b = self.cv2.forward(x)?;
        self.cv3.forward_cat(&[&a, &b])
    }
}

/// An inner block of a [`C3k2`]: a [`C3k`] when `c3k`, else a [`Bottleneck`] (`e = 0.5`).
pub enum C3k2Block {
    /// `Bottleneck(c→c, k=(3,3), e=0.5)`.
    Bottleneck(Bottleneck),
    /// `C3k(c→c, n=2, e=0.5)`.
    C3k(C3k),
}

macro_rules! match_c3k2 {
    ($self:expr, |$b:ident| $body:expr) => {
        match $self {
            Self::Bottleneck($b) => $body,
            Self::C3k($b) => $body,
        }
    };
}

impl Module for C3k2Block {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match_c3k2!(self, |b| b.visit_children(f))
    }
}

impl Forward for C3k2Block {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match_c3k2!(self, |b| b.forward(x))
    }
}

impl Fuse for C3k2Block {
    fn fuse_(&mut self) -> Result<()> {
        match_c3k2!(self, |b| b.fuse_())
    }
}

/// docs/MODEL.md §2.4: `C3k2(c1→c2, n, c3k, e)`. Tensor names: `cv1.*`, `cv2.*`, `block{i}.*`.
pub struct C3k2 {
    /// `Conv(c1→2c, 1, 1)`, split into `[c, c]`.
    pub cv1: ConvBnAct,
    /// `Conv((2+n)·c → c2, 1, 1)`.
    pub cv2: ConvBnAct,
    /// The `n` inner blocks, applied in a chain to the second half of `cv1`.
    pub blocks: ModuleList<C3k2Block>,
    c: usize,
}

/// First projection of a top-down neck stage. V2 also has a P2 detail tap.
pub(super) fn project_neck(
    entry: &ConvBnAct,
    low: &Tensor,
    skip: &Tensor,
    detail: Option<&Tensor>,
) -> Result<Tensor> {
    let conv = &entry.conv;
    if entry.is_fused()
        && conv.config().params() == folo_core::Conv2dParams::default()
        && let Some(bias) = &conv.bias
    {
        let y = if low.device().is_cpu() && entry.act == Activation::Silu {
            folo_core::cpu::try_project_upcat2x_silu(low, skip, detail, &conv.weight, bias)?
        } else if low.device().is_cpu() && detail.is_none() {
            folo_core::cpu::try_project_upcat2x(low, skip, &conv.weight, bias, entry.act.unary_op())?
        } else if low.device().is_gpu() && entry.act == Activation::Silu {
            folo_gpu::try_project_upcat2x(low, skip, detail, &conv.weight, bias)?
        } else {
            None
        };
        if let Some(y) = y {
            return Ok(y);
        }
    }
    let up = low.upsample_nearest2d(2)?;
    match detail {
        Some(t) => entry.forward_cat(&[&up, skip, t]),
        None => entry.forward_cat(&[&up, skip]),
    }
}

impl C3k2 {
    /// `C3k2(c1→c2, n, c3k, e)`.
    pub fn new(c1: usize, c2: usize, n: usize, c3k: bool, e: f64, init: &mut Init) -> Self {
        let c = hidden(c2, e);
        let cv1 = init.conv(c1, 2 * c, 1, 1);
        let cv2 = init.conv((2 + n) * c, c2, 1, 1);
        let blocks = (0..n)
            .map(|_| {
                if c3k {
                    C3k2Block::C3k(C3k::new(c, c, 2, 0.5, init))
                } else {
                    C3k2Block::Bottleneck(Bottleneck::new(c, c, 0.5, init))
                }
            })
            .collect();
        C3k2 { cv1, cv2, blocks: ModuleList::with_prefix("block", blocks), c }
    }

    /// `forward(&Tensor::cat(xs, 1))` without writing the concatenation when the convs run fused
    /// ([`ConvBnAct::forward_cat`]).
    pub fn forward_cat(&self, xs: &[&Tensor]) -> Result<Tensor> {
        self.finish(self.cv1.forward_cat(xs)?)
    }

    /// Apply the entry projection before expanding the coarse spatial grid, when eligible.
    pub(super) fn forward_upcat(&self, low: &Tensor, skip: &Tensor) -> Result<Tensor> {
        self.finish(project_neck(&self.cv1, low, skip, None)?)
    }

    fn finish(&self, y: Tensor) -> Result<Tensor> {
        // `cat(split(y), b_1, ..)` is `cat(y, b_1, ..)`: cv2 reads y whole, and the chain starts on its
        // second half (a channel slice, read in place by the CPU conv).
        let mut outs: Vec<Tensor> = Vec::with_capacity(self.blocks.len());
        for b in self.blocks.iter() {
            let next = match outs.last() {
                Some(prev) => b.forward(prev)?,
                None => b.forward(&y.narrow(1, self.c, self.c)?)?,
            };
            outs.push(next);
        }
        let mut parts = Vec::with_capacity(1 + outs.len());
        parts.push(&y);
        parts.extend(&outs);
        self.cv2.forward_cat(&parts)
    }
}

impl_module_children!(C3k2 => cv1, cv2, (flat blocks));
impl_fuse!(C3k2 => cv1, cv2, blocks);

impl Forward for C3k2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_cat(&[x])
    }
}

/// docs/MODEL.md §2.5: `SPPF(c1→c2, k=5)`, three chained `k × k` max pools (stride 1, padding `k / 2`).
/// Tensor names: `cv1.*`, `cv2.*`.
pub struct Sppf {
    /// `Conv(c1→c1/2, 1, 1)` with SiLU.
    pub cv1: ConvBnAct,
    /// `Conv(4·(c1/2)→c2, 1, 1)`.
    pub cv2: ConvBnAct,
    /// Pool window.
    pub k: usize,
}

impl Sppf {
    /// `SPPF(c1→c2, k)`.
    pub fn new(c1: usize, c2: usize, k: usize, init: &mut Init) -> Self {
        let h = c1 / 2;
        Sppf { cv1: init.conv(c1, h, 1, 1), cv2: init.conv(4 * h, c2, 1, 1), k }
    }
}

impl_module_children!(Sppf => cv1, cv2);
impl_fuse!(Sppf => cv1, cv2);

impl Forward for Sppf {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y0 = self.cv1.forward(x)?;
        if self.k == 5
            && !folo_core::is_grad_enabled()
            && let Some(cat) = folo_gpu::try_sppf_maxpool3(&y0)?
        {
            return self.cv2.forward(&cat);
        }
        if !folo_core::is_grad_enabled()
            && y0.device().is_cpu()
            && y0.dtype() == folo_core::DType::F32
            && self.k >= 1
            && self.k % 2 == 1
        {
            let [y1, y2, y3] = sppf_max_pool_f32(&y0, self.k)?;
            return self.cv2.forward_cat(&[&y0, &y1, &y2, &y3]);
        }
        let pool = |t: &Tensor| t.max_pool2d(self.k, 1, self.k / 2);
        let y1 = pool(&y0)?;
        let y2 = pool(&y1)?;
        let y3 = pool(&y2)?;
        self.cv2.forward_cat(&[&y0, &y1, &y2, &y3])
    }
}

#[inline]
fn sppf_max_step(cur: f32, cand: f32) -> f32 {
    if cand > cur || (cand.is_nan() && !cur.is_nan()) { cand } else { cur }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sppf_max_avx2(
    best: std::arch::x86_64::__m256,
    cand: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let mask =
        _mm256_and_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(cand, best), _mm256_cmp_ps::<_CMP_ORD_Q>(best, best));
    _mm256_blendv_ps(best, cand, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sppf_horiz_interior_avx2(row: &[f32], k: usize, pad: usize, w: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let (end, rp, dp) = (w - pad, row.as_ptr(), dst.as_mut_ptr());
    let mut x = pad;
    while x + 8 <= end {
        let mut best = unsafe { _mm256_loadu_ps(rp.add(x - pad)) };
        for t in 1..k {
            best = unsafe { sppf_max_avx2(best, _mm256_loadu_ps(rp.add(x - pad + t))) };
        }
        unsafe { _mm256_storeu_ps(dp.add(x), best) };
        x += 8;
    }
    for x in x..end {
        dst[x] = row[x - pad + 1..x - pad + k].iter().copied().fold(row[x - pad], sppf_max_step);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sppf_vert_row_avx2(tmp: &[f32], y0: usize, y1: usize, w: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let (tp, dp, mut x) = (tmp.as_ptr(), dst.as_mut_ptr(), 0usize);
    while x + 8 <= w {
        let mut best = unsafe { _mm256_loadu_ps(tp.add(y0 * w + x)) };
        for r in (y0 + 1)..y1 {
            best = unsafe { sppf_max_avx2(best, _mm256_loadu_ps(tp.add(r * w + x))) };
        }
        unsafe { _mm256_storeu_ps(dp.add(x), best) };
        x += 8;
    }
    for (x, out) in dst.iter_mut().enumerate().skip(x) {
        *out = ((y0 + 1)..y1).fold(tmp[y0 * w + x], |best, r| sppf_max_step(best, tmp[r * w + x]));
    }
}

fn sppf_pool_plane_once(src: &[f32], dst: &mut [f32], tmp: &mut [f32], h: usize, w: usize, k: usize) {
    if k == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let pad = k / 2;
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    for y in 0..h {
        let (row, trow) = (&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w]);
        let left_end = pad.min(w);
        for (x, out) in trow.iter_mut().enumerate().take(left_end) {
            *out = row[1..(x + pad + 1).min(w)].iter().copied().fold(row[0], sppf_max_step);
        }
        for (x, out) in trow.iter_mut().enumerate().skip(w.saturating_sub(pad).max(left_end)) {
            let x0 = x.saturating_sub(pad);
            *out = row[x0 + 1..w].iter().copied().fold(row[x0], sppf_max_step);
        }
        if w <= 2 * pad {
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2 && w - 2 * pad >= 8 {
            // SAFETY: AVX2 detected above and each interior window is inside the row.
            unsafe { sppf_horiz_interior_avx2(row, k, pad, w, trow) };
            continue;
        }
        for x in pad..w - pad {
            trow[x] = row[x - pad + 1..=x + pad].iter().copied().fold(row[x - pad], sppf_max_step);
        }
    }
    for y in 0..h {
        let (y0, y1, drow) = (y.saturating_sub(pad), (y + pad + 1).min(h), &mut dst[y * w..(y + 1) * w]);
        #[cfg(target_arch = "x86_64")]
        if avx2 && w >= 8 {
            // SAFETY: AVX2 detected above and `y0 < y1 <= h`, `tmp.len() >= h * w`, `drow.len() == w`.
            unsafe { sppf_vert_row_avx2(tmp, y0, y1, w, drow) };
            continue;
        }
        for (x, out) in drow.iter_mut().enumerate() {
            *out = ((y0 + 1)..y1).fold(tmp[y0 * w + x], |best, r| sppf_max_step(best, tmp[r * w + x]));
        }
    }
}

/// L1-hot single-pass CPU `SPPF` 3-stage separable max pool: runs `y0 -> y1 -> y2 -> y3` per `(b, c)` plane
/// in one pass (bit-exact with three chained `max_pool2d(k, 1, k/2)` calls, including `NaN` and `-0.0`).
fn sppf_max_pool_f32(y0: &Tensor, k: usize) -> Result<[Tensor; 3]> {
    let (b, c, h, w) = y0.dims4()?;
    let (hw, total) = (h * w, b * c * h * w);
    if total == 0 {
        return Ok(std::array::from_fn(|_| Tensor::zeros([b, c, h, w])));
    }
    let (mut y1, mut y2, mut y3) = (
        folo_core::cpu::take_buffer(total),
        folo_core::cpu::take_buffer(total),
        folo_core::cpu::take_buffer(total),
    );
    let run3 = |sp: &[f32], p1: &mut [f32], p2: &mut [f32], p3: &mut [f32], tmp: &mut [f32]| {
        sppf_pool_plane_once(sp, p1, tmp, h, w, k);
        sppf_pool_plane_once(p1, p2, tmp, h, w, k);
        sppf_pool_plane_once(p2, p3, tmp, h, w, k);
    };
    if total < 16_384 {
        y0.with_f32_slice(|src| {
            let mut tmp = vec![0.0f32; hw];
            for (((sp, p1), p2), p3) in src
                .chunks_exact(hw)
                .zip(y1.chunks_exact_mut(hw))
                .zip(y2.chunks_exact_mut(hw))
                .zip(y3.chunks_exact_mut(hw))
            {
                run3(sp, p1, p2, p3, &mut tmp);
            }
        })?;
    } else {
        // Copy out before entering Rayon so no storage `RwLockReadGuard` is ever held across parallel work.
        let src = y0.to_vec::<f32>()?;
        y1.par_chunks_exact_mut(hw)
            .zip(y2.par_chunks_exact_mut(hw))
            .zip(y3.par_chunks_exact_mut(hw))
            .enumerate()
            .for_each_init(
                || vec![0.0f32; hw],
                |tmp, (idx, ((p1, p2), p3))| run3(&src[idx * hw..(idx + 1) * hw], p1, p2, p3, tmp),
            );
    }
    Ok([
        Tensor::from_vec(y1, [b, c, h, w])?,
        Tensor::from_vec(y2, [b, c, h, w])?,
        Tensor::from_vec(y3, [b, c, h, w])?,
    ])
}

/// docs/MODEL.md §2.6: multi-head self-attention over the `H·W` positions. Tensor names: `qkv.*`, `proj.*`,
/// `pe.*`.
pub struct Attention {
    /// `Conv(C → C + 2·kd·heads, 1, 1, act=none)`.
    pub qkv: ConvBnAct,
    /// `Conv(C→C, 1, 1, act=none)`.
    pub proj: ConvBnAct,
    /// Positional encoding, depthwise `Conv(C→C, 3, 1, g=C, act=none)` on `v`.
    pub pe: ConvBnAct,
    /// Number of heads.
    pub heads: usize,
    /// Query / key width per head, `hd / 2`.
    pub key_dim: usize,
    /// Value width per head, `C / heads`.
    pub head_dim: usize,
}

impl Attention {
    /// `Attention(C, heads)`. `C` must be divisible by `heads`.
    pub fn new(c: usize, heads: usize, init: &mut Init) -> Result<Self> {
        if heads == 0 || !c.is_multiple_of(heads) || c / heads < 2 {
            return Err(Error::Invalid(format!(
                "Attention: {c} channels cannot be split into {heads} heads"
            )));
        }
        let head_dim = c / heads;
        let key_dim = head_dim / 2;
        let qkv = init.conv_with(c, c + 2 * key_dim * heads, 1, 1, 1, Activation::Identity);
        let proj = init.conv_with(c, c, 1, 1, 1, Activation::Identity);
        let pe = init.conv_with(c, c, 3, 1, c, Activation::Identity);
        Ok(Attention { qkv, proj, pe, heads, key_dim, head_dim })
    }

    /// Computes `o + pe(v)` from `qkv` (`[b, heads * (2 * kd + hd), h, w]`), shared by [`Attention::forward`]
    /// and the quantised graph walk (`model::quant::walk`).
    ///
    /// On CPU `F32` under `no_grad` with a standard fused 3×3 depthwise `pe`, runs directly on `qkv`'s slices
    /// via strided GEMMs, in-place scaled softmax, and fused `o += pe(v)` with zero intermediate Q/K/V/attn
    /// copies or `pe` buffer allocations; falls back to generic tensor ops otherwise.
    pub(crate) fn attend_and_pe(&self, qkv: &Tensor, b: usize, h: usize, w: usize) -> Result<Tensor> {
        let (heads, kd, hd) = (self.heads, self.key_dim, self.head_dim);
        let c = heads * hd;
        let n = h * w;
        if let Some(out) = self.attend_and_pe_cpu_fast(qkv, b, h, w)? {
            return Ok(out);
        }
        let qkv = qkv.reshape([b, heads, 2 * kd + hd, n])?;
        let q = qkv.narrow(2, 0, kd)?;
        let k = qkv.narrow(2, kd, kd)?;
        let v = qkv.narrow(2, 2 * kd, hd)?;
        // A[b, h, i, j] = softmax_j(scale · Σ_d q[d, i] · k[d, j]).
        let scale = (kd as f64).powf(-0.5) as f32;
        let attn = q.transpose(2, 3)?.matmul(&k)?.mul_scalar(scale)?.softmax(-1)?;
        // o[b, h, d, i] = Σ_j v[d, j] · A[i, j].
        let o = v.matmul(&attn.transpose(2, 3)?)?.reshape([b, c, h, w])?;
        let v = v.reshape([b, c, h, w])?;
        Ok(o.add(&self.pe.forward(&v)?)?)
    }

    fn cpu_fast_eligible(&self, qkv: &Tensor, b: usize, h: usize, w: usize) -> Option<(usize, usize)> {
        let (heads, kd, hd) = (self.heads, self.key_dim, self.head_dim);
        let (c, n) = (heads.checked_mul(hd)?, h.checked_mul(w)?);
        let qkv_c = kd.checked_mul(2)?.checked_add(hd)?.checked_mul(heads)?;
        let _ = (n.checked_mul(n)?, b.checked_mul(c)?.checked_mul(n)?);
        let pe = self.pe.conv.config();
        let ok = !folo_core::is_grad_enabled()
            && b > 0
            && h > 0
            && w > 0
            && heads > 0
            && kd > 0
            && hd > 0
            && is_cpu_f32(qkv, &[b, qkv_c, h, w])
            && self.pe.bn.is_none()
            && self.pe.act == Activation::Identity
            && (pe.in_channels, pe.out_channels, pe.kernel, pe.stride, pe.padding, pe.dilation, pe.groups)
                == (c, c, 3, 1, 1, 1, c)
            && is_cpu_f32(&self.pe.conv.weight, &[c, 1, 3, 3])
            && self.pe.conv.bias.as_ref().is_none_or(|bias| is_cpu_f32(bias, &[c]));
        ok.then_some((c, n))
    }

    /// Write `out_plane[p] = o_head[p * hd + d] + pe(v)[p]` for one `(bi, ch)` plane in a single pass.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn write_o_plus_pe_plane_f32(
        o_head: &[f32],
        hd: usize,
        d: usize,
        v_plane: &[f32],
        w9: &[f32],
        bias: f32,
        h: usize,
        w: usize,
        out_plane: &mut [f32],
    ) {
        if h >= 3 && w >= 3 {
            let [w00, w01, w02, w10, w11, w12, w20, w21, w22] = w9[..9].try_into().unwrap();
            for y in 1..h - 1 {
                let (r0, r1, r2) = (
                    &v_plane[(y - 1) * w..y * w],
                    &v_plane[y * w..(y + 1) * w],
                    &v_plane[(y + 1) * w..(y + 2) * w],
                );
                let dst = &mut out_plane[y * w..(y + 1) * w];
                for x in 1..w - 1 {
                    let taps = w00 * r0[x - 1]
                        + w01 * r0[x]
                        + w02 * r0[x + 1]
                        + w10 * r1[x - 1]
                        + w11 * r1[x]
                        + w12 * r1[x + 1]
                        + w20 * r2[x - 1]
                        + w21 * r2[x]
                        + w22 * r2[x + 1];
                    dst[x] = o_head[(y * w + x) * hd + d] + (taps + bias);
                }
            }
        }
        let border = |y: usize, x: usize| -> f32 {
            let mut taps = 0.0f32;
            for ky in 0..3usize {
                let iy = y + ky;
                if iy == 0 || iy > h {
                    continue;
                }
                let row = &v_plane[(iy - 1) * w..iy * w];
                for kx in 0..3usize {
                    let ix = x + kx;
                    if ix > 0 && ix <= w {
                        taps += w9[ky * 3 + kx] * row[ix - 1];
                    }
                }
            }
            o_head[(y * w + x) * hd + d] + (taps + bias)
        };
        for x in 0..w {
            out_plane[x] = border(0, x);
            if h > 1 {
                out_plane[(h - 1) * w + x] = border(h - 1, x);
            }
        }
        for y in 1..h.saturating_sub(1) {
            out_plane[y * w] = border(y, 0);
            if w > 1 {
                out_plane[y * w + w - 1] = border(y, w - 1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn write_channel_plane(
        &self,
        o_bnhd: &[f32],
        qkv_s: &[f32],
        pe_w: &[f32],
        pe_b: Option<&[f32]>,
        bi: usize,
        ch: usize,
        h: usize,
        w: usize,
        out_plane: &mut [f32],
    ) {
        let (heads, kd, hd, n) = (self.heads, self.key_dim, self.head_dim, h * w);
        let (hi, d) = (ch / hd, ch % hd);
        let o_head = &o_bnhd[(bi * heads + hi) * n * hd..(bi * heads + hi + 1) * n * hd];
        let v_off = (bi * heads + hi) * (2 * kd + hd) * n + (2 * kd + d) * n;
        Self::write_o_plus_pe_plane_f32(
            o_head,
            hd,
            d,
            &qkv_s[v_off..v_off + n],
            &pe_w[ch * 9..ch * 9 + 9],
            pe_b.map_or(0.0, |bs| bs[ch]),
            h,
            w,
            out_plane,
        );
    }

    fn run_fused_attn_with_pe(
        &self,
        qkv: &Tensor,
        b: usize,
        c: usize,
        n: usize,
        mut on_ready: impl FnMut(&[f32], &[f32], &[f32], Option<&[f32]>),
    ) -> Result<()> {
        let scale = (self.key_dim as f64).powf(-0.5) as f32;
        let pe_w = BorrowedF32::prepare(&self.pe.conv.weight, &[qkv])?;
        let pe_b = BorrowedF32::prepare_opt(self.pe.conv.bias.as_ref(), &[qkv, &self.pe.conv.weight])?;
        attn_simd::with_tls_f32_scratch(&ATTN_SCRATCH, b * c * n, MAX_ATTN_TLS_ELEMS, |o_bnhd| {
            qkv.with_f32_slice(|qkv_s| {
                pe_w.with_slice(|ws| {
                    BorrowedF32::with_opt_slice(pe_b.as_ref(), |bs| {
                        attn_simd::fused_attn_o_bnhd(
                            qkv_s,
                            b,
                            self.heads,
                            self.key_dim,
                            self.head_dim,
                            n,
                            scale,
                            o_bnhd,
                        );
                        on_ready(o_bnhd, qkv_s, ws, bs);
                        Ok(())
                    })
                })
            })?
        })?;
        Ok(())
    }

    fn attend_and_pe_cpu_fast(&self, qkv: &Tensor, b: usize, h: usize, w: usize) -> Result<Option<Tensor>> {
        let Some((c, n)) = self.cpu_fast_eligible(qkv, b, h, w) else {
            return Ok(None);
        };
        let mut out = folo_core::cpu::take_buffer(b * c * n);
        self.run_fused_attn_with_pe(qkv, b, c, n, |o_bnhd, qkv_s, pe_w, pe_b| {
            let write_plane = |(idx, out_plane): (usize, &mut [f32])| {
                self.write_channel_plane(o_bnhd, qkv_s, pe_w, pe_b, idx / c, idx % c, h, w, out_plane);
            };
            if out.len() >= 16_384 {
                out.par_chunks_mut(n).enumerate().for_each(write_plane);
            } else {
                out.chunks_mut(n).enumerate().for_each(write_plane);
            }
        })?;
        Ok(Some(Tensor::from_vec(out, [b, c, h, w])?))
    }

    /// Fused `o + pe(v)` directly into C4 `u8` codes (`out_u32` of length `>= b * (c / 4) * h * w`) using
    /// per-channel `grids`, skipping intermediate `f32` `Tensor` allocation and a separate quantisation pass.
    /// Returns `Ok(true)` when executed on the fast CPU path, or `Ok(false)` to fall back to generic ops.
    pub(crate) fn attend_and_pe_into_c4(
        &self,
        qkv: &Tensor,
        b: usize,
        h: usize,
        w: usize,
        grids: &[Grid],
        out_u32: &mut [u32],
    ) -> Result<bool> {
        let Some((c, n)) = self.cpu_fast_eligible(qkv, b, h, w) else {
            return Ok(false);
        };
        if !c.is_multiple_of(4) || grids.len() != c {
            return Ok(false);
        }
        let groups = c / 4;
        let total_words = b * groups * n;
        if out_u32.len() < total_words {
            return Ok(false);
        }
        self.run_fused_attn_with_pe(qkv, b, c, n, |o_bnhd, qkv_s, pe_w, pe_b| {
            // Fused per-C4-group: compute `o + pe(v)` for 4 channels into a tiny L1 buffer (`4*n` floats)
            // and immediately pack all 4 channels into C4 `u32` words.
            let fuse_group = |buf4: &mut Vec<f32>, (ig, dst_c4): (usize, &mut [u32])| {
                if buf4.len() < 4 * n {
                    buf4.resize(4 * n, 0.0);
                }
                let (bi, ch0) = (ig / groups, 4 * (ig % groups));
                for (t, plane) in buf4[..4 * n].chunks_exact_mut(n).enumerate() {
                    self.write_channel_plane(o_bnhd, qkv_s, pe_w, pe_b, bi, ch0 + t, h, w, plane);
                }
                let (p0, p1, p2, p3) =
                    (&buf4[..n], &buf4[n..2 * n], &buf4[2 * n..3 * n], &buf4[3 * n..4 * n]);
                let [g0, g1, g2, g3] = [grids[ch0], grids[ch0 + 1], grids[ch0 + 2], grids[ch0 + 3]];
                for p in 0..n {
                    dst_c4[p] = u32::from_le_bytes([
                        g0.quantize(p0[p]),
                        g1.quantize(p1[p]),
                        g2.quantize(p2[p]),
                        g3.quantize(p3[p]),
                    ]);
                }
            };
            if b * c * n >= 16_384 {
                out_u32[..total_words]
                    .par_chunks_exact_mut(n)
                    .enumerate()
                    .for_each_init(|| Vec::with_capacity(4 * n), fuse_group);
            } else {
                let mut buf4 = vec![0.0f32; 4 * n];
                out_u32[..total_words]
                    .chunks_exact_mut(n)
                    .enumerate()
                    .for_each(|item| fuse_group(&mut buf4, item));
            }
        })?;
        Ok(true)
    }
}

impl_module_children!(Attention => qkv, proj, pe);
impl_fuse!(Attention => qkv, proj, pe);

impl Forward for Attention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _, h, w) = x.dims4()?;
        let qkv = self.qkv.forward(x)?;
        let pin = self.attend_and_pe(&qkv, b, h, w)?;
        self.proj.forward(&pin)
    }
}

/// docs/MODEL.md §2.7: `PSABlock(c)`, attention then a feed-forward, both residual. Tensor names: `attn.*`,
/// `ffn1.*`, `ffn2.*`.
pub struct PsaBlock {
    /// `Attention(c, heads = max(c / 64, 1))`.
    pub attn: Attention,
    /// `Conv(c→2c, 1, 1)` with SiLU.
    pub ffn1: ConvBnAct,
    /// `Conv(2c→c, 1, 1, act=none)`.
    pub ffn2: ConvBnAct,
}

impl PsaBlock {
    /// `PSABlock(c)`.
    pub fn new(c: usize, init: &mut Init) -> Result<Self> {
        let attn = Attention::new(c, (c / 64).max(1), init)?;
        let ffn1 = init.conv(c, 2 * c, 1, 1);
        let ffn2 = init.conv_with(2 * c, c, 1, 1, 1, Activation::Identity);
        Ok(PsaBlock { attn, ffn1, ffn2 })
    }
}

impl_module_children!(PsaBlock => attn, ffn1, ffn2);
impl_fuse!(PsaBlock => attn, ffn1, ffn2);

/// Fuse the residual addition on non-CPU backends with a fused `conv2d_add` kernel when the
/// convolution and tensor layout permit it; CPU uses `ConvBnAct::forward` + [`Tensor::add_into_unique`].
pub(super) fn try_fused_conv_add(cba: &ConvBnAct, inp: &Tensor, residual: &Tensor) -> Result<Option<Tensor>> {
    if !folo_core::is_grad_enabled()
        && !inp.device().is_cpu()
        && folo_core::autocast_dtype().is_none()
        && cba.is_fused()
        && cba.act == Activation::Identity
        && inp.dtype() == cba.conv.weight.dtype()
        && residual.dtype() == inp.dtype()
        && residual.is_contiguous()
        && residual.layout().offset() == 0
    {
        let p = cba.conv.config().params();
        return Ok(Some(inp.conv2d_add(&cba.conv.weight, cba.conv.bias.as_ref(), residual, &p)?));
    }
    Ok(None)
}

fn forward_conv_add(cba: &ConvBnAct, inp: &Tensor, residual: &Tensor) -> Result<Tensor> {
    match try_fused_conv_add(cba, inp, residual)? {
        Some(out) => Ok(out),
        None => Ok(cba.forward(inp)?.add_into_unique(residual)?),
    }
}

impl Forward for PsaBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _, h, w) = x.dims4()?;
        let qkv = self.attn.qkv.forward(x)?;
        let pin = self.attn.attend_and_pe(&qkv, b, h, w)?;
        let x = forward_conv_add(&self.attn.proj, &pin, x)?;
        let h = self.ffn1.forward(&x)?;
        forward_conv_add(&self.ffn2, &h, &x)
    }
}

/// docs/MODEL.md §2.7: `C2PSA(c1→c1, n)`. Tensor names: `cv1.*`, `cv2.*`, `block{i}.*`.
pub struct C2Psa {
    /// `Conv(c1→2c, 1, 1)`, split into `[c, c]` with `c = c1 / 2`.
    pub cv1: ConvBnAct,
    /// `Conv(2c→c1, 1, 1)`.
    pub cv2: ConvBnAct,
    /// `n` PSA blocks applied in sequence to the second half.
    pub blocks: ModuleList<PsaBlock>,
    c: usize,
}

impl C2Psa {
    /// `C2PSA(c1→c1, n)`.
    pub fn new(c1: usize, n: usize, init: &mut Init) -> Result<Self> {
        let c = c1 / 2;
        let cv1 = init.conv(c1, 2 * c, 1, 1);
        let cv2 = init.conv(2 * c, c1, 1, 1);
        let blocks = (0..n).map(|_| PsaBlock::new(c, init)).collect::<Result<Vec<_>>>()?;
        Ok(C2Psa { cv1, cv2, blocks: ModuleList::with_prefix("block", blocks), c })
    }

    /// Heads of each attention block, `max(c1 / 2 / 64, 1)`.
    pub fn heads(&self) -> usize {
        self.blocks.items().first().map_or(0, |b| b.attn.heads)
    }
}

impl_module_children!(C2Psa => cv1, cv2, (flat blocks));
impl_fuse!(C2Psa => cv1, cv2, blocks);

impl Forward for C2Psa {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.cv1.forward(x)?;
        let ab = y.split_sizes(&[self.c, self.c], 1)?;
        let b = self.blocks.forward(&ab[1])?;
        self.cv2.forward_cat(&[&ab[0], &b])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::no_grad;

    fn assert_bits_eq(got: &Tensor, want: &Tensor, tag: &str) {
        let (g, w) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
        assert_eq!(g.len(), w.len(), "{tag}: len mismatch");
        for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{tag}[{i}]: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn bottleneck_and_psa_inplace_residual_bit_exact_and_non_mutating() {
        let mut rng = Rng::seed(9012);
        let mut bt = Bottleneck::new(16, 16, 0.5, &mut Init::new(&mut rng));
        bt.eval();
        bt.fuse_().unwrap();
        let x_parent = Tensor::rand_uniform([1, 32, 8, 8], -1.0, 1.0, &mut rng);
        let x_off = x_parent.narrow(1, 16, 16).unwrap();
        let x_snapshot = x_parent.to_vec::<f32>().unwrap();
        let bt_ref = bt.forward(&x_off).unwrap();
        let bt_fast = {
            let _ng = no_grad();
            bt.forward(&x_off).unwrap()
        };
        assert_bits_eq(&bt_fast, &bt_ref, "Bottleneck narrow offset");
        assert_eq!(x_parent.to_vec::<f32>().unwrap(), x_snapshot);

        // Training backward still flows through both residual and conv branches.
        let xl = Tensor::rand_uniform([1, 16, 4, 4], -1.0, 1.0, &mut rng).requires_grad_();
        assert!(bt.forward(&xl).unwrap().sum_all().unwrap().backward().unwrap().get(&xl).is_some());

        let mut psa = PsaBlock::new(16, &mut Init::new(&mut rng)).unwrap();
        psa.eval();
        psa.fuse_().unwrap();
        let (psa_fast, psa_ref) = {
            let _ng = no_grad();
            let fast = psa.forward(&x_off).unwrap();
            let (b, _, h, w) = x_off.dims4().unwrap();
            let qkv = psa.attn.qkv.forward(&x_off).unwrap();
            let pin = psa.attn.attend_and_pe(&qkv, b, h, w).unwrap();
            let mid = psa.attn.proj.forward(&pin).unwrap().add(&x_off).unwrap();
            let ffn = psa.ffn2.forward(&psa.ffn1.forward(&mid).unwrap()).unwrap();
            (fast, ffn.add(&mid).unwrap())
        };
        assert_bits_eq(&psa_fast, &psa_ref, "PsaBlock narrow offset");
        assert_eq!(x_parent.to_vec::<f32>().unwrap(), x_snapshot);
    }
}
