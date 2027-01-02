//! conv2d forward and backward: implicit-im2col GEMM, with direct paths for 1x1, few-channel, depthwise,
//! and Winograd F(2x2)/F(4x4) convolutions.

mod backward_input;
mod backward_weight;
mod depthwise;
#[cfg(test)]
mod gradient_tests;
mod im2col;
#[cfg(test)]
mod kernel_tests;
#[cfg(target_arch = "x86_64")]
mod polyphase;
#[cfg(target_arch = "x86_64")]
mod project_spd;
mod shifted;
mod sites;
mod small_c;
mod stem_spd;
#[cfg(not(target_arch = "wasm32"))]
mod up2x;
mod winograd;
mod winograd4;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod winograd_wasm;

use std::cell::RefCell;
use std::thread::LocalKey;

use rayon::prelude::*;

use super::gemm::{
    BiasAct, MR, PACK_BUDGET, RowPtrs, Strided, gemm_ex, gemm_ex_packed_a, gemm_rows, pack_a_panels_into,
};
use crate::backend::Conv2dParams;
use crate::cpu::par_chunks;
use depthwise::depthwise_forward;
use im2col::{Im2Col, PlaneRows};
#[cfg(target_arch = "x86_64")]
pub(crate) use polyphase::try_conv2d_act_cat_polyphase;
#[cfg(target_arch = "x86_64")]
pub use polyphase::try_downsample_silu;
#[cfg(target_arch = "x86_64")]
pub use project_spd::try_project_spd2x_silu;
pub(crate) use shifted::deinterleave_f32_even_odd;
use shifted::{ShiftedRows, shifted_scratch};
pub(crate) use sites::{pointwise_forward_at, winograd_tiles_at, winograd4_tiles_at};
use small_c::{small_c_forward, uses_small_c};
pub use stem_spd::try_stem_spd12_silu;
#[cfg(not(target_arch = "wasm32"))]
pub use up2x::try_project_up2x;
#[cfg(test)]
pub(crate) use winograd::calls as winograd_calls;
pub(crate) use winograd::{transform_weights, uses_winograd, winograd_forward, winograd_forward_at};
pub use winograd4::uses_winograd4_3x3;
#[cfg(test)]
pub(crate) use winograd4::{calls4 as winograd4_calls, transform_weights4, transform4_attempts};
pub(crate) use winograd4::{try_transform_weights4, uses_winograd4, winograd4_forward, winograd4_forward_at};

pub(crate) use backward_input::{backward_input_overwrites, conv2d_backward_input};
pub(crate) use backward_weight::conv2d_backward_weight;

/// Geometry shared by the kernels. All tensors are contiguous NCHW / OIHW.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvGeom {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub o: usize,
    pub kh: usize,
    pub kw: usize,
    pub oh: usize,
    pub ow: usize,
    pub p: Conv2dParams,
}

impl ConvGeom {
    fn cg(&self) -> usize {
        self.c / self.p.groups
    }
    fn og(&self) -> usize {
        self.o / self.p.groups
    }
    fn kdim(&self) -> usize {
        self.cg() * self.kh * self.kw
    }
    fn ohw(&self) -> usize {
        self.oh * self.ow
    }
    fn is_pointwise(&self) -> bool {
        self.kh == 1
            && self.kw == 1
            && self.p.stride == [1, 1]
            && self.p.padding == [0, 0]
            && (self.oh, self.ow) == (self.h, self.w)
    }
    fn is_depthwise(&self) -> bool {
        self.p.groups == self.c && self.p.groups > 1
    }

    /// Gather stride-two phase planes or compact the narrow direct convolutions in flow blocks.
    fn pack_shifted_panels(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.p.padding == [1, 1]
                && self.p.dilation == [1, 1]
                && self.p.groups == 1
                && (self.kh, self.kw) == (3, 3)
                && match self.p.stride {
                    [2, 2] => self.c >= 32 && self.o >= 64 && self.ohw() >= 144,
                    [1, 1] => {
                        self.n == 1
                            && matches!(self.w, 8 | 16)
                            && self.h == self.w
                            && (128..=384).contains(&self.c)
                            && (128..=192).contains(&self.o)
                            && !super::gemm::uses_avx512()
                    }
                    _ => false,
                }
                && super::has_avx2_fma()
                && !crate::is_grad_enabled()
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }
}

/// One part of a conv input: `c` channels whose plane `(img, ci)` is `data[offset + img * img_stride + ci * h * w..]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvPart<'a> {
    pub data: &'a [f32],
    pub offset: usize,
    pub img_stride: usize,
    pub c: usize,
}

impl<'a> ConvPart<'a> {
    /// A contiguous `[N, c, H, W]` buffer.
    pub fn contiguous(data: &'a [f32], c: usize, hw: usize) -> Self {
        ConvPart { data, offset: 0, img_stride: c * hw, c }
    }
}

/// Channel concatenation of `parts` read in place as a conv input.
#[derive(Clone, Copy)]
pub(crate) struct ConvInput<'a> {
    pub parts: &'a [ConvPart<'a>],
}

impl<'a> ConvInput<'a> {
    /// The `h x w` planes of image `img`, one per input channel.
    fn planes(&self, img: usize, hw: usize) -> Vec<&'a [f32]> {
        let mut v = Vec::with_capacity(self.parts.iter().map(|p| p.c).sum());
        for p in self.parts {
            let base = p.offset + img * p.img_stride;
            v.extend((0..p.c).map(|ci| &p.data[base + ci * hw..base + (ci + 1) * hw]));
        }
        v
    }
}

/// Bias (one per output channel) and activation applied to every finished output element once.
pub(crate) type ChannelEpilogue<'a> = BiasAct<'a>;

/// Borrow a thread-local `Vec<T>` scratch buffer, dropping oversized allocations past `cap` on release
/// (including during unwinding), with a local `Vec` fallback on re-entrant borrow or TLS teardown.
pub(crate) fn with_tls_scratch<T, R>(
    tls: &'static LocalKey<RefCell<Vec<T>>>,
    cap: usize,
    f: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    struct CapGuard<'a, T>(std::cell::RefMut<'a, Vec<T>>, usize);
    impl<T> Drop for CapGuard<'_, T> {
        fn drop(&mut self) {
            if self.0.capacity() > self.1 {
                *self.0 = Vec::new();
            }
        }
    }
    let mut f = Some(f);
    let res = tls.try_with(|cell| {
        let Ok(buf) = cell.try_borrow_mut() else { return None };
        let mut guard = CapGuard(buf, cap);
        Some((f.take().unwrap())(&mut guard.0))
    });
    match res {
        Ok(Some(out)) => out,
        _ => (f.take().unwrap())(&mut Vec::new()),
    }
}

/// Floats of per-image scratch kept live across parallel images (16 MiB).
const IMAGE_SCRATCH_BUDGET: usize = 1 << 22;

static SCRATCH_BUDGET: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(IMAGE_SCRATCH_BUDGET);

/// Overrides [`IMAGE_SCRATCH_BUDGET`] (tests: results must not depend on it).
#[cfg(test)]
pub(crate) fn set_image_scratch_budget(floats: usize) {
    SCRATCH_BUDGET.store(floats, std::sync::atomic::Ordering::Relaxed);
}

/// Floats per channel a gradient kernel may copy a plane into, padding included. Extreme dilations and paddings
/// would pad far more than there is to read; past this, the kernels take a path that visits only taps in the input.
fn scratch_limit(g: &ConvGeom) -> usize {
    g.ohw().saturating_add(g.h * g.w).saturating_mul(4).saturating_add(1024)
}

/// How many of `n` images whose scratch is `scratch` floats each may run at once (at least one).
fn image_lanes(n: usize, scratch: usize) -> usize {
    let budget = SCRATCH_BUDGET.load(std::sync::atomic::Ordering::Relaxed);
    (budget / scratch.max(1)).clamp(1, n.max(1))
}

/// Run `f(img, out_img, threads)` for every image, bounding concurrent per-image scratch by [`image_lanes`].
fn for_each_image(
    out: &mut [f32],
    per_image: usize,
    n: usize,
    scratch: usize,
    f: impl Fn(usize, &mut [f32], usize) + Sync,
) {
    if per_image == 0 {
        return;
    }
    let threads = rayon::current_num_threads();
    let lanes = image_lanes(n, scratch);
    if n == 1 {
        f(0, out, threads);
    } else if lanes == n {
        let share = threads.div_ceil(n).max(1);
        par_chunks(out, per_image, &|img, o| f(img, o, share));
    } else {
        let share = threads.div_ceil(lanes).max(1);
        let mut work: Vec<Vec<(usize, &mut [f32])>> = (0..lanes).map(|_| Vec::new()).collect();
        for (img, o) in out.chunks_mut(per_image).enumerate() {
            work[img % lanes].push((img, o));
        }
        work.into_par_iter().for_each(|lane| lane.into_iter().for_each(|(img, o)| f(img, o, share)));
    }
}

#[cfg(test)]
thread_local! {
    static POINTWISE_PACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn pointwise_pack_count() -> usize {
    POINTWISE_PACKS.get()
}

/// Fused projections cache MR-packed weights. Dense bias-only detection heads can
/// use the same cache on the dense pointwise path, including plain conv2d calls.
pub(crate) fn uses_packed_pointwise_a(g: &ConvGeom, fused: bool, bias: bool) -> bool {
    !crate::is_grad_enabled()
        && g.is_pointwise()
        && (fused || (bias && fast_pointwise(g)))
        && g.og() >= MR
        && g.kdim() >= 32
        && g.p
            .groups
            .checked_mul(g.og().div_ceil(MR))
            .and_then(|v| v.checked_mul(MR))
            .and_then(|v| v.checked_mul(g.kdim()))
            .is_some_and(|v| v <= PACK_BUDGET)
}

fn fast_pointwise(g: &ConvGeom) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        super::gemm::pointwise::eligible(g.og(), g.ohw(), g.kdim())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = g;
        false
    }
}

/// Pack pointwise weights `[O, C/groups, 1, 1]` into `[groups][og.div_ceil(MR)][kdim][MR]` panels.
pub(crate) fn pack_pointwise_weights(wt: &[f32], g: &ConvGeom) -> Vec<f32> {
    #[cfg(test)]
    POINTWISE_PACKS.with(|c| c.set(c.get() + 1));
    let (og, kdim, groups) = (g.og(), g.kdim(), g.p.groups);
    let pm = og.div_ceil(MR);
    let per_grp = pm * kdim * MR;
    let mut out = vec![0.0f32; groups * per_grp];
    for grp in 0..groups {
        pack_a_panels_into(wt, grp * og * kdim, og, kdim, &mut out[grp * per_grp..(grp + 1) * per_grp]);
    }
    out
}

/// Forward conv2d into `out` (`[N, O, OH, OW]`): overwritten, or accumulated into if `accumulate`.
pub(crate) fn conv2d_forward(
    x: &[f32],
    wt: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    accumulate: bool,
    epi: Option<ChannelEpilogue<'_>>,
) {
    let part = [ConvPart::contiguous(x, g.c, g.h * g.w)];
    conv2d_forward_parts_with_packed(ConvInput { parts: &part }, wt, None, out, g, accumulate, epi);
}

/// [`conv2d_forward`] over the channel concatenation of the parts of `x`, reading each part in place,
/// optionally reusing cached MR-packed pointwise weights `packed_a`.
pub(crate) fn conv2d_forward_parts_with_packed(
    x: ConvInput<'_>,
    wt: &[f32],
    packed_a: Option<&[f32]>,
    out: &mut [f32],
    g: &ConvGeom,
    accumulate: bool,
    epi: Option<ChannelEpilogue<'_>>,
) {
    debug_assert_eq!(x.parts.iter().map(|p| p.c).sum::<usize>(), g.c);
    if g.is_depthwise() {
        return depthwise_forward(x, wt, out, g, accumulate, epi);
    }
    if !accumulate && uses_small_c(g) {
        return small_c_forward(x, wt, out, g, epi);
    }
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    let scratch = if !accumulate && !g.is_pointwise() { shifted_scratch(g) } else { 0 };
    // Read the thread-local grad mode before splitting images across Rayon workers.
    let pack = !accumulate && g.pack_shifted_panels();
    let per_grp_packed = og.div_ceil(MR) * kdim * MR;
    for_each_image(out, g.o * ohw, g.n, scratch, |img, out_img, threads| {
        let planes = x.planes(img, hw);
        for grp in 0..g.p.groups {
            let a = Strided::lhs(wt, grp * og * kdim, kdim, 1);
            let c = &mut out_img[grp * og * ohw..(grp + 1) * og * ohw];
            let planes = &planes[grp * cg..(grp + 1) * cg];
            let rows = epi.map(|e| e.rows_from(grp * og));
            if !accumulate && !g.is_pointwise() {
                let sr = ShiftedRows::build(planes, g, threads > 1, pack && g.p.stride == [1, 1]);
                let b = RowPtrs { rows: &sr.rows, n: sr.n, pack };
                gemm_rows(og, kdim, &a, &b, c, sr.map, threads, rows);
                super::recycle(sr.buf);
            } else if g.is_pointwise() {
                if let Some(pa) = packed_a {
                    let pa = &pa[grp * per_grp_packed..(grp + 1) * per_grp_packed];
                    #[cfg(target_arch = "x86_64")]
                    if !accumulate && super::gemm::pointwise::try_run(og, ohw, pa, planes, c, threads, rows) {
                        continue;
                    }
                    gemm_ex_packed_a(
                        og,
                        ohw,
                        kdim,
                        pa,
                        &PlaneRows { planes },
                        c,
                        ohw,
                        accumulate,
                        threads,
                        rows,
                    );
                } else {
                    gemm_ex(og, ohw, kdim, &a, &PlaneRows { planes }, c, ohw, accumulate, threads, rows);
                }
            } else {
                gemm_ex(og, ohw, kdim, &a, &Im2Col { planes, g: *g }, c, ohw, accumulate, threads, rows);
            }
        }
    });
}

/// Output columns `ox` with `0 <= ox * s + d < w`, as a range.
#[inline]
fn valid_cols(ow: usize, s: isize, d: isize, w: isize) -> std::ops::Range<usize> {
    let lo = if d >= 0 { 0 } else { ((-d) + s - 1) / s } as usize;
    let hi = if d >= w { 0 } else { ((w - d) + s - 1) / s } as usize;
    let (lo, hi) = (lo.min(ow), hi.min(ow));
    lo..hi.max(lo)
}
