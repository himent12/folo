//! The built-in CPU backend: unpacks [`View`] operands and delegates to the CPU kernel submodules.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::backend::{Backend, BinaryOp, Conv2dParams, Pool2dParams, ReduceOp, UnaryOp, View};
use crate::{CpuStorage, DType, Device, Element, Error, Layout, Result, Shape, Storage, with_cpu_storage};

pub(crate) mod attention;
pub(crate) mod cast;
mod conv;
pub(crate) mod elementwise;
pub mod gemm;
mod index;
#[cfg(not(target_arch = "wasm32"))]
mod linear;
#[cfg(not(target_arch = "wasm32"))]
pub use linear::try_linear_rows;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use norm::conditioned;
mod norm;
mod pool;
mod pool_alloc;
mod pyramid;
pub mod q8;
pub(crate) mod reduce;
pub(crate) mod rope;
#[cfg(test)]
mod sites_tests;
mod snapshot;
mod softmax;
#[cfg(not(target_arch = "wasm32"))]
mod swiglu;
#[cfg(not(target_arch = "wasm32"))]
pub use swiglu::try_swiglu_ffn;
mod swiglu_split;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod winograd_tests;

#[cfg(not(target_arch = "wasm32"))]
pub use conv::try_project_up2x;
pub use conv::{try_stem_spd12_silu, uses_winograd4_3x3};
pub use elementwise::{SILU_MAX_REL_ERR, fast_exp, silu, silu_backward};
use pool_alloc::is_poison_uninit;
pub(crate) use pool_alloc::{alloc_filled, alloc_uninit, alloc_zeroed, recycle};
pub use pool_alloc::{buffer_cache_bytes, clear_buffer_cache, poison_uninit, set_buffer_cache_limit};
pub use pyramid::{try_project_upcat2x, try_project_upcat2x_silu};
pub use snapshot::snapshot_f32;
pub(crate) use snapshot::snapshot_into;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use snapshot::snapshots_f32;

#[cfg(target_arch = "x86_64")]
pub(crate) use conv::try_conv2d_act_cat_polyphase;
#[cfg(target_arch = "x86_64")]
pub use conv::{try_downsample_silu, try_project_spd2x_silu};
/// The fused P2 projection requires AVX2 and FMA.
#[cfg(not(target_arch = "x86_64"))]
pub fn try_project_spd2x_silu(
    _: &crate::Tensor,
    _: &crate::Tensor,
    _: &crate::Tensor,
) -> Result<Option<crate::Tensor>> {
    Ok(None)
}
/// The stride-two SiLU fast path requires AVX2 and FMA. Use the ordinary convolution here.
#[cfg(not(target_arch = "x86_64"))]
pub fn try_downsample_silu(
    _: &crate::Tensor,
    _: &crate::Tensor,
    _: &crate::Tensor,
) -> Result<Option<crate::Tensor>> {
    Ok(None)
}

/// Run an optional SIMD fast path (`x86_64` or `wasm32 +simd128`) and return elements processed (`0` otherwise).
macro_rules! simd_done {
    (x86: $xc:expr => $xb:expr, wasm: $wc:expr => $wb:expr $(,)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if $xc { $xb } else { 0usize }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if $wc { $wb } else { 0usize }
        }
        #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
            0usize
        }
    }};
}
pub(crate) use simd_done;

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! simd_step_2x {
    ($n:expr, $w:expr, |$i:ident| $body:block) => {{
        let (n, w) = ($n, $w);
        let (v2, v1, mut $i) = (n / (2 * w) * (2 * w), n / w * w, 0usize);
        while $i < v2 {
            $body
            {
                let $i = $i + w;
                $body
            }
            $i += 2 * w;
        }
        if $i < v1 {
            $body
        }
        v1
    }};
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(crate) use simd_step_2x;

/// Shared AVX2 (`__m256` / `__m256i`) vector op table for cross-ISA kernel macros.
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
macro_rules! simd_avx2 {
    (ty) => { std::arch::x86_64::__m256 };
    (splat $x:expr) => { std::arch::x86_64::_mm256_set1_ps($x) };
    (isplat $x:expr) => { std::arch::x86_64::_mm256_set1_epi32($x) };
    (zero) => { std::arch::x86_64::_mm256_setzero_ps() };
    (izero) => { std::arch::x86_64::_mm256_setzero_si256() };
    (zero_mask) => { std::arch::x86_64::_mm256_setzero_ps() };
    (ld $p:expr) => { std::arch::x86_64::_mm256_loadu_ps($p) };
    (st $p:expr, $v:expr) => { std::arch::x86_64::_mm256_storeu_ps($p, $v) };
    (ld_i $p:expr) => { std::arch::x86_64::_mm256_loadu_si256($p as *const std::arch::x86_64::__m256i) };
    (st_i $p:expr, $v:expr) => { std::arch::x86_64::_mm256_storeu_si256($p as *mut std::arch::x86_64::__m256i, $v) };
    (add $a:expr, $b:expr) => { std::arch::x86_64::_mm256_add_ps($a, $b) };
    (sub $a:expr, $b:expr) => { std::arch::x86_64::_mm256_sub_ps($a, $b) };
    (mul $a:expr, $b:expr) => { std::arch::x86_64::_mm256_mul_ps($a, $b) };
    (div $a:expr, $b:expr) => { std::arch::x86_64::_mm256_div_ps($a, $b) };
    (iadd $a:expr, $b:expr) => { std::arch::x86_64::_mm256_add_epi32($a, $b) };
    (isub $a:expr, $b:expr) => { std::arch::x86_64::_mm256_sub_epi32($a, $b) };
    (fmadd $a:expr, $b:expr, $c:expr) => { std::arch::x86_64::_mm256_fmadd_ps($a, $b, $c) };
    (fnmadd $a:expr, $b:expr, $c:expr) => { std::arch::x86_64::_mm256_fnmadd_ps($a, $b, $c) };
    (neg $v:expr) => { std::arch::x86_64::_mm256_xor_ps($v, std::arch::x86_64::_mm256_set1_ps(-0.0)) };
    (abs $v:expr) => { std::arch::x86_64::_mm256_andnot_ps(std::arch::x86_64::_mm256_set1_ps(-0.0), $v) };
    (sqrt $v:expr) => { std::arch::x86_64::_mm256_sqrt_ps($v) };
    (floor $v:expr) => { std::arch::x86_64::_mm256_floor_ps($v) };
    (ceil $v:expr) => { std::arch::x86_64::_mm256_ceil_ps($v) };
    (trunc $v:expr) => { std::arch::x86_64::_mm256_round_ps::<{ std::arch::x86_64::_MM_FROUND_TO_ZERO | std::arch::x86_64::_MM_FROUND_NO_EXC }>($v) };
    (max_c $v:expr, $c:expr) => { std::arch::x86_64::_mm256_max_ps($v, $c) };
    (min_c $v:expr, $c:expr) => { std::arch::x86_64::_mm256_min_ps($v, $c) };
    (max_acc $acc:expr, $v:expr) => { std::arch::x86_64::_mm256_max_ps($v, $acc) };
    (min_acc $acc:expr, $v:expr) => { std::arch::x86_64::_mm256_min_ps($v, $acc) };
    (gt $a:expr, $b:expr) => { std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_GT_OQ }>($a, $b) };
    (ge $a:expr, $b:expr) => { std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_GE_OQ }>($a, $b) };
    (lt $a:expr, $b:expr) => { std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_LT_OQ }>($a, $b) };
    (le $a:expr, $b:expr) => { std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_LE_OQ }>($a, $b) };
    (and $a:expr, $b:expr) => { std::arch::x86_64::_mm256_and_ps($a, $b) };
    (or $a:expr, $b:expr) => { std::arch::x86_64::_mm256_or_ps($a, $b) };
    (select $m:expr, $t:expr, $f:expr) => { std::arch::x86_64::_mm256_blendv_ps($f, $t, $m) };
    (sel_i $m:expr, $t:expr, $f:expr) => { std::arch::x86_64::_mm256_castps_si256(std::arch::x86_64::_mm256_blendv_ps(std::arch::x86_64::_mm256_castsi256_ps($f), std::arch::x86_64::_mm256_castsi256_ps($t), $m)) };
    (or_nan $m:expr, $v:expr) => { std::arch::x86_64::_mm256_or_ps($m, std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_UNORD_Q }>($v, $v)) };
    (any_mask $m:expr) => { std::arch::x86_64::_mm256_movemask_ps($m) != 0 };
    (select_nan $x:expr, $r:expr) => { std::arch::x86_64::_mm256_blendv_ps($r, $x, std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_UNORD_Q }>($x, $x)) };
    (cvtti $a:expr) => { std::arch::x86_64::_mm256_cvttps_epi32($a) };
    (srai1 $a:expr) => { std::arch::x86_64::_mm256_srai_epi32::<1>($a) };
    (pow2 $n:expr, $b:expr) => { std::arch::x86_64::_mm256_castsi256_ps(std::arch::x86_64::_mm256_slli_epi32::<23>(std::arch::x86_64::_mm256_add_epi32($n, $b))) };
    (fin $mv:expr) => { std::arch::x86_64::_mm256_and_ps($mv, std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_LT_OQ }>(std::arch::x86_64::_mm256_andnot_ps(std::arch::x86_64::_mm256_set1_ps(-0.0), $mv), std::arch::x86_64::_mm256_set1_ps(f32::INFINITY))) };
    (exp $v:expr) => { $crate::cpu::elementwise::exp8($v) };
    (ln $v:expr) => { $crate::cpu::elementwise::ln8($v) };
    (init_ix) => { [std::arch::x86_64::_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), std::arch::x86_64::_mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15)] };
    (arg_take $max:ident, $v:expr, $b:expr) => {{
        use std::arch::x86_64::*;
        let cmp = if $max { _mm256_cmp_ps::<_CMP_GT_OQ>($v, $b) } else { _mm256_cmp_ps::<_CMP_LT_OQ>($v, $b) };
        _mm256_and_ps(_mm256_cmp_ps::<_CMP_ORD_Q>($b, $b), _mm256_or_ps(cmp, _mm256_cmp_ps::<_CMP_UNORD_Q>($v, $v)))
    }};
    (st_i64 $p:expr, $v:expr) => {{
        use std::arch::x86_64::*;
        let (p, v) = ($p, $v);
        _mm256_storeu_si256(p as *mut __m256i, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)));
        _mm256_storeu_si256(p.add(4) as *mut __m256i, _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v)));
    }};
}
#[cfg(target_arch = "x86_64")]
pub(crate) use simd_avx2;

/// Shared Wasm SIMD128 (`v128`) vector op table for cross-ISA kernel macros.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[rustfmt::skip]
macro_rules! simd_wasm {
    (ty) => { std::arch::wasm32::v128 };
    (splat $x:expr) => { std::arch::wasm32::f32x4_splat($x) };
    (isplat $x:expr) => { std::arch::wasm32::i32x4_splat($x) };
    (zero) => { std::arch::wasm32::f32x4_splat(0.0) };
    (izero) => { std::arch::wasm32::i32x4_splat(0) };
    (zero_mask) => { std::arch::wasm32::i32x4_splat(0) };
    (ld $p:expr) => { std::arch::wasm32::v128_load($p as *const std::arch::wasm32::v128) };
    (st $p:expr, $v:expr) => { std::arch::wasm32::v128_store($p as *mut std::arch::wasm32::v128, $v) };
    (ld_i $p:expr) => { std::arch::wasm32::v128_load($p as *const std::arch::wasm32::v128) };
    (st_i $p:expr, $v:expr) => { std::arch::wasm32::v128_store($p as *mut std::arch::wasm32::v128, $v) };
    (add $a:expr, $b:expr) => { std::arch::wasm32::f32x4_add($a, $b) };
    (sub $a:expr, $b:expr) => { std::arch::wasm32::f32x4_sub($a, $b) };
    (mul $a:expr, $b:expr) => { std::arch::wasm32::f32x4_mul($a, $b) };
    (div $a:expr, $b:expr) => { std::arch::wasm32::f32x4_div($a, $b) };
    (iadd $a:expr, $b:expr) => { std::arch::wasm32::i32x4_add($a, $b) };
    (isub $a:expr, $b:expr) => { std::arch::wasm32::i32x4_sub($a, $b) };
    (fmadd $a:expr, $b:expr, $c:expr) => { std::arch::wasm32::f32x4_add($c, std::arch::wasm32::f32x4_mul($a, $b)) };
    (fnmadd $a:expr, $b:expr, $c:expr) => { std::arch::wasm32::f32x4_sub($c, std::arch::wasm32::f32x4_mul($a, $b)) };
    (neg $v:expr) => { std::arch::wasm32::f32x4_neg($v) };
    (abs $v:expr) => { std::arch::wasm32::f32x4_abs($v) };
    (sqrt $v:expr) => { std::arch::wasm32::f32x4_sqrt($v) };
    (floor $v:expr) => { std::arch::wasm32::f32x4_floor($v) };
    (ceil $v:expr) => { std::arch::wasm32::f32x4_ceil($v) };
    (trunc $v:expr) => { std::arch::wasm32::f32x4_trunc($v) };
    (max_c $v:expr, $c:expr) => { std::arch::wasm32::f32x4_pmax($c, $v) };
    (min_c $v:expr, $c:expr) => { std::arch::wasm32::f32x4_pmin($c, $v) };
    (max_acc $acc:expr, $v:expr) => { std::arch::wasm32::f32x4_pmax($acc, $v) };
    (min_acc $acc:expr, $v:expr) => { std::arch::wasm32::f32x4_pmin($acc, $v) };
    (gt $a:expr, $b:expr) => { std::arch::wasm32::f32x4_gt($a, $b) };
    (ge $a:expr, $b:expr) => { std::arch::wasm32::f32x4_ge($a, $b) };
    (lt $a:expr, $b:expr) => { std::arch::wasm32::f32x4_lt($a, $b) };
    (le $a:expr, $b:expr) => { std::arch::wasm32::f32x4_le($a, $b) };
    (and $a:expr, $b:expr) => { std::arch::wasm32::v128_and($a, $b) };
    (or $a:expr, $b:expr) => { std::arch::wasm32::v128_or($a, $b) };
    (select $m:expr, $t:expr, $f:expr) => { std::arch::wasm32::v128_bitselect($t, $f, $m) };
    (sel_i $m:expr, $t:expr, $f:expr) => { std::arch::wasm32::v128_bitselect($t, $f, $m) };
    (or_nan $m:expr, $v:expr) => { std::arch::wasm32::v128_or($m, std::arch::wasm32::f32x4_ne($v, $v)) };
    (any_mask $m:expr) => { std::arch::wasm32::v128_any_true($m) };
    (select_nan $x:expr, $r:expr) => { std::arch::wasm32::v128_bitselect($x, $r, std::arch::wasm32::f32x4_ne($x, $x)) };
    (cvtti $a:expr) => { std::arch::wasm32::i32x4_trunc_sat_f32x4($a) };
    (srai1 $a:expr) => { std::arch::wasm32::i32x4_shr($a, 1) };
    (pow2 $n:expr, $b:expr) => { std::arch::wasm32::i32x4_shl(std::arch::wasm32::i32x4_add($n, $b), 23) };
    (fin $mv:expr) => { std::arch::wasm32::v128_and($mv, std::arch::wasm32::f32x4_lt(std::arch::wasm32::f32x4_abs($mv), std::arch::wasm32::f32x4_splat(f32::INFINITY))) };
    (exp $v:expr) => { $crate::cpu::elementwise::exp4_wasm($v) };
    (ln $v:expr) => { $crate::cpu::elementwise::ln4_wasm($v) };
    (init_ix) => { [std::arch::wasm32::i32x4(0, 1, 2, 3), std::arch::wasm32::i32x4(4, 5, 6, 7), std::arch::wasm32::i32x4(8, 9, 10, 11), std::arch::wasm32::i32x4(12, 13, 14, 15)] };
    (arg_take $max:ident, $v:expr, $b:expr) => {{
        use std::arch::wasm32::*;
        let cmp = if $max { f32x4_gt($v, $b) } else { f32x4_lt($v, $b) };
        v128_and(f32x4_eq($b, $b), v128_or(cmp, f32x4_ne($v, $v)))
    }};
    (st_i64 $p:expr, $v:expr) => {{
        use std::arch::wasm32::*;
        let (p, v) = ($p, $v);
        v128_store(p as *mut v128, i64x2_extend_low_i32x4(v));
        v128_store(p.add(2) as *mut v128, i64x2_extend_high_i32x4(v));
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use simd_wasm;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// Element count above which kernels go parallel.
pub(crate) const PAR_MIN: usize = 1 << 15;
/// Elements per parallel task for streaming kernels.
pub(crate) const CHUNK: usize = 1 << 13;

/// A buffer of `n` floats from the CPU buffer cache (see [`set_buffer_cache_limit`]), with unspecified contents.
pub fn take_buffer(n: usize) -> Vec<f32> {
    alloc_uninit(n)
}

/// Return an owned `Vec<f32>` to the CPU buffer cache (drops immediately if ineligible or cache is full).
pub fn recycle_buffer(buf: Vec<f32>) {
    recycle(buf);
}

/// Run `f` in the dedicated CPU pool with the caller's grad, autocast and BatchNorm update modes.
/// Runs inline when already on a rayon worker or when the pool has one thread.
pub fn in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return f();
    }
    let Some(pool) = cpu_pool() else { return f() };
    let modes = crate::autograd::ForwardModes::capture();
    pool.install(move || modes.run(f))
}

fn cpu_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = rayon::current_num_threads();
        (n > 1)
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("folo-cpu-{i}"))
                    .build()
                    .ok()
            })
            .flatten()
    })
    .as_ref()
}

/// `f(i, piece)` for every `chunk`-long piece `i` of `out` in parallel (monomorphized once per `T`).
pub(crate) fn par_chunks<T: Send>(out: &mut [T], chunk: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    out.par_chunks_mut(chunk).enumerate().for_each(|(i, piece)| f(i, piece));
}

/// Process matching chunks of three equal-length output planes with one shared Rayon driver.
pub(crate) fn par_chunks3<T: Send>(
    [a, b, c]: [&mut [T]; 3],
    chunk: usize,
    f: &(dyn Fn(usize, [&mut [T]; 3]) + Sync),
) {
    a.par_chunks_mut(chunk)
        .zip(b.par_chunks_mut(chunk))
        .zip(c.par_chunks_mut(chunk))
        .enumerate()
        .for_each(|(i, ((x, y), z))| f(i, [x, y, z]));
}

/// Run `f(i, piece)` over `chunk`-long pieces of `out`, in parallel when `par` is true.
#[inline]
pub(crate) fn run_par_chunks<T: Send>(
    out: &mut [T],
    chunk: usize,
    par: bool,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if par && out.len() > chunk {
        par_chunks(out, chunk, &f);
    } else {
        out.chunks_mut(chunk).enumerate().for_each(|(i, piece)| f(i, piece));
    }
}

/// `f(t)` for every `t < n` in parallel (monomorphized once).
pub(crate) fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    (0..n).into_par_iter().for_each(f);
}

/// Run `f(t)` for `0..n`, in parallel when `par && n > 1`.
#[inline]
pub(crate) fn run_par(n: usize, par: bool, f: impl Fn(usize) + Sync) {
    if par && n > 1 {
        par_for(n, &f);
    } else {
        (0..n).for_each(f);
    }
}

/// The CPU backend. Stateless; obtain it through [`crate::backend::backend`]`(Device::Cpu)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

#[inline]
fn cpu<'a>(v: &View<'a>, op: &'static str) -> Result<&'a CpuStorage> {
    v.storage.as_cpu(op)
}
#[inline]
fn f32s<'a>(v: &View<'a>, op: &'static str) -> Result<&'a [f32]> {
    cpu(v, op)?.as_f32(op)
}
#[inline]
fn f32_storage(v: Vec<f32>) -> Storage {
    Storage::Cpu(CpuStorage::F32(v))
}
#[inline]
fn nchw(shape: &Shape) -> (usize, usize, usize, usize) {
    let d = shape.dims();
    (d[0], d[1], d[2], d[3])
}
#[inline]
fn planes(shape: &Shape) -> (usize, usize, usize) {
    let (n, c, h, w) = nchw(shape);
    (n * c, h, w)
}
#[inline]
fn pool_hw(p: &Pool2dParams, pl: (usize, usize, usize), op: &str) -> [usize; 2] {
    p.output_hw(pl.1, pl.2).unwrap_or_else(|| panic!("{op}: output size validated by caller"))
}

/// A contiguous `f32` slice borrowing existing storage or owning a pooled buffer recycled on drop.
pub(crate) enum PooledSlice<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl PooledSlice<'_> {
    /// Take ownership of an input buffer that will become an output.
    fn into_vec(mut self) -> Vec<f32> {
        match &mut self {
            Self::Borrowed(x) => x.to_vec(),
            Self::Owned(v) => std::mem::take(v),
        }
    }
}

impl std::ops::Deref for PooledSlice<'_> {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        match self {
            PooledSlice::Borrowed(s) => s,
            PooledSlice::Owned(v) => v,
        }
    }
}

impl Drop for PooledSlice<'_> {
    fn drop(&mut self) {
        if let PooledSlice::Owned(v) = self {
            recycle(std::mem::take(v));
        }
    }
}

/// The elements of an `F32` view as a contiguous slice (borrowed when contiguous; pooled & recycled when strided).
pub(crate) fn contiguous_f32<'a>(v: &View<'a>, op: &'static str) -> Result<PooledSlice<'a>> {
    let data = f32s(v, op)?;
    if v.layout.numel() == 0 {
        return Ok(PooledSlice::Borrowed(&[]));
    }
    Ok(match v.layout.contiguous_range() {
        Some(r) => PooledSlice::Borrowed(&data[r]),
        None => PooledSlice::Owned(elementwise::copy_strided_f32(data, v.layout)),
    })
}

fn opt_contig<'a>(v: Option<View<'a>>, op: &'static str) -> Result<Option<PooledSlice<'a>>> {
    v.map(|v| contiguous_f32(&v, op)).transpose()
}

/// The elements of a view of any dtype as a contiguous slice (borrowed when already contiguous).
pub(crate) fn contiguous<'a, T: Copy + Send + Sync + Default>(
    data: &'a [T],
    layout: &Layout,
) -> Cow<'a, [T]> {
    if layout.numel() == 0 {
        return Cow::Borrowed(&[]);
    }
    match layout.contiguous_range() {
        Some(r) => Cow::Borrowed(&data[r]),
        None => Cow::Owned(elementwise::copy_strided(data, layout)),
    }
}

fn conv_part<'a>(v: &View<'a>) -> Result<Option<conv::ConvPart<'a>>> {
    let data = f32s(v, "conv2d")?;
    let (l, s, (n, c, h, w)) = (v.layout, v.layout.strides(), nchw(v.shape()));
    let ok = (w <= 1 || s[3] == 1) && (h <= 1 || s[2] == w) && (c <= 1 || s[1] == h * w);
    Ok((ok && n * c * h * w > 0).then(|| conv::ConvPart {
        data,
        offset: l.offset(),
        img_stride: if n <= 1 { c * h * w } else { s[0] },
        c,
    }))
}

fn indices(v: &View<'_>, op: &'static str, size: usize) -> Result<Vec<usize>> {
    match cpu(v, op)? {
        CpuStorage::I64(d) => index::to_usize_i64(op, &contiguous(d, v.layout), size),
        CpuStorage::U32(d) => index::to_usize_u32(op, &contiguous(d, v.layout), size),
        s => Err(Error::DTypeMismatch { op, expected: DType::I64, got: s.dtype() }),
    }
}

fn check_norm_views(
    op: &'static str,
    x: &View<'_>,
    grad: Option<&View<'_>>,
    params: [Option<&View<'_>>; 2],
    stats: [Option<&View<'_>>; 2],
) -> Result<(usize, usize)> {
    fn check_fits(op: &'static str, v: &View<'_>) -> Result<()> {
        if !v.layout.fits(f32s(v, op)?.len()) {
            return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
        }
        Ok(())
    }
    check_fits(op, x)?;
    let Some(&d) = x.shape().dims().last() else {
        return Err(Error::invalid_shape(op, x.shape(), "needs rank >= 1"));
    };
    if d == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "last dimension must be non-zero"));
    }
    let outer = x.layout.numel() / d;
    if let Some(g) = grad {
        check_fits(op, g)?;
        if g.shape() != x.shape() {
            return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: g.shape().clone() });
        }
    }
    for (v, expected_len) in params
        .into_iter()
        .flatten()
        .map(|v| (v, None))
        .chain(stats.into_iter().flatten().map(|v| (v, Some(outer))))
    {
        check_fits(op, v)?;
        let ok = match expected_len {
            None => v.shape().dims() == [d],
            Some(o) => v.layout.numel() == o,
        };
        if !ok {
            return Err(Error::ShapeMismatch {
                op,
                lhs: Shape::new(&[expected_len.unwrap_or(d)]),
                rhs: v.shape().clone(),
            });
        }
    }
    Ok((outer, d))
}

fn check_eps(op: &'static str, eps: f32) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
    }
    Ok(())
}

fn batch_offsets(layout: &Layout) -> smallvec::SmallVec<[usize; 8]> {
    let (dims, strides) = (&layout.dims()[..layout.rank() - 2], &layout.strides()[..layout.rank() - 2]);
    let count: usize = dims.iter().product();
    let mut out = smallvec::SmallVec::with_capacity(count);
    let mut idx = crate::shape::DimVec::from_elem(0, dims.len());
    for _ in 0..count {
        out.push(layout.offset() + idx.iter().zip(strides).map(|(i, s)| i * s).sum::<usize>());
        for d in (0..dims.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Fast-path concatenation of contiguous CPU views along `dim` into contiguous `dst`.
pub(crate) fn cat_contiguous(dst: &mut Storage, views: &[View<'_>], dim: usize) -> bool {
    let (Ok(dst_cpu), Some(first)) = (dst.as_cpu_mut("cat"), views.first()) else { return false };
    let dims = first.shape().dims();
    if dim >= dims.len() {
        return false;
    }
    let (outer, inner): (usize, usize) = (dims[..dim].iter().product(), dims[dim + 1..].iter().product());
    let mut piece_lens: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::with_capacity(views.len());
    for v in views {
        let Some(len) = v.shape().dims()[dim].checked_mul(inner) else { return false };
        piece_lens.push(len);
    }
    macro_rules! go {
        ($($var:ident),*) => {
            match dst_cpu {
                $(CpuStorage::$var(d) => {
                    let mut srcs: smallvec::SmallVec<[&[_]; 8]> = smallvec::SmallVec::with_capacity(views.len());
                    for v in views {
                        let Ok(CpuStorage::$var(s)) = v.storage.as_cpu("cat") else { return false };
                        if !v.layout.fits(s.len()) { return false; }
                        if v.layout.numel() == 0 {
                            srcs.push(&[]);
                        } else if let Some(r) = v.layout.contiguous_range() {
                            srcs.push(&s[r]);
                        } else {
                            return false;
                        }
                    }
                    elementwise::cat_contiguous_slices(d, &srcs, &piece_lens, outer);
                    true
                })*
            }
        };
    }
    go!(F32, F16, U8, U32, I64)
}

fn conv_geom(x: &Shape, w: &Shape, g: &Shape, p: &Conv2dParams) -> conv::ConvGeom {
    let ((n, c, h, wi), (o, _, kh, kw), (_, _, oh, ow)) = (nchw(x), nchw(w), nchw(g));
    conv::ConvGeom { n, c, h, w: wi, o, kh, kw, oh, ow, p: *p }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_act_at_impl(
    op: &'static str,
    x: View<'_>,
    w: View<'_>,
    bias: Option<View<'_>>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    at: View<'_>,
    allow_wino4: bool,
) -> Result<Storage> {
    let ((n, _, h, wi), (_, _, kh, kw)) = (nchw(x.shape()), nchw(w.shape()));
    let [oh, ow] = p.output_hw(h, wi, kh, kw).expect("conv2d_act_at: output size validated by caller");
    let at = indices(&at, op, n * oh * ow)?;
    conv_forward(&[x], w, bias, p, act, true, Some(&at), allow_wino4)
}

fn index_acc(
    op: &'static str,
    x: View<'_>,
    dim: usize,
    idx: View<'_>,
    src: View<'_>,
    f: impl FnOnce(&[f32], (usize, usize, usize), &[usize], &[f32]) -> Vec<f32>,
) -> Result<Storage> {
    let s3 = reduce::split3(x.shape().dims(), dim);
    let ix = indices(&idx, op, s3.1)?;
    Ok(f32_storage(f(&contiguous_f32(&x, op)?, s3, &ix, &contiguous_f32(&src, op)?)))
}

fn index_bwd(
    op: &'static str,
    grad: View<'_>,
    dim: usize,
    idx: View<'_>,
    input_shape: &Shape,
    f: impl FnOnce(&mut [f32], (usize, usize, usize), &[usize], &[f32]),
) -> Result<Storage> {
    let s3 = reduce::split3(input_shape.dims(), dim);
    let (ix, gd) = (indices(&idx, op, s3.1)?, contiguous_f32(&grad, op)?);
    let mut out = alloc_zeroed(input_shape.numel());
    f(&mut out, s3, &ix, &gd);
    Ok(f32_storage(out))
}

macro_rules! cpu_backend_fns {
    ($(fn $name:ident(&$self:ident $(, $arg:ident : $ty:ty)* $(,)?) -> $ret:ty { $($body:tt)* })*) => {
        $(fn $name(&$self $(, $arg: $ty)*) -> $ret { $($body)* })*
    };
}

fn pool_fwd(
    op: &'static str,
    x: View<'_>,
    p: &Pool2dParams,
    f: impl FnOnce(&[f32], (usize, usize, usize), &Pool2dParams, [usize; 2]) -> Vec<f32>,
) -> Result<Storage> {
    let (xd, pl) = (contiguous_f32(&x, op)?, planes(x.shape()));
    Ok(f32_storage(f(&xd, pl, p, pool_hw(p, pl, op))))
}

fn index_read(
    op: &'static str,
    x: View<'_>,
    dim: usize,
    idx: View<'_>,
    f32_fn: impl FnOnce(&[f32], (usize, usize, usize), &[usize]) -> Vec<f32>,
    gen_fn: impl FnOnce(&CpuStorage, &Layout, (usize, usize, usize), &[usize]) -> CpuStorage,
) -> Result<Storage> {
    let s3 = reduce::split3(x.shape().dims(), dim);
    let (ix, s) = (indices(&idx, op, s3.1)?, cpu(&x, op)?);
    if matches!(s, CpuStorage::F32(_)) {
        return Ok(f32_storage(f32_fn(&contiguous_f32(&x, op)?, s3, &ix)));
    }
    Ok(Storage::Cpu(gen_fn(s, x.layout, s3, &ix)))
}

impl Backend for CpuBackend {
    cpu_backend_fns! {
        fn name(&self) -> &'static str { "cpu" }
        fn full(&self, _d: Device, dt: DType, len: usize, v: f64) -> Result<Storage> {
            Ok(if dt == DType::F32 { f32_storage(alloc_filled(len, v as f32)) } else { Storage::Cpu(CpuStorage::full(dt, len, v)) })
        }
        fn upload(&self, _d: Device, data: &CpuStorage) -> Result<Storage> { Ok(Storage::Cpu(data.clone())) }
        fn download(&self, src: View<'_>) -> Result<CpuStorage> {
            let s = cpu(&src, "download")?;
            if let CpuStorage::F32(v) = s {
                return Ok(CpuStorage::F32(elementwise::copy_strided_f32_into(v, src.layout, alloc_uninit(src.layout.numel()))));
            }
            Ok(with_cpu_storage!(s, v => Element::into_storage(elementwise::copy_strided(v, src.layout))))
        }
        fn copy_strided(&self, src: View<'_>) -> Result<Storage> { Ok(Storage::Cpu(self.download(src)?)) }
        fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
            let s = cpu(&src, "cast")?;
            if s.dtype() == dtype { self.copy_strided(src) } else { Ok(Storage::Cpu(cast::cast(s, src.layout, dtype))) }
        }
        fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> { Ok(f32_storage(elementwise::unary(op, f32s(&x, op.name())?, x.layout))) }
        fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
            Ok(f32_storage(elementwise::unary_backward(op, f32s(&x, op.name())?, x.layout, f32s(&grad, op.name())?, grad.layout)))
        }
        fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
            Ok(f32_storage(elementwise::binary(op, f32s(&a, op.name())?, a.layout, f32s(&b, op.name())?, b.layout)))
        }
        fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage> {
            let (av, bv) = (f32s(&a, "where_cond")?, f32s(&b, "where_cond")?);
            Ok(f32_storage(match cpu(&cond, "where_cond")? {
                CpuStorage::F32(c) => elementwise::where3_f32(c, cond.layout, av, a.layout, bv, b.layout),
                CpuStorage::U8(c) => elementwise::where3_u8(c, cond.layout, av, a.layout, bv, b.layout),
                s => return Err(Error::UnsupportedDType { op: "where_cond", dtype: s.dtype() }),
            }))
        }
        fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
            let (d, s3) = (contiguous_f32(&x, "reduce")?, reduce::split3(x.shape().dims(), dim));
            Ok(match op {
                ReduceOp::ArgMax | ReduceOp::ArgMin => Storage::Cpu(CpuStorage::I64(reduce::reduce_arg(op == ReduceOp::ArgMax, &d, s3))),
                _ => f32_storage(reduce::reduce_f32(op, &d, s3)),
            })
        }
        fn reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> {
            Ok(f32_storage(reduce::reduce_var_f32(&contiguous_f32(&x, "reduce_var")?, reduce::split3(x.shape().dims(), dim), unbiased)))
        }
        fn softmax(&self, x: View<'_>, dim: usize, log: bool) -> Result<Storage> {
            Ok(f32_storage(softmax::softmax(&contiguous_f32(&x, "softmax")?, reduce::split3(x.shape().dims(), dim), log)))
        }
        fn softmax_backward(&self, y: View<'_>, grad: View<'_>, dim: usize, log: bool) -> Result<Storage> {
            let (yd, gd) = (contiguous_f32(&y, "softmax_backward")?, contiguous_f32(&grad, "softmax_backward")?);
            Ok(f32_storage(softmax::softmax_backward(&yd, &gd, reduce::split3(y.shape().dims(), dim), log)))
        }
        fn layer_norm(&self, x: View<'_>, w: Option<View<'_>>, b: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage, Storage)> {
            let op = "layer_norm";
            let (outer, d) = check_norm_views(op, &x, None, [w.as_ref(), b.as_ref()], [None, None])?;
            check_eps(op, eps)?;
            let (y, m, r) = norm::layer_norm(&contiguous_f32(&x, op)?, opt_contig(w, op)?.as_deref(), opt_contig(b, op)?.as_deref(), outer, d, eps);
            Ok((f32_storage(y), f32_storage(m), f32_storage(r)))
        }
        fn layer_norm_backward(&self, x: View<'_>, g: View<'_>, w: Option<View<'_>>, m: View<'_>, r: View<'_>, nw: bool, nb: bool) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
            let op = "layer_norm_backward";
            let (outer, d) = check_norm_views(op, &x, Some(&g), [w.as_ref(), None], [Some(&m), Some(&r)])?;
            let (dx, dw, db) = norm::layer_norm_backward(&contiguous_f32(&x, op)?, &contiguous_f32(&g, op)?, opt_contig(w, op)?.as_deref(), &contiguous_f32(&m, op)?, &contiguous_f32(&r, op)?, outer, d, nw, nb);
            Ok((f32_storage(dx), dw.map(f32_storage), db.map(f32_storage)))
        }
        fn rms_norm(&self, x: View<'_>, w: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
            let op = "rms_norm";
            let (outer, d) = check_norm_views(op, &x, None, [w.as_ref(), None], [None, None])?;
            check_eps(op, eps)?;
            let (y, r) = norm::rms_norm(&contiguous_f32(&x, op)?, opt_contig(w, op)?.as_deref(), outer, d, eps);
            Ok((f32_storage(y), f32_storage(r)))
        }
        fn rms_norm_backward(&self, x: View<'_>, g: View<'_>, w: Option<View<'_>>, r: View<'_>, nw: bool) -> Result<(Storage, Option<Storage>)> {
            let op = "rms_norm_backward";
            let (outer, d) = check_norm_views(op, &x, Some(&g), [w.as_ref(), None], [None, Some(&r)])?;
            let (dx, dw) = norm::rms_norm_backward(&contiguous_f32(&x, op)?, &contiguous_f32(&g, op)?, opt_contig(w, op)?.as_deref(), &contiguous_f32(&r, op)?, outer, d, nw);
            Ok((f32_storage(dx), dw.map(f32_storage)))
        }
        fn swiglu_split(&self, x: View<'_>) -> Result<Storage> { Ok(f32_storage(swiglu_split::forward(&contiguous_f32(&x, "swiglu_split")?, x.layout.dims().last().map_or(0, |d| d / 2)))) }
        fn swiglu_split_backward(&self, x: View<'_>, g: View<'_>) -> Result<Storage> {
            Ok(f32_storage(swiglu_split::backward(&contiguous_f32(&x, "swiglu_split")?, &contiguous_f32(&g, "swiglu_split")?, x.layout.dims().last().map_or(0, |d| d / 2))))
        }
        fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> { conv_forward(&[x], w, bias, p, None, false, None, false) }
        fn conv2d_act(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>) -> Result<Storage> { conv_forward(&[x], w, bias, p, act, true, None, true) }
        fn conv2d_act_at(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>, at: View<'_>) -> Result<Storage> { conv2d_act_at_impl("conv2d_act_at", x, w, bias, p, act, at, false) }
        fn conv2d_act_at_tiles(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>, at: View<'_>) -> Result<Storage> { conv2d_act_at_impl("conv2d_act_at_tiles", x, w, bias, p, act, at, true) }
        fn conv2d_act_cat(&self, xs: &[View<'_>], w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>) -> Result<Storage> { conv_forward(xs, w, bias, p, act, true, None, true) }
        fn conv2d_backward_input(&self, grad: View<'_>, w: View<'_>, input_shape: &Shape, p: &Conv2dParams) -> Result<Storage> {
            let (gd, wd, g) = (contiguous_f32(&grad, "conv2d_backward")?, contiguous_f32(&w, "conv2d_backward")?, conv_geom(input_shape, w.shape(), grad.shape(), p));
            let mut gx = if conv::backward_input_overwrites(&g) && !gd.is_empty() { alloc_uninit(input_shape.numel()) } else { alloc_zeroed(input_shape.numel()) };
            if !gx.is_empty() && !gd.is_empty() { conv::conv2d_backward_input(&gd, &wd, &mut gx, &g); }
            Ok(f32_storage(gx))
        }
        fn conv2d_backward_weight(&self, x: View<'_>, grad: View<'_>, weight_shape: &Shape, p: &Conv2dParams) -> Result<Storage> {
            let (xd, gd, g) = (contiguous_f32(&x, "conv2d_backward")?, contiguous_f32(&grad, "conv2d_backward")?, conv_geom(x.shape(), weight_shape, grad.shape(), p));
            let nonempty = !gd.is_empty() && !xd.is_empty();
            let mut gw = if nonempty { alloc_uninit(weight_shape.numel()) } else { alloc_zeroed(weight_shape.numel()) };
            if !gw.is_empty() && nonempty { conv::conv2d_backward_weight(&xd, &gd, &mut gw, &g); }
            Ok(f32_storage(gw))
        }
        fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
            let (xd, pl) = (contiguous_f32(&x, "max_pool2d")?, planes(x.shape()));
            let (v, i) = pool::max_pool2d(&xd, pl, p, pool_hw(p, pl, "max_pool2d"));
            Ok((f32_storage(v), Storage::Cpu(CpuStorage::I64(i))))
        }
        fn max_pool2d_values(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> { pool_fwd("max_pool2d", x, p, pool::max_pool2d_values) }
        fn max_pool2d_backward(&self, grad: View<'_>, indices: View<'_>, input_shape: &Shape, _p: &Pool2dParams) -> Result<Storage> {
            let op = "max_pool2d_backward";
            let gd = contiguous_f32(&grad, op)?;
            let CpuStorage::I64(v) = cpu(&indices, op)? else { return Err(Error::DTypeMismatch { op, expected: DType::I64, got: cpu(&indices, op)?.dtype() }) };
            let (_, _, oh, ow) = nchw(grad.shape());
            Ok(f32_storage(pool::max_pool2d_backward(&gd, &contiguous(v, indices.layout), planes(input_shape), oh * ow)))
        }
        fn avg_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> { pool_fwd("avg_pool2d", x, p, pool::avg_pool2d) }
        fn avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape, p: &Pool2dParams) -> Result<Storage> {
            let (gd, (_, _, oh, ow)) = (contiguous_f32(&grad, "avg_pool2d_backward")?, nchw(grad.shape()));
            Ok(f32_storage(pool::avg_pool2d_backward(&gd, planes(input_shape), p, [oh, ow])))
        }
        fn adaptive_avg_pool2d(&self, x: View<'_>, out_hw: [usize; 2]) -> Result<Storage> {
            Ok(f32_storage(pool::adaptive_avg_pool2d(&contiguous_f32(&x, "adaptive_avg_pool2d")?, planes(x.shape()), out_hw)))
        }
        fn adaptive_avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape) -> Result<Storage> {
            let (gd, (_, _, oh, ow)) = (contiguous_f32(&grad, "adaptive_avg_pool2d_backward")?, nchw(grad.shape()));
            Ok(f32_storage(pool::adaptive_avg_pool2d_backward(&gd, planes(input_shape), [oh, ow])))
        }
        fn upsample_nearest2d(&self, x: View<'_>, scale: [usize; 2]) -> Result<Storage> {
            Ok(f32_storage(pool::upsample_nearest2d(&contiguous_f32(&x, "upsample_nearest2d")?, planes(x.shape()), scale)))
        }
        fn upsample_nearest2d_backward(&self, grad: View<'_>, scale: [usize; 2]) -> Result<Storage> {
            let (gd, (np, oh, ow)) = (contiguous_f32(&grad, "upsample_nearest2d_backward")?, planes(grad.shape()));
            Ok(f32_storage(pool::upsample_nearest2d_backward(&gd, (np, oh / scale[0], ow / scale[1]), scale)))
        }
        fn space_to_depth_2x2(&self, x: View<'_>) -> Result<Storage> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::NotSupported { op: "space_to_depth_2x2", backend: self.name() });
            }
            let xd = contiguous_f32(&x, "space_to_depth_2x2")?;
            Ok(f32_storage(pool::space_to_depth_2x2(&xd, nchw(x.shape()))))
        }
        fn index_select(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
            index_read("index_select", x, dim, idx, index::index_select_f32, |s, l, s3, ix| with_cpu_storage!(s, v => Element::into_storage(index::index_select(&contiguous(v, l), s3, ix))))
        }
        fn index_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> { index_acc("index_add", x, dim, idx, src, index::index_add) }
        fn gather(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
            let di = idx.shape().dims()[dim];
            index_read("gather", x, dim, idx, |d, s3, ix| index::gather_f32(d, s3, ix, di), |s, l, s3, ix| with_cpu_storage!(s, v => Element::into_storage(index::gather(&contiguous(v, l), s3, ix, di))))
        }
        fn scatter_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> {
            let di = idx.shape().dims()[dim];
            index_acc("scatter_add", x, dim, idx, src, |xd, s3, ix, sd| index::scatter_add(xd, s3, ix, sd, di))
        }
        fn index_select_backward(&self, grad: View<'_>, dim: usize, idx: View<'_>, input_shape: &Shape) -> Result<Storage> {
            index_bwd("index_select_backward", grad, dim, idx, input_shape, index::index_add_into)
        }
        fn gather_backward(&self, grad: View<'_>, dim: usize, idx: View<'_>, input_shape: &Shape) -> Result<Storage> {
            let di = idx.shape().dims()[dim];
            index_bwd("gather_backward", grad, dim, idx, input_shape, |out, s3, ix, gd| index::scatter_add_into(out, s3, ix, gd, di))
        }
        fn topk(&self, x: View<'_>, k: usize, largest: bool) -> Result<(Storage, Storage)> {
            let (xd, d) = (contiguous_f32(&x, "topk")?, *x.shape().dims().last().unwrap_or(&1));
            let (v, i) = reduce::topk(&xd, x.layout.numel().checked_div(d).unwrap_or(0), d, k, largest);
            Ok((f32_storage(v), Storage::Cpu(CpuStorage::I64(i))))
        }
        fn rand_uniform_philox(&self, _d: Device, dt: DType, len: usize, lo: f32, hi: f32, key: u64, off: u64) -> Result<Storage> { crate::rng::philox::cpu_rand_uniform(dt, len, lo, hi, key, off) }
        fn rand_normal_philox(&self, _d: Device, dt: DType, len: usize, mean: f32, std: f32, key: u64, off: u64) -> Result<Storage> { crate::rng::philox::cpu_rand_normal(dt, len, mean, std, key, off) }
    }

    fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()> {
        let (s, d) = (cpu(&src, "copy_into")?, dst.as_cpu_mut("copy_into")?);
        if dst_layout.shape() != src.shape() {
            return Err(Error::ShapeMismatch {
                op: "copy_into",
                lhs: dst_layout.shape().clone(),
                rhs: src.shape().clone(),
            });
        }
        if !dst_layout.fits(d.len()) || !src.layout.fits(s.len()) {
            return Err(Error::invalid_shape(
                "copy_into",
                dst_layout.shape(),
                "layout reaches outside its storage",
            ));
        }
        if !dst_layout.is_non_overlapping() {
            return Err(Error::invalid_shape(
                "copy_into",
                dst_layout.shape(),
                "destination layout overlaps itself",
            ));
        }
        if let (CpuStorage::F32(d), CpuStorage::F32(s)) = (&mut *d, s)
            && dst_layout.numel() > 0
            && let Some(rd) = dst_layout.contiguous_range()
        {
            elementwise::copy_strided_f32_into_slice(s, src.layout, &mut d[rd]);
            return Ok(());
        }
        macro_rules! go {
            ($($v:ident),*) => (match (d, s) {
                $((CpuStorage::$v(d), CpuStorage::$v(s)) => elementwise::copy_into(d, dst_layout, s, src.layout),)*
                (d, s) => return Err(Error::DTypeMismatch { op: "copy_into", expected: d.dtype(), got: s.dtype() }),
            });
        }
        go!(F32, F16, U8, U32, I64);
        Ok(())
    }

    fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let ((ad, bd), (la, lb)) = ((f32s(&a, "matmul")?, f32s(&b, "matmul")?), (a.layout, b.layout));
        let r = la.rank();
        let (m, k, n) = (la.dims()[r - 2], la.dims()[r - 1], lb.dims()[r - 1]);
        let batch: usize = la.dims()[..r - 2].iter().product();
        if batch * m * n == 0 || k == 0 {
            return Ok(f32_storage(alloc_zeroed(batch * m * n)));
        }
        let mut out = alloc_uninit(batch * m * n);
        let ((rsa, csa), (rsb, csb)) =
            ((la.strides()[r - 2], la.strides()[r - 1]), (lb.strides()[r - 2], lb.strides()[r - 1]));
        if batch > 1
            && lb.strides()[..r - 2].iter().all(|&s| s == 0)
            && let Some(fl) = la.reshape(&Shape::new(&[batch * m, k]))
        {
            let lhs = gemm::Strided::lhs(ad, fl.offset(), fl.strides()[0], fl.strides()[1]);
            let rhs = gemm::Strided::rhs(bd, lb.offset(), rsb, csb);
            gemm::gemm(batch * m, n, k, &lhs, &rhs, &mut out, n, false, true);
        } else if batch == 1 {
            let lhs = gemm::Strided::lhs(ad, la.offset(), rsa, csa);
            let rhs = gemm::Strided::rhs(bd, lb.offset(), rsb, csb);
            gemm::gemm_ex(m, n, k, &lhs, &rhs, &mut out, n, false, rayon::current_num_threads(), None);
        } else {
            let (oa, ob) = (batch_offsets(la), batch_offsets(lb));
            let share = rayon::current_num_threads().div_ceil(batch).max(1);
            par_chunks(&mut out, m * n, &|i, c| {
                let lhs = gemm::Strided::lhs(ad, oa[i], rsa, csa);
                let rhs = gemm::Strided::rhs(bd, ob[i], rsb, csb);
                gemm::gemm_ex(m, n, k, &lhs, &rhs, c, n, false, share, None);
            });
        }
        Ok(f32_storage(out))
    }
}

/// conv2d forward over the channel concatenation of `xs` with optional bias, activation, and per-site dispatch.
#[allow(clippy::too_many_arguments)]
fn conv_forward(
    xs: &[View<'_>],
    w: View<'_>,
    bias: Option<View<'_>>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    inference: bool,
    sites: Option<&[usize]>,
    allow_wino4: bool,
) -> Result<Storage> {
    let owned = xs
        .iter()
        .map(|x| match conv_part(x)? {
            Some(_) => Ok(None),
            None => contiguous_f32(x, "conv2d").map(Some),
        })
        .collect::<Result<smallvec::SmallVec<[_; 4]>>>()?;
    let (n, _, h, wi) = nchw(xs[0].shape());
    let mut parts: smallvec::SmallVec<[_; 4]> = smallvec::SmallVec::with_capacity(xs.len());
    for (x, o) in xs.iter().zip(&owned) {
        let c = x.shape().dims()[1];
        parts.push(match o {
            Some(d) => conv::ConvPart::contiguous(d, c, h * wi),
            None => conv_part(x)?.expect("checked above"),
        });
    }
    let (c, wd, (o, _, kh, kw)) =
        (parts.iter().map(|p| p.c).sum(), contiguous_f32(&w, "conv2d")?, nchw(w.shape()));
    let [oh, ow] = p.output_hw(h, wi, kh, kw).expect("conv2d: output size validated by caller");
    let g = conv::ConvGeom { n, c, h, w: wi, o, kh, kw, oh, ow, p: *p };
    let (mut out, bd) = (alloc_uninit(n * o * oh * ow), opt_contig(bias, "conv2d")?);
    if !out.is_empty() {
        let epi = (bd.is_some() || act.is_some()).then_some(gemm::BiasAct { bias: bd.as_deref(), act });
        let input = conv::ConvInput { parts: &parts };
        if inference && allow_wino4 && conv::uses_winograd4(&g) {
            if let Some(u) = w
                .derived(derived_key("winograd f(4x4, 3x3)", w.layout), || {
                    conv::try_transform_weights4(&wd, o, c)
                })
                .as_deref()
            {
                match sites {
                    Some(at) => conv::winograd4_forward_at(
                        input,
                        &wd,
                        u,
                        &mut out,
                        &g,
                        epi,
                        &conv::winograd4_tiles_at(&g, at),
                    ),
                    None => conv::winograd4_forward(input, &wd, u, &mut out, &g, epi),
                }
                return Ok(f32_storage(out));
            }
        } else if inference && conv::uses_winograd(&g) {
            let u = w.derived(derived_key("winograd f(2x2, 3x3)", w.layout), || {
                conv::transform_weights(&wd, o, c)
            });
            match sites {
                Some(at) => {
                    conv::winograd_forward_at(input, &u, &mut out, &g, epi, &conv::winograd_tiles_at(&g, at))
                }
                None => conv::winograd_forward(input, &u, &mut out, &g, epi),
            }
            return Ok(f32_storage(out));
        }
        let packed_a = conv::uses_packed_pointwise_a(&g, inference, bd.is_some()).then(|| {
            w.derived(derived_key_with("pointwise packed A", g.p.groups, w.layout), || {
                conv::pack_pointwise_weights(&wd, &g)
            })
        });
        let pa = packed_a.as_deref().map(Vec::as_slice);
        if let Some(at) = sites
            && conv::pointwise_forward_at(input, &wd, pa, &mut out, &g, epi, at)
        {
            return Ok(f32_storage(out));
        }
        conv::conv2d_forward_parts_with_packed(input, &wd, pa, &mut out, &g, false, epi);
    }
    Ok(f32_storage(out))
}

fn derived_key(what: &str, layout: &Layout) -> u64 {
    derived_key_with(what, 0, layout)
}

fn derived_key_with(what: &str, tag: usize, layout: &Layout) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (what, tag, layout.offset(), layout.shape().dims(), layout.strides()).hash(&mut h);
    h.finish()
}
