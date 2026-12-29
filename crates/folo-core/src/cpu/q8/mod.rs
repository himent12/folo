//! int8 inference on the CPU (docs/MODEL.md §9.6, docs/CORE.md "int8 convs"): u8 activations on affine grids
//! (per-tensor or per-channel in C4), s8 weights, exact i32 accumulation with AVX-VNNI (`vpdpbusd`) where the CPU
//! has it and a portable kernel with the same integers where it does not.
//!
//! Activations are channel-blocked ("C4"): `[N][C / 4][H][W]` words of four u8 codes, channels `4g..4g + 4` of a
//! pixel in one `u32` (byte `t` is channel `4g + t`), so a word is one K step of four for the kernel. Every
//! buffer an activation lives in has [`SLACK`] words after its last plane: the kernel reads whole 24-column
//! tiles and drops the columns past a plane.
//!
//! - `silu.rs`: bit-exact Horner degree-5 + IEEE-division fast SiLU (`silu_q8`, scalar, AVX2, AVX-512, Wasm).
//! - `kernel.rs`: the 4 × 24 micro-kernel (VNNI, AVX-512 VNNI VL, AVX2, and portable), L1 `TileF32` part
//!   accumulator, and per-channel epilogue (dequantise, bias, SiLU, residual, requantise), the same bits on all paths.
//! - `fused.rs` + `fused_epi/` (`mod.rs`, `avx2.rs`) + `fused_pack.rs`: fused x86-64 L1-blocked tile-block drivers,
//!   L1-resident B-panel packing with 4× K-unrolled aligned 256-bit `1×1` microkernels, register-resident non-SiLU
//!   epilogues, and out-of-line row-wise `silu_q8_avx2_x3` / split-pair `silu_q8_avx2_x2` SiLU epilogues with
//!   direct `f32` writes for `conv`, `conv_per_channel`, and `stem_u8`.
//! - `fused_3x3/` (`mod.rs`, `kernels.rs`): single-barrier L1-hot rotating row-strip x86-64 driver for single-part
//!   `3×3, pad = 1` convs at stride 1 and stride 2, with multi-row weight reuse (`RB ∈ {1..=4}`) and shared-strip
//!   small-spatial `s=1`.
//! - `vnni512/` (`mod.rs`, `fused.rs`, `pack.rs`, `strip_3x3.rs`): 512-bit ZMM AVX-512 VNNI paired `8 × 48`
//!   (24-ZMM) / `4 × 48` / hybrid `4 × 24` microkernels, 64-byte-aligned L1 B-panel packing, bit-exact 16-lane
//!   SiLU, and fused tile-block / `3×3` row-strip drivers (`avx512f + avx512bw + avx512vl + avx512vnni`).
//! - `rows.rs`: input row-pointer preparation and row-band parallelised padded phase copies (`image_rows`).
//! - `stem/` (`mod.rs`, `tests.rs`): direct `u8` RGB0-to-C4 stem ([`QStem`], [`stem_u8`], [`pack_f32_to_rgb0_u8`])
//!   and fused `SPD(2×2)` + `1×1` stems ([`stem_spd12_u8`], [`stem_spd12_f32`], [`stem_spd12_f32_tensor`],
//!   [`pack_f32_to_spd12_c4`]).
//! - `conv.rs`: packed weights ([`QConv`]) and the conv drivers ([`conv`], [`conv_per_channel`]).
//! - this file: grids, C4 views, AVX2-vectorised packing from and to `f32`, max pools and upsamples on codes.
//! - `tests.rs`: everything against a scalar integer reference (VNNI/AVX2/AVX-512/portable kernels, epilogues, tails).

mod conv;
#[cfg(target_arch = "x86_64")]
mod fused;
#[cfg(target_arch = "x86_64")]
mod fused_3x3;
#[cfg(target_arch = "x86_64")]
mod fused_epi;
#[cfg(target_arch = "x86_64")]
mod fused_pack;
mod kernel;
mod quant;
mod rows;
mod silu;
mod stem;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod vnni512;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

pub use conv::{
    MAX_PAD, MAX_REDUCTION, MAX_STRIDE, QConv, QOut, conv, conv_per_channel, conv_size, out_size,
    should_decouple_parts,
};
pub use kernel::{kernel_name, uses_vnni};
pub use quant::quantize_weights;
pub use silu::silu_q8;
#[doc(hidden)]
pub use stem::pack_rgb0_to_spd12_c4;
pub use stem::{
    PIXEL_SCALE, QStem, pack_f32_to_rgb0_u8, pack_f32_to_spd12_c4, stem_spd12_f32, stem_spd12_f32_tensor,
    stem_spd12_u8, stem_u8,
};

/// Monomorphize an 8-way `(SILU, HAS_RES, OUT_U8)` dispatch onto a const-generic function.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! dispatch_epi8 {
    ($silu:expr, $has_res:expr, $is_u8:expr => $func:ident $(; pre = [$($pre:tt),+])? ; ($($arg:expr),* $(,)?)) => {
        match ($silu, $has_res, $is_u8) {
            (true, false, true) => $func::<$($($pre,)+)? true, false, true>($($arg),*),
            (false, false, true) => $func::<$($($pre,)+)? false, false, true>($($arg),*),
            (true, true, true) => $func::<$($($pre,)+)? true, true, true>($($arg),*),
            (false, true, true) => $func::<$($($pre,)+)? false, true, true>($($arg),*),
            (true, false, false) => $func::<$($($pre,)+)? true, false, false>($($arg),*),
            (false, false, false) => $func::<$($($pre,)+)? false, false, false>($($arg),*),
            (true, true, false) => $func::<$($($pre,)+)? true, true, false>($($arg),*),
            (false, true, false) => $func::<$($($pre,)+)? false, true, false>($($arg),*),
        }
    };
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) use dispatch_epi8;

/// Walk contiguous runs of valid output pixels within a padded-width (`wq != ow`) tile.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn walk_noncontiguous(
    cols: usize,
    (mut oy, mut ox): (usize, usize),
    (oh, ow, wq): (usize, usize, usize),
    mut visit: impl FnMut(usize, usize, usize),
) {
    let mut j = 0;
    while j < cols && oy < oh {
        if ox < ow {
            let take = (ow - ox).min(cols - j);
            visit(j, oy * ow + ox, take);
            (j, ox) = (j + take, ox + take);
        }
        let pad_rem = wq - ox;
        if pad_rem >= cols - j {
            break;
        }
        (j, oy, ox) = (j + pad_rem, oy + 1, 0);
    }
}

/// Words of readable slack after an activation's last plane.
pub const SLACK: usize = 64;

/// An affine u8 grid: `x ≈ scale · (q − zero)`, `q` in `0..=255`; 0 is always on the grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// Step between codes.
    pub scale: f32,
    /// The code of 0.
    pub zero: u8,
}

impl Grid {
    /// The grid spanning `[lo, hi]`, widened to hold 0 (a degenerate range gets a tiny step). The step is not
    /// finite when the range is not, or is wider than `f32::MAX`: callers check it (folo-vision's
    /// `Calibration::param` refuses such ranges).
    pub fn from_range(lo: f32, hi: f32) -> Grid {
        let (lo, hi) = (lo.min(0.0), hi.max(0.0));
        let scale = ((hi - lo) / 255.0).max(1e-8);
        let zero = (-lo / scale).round().clamp(0.0, 255.0) as u8;
        Grid { scale, zero }
    }

    /// `1 / scale`, the multiplier quantisation uses.
    #[inline]
    pub fn inv(&self) -> f32 {
        1.0 / self.scale
    }

    /// The code of `x`: `clamp(round(x · inv) + zero, 0, 255)`, ties to even, as the conv epilogue computes it.
    #[inline]
    pub fn quantize(&self, x: f32) -> u8 {
        let v = silu::minps(silu::maxps(x * self.inv(), -512.0), 512.0);
        (v.round_ties_even() as i32 + self.zero as i32).clamp(0, 255) as u8
    }

    /// The value of code `q`.
    #[inline]
    pub fn dequantize(&self, q: u8) -> f32 {
        self.scale * (q as i32 - self.zero as i32) as f32
    }
}

/// A C4 activation (or a channel slice of one) read in place: image `i`'s group `g` plane is the `h · w` words at
/// `offset + i · img_stride + g · h · w`.
#[derive(Debug, Clone, Copy)]
pub struct C4<'a> {
    /// The buffer.
    pub data: &'a [u32],
    /// Words before image 0's first plane.
    pub offset: usize,
    /// Words between images.
    pub img_stride: usize,
    /// Channels (a multiple of 4).
    pub c: usize,
    /// The grid's zero code (the single-grid conv pads with it; per-channel convs use the weights' zero points).
    pub zero: u8,
}

impl C4<'_> {
    /// Panics unless `n` images of `hw` pixels and the slack are inside `data`.
    pub fn check(&self, n: usize, hw: usize) {
        assert!(self.c.is_multiple_of(4), "C4: {} channels", self.c);
        if n == 0 {
            return;
        }
        let end = (n - 1)
            .checked_mul(self.img_stride)
            .and_then(|v| v.checked_add(self.offset))
            .and_then(|v| (self.c / 4).checked_mul(hw).and_then(|p| v.checked_add(p)))
            .and_then(|v| v.checked_add(SLACK));
        assert!(
            end.is_some_and(|e| self.data.len() >= e),
            "C4: buffer of {} words, need {end:?} (None: overflow)",
            self.data.len()
        );
    }
}

/// A C4 buffer for `n` images of `c` channels and `hw` pixels, with the slack, from folo-core's CPU buffer cache
/// (contents unspecified). Give it back with [`recycle`].
pub fn alloc(n: usize, c: usize, hw: usize) -> Vec<u32> {
    assert!(c.is_multiple_of(4), "q8::alloc: {c} channels");
    let len = n
        .checked_mul(c / 4)
        .and_then(|v| v.checked_mul(hw))
        .and_then(|v| v.checked_add(SLACK))
        .expect("q8::alloc: size overflow");
    words(len)
}

/// `n` words from the CPU buffer cache, contents unspecified.
pub(crate) fn words(n: usize) -> Vec<u32> {
    let v = std::mem::ManuallyDrop::new(crate::cpu::alloc_uninit(n));
    // SAFETY: f32 and u32 have the same size and alignment, and every bit pattern is a valid u32.
    unsafe { Vec::from_raw_parts(v.as_ptr() as *mut u32, v.len(), v.capacity()) }
}

/// Return a buffer from [`alloc`] (or any `Vec<u32>`) to the CPU buffer cache.
pub fn recycle(v: Vec<u32>) {
    let v = std::mem::ManuallyDrop::new(v);
    // SAFETY: as in `words`, the other way round (every u32 bit pattern is a valid f32).
    crate::cpu::recycle(unsafe { Vec::from_raw_parts(v.as_ptr() as *mut f32, v.len(), v.capacity()) });
}

#[inline(always)]
pub(super) fn quantize_group_tail(p: [&[f32]; 4], gs: [Grid; 4], out: &mut [u32], start: usize) {
    for j in start..out.len() {
        out[j] = u32::from_le_bytes([0, 1, 2, 3].map(|r| gs[r].quantize(p[r][j])));
    }
}

fn quantize_group(p: [&[f32]; 4], gs: [Grid; 4], out: &mut [u32]) {
    let len = out.len();
    assert!(p.iter().all(|s| s.len() >= len));
    #[cfg(target_arch = "x86_64")]
    if kernel::uses_avx2() {
        // SAFETY: AVX2 and FMA were detected; slices have at least `len` elements (asserted above).
        return unsafe { quantize_group_avx2(p, gs, out) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if kernel::uses_wasm_simd() {
        return wasm_simd::quantize_group_wasm(p, gs, out);
    }
    quantize_group_tail(p, gs, out, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_group_avx2(p: [&[f32]; 4], gs: [Grid; 4], out: &mut [u32]) {
    use std::arch::x86_64::*;
    let len = out.len();
    let (lo, hi) = (_mm256_set1_ps(-512.0), _mm256_set1_ps(512.0));
    let invs = gs.map(|g| _mm256_set1_ps(g.inv()));
    let [z0, z1, z2, z3] = gs.map(|g| g.zero as i16);
    let z01 = _mm256_setr_epi16(z0, z0, z0, z0, z1, z1, z1, z1, z0, z0, z0, z0, z1, z1, z1, z1);
    let z23 = _mm256_setr_epi16(z2, z2, z2, z2, z3, z3, z3, z3, z2, z2, z2, z2, z3, z3, z3, z3);
    let transpose = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
        11, 15,
    );
    macro_rules! quant8 {
        ($off:expr) => {{
            let q = |r: usize| {
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p[r].as_ptr().add($off)), invs[r]), lo),
                    hi,
                ))
            };
            let p01 = _mm256_adds_epi16(_mm256_packs_epi32(q(0), q(1)), z01);
            let p23 = _mm256_adds_epi16(_mm256_packs_epi32(q(2), q(3)), z23);
            _mm256_shuffle_epi8(_mm256_packus_epi16(p01, p23), transpose)
        }};
    }
    let mut i = 0;
    // SAFETY: `i + 16 <= len` (and `i + 8 <= len`) and all five slices have length `>= len`.
    unsafe {
        while i + 16 <= len {
            let (a, b) = (quant8!(i), quant8!(i + 8));
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, a);
            _mm256_storeu_si256(out.as_mut_ptr().add(i + 8) as *mut __m256i, b);
            i += 16;
        }
        while i + 8 <= len {
            let v = quant8!(i);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, v);
            i += 8;
        }
    }
    quantize_group_tail(p, gs, out, i);
}

#[inline(always)]
pub(super) fn deinterleave_tail(src: &[u32], even: &mut [u32], odd: &mut [u32], pad: u32, start: usize) {
    let w = src.len();
    for jj in start..even.len() {
        let x0 = 2 * jj;
        even[jj] = if x0 < w { src[x0] } else { pad };
        odd[jj] = if x0 + 1 < w { src[x0 + 1] } else { pad };
    }
}

/// Split `src[0..w]` into `even[j] = src[2*j]` and `odd[j] = src[2*j + 1]` (padded with `pad` when `2*j + 1 >= w`)
/// for `0 <= j < pairs`, using AVX2 `vshufps` + `vpermq` when available.
pub(super) fn deinterleave_even_odd(src: &[u32], even: &mut [u32], odd: &mut [u32], pad: u32) {
    assert_eq!(odd.len(), even.len(), "q8::deinterleave_even_odd: output length mismatch");
    #[cfg(target_arch = "x86_64")]
    if kernel::uses_avx2() {
        // SAFETY: AVX2 was detected; bounds checked inside.
        return unsafe { deinterleave_even_odd_avx2(src, even, odd, pad) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if kernel::uses_wasm_simd() {
        return wasm_simd::deinterleave_even_odd_wasm(src, even, odd, pad);
    }
    deinterleave_tail(src, even, odd, pad, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn deinterleave_u32x16_avx2(
    lo: std::arch::x86_64::__m256i,
    hi: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let (lo_f, hi_f) = (_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi));
    (
        _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(lo_f, hi_f))),
        _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(lo_f, hi_f))),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn deinterleave_even_odd_avx2(src: &[u32], even: &mut [u32], odd: &mut [u32], pad: u32) {
    use std::arch::x86_64::*;
    let (w, pairs) = (src.len(), even.len());
    let (mut rem, mut j) = ((w / 16).min(pairs / 8), 0usize);
    macro_rules! split8 {
        ($sp:expr) => {
            deinterleave_u32x16_avx2(_mm256_loadu_si256($sp), _mm256_loadu_si256(($sp).add(1)))
        };
    }
    // SAFETY: `2 * (j + 16) <= w` and `j + 16 <= pairs` (resp. `+ 8`) by `rem`.
    unsafe {
        while rem >= 2 {
            let sp = src.as_ptr().add(2 * j) as *const __m256i;
            let ((ev0, od0), (ev1, od1)) = (split8!(sp), split8!(sp.add(2)));
            let (ep, op) =
                (even.as_mut_ptr().add(j) as *mut __m256i, odd.as_mut_ptr().add(j) as *mut __m256i);
            _mm256_storeu_si256(ep, ev0);
            _mm256_storeu_si256(op, od0);
            _mm256_storeu_si256(ep.add(1), ev1);
            _mm256_storeu_si256(op.add(1), od1);
            j += 16;
            rem -= 2;
        }
        if rem == 1 {
            let (ev, od) = split8!(src.as_ptr().add(2 * j) as *const __m256i);
            _mm256_storeu_si256(even.as_mut_ptr().add(j) as *mut __m256i, ev);
            _mm256_storeu_si256(odd.as_mut_ptr().add(j) as *mut __m256i, od);
            j += 8;
        }
    }
    deinterleave_tail(src, even, odd, pad, j);
}

fn quantize_impl(
    x: &[f32],
    n: usize,
    c: usize,
    hw: usize,
    name: &str,
    grid_at: impl Fn(usize) -> [Grid; 4] + Sync,
    out: &mut [u32],
) {
    assert!(c.is_multiple_of(4), "{name}: {c} channels");
    let total =
        n.checked_mul(c).and_then(|v| v.checked_mul(hw)).unwrap_or_else(|| panic!("{name}: size overflow"));
    assert!(x.len() >= total && out.len() >= total / 4, "{name}: buffer too short");
    if total == 0 {
        return;
    }
    let groups = c / 4;
    let slice4 = |base: usize, len: usize| [0, 1, 2, 3].map(|r| &x[base + r * hw..base + r * hw + len]);
    if total < crate::cpu::PAR_MIN {
        for ig in 0..n * groups {
            let (img, g) = (ig / groups, ig % groups);
            quantize_group(slice4((img * c + 4 * g) * hw, hw), grid_at(g), &mut out[ig * hw..(ig + 1) * hw]);
        }
        return;
    }
    const BLOCK: usize = 4096;
    let blocks = hw.div_ceil(BLOCK);
    let optr = crate::cpu::elementwise::SendPtr(out.as_mut_ptr());
    let optr = &optr;
    crate::cpu::par_for(n * groups * blocks, &|t| {
        let (ig, b) = (t / blocks, t % blocks);
        let (img, g) = (ig / groups, ig % groups);
        let (p0, len) = (b * BLOCK, BLOCK.min(hw - b * BLOCK));
        // SAFETY: each `(ig, b)` owns disjoint words `ig * hw + p0..+len` inside `out` (`total / 4 <= out.len()`).
        let o = unsafe { std::slice::from_raw_parts_mut(optr.0.add(ig * hw + p0), len) };
        quantize_group(slice4((img * c + 4 * g) * hw + p0, len), grid_at(g), o);
    });
}

/// `[n][c][hw]` `f32` (`c` a multiple of 4) into C4 codes on `grid`.
pub fn quantize(x: &[f32], n: usize, c: usize, hw: usize, grid: Grid, out: &mut [u32]) {
    quantize_impl(x, n, c, hw, "q8::quantize", |_| [grid; 4], out);
}

/// `[n][c][hw]` `f32` (`c` a multiple of 4) into C4 codes on per-channel `grids` (`grids.len() == c`).
pub fn quantize_per_channel(x: &[f32], n: usize, c: usize, hw: usize, grids: &[Grid], out: &mut [u32]) {
    assert!(c.is_multiple_of(4), "q8::quantize_per_channel: {c} channels");
    assert_eq!(grids.len(), c, "q8::quantize_per_channel: grids length");
    quantize_impl(
        x,
        n,
        c,
        hw,
        "q8::quantize_per_channel",
        |g| grids[4 * g..4 * g + 4].try_into().unwrap(),
        out,
    );
}

#[inline(always)]
pub(super) fn dequantize_group_tail(src: &[u32], gs: [Grid; 4], p: &mut [&mut [f32]; 4], start: usize) {
    for j in start..src.len() {
        let w = src[j];
        for r in 0..4 {
            p[r][j] = gs[r].dequantize((w >> (8 * r)) as u8);
        }
    }
}

fn dequantize_group(src: &[u32], gs: [Grid; 4], mut p: [&mut [f32]; 4]) {
    let len = src.len();
    assert!(p.iter().all(|s| s.len() >= len));
    #[cfg(target_arch = "x86_64")]
    if kernel::uses_avx2() {
        // SAFETY: AVX2 and FMA were detected; slice lengths asserted above.
        return unsafe { dequantize_group_avx2(src, gs, &mut p) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if kernel::uses_wasm_simd() {
        return wasm_simd::dequantize_group_wasm(src, gs, &mut p);
    }
    dequantize_group_tail(src, gs, &mut p, 0);
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! dequantize_group_simd {
    (
        $L:literal, $src:expr, $gs:expr, $p:expr;
        isplat: $isplat:path, fsplat: $fsplat:path,
        load_u32: |$lp:ident| $load_u32:expr,
        unpack: |$uw:ident, $um:ident| $unpack:expr, isub: $isub:path, itof: $itof:path,
        fmul: $fmul:path,
        store_f: |$sp:ident, $sv:ident| $store_f:expr
    ) => {{
        let (src, gs, p) = ($src, $gs, $p);
        let len = src.len();
        debug_assert!(p.iter().all(|s| s.len() >= len));
        let (mask, vz, vs) =
            ($isplat(0xFF), gs.map(|g| $isplat(g.zero as i32)), gs.map(|g| $fsplat(g.scale)));
        let dsts = [p[0].as_mut_ptr(), p[1].as_mut_ptr(), p[2].as_mut_ptr(), p[3].as_mut_ptr()];
        // SAFETY: `off + $L <= len` and all five slices have length `>= len`.
        let done = unsafe {
            crate::cpu::simd_step_2x!(len, $L, |off| {
                let ($uw, $um) = (
                    {
                        let $lp = src.as_ptr().add(off);
                        $load_u32
                    },
                    mask,
                );
                let qs = $unpack;
                for r in 0..4 {
                    let ($sp, $sv) = (dsts[r].add(off), $fmul(vs[r], $itof($isub(qs[r], vz[r]))));
                    $store_f;
                }
            })
        };
        $crate::cpu::q8::dequantize_group_tail(src, gs, p, done);
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use dequantize_group_simd;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequantize_group_avx2(src: &[u32], gs: [Grid; 4], p: &mut [&mut [f32]; 4]) {
    use std::arch::x86_64::*;
    dequantize_group_simd!(
        8, src, gs, p;
        isplat: _mm256_set1_epi32, fsplat: _mm256_set1_ps,
        load_u32: |p| _mm256_loadu_si256(p as *const __m256i),
        unpack: |w, m| [
            _mm256_and_si256(w, m),
            _mm256_and_si256(_mm256_srli_epi32::<8>(w), m),
            _mm256_and_si256(_mm256_srli_epi32::<16>(w), m),
            _mm256_srli_epi32::<24>(w),
        ],
        isub: _mm256_sub_epi32, itof: _mm256_cvtepi32_ps, fmul: _mm256_mul_ps,
        store_f: |p, v| _mm256_storeu_ps(p, v)
    );
}

fn dequantize_impl(
    x: C4<'_>,
    n: usize,
    hw: usize,
    name: &str,
    grid_at: impl Fn(usize) -> [Grid; 4] + Sync,
    out: &mut [f32],
) {
    x.check(n, hw);
    let total =
        n.checked_mul(x.c).and_then(|v| v.checked_mul(hw)).unwrap_or_else(|| panic!("{name}: size overflow"));
    assert!(out.len() >= total, "{name}: output buffer too short");
    if total == 0 {
        return;
    }
    let groups = x.c / 4;
    let run = |ig: usize, o: &mut [f32]| {
        let (img, g) = (ig / groups, ig % groups);
        let src = &x.data[x.offset + img * x.img_stride + g * hw..][..hw];
        let (p0, rest) = o.split_at_mut(hw);
        let (p1, rest) = rest.split_at_mut(hw);
        let (p2, p3) = rest.split_at_mut(hw);
        dequantize_group(src, grid_at(g), [p0, p1, p2, p3]);
    };
    crate::cpu::run_par_chunks(&mut out[..total], 4 * hw, total >= crate::cpu::PAR_MIN, run);
}

/// C4 codes on `grid` into `[n][c][hw]` `f32`.
pub fn dequantize(x: C4<'_>, n: usize, hw: usize, grid: Grid, out: &mut [f32]) {
    dequantize_impl(x, n, hw, "q8::dequantize", |_| [grid; 4], out);
}

/// C4 codes on per-channel `grids` (`grids.len() == x.c`) into `[n][c][hw]` `f32`.
pub fn dequantize_per_channel(x: C4<'_>, n: usize, hw: usize, grids: &[Grid], out: &mut [f32]) {
    assert_eq!(grids.len(), x.c, "q8::dequantize_per_channel: grids length");
    dequantize_impl(
        x,
        n,
        hw,
        "q8::dequantize_per_channel",
        |g| grids[4 * g..4 * g + 4].try_into().unwrap(),
        out,
    );
}

/// Byte-wise maximum of two C4 words.
#[inline(always)]
pub(super) fn max4(a: u32, b: u32) -> u32 {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    u32::from_le_bytes([0, 1, 2, 3].map(|t| a[t].max(b[t])))
}

#[inline(always)]
pub(super) fn max_row_window(row: &[u32], xo: usize, r: usize) -> u32 {
    row[xo.saturating_sub(r)..=xo.saturating_add(r).min(row.len() - 1)].iter().fold(0u32, |m, &v| max4(m, v))
}

#[inline(always)]
pub(super) fn max_col_window(tmp: &[u32], w: usize, xx: usize, lo: usize, hi: usize) -> u32 {
    (lo..=hi).fold(0u32, |m, yy| max4(m, tmp[yy * w + xx]))
}

fn max_pool_plane(src: &[u32], h: usize, w: usize, r: usize, tmp: &mut [u32], o: &mut [u32]) {
    let hw = h.checked_mul(w).expect("q8::max_pool_plane: h * w overflow");
    assert!(src.len() >= hw && tmp.len() >= hw && o.len() >= hw);
    if hw == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel::uses_avx2() {
        // SAFETY: AVX2 was detected; buffer lengths asserted above.
        return unsafe { max_pool_plane_avx2(src, h, w, r, tmp, o) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if kernel::uses_wasm_simd() {
        return wasm_simd::max_pool_plane_wasm(src, h, w, r, tmp, o);
    }
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for (xo, d) in tmp[y * w..(y + 1) * w].iter_mut().enumerate() {
            *d = max_row_window(row, xo, r);
        }
    }
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), y.saturating_add(r).min(h - 1));
        for (xo, d) in o[y * w..(y + 1) * w].iter_mut().enumerate() {
            *d = max_col_window(tmp, w, xo, lo, hi);
        }
    }
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! max_pool_plane_simd {
    (
        $lanes:literal, $vty:ty, $load:path, $store:path, $max_u8:path;
        $src:expr, $h:expr, $w:expr, $r:expr, $tmp:expr, $o:expr
    ) => {{
        let (src, h, w, r, tmp, o) = ($src, $h, $w, $r, $tmp, $o);
        let (span, left_end, inner_end) = (r.saturating_mul(2).saturating_add(1), r.min(w), w.saturating_sub(r));
        for y in 0..h {
            let (row, dst) = (&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w]);
            for (xo, d) in dst.iter_mut().enumerate().take(left_end) {
                *d = $crate::cpu::q8::max_row_window(row, xo, r);
            }
            let mut xo = left_end;
            // SAFETY: `xo >= r` and `xo + $lanes <= w - r` implies `xo - r + d + $lanes <= w` for all `d in 0..span`.
            unsafe {
                while xo + $lanes <= inner_end {
                    let base = row.as_ptr().add(xo - r);
                    let mut m = $load(base as *const $vty);
                    for d in 1..span {
                        m = $max_u8(m, $load(base.add(d) as *const $vty));
                    }
                    $store(dst.as_mut_ptr().add(xo) as *mut $vty, m);
                    xo += $lanes;
                }
            }
            for (xx, d) in dst.iter_mut().enumerate().skip(xo) {
                *d = $crate::cpu::q8::max_row_window(row, xx, r);
            }
        }
        for y in 0..h {
            let (lo, hi) = (y.saturating_sub(r), y.saturating_add(r).min(h - 1));
            let dst = &mut o[y * w..(y + 1) * w];
            let mut xo = 0;
            // SAFETY: `yy * w + xo + $lanes <= h * w`.
            unsafe {
                while xo + $lanes <= w {
                    let mut m = $load(tmp.as_ptr().add(lo * w + xo) as *const $vty);
                    for yy in (lo + 1)..=hi {
                        m = $max_u8(m, $load(tmp.as_ptr().add(yy * w + xo) as *const $vty));
                    }
                    $store(dst.as_mut_ptr().add(xo) as *mut $vty, m);
                    xo += $lanes;
                }
            }
            for (xx, d) in dst.iter_mut().enumerate().skip(xo) {
                *d = $crate::cpu::q8::max_col_window(tmp, w, xx, lo, hi);
            }
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use max_pool_plane_simd;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn max_pool_plane_avx2(src: &[u32], h: usize, w: usize, r: usize, tmp: &mut [u32], o: &mut [u32]) {
    use std::arch::x86_64::*;
    max_pool_plane_simd!(8, __m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_max_epu8; src, h, w, r, tmp, o);
}

thread_local! {
    static MAX_POOL_TMP: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct ScratchWords(Vec<u32>);
impl Drop for ScratchWords {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        if !v.is_empty() {
            recycle(v);
        }
    }
}

/// `k × k` max pool, stride 1, padding `k / 2` (padding never wins), of C4 codes into a contiguous C4 `out`
/// (`[n][c / 4][h · w]`). Exact: max commutes with a monotone quantiser (per-tensor or per-channel).
pub fn max_pool(x: C4<'_>, n: usize, h: usize, w: usize, k: usize, out: &mut [u32]) {
    use rayon::prelude::*;

    let hw = h.checked_mul(w).expect("q8::max_pool: h * w overflow");
    x.check(n, hw);
    let groups = x.c / 4;
    let total = n.checked_mul(groups).and_then(|v| v.checked_mul(hw)).expect("q8::max_pool: size overflow");
    assert!(out.len() >= total, "q8::max_pool: output buffer too short");
    if total == 0 {
        return;
    }
    let r = k / 2;
    let plane_src = |ig: usize| &x.data[x.offset + (ig / groups) * x.img_stride + (ig % groups) * hw..][..hw];
    if total < crate::cpu::PAR_MIN {
        let mut run_serial = |tmp: &mut [u32]| {
            for (ig, o) in out[..total].chunks_exact_mut(hw).enumerate() {
                max_pool_plane(plane_src(ig), h, w, r, tmp, o);
            }
        };
        if hw < crate::cpu::pool_alloc::MIN_POOLED {
            let ran = MAX_POOL_TMP.try_with(|cell| {
                let Ok(mut tmp) = cell.try_borrow_mut() else { return false };
                if tmp.len() < hw {
                    tmp.resize(hw, 0);
                }
                run_serial(&mut tmp[..hw]);
                true
            });
            if !matches!(ran, Ok(true)) {
                run_serial(&mut vec![0u32; hw]);
            }
        } else {
            run_serial(&mut ScratchWords(words(hw)).0);
        }
        return;
    }
    out[..total].par_chunks_exact_mut(hw).enumerate().for_each_init(
        || ScratchWords(words(hw)),
        |tmp, (ig, o)| max_pool_plane(plane_src(ig), h, w, r, &mut tmp.0, o),
    );
}

#[inline(always)]
pub(super) fn upsample2_row_tail(srow: &[u32], d0: &mut [u32], d1: &mut [u32], start: usize) {
    for (xx, &v) in srow.iter().enumerate().skip(start) {
        (d0[2 * xx], d0[2 * xx + 1], d1[2 * xx], d1[2 * xx + 1]) = (v, v, v, v);
    }
}

fn upsample2_plane(src: &[u32], h: usize, w: usize, o: &mut [u32]) {
    let hw = h.checked_mul(w).expect("q8::upsample2_plane: h * w overflow");
    let ow = w.checked_mul(2).expect("q8::upsample2_plane: width overflow");
    let ohw = hw.checked_mul(4).expect("q8::upsample2_plane: output size overflow");
    assert!(src.len() >= hw && o.len() >= ohw);
    #[cfg(target_arch = "x86_64")]
    if kernel::uses_avx2() {
        // SAFETY: AVX2 was detected; buffer lengths asserted above.
        return unsafe { upsample2_plane_avx2(src, h, w, o) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if kernel::uses_wasm_simd() {
        return wasm_simd::upsample2_plane_wasm(src, h, w, o);
    }
    for y in 0..h {
        let (d0, d1) = o[2 * y * ow..(2 * y + 2) * ow].split_at_mut(ow);
        upsample2_row_tail(&src[y * w..(y + 1) * w], d0, d1, 0);
    }
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! upsample2_plane_simd {
    ($step:literal, $ty:ty, $ld:ident, $st:ident, |$v:ident| $dup:expr; $src:expr, $h:expr, $w:expr, $o:expr) => {{
        let ow = 2 * $w;
        for y in 0..$h {
            let srow = &$src[y * $w..(y + 1) * $w];
            let (d0, d1) = $o[2 * y * ow..(2 * y + 2) * ow].split_at_mut(ow);
            let mut x = 0;
            // SAFETY: `x + $step <= $w` and `2 * x + 2 * $step <= ow`.
            unsafe {
                while x + $step <= $w {
                    let $v = $ld(srow.as_ptr().add(x) as *const $ty);
                    let (out0, out1) = $dup;
                    for d in [&mut *d0, &mut *d1] {
                        $st(d.as_mut_ptr().add(2 * x) as *mut $ty, out0);
                        $st(d.as_mut_ptr().add(2 * x + $step) as *mut $ty, out1);
                    }
                    x += $step;
                }
            }
            $crate::cpu::q8::upsample2_row_tail(srow, d0, d1, x);
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use upsample2_plane_simd;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn upsample2_plane_avx2(src: &[u32], h: usize, w: usize, o: &mut [u32]) {
    use std::arch::x86_64::*;
    upsample2_plane_simd!(8, __m256i, _mm256_loadu_si256, _mm256_storeu_si256, |v| {
        let (lo, hi) = (_mm256_unpacklo_epi32(v, v), _mm256_unpackhi_epi32(v, v));
        (_mm256_permute2x128_si256::<0x20>(lo, hi), _mm256_permute2x128_si256::<0x31>(lo, hi))
    }; src, h, w, o);
}

/// Nearest-neighbour upsample by 2 of C4 codes into a contiguous C4 `out` (`[n][c / 4][2h · 2w]`).
pub fn upsample2(x: C4<'_>, n: usize, h: usize, w: usize, out: &mut [u32]) {
    let hw = h.checked_mul(w).expect("q8::upsample2: h * w overflow");
    x.check(n, hw);
    let groups = x.c / 4;
    let ohw = hw.checked_mul(4).expect("q8::upsample2: output plane overflow");
    let total = n.checked_mul(groups).and_then(|v| v.checked_mul(ohw)).expect("q8::upsample2: size overflow");
    assert!(out.len() >= total, "q8::upsample2: output buffer too short");
    if total == 0 {
        return;
    }
    let run = |ig: usize, o: &mut [u32]| {
        upsample2_plane(
            &x.data[x.offset + (ig / groups) * x.img_stride + (ig % groups) * hw..][..hw],
            h,
            w,
            o,
        );
    };
    crate::cpu::run_par_chunks(&mut out[..total], ohw, total >= 2 * crate::cpu::PAR_MIN, run);
}
