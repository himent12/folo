//! The int8 micro-kernel and its epilogue: `acc[r][j] = Σ_p Σ_t a[p][r].byte(t) · b_p[j].byte(t)` over a
//! `MR × NR` tile (4 output channels, one C4 group, × 24 columns), the four bytes of each i32 being four
//! consecutive K entries (u8 activations × s8 weights), accumulated exactly in i32. One AVX-VNNI version
//! (`vpdpbusd`) and a portable one, chosen at run time; both give the same integers.
//!
//! The epilogue turns a finished tile into outputs: [`Epi::apply`] (portable) and its AVX2 twin, bit for bit the
//! same (the SiLU is [`super::silu::silu_q8`], division-free and bit-exact on both paths). The twin runs on any
//! CPU with AVX2 and FMA, VNNI or not; `FOLO_Q8_SCALAR` turns off both vector paths.

use std::sync::OnceLock;

#[cfg(all(target_arch = "x86_64", test))]
pub(crate) use super::silu::silu_q8_avx2;
use super::silu::{maxps, minps, silu_q8};

/// Output channels per tile: one C4 group.
pub const MR: usize = 4;
/// Columns (output pixels) per tile: three ymm registers of 8 i32 lanes.
pub const NR: usize = 24;

/// A finished tile of i32 accumulators.
pub type Tile = [[i32; NR]; MR];

/// An L1-resident `f32` tile (`4 × 24 × 4 = 384` bytes) for register-safe sequential per-part concat
/// accumulation (`tile_f32[r][j] += (acc_p[r][j] - corr_p[r]) * scale_p[r]`).
pub type TileF32 = [[f32; NR]; MR];

/// `acc = A_panel · B` over `ks` K steps: `a` is the `[ks][MR]` panel, B's row `p` is the `NR` words at
/// `rows[p] + col`.
pub(crate) type QKernel = unsafe fn(usize, *const i32, *const *const u32, usize, &mut Tile);

/// Split a packed 4×`i8` weight word into even (`[b0, b2]`) and odd (`[b1, b3]`) sign-extended 16-bit pairs
/// for exact non-VNNI `vpmaddwd` / `i32x4_dot_i16x8` accumulation.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn split_w_i8(w: i32) -> (i32, i32) {
    let b = w.to_le_bytes();
    let ev = (b[0] as i8 as i16 as u16 as u32) | ((b[2] as i8 as i16 as u16 as u32) << 16);
    let od = (b[1] as i8 as i16 as u16 as u32) | ((b[3] as i8 as i16 as u16 as u32) << 16);
    (ev as i32, od as i32)
}

#[derive(Clone, Copy)]
enum ActiveKernel {
    #[cfg(target_arch = "x86_64")]
    Avx512VnniZmm,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128,
    Scalar,
}

fn active_kernel() -> ActiveKernel {
    static K: OnceLock<ActiveKernel> = OnceLock::new();
    *K.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if uses_avx512_vnni_zmm() {
                return ActiveKernel::Avx512VnniZmm;
            }
            if uses_avx_vnni() {
                return ActiveKernel::AvxVnni;
            }
            if uses_avx512_vnni() {
                return ActiveKernel::Avx512Vnni;
            }
            if uses_avx2_kernel() {
                return ActiveKernel::Avx2;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if uses_wasm_simd() {
            return ActiveKernel::WasmSimd128;
        }
        ActiveKernel::Scalar
    })
}

/// The kernel in use: 512-bit AVX-512 VNNI, AVX-VNNI, AVX-512 VNNI (256-bit VL), exact AVX2 (`vpmaddwd`),
/// Wasm SIMD128 (`i32x4_dot_i16x8`), or portable scalar.
pub(crate) fn kernel() -> QKernel {
    match active_kernel() {
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx512VnniZmm => kernel_avx512vnni_zmm_entry,
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::AvxVnni => kernel_vnni_entry,
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx512Vnni => kernel_avx512vnni_entry,
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx2 => kernel_avx2_entry,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        ActiveKernel::WasmSimd128 => super::wasm_simd::kernel_wasm_simd128,
        ActiveKernel::Scalar => kernel_scalar,
    }
}

/// Human-readable name of the active int8 micro-kernel (`"AVX-512 VNNI (512-bit)"`, `"AVX-VNNI"`,
/// `"AVX-512 VNNI"`, `"AVX2"`, `"Wasm SIMD128"`, or `"portable"`).
pub fn kernel_name() -> &'static str {
    match active_kernel() {
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx512VnniZmm => "AVX-512 VNNI (512-bit)",
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::AvxVnni => "AVX-VNNI",
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx512Vnni => "AVX-512 VNNI",
        #[cfg(target_arch = "x86_64")]
        ActiveKernel::Avx2 => "AVX2",
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        ActiveKernel::WasmSimd128 => "Wasm SIMD128",
        ActiveKernel::Scalar => "portable",
    }
}

/// True when the int8 kernels run on hardware VNNI (`vpdpbusd` via AVX-512 VNNI or AVX-VNNI).
pub fn uses_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(
            active_kernel(),
            ActiveKernel::Avx512VnniZmm | ActiveKernel::AvxVnni | ActiveKernel::Avx512Vnni
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

macro_rules! cached_flag {
    ($(#[$meta:meta])* $vis:vis fn $name:ident() -> bool { $($body:tt)* }) => {
        $(#[$meta])*
        $vis fn $name() -> bool {
            static V: OnceLock<bool> = OnceLock::new();
            *V.get_or_init(|| { $($body)* })
        }
    };
}

cached_flag!(
    /// True when the Wasm SIMD128 int8 kernels and C4 helpers are enabled (unless `FOLO_Q8_SCALAR` is set).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(crate) fn uses_wasm_simd() -> bool {
        std::env::var_os("FOLO_Q8_SCALAR").is_none()
    }
);

#[cfg(target_arch = "x86_64")]
fn allow_simd(allow_vnni: bool) -> bool {
    std::env::var_os("FOLO_Q8_SCALAR").is_none()
        && (!allow_vnni || std::env::var_os("FOLO_Q8_NO_VNNI").is_none())
}

cached_flag!(
    #[cfg(target_arch = "x86_64")]
    pub(super) fn uses_avx512_vnni_zmm() -> bool {
        allow_simd(true)
            && std::env::var_os("FOLO_Q8_NO_AVX512").is_none()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
);

cached_flag!(
    #[cfg(target_arch = "x86_64")]
    pub(super) fn uses_avx_vnni() -> bool {
        allow_simd(true) && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
    }
);

cached_flag!(
    #[cfg(target_arch = "x86_64")]
    pub(super) fn uses_avx512_vnni() -> bool {
        allow_simd(true)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vl")
    }
);

cached_flag!(
    #[cfg(target_arch = "x86_64")]
    fn uses_avx2_kernel() -> bool {
        allow_simd(false) && std::is_x86_feature_detected!("avx2")
    }
);

cached_flag!(
    /// True when the epilogue runs its AVX2 + FMA form (unless `FOLO_Q8_SCALAR` is set).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn uses_avx2() -> bool {
        allow_simd(false) && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
);

/// The portable kernel.
///
/// # Safety
/// `a` points to `ks · MR` words; each `rows[p]` (`p < ks`) to at least `col + NR` words.
pub(crate) unsafe fn kernel_scalar(
    ks: usize,
    a: *const i32,
    rows: *const *const u32,
    col: usize,
    acc: &mut Tile,
) {
    *acc = [[0; NR]; MR];
    for p in 0..ks {
        // SAFETY: guaranteed by the caller.
        let (ap, bp) = unsafe { (std::slice::from_raw_parts(a.add(p * MR), MR), (*rows.add(p)).add(col)) };
        // SAFETY: as above.
        let b = unsafe { std::slice::from_raw_parts(bp, NR) };
        for (r, &w) in ap.iter().enumerate() {
            let wb = w.to_le_bytes();
            for (j, &x) in b.iter().enumerate() {
                let xb = x.to_le_bytes();
                acc[r][j] += (0..4).map(|t| xb[t] as i32 * wb[t] as i8 as i32).sum::<i32>();
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn kernel_avx512vnni_zmm_entry(
    ks: usize,
    a: *const i32,
    rows: *const *const u32,
    col: usize,
    acc: &mut Tile,
) {
    // SAFETY: selected only after detecting avx2, fma, avx512f, avx512bw, avx512vl, and avx512vnni.
    unsafe { super::vnni512::kernel_avx512vnni_zmm(ks, a, rows, col, acc) }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_kernel_256 {
    ($fn_name:ident, $entry_name:ident, feature = $feat:literal, dp_mode = $dp_mode:ident, unroll4 = $unroll4:literal) => {
        unsafe fn $entry_name(ks: usize, a: *const i32, rows: *const *const u32, col: usize, acc: &mut Tile) {
            // SAFETY: selected only after detecting `$feat`; pointer contract is forwarded.
            unsafe { $fn_name(ks, a, rows, col, acc) }
        }

        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $fn_name(
            ks: usize,
            a: *const i32,
            rows: *const *const u32,
            col: usize,
            acc: &mut Tile,
        ) {
            use std::arch::x86_64::*;
            let z = _mm256_setzero_si256();
            let mut c = [[z; 3]; 4];
            macro_rules! step {
                ($p:expr) => {
                    super::fused_epi::load_and_dp_256!(
                        $dp_mode,
                        _mm256_loadu_si256,
                        3,
                        z,
                        (*rows.add($p)).add(col),
                        a.add(($p) * MR),
                        c
                    );
                };
            }
            // SAFETY: caller guarantees `ks * MR` words at `a` and `col + NR` words at every row.
            unsafe {
                let mut p = 0;
                if $unroll4 {
                    while p + 4 <= ks {
                        step!(p);
                        step!(p + 1);
                        step!(p + 2);
                        step!(p + 3);
                        p += 4;
                    }
                }
                while p < ks {
                    step!(p);
                    p += 1;
                }
                super::fused_epi::store_tile_4x3!(_mm256_storeu_si256, __m256i, 3, acc.as_mut_ptr(), c);
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_kernel_256!(
    kernel_vnni,
    kernel_vnni_entry,
    feature = "avx2,avxvnni",
    dp_mode = avxvnni,
    unroll4 = true
);
#[cfg(target_arch = "x86_64")]
define_kernel_256!(
    kernel_avx512vnni,
    kernel_avx512vnni_entry,
    feature = "avx2,avx512vnni,avx512vl",
    dp_mode = avx512vnni,
    unroll4 = true
);
#[cfg(target_arch = "x86_64")]
define_kernel_256!(kernel_avx2, kernel_avx2_entry, feature = "avx2", dp_mode = avx2, unroll4 = false);

/// Fold one part's finished `i32` tile into `dst`: `dst[r][j] = (acc[r][j] - corr[r]) * scale[r] + dst[r][j]`.
/// Scalar, AVX2, and Wasm SIMD128 execute the exact same operations in the same order.
pub(crate) fn accumulate_part_f32(acc: &Tile, corr: &[i32; MR], scale: &[f32; MR], dst: &mut TileF32) {
    #[cfg(target_arch = "x86_64")]
    if uses_avx2() {
        // SAFETY: AVX2 and FMA were detected.
        return unsafe { accumulate_part_f32_avx2(acc, corr, scale, dst) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if uses_wasm_simd() {
        super::wasm_simd::accumulate_part_f32_wasm(acc, corr, scale, dst);
        return;
    }
    for r in 0..MR {
        let (cr, sr) = (corr[r], scale[r]);
        for j in 0..NR {
            dst[r][j] = super::silu::fmadd(acc[r][j].wrapping_sub(cr) as f32, sr, dst[r][j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_part_f32_avx2(acc: &Tile, corr: &[i32; MR], scale: &[f32; MR], dst: &mut TileF32) {
    use std::arch::x86_64::*;
    // SAFETY: local arrays of fixed length `MR × NR` (`NR = 24 = 3 * 8`).
    unsafe {
        for r in 0..MR {
            let vc = _mm256_set1_epi32(corr[r]);
            let vs = _mm256_set1_ps(scale[r]);
            for k in 0..NR / 8 {
                let a = _mm256_loadu_si256(acc[r].as_ptr().add(8 * k) as *const __m256i);
                let t = _mm256_cvtepi32_ps(_mm256_sub_epi32(a, vc));
                let cur = _mm256_loadu_ps(dst[r].as_ptr().add(8 * k));
                _mm256_storeu_ps(dst[r].as_mut_ptr().add(8 * k), _mm256_fmadd_ps(t, vs, cur));
            }
        }
    }
}

/// The output of a tile's epilogue (supports per-channel C4 grids at zero extra SIMD cost).
#[derive(Clone, Copy)]
pub(crate) enum Out<'a> {
    /// u8 codes on per-channel grids `(inv_scale[r], zero[r])`, packed four channels to a word (C4).
    U8 { inv: &'a [f32; MR], zero: &'a [i32; MR] },
    /// `f32` values.
    F32,
}

/// One output channel group's epilogue: `y = (acc − corr) · scale + bias` (or `tile_f32 + bias`), SiLU if `silu`,
/// `+ rs[r] · (byte(res, r) − rz[r])` with a residual, then quantised per channel (`clamp(round(y · inv[r]) +
/// zero[r], 0, 255)`, ties to even) or kept `f32`.
#[derive(Clone, Copy)]
pub(crate) struct Epi<'a> {
    pub corr: &'a [i32; MR],
    pub scale: &'a [f32; MR],
    pub bias: &'a [f32; MR],
    pub silu: bool,
    /// Per-channel residual grids `(scale[r], zero[r])`.
    pub res: Option<(&'a [f32; MR], &'a [i32; MR])>,
    pub out: Out<'a>,
}

/// The value of row `r` of word `w` (C4: byte `r`).
#[inline(always)]
fn byte(w: u32, r: usize) -> i32 {
    ((w >> (8 * r)) & 0xFF) as i32
}

impl Epi<'_> {
    #[inline(always)]
    fn finish_value(&self, r: usize, mut y: f32, res: u32) -> f32 {
        if self.silu {
            y = silu_q8(y);
        }
        if let Some((rs, rz)) = self.res {
            y = super::silu::fmadd(rs[r], (byte(res, r) - rz[r]) as f32, y);
        }
        y
    }

    #[inline(always)]
    fn apply_scalar<const FROM_F32: bool>(
        &self,
        acc: Option<&Tile>,
        tile: Option<&TileF32>,
        n: usize,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        for j in 0..n {
            let mut word = 0u32;
            for r in 0..MR {
                let raw = if FROM_F32 {
                    tile.unwrap()[r][j] + self.bias[r]
                } else {
                    super::silu::fmadd(
                        acc.unwrap()[r][j].wrapping_sub(self.corr[r]) as f32,
                        self.scale[r],
                        self.bias[r],
                    )
                };
                let y = self.finish_value(r, raw, res[j]);
                match self.out {
                    Out::F32 => f[r][j] = y,
                    Out::U8 { inv, zero } => {
                        let v = minps(maxps(y * inv[r], -512.0), 512.0).round_ties_even() as i32;
                        word |= ((v + zero[r]).clamp(0, 255) as u32) << (8 * r);
                    }
                }
            }
            q[j] = word;
        }
    }

    /// The portable epilogue of `acc` for the first `n` columns: C4 words into `q` (with `res` the residual
    /// words), or `f32` rows into `f` (`f[r][j]`).
    pub(crate) fn apply(
        &self,
        acc: &Tile,
        n: usize,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        self.apply_scalar::<false>(Some(acc), None, n, res, q, f);
    }

    /// Portable epilogue from a pre-accumulated `TileF32` (adds `bias`, runs SiLU/residual/requant).
    pub(crate) fn apply_f32(
        &self,
        tile: &TileF32,
        n: usize,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        self.apply_scalar::<true>(None, Some(tile), n, res, q, f);
    }

    fn apply_full_impl<const FROM_F32: bool>(
        &self,
        acc: Option<&Tile>,
        tile: Option<&TileF32>,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        #[cfg(target_arch = "x86_64")]
        if uses_avx2() {
            let ap = acc.map_or(std::ptr::null(), |a| a.as_ptr() as *const i32);
            let tp = tile.map_or(std::ptr::null(), |t| t.as_ptr() as *const f32);
            // SAFETY: AVX2 and FMA were detected.
            return unsafe { self.apply_avx2_ptr::<FROM_F32>(ap, tp, res.as_ptr(), q.as_mut_ptr(), f) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if uses_wasm_simd() {
            // SAFETY: `res` and `q` have length `NR`.
            return unsafe {
                super::wasm_simd::apply_epi_wasm::<FROM_F32>(self, acc, tile, res.as_ptr(), q.as_mut_ptr(), f)
            };
        }
        self.apply_scalar::<FROM_F32>(acc, tile, NR, res, q, f);
    }

    /// [`Epi::apply`] for all `NR` columns, vectorised when the CPU has AVX2+FMA or Wasm SIMD128; the same bits.
    pub(crate) fn apply_full(&self, acc: &Tile, res: &[u32; NR], q: &mut [u32; NR], f: &mut [[f32; NR]; MR]) {
        self.apply_full_impl::<false>(Some(acc), None, res, q, f);
    }

    /// [`Epi::apply_f32`] for all `NR` columns, vectorised when the CPU has AVX2+FMA or Wasm SIMD128; the same bits.
    pub(crate) fn apply_f32_full(
        &self,
        tile: &TileF32,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        self.apply_full_impl::<true>(None, Some(tile), res, q, f);
    }

    /// The AVX2 epilogue, 8 columns at a time (used directly by unit tests).
    #[cfg(all(target_arch = "x86_64", test))]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_avx2(
        &self,
        acc: &Tile,
        res: &[u32; NR],
        q: &mut [u32; NR],
        f: &mut [[f32; NR]; MR],
    ) {
        // SAFETY: forwarded; `q` has `NR` writable words.
        unsafe {
            self.apply_avx2_ptr::<false>(
                acc.as_ptr() as *const i32,
                std::ptr::null(),
                res.as_ptr(),
                q.as_mut_ptr(),
                f,
            );
        }
    }

    /// Shared direct-to-`q_dst` full-tile writer for `acc` (`FROM_F32 = false`) or `tile` (`FROM_F32 = true`).
    ///
    /// # Safety
    /// `q_dst` is writable for `NR` words; `res_ptr` is readable for `NR` words when `self.res.is_some()`.
    unsafe fn apply_full_u8_direct_impl<const FROM_F32: bool>(
        &self,
        acc: Option<&Tile>,
        tile: Option<&TileF32>,
        res_ptr: *const u32,
        q_dst: *mut u32,
    ) {
        let mut dummy = [[0f32; NR]; MR];
        #[cfg(target_arch = "x86_64")]
        if uses_avx2() {
            let ap = acc.map_or(std::ptr::null(), |a| a.as_ptr() as *const i32);
            let tp = tile.map_or(std::ptr::null(), |t| t.as_ptr() as *const f32);
            // SAFETY: AVX2 and FMA were detected; pointers guaranteed by caller.
            return unsafe { self.apply_avx2_ptr::<FROM_F32>(ap, tp, res_ptr, q_dst, &mut dummy) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if uses_wasm_simd() {
            // SAFETY: pointers guaranteed by caller.
            return unsafe {
                super::wasm_simd::apply_epi_wasm::<FROM_F32>(self, acc, tile, res_ptr, q_dst, &mut dummy)
            };
        }
        let mut resw = [0u32; NR];
        if self.res.is_some() {
            // SAFETY: `res_ptr` is readable for `NR` words.
            unsafe { std::ptr::copy_nonoverlapping(res_ptr, resw.as_mut_ptr(), NR) };
        }
        let mut qw = [0u32; NR];
        self.apply_scalar::<FROM_F32>(acc, tile, NR, &resw, &mut qw, &mut dummy);
        // SAFETY: `q_dst` is writable for `NR` words.
        unsafe { std::ptr::copy_nonoverlapping(qw.as_ptr(), q_dst, NR) };
    }

    /// [`apply_full`] writing a full `NR`-word contiguous C4 tile directly to `q_dst` (skipping the `qw` copy).
    ///
    /// # Safety
    /// `q_dst` is writable for `NR` words; `res_ptr` is readable for `NR` words when `self.res.is_some()`.
    pub(crate) unsafe fn apply_full_u8_direct(&self, acc: &Tile, res_ptr: *const u32, q_dst: *mut u32) {
        // SAFETY: forwarded.
        unsafe { self.apply_full_u8_direct_impl::<false>(Some(acc), None, res_ptr, q_dst) }
    }

    /// [`apply_f32_full`] writing a full `NR`-word contiguous C4 tile directly to `q_dst`.
    ///
    /// # Safety
    /// `q_dst` is writable for `NR` words; `res_ptr` is readable for `NR` words when `self.res.is_some()`.
    pub(crate) unsafe fn apply_f32_full_u8_direct(
        &self,
        tile: &TileF32,
        res_ptr: *const u32,
        q_dst: *mut u32,
    ) {
        // SAFETY: forwarded.
        unsafe { self.apply_full_u8_direct_impl::<true>(None, Some(tile), res_ptr, q_dst) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_avx2_ptr<const FROM_F32: bool>(
        &self,
        acc_ptr: *const i32,
        tile_ptr: *const f32,
        res: *const u32,
        q: *mut u32,
        f: &mut [[f32; NR]; MR],
    ) {
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        unsafe fn run_spec<
            const FROM_F32: bool,
            const SILU: bool,
            const HAS_RES: bool,
            const OUT_U8: bool,
        >(
            epi: &Epi<'_>,
            acc_ptr: *const i32,
            tile_ptr: *const f32,
            res: *const u32,
            q: *mut u32,
            f: &mut [[f32; NR]; MR],
        ) {
            let ge = super::fused_epi::GroupEpi::from_epi::<HAS_RES, OUT_U8>(epi);
            // SAFETY: pointer contract forwarded from caller.
            unsafe {
                super::fused_epi::apply_epi_256_raw::<SILU, HAS_RES, OUT_U8, 3, FROM_F32, false>(
                    acc_ptr,
                    tile_ptr,
                    &ge,
                    (res, q, f.as_mut_ptr() as *mut f32, NR),
                );
            }
        }
        // SAFETY: pointer contract forwarded.
        unsafe {
            super::fused_epi::dispatch_epi8!(
                self.silu, self.res.is_some(), matches!(self.out, Out::U8 { .. })
                => run_spec; pre = [FROM_F32]; (self, acc_ptr, tile_ptr, res, q, f)
            );
        }
    }
}
