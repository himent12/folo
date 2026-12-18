//! 16-wide AVX-512F (`__m512`) elementwise activations, transcendental kernels, arithmetic/math unary ops,
//! binary ops, comparisons, and fused bias+activation epilogues.
//!
//! All kernels use pure `avx512f` intrinsics (no `avx512dq`/`avx512bw`/`avx512vl` dependency) and are
//! runtime-dispatched when `avx512f` is detected and `FOLO_NO_AVX512` is unset. Every op executes the exact
//! same IEEE-754 operation sequence as its scalar and AVX2 twins, staying bit-identical across widths.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;
use std::sync::OnceLock;

use super::simd::define_exp_silu;
use super::simd_log_tanh::define_log_tanh;
use super::{hardswish_scalar, map1_with, map2_with, mask, max_num, min_num, sign};
use crate::Layout;
use crate::backend::{BinaryOp, UnaryOp};

/// Returns `true` when the CPU supports AVX-512F and `FOLO_NO_AVX512` is not set.
#[inline(always)]
pub(crate) fn has_avx512f() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f") && std::env::var_os("FOLO_NO_AVX512").is_none()
    })
}

// ---------------------------------------------------------------------------
// Shared AVX-512F 2x16-unrolled + 16-wide chunk loops (returning remaining tails)
// ---------------------------------------------------------------------------

macro_rules! avx512_step32_16 {
    ($n:expr, $dp:expr, |$off:ident| $vexpr:expr) => {{
        let (n, dp, mut i) = ($n, $dp, 0usize);
        // SAFETY: caller asserted every input/output slice has length `>= n`; `off + 16 <= n`.
        unsafe {
            while i + 32 <= n {
                let r0 = {
                    let $off = i;
                    $vexpr
                };
                let r1 = {
                    let $off = i + 16;
                    $vexpr
                };
                std::arch::x86_64::_mm512_storeu_ps(dp.add(i), r0);
                std::arch::x86_64::_mm512_storeu_ps(dp.add(i + 16), r1);
                i += 32;
            }
            if i + 16 <= n {
                let r0 = {
                    let $off = i;
                    $vexpr
                };
                std::arch::x86_64::_mm512_storeu_ps(dp.add(i), r0);
                i += 16;
            }
        }
        i
    }};
}
pub(super) use avx512_step32_16;

macro_rules! avx512_loop_1 {
    ($src:expr, $dst:expr, $vx:ident => $vexpr:expr) => {{
        let (src, dst) = ($src, $dst);
        let n = dst.len();
        assert_eq!(src.len(), n);
        let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
        let i = crate::cpu::elementwise::avx512_ops::avx512_step32_16!(n, dp, |off| {
            let $vx = std::arch::x86_64::_mm512_loadu_ps(sp.add(off));
            $vexpr
        });
        (&src[i..], &mut dst[i..])
    }};
}
pub(super) use avx512_loop_1;

macro_rules! avx512_loop_2 {
    ($a:expr, $b:expr, $dst:expr, $va:ident, $vb:ident => $vexpr:expr) => {{
        let (a, b, dst) = ($a, $b, $dst);
        let n = dst.len();
        assert!(a.len() == b.len() && a.len() == n);
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let i = crate::cpu::elementwise::avx512_ops::avx512_step32_16!(n, dp, |off| {
            let ($va, $vb) = (
                std::arch::x86_64::_mm512_loadu_ps(ap.add(off)),
                std::arch::x86_64::_mm512_loadu_ps(bp.add(off)),
            );
            $vexpr
        });
        (&a[i..], &b[i..], &mut dst[i..])
    }};
}
pub(super) use avx512_loop_2;

macro_rules! avx512_loop_inplace {
    ($dst:expr, $vd:ident => $vexpr:expr) => {{
        let dst = $dst;
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let i = crate::cpu::elementwise::avx512_ops::avx512_step32_16!(n, dp, |off| {
            let $vd = std::arch::x86_64::_mm512_loadu_ps(dp.add(off));
            $vexpr
        });
        &mut dst[i..]
    }};
}
pub(super) use avx512_loop_inplace;

macro_rules! avx512_loop_inplace_2 {
    ($dst:expr, $src:expr, $vd:ident, $vs:ident => $vexpr:expr) => {{
        let (dst, src) = ($dst, $src);
        let n = dst.len();
        assert_eq!(n, src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let i = crate::cpu::elementwise::avx512_ops::avx512_step32_16!(n, dp, |off| {
            let ($vd, $vs) = (
                std::arch::x86_64::_mm512_loadu_ps(dp.add(off)),
                std::arch::x86_64::_mm512_loadu_ps(sp.add(off)),
            );
            $vexpr
        });
        (&mut dst[i..], &src[i..])
    }};
}
pub(super) use avx512_loop_inplace_2;

macro_rules! avx512_pad_tail {
    ($src:expr, $dst:expr, $vx:ident => $vexpr:expr) => {
        if !$src.is_empty() {
            let mut pad = [0f32; 16];
            let n = $src.len();
            pad[..n].copy_from_slice($src);
            // SAFETY: 16-float stack pad; load completes before store.
            unsafe {
                let $vx = std::arch::x86_64::_mm512_loadu_ps(pad.as_ptr());
                std::arch::x86_64::_mm512_storeu_ps(pad.as_mut_ptr(), $vexpr);
            }
            $dst.copy_from_slice(&pad[..n]);
        }
    };
}
pub(super) use avx512_pad_tail;

// ---------------------------------------------------------------------------
// Pure AVX-512F op table for shared transcendental macros
// ---------------------------------------------------------------------------

macro_rules! avx512_v {
    (ty) => {
        std::arch::x86_64::__m512
    };
    (splat $x:expr) => {
        std::arch::x86_64::_mm512_set1_ps($x)
    };
    (isplat $x:expr) => {
        std::arch::x86_64::_mm512_set1_epi32($x)
    };
    (add $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_add_ps($a, $b)
    };
    (sub $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_sub_ps($a, $b)
    };
    (mul $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_mul_ps($a, $b)
    };
    (abs $a:expr) => {
        std::arch::x86_64::_mm512_castsi512_ps(std::arch::x86_64::_mm512_and_epi32(
            std::arch::x86_64::_mm512_castps_si512($a),
            std::arch::x86_64::_mm512_set1_epi32(0x7FFF_FFFF),
        ))
    };
    (sign $a:expr) => {
        std::arch::x86_64::_mm512_and_epi32(
            std::arch::x86_64::_mm512_castps_si512($a),
            std::arch::x86_64::_mm512_set1_epi32(i32::MIN),
        )
    };
    (or_sign $a:expr, $s:expr) => {
        std::arch::x86_64::_mm512_castsi512_ps(std::arch::x86_64::_mm512_or_epi32(
            std::arch::x86_64::_mm512_castps_si512($a),
            $s,
        ))
    };
    (max_b $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_max_ps($a, $b)
    };
    (min_b $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_min_ps($a, $b)
    };
    (ge $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_cmp_ps_mask::<{ std::arch::x86_64::_CMP_GE_OQ }>($a, $b)
    };
    (lt $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_cmp_ps_mask::<{ std::arch::x86_64::_CMP_LT_OQ }>($a, $b)
    };
    (eq $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_cmp_ps_mask::<{ std::arch::x86_64::_CMP_EQ_OQ }>($a, $b)
    };
    (is_nan $a:expr) => {
        std::arch::x86_64::_mm512_cmp_ps_mask::<{ std::arch::x86_64::_CMP_UNORD_Q }>($a, $a)
    };
    (select $m:expr, $t:expr, $f:expr) => {
        std::arch::x86_64::_mm512_mask_blend_ps($m, $f, $t)
    };
    (cast_i $a:expr) => {
        std::arch::x86_64::_mm512_castps_si512($a)
    };
    (cast_f $a:expr) => {
        std::arch::x86_64::_mm512_castsi512_ps($a)
    };
    (iadd $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_add_epi32($a, $b)
    };
    (isub $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_sub_epi32($a, $b)
    };
    (iand $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_and_epi32($a, $b)
    };
    (ishr $a:expr, $k:literal) => {
        std::arch::x86_64::_mm512_srai_epi32::<$k>($a)
    };
    (ishl $a:expr, $k:literal) => {
        std::arch::x86_64::_mm512_slli_epi32::<$k>($a)
    };
    (itof $a:expr) => {
        std::arch::x86_64::_mm512_cvtepi32_ps($a)
    };
    (mask_i $m:expr, $val:expr) => {
        std::arch::x86_64::_mm512_maskz_mov_epi32($m, std::arch::x86_64::_mm512_set1_epi32($val))
    };
}

define_exp_silu!(
    avx512_v, [#[target_feature(enable = "avx512f")] #[inline]],
    exp_clamped16, exp_neg_abs16, recip_1_plus16,
    exp16, sigmoid16, silu_op16, sigmoid_deriv16, silu_deriv16
);

define_log_tanh!(
    avx512_v, [#[target_feature(enable = "avx512f")] #[inline]],
    exp_clamped16, exp_neg_abs16, recip_1_plus16,
    ln16, tanh16, tanh_deriv16, softplus16, gelu16, gelu_deriv16
);

/// Fused conv/GEMM epilogue `x * sigmoid(x)` on 16 lanes (AVX-512F FMA), bit-identical to `silu_epilogue_scalar`.
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) fn silu16(x: __m512) -> __m512 {
    use super::simd::*;
    macro_rules! fm {
        ($a:expr, $b:expr, $c:expr) => {
            _mm512_fmadd_ps($a, $b, $c)
        };
    }
    macro_rules! fnm {
        ($a:expr, $b:expr, $c:expr) => {
            _mm512_fnmadd_ps($a, $b, $c)
        };
    }
    fma_silu_body!(avx512_v, fm, fnm, x)
}

// ---------------------------------------------------------------------------
// AVX-512F unary arithmetic/activation ops and fused bias+activation epilogues
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
#[inline]
fn max16_exact(a: __m512, b: __m512) -> __m512 {
    _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b), _mm512_max_ps(a, b), a)
}

#[target_feature(enable = "avx512f")]
#[inline]
fn min16_exact(a: __m512, b: __m512) -> __m512 {
    _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b), _mm512_min_ps(a, b), a)
}

#[target_feature(enable = "avx512f")]
#[inline]
fn hardswish16(v: __m512) -> __m512 {
    let c = _mm512_min_ps(
        _mm512_max_ps(_mm512_add_ps(v, _mm512_set1_ps(3.0)), _mm512_setzero_ps()),
        _mm512_set1_ps(6.0),
    );
    _mm512_mul_ps(_mm512_mul_ps(v, c), _mm512_set1_ps(1.0 / 6.0))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn round_away16(v: __m512) -> __m512 {
    let r = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm512_add_ps(
        avx512_v!(abs v),
        _mm512_set1_ps(f32::from_bits(0x3eff_ffff)),
    ));
    avx512_v!(or_sign r, avx512_v!(sign v))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn sign16(v: __m512) -> __m512 {
    let z = _mm512_setzero_ps();
    let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, z);
    let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, z);
    _mm512_mask_blend_ps(neg, _mm512_maskz_mov_ps(pos, _mm512_set1_ps(1.0)), _mm512_set1_ps(-1.0))
}

macro_rules! avx512_go1 {
    ($x:expr, $lx:expr; $v:ident => $ve:expr, $s:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = "avx512f")]
        unsafe fn slice(src: &[f32], dst: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = _mm512_set1_ps($p);)+)?
            let (xt, ot) = avx512_loop_1!(src, dst, $v => $ve);
            ot.iter_mut().zip(xt).for_each(|(o, &$s)| *o = $se);
        }
        // SAFETY: `has_avx512f()` checked by caller.
        Some(map1_with($x, $lx, |s, o| unsafe { slice(s, o $(, $($p),+)?) }, |$s| $se))
    }};
}

macro_rules! avx512_go_bias {
    ($v:expr, $bias:expr; $vx:ident => $ve:expr, $sx:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = "avx512f")]
        unsafe fn go(v: &mut [f32], bias: f32 $(, $($p: f32),+)?) {
            let b = _mm512_set1_ps(bias);
            $($(let $vp = _mm512_set1_ps($p);)+)?
            let tail = avx512_loop_inplace!(v, raw => { let $vx = _mm512_add_ps(raw, b); $ve });
            tail.iter_mut().for_each(|slot| { let $sx = *slot + bias; *slot = $se; });
        }
        // SAFETY: `has_avx512f()` checked by caller.
        unsafe { go($v, $bias $(, $($p),+)?) };
        true
    }};
}

/// Returns `true` when `l` is contiguous with `>= 16` elements or has a unit-stride innermost dimension `>= 16`.
#[inline]
fn has_wide_inner_run(l: &Layout) -> bool {
    l.numel() >= 16
        && (l.is_contiguous()
            || (l.dims().last().copied().unwrap_or(0) >= 16 && l.strides().last().copied().unwrap_or(0) == 1))
}

/// 16-wide AVX-512F unary arithmetic/activation dispatch (transcendentals dispatch via `simd.rs` / `simd_log_tanh.rs`).
pub(super) fn try_unary_avx512(op: UnaryOp, x: &[f32], lx: &Layout) -> Option<Vec<f32>> {
    if !has_avx512f() || !has_wide_inner_run(lx) {
        return None;
    }
    use UnaryOp::*;
    match op {
        Neg => {
            avx512_go1!(x, lx; v => _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(i32::MIN))), s => -s)
        }
        Abs => avx512_go1!(x, lx; v => avx512_v!(abs v), s => s.abs()),
        Sqrt | PowScalar(0.5) => avx512_go1!(x, lx; v => _mm512_sqrt_ps(v), s => s.sqrt()),
        Rsqrt => {
            avx512_go1!(x, lx; v => _mm512_div_ps(_mm512_set1_ps(1.0), _mm512_sqrt_ps(v)), s => 1.0 / s.sqrt())
        }
        Recip => avx512_go1!(x, lx; v => _mm512_div_ps(_mm512_set1_ps(1.0), v), s => 1.0 / s),
        Square | PowScalar(2.0) => avx512_go1!(x, lx; v => _mm512_mul_ps(v, v), s => s * s),
        Relu => avx512_go1!(x, lx; v => _mm512_max_ps(v, _mm512_setzero_ps()), s => max_num(s, 0.0)),
        LeakyRelu(a) => avx512_go1!(
            x, lx;
            v => _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, _mm512_setzero_ps()), _mm512_mul_ps(av, v), v),
            s => if s > 0.0 { s } else { a * s };
            a => av
        ),
        Hardswish => avx512_go1!(x, lx; v => hardswish16(v), s => hardswish_scalar(s)),
        Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => avx512_go1!(
            x, lx;
            v => _mm512_min_ps(_mm512_max_ps(v, vlo), vhi),
            s => min_num(max_num(s, lo), hi);
            lo => vlo, hi => vhi
        ),
        Clamp(lo, hi) => avx512_go1!(
            x, lx;
            v => min16_exact(max16_exact(v, vlo), vhi),
            s => min_num(max_num(s, lo), hi);
            lo => vlo, hi => vhi
        ),
        AddScalar(c) => avx512_go1!(x, lx; v => _mm512_add_ps(v, cv), s => s + c; c => cv),
        MulScalar(c) => avx512_go1!(x, lx; v => _mm512_mul_ps(v, cv), s => s * c; c => cv),
        RSubScalar(c) => avx512_go1!(x, lx; v => _mm512_sub_ps(cv, v), s => c - s; c => cv),
        RDivScalar(c) => avx512_go1!(x, lx; v => _mm512_div_ps(cv, v), s => c / s; c => cv),
        DivScalar(c) => avx512_go1!(x, lx; v => _mm512_div_ps(v, cv), s => s / c; c => cv),
        MaxScalar(c) if !c.is_nan() => {
            avx512_go1!(x, lx; v => _mm512_max_ps(v, cv), s => max_num(s, c); c => cv)
        }
        MaxScalar(c) => avx512_go1!(x, lx; v => max16_exact(v, cv), s => max_num(s, c); c => cv),
        MinScalar(c) if !c.is_nan() => {
            avx512_go1!(x, lx; v => _mm512_min_ps(v, cv), s => min_num(s, c); c => cv)
        }
        MinScalar(c) => avx512_go1!(x, lx; v => min16_exact(v, cv), s => min_num(s, c); c => cv),
        Floor => {
            avx512_go1!(x, lx; v => _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(v), s => s.floor())
        }
        Ceil => {
            avx512_go1!(x, lx; v => _mm512_roundscale_ps::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(v), s => s.ceil())
        }
        Round => avx512_go1!(x, lx; v => round_away16(v), s => s.round()),
        Sign => avx512_go1!(x, lx; v => sign16(v), s => sign(s)),
        _ => None,
    }
}

/// 16-wide AVX-512F fused `v[i] = op(v[i] + bias)` epilogue for linear/ReLU/LeakyReLU/Hardswish.
pub(super) fn try_bias_act_inplace_avx512(op: Option<UnaryOp>, bias: f32, v: &mut [f32]) -> bool {
    if !has_avx512f() || v.len() < 16 {
        return false;
    }
    match op {
        None => avx512_go_bias!(v, bias; x => x, s => s),
        Some(UnaryOp::Relu) => {
            avx512_go_bias!(v, bias; x => _mm512_max_ps(x, _mm512_setzero_ps()), s => max_num(s, 0.0))
        }
        Some(UnaryOp::LeakyRelu(a)) => avx512_go_bias!(
            v, bias;
            x => _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_setzero_ps()), _mm512_mul_ps(av, x), x),
            s => if s > 0.0 { s } else { a * s };
            a => av
        ),
        Some(UnaryOp::Hardswish) => avx512_go_bias!(v, bias; x => hardswish16(x), s => hardswish_scalar(s)),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// AVX-512F binary elementwise ops (`Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`, comparisons)
// ---------------------------------------------------------------------------

macro_rules! avx512_bin_loops {
    ($va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr) => {{
        #[target_feature(enable = "avx512f")]
        unsafe fn vv(a: &[f32], b: &[f32], out: &mut [f32]) {
            let (at, bt, ot) = avx512_loop_2!(a, b, out, $va, $vb => $vexpr);
            ot.iter_mut().zip(at).zip(bt).for_each(|((o, &$sa), &$sb)| *o = $sexpr);
        }
        #[target_feature(enable = "avx512f")]
        unsafe fn vs(a: &[f32], $sb: f32, out: &mut [f32]) {
            let $vb = _mm512_set1_ps($sb);
            let (at, ot) = avx512_loop_1!(a, out, $va => $vexpr);
            ot.iter_mut().zip(at).for_each(|(o, &$sa)| *o = $sexpr);
        }
        #[target_feature(enable = "avx512f")]
        unsafe fn sv($sa: f32, b: &[f32], out: &mut [f32]) {
            let $va = _mm512_set1_ps($sa);
            let (bt, ot) = avx512_loop_1!(b, out, $vb => $vexpr);
            ot.iter_mut().zip(bt).for_each(|(o, &$sb)| *o = $sexpr);
        }
        (vv, vs, sv)
    }};
}

/// 16-wide AVX-512F binary op dispatch (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`, `Eq`, `Ne`, `Gt`, `Ge`, `Lt`, `Le`).
pub(super) fn try_binary_avx512(
    op: BinaryOp,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
) -> Option<Vec<f32>> {
    if !has_avx512f()
        || la.numel() < 16
        || (!la.is_contiguous() && la.dims().last().copied().unwrap_or(0) < 16)
        || (!lb.is_contiguous() && lb.dims().last().copied().unwrap_or(0) < 16)
    {
        return None;
    }
    macro_rules! go2 {
        ($va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr) => {{
            let (vv, vs, sv) = avx512_bin_loops!($va, $vb => $vexpr; $sa, $sb => $sexpr);
            // SAFETY: `has_avx512f()` checked above.
            Some(map2_with(
                a, la, b, lb,
                |x, y, o| unsafe { vv(x, y, o) },
                |x, y, o| unsafe { vs(x, y, o) },
                |x, y, o| unsafe { sv(x, y, o) },
                |$sa, $sb| $sexpr,
            ))
        }};
    }
    macro_rules! cmp {
        ($pred:ident, $op:tt) => {
            go2!(
                vx, vy => _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<$pred>(vx, vy), _mm512_set1_ps(1.0));
                sx, sy => mask(sx $op sy)
            )
        };
    }
    use BinaryOp::*;
    match op {
        Add => go2!(vx, vy => _mm512_add_ps(vx, vy); sx, sy => sx + sy),
        Sub => go2!(vx, vy => _mm512_sub_ps(vx, vy); sx, sy => sx - sy),
        Mul => go2!(vx, vy => _mm512_mul_ps(vx, vy); sx, sy => sx * sy),
        Div => go2!(vx, vy => _mm512_div_ps(vx, vy); sx, sy => sx / sy),
        Maximum => go2!(vx, vy => max16_exact(vx, vy); sx, sy => max_num(sx, sy)),
        Minimum => go2!(vx, vy => min16_exact(vx, vy); sx, sy => min_num(sx, sy)),
        Eq => cmp!(_CMP_EQ_OQ, ==),
        Ne => cmp!(_CMP_NEQ_UQ, !=),
        Gt => cmp!(_CMP_GT_OQ, >),
        Ge => cmp!(_CMP_GE_OQ, >=),
        Lt => cmp!(_CMP_LT_OQ, <),
        Le => cmp!(_CMP_LE_OQ, <=),
        Pow | Atan2 => None,
    }
}
