//! AVX2 vectorised transcendental kernels, shared AVX2 chunk-loop macros, and bit-exact scalar twins.

pub(super) const LOG2E: f32 = std::f32::consts::LOG2_E;
pub(super) const LN2_HI: f32 = 0.693_359_4;
pub(super) const LN2_LO: f32 = -2.121_944_4e-4;
pub(super) const EXP5_C5: f32 = 8.290_312e-3;
pub(super) const EXP5_C4: f32 = 4.189_795_3e-2;
pub(super) const EXP5_C3: f32 = 1.666_763_6e-1;
pub(super) const EXP5_C2: f32 = 4.999_915e-1;
pub(super) const EXP5_C1: f32 = 9.999_997e-1;
pub(super) const EXP_MAGIC_0: f32 = 12_582_912.0;
pub(super) const EXP_MAGIC_0_BITS: i32 = 0x4B40_0000;
pub(super) const RECIP_MAGIC: u32 = 0x7EF3_11C3;

/// Bound on the relative error of the vectorised SiLU (`|y - silu(x)| <= SILU_MAX_REL_ERR * |silu(x)|`, plus
/// the subnormal spacing once `silu(x)` underflows), checked by `silu_avx2_error_bound`: about 4 ulp.
pub const SILU_MAX_REL_ERR: f64 = 5e-7;

/// `max(a, b)` with x86 `vmaxps` NaN semantics (`b` when either is NaN), for bit-exact scalar == SIMD.
#[inline(always)]
pub(super) fn maxps(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `min(a, b)` with x86 `vminps` NaN semantics (`b` when either is NaN), for bit-exact scalar == SIMD.
#[inline(always)]
pub(super) fn minps(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

// Both x86 backends use identical unrolling, length assertions, and tail handling.
// Select the intrinsics at expansion time. Callers retain their target-feature guards.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_loop {
    (avx2, $mode:ident; $($args:tt)*) => {
        $crate::cpu::elementwise::simd::x86_loop!(@$mode 8, 16, _mm256_loadu_ps, _mm256_storeu_ps; $($args)*)
    };
    (avx512, $mode:ident; $($args:tt)*) => {
        $crate::cpu::elementwise::simd::x86_loop!(@$mode 16, 32, _mm512_loadu_ps, _mm512_storeu_ps; $($args)*)
    };
    (@step $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $n:expr, $dp:expr, |$off:ident| $vexpr:expr) => {{
        let (n, dp, mut i) = ($n, $dp, 0usize);
        // SAFETY: caller asserted every input/output slice has length `>= n`; `off + $lanes <= n`.
        unsafe {
            while i + $pair <= n {
                let $off = i;
                let r0 = $vexpr;
                let $off = i + $lanes;
                let r1 = $vexpr;
                std::arch::x86_64::$store(dp.add(i), r0);
                std::arch::x86_64::$store(dp.add(i + $lanes), r1);
                i += $pair;
            }
            if i + $lanes <= n {
                let $off = i;
                std::arch::x86_64::$store(dp.add(i), $vexpr);
                i += $lanes;
            }
        }
        i
    }};
    (@unary $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $src:expr, $dst:expr, $vx:ident => $vexpr:expr) => {{
        let (src, dst) = ($src, $dst);
        let n = dst.len();
        assert_eq!(src.len(), n);
        let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
        let i = $crate::cpu::elementwise::simd::x86_loop!(@step $lanes, $pair, $load, $store; n, dp, |off| {
            let $vx = std::arch::x86_64::$load(sp.add(off));
            $vexpr
        });
        (&src[i..], &mut dst[i..])
    }};
    (@binary $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $a:expr, $b:expr, $dst:expr, $va:ident, $vb:ident => $vexpr:expr) => {{
        let (a, b, dst) = ($a, $b, $dst);
        let n = dst.len();
        assert!(a.len() == b.len() && a.len() == n);
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let i = $crate::cpu::elementwise::simd::x86_loop!(@step $lanes, $pair, $load, $store; n, dp, |off| {
            let ($va, $vb) = (
                std::arch::x86_64::$load(ap.add(off)),
                std::arch::x86_64::$load(bp.add(off)),
            );
            $vexpr
        });
        (&a[i..], &b[i..], &mut dst[i..])
    }};
    (@inplace $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $dst:expr, $vd:ident => $vexpr:expr) => {{
        let dst = $dst;
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let i = $crate::cpu::elementwise::simd::x86_loop!(@step $lanes, $pair, $load, $store; n, dp, |off| {
            let $vd = std::arch::x86_64::$load(dp.add(off));
            $vexpr
        });
        &mut dst[i..]
    }};
    (@inplace_binary $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $dst:expr, $src:expr, $vd:ident, $vs:ident => $vexpr:expr) => {{
        let (dst, src) = ($dst, $src);
        let n = dst.len();
        assert_eq!(n, src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let i = $crate::cpu::elementwise::simd::x86_loop!(@step $lanes, $pair, $load, $store; n, dp, |off| {
            let ($vd, $vs) = (
                std::arch::x86_64::$load(dp.add(off)),
                std::arch::x86_64::$load(sp.add(off)),
            );
            $vexpr
        });
        (&mut dst[i..], &src[i..])
    }};
    (@bin_loops $isa:ident, $feat:literal, $set1:ident; $va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr $(; params $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = $feat)]
        unsafe fn vv(a: &[f32], b: &[f32], out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = std::arch::x86_64::$set1($p);)+)?
            let (at, bt, ot) = $crate::cpu::elementwise::simd::x86_loop!($isa, binary; a, b, out, $va, $vb => $vexpr);
            ot.iter_mut().zip(at).zip(bt).for_each(|((o, &$sa), &$sb)| *o = $sexpr);
        }
        #[target_feature(enable = $feat)]
        unsafe fn vs(a: &[f32], $sb: f32, out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = std::arch::x86_64::$set1($p);)+)?
            let $vb = std::arch::x86_64::$set1($sb);
            let (at, ot) = $crate::cpu::elementwise::simd::x86_loop!($isa, unary; a, out, $va => $vexpr);
            ot.iter_mut().zip(at).for_each(|(o, &$sa)| *o = $sexpr);
        }
        #[target_feature(enable = $feat)]
        unsafe fn sv($sa: f32, b: &[f32], out: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = std::arch::x86_64::$set1($p);)+)?
            let $va = std::arch::x86_64::$set1($sa);
            let (bt, ot) = $crate::cpu::elementwise::simd::x86_loop!($isa, unary; b, out, $vb => $vexpr);
            ot.iter_mut().zip(bt).for_each(|(o, &$sb)| *o = $sexpr);
        }
        (vv, vs, sv)
    }};
    (@go1 $isa:ident, $feat:literal, $set1:ident; $x:expr, $lx:expr; $v:ident => $ve:expr, $s:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = $feat)]
        unsafe fn slice(src: &[f32], dst: &mut [f32] $(, $($p: f32),+)?) {
            $($(let $vp = std::arch::x86_64::$set1($p);)+)?
            let (xt, ot) = $crate::cpu::elementwise::simd::x86_loop!($isa, unary; src, dst, $v => $ve);
            ot.iter_mut().zip(xt).for_each(|(o, &$s)| *o = $se);
        }
        // SAFETY: required x86 target feature checked by caller.
        Some($crate::cpu::elementwise::map1_with($x, $lx, |s, o| unsafe { slice(s, o $(, $($p),+)?) }, |$s| $se))
    }};
    (@go_bias $isa:ident, $feat:literal, $set1:ident, $add:ident; $v:expr, $bias:expr; $vx:ident => $ve:expr, $sx:ident => $se:expr $(; $($p:ident => $vp:ident),+)?) => {{
        #[target_feature(enable = $feat)]
        unsafe fn go(v: &mut [f32], bias: f32 $(, $($p: f32),+)?) {
            let b = std::arch::x86_64::$set1(bias);
            $($(let $vp = std::arch::x86_64::$set1($p);)+)?
            let tail = $crate::cpu::elementwise::simd::x86_loop!($isa, inplace; v, raw => { let $vx = std::arch::x86_64::$add(raw, b); $ve });
            tail.iter_mut().for_each(|slot| { let $sx = *slot + bias; *slot = $se; });
        }
        // SAFETY: required x86 target feature checked by caller.
        unsafe { go($v, $bias $(, $($p),+)?) };
        true
    }};
    (@try_binary $isa:ident, $feat:literal, $set1:ident, $add:ident, $sub:ident, $mul:ident, $div:ident, $max_ex:ident, $min_ex:ident, $cmp1:ident; $op:expr, $a:expr, $la:expr, $b:expr, $lb:expr) => {{
        macro_rules! go2 {
            ($va:ident, $vb:ident => $vexpr:expr; $sa:ident, $sb:ident => $sexpr:expr) => {{
                let (vv, vs, sv) = $crate::cpu::elementwise::simd::x86_loop!(
                    @bin_loops $isa, $feat, $set1; $va, $vb => $vexpr; $sa, $sb => $sexpr
                );
                // SAFETY: required x86 target feature checked by caller.
                Some($crate::cpu::elementwise::map2_with(
                    $a, $la, $b, $lb,
                    |x, y, o| unsafe { vv(x, y, o) },
                    |x, y, o| unsafe { vs(x, y, o) },
                    |x, y, o| unsafe { sv(x, y, o) },
                    |$sa, $sb| $sexpr,
                ))
            }};
        }
        macro_rules! cmp {
            ($pred:ident, $cop:tt) => {
                go2!(vx, vy => $cmp1!(vx, vy, $pred); sx, sy => $crate::cpu::elementwise::mask(sx $cop sy))
            };
        }
        use $crate::backend::BinaryOp::*;
        match $op {
            Add => go2!(vx, vy => std::arch::x86_64::$add(vx, vy); sx, sy => sx + sy),
            Sub => go2!(vx, vy => std::arch::x86_64::$sub(vx, vy); sx, sy => sx - sy),
            Mul => go2!(vx, vy => std::arch::x86_64::$mul(vx, vy); sx, sy => sx * sy),
            Div => go2!(vx, vy => std::arch::x86_64::$div(vx, vy); sx, sy => sx / sy),
            Maximum => go2!(vx, vy => $max_ex(vx, vy); sx, sy => $crate::cpu::elementwise::max_num(sx, sy)),
            Minimum => go2!(vx, vy => $min_ex(vx, vy); sx, sy => $crate::cpu::elementwise::min_num(sx, sy)),
            Eq => cmp!(_CMP_EQ_OQ, ==),
            Ne => cmp!(_CMP_NEQ_UQ, !=),
            Gt => cmp!(_CMP_GT_OQ, >),
            Ge => cmp!(_CMP_GE_OQ, >=),
            Lt => cmp!(_CMP_LT_OQ, <),
            Le => cmp!(_CMP_LE_OQ, <=),
            Pow | Atan2 => None,
        }
    }};
    (@tail $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $src:expr, $dst:expr, $vx:ident => $vexpr:expr) => {
        if !$src.is_empty() {
            let mut pad = [0f32; $lanes];
            let n = $src.len();
            pad[..n].copy_from_slice($src);
            // SAFETY: The pad holds exactly one vector. The load completes before the store.
            unsafe {
                let $vx = std::arch::x86_64::$load(pad.as_ptr());
                std::arch::x86_64::$store(pad.as_mut_ptr(), $vexpr);
            }
            $dst.copy_from_slice(&pad[..n]);
        }
    };
    (@tail2 $lanes:literal, $pair:literal, $load:ident, $store:ident;
        $a:expr, $b:expr, $dst:expr, $va:ident, $vb:ident => $vexpr:expr) => {
        if !$a.is_empty() {
            let (mut pa, mut pb) = ([0f32; $lanes], [0f32; $lanes]);
            let n = $a.len();
            pa[..n].copy_from_slice($a);
            pb[..n].copy_from_slice($b);
            // SAFETY: Stack pads hold one vector each; loads complete before store.
            unsafe {
                let ($va, $vb) = (std::arch::x86_64::$load(pa.as_ptr()), std::arch::x86_64::$load(pb.as_ptr()));
                std::arch::x86_64::$store(pa.as_mut_ptr(), $vexpr);
            }
            $dst.copy_from_slice(&pa[..n]);
        }
    };
}
#[cfg(target_arch = "x86_64")]
pub(super) use x86_loop;

// ---------------------------------------------------------------------------
// Backend op abstractions shared by scalar, AVX2, and Wasm SIMD128 formulas
// ---------------------------------------------------------------------------

macro_rules! scalar_v {
    (ty) => {
        f32
    };
    (splat $x:expr) => {
        $x
    };
    (isplat $x:expr) => {
        $x
    };
    (add $a:expr, $b:expr) => {
        ($a) + ($b)
    };
    (sub $a:expr, $b:expr) => {
        ($a) - ($b)
    };
    (mul $a:expr, $b:expr) => {
        ($a) * ($b)
    };
    (div $a:expr, $b:expr) => {
        ($a) / ($b)
    };
    (abs $a:expr) => {
        f32::from_bits(($a).to_bits() & 0x7FFF_FFFF)
    };
    (neg_abs $a:expr) => {
        f32::from_bits(($a).to_bits() | 0x8000_0000)
    };
    (select_sign $pos:expr, $neg:expr, $x:expr) => {
        if ($x).is_sign_negative() { $neg } else { $pos }
    };
    (sign $a:expr) => {
        ($a).to_bits() & 0x8000_0000
    };
    (or_sign $a:expr, $s:expr) => {
        f32::from_bits(($a).to_bits() | ($s))
    };
    (max_b $a:expr, $b:expr) => {
        crate::cpu::elementwise::simd::maxps($a, $b)
    };
    (min_b $a:expr, $b:expr) => {
        crate::cpu::elementwise::simd::minps($a, $b)
    };
    (ge $a:expr, $b:expr) => {
        ($a) >= ($b)
    };
    (lt $a:expr, $b:expr) => {
        ($a) < ($b)
    };
    (eq $a:expr, $b:expr) => {
        ($a) == ($b)
    };
    (is_nan $a:expr) => {
        ($a).is_nan()
    };
    (select $m:expr, $t:expr, $f:expr) => {
        if $m { $t } else { $f }
    };
    (cast_i $a:expr) => {
        ($a).to_bits() as i32
    };
    (cast_f $a:expr) => {
        f32::from_bits(($a) as u32)
    };
    (iadd $a:expr, $b:expr) => {
        ($a).wrapping_add($b)
    };
    (isub $a:expr, $b:expr) => {
        ($a).wrapping_sub($b)
    };
    (iand $a:expr, $b:expr) => {
        ($a) & ($b)
    };
    (ishr $a:expr, $k:literal) => {
        ($a) >> $k
    };
    (ishl $a:expr, $k:literal) => {
        ($a) << $k
    };
    (itof $a:expr) => {
        ($a) as f32
    };
    (mask_i $m:expr, $val:expr) => {
        if $m { $val } else { 0i32 }
    };
}
pub(super) use scalar_v;

#[cfg(target_arch = "x86_64")]
macro_rules! avx2_v {
    (div $a:expr, $b:expr) => (std::arch::x86_64::_mm256_div_ps($a, $b));
    (neg_abs $a:expr) => (std::arch::x86_64::_mm256_or_ps($a, std::arch::x86_64::_mm256_set1_ps(-0.0)));
    (select_sign $pos:expr, $neg:expr, $x:expr) => (std::arch::x86_64::_mm256_blendv_ps($pos, $neg, $x));
    (sign $a:expr) => (std::arch::x86_64::_mm256_and_ps(std::arch::x86_64::_mm256_set1_ps(-0.0), $a));
    (or_sign $a:expr, $s:expr) => (std::arch::x86_64::_mm256_or_ps($a, $s));
    (max_b $a:expr, $b:expr) => (std::arch::x86_64::_mm256_max_ps($a, $b));
    (min_b $a:expr, $b:expr) => (std::arch::x86_64::_mm256_min_ps($a, $b));
    (eq $a:expr, $b:expr) => (std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_EQ_OQ }>($a, $b));
    (is_nan $a:expr) => (std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_UNORD_Q }>($a, $a));
    (cast_i $a:expr) => (std::arch::x86_64::_mm256_castps_si256($a));
    (cast_f $a:expr) => (std::arch::x86_64::_mm256_castsi256_ps($a));
    (iand $a:expr, $b:expr) => (std::arch::x86_64::_mm256_and_si256($a, $b));
    (ishr $a:expr, $k:literal) => (std::arch::x86_64::_mm256_srai_epi32::<$k>($a));
    (ishl $a:expr, $k:literal) => (std::arch::x86_64::_mm256_slli_epi32::<$k>($a));
    (itof $a:expr) => (std::arch::x86_64::_mm256_cvtepi32_ps($a));
    (mask_i $m:expr, $val:expr) => (std::arch::x86_64::_mm256_and_si256(std::arch::x86_64::_mm256_castps_si256($m), std::arch::x86_64::_mm256_set1_epi32($val)));
    ($($t:tt)*) => ($crate::cpu::simd_avx2!($($t)*));
}
#[cfg(target_arch = "x86_64")]
pub(super) use avx2_v;

/// Generate non-FMA `exp`, `sigmoid`, `silu`, and their derivative primitives for any backend op macro.
macro_rules! define_exp_silu {
    (
        $v:ident, [$(#[$meta:meta])*],
        $exp_clamped:ident, $exp_neg_abs:ident, $recip_1_plus:ident,
        $exp:ident, $sigmoid:ident, $silu:ident, $sigmoid_deriv:ident, $silu_deriv:ident
    ) => {
        $(#[$meta])*
        pub(super) fn $exp_clamped(xc: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd::*;
            let (one, magic0) = ($v!(splat 1.0), $v!(splat EXP_MAGIC_0));
            let z = $v!(add $v!(mul xc, $v!(splat LOG2E)), magic0);
            let n = $v!(sub z, magic0);
            let r = $v!(sub $v!(sub xc, $v!(mul n, $v!(splat LN2_HI))), $v!(mul n, $v!(splat LN2_LO)));
            let mut p = $v!(splat EXP5_C5);
            p = $v!(add $v!(mul p, r), $v!(splat EXP5_C4));
            p = $v!(add $v!(mul p, r), $v!(splat EXP5_C3));
            p = $v!(add $v!(mul p, r), $v!(splat EXP5_C2));
            p = $v!(add $v!(mul p, r), $v!(splat EXP5_C1));
            let y = $v!(add $v!(mul p, r), one);
            let ni = $v!(isub $v!(cast_i z), $v!(isplat EXP_MAGIC_0_BITS));
            let n1 = $v!(ishr ni, 1);
            let n2 = $v!(isub ni, n1);
            let bias127 = $v!(isplat 127);
            let s1 = $v!(cast_f $v!(ishl $v!(iadd n1, bias127), 23));
            let s2 = $v!(cast_f $v!(ishl $v!(iadd n2, bias127), 23));
            $v!(mul $v!(mul y, s1), s2)
        }

        $(#[$meta])*
        pub(super) fn $exp_neg_abs(x: $v!(ty)) -> $v!(ty) {
            $exp_clamped($v!(max_b $v!(sub $v!(splat 0.0), $v!(abs x)), $v!(splat -104.0)))
        }

        $(#[$meta])*
        pub(super) fn $recip_1_plus(e: $v!(ty)) -> $v!(ty) {
            use crate::cpu::elementwise::simd::RECIP_MAGIC;
            let one = $v!(splat 1.0);
            let d = $v!(add one, e);
            let r0 = $v!(cast_f $v!(isub $v!(isplat RECIP_MAGIC as i32), $v!(cast_i d)));
            let e0 = $v!(sub one, $v!(mul d, r0));
            let u = $v!(add r0, $v!(mul r0, e0));
            let e2 = $v!(mul e0, e0);
            $v!(add u, $v!(mul u, $v!(add e2, $v!(mul e2, e2))))
        }

        $(#[$meta])*
        pub(crate) fn $exp(x: $v!(ty)) -> $v!(ty) {
            let v = $exp_clamped($v!(min_b $v!(max_b x, $v!(splat -104.0)), $v!(splat 89.0)));
            $v!(select $v!(is_nan x), x, v)
        }

        $(#[$meta])*
        pub(crate) fn $sigmoid(x: $v!(ty)) -> $v!(ty) {
            let e = $exp_neg_abs(x);
            let rec = $recip_1_plus(e);
            let sig = $v!(select $v!(ge x, $v!(splat 0.0)), rec, $v!(mul e, rec));
            $v!(select $v!(is_nan x), x, sig)
        }

        $(#[$meta])*
        pub(crate) fn $silu(x: $v!(ty)) -> $v!(ty) {
            let e = $exp_neg_abs(x);
            let rec = $recip_1_plus(e);
            let sig = $v!(select $v!(ge x, $v!(splat 0.0)), rec, $v!(mul e, rec));
            $v!(mul x, sig)
        }

        $(#[$meta])*
        pub(crate) fn $sigmoid_deriv(x: $v!(ty)) -> $v!(ty) {
            let e = $exp_neg_abs(x);
            let rec = $recip_1_plus(e);
            $v!(select $v!(is_nan x), x, $v!(mul $v!(mul e, rec), rec))
        }

        $(#[$meta])*
        pub(crate) fn $silu_deriv(x: $v!(ty)) -> $v!(ty) {
            let e = $exp_neg_abs(x);
            let rec = $recip_1_plus(e);
            let er = $v!(mul e, rec);
            let sig = $v!(select $v!(ge x, $v!(splat 0.0)), rec, er);
            $v!(add sig, $v!(mul x, $v!(mul er, rec)))
        }
    };
}
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) use define_exp_silu;

define_exp_silu!(
    scalar_v, [#[inline(always)]],
    exp_clamped_scalar, exp_neg_abs_scalar, recip_1_plus_scalar,
    exp_scalar, sigmoid_scalar, silu_scalar, sigmoid_deriv_scalar, silu_deriv_scalar
);

#[inline(always)]
pub(crate) fn silu_bwd_scalar(x: f32, g: f32) -> f32 {
    g * silu_deriv_scalar(x)
}

#[cfg(target_arch = "x86_64")]
define_exp_silu!(
    avx2_v, [#[target_feature(enable = "avx2")] #[inline]],
    exp_clamped8, exp_neg_abs8, recip_1_plus8,
    exp8, sigmoid8, silu_op8, sigmoid_deriv8, silu_deriv8
);

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! fma_silu_body {
    ($v:ident, $fmadd:ident, $fnmadd:ident, $x:ident) => {{
        // z rounds t*log2(e) to an integer n in [-150, 0] at unit spacing. Offset the
        // rounding constant by an even integer so ties still round to the same n. Its
        // low nine bits now hold n + 190, the biased exponent of 2^(n + 63).
        let (one, magic0) = ($v!(splat 1.0), $v!(splat EXP_MAGIC_0 + 190.0));
        let t = $v!(max_b $v!(neg_abs $x), $v!(splat -104.0));
        let z = $fmadd!(t, $v!(splat LOG2E), magic0);
        let n = $v!(sub z, magic0);
        let r = $fnmadd!(n, $v!(splat LN2_LO), $fnmadd!(n, $v!(splat LN2_HI), t));
        let mut y = $fmadd!($v!(splat EXP5_C5), r, $v!(splat EXP5_C4));
        y = $fmadd!(y, r, $v!(splat EXP5_C3));
        y = $fmadd!(y, r, $v!(splat EXP5_C2));
        y = $fmadd!(y, r, $v!(splat EXP5_C1));
        y = $fmadd!(y, r, one);
        // Both powers of two and y * 2^(n + 63) are normal. As in the split
        // exponent construction, only the final scaling can round into the subnormal range.
        let scale = $v!(cast_f $v!(ishl $v!(cast_i z), 23));
        let e = $v!(mul $v!(mul y, scale), $v!(splat f32::from_bits(64 << 23)));
        let d = $v!(add one, e);
        $v!(div $v!(select_sign $x, $v!(mul $x, e), $x), d)
    }};
}
#[cfg(target_arch = "x86_64")]
pub(super) use fma_silu_body;

/// Fused conv/GEMM epilogue scalar twin: delegates to [`silu_scalar`] on Wasm SIMD128, matches FMA [`silu8`] elsewhere.
#[inline]
pub(crate) fn silu_epilogue_scalar(x: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        silu_scalar(x)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        macro_rules! fm {
            ($a:expr, $b:expr, $c:expr) => {
                ($a).mul_add($b, $c)
            };
        }
        macro_rules! fnm {
            ($a:expr, $b:expr, $c:expr) => {
                (-($a)).mul_add($b, $c)
            };
        }
        fma_silu_body!(scalar_v, fm, fnm, x)
    }
}

/// Fused conv/GEMM epilogue `x * sigmoid(x)` on eight lanes (AVX2 + FMA), bitwise identical to [`silu_epilogue_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    macro_rules! fm {
        ($a:expr, $b:expr, $c:expr) => {
            std::arch::x86_64::_mm256_fmadd_ps($a, $b, $c)
        };
    }
    macro_rules! fnm {
        ($a:expr, $b:expr, $c:expr) => {
            std::arch::x86_64::_mm256_fnmadd_ps($a, $b, $c)
        };
    }
    fma_silu_body!(avx2_v, fm, fnm, x)
}

/// Paired fused conv/GEMM epilogue `x * sigmoid(x)` on two independent 8-lane AVX2 + FMA vectors (16 floats),
/// sharing constant broadcasts and overlapping Horner FMAs with hardware `vdivps`; bitwise identical to
/// `[silu8(x[0]), silu8(x[1])]` and [`silu_epilogue_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) fn silu8_x2([x0, x1]: [std::arch::x86_64::__m256; 2]) -> [std::arch::x86_64::__m256; 2] {
    use std::arch::x86_64::*;
    let (one, magic0, sign, lo) = (
        _mm256_set1_ps(1.0),
        _mm256_set1_ps(EXP_MAGIC_0 + 190.0),
        _mm256_set1_ps(-0.0),
        _mm256_set1_ps(-104.0),
    );
    let (t0, t1) = (_mm256_max_ps(_mm256_or_ps(x0, sign), lo), _mm256_max_ps(_mm256_or_ps(x1, sign), lo));
    let log2e = _mm256_set1_ps(LOG2E);
    let (z0, z1) = (_mm256_fmadd_ps(t0, log2e, magic0), _mm256_fmadd_ps(t1, log2e, magic0));
    let (n0, n1) = (_mm256_sub_ps(z0, magic0), _mm256_sub_ps(z1, magic0));
    let (ln2_hi, ln2_lo) = (_mm256_set1_ps(LN2_HI), _mm256_set1_ps(LN2_LO));
    let (r0, r1) = (
        _mm256_fnmadd_ps(n0, ln2_lo, _mm256_fnmadd_ps(n0, ln2_hi, t0)),
        _mm256_fnmadd_ps(n1, ln2_lo, _mm256_fnmadd_ps(n1, ln2_hi, t1)),
    );
    let (c5, c4) = (_mm256_set1_ps(EXP5_C5), _mm256_set1_ps(EXP5_C4));
    let (mut y0, mut y1) = (_mm256_fmadd_ps(c5, r0, c4), _mm256_fmadd_ps(c5, r1, c4));
    let c3 = _mm256_set1_ps(EXP5_C3);
    (y0, y1) = (_mm256_fmadd_ps(y0, r0, c3), _mm256_fmadd_ps(y1, r1, c3));
    let c2 = _mm256_set1_ps(EXP5_C2);
    (y0, y1) = (_mm256_fmadd_ps(y0, r0, c2), _mm256_fmadd_ps(y1, r1, c2));
    let c1 = _mm256_set1_ps(EXP5_C1);
    (y0, y1) = (_mm256_fmadd_ps(y0, r0, c1), _mm256_fmadd_ps(y1, r1, c1));
    (y0, y1) = (_mm256_fmadd_ps(y0, r0, one), _mm256_fmadd_ps(y1, r1, one));
    let s63 = _mm256_set1_ps(f32::from_bits(64 << 23));
    let (e0, e1) = (
        _mm256_mul_ps(
            _mm256_mul_ps(y0, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(z0)))),
            s63,
        ),
        _mm256_mul_ps(
            _mm256_mul_ps(y1, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(z1)))),
            s63,
        ),
    );
    let (d0, d1) = (_mm256_add_ps(one, e0), _mm256_add_ps(one, e1));
    let (num0, num1) =
        (_mm256_blendv_ps(x0, _mm256_mul_ps(x0, e0), x0), _mm256_blendv_ps(x1, _mm256_mul_ps(x1, e1), x1));
    [_mm256_div_ps(num0, d0), _mm256_div_ps(num1, d1)]
}

macro_rules! dispatch_x86_wasm {
    (len: $len:expr, avx512: $p512:expr => $f512:expr, avx2: ($det:ident, $feat:literal) => $f256:expr, wasm: $w:expr, scalar: $s:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if $len >= 16 && crate::cpu::elementwise::avx512_ops::has_avx512f() {
            return $f512;
        }
        #[cfg(target_arch = "x86_64")]
        if $det() {
            return $f256;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return $w;
        }
        #[allow(unreachable_code)]
        {
            $s
        }
    }};
}
pub(super) use dispatch_x86_wasm;

macro_rules! define_unary_slice {
    (@run $isa:ident, $feat:literal, $x:expr, $out:expr, $v:ident => $ve:expr) => {{
        #[target_feature(enable = $feat)]
        fn run(x: &[f32], out: &mut [f32]) {
            let (xt, ot) = crate::cpu::elementwise::simd::x86_loop!($isa, unary; x, out, $v => $ve);
            crate::cpu::elementwise::simd::x86_loop!($isa, tail; xt, ot, $v => $ve);
        }
        unsafe { run($x, $out) }
    }};
    ($pub_fn:ident, $vec16:ident, $vec8:ident, $scalar:ident) => {
        pub(crate) fn $pub_fn(x: &[f32], out: &mut [f32]) {
            debug_assert_eq!(x.len(), out.len());
            #[cfg(target_arch = "x86_64")]
            use crate::cpu::elementwise::simd::has_avx2;
            crate::cpu::elementwise::simd::dispatch_x86_wasm!(
                len: x.len(),
                avx512: () => crate::cpu::elementwise::simd::define_unary_slice!(@run avx512, "avx512f", x, out, v => crate::cpu::elementwise::avx512_ops::$vec16(v)),
                avx2: (has_avx2, "avx2") => crate::cpu::elementwise::simd::define_unary_slice!(@run avx2, "avx2", x, out, v => $vec8(v)),
                wasm: super::wasm_simd::$pub_fn(x, out),
                scalar: out.iter_mut().zip(x).for_each(|(o, &v)| *o = $scalar(v))
            );
        }
    };
}
pub(super) use define_unary_slice;

macro_rules! define_bwd_slice {
    (@run_vv $isa:ident, $feat:literal, $tail:tt, $x:expr, $g:expr, $out:expr, |$vx:ident, $vg:ident| $ve:expr, |$sx:ident, $sg:ident| $se:expr) => {{
        #[target_feature(enable = $feat)]
        fn run(x: &[f32], g: &[f32], out: &mut [f32]) {
            let (xt, gt, ot) = crate::cpu::elementwise::simd::x86_loop!($isa, binary; x, g, out, $vx, $vg => $ve);
            crate::cpu::elementwise::simd::define_bwd_slice!(@tail_vv $tail, $isa, xt, gt, ot, |$vx, $vg| $ve, |$sx, $sg| $se);
        }
        unsafe { run($x, $g, $out) }
    }};
    (@run_bc $isa:ident, $feat:literal, $set1:ident, $tail:tt, $x:expr, $sg:ident, $out:expr, |$vx:ident, $vg:ident| $ve:expr, $sx:ident => $se:expr) => {{
        #[target_feature(enable = $feat)]
        fn run(x: &[f32], $sg: f32, out: &mut [f32]) {
            let $vg = std::arch::x86_64::$set1($sg);
            let (xt, ot) = crate::cpu::elementwise::simd::x86_loop!($isa, unary; x, out, $vx => $ve);
            crate::cpu::elementwise::simd::define_bwd_slice!(@tail_bc $tail, $isa, xt, ot, $vx, $vg, $ve, $sx, $se);
        }
        unsafe { run($x, $sg, $out) }
    }};
    (@raw $pub_fn:ident, $pub_bc_fn:ident, |$vx16:ident, $vg16:ident| $vexpr16:expr, |$vx:ident, $vg:ident| $vexpr:expr, |$sx:ident, $sg:ident| $sexpr:expr, $tail:tt) => {
        pub(crate) fn $pub_fn(x: &[f32], g: &[f32], out: &mut [f32]) {
            debug_assert!(x.len() == g.len() && x.len() == out.len());
            #[cfg(target_arch = "x86_64")]
            use crate::cpu::elementwise::simd::has_avx2;
            crate::cpu::elementwise::simd::dispatch_x86_wasm!(
                len: x.len(),
                avx512: () => crate::cpu::elementwise::simd::define_bwd_slice!(@run_vv avx512, "avx512f", $tail, x, g, out, |$vx16, $vg16| $vexpr16, |$sx, $sg| $sexpr),
                avx2: (has_avx2, "avx2") => crate::cpu::elementwise::simd::define_bwd_slice!(@run_vv avx2, "avx2", $tail, x, g, out, |$vx, $vg| $vexpr, |$sx, $sg| $sexpr),
                wasm: super::wasm_simd::$pub_fn(x, g, out),
                scalar: out.iter_mut().zip(x).zip(g).for_each(|((o, &$sx), &$sg)| *o = $sexpr)
            );
        }

        pub(crate) fn $pub_bc_fn(x: &[f32], $sg: f32, out: &mut [f32]) {
            debug_assert_eq!(x.len(), out.len());
            #[cfg(target_arch = "x86_64")]
            use crate::cpu::elementwise::simd::has_avx2;
            crate::cpu::elementwise::simd::dispatch_x86_wasm!(
                len: x.len(),
                avx512: () => crate::cpu::elementwise::simd::define_bwd_slice!(@run_bc avx512, "avx512f", _mm512_set1_ps, $tail, x, $sg, out, |$vx16, $vg16| $vexpr16, $sx => $sexpr),
                avx2: (has_avx2, "avx2") => crate::cpu::elementwise::simd::define_bwd_slice!(@run_bc avx2, "avx2", _mm256_set1_ps, $tail, x, $sg, out, |$vx, $vg| $vexpr, $sx => $sexpr),
                wasm: super::wasm_simd::$pub_bc_fn(x, $sg, out),
                scalar: out.iter_mut().zip(x).for_each(|(o, &$sx)| *o = $sexpr)
            );
        }
    };
    (@tail_vv padded, $isa:ident, $xt:ident, $gt:ident, $ot:ident, |$vx:ident, $vg:ident| $vexpr:expr, |$sx:ident, $sg:ident| $sexpr:expr) => (crate::cpu::elementwise::simd::x86_loop!($isa, tail2; $xt, $gt, $ot, $vx, $vg => $vexpr));
    (@tail_vv exact, $isa:ident, $xt:ident, $gt:ident, $ot:ident, |$vx:ident, $vg:ident| $vexpr:expr, |$sx:ident, $sg:ident| $sexpr:expr) => ($ot.iter_mut().zip($xt).zip($gt).for_each(|((o, &$sx), &$sg)| *o = $sexpr));
    (@tail_bc padded, $isa:ident, $xt:ident, $ot:ident, $vx:ident, $vg:ident, $vexpr:expr, $sx:ident, $sexpr:expr) => (crate::cpu::elementwise::simd::x86_loop!($isa, tail; $xt, $ot, $vx => $vexpr));
    (@tail_bc exact, $isa:ident, $xt:ident, $ot:ident, $vx:ident, $vg:ident, $vexpr:expr, $sx:ident, $sexpr:expr) => ($ot.iter_mut().zip($xt).for_each(|(o, &$sx)| *o = $sexpr));
    ($pub_fn:ident, $pub_bc_fn:ident, $deriv16:ident, $deriv8:ident, $deriv_scalar:ident) => {
        define_bwd_slice!(
            @raw $pub_fn, $pub_bc_fn,
            |vx, vg| std::arch::x86_64::_mm512_mul_ps(vg, crate::cpu::elementwise::avx512_ops::$deriv16(vx)),
            |vx, vg| std::arch::x86_64::_mm256_mul_ps(vg, $deriv8(vx)),
            |sx, sg| sg * $deriv_scalar(sx),
            padded
        );
    };
}
pub(super) use define_bwd_slice;

macro_rules! define_bias_inplace {
    (@run $isa:ident, $feat:literal, $set1:ident, $add:ident, $v:expr, $bias:expr, $x:ident => $ve:expr) => {{
        #[target_feature(enable = $feat)]
        fn run(v: &mut [f32], bias: f32) {
            let b = std::arch::x86_64::$set1(bias);
            let tail = crate::cpu::elementwise::simd::x86_loop!($isa, inplace; v, raw => { let $x = std::arch::x86_64::$add(raw, b); $ve });
            crate::cpu::elementwise::simd::x86_loop!($isa, tail; tail, tail, raw => { let $x = std::arch::x86_64::$add(raw, b); $ve });
        }
        unsafe { run($v, $bias) }
    }};
    ($pub_fn:ident, $detect:ident, $feat:literal, $vec16:ident, $vec8:ident, $scalar:ident) => {
        pub(crate) fn $pub_fn(v: &mut [f32], bias: f32) {
            crate::cpu::elementwise::simd::dispatch_x86_wasm!(
                len: v.len(),
                avx512: () => crate::cpu::elementwise::simd::define_bias_inplace!(@run avx512, "avx512f", _mm512_set1_ps, _mm512_add_ps, v, bias, x => crate::cpu::elementwise::avx512_ops::$vec16(x)),
                avx2: ($detect, $feat) => crate::cpu::elementwise::simd::define_bias_inplace!(@run avx2, $feat, _mm256_set1_ps, _mm256_add_ps, v, bias, x => $vec8(x)),
                wasm: super::wasm_simd::$pub_fn(v, bias),
                scalar: v.iter_mut().for_each(|x| *x = $scalar(*x + bias))
            );
        }
    };
}
pub(super) use define_bias_inplace;

define_unary_slice!(exp_slice, exp16, exp8, exp_scalar);
define_unary_slice!(sigmoid_slice, sigmoid16, sigmoid8, sigmoid_scalar);
define_unary_slice!(silu_slice, silu_op16, silu_op8, silu_scalar);

define_bwd_slice!(exp_bwd_slice, exp_bwd_broadcast_g, exp16, exp8, exp_scalar);
define_bwd_slice!(
    sigmoid_bwd_slice,
    sigmoid_bwd_broadcast_g,
    sigmoid_deriv16,
    sigmoid_deriv8,
    sigmoid_deriv_scalar
);
define_bwd_slice!(silu_bwd_slice, silu_bwd_broadcast_g, silu_deriv16, silu_deriv8, silu_deriv_scalar);
define_bwd_slice!(softplus_bwd_slice, softplus_bwd_broadcast_g, sigmoid16, sigmoid8, sigmoid_scalar);

pub(crate) fn silu_bias_inplace(v: &mut [f32], bias: f32) {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2(v: &mut [f32], bias: f32) {
        use std::arch::x86_64::*;
        let (b, n, dp, mut i) = (_mm256_set1_ps(bias), v.len(), v.as_mut_ptr(), 0usize);
        // SAFETY: `i + 16 <= n` and `i + 8 <= n` stay inside `v`.
        unsafe {
            while i + 16 <= n {
                let [r0, r1] = silu8_x2([
                    _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), b),
                    _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 8)), b),
                ]);
                _mm256_storeu_ps(dp.add(i), r0);
                _mm256_storeu_ps(dp.add(i + 8), r1);
                i += 16;
            }
            if i + 8 <= n {
                _mm256_storeu_ps(dp.add(i), silu8(_mm256_add_ps(_mm256_loadu_ps(dp.add(i)), b)));
                i += 8;
            }
        }
        let tail = &mut v[i..];
        x86_loop!(avx2, tail; tail, tail, raw => silu8(_mm256_add_ps(raw, b)));
    }
    dispatch_x86_wasm!(
        len: v.len(),
        avx512: () => define_bias_inplace!(@run avx512, "avx512f", _mm512_set1_ps, _mm512_add_ps, v, bias, x => crate::cpu::elementwise::avx512_ops::silu16(x)),
        avx2: (has_avx2_fma, "avx2,fma") => unsafe { run_avx2(v, bias) },
        wasm: super::wasm_simd::silu_bias_inplace(v, bias),
        scalar: v.iter_mut().for_each(|x| *x = silu_epilogue_scalar(*x + bias))
    );
}
define_bias_inplace!(sigmoid_bias_inplace, has_avx2, "avx2", sigmoid16, sigmoid8, sigmoid_scalar);
