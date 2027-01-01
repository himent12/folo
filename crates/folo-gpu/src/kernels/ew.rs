//! Strided elementwise kernels with folo-core's op set: unary ops and their input gradients, binary ops and
//! comparisons, and `where`.
//!
//! Every input is a strided view (offset + strides, stride 0 broadcasts) of the output's shape, so broadcast
//! and transposed operands are read in place instead of being copied first. The shape is coalesced across all
//! operands; when the innermost coalesced dim is a multiple of 4 and every operand is either contiguous along
//! it (with 4-aligned offset and outer strides) or broadcast along it (stride 0, no alignment required), the
//! kernel emits `vec4` loads/stores (splatting broadcast operands and unpacking 4 `u8` condition bytes per
//! `u32` word). Otherwise it falls back to scalar indexing over up to [`MAX_RANK`] dims. Each generated shader
//! emits only the active `(KIND, OP)` body and the helper functions it references. Semantics follow
//! folo-core's CPU kernels: stable sigmoid / softplus, NaN-ignoring `max` / `min` (Rust's `f32::max`), C
//! `powf`, rounding half away from zero.
//!
//! Values are stored as f32 or (with `shader-f16`) f16: every value operand and the output share one storage
//! type, the arithmetic is f32 either way (an f16 input is widened on load and the result rounded once on the
//! store). A `where` condition is f32 or `u8` whatever the values are.

use std::fmt::Write as _;

use folo_core::backend::{BinaryOp, UnaryOp};

use super::strided::{Strided, coalesce, coords, push_dims};
use super::{WGSL_MAIN_1D, shape_numel};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::elementwise::MAX_RANK;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// What an elementwise dispatch computes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EwOp {
    /// `op(x)`.
    Unary(UnaryOp),
    /// `grad * op'(x)`; inputs `[x, grad]`.
    UnaryBackward(UnaryOp),
    /// `a op b`; inputs `[a, b]`.
    Binary(BinaryOp),
    /// `cond != 0 ? a : b`; inputs `[cond, a, b]`, `cond` is f32 or (when `cond_u8`) bytes.
    Where {
        /// The condition is a `u8` tensor.
        cond_u8: bool,
    },
}

/// One input operand: a buffer read through a strided view of the output's shape.
#[derive(Clone, Copy, Debug)]
pub struct EwInput<'a> {
    /// The buffer.
    pub buf: &'a wgpu::Buffer,
    /// Element offset and strides (dims are the output's).
    pub view: &'a Strided,
}

/// Op code and scalar parameters `(a, b)` of a unary op in `push_ew_op`.
fn unary_code(op: UnaryOp) -> Result<(u32, f32, f32)> {
    use UnaryOp::*;
    let (code, a, b) = match op {
        LeakyRelu(a) => (14, a, 0.0),
        Clamp(lo, hi) => (17, lo, hi),
        PowScalar(p) => (18, p, 0.0),
        AddScalar(c) => (19, c, 0.0),
        MulScalar(c) => (20, c, 0.0),
        RSubScalar(c) => (21, c, 0.0),
        RDivScalar(c) => (22, c, 0.0),
        DivScalar(c) => (23, c, 0.0),
        MaxScalar(c) => (24, c, 0.0),
        MinScalar(c) => (25, c, 0.0),
        other => {
            const SIMPLE: &[(UnaryOp, u32)] = &[
                (Neg, 0),
                (Abs, 1),
                (Exp, 2),
                (Log, 3),
                (Sqrt, 4),
                (Rsqrt, 5),
                (Recip, 6),
                (Square, 7),
                (Sin, 8),
                (Cos, 9),
                (Tanh, 10),
                (Sigmoid, 11),
                (Silu, 12),
                (Relu, 13),
                (Hardswish, 15),
                (Softplus, 16),
                (Floor, 26),
                (Ceil, 27),
                (Round, 28),
                (Sign, 29),
                (Gelu, 30),
            ];
            let c = SIMPLE.iter().find(|&&(k, _)| k == other).ok_or(GpuError::Unsupported("unary op"))?.1;
            (c, 0.0, 0.0)
        }
    };
    Ok((code, a, b))
}

fn binary_code(op: BinaryOp) -> Result<u32> {
    use BinaryOp::*;
    const OPS: &[BinaryOp] = &[Add, Sub, Mul, Div, Pow, Maximum, Minimum, Eq, Ne, Gt, Ge, Lt, Le];
    OPS.iter().position(|&o| o == op).map(|i| i as u32).ok_or(GpuError::Unsupported("binary op"))
}

// Helper dependency bitflags for `push_ew_op`.
const H_ISNAN: u16 = 1 << 0;
const H_MAXN: u16 = 1 << 1;
const H_MINN: u16 = 1 << 2;
const H_SIGM: u16 = 1 << 3;
const H_LOG1P: u16 = 1 << 4;
const H_TANH: u16 = 1 << 5;
const H_SGN: u16 = 1 << 6;
const H_ROUND: u16 = 1 << 7;
const H_MASK: u16 = 1 << 8;
const H_ORD: u16 = 1 << 9;
const H_POW: u16 = 1 << 10;
const H_CMP: u16 = H_ISNAN | H_ORD | H_MASK;

/// `ln(1 + e)` for `e` from 0 to 1 only: `above_one(u)` is `u - 1` from the bits of `u`, exact for `u` from 1 to 2.
/// Compilers may cancel a plain `u - 1` against `1 + e` (Mesa does), and then small results are up to twice too large.
/// `log1p_unit` (detect_common.wgsl) has no such step, but would change last digits on drivers that are right today.
pub(super) const LOG1P: &str = "\
fn above_one(u: V) -> V { return V(bitcast<UV>(u) - UV(0x3f800000u)) * V(1.1920929e-7); }
fn log1pv(e: V) -> V { let u = V(1.0) + e; let d = above_one(u); return select(log(u) * (e / d), e, d == V(0.0)); }
";

const HELPERS: &[(u16, &str)] = &[
    (H_ISNAN, "fn isnanv(x: V) -> BV { return (bitcast<UV>(x) & UV(0x7fffffffu)) > UV(0x7f800000u); }\n"),
    // Rust f32::max / f32::min: a NaN operand loses.
    (H_MAXN, "fn maxn(a: V, b: V) -> V { return select(select(max(a, b), a, isnanv(b)), b, isnanv(a)); }\n"),
    (H_MINN, "fn minn(a: V, b: V) -> V { return select(select(min(a, b), a, isnanv(b)), b, isnanv(a)); }\n"),
    (
        H_SIGM,
        "fn sigm(x: V) -> V { let e = exp(-abs(x)); let r = V(1.0) / (V(1.0) + e); return select(e * r, r, x >= V(0.0)); }\n",
    ),
    (H_LOG1P, LOG1P),
    (
        H_TANH,
        "fn tanhv(x: V) -> V {\n    return select(select(tanh(clamp(x, V(-9.0), V(9.0))), sign(x), abs(x) >= V(9.0)), x, isnanv(x));\n}\n",
    ),
    (
        H_SGN,
        "fn sgn(x: V) -> V { return select(select(V(0.0), V(-1.0), x < V(0.0)), V(1.0), x > V(0.0)); }\n",
    ),
    (
        H_ROUND,
        "fn roundv(x: V) -> V { let t = trunc(x); return select(t, t + sgn(x), abs(x - t) >= V(0.5)); }\n",
    ),
    (H_MASK, "fn mask(c: BV) -> V { return select(V(0.0), V(1.0), c); }\n"),
    (H_ORD, "fn ordered(x: V, y: V) -> BV { return !(isnanv(x) | isnanv(y)); }\n"),
];

/// C99 Annex F `powf` for one lane; NaN and +inf come from `pf(nan_p)` / `pf(inf_p)`.
pub(crate) fn wgsl_pow1(nan_p: u32, inf_p: u32) -> String {
    format!(
        "fn pow1(x: f32, y: f32) -> f32 {{\n\
         \x20 let bx = bitcast<u32>(x); let ax = bx & 0x7fffffffu; let ay = bitcast<u32>(y) & 0x7fffffffu;\n\
         \x20 let nan = pf({nan_p}u); let inf = pf({inf_p}u);\n\
         \x20 if (ay == 0u || bx == 0x3f800000u) {{ return 1.0; }}\n\
         \x20 if (ax > 0x7f800000u || ay > 0x7f800000u) {{ return nan; }}\n\
         \x20 if (ay == 0x7f800000u) {{ if (ax == 0x3f800000u) {{ return 1.0; }} return select(0.0, inf, (ax > 0x3f800000u) == (y > 0.0)); }}\n\
         \x20 let yi = round(y); let is_int = yi == y;\n\
         \x20 let negate = (bx >> 31u) == 1u && is_int && abs(yi - 2.0 * floor(yi * 0.5)) == 1.0;\n\
         \x20 if (ax == 0u || ax == 0x7f800000u) {{ let r = select(0.0, inf, (ax == 0u) == (y < 0.0)); return select(r, -r, negate); }}\n\
         \x20 if ((bx >> 31u) == 1u && !is_int) {{ return nan; }}\n\
         \x20 let r = exp2(y * log2(bitcast<f32>(ax))); return select(r, -r, negate);\n\
         }}\n"
    )
}

/// Appends only the helper functions and active op function (`un`, `unb`, or `bin`) needed by `(kind, op)`.
fn push_ew_op(s: &mut String, kind: u32, op: u32, vec: bool) {
    let (flags, body): (u16, &str) = match kind {
        1 => match op {
            0 => (0, "return -x;"),
            1 => (0, "return abs(x);"),
            2 => (0, "return exp(x);"),
            3 => (0, "return log(x);"),
            4 => (0, "return sqrt(x);"),
            5 => (0, "return V(1.0) / sqrt(x);"),
            6 => (0, "return V(1.0) / x;"),
            7 => (0, "return x * x;"),
            8 => (0, "return sin(x);"),
            9 => (0, "return cos(x);"),
            10 => (H_ISNAN | H_TANH, "return tanhv(x);"),
            11 => (H_SIGM, "return sigm(x);"),
            12 => (
                0,
                "let e = exp(-abs(x)); let r = V(1.0) / (V(1.0) + e); return select(x * e, x, x >= V(0.0)) * r;",
            ),
            13 => (H_ISNAN | H_MAXN, "return maxn(x, V(0.0));"),
            14 => (0, "return select(V(a) * x, x, x > V(0.0));"),
            15 => (0, "return x * clamp(x + V(3.0), V(0.0), V(6.0)) * V(1.0 / 6.0);"),
            16 => (H_LOG1P, "return max(x, V(0.0)) + log1pv(exp(-abs(x)));"),
            17 => (H_ISNAN | H_MAXN | H_MINN, "return minn(maxn(x, V(a)), V(b));"),
            18 => (
                H_POW,
                "if (a == 2.0) { return x * x; }\n    if (a == 0.5) { return sqrt(x); }\n    return powv(x, V(a));",
            ),
            19 => (0, "return x + V(a);"),
            20 => (0, "return x * V(a);"),
            21 => (0, "return V(a) - x;"),
            22 => (0, "return V(a) / x;"),
            23 => (0, "return x / V(a);"),
            24 => (H_ISNAN | H_MAXN, "return maxn(x, V(a));"),
            25 => (H_ISNAN | H_MINN, "return minn(x, V(a));"),
            26 => (0, "return floor(x);"),
            27 => (0, "return ceil(x);"),
            28 => (H_SGN | H_ROUND, "return roundv(x);"),
            29 => (H_SGN, "return sgn(x);"),
            30 => (
                H_ISNAN | H_TANH,
                "let xc = clamp(x, V(-10.0), V(10.0));\n    \
                 let u = V(0.7978845608028654) * (xc + V(0.044715) * xc * xc * xc);\n    \
                 let raw = V(0.5) * xc * (V(1.0) + tanhv(u));\n    \
                 let sat = select(V(0.0), x, x >= V(0.0));\n    \
                 return select(select(raw, sat, abs(x) >= V(10.0)), x, isnanv(x));",
            ),
            _ => (H_SGN, "return sgn(x);"),
        },
        2 => match op {
            0 | 21 => (0, "return -g;"),
            1 => (H_SGN, "return g * sgn(x);"),
            2 => (0, "return g * exp(x);"),
            3 => (0, "return g / x;"),
            4 => (0, "return g * V(0.5) / sqrt(x);"),
            5 => (0, "return V(-0.5) * g / sqrt(x) / x;"),
            6 => (0, "return -(g / x) / x;"),
            7 => (0, "return V(2.0) * x * g;"),
            8 => (0, "return g * cos(x);"),
            9 => (0, "return -g * sin(x);"),
            10 => (H_ISNAN | H_TANH, "let t = tanhv(x); return g * (V(1.0) - t * t);"),
            11 => (H_SIGM, "let s = sigm(x); return g * s * (V(1.0) - s);"),
            12 => (H_SIGM, "let s = sigm(x); return g * (s + x * s * (V(1.0) - s));"),
            13 => (0, "return select(V(0.0), g, x > V(0.0));"),
            14 => (0, "return select(V(a) * g, g, x > V(0.0));"),
            15 => (
                0,
                "let mid = g * (V(2.0) * x + V(3.0)) * V(1.0 / 6.0);\n    \
                 return select(select(mid, g, x > V(3.0)), V(0.0), x < V(-3.0));",
            ),
            16 => (H_SIGM, "return g * sigm(x);"),
            17 => (0, "return select(V(0.0), g, (x >= V(a)) & (x <= V(b)));"),
            18 => (H_POW, "if (a == 0.0) { return V(0.0); }\n    return g * V(a) * powv(x, V(a - 1.0));"),
            19 => (0, "return g;"),
            20 => (0, "return g * V(a);"),
            22 => (0, "return -(g * (V(a) / x)) / x;"),
            23 => (0, "return g / V(a);"),
            24 => (0, "return select(V(0.0), g, x >= V(a));"),
            25 => (0, "return select(V(0.0), g, x <= V(a));"),
            30 => (
                H_ISNAN | H_TANH,
                "let xc = clamp(x, V(-10.0), V(10.0));\n    \
                 let x2 = xc * xc;\n    \
                 let u = V(0.7978845608028654) * (xc + V(0.044715) * x2 * xc);\n    \
                 let t = tanhv(u);\n    \
                 let e = exp(max(V(-2.0) * abs(u), V(-104.0)));\n    \
                 let r = V(1.0) / (V(1.0) + e);\n    \
                 let sech2 = min(V(4.0) * e * r * r, V(1.0));\n    \
                 let du = V(0.7978845608028654) * (V(1.0) + V(0.134145) * x2);\n    \
                 let raw = V(0.5) * (V(1.0) + t + xc * sech2 * du);\n    \
                 let sat = select(V(0.0), V(1.0), x >= V(0.0));\n    \
                 let d = select(select(raw, sat, abs(x) >= V(10.0)), x, isnanv(x));\n    \
                 return g * d;",
            ),
            _ => (0, "return V(0.0);"),
        },
        3 => match op {
            0 => (0, "return x + y;"),
            1 => (0, "return x - y;"),
            2 => (0, "return x * y;"),
            3 => (0, "return x / y;"),
            4 => (H_POW, "return powv(x, y);"),
            5 => (H_ISNAN | H_MAXN, "return maxn(x, y);"),
            6 => (H_ISNAN | H_MINN, "return minn(x, y);"),
            // Comparisons with a NaN operand are false (true for `ne`), whatever the driver assumes about NaN.
            7 => (H_CMP, "return mask((x == y) & ordered(x, y));"),
            8 => (H_CMP, "return mask(!((x == y) & ordered(x, y)));"),
            9 => (H_CMP, "return mask((x > y) & ordered(x, y));"),
            10 => (H_CMP, "return mask((x >= y) & ordered(x, y));"),
            11 => (H_CMP, "return mask((x < y) & ordered(x, y));"),
            _ => (H_CMP, "return mask((x <= y) & ordered(x, y));"),
        },
        _ => return,
    };
    for &(bit, code) in HELPERS {
        if (flags & bit) != 0 {
            s.push_str(code);
        }
    }
    if (flags & H_POW) != 0 {
        s.push_str(&wgsl_pow1(62, 63));
        s.push_str(if vec {
            "fn powv(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> {\n  return vec4<f32>(pow1(x.x, y.x), pow1(x.y, y.y), pow1(x.z, y.z), pow1(x.w, y.w));\n}\n"
        } else {
            "fn powv(x: f32, y: f32) -> f32 { return pow1(x, y); }\n"
        });
    }
    let sig = match kind {
        1 => "fn un(x: V, a: f32, b: f32) -> V",
        2 => "fn unb(x: V, g: V, a: f32, b: f32) -> V",
        _ => "fn bin(x: V, y: V) -> V",
    };
    let _ = writeln!(s, "{sig} {{\n    {body}\n}}");
}

/// Spec: KIND (1 unary, 2 unary backward, 3 binary, 4 where), OP, RANK (0 = linear), VEC4, BCAST (3-bit mask of
/// inputs whose innermost coalesced dim is broadcast under VEC4, read as scalars and splatted), COND_U8, and the
/// f16 switch (value storage `S` is f16 / `vec4<f16>`, scalar broadcast storage `S1` is f16 / f32, and the
/// arithmetic type `V` stays f32 / `vec4<f32>`).
/// Params: 0 = output units, 2 = a, 3 = b, 4.. dims, 12.. / 20.. / 28.. strides of inputs 0 / 1 / 2,
/// 36 / 37 / 38 = input offsets (in `vec4` / `u32` units for vector inputs, in elements for scalar/broadcast
/// inputs), 62 = NaN, 63 = +inf.
fn gen_ew(spec: &Spec) -> String {
    let kind = spec.get_u32("KIND", 1);
    let op = spec.get_u32("OP", 0);
    let rank = spec.get_u32("RANK", 0);
    let vec = spec.get_bool("VEC4");
    let bcast = if vec { spec.get_u32("BCAST", 0) } else { 0 };
    let cond_u8 = spec.get_bool("COND_U8");
    let half = spec.is_f16();
    let nin: u32 = match kind {
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    };
    let is_bcast = |k: u32| vec && ((bcast & (1u32 << k)) != 0);
    let mut s = String::from(if vec {
        "alias V = vec4<f32>;\nalias UV = vec4<u32>;\nalias BV = vec4<bool>;\n"
    } else {
        "alias V = f32;\nalias UV = u32;\nalias BV = bool;\n"
    });
    let _ = writeln!(
        s,
        "alias S = {};\nalias S1 = {};",
        match (half, vec) {
            (true, true) => "vec4<f16>",
            (true, false) => "f16",
            (false, true) => "vec4<f32>",
            (false, false) => "f32",
        },
        if half { "f16" } else { "f32" },
    );
    push_ew_op(&mut s, kind, op, vec);
    for i in 0..nin {
        let ty = match (i == 0 && kind == 4, cond_u8, is_bcast(i)) {
            (true, true, _) => "u32",
            (true, false, true) => "f32",
            (true, false, false) => "V",
            (false, _, true) => "S1",
            (false, _, false) => "S",
        };
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> X{i}: array<{ty}>;", i + 1);
    }
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> Y: array<S>;", nin + 1);
    let _ =
        writeln!(s, "{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}");
    if kind <= 2 {
        s.push_str("  let a = pf(2u); let b = pf(3u);\n");
    }
    for k in 0..nin {
        if rank == 0 {
            let add = if is_bcast(k) { "" } else { " + i" };
            let _ = writeln!(s, "  let o{k} = pu({}u){add};", 36 + k);
        } else {
            let _ = writeln!(s, "  var o{k} = pu({}u);", 36 + k);
        }
    }
    if rank > 0 {
        let n = nin as usize;
        s.push_str(&coords(rank, 4, &[12, 20, 28][..n], &["o0", "o1", "o2"][..n], "i"));
    }
    let load_v = |k: u32| if is_bcast(k) { format!("V(f32(X{k}[o{k}]))") } else { format!("V(X{k}[o{k}])") };
    let load_s = |k: u32| if is_bcast(k) { format!("S(X{k}[o{k}])") } else { format!("X{k}[o{k}]") };
    match kind {
        1 => {
            let _ = writeln!(s, "  Y[i] = S(un({}, a, b));", load_v(0));
        }
        2 => {
            let _ = writeln!(s, "  Y[i] = S(unb({}, {}, a, b));", load_v(0), load_v(1));
        }
        3 => {
            let _ = writeln!(s, "  Y[i] = S(bin({}, {}));", load_v(0), load_v(1));
        }
        _ => {
            s.push_str(if cond_u8 {
                if !vec {
                    "  let c = ((X0[o0 >> 2u] >> ((o0 & 3u) * 8u)) & 0xffu) != 0u;\n"
                } else if is_bcast(0) {
                    "  let c = vec4<bool>(((X0[o0 >> 2u] >> ((o0 & 3u) * 8u)) & 0xffu) != 0u);\n"
                } else {
                    "  let w = X0[o0];\n  let c = (vec4<u32>(w) & vec4<u32>(0xffu, 0xff00u, 0xff0000u, 0xff000000u)) != vec4<u32>(0u);\n"
                }
            } else if is_bcast(0) {
                // Nonzero by bit pattern, so NaN counts as true (as on the CPU) whatever the driver assumes.
                "  let c = vec4<bool>((bitcast<u32>(X0[o0]) & 0x7fffffffu) != 0u);\n"
            } else {
                "  let c = (bitcast<UV>(X0[o0]) & UV(0x7fffffffu)) != UV(0u);\n"
            });
            let _ = writeln!(s, "  Y[i] = select({}, {}, c);", load_s(2), load_s(1));
        }
    }
    s.push_str("}\n");
    s
}

pub(crate) struct EwPlan {
    pub(crate) dims: Vec<usize>,
    pub(crate) strides: Vec<Vec<usize>>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) vec: bool,
    pub(crate) bcast: u32,
    pub(crate) linear: bool,
}

/// Coalesces `dims`/`strides` and detects whether the innermost coalesced dim can be vectorized by 4 (with
/// broadcast operands splatted from scalar reads).
pub(crate) fn plan_ew(dims: &[usize], strides: &[&[usize]], mut offsets: Vec<usize>) -> EwPlan {
    let (mut cd, mut cs) = coalesce(dims, strides);
    let mut bcast_mask = 0u32;
    let vec = !cd.is_empty() && {
        let last = cd.len() - 1;
        cd[last].is_multiple_of(4)
            && cs.iter().zip(&offsets).enumerate().all(|(j, (s, &off))| {
                if s[last] == 0 {
                    bcast_mask |= 1u32 << j;
                    true
                } else {
                    s[last] == 1 && off.is_multiple_of(4) && s[..last].iter().all(|v| v.is_multiple_of(4))
                }
            })
    };
    let bcast = if vec { bcast_mask } else { 0 };
    if vec {
        let last = cd.len() - 1;
        cd[last] /= 4;
        for (j, (s, off)) in cs.iter_mut().zip(offsets.iter_mut()).enumerate() {
            if (bcast & (1u32 << j)) == 0 {
                *off /= 4;
                for v in &mut s[..last] {
                    *v /= 4;
                }
            }
        }
        // Dropping a trailing dim that shrank to 1 can merge adjacent outer dims (e.g. `[C, 4] + [C, 1]`).
        let s_refs: Vec<&[usize]> = cs.iter().map(Vec::as_slice).collect();
        (cd, cs) = coalesce(&cd, &s_refs);
    }
    let linear = cd.is_empty()
        || (cd.len() == 1
            && cs.iter().enumerate().all(|(j, s)| s[0] == usize::from((bcast & (1u32 << j)) == 0)));
    EwPlan { dims: cd, strides: cs, offsets, vec, bcast, linear }
}

use Access::{Read as R, ReadWrite as RW};

static EW1: KernelDef = KernelDef::generated("ew1", &[R, RW], gen_ew);
static EW2: KernelDef = KernelDef::generated("ew2", &[R, R, RW], gen_ew);
static EW3: KernelDef = KernelDef::generated("ew3", &[R, R, R, RW], gen_ew);

/// Computes `op` over `dims` into the dense `out`. `inputs` are the op's operands (see [`EwOp`]), each a
/// strided view with the output's dims; the value operands and `out` are stored as `dtype` (f32 or f16).
pub fn elementwise(
    ctx: &GpuContext,
    op: EwOp,
    dims: &[usize],
    inputs: &[EwInput<'_>],
    out: &wgpu::Buffer,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "elementwise")?;
    let (kind, code, a, b, nin, cond_u8) = match op {
        EwOp::Unary(u) => {
            let (c, a, b) = unary_code(u)?;
            (1, c, a, b, 1, false)
        }
        EwOp::UnaryBackward(u) => {
            let (c, a, b) = unary_code(u)?;
            (2, c, a, b, 2, false)
        }
        EwOp::Binary(o) => (3, binary_code(o)?, 0.0, 0.0, 2, false),
        EwOp::Where { cond_u8 } => (4, 0, 0.0, 0.0, 3, cond_u8),
    };
    shape_error_if!(
        inputs.len() != nin,
        format!("elementwise: {op:?} takes {nin} inputs, got {}", inputs.len())
    );
    let n = shape_numel(dims)?;
    super::check_buf(out, n, dtype, "elementwise output")?;
    for (i, inp) in inputs.iter().enumerate() {
        shape_error_if!(
            inp.view.dims != dims,
            format!("elementwise: input {i} has dims {:?}, want {dims:?}", inp.view.dims)
        );
        let elems = inp.view.extent()?;
        if i == 0 && cond_u8 {
            shape_error_if!(
                inp.buf.size() < (elems as u64).next_multiple_of(4),
                "elementwise: condition buffer too small"
            );
        } else {
            let dt = if i == 0 && kind == 4 { DType::F32 } else { dtype };
            super::check_buf(inp.buf, elems, dt, "elementwise input")?;
        }
    }
    if n == 0 {
        return Ok(());
    }
    let mut strides = [&[][..]; 3];
    for (dst, inp) in strides.iter_mut().zip(inputs) {
        *dst = inp.view.strides.as_slice();
    }
    let offsets: Vec<usize> = inputs.iter().map(|i| i.view.offset).collect();
    let plan = plan_ew(dims, &strides[..nin], offsets);
    shape_error_if!(
        !plan.linear && plan.dims.len() > MAX_RANK,
        format!("elementwise: rank {} after coalescing exceeds {MAX_RANK}", plan.dims.len())
    );
    let units = n / if plan.vec { 4 } else { 1 };
    let mut spec = Spec::new()
        .u32("KIND", kind)
        .u32("OP", code)
        .u32("RANK", if plan.linear { 0 } else { plan.dims.len() as u32 })
        .bool("VEC4", plan.vec)
        .bool("COND_U8", cond_u8)
        .f16(dtype == DType::F16);
    if plan.bcast != 0 {
        spec = spec.u32("BCAST", plan.bcast);
    }
    let def = [&EW1, &EW2, &EW3][nin - 1];
    let k = ctx.kernel(def, spec)?;
    let mut p = Params::new().uz(units)?.u(0).f(a).f(b);
    let empty: &[usize] = &[];
    p = push_dims(p, 4, if plan.linear { empty } else { &plan.dims }, 1)?;
    for j in 0..3 {
        let st = if plan.linear { empty } else { plan.strides.get(j).map_or(empty, Vec::as_slice) };
        p = push_dims(p, 12 + 8 * j, st, 0)?;
    }
    for j in 0..3 {
        p = p.uz(plan.offsets.get(j).copied().unwrap_or(0))?;
    }
    let p = p.at(62).f(f32::NAN).f(f32::INFINITY);
    let mut bufs = [ctx.dummy(); 4];
    for (dst, inp) in bufs.iter_mut().zip(inputs) {
        *dst = inp.buf;
    }
    bufs[nin] = out;
    ctx.dispatch(&k, &bufs[..=nin], &p, ctx.grid_1d(units as u64, 256)?)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&EW1, &EW2, &EW3];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_ew_prunes_unused_ops_and_helpers() {
        let add_src = gen_ew(&Spec::new().u32("KIND", 3).u32("OP", 0).u32("RANK", 0).bool("VEC4", true));
        assert!(add_src.contains("fn bin(") && add_src.contains("return x + y;"));
        for dead in ["fn un(", "fn unb(", "fn pow1(", "fn tanhv(", "fn sigm(", "fn isnanv(", "fn roundv("] {
            assert!(!add_src.contains(dead), "add shader unexpectedly contains {dead}");
        }

        let sigm_src = gen_ew(&Spec::new().u32("KIND", 1).u32("OP", 11).u32("RANK", 0).bool("VEC4", true));
        assert!(sigm_src.contains("fn sigm(") && sigm_src.contains("fn un("));
        let silu_src = gen_ew(&Spec::new().u32("KIND", 1).u32("OP", 12).u32("RANK", 0).bool("VEC4", true));
        assert!(silu_src.contains("fn un(") && silu_src.contains("select(x * e, x, x >= V(0.0)) * r"));
        for dead in ["fn unb(", "fn bin(", "fn pow1(", "fn tanhv(", "fn isnanv(", "fn sigm("] {
            assert!(!silu_src.contains(dead), "silu shader unexpectedly contains {dead}");
        }

        let where_src = gen_ew(
            &Spec::new()
                .u32("KIND", 4)
                .u32("OP", 0)
                .u32("RANK", 2)
                .bool("VEC4", true)
                .u32("BCAST", 0b101)
                .bool("COND_U8", true),
        );
        for dead in ["fn un(", "fn unb(", "fn bin(", "fn pow1(", "fn sigm("] {
            assert!(!where_src.contains(dead), "where shader unexpectedly contains {dead}");
        }
        assert!(where_src.contains("X0: array<u32>"));
        assert!(where_src.contains("X1: array<S>"));
        assert!(where_src.contains("X2: array<S1>"));
    }

    #[test]
    fn plan_ew_vectorizes_broadcast_and_rejects_unaligned() {
        // [2, 3, 4, 5] + [1, 3, 1, 1] -> [2, 3, 20] -> vec4 [2, 3, 5] with bcast bit 1 (odd offset allowed).
        let p = plan_ew(&[2, 3, 4, 5], &[&[60, 20, 5, 1], &[0, 1, 0, 0]], vec![8, 3]);
        assert!(p.vec && !p.linear && p.bcast == 0b10);
        assert_eq!(p.dims, vec![2, 3, 5]);
        assert_eq!(p.strides, vec![vec![15, 5, 1], vec![0, 1, 0]]);
        assert_eq!(p.offsets, vec![2, 3]);

        // [3, 4] + [3, 1] -> inner dim 4 collapses to 1 and drops cleanly to 1D rank 1.
        let p = plan_ew(&[3, 4], &[&[4, 1], &[1, 0]], vec![0, 1]);
        assert!(p.vec && !p.linear && p.bcast == 0b10);
        assert_eq!(p.dims, vec![3]);
        assert_eq!(p.strides, vec![vec![1], vec![1]]);
        assert_eq!(p.offsets, vec![0, 1]);

        // 1D scalar broadcast [1024] + [1] stays linear (RANK = 0).
        let p = plan_ew(&[1024], &[&[1], &[0]], vec![4, 7]);
        assert!(p.vec && p.linear && p.bcast == 0b10 && p.dims == vec![256]);

        // Unaligned vector offset rejects vec4.
        let p = plan_ew(&[1024], &[&[1], &[0]], vec![2, 0]);
        assert!(!p.vec && p.bcast == 0 && p.offsets == vec![2, 0]);
    }
}
