//! Reductions along an arbitrary dim, and softmax / log-softmax along the last dim.
//!
//! A reduction over dim `d` of a dense tensor views it as `[outer, R, inner]` (`R` = size of `d`). When
//! `inner == 1` the reduced axis is contiguous and one workgroup reduces each row with a tree in workgroup
//! memory; otherwise each thread owns one output column and walks `R` with coalesced loads across columns.
//!
//! The `*_as` / dtype-taking entry points also read and write f16 storage (with `shader-f16`); the arithmetic
//! is always f32, so an f16 reduction or softmax accumulates in f32 and rounds once on the store.

mod arg;
mod var;

pub use arg::arg_reduce;
use arg::{ARG, ARG_ROWS};
pub use var::reduce_var;
pub(crate) use var::var_rows_fits;
use var::{VAR_COLS, VAR_ROWS};

use super::{WGSL_MAIN_1D, check_buf, emit_binds, prod, use_subgroups, wg256_entry};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// `alias XT` / `alias YT` (the storage types of `X` and `Y`) in front of `body`, from the spec's `XH` / `YH`.
fn typed(spec: &Spec, body: &str) -> String {
    let t = |h: bool| if h { "f16" } else { "f32" };
    format!("alias XT = {};\nalias YT = {};\n{body}", t(spec.get_bool("XH")), t(spec.get_bool("YH")))
}

/// The spec switches for an `x` of `xdt` and a `y` of `ydt`.
fn typed_spec(ctx: &GpuContext, xdt: DType, ydt: DType, op: &'static str) -> Result<Spec> {
    check_dtype(ctx, xdt, op)?;
    check_dtype(ctx, ydt, op)?;
    let (xh, yh) = (xdt == DType::F16, ydt == DType::F16);
    Ok(Spec::new().bool("XH", xh).bool("YH", yh).f16(xh || yh))
}

fn gen_rows_main(sg: bool) -> String {
    let sh_n = if sg { 8 } else { 256 };
    let reduce = if sg {
        "  var r_sg: f32; if (OP == 0u) { r_sg = subgroupAdd(acc); } else { let nan_v = isnan1(acc); let mask = subgroupBallot(nan_v).x; let nan_lane = select(0u, firstTrailingBit(mask), mask != 0u); let clean = select(acc, identity(), nan_v); var r_clean: f32; if (OP == 1u) { r_clean = subgroupMax(clean); } else { r_clean = subgroupMin(clean); } r_sg = select(r_clean, subgroupShuffle(acc, nan_lane), mask != 0u); }\n  if (lane == 0u) { partial[min(sgid, 7u)] = r_sg; } workgroupBarrier(); if (lid == 0u && row < rows) { Y[row] = YT(combine(combine(combine(partial[0], partial[1]), combine(partial[2], partial[3])), combine(combine(partial[4], partial[5]), combine(partial[6], partial[7]))) * pf(2u)); }\n"
    } else {
        "  partial[lid] = acc; workgroupBarrier(); for (var s = 128u; s > 0u; s >>= 1u) { if (lid < s) { partial[lid] = combine(partial[lid], partial[lid + s]); } workgroupBarrier(); } if (lid == 0u && row < rows) { Y[row] = YT(partial[0] * pf(2u)); }\n"
    };
    format!(
        "var<workgroup> partial: array<f32, {sh_n}>;\nfn reduce_rows_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{ let row = wid.y * nwg.x + wid.x; let rows = pu(0u); let acc = reduce_rows_thread(row, rows, pu(1u), lid);\n{reduce}}}{}",
        wg256_entry("reduce_rows_run", sg)
    )
}

fn gen_softmax_reduce(sg: bool) -> &'static str {
    if sg {
        "var<workgroup> partial: array<vec2<f32>, 8>;\nfn reduce_online(lid: u32, sgid: u32, lane: u32, v: vec2<f32>) -> vec2<f32> { var st = v; for (var off = 16u; off > 0u; off >>= 1u) { let om = subgroupShuffleDown(st.x, off); let od = subgroupShuffleDown(st.y, off); if (lane < off) { st = online_merge(st, vec2<f32>(om, od)); } } if (lane == 0u) { partial[min(sgid, 7u)] = st; } workgroupBarrier(); var r = partial[lane & 7u]; for (var m = 4u; m > 0u; m >>= 1u) { r = online_merge(r, vec2<f32>(subgroupShuffleXor(r.x, m), subgroupShuffleXor(r.y, m))); } return r; }\n"
    } else {
        "var<workgroup> partial: array<vec2<f32>, 256>;\nfn reduce_online(lid: u32, sgid: u32, lane: u32, v: vec2<f32>) -> vec2<f32> { partial[lid] = v; workgroupBarrier(); for (var s = 128u; s > 0u; s >>= 1u) { if (lid < s) { partial[lid] = online_merge(partial[lid], partial[lid + s]); } workgroupBarrier(); } return partial[0]; }\n"
    }
}

fn gen_rows(s: &Spec) -> String {
    let (split, vec4) = (s.get_bool("SPLIT"), s.get_bool("VEC4"));
    let (x_ty, init, comb, cast, ret) = if vec4 {
        (
            "vec4<XT>",
            "vec4<f32>(identity())",
            "combine4",
            "vec4<f32>",
            "combine(combine(acc.x, acc.y), combine(acc.z, acc.w))",
        )
    } else {
        ("XT", "identity()", "combine", "f32", "acc")
    };
    typed(
        s,
        &format!(
            "const SPLIT_K: bool = {split};\nconst ID_IDX: u32 = 3u;\n{}{}fn reduce_rows_thread(row: u32, rows: u32, r: u32, lid: u32) -> f32 {{ var acc = {init}; if (row < rows) {{ if (SPLIT_K) {{ let splits = pu(4u); let chunk = pu(5u); let start = (row % splits) * chunk; let len = min(chunk, r - start); let base = (row / splits) * r + start; for (var j = lid; j < len; j += 256u) {{ acc = {comb}(acc, {cast}(X[base + j])); }} }} else {{ let base = row * r; for (var i = lid; i < r; i += 256u) {{ acc = {comb}(acc, {cast}(X[base + i])); }} }} }} return {ret}; }}\n{}",
            include_str!("../../shaders/reduce_rows.wgsl"),
            emit_binds(&[("X", x_ty)], &[("Y", "YT")]),
            gen_rows_main(s.is_subgroups())
        ),
    )
}

fn gen_cols(s: &Spec) -> String {
    let split = s.get_bool("SPLIT");
    let (x_ty, y_ty, acc_ty, init, comb, cast, out_cast) = if s.get_bool("VEC4") {
        ("vec4<XT>", "vec4<YT>", "vec4<f32>", "vec4<f32>(identity())", "combine4", "vec4<f32>", "vec4<YT>")
    } else {
        ("XT", "YT", "f32", "identity()", "combine", "f32", "YT")
    };
    typed(
        s,
        &format!(
            "const SPLIT_K: bool = {split};\nconst ID_IDX: u32 = 5u;\n{}{}var<workgroup> partial: array<{acc_ty}, 256>;\n\
             @compute @workgroup_size(64, 4)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             \x20 let g = wid.y * nwg.x + wid.x; let outer_s = pu(0u); let r = pu(1u); let inner = pu(3u); let chunks = pu(4u);\n\
             \x20 let os = g / chunks; let col = (g % chunks) * 64u + lid.x; var acc = {init};\n\
             \x20 if (os < outer_s && col < inner) {{\n\
             \x20   if (SPLIT_K) {{\n\
             \x20     let splits = pu(6u); let chunk = pu(7u); let start = (os % splits) * chunk; let len = min(chunk, r - start);\n\
             \x20     let base = ((os / splits) * r + start) * inner + col;\n\
             \x20     for (var j = lid.y; j < len; j += 4u) {{ acc = {comb}(acc, {cast}(X[base + j * inner])); }}\n\
             \x20   }} else {{\n\
             \x20     let base = os * r * inner + col;\n\
             \x20     for (var i = lid.y; i < r; i += 4u) {{ acc = {comb}(acc, {cast}(X[base + i * inner])); }}\n\
             \x20   }}\n\
             \x20 }}\n\
             \x20 partial[lid.y * 64u + lid.x] = acc;\n\
             \x20 workgroupBarrier();\n\
             \x20 if (lid.y == 0u && os < outer_s && col < inner) {{\n\
             \x20   Y[os * inner + col] = {out_cast}({comb}({comb}(partial[lid.x], partial[64u + lid.x]), {comb}(partial[128u + lid.x], partial[192u + lid.x])) * pf(2u));\n\
             \x20 }}\n\
             }}\n",
            include_str!("../../shaders/reduce_rows.wgsl"),
            emit_binds(&[("X", x_ty)], &[("Y", y_ty)])
        ),
    )
}

const SOFTMAX_ROW_CACHE_MAX: usize = 1024;
const SOFTMAX_COL_SMALL_MAX: usize = 32;

const SOFTMAX_COMMON: &str = "\
@group(0) @binding(1) var<storage, read> X: array<XT>;\n\
@group(0) @binding(2) var<storage, read_write> Y: array<YT>;\n\
fn online_step(st: vec2<f32>, x: f32, neg_inf: f32) -> vec2<f32> {\n\
  let m = st.x; var d = st.y;\n\
  if (x > m) { if (d == 0.0) { return vec2<f32>(x, 1.0); } return vec2<f32>(x, d * exp(m - x) + 1.0); }\n\
  if (x == m) { if (x != neg_inf) { d += 1.0; } return vec2<f32>(m, d); }\n\
  return vec2<f32>(m, d + exp(x - m));\n\
}\n\
fn softmax_norm_ms(st: vec2<f32>) -> vec2<f32> {\n\
  var m = st.x; var s = st.y;\n\
  if ((bitcast<u32>(m) & 0x7fffffffu) >= 0x7f800000u) { if (m > 0.0) { s = s + m; } m = 0.0; }\n\
  return vec2<f32>(m, s);\n\
}\n";

fn gen_softmax(s: &Spec) -> String {
    let sg = s.is_subgroups();
    typed(
        s,
        &format!(
            "const CACHE_ROW: bool = {};\n{SOFTMAX_COMMON}{}{}\n{}",
            s.get_bool("CACHE"),
            gen_softmax_reduce(sg),
            wg256_entry("softmax_run", sg),
            include_str!("../../shaders/softmax.wgsl")
        ),
    )
}

fn gen_softmax_cols(s: &Spec) -> String {
    typed(
        s,
        &format!(
            "const SMALL_COL: bool = {};\n{SOFTMAX_COMMON}{}",
            s.get_bool("SMALL"),
            include_str!("../../shaders/softmax_cols.wgsl")
        ),
    )
}

/// Reduction kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Sum.
    Sum,
    /// Maximum.
    Max,
    /// Minimum.
    Min,
    /// Arithmetic mean.
    Mean,
}

impl ReduceOp {
    fn code(self) -> u32 {
        match self {
            ReduceOp::Sum | ReduceOp::Mean => 0,
            ReduceOp::Max => 1,
            ReduceOp::Min => 2,
        }
    }

    fn identity(self) -> f32 {
        match self {
            ReduceOp::Sum | ReduceOp::Mean => 0.0,
            ReduceOp::Max => f32::NEG_INFINITY,
            ReduceOp::Min => f32::INFINITY,
        }
    }
}

use Access::{Read as R, ReadWrite as RW};

static ROWS: KernelDef = KernelDef::generated("reduce_rows", &[R, RW], gen_rows);
static COLS: KernelDef = KernelDef::generated("reduce_cols", &[R, RW], gen_cols);
static SOFTMAX: KernelDef = KernelDef::generated("softmax", &[R, RW], gen_softmax);

/// Reduces `x` viewed as `[outer, r, inner]` over the middle axis into `y` (`[outer, inner]`), f32.
pub fn reduce(
    ctx: &GpuContext,
    op: ReduceOp,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    outer: usize,
    r: usize,
    inner: usize,
) -> Result<()> {
    reduce_as(ctx, op, (x, DType::F32), (y, DType::F32), outer, r, inner)
}

/// [`reduce`] with `x` and `y` stored as the given dtypes (f32 or f16; f32 arithmetic either way).
pub fn reduce_as(
    ctx: &GpuContext,
    op: ReduceOp,
    (x, xdt): (&wgpu::Buffer, DType),
    (y, ydt): (&wgpu::Buffer, DType),
    outer: usize,
    r: usize,
    inner: usize,
) -> Result<()> {
    let scale = if op == ReduceOp::Mean { 1.0 / r as f32 } else { 1.0 };
    reduce_dispatch(ctx, op, (x, xdt), (y, ydt), outer, r, inner, scale, None)
}

#[allow(clippy::too_many_arguments)]
fn reduce_dispatch(
    ctx: &GpuContext,
    op: ReduceOp,
    (x, xdt): (&wgpu::Buffer, DType),
    (y, ydt): (&wgpu::Buffer, DType),
    outer: usize,
    r: usize,
    inner: usize,
    scale: f32,
    split: Option<(usize, usize)>,
) -> Result<()> {
    let outer_out = match split {
        Some((splits, _)) => prod(&[outer, splits])?,
        None => outer,
    };
    if split.is_none() {
        check_buf(x, prod(&[outer, r, inner])?, xdt, "reduce input")?;
        check_buf(y, prod(&[outer, inner])?, ydt, "reduce output")?;
    }
    if outer_out * inner == 0 {
        return Ok(());
    }
    let mut spec = typed_spec(ctx, xdt, ydt, "reduce")?.u32("OP", op.code());
    if split.is_some() {
        spec = spec.bool("SPLIT", true);
    }
    if inner == 1 {
        let vec4 = r > 0 && r.is_multiple_of(4) && split.is_none_or(|(_, ch)| ch.is_multiple_of(4));
        let q = if vec4 { 4 } else { 1 };
        let k = ctx.kernel(&ROWS, spec.bool("VEC4", vec4).subgroups(use_subgroups(ctx)))?;
        let mut p = Params::new().uz(outer_out)?.uz(r / q)?.f(scale).f(op.identity());
        if let Some((splits, chunk)) = split {
            p = p.uz(splits)?.uz(chunk / q)?;
        }
        ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(outer_out as u64 * 256, 256)?)
    } else {
        let vec4 = r > 0 && inner.is_multiple_of(4);
        let units_inner = if vec4 { inner / 4 } else { inner };
        let chunks = units_inner.div_ceil(64);
        let k = ctx.kernel(&COLS, spec.bool("VEC4", vec4))?;
        let mut p =
            Params::new().uz(outer_out)?.uz(r)?.f(scale).uz(units_inner)?.uz(chunks)?.f(op.identity());
        if let Some((splits, chunk)) = split {
            p = p.uz(splits)?.uz(chunk)?;
        }
        ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d((outer_out * chunks) as u64 * 256, 256)?)
    }
}

/// Splits `shape` around `dim` into `(outer, r, inner)`.
pub fn split_dim(shape: &[usize], dim: usize) -> Result<(usize, usize, usize)> {
    shape_error_if!(dim >= shape.len(), format!("dim {dim} out of range for {shape:?}"));
    Ok((shape[..dim].iter().product(), shape[dim], shape[dim + 1..].iter().product()))
}

/// Softmax (or log-softmax when `log`) over contiguous rows of length `n`, f32.
pub fn softmax(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    n: usize,
    log: bool,
) -> Result<()> {
    softmax_rows(ctx, x, y, rows, n, log, DType::F32)
}

/// [`softmax`] for `x` and `y` of `dtype` (f32 or f16; the max, the sum and the exponentials are f32).
pub fn softmax_rows(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    n: usize,
    log: bool,
    dtype: DType,
) -> Result<()> {
    check_buf(x, prod(&[rows, n])?, dtype, "softmax input")?;
    check_buf(y, prod(&[rows, n])?, dtype, "softmax output")?;
    if rows * n == 0 {
        return Ok(());
    }
    let k = ctx.kernel(
        &SOFTMAX,
        typed_spec(ctx, dtype, dtype, "softmax")?
            .bool("LOG", log)
            .bool("CACHE", n <= SOFTMAX_ROW_CACHE_MAX)
            .subgroups(use_subgroups(ctx)),
    )?;
    let p = Params::new().uz(rows)?.uz(n)?.f(f32::NEG_INFINITY);
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(rows as u64 * 256, 256)?)
}

// ----- folo-core backend: arg-reductions, softmax over any dim, long-row splitting, top-k -----------------------

static SOFTMAX_COLS: KernelDef = KernelDef::generated("softmax_cols", &[R, RW], gen_softmax_cols);
/// Maximum row length sorted in-place in shared memory with a single-read bitonic sort for [`TOPK`].
const TOPK_BITONIC_MAX: usize = 512;

const TOPK_MAIN_BITONIC_BODY: &str = "\
  let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); let d = pu(1u); let k = pu(2u); let base = row * d;\n\
  var n_pad = 2u; while (n_pad < d) { n_pad = n_pad << 1u; }\n\
  for (var t = 0u; t < 2u; t++) { let idx = lid + t * 256u; if (idx < n_pad) {\n\
    if (valid && idx < d) { sh_k[idx] = key(X[base + idx]); sh_i[idx] = idx; } else { sh_k[idx] = 0u; sh_i[idx] = TOPK_EMPTY; } } }\n\
  workgroupBarrier(); let half = n_pad >> 1u;\n\
  for (var size = 2u; size <= n_pad; size = size << 1u) { for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {\n\
    if (lid < half) { let lo = lid & (stride - 1u); let p = ((lid - lo) << 1u) | lo; let q = p | stride;\n\
      let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
      if (select(better_slot(kp, ip, kq, iq), better_slot(kq, iq, kp, ip), (p & size) == 0u)) { sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip; } }\n\
    workgroupBarrier(); } }\n\
  if (!valid) { return; }\n\
  for (var j = lid; j < k; j += 256u) { let idx = sh_i[j]; V[row * k + j] = X[base + idx]; I[2u * (row * k + j)] = idx; I[2u * (row * k + j) + 1u] = 0u; }\n}\n";

fn gen_topk_select(sg: bool) -> String {
    let (sh_n, reduce) = if sg {
        (
            8u32,
            "    for (var off = 16u; off > 0u; off >>= 1u) { let ok = subgroupShuffleDown(bk, off); let oi = subgroupShuffleDown(bi, off); if (lane < off && better_slot(ok, oi, bk, bi)) { bk = ok; bi = oi; } }\n\
             \x20   if (lane == 0u) { sh_k[min(sgid, 7u)] = bk; sh_i[min(sgid, 7u)] = bi; } workgroupBarrier();\n\
             \x20   var rk = sh_k[lane & 7u]; var ri = sh_i[lane & 7u];\n\
             \x20   for (var off = 4u; off > 0u; off >>= 1u) { let ok = subgroupShuffleXor(rk, off); let oi = subgroupShuffleXor(ri, off); if (better_slot(ok, oi, rk, ri)) { rk = ok; ri = oi; } }\n\
             \x20   pk = rk; pi = ri;\n",
        )
    } else {
        (
            256u32,
            "    sh_k[lid] = bk; sh_i[lid] = bi; workgroupBarrier();\n\
             \x20   for (var s = 128u; s > 0u; s >>= 1u) { if (lid < s) { let ok = sh_k[lid + s]; let oi = sh_i[lid + s]; if (better_slot(ok, oi, sh_k[lid], sh_i[lid])) { sh_k[lid] = ok; sh_i[lid] = oi; } } workgroupBarrier(); }\n\
             \x20   pk = sh_k[0]; pi = sh_i[0];\n",
        )
    };
    format!(
        "{}fn topk_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); let d = pu(1u); let k = pu(2u); let base = row * d;\n\
         \x20 var pk = 0u; var pi = TOPK_EMPTY;\n\
         \x20 for (var j = 0u; j < k; j++) {{ var bk = 0u; var bi = TOPK_EMPTY;\n\
         \x20   if (valid) {{ for (var i = lid; i < d; i += 256u) {{ let ki = key(X[base + i]);\n\
         \x20     if (j > 0u && !before(pk, pi, ki, i)) {{ continue; }} if (bi == TOPK_EMPTY || before(ki, i, bk, bi)) {{ bk = ki; bi = i; }} }} }}\n\
         {reduce}    if (lid == 0u && valid) {{ V[row * k + j] = X[base + pi]; I[2u * (row * k + j)] = pi; I[2u * (row * k + j) + 1u] = 0u; }}\n\
         \x20   if (j + 1u < k) {{ workgroupBarrier(); }} }}\n}}{}",
        super::wgsl_sh_decls(&["sh_k", "sh_i"], "u32", sh_n as usize),
        wg256_entry("topk_run", sg),
    )
}

fn gen_topk(s: &Spec) -> String {
    let main = if s.get_bool("BITONIC") {
        format!(
            "{}{WGSL_MAIN_1D}{TOPK_MAIN_BITONIC_BODY}",
            super::wgsl_sh_decls(&["sh_k", "sh_i"], "u32", 512)
        )
    } else {
        gen_topk_select(s.is_subgroups())
    };
    format!("{}{main}", include_str!("../../shaders/topk.wgsl"))
}

static TOPK: KernelDef = KernelDef::generated("topk", &[R, RW, RW], gen_topk);

/// Ceiling-division split plan `(splits, chunk_len)` for a reduction over `[outer, r, inner]`.
const MIN_SPLIT_CHUNK: usize = 1024;

pub(super) fn split_plan(outer: usize, r: usize, inner: usize) -> (usize, usize) {
    if outer == 0 || inner == 0 || r < 8192 {
        return (1, r);
    }
    let cols = if inner > 1 && inner.is_multiple_of(4) { inner / 4 } else { inner };
    let groups = if inner == 1 { outer } else { outer.saturating_mul(cols.div_ceil(64)) };
    if groups >= 256 {
        return (1, r);
    }
    let s0 = 512usize.div_ceil(groups).min(r / MIN_SPLIT_CHUNK);
    if s0 <= 1 {
        return (1, r);
    }
    let mut chunk = r.div_ceil(s0);
    if inner == 1 && r.is_multiple_of(4) {
        chunk = chunk.next_multiple_of(4);
    }
    (r.div_ceil(chunk), chunk)
}

/// [`reduce`] (sum / mean / max / min) that splits a long reduction over few outputs into two passes using
/// ceiling-division chunks so the GPU fills up for any `r`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_split(
    ctx: &GpuContext,
    op: ReduceOp,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    outer: usize,
    r: usize,
    inner: usize,
    dtype: DType,
) -> Result<()> {
    reduce_split_as(ctx, op, (x, dtype), (y, dtype), outer, r, inner)
}

/// [`reduce_as`] (sum / mean / max / min) that splits a long reduction over few outputs into two passes using
/// ceiling-division chunks so the GPU fills up for any `r` (pass 1 accumulates into `F32` partials, pass 2
/// finishes in `F32` and stores as `ydt`).
#[allow(clippy::too_many_arguments)]
pub fn reduce_split_as(
    ctx: &GpuContext,
    op: ReduceOp,
    (x, xdt): (&wgpu::Buffer, DType),
    (y, ydt): (&wgpu::Buffer, DType),
    outer: usize,
    r: usize,
    inner: usize,
) -> Result<()> {
    let (splits, chunk) = split_plan(outer, r, inner);
    if splits <= 1 {
        return reduce_as(ctx, op, (x, xdt), (y, ydt), outer, r, inner);
    }
    check_buf(x, prod(&[outer, r, inner])?, xdt, "reduce input")?;
    check_buf(y, prod(&[outer, inner])?, ydt, "reduce output")?;
    let tmp = ctx.alloc(DType::F32.bytes(prod(&[outer, splits, inner])?))?;
    let pass_op = if op == ReduceOp::Mean { ReduceOp::Sum } else { op };
    reduce_dispatch(
        ctx,
        pass_op,
        (x, xdt),
        (tmp.raw(), DType::F32),
        outer,
        r,
        inner,
        1.0,
        Some((splits, chunk)),
    )?;
    let scale = if op == ReduceOp::Mean { 1.0 / r as f32 } else { 1.0 };
    reduce_dispatch(ctx, pass_op, (tmp.raw(), DType::F32), (y, ydt), outer, splits, inner, scale, None)
}

/// Softmax (or log-softmax) over the middle axis of dense `[outer, d, inner]` of `dtype` (f32 or f16, f32
/// arithmetic).
pub fn softmax_dim(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (outer, d, inner): (usize, usize, usize),
    log: bool,
    dtype: DType,
) -> Result<()> {
    if inner == 1 {
        return softmax_rows(ctx, x, y, outer, d, log, dtype);
    }
    check_buf(x, prod(&[outer, d, inner])?, dtype, "softmax input")?;
    check_buf(y, prod(&[outer, d, inner])?, dtype, "softmax output")?;
    let n = outer * inner;
    if n * d == 0 {
        return Ok(());
    }
    let k = ctx.kernel(
        &SOFTMAX_COLS,
        typed_spec(ctx, dtype, dtype, "softmax")?.bool("LOG", log).bool("SMALL", d <= SOFTMAX_COL_SMALL_MAX),
    )?;
    let p = Params::new().uz(n)?.uz(d)?.uz(inner)?.f(f32::NEG_INFINITY);
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(n as u64, 256)?)
}

/// The `k` largest (`largest`) or smallest entries of each of `rows` dense f32 rows of length `d`, sorted,
/// ties broken by lower index (`f32::total_cmp`). Values go to `values` (`[rows, k]`), `i64` indices to `indices`.
#[allow(clippy::too_many_arguments)]
pub fn topk(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    values: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    rows: usize,
    d: usize,
    k: usize,
    largest: bool,
) -> Result<()> {
    shape_error_if!(k > d, format!("topk: k = {k} exceeds the row length {d}"));
    check_buf(x, prod(&[rows, d])?, DType::F32, "topk input")?;
    check_buf(values, prod(&[rows, k])?, DType::F32, "topk values")?;
    check_buf(indices, prod(&[rows, k, 2])?, DType::F32, "topk indices")?;
    if rows * k == 0 {
        return Ok(());
    }
    let bitonic = d <= TOPK_BITONIC_MAX;
    let spec = Spec::new()
        .bool("LARGEST", largest)
        .bool("BITONIC", bitonic)
        .subgroups(!bitonic && use_subgroups(ctx));
    let kern = ctx.kernel(&TOPK, spec)?;
    let p = Params::new().uz(rows)?.uz(d)?.uz(k)?;
    ctx.dispatch(&kern, &[x, values, indices], &p, ctx.grid_1d(rows as u64 * 256, 256)?)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&ROWS, &COLS, &SOFTMAX, &ARG, &ARG_ROWS, &SOFTMAX_COLS, &TOPK, &VAR_ROWS, &VAR_COLS];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_plan_covers_arbitrary_r_without_empty_chunks() {
        for (o, r, i) in [(0, 16384, 1), (1, 8191, 1), (256, 16384, 1), (16, 16384, 4096), (4, 16384, 4095)] {
            assert_eq!(split_plan(o, r, i), (1, r));
        }
        for (outer, r, inner) in [
            (1, 8192, 1),
            (1, 8193, 1),
            (3, 10007, 1),
            (2, 16129, 5),
            (2, 100_003, 70),
            (4, 16384, 4096),
            (1, 1_000_000, 1),
            (7, 9973, 3),
        ] {
            let (splits, chunk) = split_plan(outer, r, inner);
            assert!(
                splits >= 2
                    && chunk >= MIN_SPLIT_CHUNK
                    && splits == r.div_ceil(chunk)
                    && (splits - 1) * chunk < r
                    && r <= splits * chunk,
                "({outer}, {r}, {inner}) -> ({splits}, {chunk})"
            );
        }
    }
}
