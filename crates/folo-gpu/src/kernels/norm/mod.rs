//! Train-mode BatchNorm over the channels of NCHW data, with a fused activation, forward and backward. The data
//! (`x`, `y`, the gradients `g` and `dx`) is f32 or f16 ([`BnDesc::dtype`], mixed-precision training); the
//! parameters, the statistics and every sum are f32.
//!
//! Dispatch tiers (both forward and backward, `vec4` when `H·W` and view offsets/strides are multiples of 4):
//! - **Single-dispatch register-cached** (`fused.rs`, `bn_fused_fwd`/`bn_fused_bwd` with `REGS = 4 | 8`, up to
//!   2,048 units = 8,192 elements/channel under `VEC4`).
//! - **Single-dispatch streaming two-pass** (`fused.rs`, `REGS = 0`, `WG = 512` when supported else `256`, up to
//!   6,400 units with `C >= 32` and 25,600 units = 102,400 elements/channel with `C >= 64`; backward requires
//!   `max_storage_buffers >= 9`).
//! - **Banded** (`banded.rs`, `bn_band_*`): operands larger than the last-level cache, a few channels at a time so
//!   the second read of a band still hits the cache. Forward: instead of split-K above 96 MiB of `x + y`. Backward:
//!   instead of the streaming and split-K tiers above 80 MiB of `x + g + dx`.
//! - **Three-dispatch split-K** (larger planes or narrower `C`):
//!   - Forward: `bn_stats` -> `bn_finalize` -> `bn_apply` (division-free 2-units/thread 3D grid when supported).
//!   - Backward: `bn_bwd_reduce` -> `bn_bwd_finalize` -> `bn_bwd_dx`.
//!
//! All tiers support zero-copy channel-slice views (`STRIDED` specialization via [`BnView`]). Reductions
//! use 32-wide subgroup operations when supported on native hardware, or a portable shared-memory tree fallback.

mod banded;
mod fused;

use super::{
    WGSL_CHAN_MERGE, WGSL_MAIN_1D, check_buf, emit_binds, prod, push_f, push_uz, spec_opt_flags,
    use_subgroups, vec_prelude_for, wg_chan_reduce, wgsl_sh_decls,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::pipeline::{Access, KernelDef, Params, Spec};
#[cfg(test)]
pub(crate) use banded::TEST_BAND_BYTES;
use banded::{BWD_WHOLE_BYTES, Bands, FWD_WHOLE_BYTES};
pub(crate) use fused::fused_fits;
use fused::{
    FUSED_BWD, FUSED_BWD_BUFFERS, FUSED_FWD, FUSED_MAX_UNITS, FUSED_STREAM_MAX_UNITS, FUSED_STREAM_MED_UNITS,
    FUSED_STREAM_MIN_CHANNELS_LARGE, FUSED_STREAM_MIN_CHANNELS_MED, push_main_hdr, push_wg_sums,
};

pub(super) const COMMON: &str = include_str!("../../shaders/bn_common.wgsl");

fn gen_bn_reduce_main(sg: bool, welford: bool, setup: &str, write: &str) -> String {
    let sh_n = if sg { 8 } else { 256 };
    let mut s = if welford {
        format!("{WGSL_CHAN_MERGE}{}", wgsl_sh_decls(&["wn", "wm", "wq"], "f32", sh_n))
    } else {
        wgsl_sh_decls(&["s1", "s2"], "f32", sh_n)
    };
    push_main_hdr(&mut s, 256, sg);
    s.push_str(setup);
    s.push('\n');
    if welford {
        s.push_str(&wg_chan_reduce(256, sg, "t", write));
    } else {
        push_wg_sums(&mut s, 256, sg, &[("a.x", "s1", "v1"), ("a.y", "s2", "v2")], false, Some(write));
    }
    s.push_str("}\n");
    s
}

/// The activation fused after the normalisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BnAct {
    /// None.
    Identity,
    /// `z · sigmoid(z)`.
    Silu,
    /// `max(z, 0)`.
    Relu,
}

impl BnAct {
    fn code(self) -> u32 {
        match self {
            BnAct::Identity => 0,
            BnAct::Silu => 1,
            BnAct::Relu => 2,
        }
    }

    /// CPU reference of the activation.
    pub fn apply(self, z: f32) -> f32 {
        match self {
            BnAct::Identity => z,
            BnAct::Silu => z / (1.0 + (-z).exp()),
            BnAct::Relu => z.max(0.0),
        }
    }
}

/// A BatchNorm problem: `[n, c, hw]` values, normalised per channel over `n · hw`.
#[derive(Clone, Copy, Debug)]
pub struct BnDesc {
    /// Batch size.
    pub n: usize,
    /// Channels.
    pub c: usize,
    /// Values per plane (`H·W`).
    pub hw: usize,
    /// Activation after the affine transform.
    pub act: BnAct,
    /// Storage type of the data (`x`, `y`, `g`, `dx`): f32 or f16. Weight, bias, statistics and running statistics
    /// are always f32.
    pub dtype: DType,
}

/// The running statistics the forward updates in place.
pub struct BnRunning<'a> {
    /// Running mean, `[c]`.
    pub mean: &'a wgpu::Buffer,
    /// Running unbiased variance, `[c]`.
    pub var: &'a wgpu::Buffer,
    /// Weight of the batch statistic.
    pub momentum: f32,
}

/// An NCHW input buffer view for [`batch_norm_forward_strided`] / [`batch_norm_backward_strided`]: dense
/// channel planes (`stride[1] == H·W`, `stride[2] == W`, `stride[3] == 1`) with an element `offset` and
/// inter-image `n_stride >= C·H·W` (covering both dense tensors and `narrow`/`chunk` channel slices).
#[derive(Clone, Copy, Debug)]
pub struct BnView<'a> {
    /// Underlying storage buffer.
    pub buf: &'a wgpu::Buffer,
    /// Element offset of `[0, 0, 0, 0]`.
    pub offset: usize,
    /// Element stride between consecutive batch images (`>= c · hw`).
    pub n_stride: usize,
}

impl<'a> BnView<'a> {
    /// Dense NCHW view starting at element 0 with `n_stride = d.c * d.hw`.
    pub fn dense(buf: &'a wgpu::Buffer, d: &BnDesc) -> Self {
        Self { buf, offset: 0, n_stride: d.c.saturating_mul(d.hw) }
    }

    fn is_dense(&self, d: &BnDesc) -> bool {
        self.offset == 0 && self.n_stride == d.c * d.hw
    }

    fn validate(&self, d: &BnDesc, what: &'static str) -> Result<()> {
        let image = prod(&[d.c, d.hw])?;
        shape_error_if!(
            self.n_stride < image,
            format!("{what}: batch stride {} < image size {image}", self.n_stride)
        );
        let span = (d.n - 1)
            .checked_mul(self.n_stride)
            .and_then(|s| s.checked_add(image))
            .and_then(|s| s.checked_add(self.offset))
            .ok_or_else(|| GpuError::Limit(format!("{what}: strided span overflows usize")))?;
        limit_error_if!(
            span >= (1usize << 31),
            format!("{what}: strided span {span} exceeds 31-bit indexing")
        );
        check_buf(self.buf, span, d.dtype, what)
    }
}

fn gen_bn_reduce(
    spec: &Spec,
    welford: bool,
    strided: bool,
    shader: &str,
    setup: &str,
    write: &str,
) -> String {
    let main = gen_bn_reduce_main(spec.is_subgroups(), welford, setup, write);
    if strided {
        format!(
            "{}const IS_STRIDED: bool = {};\n{COMMON}{shader}{main}",
            vec_prelude_for(spec),
            spec.get_bool("STRIDED")
        )
    } else {
        format!("{COMMON}{shader}{main}")
    }
}

fn gen_bn_pointwise(spec: &Spec, bwd: bool) -> String {
    let (binds, helper, k_load, g_idx) = if bwd {
        (
            emit_binds(&[("X", "E"), ("G", "E"), ("K", "f32")], &[("DX", "E")]),
            "fn bn_op_v4(xv: vec4<f32>, gv: vec4<f32>, m: f32, inv: f32, w: f32, b: f32, db_n: f32, dw_n: f32, sc: f32) -> E {\n\
             \x20 let xh = (xv - m) * inv; var dz = gv; if (ACT != 0u) { dz *= bn_act_grad(xh * w + b); } return OUT(sc * (dz - db_n - xh * dw_n));\n}\n\
             fn bn_op_f32(xv: f32, gv: f32, m: f32, inv: f32, w: f32, b: f32, db_n: f32, dw_n: f32, sc: f32) -> E {\n\
             \x20 let xh = (xv - m) * inv; var dz = gv; if (ACT != 0u) { dz *= bn_act_grad_f32(xh * w + b); } return OUT(vec4<f32>(sc * (dz - db_n - xh * dw_n)));\n}\n",
            "let k = 6u * c; let m = K[k]; let inv = K[k + 1u]; let w = K[k + 2u]; let b = K[k + 3u]; let db_n = K[k + 4u]; let dw_n = K[k + 5u]; let sc = w * inv;",
            "let g_i0 = select(o_i0, pu(5u) + n * pu(6u) + ch_j, IS_STRIDED);",
        )
    } else {
        (
            emit_binds(&[("X", "E"), ("K", "vec4<f32>")], &[("Y", "E")]),
            "fn bn_op_v4(v: vec4<f32>, kv: vec4<f32>) -> E { return OUT(bn_act(((v - kv.x) * kv.y) * kv.z + kv.w)); }\n\
             fn bn_op_f32(v: f32, kv: vec4<f32>) -> E { return OUT(vec4<f32>(bn_act_f32(((v - kv.x) * kv.y) * kv.z + kv.w))); }\n",
            "let kv = K[c];",
            "",
        )
    };
    let eval_at = |sfx: &str, v: bool| {
        let (fn_nm, x_dot) = if v { ("v4", "") } else { ("f32", ".x") };
        if bwd {
            format!(
                "DX[o_i{sfx}] = bn_op_{fn_nm}(V4(X[x_i{sfx}]){x_dot}, V4(G[g_i{sfx}]){x_dot}, m, inv, w, b, db_n, dw_n, sc);"
            )
        } else {
            format!("Y[o_i{sfx}] = bn_op_{fn_nm}(V4(X[x_i{sfx}]){x_dot}, kv);")
        }
    };
    let g1 = if bwd { " let g_i1 = g_i0 + 256u;" } else { "" };
    format!(
        "{}const USE_GRID3D: bool = {};\nconst IS_STRIDED: bool = {};\n{COMMON}{binds}{helper}{WGSL_MAIN_1D}\
         \x20 let channels = pu(1u); let hw = pu(2u);\n\
         \x20 if (USE_GRID3D) {{\n\
         \x20   let j0 = wid.x * 512u + lid; if (j0 >= hw) {{ return; }}\n\
         \x20   let c = wid.y; let n = wid.z; {k_load}\n\
         \x20   let ch_j = c * hw + j0; let o_i0 = n * channels * hw + ch_j;\n\
         \x20   let x_i0 = select(o_i0, pu(3u) + n * pu(4u) + ch_j, IS_STRIDED); {g_idx}\n\
         \x20   if (j0 + 256u < hw) {{\n\
         \x20     let x_i1 = x_i0 + 256u; let o_i1 = o_i0 + 256u;{g1}\n\
         \x20     if (VEC) {{ {} {} }} else {{ {} {} }}\n\
         \x20   }} else {{\n\
         \x20     if (VEC) {{ {} }} else {{ {} }}\n\
         \x20   }}\n\
         \x20   return;\n\
         \x20 }}\n\
         \x20 let o_i0 = linear_id(wid, nwg, lid, 256u); if (o_i0 >= pu(0u)) {{ return; }}\n\
         \x20 let p = o_i0 / hw; let j = o_i0 - p * hw; let n = p / channels; let c = p - n * channels;\n\
         \x20 let ch_j = c * hw + j; let x_i0 = select(o_i0, pu(3u) + n * pu(4u) + ch_j, IS_STRIDED); {g_idx} {k_load}\n\
         \x20 if (VEC) {{ {} }} else {{ {} }}\n}}\n",
        vec_prelude_for(spec),
        spec.get_bool("GRID3D"),
        spec.get_bool("STRIDED"),
        eval_at("0", true),
        eval_at("1", true),
        eval_at("0", false),
        eval_at("1", false),
        eval_at("0", true),
        eval_at("0", false),
        eval_at("0", true),
        eval_at("0", false),
    )
}

use Access::{Read as R, ReadWrite as RW};

static STATS: KernelDef = KernelDef::generated("bn_stats", &[R, RW], |s| {
    gen_bn_reduce(
        s,
        true,
        true,
        include_str!("../../shaders/bn_stats.wgsl"),
        "let c = wid.x; let chunk = wid.y; let t = bn_stats_thread(c, chunk, lid);",
        "let o = (c * pu(4u) + chunk) * 3u; PART[o] = acc.x; PART[o + 1u] = acc.y; PART[o + 2u] = acc.z;",
    )
});
static FINALIZE: KernelDef = KernelDef::generated("bn_finalize", &[R, R, R, RW, RW, RW, RW, RW], |s| {
    gen_bn_reduce(
        s,
        true,
        false,
        include_str!("../../shaders/bn_finalize.wgsl"),
        "let c = wid.x; let t = bn_finalize_thread(c, lid);",
        "bn_finalize_write(c, acc.x, acc.y, acc.z);",
    )
});
static APPLY: KernelDef = KernelDef::generated("bn_apply", &[R, R, RW], |s| gen_bn_pointwise(s, false));
static BWD_REDUCE: KernelDef = KernelDef::generated("bn_bwd_reduce", &[R, R, R, R, R, R, RW], |s| {
    gen_bn_reduce(
        s,
        false,
        true,
        include_str!("../../shaders/bn_bwd_reduce.wgsl"),
        "let c = wid.x; let chunk = wid.y; let a = bn_bwd_reduce_thread(c, chunk, lid);",
        "let o = (c * pu(4u) + chunk) * 2u; PART[o] = v1; PART[o + 1u] = v2;",
    )
});
static BWD_FINALIZE: KernelDef = KernelDef::generated("bn_bwd_finalize", &[R, R, R, R, R, RW, RW, RW], |s| {
    gen_bn_reduce(
        s,
        false,
        false,
        include_str!("../../shaders/bn_bwd_finalize.wgsl"),
        "let c = wid.x; let a = bn_bwd_finalize_thread(c, lid);",
        "bn_bwd_finalize_write(c, v1, v2);",
    )
});
static BWD_DX: KernelDef = KernelDef::generated("bn_bwd_dx", &[R, R, R, RW], |s| gen_bn_pointwise(s, true));

/// Chunking of each channel's `m` units (`n · hw` scalar or `n · (hw/4)` vec4): `(chunks, chunk length)`.
fn plan(m: usize, c: usize, vec4: bool) -> (usize, usize) {
    let want = 2048usize.div_ceil(c.max(1));
    let min_per_wg = if vec4 { 256 * 2 } else { 256 * 4 };
    let chunks = want.min(m.div_ceil(min_per_wg)).clamp(1, 65535);
    let len = m.div_ceil(chunks);
    (m.div_ceil(len), len)
}

impl BnDesc {
    /// Validates the sizes and the dtype and returns `(total elements, n · hw)`.
    fn check(&self, ctx: &GpuContext) -> Result<(usize, usize)> {
        super::gemm::check_dtype(ctx, self.dtype, "batch_norm")?;
        let total = prod(&[self.n, self.c, self.hw])?;
        let m = self.n * self.hw;
        shape_error_if!(m == 0 || self.c == 0, format!("batch_norm: empty problem {self:?}"));
        limit_error_if!(
            total >= (1usize << 31) || self.c > 65535,
            format!("batch_norm: {self:?} is too large for one dispatch")
        );
        Ok((total, m))
    }

    fn walk_params(&self, hw_units: usize, m_units: usize, chunks: usize, len: usize) -> Result<Params> {
        push_uz(Params::new(), &[self.c, hw_units, m_units, len, chunks, 256 / hw_units, 256 % hw_units])
    }
}

/// Selects `(workgroup_size, regs)` for the single-dispatch fused BatchNorm kernels, or `None` for split-K.
fn pick_fused(ctx: &GpuContext, m_u: usize, c: usize, chunks: usize, is_bwd: bool) -> Option<(u32, u32)> {
    if is_bwd && ctx.caps().max_storage_buffers < FUSED_BWD_BUFFERS {
        return None;
    }
    let caps = ctx.caps();
    let wg512 = caps.max_workgroup_invocations >= 512 && caps.max_workgroup_size_x >= 512;
    if m_u <= FUSED_MAX_UNITS && (chunks == 1 || c >= 32) {
        if m_u <= 256 * 4 {
            Some((256, 4))
        } else if is_bwd && wg512 && c <= 256 {
            Some((512, 4))
        } else {
            Some((256, 8))
        }
    } else if (m_u <= FUSED_STREAM_MED_UNITS && c >= FUSED_STREAM_MIN_CHANNELS_MED)
        || (m_u <= FUSED_STREAM_MAX_UNITS && c >= FUSED_STREAM_MIN_CHANNELS_LARGE)
    {
        Some((if wg512 { 512 } else { 256 }, 0))
    } else {
        None
    }
}

fn push_strided(p: Params, strided: bool, vals: &[usize]) -> Result<Params> {
    if strided { push_uz(p, vals) } else { Ok(p) }
}

#[allow(clippy::too_many_arguments)]
fn bn_fused_spec(
    act: u32,
    vec: bool,
    running: Option<bool>,
    regs: u32,
    wg: u32,
    half: bool,
    sg: bool,
    strided: bool,
) -> Spec {
    let mut sp = Spec::new().u32("ACT", act).bool("VEC4", vec);
    if let Some(r) = running {
        sp = sp.bool("RUNNING", r);
    }
    spec_opt_flags(sp.u32("REGS", regs).u32("WG", wg).f16(half).subgroups(sg), &[("STRIDED", strided)])
}

/// Dispatches `APPLY` or `BWD_DX` with optional division-free 3D grid and `STRIDED` view parameters.
#[allow(clippy::too_many_arguments)]
fn dispatch_elementwise_pass(
    ctx: &GpuContext,
    def: &'static KernelDef,
    d: &BnDesc,
    (units, hw_u): (usize, usize),
    (act, vec, half, strided): (u32, bool, bool, bool),
    extra_params: &[usize],
    bufs: &[&wgpu::Buffer],
) -> Result<()> {
    let lim = ctx.caps().max_workgroups_per_dim as usize;
    let gx = hw_u.div_ceil(512);
    let grid3d = (gx <= lim && d.c <= lim && d.n <= lim).then_some([gx as u32, d.c as u32, d.n as u32]);
    let spec = spec_opt_flags(
        Spec::new().u32("ACT", act).bool("VEC4", vec).f16(half),
        &[("GRID3D", grid3d.is_some()), ("STRIDED", strided)],
    );
    let k = ctx.kernel(def, spec)?;
    let p = push_strided(Params::new().uz(units)?.uz(d.c)?.uz(hw_u)?, strided, extra_params)?;
    let grid = match grid3d {
        Some(g) => g,
        None => ctx.grid_1d(units as u64, 256)?,
    };
    ctx.dispatch(&k, bufs, &p, grid)
}

/// Train-mode forward: `y = act((x − mean) · invstd · w + b)`, writing `mean` and `invstd` (`[c]` each) and
/// updating `running` if given.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_forward(
    ctx: &GpuContext,
    d: &BnDesc,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    eps: f32,
    running: Option<BnRunning<'_>>,
    y: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    invstd: &wgpu::Buffer,
) -> Result<()> {
    batch_norm_forward_strided(ctx, d, BnView::dense(x, d), w, b, eps, running, y, mean, invstd)
}

fn bn_setup(
    d: &BnDesc,
    total: usize,
    m: usize,
    views: &[BnView<'_>],
) -> (bool, bool, usize, usize, usize, usize, usize, usize) {
    let strided = views.iter().any(|v| !v.is_dense(d));
    let vec = d.hw.is_multiple_of(4)
        && views.iter().all(|v| v.offset.is_multiple_of(4) && v.n_stride.is_multiple_of(4));
    let q = if vec { 4 } else { 1 };
    let (units, hw_u, m_u) = (total / q, d.hw / q, m / q);
    let (chunks, len) = plan(m_u, d.c, vec);
    (strided, vec, q, units, hw_u, m_u, chunks, len)
}

/// Train-mode forward reading `x` from a dense or channel-slice [`BnView`] without copying it first.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_forward_strided(
    ctx: &GpuContext,
    d: &BnDesc,
    x: BnView<'_>,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    eps: f32,
    running: Option<BnRunning<'_>>,
    y: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    invstd: &wgpu::Buffer,
) -> Result<()> {
    let (total, m) = d.check(ctx)?;
    x.validate(d, "batch_norm input")?;
    check_buf(y, total, d.dtype, "batch_norm output")?;
    for (buf, what) in [(w, "weight"), (b, "bias"), (mean, "mean"), (invstd, "invstd")] {
        check_buf(buf, d.c, DType::F32, what)?;
    }
    if let Some(r) = &running {
        check_buf(r.mean, d.c, DType::F32, "running_mean")?;
        check_buf(r.var, d.c, DType::F32, "running_var")?;
    }
    let (strided, vec, q, units, hw_u, m_u, chunks, len) = bn_setup(d, total, m, &[x]);
    let (x_off_u, x_ns_u) = (x.offset / q, x.n_stride / q);
    let (half, sg) = (d.dtype == DType::F16, use_subgroups(ctx));
    let mom = running.as_ref().map_or(0.0, |r| r.momentum);
    let unbias = if m > 1 { m as f64 / (m as f64 - 1.0) } else { 1.0 };
    // Both slots are writable, and WebGPU rejects one buffer bound to both.
    let spare = running.is_none().then(|| ctx.alloc(DType::F32.bytes(1))).transpose()?;
    let unused = spare.as_ref().map_or(ctx.dummy(), |s| s.raw());
    let (rm, rv) = running.as_ref().map_or((ctx.dummy(), unused), |r| (r.mean, r.var));

    if let Some((wg, regs)) = pick_fused(ctx, m_u, d.c, chunks, false) {
        let k = ctx.kernel(
            &FUSED_FWD,
            bn_fused_spec(d.act.code(), vec, Some(running.is_some()), regs, wg, half, sg, strided),
        )?;
        let wgz = wg as usize;
        let p = push_f(
            push_uz(Params::new(), &[d.c, hw_u, m_u, x_off_u, x_ns_u, wgz / hw_u, wgz % hw_u])?,
            &[eps, 1.0 - mom, mom, mom * unbias as f32],
        );
        return ctx.dispatch(&k, &[x.buf, w, b, y, mean, invstd, rm, rv], &p, [d.c as u32, 1, 1]);
    }

    if let Some(bands) = Bands::plan(d, m_u, 2, FWD_WHOLE_BYTES) {
        // One `(count, mean, M2)` per part, then one anchor per channel.
        let anchors = prod(&[d.c, bands.parts(), 3])?;
        let part = ctx.alloc(DType::F32.bytes(anchors + d.c))?;
        let spec = spec_opt_flags(
            Spec::new().u32("ACT", d.act.code()).bool("VEC4", vec).f16(half).subgroups(sg),
            &[("STRIDED", strided)],
        );
        let k = ctx.kernel(&banded::FWD, spec)?;
        let p = push_uz(Params::new(), &[d.c, hw_u, m_u, x_off_u, x_ns_u, 256 / hw_u, 256 % hw_u])?.f(eps);
        bands.run(d.c, p, &[], |p, grid| ctx.dispatch(&k, &[x.buf, w, b, part.raw(), y], p, grid))?;
        let k =
            ctx.kernel(&banded::FWD_STATS, Spec::new().bool("RUNNING", running.is_some()).subgroups(sg))?;
        let p = push_f(Params::new().uz(bands.parts())?, &[eps, 1.0 - mom, mom, mom * unbias as f32]);
        let p = p.uz(anchors)?;
        return ctx.dispatch(&k, &[part.raw(), mean, invstd, rm, rv], &p, [d.c as u32, 1, 1]);
    }

    let part = ctx.alloc(DType::F32.bytes(prod(&[d.c, chunks, 3])?))?;
    let coef = ctx.alloc(DType::F32.bytes(4 * d.c))?;
    let k = ctx.kernel(
        &STATS,
        spec_opt_flags(
            Spec::new().u32("ACT", 0).bool("VEC4", vec).f16(half).subgroups(sg),
            &[("STRIDED", strided)],
        ),
    )?;
    let p = push_strided(d.walk_params(hw_u, m_u, chunks, len)?, strided, &[x_off_u, x_ns_u])?;
    ctx.dispatch(&k, &[x.buf, part.raw()], &p, [d.c as u32, chunks as u32, 1])?;

    let k =
        ctx.kernel(&FINALIZE, Spec::new().u32("ACT", 0).bool("RUNNING", running.is_some()).subgroups(sg))?;
    let p = Params::new().uz(d.c)?.uz(chunks)?.f(eps).f(1.0 - mom).f(mom).f(mom * unbias as f32);
    ctx.dispatch(&k, &[part.raw(), w, b, mean, invstd, coef.raw(), rm, rv], &p, [d.c as u32, 1, 1])?;

    dispatch_elementwise_pass(
        ctx,
        &APPLY,
        d,
        (units, hw_u),
        (d.act.code(), vec, half, strided),
        &[x_off_u, x_ns_u],
        &[x.buf, coef.raw(), y],
    )
}

/// Backward of [`batch_norm_forward`]: `dx` (like `x`), `dw` and `db` (`[c]`) from the output gradient `g`
/// and the forward's `mean` / `invstd`.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_backward(
    ctx: &GpuContext,
    d: &BnDesc,
    x: &wgpu::Buffer,
    g: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    invstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dw: &wgpu::Buffer,
    db: &wgpu::Buffer,
) -> Result<()> {
    batch_norm_backward_strided(
        ctx,
        d,
        BnView::dense(x, d),
        BnView::dense(g, d),
        w,
        b,
        mean,
        invstd,
        dx,
        dw,
        db,
    )
}

/// Backward of [`batch_norm_forward`] reading `x` and `g` from dense or channel-slice [`BnView`]s without
/// pre-copying non-contiguous slices.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_backward_strided(
    ctx: &GpuContext,
    d: &BnDesc,
    x: BnView<'_>,
    g: BnView<'_>,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    invstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dw: &wgpu::Buffer,
    db: &wgpu::Buffer,
) -> Result<()> {
    let (total, m) = d.check(ctx)?;
    x.validate(d, "batch_norm input")?;
    g.validate(d, "batch_norm output gradient")?;
    check_buf(dx, total, d.dtype, "batch_norm input gradient")?;
    for (buf, what) in
        [(w, "weight"), (b, "bias"), (mean, "mean"), (invstd, "invstd"), (dw, "dw"), (db, "db")]
    {
        check_buf(buf, d.c, DType::F32, what)?;
    }
    let (strided, vec, q, units, hw_u, m_u, chunks, len) = bn_setup(d, total, m, &[x, g]);
    let views = [x.offset / q, x.n_stride / q, g.offset / q, g.n_stride / q];
    let (act, half, sg, inv_m) =
        (d.act.code(), d.dtype == DType::F16, use_subgroups(ctx), (1.0 / m as f64) as f32);

    let fused = pick_fused(ctx, m_u, d.c, chunks, true);
    // The register-cached tier reads its operands once, so only the others gain from bands.
    if fused.is_none_or(|(_, regs)| regs == 0)
        && let Some(bands) = Bands::plan(d, m_u, 3, BWD_WHOLE_BYTES)
    {
        let part = ctx.alloc(DType::F32.bytes(prod(&[d.c, bands.parts(), 2])?))?;
        let spec = spec_opt_flags(
            Spec::new().u32("ACT", act).bool("VEC4", vec).f16(half).subgroups(sg),
            &[("STRIDED", strided)],
        );
        let k = ctx.kernel(&banded::BWD, spec)?;
        let p =
            push_uz(Params::new(), &[d.c, hw_u, m_u, views[0], views[1], 256 / hw_u, 256 % hw_u])?.f(inv_m);
        bands.run(d.c, p, &views[2..], |p, grid| {
            ctx.dispatch(&k, &[x.buf, g.buf, mean, invstd, w, b, part.raw(), dx], p, grid)
        })?;
        let k = ctx.kernel(&banded::BWD_SUMS, Spec::new().subgroups(sg))?;
        return ctx.dispatch(
            &k,
            &[part.raw(), dw, db],
            &Params::new().uz(bands.parts())?,
            [d.c as u32, 1, 1],
        );
    }

    if let Some((wg, regs)) = fused {
        let k = ctx.kernel(&FUSED_BWD, bn_fused_spec(act, vec, None, regs, wg, half, sg, strided))?;
        let wgz = wg as usize;
        let p = push_strided(
            Params::new().uz(d.c)?.uz(hw_u)?.uz(m_u)?.f(inv_m).at(5).uz(wgz / hw_u)?.uz(wgz % hw_u)?,
            strided,
            &views,
        )?;
        return ctx.dispatch(&k, &[x.buf, g.buf, mean, invstd, w, b, dx, dw, db], &p, [d.c as u32, 1, 1]);
    }

    let part = ctx.alloc(DType::F32.bytes(prod(&[d.c, chunks, 2])?))?;
    let coef = ctx.alloc(DType::F32.bytes(6 * d.c))?;

    let k = ctx.kernel(
        &BWD_REDUCE,
        spec_opt_flags(
            Spec::new().u32("ACT", act).bool("VEC4", vec).f16(half).subgroups(sg),
            &[("STRIDED", strided)],
        ),
    )?;
    let p = push_strided(d.walk_params(hw_u, m_u, chunks, len)?, strided, &views)?;
    ctx.dispatch(&k, &[x.buf, g.buf, mean, invstd, w, b, part.raw()], &p, [d.c as u32, chunks as u32, 1])?;

    let k = ctx.kernel(&BWD_FINALIZE, Spec::new().u32("ACT", 0).subgroups(sg))?;
    let p = Params::new().uz(d.c)?.uz(chunks)?.f(inv_m);
    ctx.dispatch(&k, &[part.raw(), mean, invstd, w, b, dw, db, coef.raw()], &p, [d.c as u32, 1, 1])?;

    dispatch_elementwise_pass(
        ctx,
        &BWD_DX,
        d,
        (units, hw_u),
        (act, vec, half, strided),
        &views,
        &[x.buf, g.buf, coef.raw(), dx],
    )
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &STATS,
    &FINALIZE,
    &APPLY,
    &FUSED_FWD,
    &BWD_REDUCE,
    &BWD_FINALIZE,
    &BWD_DX,
    &FUSED_BWD,
    &banded::FWD,
    &banded::BWD,
    &banded::FWD_STATS,
    &banded::BWD_SUMS,
];
