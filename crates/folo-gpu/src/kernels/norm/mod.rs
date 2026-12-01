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
//! - **Three-dispatch split-K** (larger planes or narrower `C`):
//!   - Forward: `bn_stats` -> `bn_finalize` -> `bn_apply` (division-free 2-units/thread 3D grid when supported).
//!   - Backward: `bn_bwd_reduce` -> `bn_bwd_finalize` -> `bn_bwd_dx`.
//!
//! All three tiers support zero-copy channel-slice views (`STRIDED` specialization via [`BnView`]). Reductions
//! use 32-wide subgroup operations when supported on native hardware, or a portable shared-memory tree fallback.

mod fused;

#[cfg(test)]
pub(crate) use super::FORCE_NO_SUBGROUPS;
use super::{WGSL_CHAN_MERGE, check_buf, prod, use_subgroups, vec_prelude_for, wg_chan_reduce};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};
pub(crate) use fused::fused_fits;
use fused::{
    FUSED_BWD, FUSED_BWD_BUFFERS, FUSED_FWD, FUSED_MAX_UNITS, FUSED_STREAM_MAX_UNITS, FUSED_STREAM_MED_UNITS,
    FUSED_STREAM_MIN_CHANNELS_LARGE, FUSED_STREAM_MIN_CHANNELS_MED, push_main_hdr, push_wg_sum2,
};

pub(super) const COMMON: &str = include_str!("../../shaders/bn_common.wgsl");

/// Emits a 256-thread Welford/Chan reduction `main` for `bn_stats` / `bn_finalize`.
fn gen_welford_main(sg: bool, setup: &str, write: &str) -> String {
    let sh_n = if sg { 8 } else { 256 };
    let mut s = format!(
        "{WGSL_CHAN_MERGE}\
         var<workgroup> wn: array<f32, {sh_n}>;\nvar<workgroup> wm: array<f32, {sh_n}>;\nvar<workgroup> wq: array<f32, {sh_n}>;\n"
    );
    push_main_hdr(&mut s, 256, sg);
    s.push_str(setup);
    s.push('\n');
    s.push_str(&wg_chan_reduce(256, sg, "t", write));
    s.push_str("}\n");
    s
}

/// Emits a 256-thread 2-value sum reduction `main` for `bn_bwd_reduce` / `bn_bwd_finalize`.
fn gen_sum2_main(sg: bool, setup: &str, write: &str) -> String {
    let sh_n = if sg { 8 } else { 256 };
    let mut s = format!("var<workgroup> s1: array<f32, {sh_n}>;\nvar<workgroup> s2: array<f32, {sh_n}>;\n");
    push_main_hdr(&mut s, 256, sg);
    s.push_str(setup);
    s.push('\n');
    push_wg_sum2(&mut s, 256, sg, "a.x", "a.y", false, write);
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
        if self.n_stride < image {
            return Err(shape_err(format!("{what}: batch stride {} < image size {image}", self.n_stride)));
        }
        let span = (d.n - 1)
            .checked_mul(self.n_stride)
            .and_then(|s| s.checked_add(image))
            .and_then(|s| s.checked_add(self.offset))
            .ok_or_else(|| GpuError::Limit(format!("{what}: strided span overflows usize")))?;
        if span >= (1usize << 31) {
            return Err(GpuError::Limit(format!("{what}: strided span {span} exceeds 31-bit indexing")));
        }
        check_buf(self.buf, span, d.dtype, what)
    }
}

fn gen_stats(spec: &Spec) -> String {
    let main = gen_welford_main(
        spec.is_subgroups(),
        "let c = wid.x; let chunk = wid.y; let t = bn_stats_thread(c, chunk, lid);",
        "let o = (c * pu(4u) + chunk) * 3u; PART[o] = acc.x; PART[o + 1u] = acc.y; PART[o + 2u] = acc.z;",
    );
    format!(
        "{}const IS_STRIDED: bool = {};\n{COMMON}{}{main}",
        vec_prelude_for(spec),
        spec.get_bool("STRIDED"),
        include_str!("../../shaders/bn_stats.wgsl"),
    )
}

fn gen_finalize(spec: &Spec) -> String {
    let main = gen_welford_main(
        spec.is_subgroups(),
        "let c = wid.x; let t = bn_finalize_thread(c, lid);",
        "bn_finalize_write(c, acc.x, acc.y, acc.z);",
    );
    format!("{COMMON}{}{main}", include_str!("../../shaders/bn_finalize.wgsl"))
}

fn gen_grid3d_pass(spec: &Spec, body: &str) -> String {
    format!(
        "{}const USE_GRID3D: bool = {};\nconst IS_STRIDED: bool = {};\n{COMMON}{body}",
        vec_prelude_for(spec),
        spec.get_bool("GRID3D"),
        spec.get_bool("STRIDED"),
    )
}

fn gen_bwd_reduce(spec: &Spec) -> String {
    let main = gen_sum2_main(
        spec.is_subgroups(),
        "let c = wid.x; let chunk = wid.y; let a = bn_bwd_reduce_thread(c, chunk, lid);",
        "let o = (c * pu(4u) + chunk) * 2u; PART[o] = v1; PART[o + 1u] = v2;",
    );
    format!(
        "{}const IS_STRIDED: bool = {};\n{COMMON}{}{main}",
        vec_prelude_for(spec),
        spec.get_bool("STRIDED"),
        include_str!("../../shaders/bn_bwd_reduce.wgsl"),
    )
}

fn gen_bwd_finalize(spec: &Spec) -> String {
    let main = gen_sum2_main(
        spec.is_subgroups(),
        "let c = wid.x; let a = bn_bwd_finalize_thread(c, lid);",
        "bn_bwd_finalize_write(c, v1, v2);",
    );
    format!("{COMMON}{}{main}", include_str!("../../shaders/bn_bwd_finalize.wgsl"))
}

use Access::{Read as R, ReadWrite as RW};

static STATS: KernelDef =
    KernelDef { name: "bn_stats", storage: &[R, RW], source: Source::Generated(gen_stats) };
static FINALIZE: KernelDef = KernelDef {
    name: "bn_finalize",
    storage: &[R, R, R, RW, RW, RW, RW, RW],
    source: Source::Generated(gen_finalize),
};
static APPLY: KernelDef = KernelDef {
    name: "bn_apply",
    storage: &[R, R, RW],
    source: Source::Generated(|s| gen_grid3d_pass(s, include_str!("../../shaders/bn_apply.wgsl"))),
};
static BWD_REDUCE: KernelDef = KernelDef {
    name: "bn_bwd_reduce",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(gen_bwd_reduce),
};
static BWD_FINALIZE: KernelDef = KernelDef {
    name: "bn_bwd_finalize",
    storage: &[R, R, R, R, R, RW, RW, RW],
    source: Source::Generated(gen_bwd_finalize),
};
static BWD_DX: KernelDef = KernelDef {
    name: "bn_bwd_dx",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| gen_grid3d_pass(s, include_str!("../../shaders/bn_bwd_dx.wgsl"))),
};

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
        if m == 0 || self.c == 0 {
            return Err(shape_err(format!("batch_norm: empty problem {self:?}")));
        }
        if total >= (1usize << 31) || self.c > 65535 {
            return Err(GpuError::Limit(format!("batch_norm: {self:?} is too large for one dispatch")));
        }
        Ok((total, m))
    }

    fn walk_params(&self, hw_units: usize, m_units: usize, chunks: usize, len: usize) -> Result<Params> {
        Params::new()
            .uz(self.c)?
            .uz(hw_units)?
            .uz(m_units)?
            .uz(len)?
            .uz(chunks)?
            .uz(256 / hw_units)?
            .uz(256 % hw_units)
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

fn with_flag(spec: Spec, name: &'static str, cond: bool) -> Spec {
    if cond { spec.bool(name, true) } else { spec }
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
    let spec = with_flag(
        with_flag(Spec::new().u32("ACT", act).bool("VEC4", vec).f16(half), "GRID3D", grid3d.is_some()),
        "STRIDED",
        strided,
    );
    let k = ctx.kernel(def, spec)?;
    let mut p = Params::new().uz(units)?.uz(d.c)?.uz(hw_u)?;
    if strided {
        for &v in extra_params {
            p = p.uz(v)?;
        }
    }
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
    let strided = !x.is_dense(d);
    let vec = d.hw.is_multiple_of(4) && x.offset.is_multiple_of(4) && x.n_stride.is_multiple_of(4);
    let q = if vec { 4 } else { 1 };
    let (units, hw_u, m_u) = (total / q, d.hw / q, m / q);
    let (x_off_u, x_ns_u) = (x.offset / q, x.n_stride / q);
    let (chunks, len) = plan(m_u, d.c, vec);
    let half = d.dtype == DType::F16;
    let sg = use_subgroups(ctx);
    let mom = running.as_ref().map_or(0.0, |r| r.momentum);
    let unbias = if m > 1 { m as f64 / (m as f64 - 1.0) } else { 1.0 };
    let (rm, rv) = running.as_ref().map_or((ctx.dummy(), ctx.dummy()), |r| (r.mean, r.var));

    if let Some((wg, regs)) = pick_fused(ctx, m_u, d.c, chunks, false) {
        let spec = with_flag(
            Spec::new()
                .u32("ACT", d.act.code())
                .bool("VEC4", vec)
                .bool("RUNNING", running.is_some())
                .u32("REGS", regs)
                .u32("WG", wg)
                .f16(half)
                .subgroups(sg),
            "STRIDED",
            strided,
        );
        let k = ctx.kernel(&FUSED_FWD, spec)?;
        let wgz = wg as usize;
        let p = Params::new()
            .uz(d.c)?
            .uz(hw_u)?
            .uz(m_u)?
            .uz(x_off_u)?
            .uz(x_ns_u)?
            .uz(wgz / hw_u)?
            .uz(wgz % hw_u)?
            .f(eps)
            .f(1.0 - mom)
            .f(mom)
            .f(mom * unbias as f32);
        return ctx.dispatch(&k, &[x.buf, w, b, y, mean, invstd, rm, rv], &p, [d.c as u32, 1, 1]);
    }

    let part = ctx.alloc(DType::F32.bytes(prod(&[d.c, chunks, 3])?))?;
    let coef = ctx.alloc(DType::F32.bytes(4 * d.c))?;

    let k = ctx.kernel(
        &STATS,
        with_flag(Spec::new().u32("ACT", 0).bool("VEC4", vec).f16(half).subgroups(sg), "STRIDED", strided),
    )?;
    let mut p = d.walk_params(hw_u, m_u, chunks, len)?;
    if strided {
        p = p.uz(x_off_u)?.uz(x_ns_u)?;
    }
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
    let strided = !x.is_dense(d) || !g.is_dense(d);
    let vec = d.hw.is_multiple_of(4)
        && [x.offset, x.n_stride, g.offset, g.n_stride].iter().all(|v| v.is_multiple_of(4));
    let q = if vec { 4 } else { 1 };
    let (units, hw_u, m_u) = (total / q, d.hw / q, m / q);
    let views = [x.offset / q, x.n_stride / q, g.offset / q, g.n_stride / q];
    let (chunks, len) = plan(m_u, d.c, vec);
    let act = d.act.code();
    let half = d.dtype == DType::F16;
    let sg = use_subgroups(ctx);
    let inv_m = (1.0 / m as f64) as f32;

    if let Some((wg, regs)) = pick_fused(ctx, m_u, d.c, chunks, true) {
        let spec = with_flag(
            Spec::new()
                .u32("ACT", act)
                .bool("VEC4", vec)
                .u32("REGS", regs)
                .u32("WG", wg)
                .f16(half)
                .subgroups(sg),
            "STRIDED",
            strided,
        );
        let k = ctx.kernel(&FUSED_BWD, spec)?;
        let wgz = wg as usize;
        let mut p = Params::new().uz(d.c)?.uz(hw_u)?.uz(m_u)?.f(inv_m).at(5).uz(wgz / hw_u)?.uz(wgz % hw_u)?;
        if strided {
            for v in views {
                p = p.uz(v)?;
            }
        }
        return ctx.dispatch(&k, &[x.buf, g.buf, mean, invstd, w, b, dx, dw, db], &p, [d.c as u32, 1, 1]);
    }

    let part = ctx.alloc(DType::F32.bytes(prod(&[d.c, chunks, 2])?))?;
    let coef = ctx.alloc(DType::F32.bytes(6 * d.c))?;

    let k = ctx.kernel(
        &BWD_REDUCE,
        with_flag(Spec::new().u32("ACT", act).bool("VEC4", vec).f16(half).subgroups(sg), "STRIDED", strided),
    )?;
    let mut p = d.walk_params(hw_u, m_u, chunks, len)?;
    if strided {
        for v in views {
            p = p.uz(v)?;
        }
    }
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
pub(crate) static DEFS: &[&KernelDef] =
    &[&STATS, &FINALIZE, &APPLY, &FUSED_FWD, &BWD_REDUCE, &BWD_FINALIZE, &BWD_DX, &FUSED_BWD];
