//! LayerNorm over the channels of `[B, C, N]` planes that writes `[B, N, C]` tokens (`norm_planes_fwd`), and its
//! backward (`norm_planes_bwd`).
//!
//! A ConvNeXt block normalizes the output of a convolution and hands it to a linear layer. As separate steps that is
//! a transpose, a cast to F32, the LayerNorm and a cast to F16, and each of them writes the whole feature map. Here
//! one pass reads the planes and writes the tokens.
//!
//! Each 32-wide subgroup takes four neighbouring positions of all channels. Four neighbouring positions of a channel
//! are one stored `vec4`, so the lanes of a vector are different tokens, and one `subgroupAdd` of a vector sums four
//! tokens. A lane holds [`MAX_COLS`] blocks of 4 channels × 4 positions at most and transposes them in registers.
//! There is no barrier and no workgroup memory.
//!
//! A subgroup of the backward takes four such groups in a row. Written one group at a time, the 8 bytes of each lane
//! land in planes that are far apart, and that costs more than all the rest of the kernel. So four neighbouring lanes
//! first exchange their values, and then write 32 neighbouring bytes together.
//!
//! The statistics follow `layer_norm_warp_f16_fwd.wgsl`: they rely on F16 inputs, whose F32 sums need no rescaling.
//! Callers keep the separate steps for F32 planes, without 32-wide subgroups, and for sizes that are no multiple of 4.

use super::residual::vec4_io;
use super::{check_eps, check_param_buf};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    check_storage_buf, check_u32_span, emit_binds, prod, push_uz, spec_opt_flags, split_sum, use_subgroups,
    wg_entry,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Most blocks of 4×4 values that one lane holds: `C <= 1024`.
pub(crate) const MAX_COLS: usize = 8;
/// Subgroups of a forward workgroup, which together read 32 neighbouring positions of every channel.
const FWD_WARPS: u32 = 8;
/// Subgroups to aim for in a backward: enough to keep the memory busy, few enough that the partial sums stay small.
const TARGET_SUBGROUPS: usize = 512;
/// Below this `eps` the ordinary LayerNorm also rescales tiny variances.
const MIN_EPS: f32 = 1e-30;

static NORM_PLANES_FWD: KernelDef =
    KernelDef::generated("norm_planes_fwd", &[R, R, R, RW, RW], gen_norm_planes_fwd);
static NORM_PLANES_BWD: KernelDef =
    KernelDef::generated("norm_planes_bwd", &[R, R, R, R, RW, RW, RW], gen_norm_planes_bwd);

pub(super) static PLANES_DEFS: &[&KernelDef] = &[&NORM_PLANES_FWD, &NORM_PLANES_BWD];

/// `[batch, channels, positions]` planes of F16 values.
#[derive(Clone, Copy, Debug)]
pub struct Planes {
    /// Images.
    pub batch: usize,
    /// Channels, the normalized dimension.
    pub channels: usize,
    /// Positions of a plane, `H · W`.
    pub positions: usize,
}

impl Planes {
    fn elems(&self) -> Result<usize> {
        prod(&[self.batch, self.channels, self.positions])
    }

    /// F32 values of the statistics that the backward needs: mean and inverse deviation of every token.
    pub fn stats_len(&self) -> usize {
        self.batch * self.positions * 2
    }

    /// Whether these kernels can normalize the planes on this adapter. The caller checks the storage buffers (5 for
    /// the forward, 7 for the backward) and their sizes.
    pub fn fit(&self, ctx: &GpuContext, eps: f32) -> bool {
        let sizes = [self.batch, self.channels, self.positions];
        sizes.iter().all(|&n| n > 0)
            && self.channels.is_multiple_of(4)
            && self.positions.is_multiple_of(4)
            && (self.channels / 4).div_ceil(32) <= MAX_COLS
            && eps.is_finite()
            && eps >= MIN_EPS
            && ctx.caps().shader_f16
            && use_subgroups(ctx)
            && self.elems().is_ok_and(|n| u32::try_from(n).is_ok())
    }

    /// Groups of four neighbouring positions over all images, positions of one plane in `vec4`s, and channels in
    /// `vec4`s.
    fn units(&self) -> [usize; 3] {
        [self.batch * self.positions / 4, self.positions / 4, self.channels / 4]
    }
}

/// Repeats every line with a `#` for each of the `cols` blocks of a lane and every line with an `@` for the four rows
/// of a block.
fn repeat(src: &str, cols: u32) -> String {
    let mut out = String::with_capacity(src.len() * 4);
    for line in src.lines() {
        for c in 0..if line.contains('#') { cols } else { 1 } {
            for j in 0..if line.contains('@') { 4 } else { 1 } {
                out.push_str(&line.replace('#', &c.to_string()).replace('@', &j.to_string()));
                out.push('\n');
            }
        }
    }
    out
}

fn io(s: &Spec, types: &[(&str, &str, Option<&str>, &str)]) -> String {
    types.iter().map(|&(ty, load, store, key)| vec4_io(ty, load, store, s.get_bool(key), true)).collect()
}

fn gen_norm_planes_fwd(s: &Spec) -> String {
    let warps = s.get_u32("WARPS", FWD_WARPS);
    let body = repeat(
        "fn planes_fwd(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20 let quad = (wid.y * nwg.x + wid.x) * WARPS + min(sgid, WARPS - 1u);\n\
         \x20 let live = quad < pu(0u); let n4 = pu(1u); let units = pu(2u);\n\
         \x20 let inv_c = pf(3u); let eps = vec4<f32>(pf(4u));\n\
         \x20 let src = quad / n4 * units * 4u * n4 + quad % n4; let dst = quad * 4u * units;\n\
         \x20 let u# = lane + #u * 32u; let on# = live && u# < units; let a# = select(0u, src + u# * 4u * n4, on#);\n\
         \x20 let x#_@ = select(vec4<f32>(0.0), VX(X[a# + @u * n4]), on#);\n\
         \x20 let first = subgroupBroadcastFirst(x0_0);\n\
         \x20 var s = vec4<f32>(0.0);\n\
         \x20 if (on#) { s += (x#_0 - first) + (x#_1 - first) + (x#_2 - first) + (x#_3 - first); }\n\
         \x20 let mean = first + subgroupAdd(s) * inv_c;\n\
         \x20 var q = vec4<f32>(0.0);\n\
         \x20 if (on#) { let a = x#_0 - mean; let b = x#_1 - mean; let c = x#_2 - mean; let d = x#_3 - mean; q += a * a + b * b + c * c + d * d; }\n\
         \x20 let rstd = inverseSqrt(subgroupAdd(q) * inv_c + eps);\n\
         \x20 if (STATS && live && lane == 0u) { ST[quad * 2u] = mean; ST[quad * 2u + 1u] = rstd; }\n\
         \x20 if (on#) { planes_out(x#_0, x#_1, x#_2, x#_3, mean, rstd, u#, dst + u#, units); }\n\
         }\n",
        s.get_u32("COLS", 1),
    );
    format!(
        "const WARPS: u32 = {warps}u;\n{}{}\
         fn planes_out(x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>, mean: vec4<f32>, rstd: vec4<f32>, u: u32, at: u32, units: u32) {{\n\
         \x20 var w = vec4<f32>(1.0); if (HAS_W) {{ w = VW(W[u]); }} var b = vec4<f32>(0.0); if (HAS_B) {{ b = VB(B[u]); }}\n\
         \x20 let y0 = (x0 - mean) * rstd * w.x + b.x; let y1 = (x1 - mean) * rstd * w.y + b.y;\n\
         \x20 let y2 = (x2 - mean) * rstd * w.z + b.z; let y3 = (x3 - mean) * rstd * w.w + b.w;\n{}}}\n{body}{}",
        io(s, &[("EX", "VX", None, "X_F16"), ("EW", "VW", None, "W_F16"), ("EB", "VB", None, "B_F16")]),
        io(s, &[("EY", "VY", Some("YOUT"), "Y_F16")])
            + &emit_binds(&[("X", "EX"), ("W", "EW"), ("B", "EB")], &[("Y", "EY"), ("ST", "vec4<f32>")]),
        repeat("  Y[at + @u * units] = YOUT(vec4<f32>(y0[@], y1[@], y2[@], y3[@]));\n", 1),
        wg_entry(warps * 32, "planes_fwd", true),
    )
}

fn gen_norm_planes_bwd(s: &Spec) -> String {
    let cols = s.get_u32("COLS", 1);
    let start = repeat(
        "fn planes_bwd(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20 let part = (wid.y * nwg.x + wid.x) * 2u + min(sgid, 1u);\n\
         \x20 let quads = pu(0u); let n4 = pu(1u); let units = pu(2u); let inv_c = pf(5u);\n\
         \x20 let live = part < pu(3u); let out = part * units; let l4 = lane & 3u;\n\
         \x20 let u# = lane + #u * 32u; let in# = live && u# < units;\n\
         \x20 var w# = vec4<f32>(1.0); if (HAS_W && in#) { w# = VW(W[u#]); }\n\
         \x20 var aw# = vec4<f32>(0.0); var ab# = vec4<f32>(0.0);\n\
         \x20 for (var k = 0u; k < pu(4u); k += 1u) {\n\
         \x20   let first = (k * pu(3u) + part) * 4u;\n",
        cols,
    );
    let quad = repeat(
        "    var d#_$_@: vec4<f32>;\n\
         \x20   {\n\
         \x20     let on = live && first + $u < quads; let quad = select(0u, first + $u, on);\n\
         \x20     let src = quad / n4 * units * 4u * n4 + quad % n4; let tok = quad * 4u * units;\n\
         \x20     let mean = ST[quad * 2u]; let rstd = ST[quad * 2u + 1u];\n\
         \x20     let on# = on && in#; let a# = select(0u, src + u# * 4u * n4, on#); let t# = select(0u, tok + u#, on#);\n\
         \x20     let x#_@ = VX(X[a# + @u * n4]); let r#_@ = VG(G[t# + @u * units]);\n\
         \x20     let g#_@ = select(vec4<f32>(0.0), vec4<f32>(r#_0[@], r#_1[@], r#_2[@], r#_3[@]), on#);\n\
         \x20     let h#_@ = select(vec4<f32>(0.0), (x#_@ - mean) * rstd, on#); let v#_@ = g#_@ * w#[@];\n\
         \x20     var gh = vec4<f32>(0.0); var sg = vec4<f32>(0.0); var sh = vec4<f32>(0.0);\n\
         \x20     gh += v#_0 * h#_0 + v#_1 * h#_1 + v#_2 * h#_2 + v#_3 * h#_3;\n\
         \x20     sg += v#_0 + v#_1 + v#_2 + v#_3; sh += h#_0 + h#_1 + h#_2 + h#_3;\n\
         \x20     let c2 = subgroupAdd(gh) * inv_c;\n\
         \x20     let c1 = subgroupAdd(sg) * inv_c - subgroupAdd(sh) * inv_c * c2;\n\
         \x20     d#_$_@ = rstd * (v#_@ - (c1 + h#_@ * c2));\n\
         \x20     aw# += vec4<f32>(dot(g#_0, h#_0), dot(g#_1, h#_1), dot(g#_2, h#_2), dot(g#_3, h#_3));\n\
         \x20     ab# += (vec4<f32>(g#_0.x, g#_1.x, g#_2.x, g#_3.x) + vec4<f32>(g#_0.y, g#_1.y, g#_2.y, g#_3.y)) + (vec4<f32>(g#_0.z, g#_1.z, g#_2.z, g#_3.z) + vec4<f32>(g#_0.w, g#_1.w, g#_2.w, g#_3.w));\n\
         \x20   }\n",
        cols,
    );
    let quads: String = (0..4).map(|q: u32| quad.replace('$', &q.to_string())).collect();
    // Lane `l4` of four neighbours now holds four quads of its own channels. It swaps them for quad `l4` of the
    // channels of all four, so that the four lanes write 32 neighbouring bytes.
    let end = repeat(
        "    swap1(&d#_0_@, &d#_1_@, (lane & 1u) != 0u); swap1(&d#_2_@, &d#_3_@, (lane & 1u) != 0u);\n\
         \x20   swap2(&d#_0_@, &d#_2_@, (lane & 2u) != 0u); swap2(&d#_1_@, &d#_3_@, (lane & 2u) != 0u);\n\
         \x20   let mine = live && first + l4 < quads; let to = select(0u, first + l4, mine);\n\
         \x20   let dst = to / n4 * units * 4u * n4 + to % n4;\n\
         \x20   let o#_@ = u# - l4 + @u; let e#_@ = dst + o#_@ * 4u * n4;\n\
         \x20   if (mine && o#_@ < units) { DX[e#_@] = XOUT(d#_@_0); DX[e#_@ + n4] = XOUT(d#_@_1); DX[e#_@ + 2u * n4] = XOUT(d#_@_2); DX[e#_@ + 3u * n4] = XOUT(d#_@_3); }\n\
         \x20 }\n\
         \x20 if (in#) { PART_W[out + u#] = aw#; PART_B[out + u#] = ab#; }\n\
         }\n",
        cols,
    );
    let swap = |bit: u32| {
        format!(
            "fn swap{bit}(a: ptr<function, vec4<f32>>, b: ptr<function, vec4<f32>>, high: bool) {{\n\
             \x20 let y = subgroupShuffleXor(select(*b, *a, high), {bit}u); *a = select(*a, y, high); *b = select(y, *b, high);\n}}\n"
        )
    };
    format!(
        "{}{}{}{}{start}{quads}{end}{}",
        io(
            s,
            &[("EX", "VX", Some("XOUT"), "X_F16"), ("EG", "VG", None, "G_F16"), ("EW", "VW", None, "W_F16")]
        ),
        emit_binds(
            &[("X", "EX"), ("G", "EG"), ("W", "EW"), ("ST", "vec4<f32>")],
            &[("DX", "EX"), ("PART_W", "vec4<f32>"), ("PART_B", "vec4<f32>")],
        ),
        swap(1),
        swap(2),
        wg_entry(64, "planes_bwd", true),
    )
}

/// The subgroups of the backward, and the blocks of 16 neighbouring positions that each of them walks.
fn bwd_split(quads: usize) -> (usize, usize) {
    let blocks = quads.div_ceil(4);
    let steps = blocks.div_ceil(TARGET_SUBGROUPS).max(1);
    (blocks.div_ceil(steps), steps)
}

/// F32 values in each of the two buffers of partial parameter gradients.
pub fn planes_split_values(p: &Planes) -> usize {
    bwd_split(p.units()[0]).0 * p.channels
}

/// `y[b, n, :] = LayerNorm(x[b, :, n]) · weight + bias` for F16 planes `x` and dense tokens `y`. `stats` keeps what the
/// backward needs. The caller has checked [`Planes::fit`].
#[allow(clippy::too_many_arguments)]
pub fn norm_planes_forward(
    ctx: &GpuContext,
    p: &Planes,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    y: (&wgpu::Buffer, DType),
    stats: Option<&wgpu::Buffer>,
    eps: f32,
) -> Result<()> {
    const OP: &str = "norm_planes_forward";
    check_dtype(ctx, y.1, OP)?;
    check_eps(eps, OP)?;
    let n = p.elems()?;
    check_storage_buf(x, n, DType::F16, OP)?;
    check_storage_buf(y.0, n, y.1, OP)?;
    for param in [weight, bias] {
        check_param_buf(ctx, param, p.channels, DType::F16, OP)?;
    }
    if let Some(st) = stats {
        check_storage_buf(st, p.stats_len(), DType::F32, OP)?;
    }
    let [quads, n4, units] = p.units();
    let half = |t: Option<(&wgpu::Buffer, DType)>| t.is_some_and(|(_, dt)| dt == DType::F16);
    let spec = Spec::new()
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("STATS", stats.is_some())
        .u32("COLS", units.div_ceil(32) as u32)
        .bool("X_F16", true)
        .f16(true)
        .subgroups(true);
    let flags = [("Y_F16", y.1 == DType::F16), ("W_F16", half(weight)), ("B_F16", half(bias))];
    let k = ctx.kernel(&NORM_PLANES_FWD, spec_opt_flags(spec, &flags))?;
    let params = push_uz(Params::new(), &[quads, n4, units])?.f((1.0 / p.channels as f64) as f32).f(eps);
    // An unused read-write binding still needs a buffer of its own.
    let scratch = stats.is_none().then(|| ctx.alloc(16)).transpose()?;
    let st = stats.unwrap_or_else(|| scratch.as_ref().expect("allocated above").raw());
    let read = |t: Option<(&'_ wgpu::Buffer, DType)>| t.map(|(b, _)| b.clone());
    let (w, b) = (read(weight), read(bias));
    let (w, b) = (w.as_ref().unwrap_or(ctx.dummy()), b.as_ref().unwrap_or(ctx.dummy()));
    let wg = FWD_WARPS as usize;
    let grid = ctx.grid_1d((quads.div_ceil(wg) * wg * 32) as u64, FWD_WARPS * 32)?;
    ctx.dispatch(&k, &[x, w, b, y.0, st], &params, grid)
}

/// Gradients of [`norm_planes_forward`]: `dx` as F16 planes, `dweight` and `dbias` in F32.
#[allow(clippy::too_many_arguments)]
pub fn norm_planes_backward(
    ctx: &GpuContext,
    p: &Planes,
    x: &wgpu::Buffer,
    grad: (&wgpu::Buffer, DType),
    weight: Option<(&wgpu::Buffer, DType)>,
    stats: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
) -> Result<()> {
    const OP: &str = "norm_planes_backward";
    check_dtype(ctx, grad.1, OP)?;
    let n = p.elems()?;
    for (buf, dt) in [(x, DType::F16), grad, (dx, DType::F16)] {
        check_storage_buf(buf, n, dt, OP)?;
    }
    check_param_buf(ctx, weight, p.channels, DType::F16, OP)?;
    check_storage_buf(stats, p.stats_len(), DType::F32, OP)?;
    for out in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(out, p.channels, DType::F32, OP)?;
    }
    let [quads, n4, units] = p.units();
    let (splits, steps) = bwd_split(quads);
    check_u32_span(prod(&[splits + 1, units.max(4 * (steps + 1))])?, OP)?;
    let part_bytes = DType::F32.bytes(planes_split_values(p));
    let (part_w, part_b) = (ctx.alloc(part_bytes)?, ctx.alloc(part_bytes)?);
    let spec = Spec::new()
        .bool("HAS_W", weight.is_some())
        .u32("COLS", units.div_ceil(32) as u32)
        .bool("X_F16", true)
        .f16(true)
        .subgroups(true);
    let flags = [("G_F16", grad.1 == DType::F16), ("W_F16", weight.is_some_and(|(_, dt)| dt == DType::F16))];
    let k = ctx.kernel(&NORM_PLANES_BWD, spec_opt_flags(spec, &flags))?;
    let params =
        push_uz(Params::new(), &[quads, n4, units, splits, steps])?.f((1.0 / p.channels as f64) as f32);
    let w = weight.map_or(ctx.dummy(), |(w, _)| w);
    let grid = ctx.grid_1d(splits.div_ceil(2) as u64 * 64, 64)?;
    ctx.dispatch(&k, &[x, grad.0, w, stats, dx, part_w.raw(), part_b.raw()], &params, grid)?;
    if dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    split_sum::split_col_sum_finish(
        ctx,
        (dweight.map(|_| part_w.raw()), dbias.map(|_| part_b.raw())),
        (dweight, dbias),
        splits,
        p.channels,
    )
}
