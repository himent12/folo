//! `index_add` / `scatter_add` with the same sum on every run.
//!
//! A float sum depends on its order, and atomic adds run in arrival order: with a repeated index the last bits
//! would change from run to run. Instead, [`INDEX_ORDER`] stably sorts the source positions by index, and one
//! invocation per destination adds its sources in ascending position ([`INDEX_ADD`]). That is also the order of the
//! CPU backend.

use std::fmt::Write as _;

use super::{Elem, IDX_FNS, Indices, check_buf_elems, index_at_fn};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{prod, wgsl_1d};
use crate::pipeline::{Access, KernelDef, Params, Spec};

const R: Access = Access::Read;
const RW: Access = Access::ReadWrite;

const FANS: [usize; 2] = [32, 8];
const LOADS: u32 = 8;

fn key_fns(spec: &Spec) -> String {
    format!(
        "{IDX_FNS}{}fn start_of(line: u32) -> u32 {{ let step = pu(3u); return line / step * pu(2u) * step + line % step; }}\n\
         fn key(start: u32, t: u32) -> u32 {{ return index_at(start + t * pu(3u), pu(1u)); }}\n",
        index_at_fn(spec.get_bool("IDX64"))
    )
}

fn gen_order(spec: &Spec) -> String {
    let from = if spec.get_bool("FIRST") { "p" } else { "FROM[row + p]" };
    wgsl_1d(
        &[("IDX", "u32"), ("FROM", "u32")],
        &[("ORDER", "u32")],
        &format!("{}fn at(row: u32, p: u32) -> u32 {{ return {from}; }}\n", key_fns(spec)),
        "pu(0u)",
        "  let l = pu(2u); let width = pu(4u); let span = pu(5u); let p = i % l; let row = i - p; let start = start_of(i / l); let t = at(row, p); let k = key(start, t); let own = p - p % width; let first = p - p % span; let end = min(first + span, l); var to = first + p - own;\n\
         \x20 for (var run = first; run < end; run += width) { if (run == own) { continue; } var lo = run; var hi = min(run + width, end); while (lo < hi) { let mid = lo + (hi - lo) / 2u; let q = key(start, at(row, mid)); if (q < k || (q == k && run < own)) { lo = mid + 1u; } else { hi = mid; } } to += lo - run; }\n\
         \x20 ORDER[row + to] = t;\n",
    )
}

fn gen_index_add(spec: &Spec) -> String {
    let ty = if spec.get_bool("VEC4") { "vec4<f32>" } else { "f32" };
    let (mut keys, mut sources, mut adds) = (String::new(), String::new(), String::new());
    for e in 0..LOADS {
        let _ =
            writeln!(keys, "    let t{e} = ORDER[row + min(q + {e}u, l - 1u)]; let k{e} = key(start, t{e});");
        let _ = writeln!(sources, "    let s{e} = SRC[base + t{e} * inner];");
        let _ = writeln!(adds, "    if (q + {e}u >= l || k{e} != v) {{ break; }} acc += s{e};");
    }
    wgsl_1d(
        &[("SRC", ty), ("IDX", "u32"), ("ORDER", "u32")],
        &[("Y", ty)],
        &key_fns(spec),
        "pu(0u)",
        &format!(
            "  let l = pu(2u); let inner = pu(4u); let j = i % inner; let p = i / inner % l; let o = i / inner / l; let line = (o * inner + j) * pu(5u); let row = line * l; let start = start_of(line);\n\
             \x20 let t = ORDER[row + p]; let v = key(start, t); if (v == BAD) {{ return; }} if (p > 0u) {{ if (key(start, ORDER[row + p - 1u]) == v) {{ return; }} }}\n\
             \x20 let to = (o * pu(1u) + v) * inner + j; let base = o * l * inner + j; var acc = Y[to] + SRC[base + t * inner]; var q = p + 1u; if (q < l) {{ if (key(start, ORDER[row + q]) != v) {{ q = l; }} }}\n\
             \x20 for (; q < l; q += {LOADS}u) {{\n{keys}{sources}{adds}  }} Y[to] = acc;\n"
        ),
    )
}

static INDEX_ORDER: KernelDef = KernelDef::generated("index_order", &[R, R, RW], gen_order);
static INDEX_ADD: KernelDef = KernelDef::generated("index_add", &[R, R, R, RW], gen_index_add);

pub(super) static INDEX_ADD_DEFS: &[&KernelDef] = &[&INDEX_ORDER, &INDEX_ADD];

/// `out[o, idx[i], j] += src[o, i, j]` (`index_add`) for `out` of `[outer, d, inner]` and `src` of
/// `[outer, idx.len, inner]`, f32, in ascending `i`. Out-of-range indices are skipped.
pub fn index_add(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    dims: (usize, usize, usize),
    idx: Indices<'_>,
    src: &wgpu::Buffer,
) -> Result<()> {
    add_in_order(ctx, false, out, dims, idx, idx.len, src)
}

/// `out[o, idx[o, i, j], j] += src[o, i, j]` (`scatter_add`) for `out` of `[outer, d, inner]` and `idx`,
/// `src` of `[outer, di, inner]`, f32, in ascending `i`. Out-of-range indices are skipped.
pub fn scatter_add(
    ctx: &GpuContext,
    out: &wgpu::Buffer,
    dims: (usize, usize, usize),
    idx: Indices<'_>,
    di: usize,
    src: &wgpu::Buffer,
) -> Result<()> {
    add_in_order(ctx, true, out, dims, idx, di, src)
}

fn add_in_order(
    ctx: &GpuContext,
    scatter: bool,
    out: &wgpu::Buffer,
    (outer, d, inner): (usize, usize, usize),
    idx: Indices<'_>,
    l: usize,
    src: &wgpu::Buffer,
) -> Result<()> {
    let op = if scatter { "scatter_add" } else { "index_add" };
    let (n, out_n) = (prod(&[outer, l, inner])?, prod(&[outer, d, inner])?);
    shape_error_if!(scatter && idx.len != n, format!("{op}: {} indices for {n} sources", idx.len));
    check_buf_elems(out, out_n, Elem::F32, &format!("{op} output"))?;
    check_buf_elems(src, n, Elem::F32, &format!("{op} source"))?;
    idx.check(&format!("{op} indices"))?;
    if n == 0 || out_n == 0 {
        return Ok(());
    }
    // Half the range keeps `first + span`, `run + width`, `q + LOADS` and `2 * e + 1` in the shaders below 2^32.
    limit_error_if!(
        n.max(out_n) > (u32::MAX / 2) as usize,
        format!("{op}: {n} sources into {out_n} elements exceed u32 indexing")
    );
    let base = |units: usize| Params::new().uz(units)?.uz(d)?.uz(l)?.uz(if scatter { inner } else { 1 });

    let bytes = Elem::U32.buffer_bytes(idx.len)?;
    let mut order = ctx.alloc(bytes)?;
    let mut spare = if l > FANS[0] { Some(ctx.alloc(bytes)?) } else { None };
    let mut width = 1usize;
    loop {
        let first = width == 1;
        let span = width.saturating_mul(FANS[usize::from(!first)]).min(l);
        let k = ctx.kernel(&INDEX_ORDER, Spec::new().bool("FIRST", first).bool("IDX64", idx.i64))?;
        let from = match &mut spare {
            Some(spare) if !first => {
                std::mem::swap(spare, &mut order);
                spare.raw()
            }
            _ => ctx.dummy(),
        };
        let p = base(idx.len)?.uz(width)?.uz(span)?;
        ctx.dispatch(&k, &[idx.buf, from, order.raw()], &p, ctx.grid_1d(idx.len as u64, 256)?)?;
        width = span;
        if width == l {
            break;
        }
    }

    let vec4 = !scatter && inner.is_multiple_of(4);
    let per = if vec4 { 4 } else { 1 };
    let k = ctx.kernel(&INDEX_ADD, Spec::new().bool("VEC4", vec4).bool("IDX64", idx.i64))?;
    let p = base(n / per)?.uz(inner / per)?.u(u32::from(scatter));
    ctx.dispatch(&k, &[src, idx.buf, order.raw(), out], &p, ctx.grid_1d((n / per) as u64, 256)?)
}
