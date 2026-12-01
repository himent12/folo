//! Fused single-pass variance reduction (`reduce_var`) over dense f32 `[outer, r, inner]`.
//!
//! - Contiguous rows (`inner == 1`): register-cached single-pass (`units <= 1024`), single-read split-K
//!   Chan/Welford (`units > 1024` and `splits > 1`), or single-dispatch two-pass (`splits == 1`).
//! - Strided columns (`inner > 1`): register-cached single-pass for small `r` (`<= 16` vec4 / `<= 32` scalar)
//!   or coalesced `(64, 4)` two-pass column kernel (`VEC4` when `inner % 4 == 0`).

use std::fmt::Write as _;

use super::split_plan;
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_CHAN_MERGE, WGSL_LANE_SUM, WGSL_MAIN_1D, check_buf, prod, strided, use_subgroups, vec_prelude,
    wg_chan_reduce, wg256_entry, wg256_reduce_sum_fn,
};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Max per-row units cached in per-thread registers (4 × 256).
const VAR_ROW_CACHE_MAX: usize = 1024;
/// Max `r` cached per column thread under `VEC4` (`16 * vec4<f32>` = 64 floats).
const VAR_COL_SMALL_VEC4: usize = 16;
/// Max `r` cached per column thread under scalar (`32` floats).
const VAR_COL_SMALL_SCALAR: usize = 32;

/// Bounds check for precompiling `"reduce_var_rows"` from a kernel list (`kernels/bounds.rs`).
pub(crate) fn var_rows_fits(spec: &Spec) -> bool {
    spec.get_u32("MODE", 0) <= 2
}

const FN_NONFINITE: &str =
    "fn is_nonfinite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) >= 0x7f800000u; }\n";

fn gen_row_chan(sg: bool) -> String {
    let sh_n = if sg { 8 } else { 256 };
    format!(
        "var<workgroup> wn: array<f32, {sh_n}>; var<workgroup> wm: array<f32, {sh_n}>; var<workgroup> wq: array<f32, {sh_n}>;\n\
         fn reduce_chan(lid: u32, sgid: u32, lane: u32, t: vec3<f32>) -> vec3<f32> {{\n\
         {}  return vec3<f32>(0.0);\n}}\n",
        wg_chan_reduce(256, sg, "t", "return acc;"),
    )
}

fn gen_var_mode0(cache: bool) -> String {
    let mut s = String::from(
        "@group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read_write> Y: array<f32>;\n\
         fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20 let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u);\n\
         \x20 let units = pu(1u); let inv_r = pf(2u); let inv_denom = pf(3u); let base = row * units;\n\
         \x20 var s = 0.0;\n",
    );
    if cache {
        for r in 0..4u32 {
            let _ = writeln!(
                s,
                "  var v{r} = vec4<f32>(0.0); let i{r} = lid + {}u; let h{r} = valid && i{r} < units;\n\
                 \x20 if (h{r}) {{ v{r} = V4(X[base + i{r}]); s += lane_sum(v{r}); }}",
                r * 256
            );
        }
        s.push_str("  let mv = vec4<f32>(reduce_sum(lid, sgid, lane, s) * inv_r); var sq = 0.0;\n");
        for r in 0..4u32 {
            let _ = writeln!(s, "  if (h{r}) {{ let d = v{r} - mv; sq += lane_sum(d * d); }}");
        }
    } else {
        s.push_str(
            "  if (valid) { for (var i = lid; i < units; i += 256u) { s += lane_sum(V4(X[base + i])); } }\n\
             \x20 let mv = vec4<f32>(reduce_sum(lid, sgid, lane, s) * inv_r); var sq = 0.0;\n\
             \x20 if (valid) { for (var i = lid; i < units; i += 256u) { let d = V4(X[base + i]) - mv; sq += lane_sum(d * d); } }\n",
        );
    }
    s.push_str("  let tot = reduce_sum(lid, sgid, lane, sq);\n  if (lid == 0u && valid) { Y[row] = tot * inv_denom; }\n}\n");
    s
}

/// MODE 1: split-K single-read Chan/Welford partial pass.
const VAR_ROWS_MODE1: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u);
    let units = pu(1u); let splits = pu(2u); let chunk = pu(3u); let nan_v = pf(4u);
    var nt = 0.0; var mt = 0.0; var qt = 0.0; var nf = false;
    if (valid) {
        let o = row / splits; let k = row % splits;
        let start = k * chunk; let end = min(start + chunk, units); let base = o * units;
        let x0 = V4(X[base]).x; let anchor = select(0.0, x0, abs(x0) <= 1e30);
        if (VEC) {
            let av = vec4<f32>(anchor);
            var n4 = 0.0; var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);
            for (var i = start + lid; i < end; i += 256u) {
                let raw = V4(X[base + i]);
                if (is_nonfinite1(raw.x) || is_nonfinite1(raw.y) || is_nonfinite1(raw.z) || is_nonfinite1(raw.w)) { nf = true; }
                let v = raw - av; n4 += 1.0; let d = v - m4; m4 += d / n4; q4 += d * (v - m4);
            }
            if (n4 > 0.0) {
                let ab = chan_merge(n4, m4.x, q4.x, n4, m4.y, q4.y);
                let cd = chan_merge(n4, m4.z, q4.z, n4, m4.w, q4.w);
                let all = chan_merge(ab.x, ab.y, ab.z, cd.x, cd.y, cd.z);
                nt = all.x; mt = all.y; qt = select(all.z, nan_v, nf);
            }
        } else {
            for (var i = start + lid; i < end; i += 256u) {
                let raw = V4(X[base + i]).x;
                if (is_nonfinite1(raw)) { nf = true; }
                let v = raw - anchor; nt += 1.0; let d = v - mt; mt += d / nt; qt += d * (v - mt);
            }
            if (nf) { qt = nan_v; }
        }
    }
    let res = reduce_chan(lid, sgid, lane, vec3<f32>(nt, mt, qt));
    if (lid == 0u && valid) { let off = row * 3u; PART[off] = res.x; PART[off + 1u] = res.y; PART[off + 2u] = res.z; }
}
"#;

/// MODE 2: split-K Chan merge finalize pass.
const VAR_ROWS_MODE2: &str = r#"
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u);
    let splits = pu(1u); let inv_denom = pf(2u);
    var acc = vec3<f32>(0.0);
    if (valid) {
        let base = row * splits;
        for (var i = lid; i < splits; i += 256u) {
            let off = (base + i) * 3u;
            acc = chan_merge(acc.x, acc.y, acc.z, PART[off], PART[off + 1u], PART[off + 2u]);
        }
    }
    let res = reduce_chan(lid, sgid, lane, acc);
    if (lid == 0u && valid) { Y[row] = res.z * inv_denom; }
}
"#;

fn gen_var_rows(spec: &Spec) -> String {
    let mode = spec.get_u32("MODE", 0);
    let vec = mode < 2 && spec.get_bool("VEC4");
    let sg = spec.is_subgroups();
    let red = if mode == 0 {
        let n = if sg { 8 } else { 256 };
        format!(
            "var<workgroup> sh_s: array<f32, {n}>;\n{}",
            wg256_reduce_sum_fn("reduce_sum", "sh_s", sg, true)
        )
    } else {
        gen_row_chan(sg)
    };
    let body = match mode {
        0 => gen_var_mode0(spec.get_bool("CACHE")),
        1 => VAR_ROWS_MODE1.into(),
        _ => VAR_ROWS_MODE2.into(),
    };
    format!(
        "{}{WGSL_LANE_SUM}{FN_NONFINITE}{WGSL_CHAN_MERGE}{red}{body}{}",
        vec_prelude(vec),
        wg256_entry("run", sg)
    )
}

/// Column variance kernel (`inner > 1`), `VEC4` when `inner % 4 == 0`.
fn gen_var_cols(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let pre = vec_prelude(vec);
    if spec.get_bool("SMALL") {
        let cap = if vec { VAR_COL_SMALL_VEC4 } else { VAR_COL_SMALL_SCALAR };
        format!(
            "{pre}@group(0) @binding(1) var<storage, read> X: array<E>;\n\
             @group(0) @binding(2) var<storage, read_write> Y: array<E>;\n\
             {WGSL_MAIN_1D}\
             \x20 let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n\
             \x20 let r = pu(1u); let inner = pu(2u); let inv_r = pf(3u); let inv_denom = pf(4u);\n\
             \x20 let base = (t / inner) * r * inner + (t % inner);\n\
             \x20 var vals: array<E, {cap}>; var sum = vec4<f32>(0.0);\n\
             \x20 for (var i = 0u; i < r; i += 1u) {{ let v = X[base + i * inner]; vals[i] = v; sum += V4(v); }}\n\
             \x20 let mean = sum * inv_r; var sq = vec4<f32>(0.0);\n\
             \x20 for (var i = 0u; i < r; i += 1u) {{ let d = V4(vals[i]) - mean; sq += d * d; }}\n\
             \x20 Y[t] = OUT(sq * inv_denom);\n}}\n"
        )
    } else {
        format!(
            "{pre}@group(0) @binding(1) var<storage, read> X: array<E>;\n\
             @group(0) @binding(2) var<storage, read_write> Y: array<E>;\n\
             var<workgroup> sh: array<E, 256>;\n\
             @compute @workgroup_size(64, 4)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             \x20 let g = wid.y * nwg.x + wid.x;\n\
             \x20 let outer = pu(0u); let r = pu(1u); let inner = pu(2u); let chunks = pu(3u);\n\
             \x20 let inv_r = pf(4u); let inv_denom = pf(5u);\n\
             \x20 let o = g / chunks; let col = (g % chunks) * 64u + lid.x;\n\
             \x20 let valid = o < outer && col < inner; var acc = vec4<f32>(0.0);\n\
             \x20 if (valid) {{ let base = o * r * inner + col; for (var i = lid.y; i < r; i += 4u) {{ acc += V4(X[base + i * inner]); }} }}\n\
             \x20 let slot = lid.y * 64u + lid.x; sh[slot] = OUT(acc); workgroupBarrier();\n\
             \x20 let mean = ((V4(sh[lid.x]) + V4(sh[64u + lid.x])) + (V4(sh[128u + lid.x]) + V4(sh[192u + lid.x]))) * inv_r;\n\
             \x20 workgroupBarrier();\n\
             \x20 var sq = vec4<f32>(0.0);\n\
             \x20 if (valid) {{ let base = o * r * inner + col; for (var i = lid.y; i < r; i += 4u) {{ let d = V4(X[base + i * inner]) - mean; sq += d * d; }} }}\n\
             \x20 sh[slot] = OUT(sq); workgroupBarrier();\n\
             \x20 if (lid.y == 0u && valid) {{\n\
             \x20   let tot = (V4(sh[lid.x]) + V4(sh[64u + lid.x])) + (V4(sh[128u + lid.x]) + V4(sh[192u + lid.x]));\n\
             \x20   Y[o * inner + col] = OUT(tot * inv_denom);\n\
             \x20 }}\n}}\n"
        )
    }
}

pub(super) static VAR_ROWS: KernelDef = KernelDef {
    name: "reduce_var_rows",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_var_rows),
};
pub(super) static VAR_COLS: KernelDef = KernelDef {
    name: "reduce_var_cols",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_var_cols),
};

/// Fused variance over the middle dimension of dense f32 `[outer, r, inner]` (biased or Bessel-corrected).
pub fn reduce_var(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (outer, r, inner): (usize, usize, usize),
    unbiased: bool,
) -> Result<()> {
    check_buf(x, prod(&[outer, r, inner])?, DType::F32, "reduce_var input")?;
    let out_elems = prod(&[outer, inner])?;
    check_buf(y, out_elems, DType::F32, "reduce_var output")?;
    if out_elems == 0 {
        return Ok(());
    }
    let denom = if unbiased { r.saturating_sub(1) } else { r };
    if denom == 0 {
        let nan_bits = f32::NAN.to_bits();
        return strided::fill_words(ctx, y, out_elems, nan_bits, nan_bits);
    }
    let inv_r = (1.0 / r as f64) as f32;
    let inv_denom = (1.0 / denom as f64) as f32;

    if inner == 1 {
        let sg = use_subgroups(ctx);
        let vec4 = r.is_multiple_of(4);
        let units = if vec4 { r / 4 } else { r };
        if units > VAR_ROW_CACHE_MAX {
            let (splits, chunk) = split_plan(outer, r, 1);
            if splits > 1 {
                let outer_s = prod(&[outer, splits])?;
                let part = ctx.alloc(DType::F32.bytes(prod(&[outer_s, 3])?))?;
                let vec4_s = vec4 && chunk.is_multiple_of(4);
                let q = if vec4_s { 4 } else { 1 };
                let k1 =
                    ctx.kernel(&VAR_ROWS, Spec::new().u32("MODE", 1).bool("VEC4", vec4_s).subgroups(sg))?;
                let p1 = Params::new().uz(outer_s)?.uz(r / q)?.uz(splits)?.uz(chunk / q)?.f(f32::NAN);
                ctx.dispatch(&k1, &[x, part.raw()], &p1, ctx.grid_1d(outer_s as u64 * 256, 256)?)?;
                let k2 = ctx.kernel(&VAR_ROWS, Spec::new().u32("MODE", 2).subgroups(sg))?;
                let p2 = Params::new().uz(outer)?.uz(splits)?.f(inv_denom);
                return ctx.dispatch(&k2, &[part.raw(), y], &p2, ctx.grid_1d(outer as u64 * 256, 256)?);
            }
        }
        let k = ctx.kernel(
            &VAR_ROWS,
            Spec::new()
                .u32("MODE", 0)
                .bool("VEC4", vec4)
                .bool("CACHE", units <= VAR_ROW_CACHE_MAX)
                .subgroups(sg),
        )?;
        let p = Params::new().uz(outer)?.uz(units)?.f(inv_r).f(inv_denom);
        return ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(outer as u64 * 256, 256)?);
    }

    let vec4 = inner.is_multiple_of(4);
    let units_inner = if vec4 { inner / 4 } else { inner };
    let small_lim = if vec4 { VAR_COL_SMALL_VEC4 } else { VAR_COL_SMALL_SCALAR };
    if r <= small_lim {
        let cols = prod(&[outer, units_inner])?;
        let k = ctx.kernel(&VAR_COLS, Spec::new().bool("VEC4", vec4).bool("SMALL", true))?;
        let p = Params::new().uz(cols)?.uz(r)?.uz(units_inner)?.f(inv_r).f(inv_denom);
        return ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(cols as u64, 256)?);
    }
    let chunks = units_inner.div_ceil(64);
    let k = ctx.kernel(&VAR_COLS, Spec::new().bool("VEC4", vec4).bool("SMALL", false))?;
    let p = Params::new().uz(outer)?.uz(r)?.uz(units_inner)?.uz(chunks)?.f(inv_r).f(inv_denom);
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d((outer * chunks) as u64 * 256, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_rows_portable_emits_no_subgroup_tokens() {
        for (mode, vec4, cache) in
            [(0u32, true, true), (0, false, false), (1, true, false), (2, false, false)]
        {
            let spec = Spec::new().u32("MODE", mode).bool("VEC4", vec4).bool("CACHE", cache).subgroups(false);
            let wgsl = crate::pipeline::render(&VAR_ROWS, &spec);
            assert!(
                !wgsl.contains("subgroup"),
                "portable reduce_var_rows mode={mode} emitted subgroup token:\n{wgsl}"
            );
        }
    }
}
