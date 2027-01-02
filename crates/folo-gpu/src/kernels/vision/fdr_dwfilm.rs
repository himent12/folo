//! Fused `add + SiLU + depthwise 3×3 + FiLM + SiLU` hidden step of FOLO v2 `LoopedFdrHead`
//! (`H = silu(dw3x3(silu(PRE + CTX)) · (1 + tanh(gamma)) + shift)`), forward and hand-derived backward:
//! - `fdr_dwfilm_pack`: packs the `[C, 1, 3, 3]` depthwise weight, its bias, `gamma` and `shift` into one
//!   `[C, 4]` `vec4<f32>` table, so the kernels below bind it once and evaluate `tanh` once per channel.
//! - `fdr_dwfilm_fwd`: one pass over 16×16 tiles whose workgroup memory holds `silu(PRE + CTX)`; nothing
//!   between `PRE` and `H` is written to storage (4 storage buffers, no subgroups).
//! - `fdr_dwfilm_bwd`: recomputes the tile from `PRE`/`CTX`, so the tape keeps no intermediate, and writes
//!   the gradient of `PRE + CTX` plus 12 partial sums per tile and channel (6 storage buffers).
//! - `fdr_dwfilm_reduce`: sums the partials into the depthwise weight and bias, `gamma` and `shift` gradients
//!   (6 storage buffers).
//!
//! No kernel uses atomics. Arithmetic runs in `F32`; storage is `F32` or `F16`.

use std::fmt::Write as _;

use super::fdr_mhc::{check_aligned_fits, check_aligned_storage_fit, check_u32_len};
use super::fdr_train::{TANH_SAFE_HELPER, silu_fn};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_MAIN_64, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io, spec_f16_flags,
    typed_io, use_subgroups, wg256_entry, wgsl_sh_decls, wgsl_tree256_sum,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// `F32` values per channel in the [`fdr_dwfilm_pack`] table.
pub const DWFILM_PACK_STRIDE: usize = 16;
const DWFILM_GRADS: usize = 12;
const TILE: usize = 16;

/// Kernel definition for `fdr_dwfilm_pack`.
pub(super) static FDR_DWFILM_PACK: KernelDef =
    KernelDef::generated("fdr_dwfilm_pack", &[R, R, R, R, RW], gen_pack);
/// Kernel definition for `fdr_dwfilm_fwd`.
pub(super) static FDR_DWFILM_FWD: KernelDef = KernelDef::generated("fdr_dwfilm_fwd", &[R, R, R, RW], gen_fwd);
/// Kernel definition for `fdr_dwfilm_bwd`.
pub(super) static FDR_DWFILM_BWD: KernelDef =
    KernelDef::generated("fdr_dwfilm_bwd", &[R, R, R, R, RW, RW], gen_bwd);
/// Kernel definition for `fdr_dwfilm_reduce`.
pub(super) static FDR_DWFILM_REDUCE: KernelDef =
    KernelDef::generated("fdr_dwfilm_reduce", &[R, R, RW, RW, RW, RW], gen_reduce);

const SILU_PAIR: &str = "fn silu_pair(x: f32) -> vec2<f32> { let e = exp(-abs(x)); let r = 1.0 / (1.0 + e); let s = select(e * r, r, x >= 0.0); return vec2<f32>(x * s, s + x * (e * r * r)); }\n";
const LOAD_WEIGHTS: &str = "  let k0 = PACK[c * 4u]; let k1 = PACK[c * 4u + 1u]; let k2 = PACK[c * 4u + 2u];\n  let w0 = k0.x; let w1 = k0.y; let w2 = k0.z; let w3 = k0.w; let w4 = k1.x; let w5 = k1.y; let w6 = k1.z; let w7 = k1.w; let w8 = k2.x;\n";

fn act_f16(spec: &Spec) -> bool {
    spec.is_f16() && spec.get_bool("ACT_F16")
}

fn load_sum(ctx: bool) -> &'static str {
    if ctx { "ld_a(PRE[p]) + ld_a(CTX[p])" } else { "ld_a(PRE[p])" }
}

fn gen_pack(spec: &Spec) -> String {
    format!(
        "{}{TANH_SAFE_HELPER}{}{WGSL_MAIN_64}\
         \x20 let c = linear_id(wid, nwg, lid, 64u); if (c >= pu(0u)) {{ return; }}\n\
         \x20 let w = c * 9u; let o = c * 4u; let t = tanh_safe(ld_p(G[c]));\n\
         \x20 PACK[o] = vec4<f32>(ld_p(W[w]), ld_p(W[w + 1u]), ld_p(W[w + 2u]), ld_p(W[w + 3u]));\n\
         \x20 PACK[o + 1u] = vec4<f32>(ld_p(W[w + 4u]), ld_p(W[w + 5u]), ld_p(W[w + 6u]), ld_p(W[w + 7u]));\n\
         \x20 PACK[o + 2u] = vec4<f32>(ld_p(W[w + 8u]), ld_p(B[c]), 1.0 + t, ld_p(S[c]));\n\
         \x20 PACK[o + 3u] = vec4<f32>(1.0 - t * t, 0.0, 0.0, 0.0);\n}}\n",
        scalar_io("PE", "ld_p", None, spec.is_f16() && spec.get_bool("P_F16")),
        emit_binds(&[("W", "PE"), ("B", "PE"), ("G", "PE"), ("S", "PE")], &[("PACK", "vec4<f32>")]),
    )
}

fn tile_head(sg: bool) -> String {
    let extra =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    format!(
        "@compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let tid = vec2<u32>(lid & 3u, lid >> 2u); let g = wid.y * nwg.x + wid.x; let valid = g < pu(0u);\n\
         \x20 let h = i32(pu(1u)); let w = i32(pu(2u)); let cd = pu(3u); let tiles = pu(4u) * pu(5u);\n\
         \x20 let tx = g % pu(4u); let tr = g / pu(4u); let ty = tr % pu(5u); let bc = tr / pu(5u); let c = bc % cd;\n\
         \x20 let base = bc * pu(1u) * pu(2u); let x0 = i32(tx * {TILE}u); let y0 = i32(ty * {TILE}u);\n\
         \x20 let oy = y0 + i32(tid.y); let ox = x0 + i32(tid.x * 4u);\n"
    )
}

fn halo_loop(side: usize, pad: usize, body: &str) -> String {
    format!(
        "  for (var idx = lid; idx < {}u; idx += 64u) {{\n\
         \x20   let sy = idx / {side}u; let sx = idx - sy * {side}u; let iy = y0 + i32(sy) - {pad}; let ix = x0 + i32(sx) - {pad};\n\
         \x20   let inside = valid && iy >= 0 && iy < h && ix >= 0 && ix < w;\n{body}  }}\n  workgroupBarrier();\n",
        side * side
    )
}

fn emit_stencil_3x3(
    s: &mut String,
    ind: &str,
    arr: &str,
    row: impl Fn(usize) -> String,
    tap: impl Fn(usize, usize) -> String,
) {
    for ky in 0..3 {
        let _ = write!(s, "{ind}{{ let r = {};", row(ky));
        for j in 0..6 {
            let _ = write!(s, " let x{j} = {arr}[r + {j}u];");
        }
        s.push('\n');
        for kx in 0..3 {
            let _ = writeln!(s, "{ind}  {}", tap(ky, kx));
        }
        let _ = writeln!(s, "{ind}}}");
    }
}

fn emit_vec4_or_scalar_store(s: &mut String, ind: &str, vec4: bool, buf: &str, st_fn: &str, val: &str) {
    if vec4 {
        let _ = writeln!(s, "{ind}{buf}[out / 4u] = {st_fn}({val});");
    } else {
        let _ = writeln!(s, "{ind}{buf}[out] = {st_fn}({val}.x);");
        for (j, c) in [(1, "y"), (2, "z"), (3, "w")] {
            let _ = writeln!(s, "{ind}if (ox + {j} < w) {{ {buf}[out + {j}u] = {st_fn}({val}.{c}); }}");
        }
    }
}

fn gen_fwd(spec: &Spec) -> String {
    let (f16, vec4, ctx, side) = (act_f16(spec), spec.get_bool("VEC4"), spec.get_bool("HAS_CTX"), TILE + 2);
    let mut s = format!(
        "{}{}{}{}{}var<workgroup> hs: array<f32, {}>;\n{}{}",
        scalar_io("AE", "ld_a", None, f16),
        typed_io("HE", "ld_h", Some("st_h"), f16, vec4),
        silu_fn("silu1", false),
        silu_fn("silu4", true),
        emit_binds(&[("PRE", "AE"), ("CTX", "AE"), ("PACK", "vec4<f32>")], &[("H", "HE")]),
        side * side,
        tile_head(false),
        halo_loop(
            side,
            1,
            &format!(
                "    var v = 0.0; if (inside) {{ let p = base + u32(iy * w + ix); v = silu1({}); }} hs[idx] = v;\n",
                load_sum(ctx)
            )
        ),
    );
    s.push_str("  if (!valid || oy >= h || ox >= w) { return; }\n");
    s.push_str(LOAD_WEIGHTS);
    s.push_str("  var q = vec4<f32>(k2.y);\n");
    emit_stencil_3x3(
        &mut s,
        "  ",
        "hs",
        |ky| format!("(tid.y + {ky}u) * {side}u + tid.x * 4u"),
        |ky, kx| {
            format!(
                "q = fma(vec4<f32>(x{kx}, x{}, x{}, x{}), vec4<f32>(w{}), q);",
                kx + 1,
                kx + 2,
                kx + 3,
                ky * 3 + kx
            )
        },
    );
    s.push_str("  let y = silu4(q * k2.z + k2.w); let out = base + u32(oy * w + ox);\n");
    emit_vec4_or_scalar_store(&mut s, "  ", vec4, "H", "st_h", "y");
    s.push_str("}\n");
    s
}

fn gen_bwd(spec: &Spec) -> String {
    let (f16, vec4, ctx, sg) =
        (act_f16(spec), spec.get_bool("VEC4"), spec.get_bool("HAS_CTX"), spec.is_subgroups());
    let (hs, ds) = (TILE + 4, TILE + 2);
    let conv =
        (0..9).fold(String::from("k2.y"), |acc, k| format!("fma(w{k}, hs[r{} + {}u], {acc})", k / 3, k % 3));
    let mut s = format!(
        "{}{}{SILU_PAIR}{}var<workgroup> hs: array<f32, {}>; var<workgroup> ds: array<f32, {}>; var<workgroup> dq: array<f32, {}>;\n{}{}{}{LOAD_WEIGHTS}\
         \x20 var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0); var acc2 = vec4<f32>(0.0);\n{}",
        scalar_io("AE", "ld_a", None, f16),
        typed_io("DE", "ld_d", Some("st_d"), f16, vec4),
        emit_binds(
            &[("PRE", "AE"), ("CTX", "AE"), ("DY", "AE"), ("PACK", "vec4<f32>")],
            &[("DZ", "DE"), ("PART", "vec4<f32>")]
        ),
        hs * hs,
        TILE * TILE,
        ds * ds,
        wgsl_sh_decls(&["red0", "red1", "red2"], "vec4<f32>", if sg { 2 } else { 64 }),
        tile_head(sg),
        halo_loop(
            hs,
            2,
            &format!(
                "    var v = vec2<f32>(0.0); if (inside) {{ let p = base + u32(iy * w + ix); v = silu_pair({}); }} hs[idx] = v.x;\n\
             \x20   if (sy >= 2u && sy < {}u && sx >= 2u && sx < {}u) {{ ds[(sy - 2u) * {TILE}u + sx - 2u] = v.y; }}\n",
                load_sum(ctx),
                TILE + 2,
                TILE + 2
            )
        ),
        halo_loop(
            ds,
            1,
            &format!(
                "    var v = 0.0; if (inside) {{\n\
             \x20     let r0 = sy * {hs}u + sx; let r1 = r0 + {hs}u; let r2 = r1 + {hs}u; let q = {conv};\n\
             \x20     let du = ld_a(DY[base + u32(iy * w + ix)]) * silu_pair(q * k2.z + k2.w).y; v = du * k2.z;\n\
             \x20     if (sy >= 1u && sy < {}u && sx >= 1u && sx < {}u) {{ acc2 += vec4<f32>(0.0, v, du * q, du); }}\n    }} dq[idx] = v;\n",
                TILE + 1,
                TILE + 1
            )
        ),
    );
    s.push_str("  if (valid && oy < h && ox < w) {\n    var dz = vec4<f32>(0.0);\n");
    emit_stencil_3x3(
        &mut s,
        "    ",
        "dq",
        |ky| format!("(tid.y + {}u) * {ds}u + tid.x * 4u", 2 - ky),
        |ky, kx| {
            let o = 2 - kx;
            format!(
                "dz = fma(vec4<f32>(x{o}, x{}, x{}, x{}), vec4<f32>(w{}), dz);",
                o + 1,
                o + 2,
                o + 3,
                ky * 3 + kx
            )
        },
    );
    let _ = writeln!(
        s,
        "    let q0 = (tid.y + 1u) * {ds}u + tid.x * 4u + 1u; let gv = vec4<f32>(dq[q0], dq[q0 + 1u], dq[q0 + 2u], dq[q0 + 3u]);"
    );
    emit_stencil_3x3(
        &mut s,
        "    ",
        "hs",
        |ky| format!("(tid.y + {}u) * {hs}u + tid.x * 4u + 1u", ky + 1),
        |ky, kx| {
            let k = ky * 3 + kx;
            format!(
                "acc{}.{} += dot(gv, vec4<f32>(x{kx}, x{}, x{}, x{}));",
                k / 4,
                ["x", "y", "z", "w"][k % 4],
                kx + 1,
                kx + 2,
                kx + 3
            )
        },
    );
    let _ = writeln!(
        s,
        "    let d0 = tid.y * {TILE}u + tid.x * 4u; dz *= vec4<f32>(ds[d0], ds[d0 + 1u], ds[d0 + 2u], ds[d0 + 3u]); let out = base + u32(oy * w + ox);"
    );
    emit_vec4_or_scalar_store(&mut s, "    ", vec4, "DZ", "st_d", "dz");
    s.push_str(if sg {
        "  }\n  let r0 = subgroupAdd(acc0); let r1 = subgroupAdd(acc1); let r2 = subgroupAdd(acc2);\n\
         \x20 let sg = min(sgid, 1u); if (lane == 0u) { red0[sg] = r0; red1[sg] = r1; red2[sg] = r2; } workgroupBarrier();\n"
    } else {
        "  }\n  red0[lid] = acc0; red1[lid] = acc1; red2[lid] = acc2; workgroupBarrier();\n\
         \x20 for (var n = 32u; n > 1u; n >>= 1u) { if (lid < n) { red0[lid] += red0[lid + n]; red1[lid] += red1[lid + n]; red2[lid] += red2[lid + n]; } workgroupBarrier(); }\n"
    });
    s.push_str(
        "  if (lid == 0u && valid) {\n    let o = ((c * pu(6u) + bc / cd) * tiles + ty * pu(4u) + tx) * 3u;\n\
         \x20   PART[o] = red0[0] + red0[1]; PART[o + 1u] = red1[0] + red1[1]; PART[o + 2u] = red2[0] + red2[1];\n  }\n}\n",
    );
    s
}

fn gen_reduce(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let mut s = format!(
        "{}{}\
         fn dwfilm_reduce(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let c = wid.y * nwg.x + wid.x; let n = pu(1u); let valid = c < pu(0u);\n\
         \x20 var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0); var acc2 = vec4<f32>(0.0);\n\
         \x20 if (valid) {{ for (var i = lid; i < n; i += 256u) {{ let o = (c * n + i) * 3u; acc0 += PART[o]; acc1 += PART[o + 1u]; acc2 += PART[o + 2u]; }} }}\n",
        emit_binds(
            &[("PART", "vec4<f32>"), ("PACK", "vec4<f32>")],
            &[("DW", "f32"), ("DB", "f32"), ("DG", "f32"), ("DS", "f32")]
        ),
        wgsl_sh_decls(&["red0", "red1", "red2"], "vec4<f32>", if sg { 8 } else { 256 }),
    );
    if sg {
        s.push_str(
            "  let r0 = subgroupAdd(acc0); let r1 = subgroupAdd(acc1); let r2 = subgroupAdd(acc2);\n\
             \x20 let sg = min(sgid, 7u); if (lane == 0u) { red0[sg] = r0; red1[sg] = r1; red2[sg] = r2; } workgroupBarrier();\n",
        );
    } else {
        s.push_str("  red0[lid] = acc0; red1[lid] = acc1; red2[lid] = acc2;\n");
        for r in 0..3 {
            s.push_str(&wgsl_tree256_sum(&format!("red{r}")));
        }
    }
    let sum =
        |r: usize| if sg { crate::kernels::wgsl_sum8(&format!("red{r}")) } else { format!("red{r}[0]") };
    let _ = write!(
        s,
        "  if (lid == 0u && valid) {{\n    let a = {}; let b = {}; let d = {}; let o = c * 9u;\n\
         \x20   DW[o] = a.x; DW[o + 1u] = a.y; DW[o + 2u] = a.z; DW[o + 3u] = a.w; DW[o + 4u] = b.x; DW[o + 5u] = b.y; DW[o + 6u] = b.z; DW[o + 7u] = b.w; DW[o + 8u] = d.x;\n\
         \x20   DB[c] = d.y; DG[c] = d.z * PACK[c * 4u + 3u].x; DS[c] = d.w;\n  }}\n}}\n{}",
        sum(0),
        sum(1),
        sum(2),
        wg256_entry("dwfilm_reduce", sg),
    );
    s
}

/// Packs `weight [C, 1, 3, 3]`, `bias [C]`, `gamma [C]` and `shift [C]` (all `p_dtype`) into the
/// `[C, DWFILM_PACK_STRIDE]` `F32` table read by [`fdr_dwfilm_fwd`] and [`fdr_dwfilm_bwd`].
pub fn fdr_dwfilm_pack(
    ctx: &GpuContext,
    [weight, bias, gamma, shift]: [&wgpu::Buffer; 4],
    pack: &wgpu::Buffer,
    c: usize,
    p_dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_dwfilm_pack";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[p_dtype], OP)?;
    let pack_elems = prod(&[c, DWFILM_PACK_STRIDE])?;
    check_aligned_fits(
        ctx,
        &[
            (weight, prod(&[c, 9])?, p_dtype, "fdr_dwfilm_pack weight"),
            (bias, c, p_dtype, "fdr_dwfilm_pack bias"),
            (gamma, c, p_dtype, "fdr_dwfilm_pack gamma"),
            (shift, c, p_dtype, "fdr_dwfilm_pack shift"),
            (pack, pack_elems, DType::F32, "fdr_dwfilm_pack table"),
        ],
    )?;
    super::check_no_rw_alias(&[Some(weight), Some(bias), Some(gamma), Some(shift)], &[Some(pack)], OP)?;
    if c == 0 {
        return Ok(());
    }
    check_u32_len(pack_elems, OP)?;
    let k = ctx.kernel(&FDR_DWFILM_PACK, spec_f16_flags(Spec::new(), &[("P_F16", p_dtype == DType::F16)]))?;
    ctx.dispatch(
        &k,
        &[weight, bias, gamma, shift, pack],
        &push_uz(Params::new(), &[c])?,
        ctx.grid_1d(c as u64, 64)?,
    )
}

struct Tiles {
    x: usize,
    y: usize,
    groups: usize,
    elems: usize,
}

fn tiles([b, c, h, w]: [usize; 4], op: &'static str) -> Result<Tiles> {
    let (x, y) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let t = Tiles { x, y, groups: prod(&[b, c, x, y])?, elems: prod(&[b, c, h, w])? };
    check_u32_len(t.elems.max(prod(&[t.groups, DWFILM_GRADS])?), op)?;
    Ok(t)
}

/// `F32` elements of the partial-sum buffer [`fdr_dwfilm_bwd`] allocates for `[B, C, H, W]`.
pub fn fdr_dwfilm_part_elems(dims: [usize; 4]) -> Result<usize> {
    prod(&[tiles(dims, "fdr_dwfilm_bwd")?.groups, DWFILM_GRADS])
}

/// Writes `H = silu(dw3x3(silu(PRE + CTX)) · scale + shift)` for dense `[B, C, H, W]` `pre`, optional `cls`
/// context and `out` in `dtype`, reading the [`fdr_dwfilm_pack`] table.
pub fn fdr_dwfilm_fwd(
    ctx: &GpuContext,
    pre: &wgpu::Buffer,
    cls: Option<&wgpu::Buffer>,
    pack: &wgpu::Buffer,
    out: &wgpu::Buffer,
    dims @ [_, c, h, w]: [usize; 4],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_dwfilm_fwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[dtype], OP)?;
    let t = tiles(dims, OP)?;
    check_aligned_fits(
        ctx,
        &[
            (pre, t.elems, dtype, "dwfilm_fwd pre"),
            (pack, c * DWFILM_PACK_STRIDE, DType::F32, "dwfilm_fwd table"),
            (out, t.elems, dtype, "dwfilm_fwd out"),
        ],
    )?;
    if let Some(cls) = cls {
        check_aligned_storage_fit(ctx, cls, t.elems, dtype, "dwfilm_fwd cls")?;
    }
    super::check_no_rw_alias(&[Some(pre), cls, Some(pack)], &[Some(out)], OP)?;
    if t.elems == 0 {
        return Ok(());
    }
    let spec = spec_f16_flags(
        Spec::new().bool("VEC4", w.is_multiple_of(4)).bool("HAS_CTX", cls.is_some()),
        &[("ACT_F16", dtype == DType::F16)],
    );
    let k = ctx.kernel(&FDR_DWFILM_FWD, spec)?;
    ctx.dispatch(
        &k,
        &[pre, cls.unwrap_or(ctx.dummy()), pack, out],
        &push_uz(Params::new(), &[t.groups, h, w, c, t.x, t.y])?,
        ctx.grid_1d(t.groups as u64 * 64, 64)?,
    )
}

/// Backward of [`fdr_dwfilm_fwd`]: writes the gradient of `PRE + CTX` to `dz` and the `F32` gradients of the
/// depthwise weight `[C, 1, 3, 3]`, its bias, `gamma` and `shift` (`[C]` each) to `grads`.
#[allow(clippy::too_many_arguments)]
pub fn fdr_dwfilm_bwd(
    ctx: &GpuContext,
    pre: &wgpu::Buffer,
    cls: Option<&wgpu::Buffer>,
    dy: &wgpu::Buffer,
    pack: &wgpu::Buffer,
    dz: &wgpu::Buffer,
    grads @ [dw, db, dg, ds]: [&wgpu::Buffer; 4],
    dims @ [b, c, h, w]: [usize; 4],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_dwfilm_bwd";
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[dtype], OP)?;
    let t = tiles(dims, OP)?;
    check_aligned_fits(
        ctx,
        &[
            (pre, t.elems, dtype, "dwfilm_bwd pre"),
            (dy, t.elems, dtype, "dwfilm_bwd dy"),
            (pack, c * DWFILM_PACK_STRIDE, DType::F32, "dwfilm_bwd table"),
            (dz, t.elems, dtype, "dwfilm_bwd dz"),
            (dw, c * 9, DType::F32, "dwfilm_bwd dw"),
            (db, c, DType::F32, "dwfilm_bwd db"),
            (dg, c, DType::F32, "dwfilm_bwd dg"),
            (ds, c, DType::F32, "dwfilm_bwd ds"),
        ],
    )?;
    if let Some(cls) = cls {
        check_aligned_storage_fit(ctx, cls, t.elems, dtype, "dwfilm_bwd cls")?;
    }
    super::check_no_rw_alias(
        &[Some(pre), cls, Some(dy), Some(pack)],
        &[Some(dz), Some(dw), Some(db), Some(dg), Some(ds)],
        OP,
    )?;
    if c == 0 {
        return Ok(());
    }
    if t.elems == 0 {
        for (i, buf) in grads.into_iter().enumerate() {
            ctx.clear(buf, DType::F32.bytes(if i == 0 { c * 9 } else { c }));
        }
        return Ok(());
    }
    let part_elems = prod(&[t.groups, DWFILM_GRADS])?;
    let part = ctx.alloc(DType::F32.bytes(part_elems))?;
    check_aligned_storage_fit(ctx, part.raw(), part_elems, DType::F32, "dwfilm_bwd part")?;
    let sg = use_subgroups(ctx);
    let spec = spec_f16_flags(
        Spec::new().bool("VEC4", w.is_multiple_of(4)).bool("HAS_CTX", cls.is_some()),
        &[("ACT_F16", dtype == DType::F16)],
    )
    .subgroups(sg);
    let k = ctx.kernel(&FDR_DWFILM_BWD, spec)?;
    ctx.dispatch(
        &k,
        &[pre, cls.unwrap_or(ctx.dummy()), dy, pack, dz, part.raw()],
        &push_uz(Params::new(), &[t.groups, h, w, c, t.x, t.y, b])?,
        ctx.grid_1d(t.groups as u64 * 64, 64)?,
    )?;
    let kr = ctx.kernel(&FDR_DWFILM_REDUCE, Spec::new().subgroups(sg))?;
    ctx.dispatch(
        &kr,
        &[part.raw(), pack, dw, db, dg, ds],
        &push_uz(Params::new(), &[c, t.groups / c])?,
        ctx.grid_1d(c as u64 * 256, 256)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{assert_clean_portable_wgsl, assert_close_slice};
    use crate::tests::{
        alloc_dt, alloc_f32, ctx, f16_dtypes, f16_round, raw_buf, read_dtype, read_pod, sg_guard, unif_vec,
        upload_dtype, upload_pod,
    };
    use folo_core::rng::Rng;

    #[test]
    fn dwfilm_wgsl_is_portable_and_clean() {
        for (f16, vec4, cls) in [(false, false, false), (true, true, true), (true, false, true)] {
            let sp =
                || spec_f16_flags(Spec::new().bool("VEC4", vec4).bool("HAS_CTX", cls), &[("ACT_F16", f16)]);
            for def in [&FDR_DWFILM_FWD, &FDR_DWFILM_BWD] {
                assert_clean_portable_wgsl(def, sp(), f16, &[]);
            }
        }
        assert_clean_portable_wgsl(
            &FDR_DWFILM_PACK,
            spec_f16_flags(Spec::new(), &[("P_F16", false)]),
            false,
            &[],
        );
        assert_clean_portable_wgsl(&FDR_DWFILM_REDUCE, Spec::new(), false, &[]);
    }

    struct Case {
        dims: [usize; 4],
        pre: Vec<f32>,
        cls: Option<Vec<f32>>,
        dy: Vec<f32>,
        weight: Vec<f32>,
        bias: Vec<f32>,
        gamma: Vec<f32>,
        shift: Vec<f32>,
    }

    fn cpu_ref(k: &Case) -> (Vec<f32>, Vec<f32>, [Vec<f32>; 4]) {
        let [b, c, h, w] = k.dims;
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let dsilu = |x: f64| {
            let s = 1.0 / (1.0 + (-x).exp());
            s + x * s * (1.0 - s)
        };
        let (mut y, mut dz) = (vec![0.0f64; b * c * h * w], vec![0.0f64; b * c * h * w]);
        let (mut dw, mut db, mut dg, mut ds) =
            (vec![0.0f64; c * 9], vec![0.0f64; c], vec![0.0f64; c], vec![0.0f64; c]);
        for i in 0..b * c {
            let (ch, base, t) = (i % c, i * h * w, (k.gamma[i % c] as f64).tanh());
            let z = |p: usize| k.pre[p] as f64 + k.cls.as_ref().map_or(0.0, |v| v[p] as f64);
            for (oy, ox) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let taps = || {
                    (0..9).filter_map(move |j| {
                        let (iy, ix) = (oy + j / 3, ox + j % 3);
                        ((1..=h).contains(&iy) && (1..=w).contains(&ix))
                            .then(|| (j, base + (iy - 1) * w + ix - 1))
                    })
                };
                let q: f64 = k.bias[ch] as f64
                    + taps().map(|(j, p)| k.weight[ch * 9 + j] as f64 * silu(z(p))).sum::<f64>();
                let (u, o) = (q * (1.0 + t) + k.shift[ch] as f64, base + oy * w + ox);
                y[o] = silu(u);
                let (du, dq) = (k.dy[o] as f64 * dsilu(u), k.dy[o] as f64 * dsilu(u) * (1.0 + t));
                for (j, p) in taps() {
                    dw[ch * 9 + j] += dq * silu(z(p));
                    dz[p] += dq * k.weight[ch * 9 + j] as f64 * dsilu(z(p));
                }
                (db[ch], dg[ch], ds[ch]) = (db[ch] + dq, dg[ch] + du * q * (1.0 - t * t), ds[ch] + du);
            }
        }
        let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
        (f(y), f(dz), [f(dw), f(db), f(dg), f(ds)])
    }

    fn case(dims @ [b, c, h, w]: [usize; 4], cls: bool, f16: bool, rng: &mut Rng) -> Case {
        let mut vals = |n: usize, a: f32| {
            let v = unif_vec(rng, n, -a, a);
            if f16 { f16_round(&v) } else { v }
        };
        let n = b * c * h * w;
        Case {
            dims,
            pre: vals(n, 3.0),
            cls: cls.then(|| vals(n, 1.0)),
            dy: vals(n, 1.0),
            weight: vals(c * 9, 0.6),
            bias: vals(c, 0.3),
            gamma: vals(c, 1.2),
            shift: vals(c, 0.4),
        }
    }

    fn run(ctx: &GpuContext, k: &Case, dt: DType) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
        let ([b, c, h, w], up) = (k.dims, |v: &[f32]| upload_dtype(ctx, v, dt));
        let (n, pre, dy, cls) = (b * c * h * w, up(&k.pre), up(&k.dy), k.cls.as_ref().map(|v| up(v)));
        let params = [&k.weight, &k.bias, &k.gamma, &k.shift].map(|v| upload_pod(ctx, v));
        let pack = alloc_f32(ctx, c * DWFILM_PACK_STRIDE);
        fdr_dwfilm_pack(ctx, params.each_ref().map(|p| p.raw()), pack.raw(), c, DType::F32).unwrap();
        let ((y, dz), lens) = ((alloc_dt(ctx, n, dt), alloc_dt(ctx, n, dt)), [c * 9, c, c, c]);
        let grads = lens.map(|n| alloc_f32(ctx, n));
        let cls = cls.as_ref().map(|t| t.raw());
        fdr_dwfilm_fwd(ctx, pre.raw(), cls, pack.raw(), y.raw(), k.dims, dt).unwrap();
        fdr_dwfilm_bwd(
            ctx,
            pre.raw(),
            cls,
            dy.raw(),
            pack.raw(),
            dz.raw(),
            grads.each_ref().map(|p| p.raw()),
            k.dims,
            dt,
        )
        .unwrap();
        (
            read_dtype(ctx, y.raw(), n, dt),
            read_dtype(ctx, dz.raw(), n, dt),
            grads.iter().zip(lens).map(|(b, n)| read_pod(ctx, b.raw(), n)).collect(),
        )
    }

    #[test]
    fn dwfilm_matches_cpu_across_tiles_dtypes_and_portable_path() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2901);
        for (i, dims) in [
            [2, 3, 33, 20],
            [1, 5, 16, 16],
            [2, 2, 5, 7],
            [1, 1, 1, 1],
            [1, 2, 1, 35],
            [1, 2, 18, 1],
            [3, 4, 40, 40],
        ]
        .into_iter()
        .enumerate()
        {
            for &dt in f16_dtypes(&ctx) {
                let k = case(dims, i % 2 == 0, dt == DType::F16, &mut rng);
                let ((y, dz, grads), tol) = (cpu_ref(&k), if dt == DType::F32 { 3e-5 } else { 4e-3 });
                for portable in [false, true] {
                    let _g = sg_guard(portable);
                    let (gy, gdz, ggrads) = run(&ctx, &k, dt);
                    let tag = format!("{dims:?} {dt:?} portable={portable}");
                    assert_close_slice(&gy, &y, ..=tol, &format!("h {tag}"));
                    assert_close_slice(&gdz, &dz, ..=tol, &format!("dz {tag}"));
                    for (name, (g, r)) in
                        ["dw", "db", "dgamma", "dshift"].iter().zip(ggrads.iter().zip(&grads))
                    {
                        let peak = r.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                        assert_close_slice(g, r, ..=2e-5 * peak, &format!("{name} {tag}"));
                    }
                }
            }
        }
    }

    #[test]
    fn dwfilm_propagates_non_finite_values_like_the_reference() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2902);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30] {
            let mut k = case([1, 2, 20, 20], true, false, &mut rng);
            k.pre[5 * 20 + 5] = bad;
            let ((y, dz, grads), (ry, rdz, rgrads)) = (run(&ctx, &k, DType::F32), cpu_ref(&k));
            for (name, g, r) in [("h", &y, &ry), ("dz", &dz, &rdz), ("dw", &grads[0], &rgrads[0])] {
                for (i, (g, r)) in g.iter().zip(r).enumerate() {
                    assert_eq!(g.is_finite(), r.is_finite(), "{name}[{i}] for {bad}: {g} vs {r}");
                }
            }
            let hit = y.iter().filter(|v| !v.is_finite()).count();
            assert!(if bad.is_finite() { hit == 0 } else { (1..=9).contains(&hit) }, "{bad}: {hit}");
        }
    }

    #[test]
    fn dwfilm_rejects_bad_buffers_and_accepts_empty_batches() {
        let Some(ctx) = ctx() else { return };
        let buf = |n: usize| ctx.alloc(DType::F32.bytes(n)).unwrap();
        let (pre, pack, out) = (buf(2 * 64), buf(2 * DWFILM_PACK_STRIDE), buf(2 * 64));
        let fwd = |p: &wgpu::Buffer, o: &wgpu::Buffer, d| {
            fdr_dwfilm_fwd(&ctx, p, None, pack.raw(), o, d, DType::F32)
        };
        assert!(
            fwd(pre.raw(), out.raw(), [1, 2, 8, 8]).is_ok()
                && fwd(pre.raw(), pre.raw(), [1, 2, 8, 8]).is_err()
        );
        assert!(
            fwd(pre.raw(), out.raw(), [64, 2, 64, 64]).is_err()
                && fwd(pre.raw(), out.raw(), [0, 2, 8, 8]).is_ok()
        );
        let grads = [buf(18), buf(2), buf(2), buf(2)];
        let g = grads.each_ref().map(|p| p.raw());
        fdr_dwfilm_bwd(&ctx, pre.raw(), None, pre.raw(), pack.raw(), out.raw(), g, [0, 2, 8, 8], DType::F32)
            .unwrap();
        assert_eq!(read_pod::<f32>(&ctx, g[0], 18), vec![0.0; 18]);
        assert!(fdr_dwfilm_pack(&ctx, g, pack.raw(), 2, DType::F32).is_ok());
        for shared in 0..4 {
            let (table, mut p) = (buf(2 * DWFILM_PACK_STRIDE), g);
            p[shared] = table.raw();
            assert!(fdr_dwfilm_pack(&ctx, p, table.raw(), 2, DType::F32).is_err());
        }
        if ctx.caps().shader_f16 {
            let odd = raw_buf(ctx.wgpu_device(), 18, wgpu::BufferUsages::STORAGE);
            let err = |r: Result<()>| assert!(r.unwrap_err().to_string().contains("multiple of 4"));
            err(fdr_dwfilm_pack(&ctx, [&odd, g[1], g[2], g[3]], pack.raw(), 1, DType::F16));
            err(fdr_dwfilm_fwd(&ctx, pre.raw(), Some(&odd), pack.raw(), out.raw(), [1, 1, 3, 3], DType::F16));
            err(fdr_dwfilm_bwd(
                &ctx,
                pre.raw(),
                None,
                &odd,
                pack.raw(),
                out.raw(),
                g,
                [1, 1, 3, 3],
                DType::F16,
            ));
        }
    }
}
