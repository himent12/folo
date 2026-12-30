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

use super::fdr_mhc::{check_aligned_storage_fit, check_u32_len};
use super::fdr_train::TANH_SAFE_HELPER;
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_MAIN_64, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io, spec_f16_flags,
    typed_io, use_subgroups, wg256_entry, wgsl_tree256_sum,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// `F32` values per channel in the [`fdr_dwfilm_pack`] table.
pub const DWFILM_PACK_STRIDE: usize = 16;
/// Partial sums per tile and channel: 9 weights, bias, `gamma`, `shift`.
const DWFILM_GRADS: usize = 12;

/// Output pixels per tile side.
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

/// `silu` for one scalar or vector type.
fn silu_fn(name: &str, vec4: bool) -> String {
    let (ty, one, zero) =
        if vec4 { ("vec4<f32>", "vec4<f32>(1.0)", "vec4<f32>(0.0)") } else { ("f32", "1.0", "0.0") };
    format!(
        "fn {name}(x: {ty}) -> {ty} {{ let e = exp(-abs(x)); return select(x * e, x, x >= {zero}) * ({one} / ({one} + e)); }}\n"
    )
}

/// `(silu(x), silu'(x))` with the CPU reference's formula: finite at any finite `x`, NaN wherever it is NaN.
const SILU_PAIR: &str = "\
fn silu_pair(x: f32) -> vec2<f32> {\n\
  let e = exp(-abs(x)); let r = 1.0 / (1.0 + e); let s = select(e * r, r, x >= 0.0);\n\
  return vec2<f32>(x * s, s + x * (e * r * r));\n\
}\n";

fn act_f16(spec: &Spec) -> bool {
    spec.is_f16() && spec.get_bool("ACT_F16")
}

fn gen_pack(spec: &Spec) -> String {
    let p_f16 = spec.is_f16() && spec.get_bool("P_F16");
    format!(
        "{}{TANH_SAFE_HELPER}{}{WGSL_MAIN_64}\
         \x20 let c = linear_id(wid, nwg, lid, 64u); if (c >= pu(0u)) {{ return; }}\n\
         \x20 let w = c * 9u; let o = c * 4u; let t = tanh_safe(ld_p(G[c]));\n\
         \x20 PACK[o] = vec4<f32>(ld_p(W[w]), ld_p(W[w + 1u]), ld_p(W[w + 2u]), ld_p(W[w + 3u]));\n\
         \x20 PACK[o + 1u] = vec4<f32>(ld_p(W[w + 4u]), ld_p(W[w + 5u]), ld_p(W[w + 6u]), ld_p(W[w + 7u]));\n\
         \x20 PACK[o + 2u] = vec4<f32>(ld_p(W[w + 8u]), ld_p(B[c]), 1.0 + t, ld_p(S[c]));\n\
         \x20 PACK[o + 3u] = vec4<f32>(1.0 - t * t, 0.0, 0.0, 0.0);\n}}\n",
        scalar_io("PE", "ld_p", None, p_f16),
        emit_binds(&[("W", "PE"), ("B", "PE"), ("G", "PE"), ("S", "PE")], &[("PACK", "vec4<f32>")]),
    )
}

/// Entry point and tile decode shared by the forward and backward kernels. Lane `tid` writes the four pixels
/// from `(oy, ox)`. The workgroup is flat because WGSL subgroup builtins need a one-dimensional one here.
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

/// `silu(PRE + CTX)` halo load into `arr` (`side × side`, origin `-pad`), running `store` per element.
fn halo_loop(side: usize, pad: usize, body: &str) -> String {
    let n = side * side;
    format!(
        "  for (var idx = lid; idx < {n}u; idx += 64u) {{\n\
         \x20   let sy = idx / {side}u; let sx = idx - sy * {side}u; let iy = y0 + i32(sy) - {pad}; let ix = x0 + i32(sx) - {pad};\n\
         \x20   let inside = valid && iy >= 0 && iy < h && ix >= 0 && ix < w;\n\
         {body}  }}\n  workgroupBarrier();\n"
    )
}

/// The nine packed weights as `w0..w8`.
const LOAD_WEIGHTS: &str = "\
  let k0 = PACK[c * 4u]; let k1 = PACK[c * 4u + 1u]; let k2 = PACK[c * 4u + 2u];\n\
  let w0 = k0.x; let w1 = k0.y; let w2 = k0.z; let w3 = k0.w; let w4 = k1.x; let w5 = k1.y; let w6 = k1.z; let w7 = k1.w; let w8 = k2.x;\n";

fn load_sum(ctx: bool) -> &'static str {
    if ctx { "ld_a(PRE[p]) + ld_a(CTX[p])" } else { "ld_a(PRE[p])" }
}

fn gen_fwd(spec: &Spec) -> String {
    let (f16, vec4, ctx) = (act_f16(spec), spec.get_bool("VEC4"), spec.get_bool("HAS_CTX"));
    let side = TILE + 2;
    let mut s = format!(
        "{}{}{}{}{}var<workgroup> hs: array<f32, {}>;\n{}",
        scalar_io("AE", "ld_a", None, f16),
        typed_io("HE", "ld_h", Some("st_h"), f16, vec4),
        silu_fn("silu1", false),
        silu_fn("silu4", true),
        emit_binds(&[("PRE", "AE"), ("CTX", "AE"), ("PACK", "vec4<f32>")], &[("H", "HE")]),
        side * side,
        tile_head(false),
    );
    s.push_str(&halo_loop(
        side,
        1,
        &format!(
            "    var v = 0.0;\n    if (inside) {{ let p = base + u32(iy * w + ix); v = silu1({}); }}\n    hs[idx] = v;\n",
            load_sum(ctx)
        ),
    ));
    s.push_str("  if (!valid || oy >= h || ox >= w) { return; }\n");
    s.push_str(LOAD_WEIGHTS);
    s.push_str("  var q = vec4<f32>(k2.y);\n");
    for ky in 0..3 {
        let _ = writeln!(s, "  {{ let r = (tid.y + {ky}u) * {side}u + tid.x * 4u;");
        for j in 0..6 {
            let _ = writeln!(s, "    let x{j} = hs[r + {j}u];");
        }
        for kx in 0..3 {
            let _ = writeln!(
                s,
                "    q = fma(vec4<f32>(x{kx}, x{}, x{}, x{}), vec4<f32>(w{}), q);",
                kx + 1,
                kx + 2,
                kx + 3,
                ky * 3 + kx
            );
        }
        s.push_str("  }\n");
    }
    s.push_str("  let y = silu4(q * k2.z + k2.w); let out = base + u32(oy * w + ox);\n");
    if vec4 {
        s.push_str("  H[out / 4u] = st_h(y);\n");
    } else {
        s.push_str("  H[out] = st_h(y.x);\n");
        for (j, comp) in ["y", "z", "w"].iter().enumerate() {
            let j = j + 1;
            let _ = writeln!(s, "  if (ox + {j} < w) {{ H[out + {j}u] = st_h(y.{comp}); }}");
        }
    }
    s.push_str("}\n");
    s
}

fn gen_bwd(spec: &Spec) -> String {
    let (f16, vec4, ctx) = (act_f16(spec), spec.get_bool("VEC4"), spec.get_bool("HAS_CTX"));
    let sg = spec.is_subgroups();
    let (hs, ds) = (TILE + 4, TILE + 2);
    let red = if sg { 2 } else { 64 };
    let mut s = format!(
        "{}{}{SILU_PAIR}{}var<workgroup> hs: array<f32, {}>;\nvar<workgroup> ds: array<f32, {}>;\nvar<workgroup> dq: array<f32, {}>;\n",
        scalar_io("AE", "ld_a", None, f16),
        typed_io("DE", "ld_d", Some("st_d"), f16, vec4),
        emit_binds(
            &[("PRE", "AE"), ("CTX", "AE"), ("DY", "AE"), ("PACK", "vec4<f32>")],
            &[("DZ", "DE"), ("PART", "vec4<f32>")],
        ),
        hs * hs,
        TILE * TILE,
        ds * ds,
    );
    for r in 0..3 {
        let _ = writeln!(s, "var<workgroup> red{r}: array<vec4<f32>, {red}>;");
    }
    s.push_str(&tile_head(sg));
    // 1. silu(z) over the 2-pixel halo, silu'(z) over the tile.
    s.push_str(&halo_loop(
        hs,
        2,
        &format!(
            "    var v = vec2<f32>(0.0);\n    if (inside) {{ let p = base + u32(iy * w + ix); v = silu_pair({}); }}\n    hs[idx] = v.x;\n\
             \x20   if (sy >= 2u && sy < {hi}u && sx >= 2u && sx < {hi}u) {{ ds[(sy - 2u) * {TILE}u + sx - 2u] = v.y; }}\n",
            load_sum(ctx),
            hi = TILE + 2,
        ),
    ));
    s.push_str(LOAD_WEIGHTS);
    s.push_str("  var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0); var acc2 = vec4<f32>(0.0);\n");
    // 2. Gradient at the depthwise output over the 1-pixel halo; bias, gamma and shift sums over the tile.
    let mut conv = String::from("k2.y");
    for k in 0..9 {
        conv = format!("fma(w{k}, hs[r{} + {}u], {conv})", k / 3, k % 3);
    }
    s.push_str(&halo_loop(
        ds,
        1,
        &format!(
            "    var v = 0.0;\n    if (inside) {{\n\
             \x20     let r0 = sy * {hs}u + sx; let r1 = r0 + {hs}u; let r2 = r1 + {hs}u;\n\
             \x20     let q = {conv};\n\
             \x20     let du = ld_a(DY[base + u32(iy * w + ix)]) * silu_pair(q * k2.z + k2.w).y; v = du * k2.z;\n\
             \x20     if (sy >= 1u && sy < {hi}u && sx >= 1u && sx < {hi}u) {{ acc2 += vec4<f32>(0.0, v, du * q, du); }}\n\
             \x20   }}\n    dq[idx] = v;\n",
            hi = TILE + 1,
        ),
    ));
    // 3. Transposed depthwise times silu'(z), and the nine weight sums.
    s.push_str("  if (valid && oy < h && ox < w) {\n    var dz = vec4<f32>(0.0);\n");
    for ky in 0..3 {
        let _ = writeln!(s, "    {{ let r = (tid.y + {}u) * {ds}u + tid.x * 4u;", 2 - ky);
        for j in 0..6 {
            let _ = writeln!(s, "      let x{j} = dq[r + {j}u];");
        }
        for kx in 0..3 {
            let o = 2 - kx;
            let _ = writeln!(
                s,
                "      dz = fma(vec4<f32>(x{o}, x{}, x{}, x{}), vec4<f32>(w{}), dz);",
                o + 1,
                o + 2,
                o + 3,
                ky * 3 + kx
            );
        }
        s.push_str("    }\n");
    }
    let _ = writeln!(
        s,
        "    let q0 = (tid.y + 1u) * {ds}u + tid.x * 4u + 1u; let gv = vec4<f32>(dq[q0], dq[q0 + 1u], dq[q0 + 2u], dq[q0 + 3u]);"
    );
    for ky in 0..3 {
        let _ = writeln!(s, "    {{ let r = (tid.y + {}u) * {hs}u + tid.x * 4u + 1u;", ky + 1);
        for j in 0..6 {
            let _ = writeln!(s, "      let x{j} = hs[r + {j}u];");
        }
        for kx in 0..3 {
            let k = ky * 3 + kx;
            let _ = writeln!(
                s,
                "      acc{}.{} += dot(gv, vec4<f32>(x{kx}, x{}, x{}, x{}));",
                k / 4,
                ["x", "y", "z", "w"][k % 4],
                kx + 1,
                kx + 2,
                kx + 3
            );
        }
        s.push_str("    }\n");
    }
    let _ = writeln!(
        s,
        "    let d0 = tid.y * {TILE}u + tid.x * 4u; dz *= vec4<f32>(ds[d0], ds[d0 + 1u], ds[d0 + 2u], ds[d0 + 3u]); let out = base + u32(oy * w + ox);"
    );
    if vec4 {
        s.push_str("    DZ[out / 4u] = st_d(dz);\n");
    } else {
        s.push_str("    DZ[out] = st_d(dz.x);\n");
        for (j, comp) in ["y", "z", "w"].iter().enumerate() {
            let j = j + 1;
            let _ = writeln!(s, "    if (ox + {j} < w) {{ DZ[out + {j}u] = st_d(dz.{comp}); }}");
        }
    }
    s.push_str("  }\n");
    // 4. Sum the tile's 12 partials.
    if sg {
        for r in 0..3 {
            let _ = writeln!(s, "  let r{r} = subgroupAdd(acc{r});");
        }
        s.push_str("  let sg = min(sgid, 1u); if (lane == 0u) { red0[sg] = r0; red1[sg] = r1; red2[sg] = r2; }\n  workgroupBarrier();\n");
    } else {
        s.push_str(
            "  red0[lid] = acc0; red1[lid] = acc1; red2[lid] = acc2;\n  workgroupBarrier();\n\
             \x20 for (var n = 32u; n > 1u; n >>= 1u) { if (lid < n) { red0[lid] += red0[lid + n]; red1[lid] += red1[lid + n]; red2[lid] += red2[lid + n]; } workgroupBarrier(); }\n",
        );
    }
    s.push_str(
        "  if (lid == 0u && valid) {\n    let o = ((c * pu(6u) + bc / cd) * tiles + ty * pu(4u) + tx) * 3u;\n\
         \x20   PART[o] = red0[0] + red0[1]; PART[o + 1u] = red1[0] + red1[1]; PART[o + 2u] = red2[0] + red2[1];\n  }\n}\n",
    );
    s
}

fn gen_reduce(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let n = if sg { 8 } else { 256 };
    let mut s = emit_binds(
        &[("PART", "vec4<f32>"), ("PACK", "vec4<f32>")],
        &[("DW", "f32"), ("DB", "f32"), ("DG", "f32"), ("DS", "f32")],
    );
    for r in 0..3 {
        let _ = writeln!(s, "var<workgroup> red{r}: array<vec4<f32>, {n}>;");
    }
    s.push_str(
        "fn dwfilm_reduce(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20 let c = wid.y * nwg.x + wid.x; let n = pu(1u); let valid = c < pu(0u);\n\
         \x20 var acc0 = vec4<f32>(0.0); var acc1 = vec4<f32>(0.0); var acc2 = vec4<f32>(0.0);\n\
         \x20 if (valid) { for (var i = lid; i < n; i += 256u) { let o = (c * n + i) * 3u; acc0 += PART[o]; acc1 += PART[o + 1u]; acc2 += PART[o + 2u]; } }\n",
    );
    if sg {
        for r in 0..3 {
            let _ = writeln!(s, "  let r{r} = subgroupAdd(acc{r});");
        }
        s.push_str("  let sg = min(sgid, 7u); if (lane == 0u) { red0[sg] = r0; red1[sg] = r1; red2[sg] = r2; }\n  workgroupBarrier();\n");
    } else {
        s.push_str("  red0[lid] = acc0; red1[lid] = acc1; red2[lid] = acc2;\n");
        for r in 0..3 {
            s.push_str(&wgsl_tree256_sum(&format!("red{r}")));
        }
    }
    let sum = |r: usize| {
        if sg { crate::kernels::wgsl_sum8(&format!("red{r}")) } else { format!("red{r}[0]") }
    };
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
    check_aligned_storage_fit(ctx, weight, prod(&[c, 9])?, p_dtype, "fdr_dwfilm_pack weight")?;
    for (buf, label) in
        [(bias, "fdr_dwfilm_pack bias"), (gamma, "fdr_dwfilm_pack gamma"), (shift, "fdr_dwfilm_pack shift")]
    {
        check_aligned_storage_fit(ctx, buf, c, p_dtype, label)?;
    }
    check_aligned_storage_fit(
        ctx,
        pack,
        prod(&[c, DWFILM_PACK_STRIDE])?,
        DType::F32,
        "fdr_dwfilm_pack table",
    )?;
    super::check_no_rw_alias(&[Some(weight), Some(bias), Some(gamma), Some(shift)], &[Some(pack)], OP)?;
    if c == 0 {
        return Ok(());
    }
    check_u32_len(prod(&[c, DWFILM_PACK_STRIDE])?, OP)?;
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
    check_aligned_storage_fit(ctx, pre, t.elems, dtype, "fdr_dwfilm_fwd pre")?;
    if let Some(cls) = cls {
        check_aligned_storage_fit(ctx, cls, t.elems, dtype, "fdr_dwfilm_fwd cls")?;
    }
    check_aligned_storage_fit(ctx, pack, c * DWFILM_PACK_STRIDE, DType::F32, "fdr_dwfilm_fwd table")?;
    check_aligned_storage_fit(ctx, out, t.elems, dtype, "fdr_dwfilm_fwd out")?;
    super::check_no_rw_alias(&[Some(pre), cls, Some(pack)], &[Some(out)], OP)?;
    if t.elems == 0 {
        return Ok(());
    }
    let spec = spec_f16_flags(
        Spec::new().bool("VEC4", w.is_multiple_of(4)).bool("HAS_CTX", cls.is_some()),
        &[("ACT_F16", dtype == DType::F16)],
    );
    let k = ctx.kernel(&FDR_DWFILM_FWD, spec)?;
    let p = push_uz(Params::new(), &[t.groups, h, w, c, t.x, t.y])?;
    ctx.dispatch(
        &k,
        &[pre, cls.unwrap_or(ctx.dummy()), pack, out],
        &p,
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
    check_aligned_storage_fit(ctx, pre, t.elems, dtype, "fdr_dwfilm_bwd pre")?;
    if let Some(cls) = cls {
        check_aligned_storage_fit(ctx, cls, t.elems, dtype, "fdr_dwfilm_bwd cls")?;
    }
    check_aligned_storage_fit(ctx, dy, t.elems, dtype, "fdr_dwfilm_bwd dy")?;
    check_aligned_storage_fit(ctx, pack, c * DWFILM_PACK_STRIDE, DType::F32, "fdr_dwfilm_bwd table")?;
    check_aligned_storage_fit(ctx, dz, t.elems, dtype, "fdr_dwfilm_bwd dz")?;
    for (i, buf) in grads.into_iter().enumerate() {
        let n = if i == 0 { c * 9 } else { c };
        check_aligned_storage_fit(ctx, buf, n, DType::F32, "fdr_dwfilm_bwd grads")?;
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
    check_aligned_storage_fit(ctx, part.raw(), part_elems, DType::F32, "fdr_dwfilm_bwd part")?;
    let sg = use_subgroups(ctx);
    let spec = spec_f16_flags(
        Spec::new().bool("VEC4", w.is_multiple_of(4)).bool("HAS_CTX", cls.is_some()),
        &[("ACT_F16", dtype == DType::F16)],
    )
    .subgroups(sg);
    let k = ctx.kernel(&FDR_DWFILM_BWD, spec)?;
    let p = push_uz(Params::new(), &[t.groups, h, w, c, t.x, t.y, b])?;
    ctx.dispatch(
        &k,
        &[pre, cls.unwrap_or(ctx.dummy()), dy, pack, dz, part.raw()],
        &p,
        ctx.grid_1d(t.groups as u64 * 64, 64)?,
    )?;
    let k = ctx.kernel(&FDR_DWFILM_REDUCE, Spec::new().subgroups(sg))?;
    let p = push_uz(Params::new(), &[c, t.groups / c])?;
    ctx.dispatch(&k, &[part.raw(), pack, dw, db, dg, ds], &p, ctx.grid_1d(c as u64 * 256, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{assert_close_slice, assert_no_const_nonfinite};
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, f16_round, raw_buf, read_dtype, read_pod, sg_guard, upload_dtype, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn dwfilm_wgsl_is_portable_and_clean() {
        for (f16, vec4, cls) in [(false, false, false), (true, true, true), (true, false, true)] {
            let spec =
                || spec_f16_flags(Spec::new().bool("VEC4", vec4).bool("HAS_CTX", cls), &[("ACT_F16", f16)]);
            for def in [&FDR_DWFILM_FWD, &FDR_DWFILM_BWD] {
                let wgsl = portable_wgsl(def, spec());
                assert_eq!(wgsl.contains("enable f16"), f16);
                assert!(!wgsl.contains("subgroup") && !wgsl.contains("atomic"), "{wgsl}");
                assert_no_const_nonfinite(&wgsl, "fdr_dwfilm");
            }
        }
        for wgsl in [
            portable_wgsl(&FDR_DWFILM_PACK, spec_f16_flags(Spec::new(), &[("P_F16", false)])),
            portable_wgsl(&FDR_DWFILM_REDUCE, Spec::new()),
        ] {
            assert!(!wgsl.contains("subgroup") && !wgsl.contains("atomic"), "{wgsl}");
        }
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

    /// `(h, dz, [dw, db, dgamma, dshift])` by direct summation in `f64`.
    fn cpu_ref(k: &Case) -> (Vec<f32>, Vec<f32>, [Vec<f32>; 4]) {
        let [b, c, h, w] = k.dims;
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let dsilu = |x: f64| {
            let s = 1.0 / (1.0 + (-x).exp());
            s + x * s * (1.0 - s)
        };
        let n = b * c * h * w;
        let (mut y, mut dz) = (vec![0.0f64; n], vec![0.0f64; n]);
        let (mut dw, mut db, mut dg, mut ds) =
            (vec![0.0f64; c * 9], vec![0.0f64; c], vec![0.0f64; c], vec![0.0f64; c]);
        for i in 0..b * c {
            let (ch, base) = (i % c, i * h * w);
            let z = |p: usize| k.pre[p] as f64 + k.cls.as_ref().map_or(0.0, |v| v[p] as f64);
            let t = (k.gamma[ch] as f64).tanh();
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
                let u = q * (1.0 + t) + k.shift[ch] as f64;
                let o = base + oy * w + ox;
                y[o] = silu(u);
                let du = k.dy[o] as f64 * dsilu(u);
                let dq = du * (1.0 + t);
                for (j, p) in taps() {
                    dw[ch * 9 + j] += dq * silu(z(p));
                    dz[p] += dq * k.weight[ch * 9 + j] as f64 * dsilu(z(p));
                }
                db[ch] += dq;
                dg[ch] += du * q * (1.0 - t * t);
                ds[ch] += du;
            }
        }
        let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
        (f(y), f(dz), [f(dw), f(db), f(dg), f(ds)])
    }

    fn case(dims @ [b, c, h, w]: [usize; 4], cls: bool, f16: bool, rng: &mut Rng) -> Case {
        let mut vals = |n: usize, a: f32| -> Vec<f32> {
            let v: Vec<f32> = (0..n).map(|_| rng.uniform(-a, a)).collect();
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

    type Run = (Vec<f32>, Vec<f32>, Vec<Vec<f32>>);

    fn run(ctx: &GpuContext, k: &Case, dt: DType) -> Run {
        let [b, c, h, w] = k.dims;
        let n = b * c * h * w;
        let up = |v: &[f32]| upload_dtype(ctx, v, dt);
        let (pre, dy) = (up(&k.pre), up(&k.dy));
        let cls = k.cls.as_ref().map(|v| up(v));
        let params = [&k.weight, &k.bias, &k.gamma, &k.shift].map(|v| upload_pod(ctx, v));
        let pack = ctx.alloc(DType::F32.bytes(c * DWFILM_PACK_STRIDE)).unwrap();
        fdr_dwfilm_pack(ctx, params.each_ref().map(|p| p.raw()), pack.raw(), c, DType::F32).unwrap();
        let (y, dz) = (ctx.alloc(dt.bytes(n)).unwrap(), ctx.alloc(dt.bytes(n)).unwrap());
        let lens = [c * 9, c, c, c];
        let grads = lens.map(|n| ctx.alloc(DType::F32.bytes(n)).unwrap());
        let cls = cls.as_ref().map(|t| t.raw());
        fdr_dwfilm_fwd(ctx, pre.raw(), cls, pack.raw(), y.raw(), k.dims, dt).unwrap();
        let g = grads.each_ref().map(|p| p.raw());
        fdr_dwfilm_bwd(ctx, pre.raw(), cls, dy.raw(), pack.raw(), dz.raw(), g, k.dims, dt).unwrap();
        let out = grads.iter().zip(lens).map(|(buf, n)| read_pod(ctx, buf.raw(), n)).collect();
        (read_dtype(ctx, y.raw(), n, dt), read_dtype(ctx, dz.raw(), n, dt), out)
    }

    /// Every tile edge, partial tiles, single rows and columns, both load widths, with and without subgroups.
    #[test]
    fn dwfilm_matches_cpu_across_tiles_dtypes_and_portable_path() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2901);
        let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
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
            for &dt in dtypes {
                let k = case(dims, i % 2 == 0, dt == DType::F16, &mut rng);
                let (y, dz, grads) = cpu_ref(&k);
                let tol = if dt == DType::F32 { 3e-5 } else { 4e-3 };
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

    /// NaN and overflow reach exactly the elements they reach in the reference (so `GradScaler` sees them),
    /// and huge finite inputs stay finite.
    #[test]
    fn dwfilm_propagates_non_finite_values_like_the_reference() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2902);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30] {
            let mut k = case([1, 2, 20, 20], true, false, &mut rng);
            k.pre[5 * 20 + 5] = bad;
            let (y, dz, grads) = run(&ctx, &k, DType::F32);
            let (ry, rdz, rgrads) = cpu_ref(&k);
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
        let fwd = |p: &wgpu::Buffer, o: &wgpu::Buffer, dims| {
            fdr_dwfilm_fwd(&ctx, p, None, pack.raw(), o, dims, DType::F32)
        };
        assert!(fwd(pre.raw(), out.raw(), [1, 2, 8, 8]).is_ok());
        assert!(fwd(pre.raw(), pre.raw(), [1, 2, 8, 8]).is_err(), "aliased output");
        assert!(fwd(pre.raw(), out.raw(), [64, 2, 64, 64]).is_err(), "short input");
        assert!(fwd(pre.raw(), out.raw(), [0, 2, 8, 8]).is_ok());
        let grads = [buf(18), buf(2), buf(2), buf(2)];
        let g = grads.each_ref().map(|p| p.raw());
        fdr_dwfilm_bwd(&ctx, pre.raw(), None, pre.raw(), pack.raw(), out.raw(), g, [0, 2, 8, 8], DType::F32)
            .unwrap();
        assert_eq!(read_pod::<f32>(&ctx, g[0], 18), vec![0.0; 18], "an empty batch has zero gradients");
        assert!(fdr_dwfilm_pack(&ctx, g, pack.raw(), 2, DType::F32).is_ok());
        for shared in [0, 1, 2, 3] {
            // Large enough for either role, so only the aliasing is wrong.
            let table = buf(2 * DWFILM_PACK_STRIDE);
            let mut p = g;
            p[shared] = table.raw();
            assert!(fdr_dwfilm_pack(&ctx, p, table.raw(), 2, DType::F32).is_err(), "table aliases {shared}");
        }
        if ctx.caps().shader_f16 {
            // WebGPU binds storage in multiples of 4 bytes, which nine `F16` elements are not.
            let odd = raw_buf(ctx.wgpu_device(), 18, wgpu::BufferUsages::STORAGE);
            let err = |r: Result<()>| assert!(r.unwrap_err().to_string().contains("multiple of 4"));
            err(fdr_dwfilm_pack(&ctx, [&odd, g[1], g[2], g[3]], pack.raw(), 1, DType::F16));
            let (dims, f16) = ([1, 1, 3, 3], DType::F16);
            err(fdr_dwfilm_fwd(&ctx, pre.raw(), Some(&odd), pack.raw(), out.raw(), dims, f16));
            err(fdr_dwfilm_bwd(&ctx, pre.raw(), None, &odd, pack.raw(), out.raw(), g, dims, f16));
        }
    }
}
