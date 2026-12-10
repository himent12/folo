//! The input gradient ([`conv2d_backward_input`]): fused 2×2 sub-pixel conv (`CONV_MODE` 1 + `SUBPIXEL`),
//! tap-masked stride phases (`CONV_MODE` 2 + `PHASE`), tap-masked transposed conv (`CONV_MODE` 2), transposed-A
//! GEMM for 1×1 convs, and the direct depthwise kernel.

use std::fmt::Write as _;

use super::depthwise::{DEPTHWISE_GRAD, DW_TILE_H, DW_TILE_W, DW_TILED_MAX_K, DW_TILED_MIN_K, DW_VX};
use super::{Conv2dDesc, check_grad_desc, conv_spec, coop_grad, split};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::{
    self, BatchStrides, GEMM, GemmDesc, base_spec, gemm_params, grid_mn, matmul_spec,
};
use crate::kernels::{check_buf, coop, prod};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

pub(super) static SUBPIXEL_PACK: KernelDef = KernelDef {
    name: "conv2d_subpixel_pack",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> W: array<T>;\n\
         @group(0) @binding(2) var<storage, read_write> PK: array<T>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
         \x20 let cin_g = pu(1u); let cout_g = pu(2u);\n\
         \x20 let t = i & 3u; var q = i >> 2u; let co = q % cout_g; q = q / cout_g;\n\
         \x20 let sp = q & 3u; q = q >> 2u; let ci = q % cin_g; let g = q / cin_g;\n\
         \x20 let ky = i32(sp >> 1u) + i32(pu(3u)) - i32((t >> 1u) * 2u);\n\
         \x20 let kx = i32(sp & 1u) + i32(pu(4u)) - i32((t & 1u) * 2u);\n\
         \x20 var v = T(0.0);\n\
         \x20 if (ky >= 0 && ky < 3 && kx >= 0 && kx < 3) { v = W[(((g * cout_g + co) * cin_g + ci) * 3u + u32(ky)) * 3u + u32(kx)]; }\n\
         \x20 PK[i] = v;\n}\n",
    ),
};

pub(super) static PHASE_PACK: KernelDef = KernelDef {
    name: "conv2d_phase_pack",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> W: array<T>;\n\
         @group(0) @binding(2) var<storage, read_write> PK: array<T>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
         \x20 let cin_g = pu(2u); let cout_g = pu(3u);\n\
         \x20 let t = i % TMAX; var q = i / TMAX; let co = q % cout_g; q = q / cout_g;\n\
         \x20 let ci = q % cin_g; q = q / cin_g; let g = q % pu(1u); let ph = q / pu(1u);\n\
         \x20 let rh = ph / pu(5u); let rw = ph % pu(5u); if (rh >= KH || rw >= KW) { return; }\n\
         \x20 let nh = (KH - rh + SH - 1u) / SH; let nw = (KW - rw + SW - 1u) / SW; if (t >= nh * nw) { return; }\n\
         \x20 PK[ph * pu(4u) + ((g * cin_g + ci) * cout_g + co) * nh * nw + t] = W[(((g * cout_g + co) * cin_g + ci) * KH + (rh + SH * (t / nw))) * KW + (rw + SW * (t % nw))];\n}\n",
    ),
};

/// Emits the 4-cell pixel-shuffle scatter body (shared by GEMM's 2-row and coop's 1-row epilogues).
fn emit_subpixel_scatter(
    s: &mut String,
    arr: &str,
    vc: bool,
    vc_rows: &[(&str, &str, &str)],
    cast_v: impl Fn(&str) -> String,
    mut emit_scalar_cell: impl FnMut(&mut String, usize),
) {
    if vc {
        s.push_str(
            "      let u0 = cell0 / OW; let vx0 = cell0 - u0 * OW;\n\
             \x20     var u1 = u0; var vx1 = vx0 + 2u; if (vx1 >= OW) { vx1 -= OW; u1 += 1u; }\n",
        );
        for &(qy, v0, v1) in vc_rows {
            let _ = writeln!(
                s,
                "      if (u0 * 2u{qy} < XH) {{ {arr}[(ch_off + (u0 * 2u{qy}) * XW + vx0 * 2u) / 4u] = {}; }}\n\
                 \x20     if (u1 * 2u{qy} < XH) {{ {arr}[(ch_off + (u1 * 2u{qy}) * XW + vx1 * 2u) / 4u] = {}; }}",
                cast_v(v0),
                cast_v(v1)
            );
        }
    } else {
        s.push_str("      var su = cell0 / OW; var sv = cell0 - su * OW;\n");
        for c in 0..4 {
            s.push_str("      { let ix = sv * 2u;\n");
            emit_scalar_cell(s, c);
            s.push_str("      }\n");
            if c < 3 {
                s.push_str("      sv += 1u; if (sv == OW) { sv = 0u; su += 1u; }\n");
            }
        }
    }
}

fn emit_subpixel_pair(s: &mut String, arr: &str, qy: &str, e0: &str, e1: &str) {
    let _ = writeln!(
        s,
        "        let iy{0} = su * 2u{qy}; if (iy{0} < XH) {{ if (ix < XW) {{ {arr}[ch_off + iy{0} * XW + ix] = {e0}; }} if (ix + 1u < XW) {{ {arr}[ch_off + iy{0} * XW + ix + 1u] = {e1}; }} }}",
        if qy.contains('1') { "1" } else { "0" }
    );
}

/// Fused 2×2 pixel-shuffle epilogue for the regular GEMM generator (`CONV_MODE` 1 + `SUBPIXEL`).
pub(crate) fn subpixel_epilogue_gemm(tm: u32, tn: u32, wgx: u32, wgy: u32, vc: bool, c_f16: bool) -> String {
    let mut s = String::from("  let XH = pu(28u); let XW = pu(29u); let cin = M >> 2u;\n");
    let cs = |e: String| if c_f16 { format!("f16({e})") } else { e };
    for i in 0..tm / 4 {
        let _ = writeln!(
            s,
            "  {{\n    let ci = (m0 >> 2u) + {}u + ty;\n    if (ci < cin) {{\n      let ch_off = offC + ci * ldc;",
            i * wgy
        );
        for j in 0..tn / 4 {
            let (a0, a1, b0, b1) = (
                format!("acc_{}_{j}", i * 4),
                format!("acc_{}_{j}", i * 4 + 1),
                format!("acc_{}_{j}", i * 4 + 2),
                format!("acc_{}_{j}", i * 4 + 3),
            );
            let _ = writeln!(s, "      {{\n        let cell0 = n0 + ({}u + tx) * 4u;", j * wgx);
            if vc {
                let _ = writeln!(
                    s,
                    "        let p0 = vec4<f32>({a0}.x, {a1}.x, {a0}.y, {a1}.y); let p1 = vec4<f32>({a0}.z, {a1}.z, {a0}.w, {a1}.w);\n\
                     \x20       let p2 = vec4<f32>({b0}.x, {b1}.x, {b0}.y, {b1}.y); let p3 = vec4<f32>({b0}.z, {b1}.z, {b0}.w, {b1}.w);"
                );
            }
            let comps = ["x", "y", "z", "w"];
            emit_subpixel_scatter(
                &mut s,
                "C",
                vc,
                &[("", "p0", "p1"), (" + 1u", "p2", "p3")],
                |v| if c_f16 { format!("vec4<f16>({v})") } else { v.into() },
                |out, c| {
                    emit_subpixel_pair(
                        out,
                        "C",
                        "",
                        &cs(format!("{a0}.{}", comps[c])),
                        &cs(format!("{a1}.{}", comps[c])),
                    );
                    emit_subpixel_pair(
                        out,
                        "C",
                        " + 1u",
                        &cs(format!("{b0}.{}", comps[c])),
                        &cs(format!("{b1}.{}", comps[c])),
                    );
                },
            );
            s.push_str("      }\n");
        }
        s.push_str("    }\n  }\n");
    }
    s
}

/// Fused 2×2 pixel-shuffle epilogue for the tensor-core generator (`CONV_MODE` 1 + `SUBPIXEL`).
pub(crate) fn subpixel_epilogue_coop(fm: u32, fnn: u32, vc: bool) -> String {
    let mut s = String::from(
        "  let XH = pu(28u); let XW = pu(29u); let cin = M >> 2u;\n\
         \x20 let s_row = (lane & 31u) >> 2u; let s_c4 = s_row >> 1u; let s_qy = s_row & 1u; let s_j0 = (lane & 3u) * 4u;\n\
         \x20 let cbase = sg * 256u;\n",
    );
    let pairs = [
        ("CT(v0.x)", "CT(v0.y)"),
        ("CT(v0.z)", "CT(v0.w)"),
        ("CT(v1.x)", "CT(v1.y)"),
        ("CT(v1.z)", "CT(v1.w)"),
    ];
    for i in 0..fm {
        for j in 0..fnn {
            let last = i + 1 == fm && j + 1 == fnn;
            let _ = writeln!(
                s,
                "  coopStoreT(acc{i}_{j}, &Cs[cbase], 16u);\n  subgroupBarrier();\n  {{\n\
                 \x20   let ci = ((m0 + wm * {}u + {}u) >> 2u) + s_c4;\n    let cell0 = n0 + wn * {}u + {}u + s_j0;\n\
                 \x20   let r0 = cbase + s_row * 32u + s_j0; let r1 = r0 + 16u;\n\
                 \x20   let v0 = vec4<f32>(Cs[r0], Cs[r1], Cs[r0 + 1u], Cs[r1 + 1u]);\n\
                 \x20   let v1 = vec4<f32>(Cs[r0 + 2u], Cs[r1 + 2u], Cs[r0 + 3u], Cs[r1 + 3u]);\n\
                 \x20   if (ci < cin) {{\n      let ch_off = offC + ci * ldc;",
                fm * 16,
                i * 16,
                fnn * 16,
                j * 16
            );
            emit_subpixel_scatter(
                &mut s,
                "MC",
                vc,
                &[(" + s_qy", "v0", "v1")],
                |v| format!("vec4<CT>({v})"),
                |out, c| emit_subpixel_pair(out, "MC", " + s_qy", pairs[c].0, pairs[c].1),
            );
            s.push_str(if last { "    }\n  }\n" } else { "    }\n  }\n  subgroupBarrier();\n" });
        }
    }
    s
}

/// Appends the `SUBPIXEL` 2×2 window constants to `spec` and builds its uniform parameters.
pub(crate) fn subpixel_spec_params(
    spec: Spec,
    d: &Conv2dDesc,
    g: &GemmDesc,
    (oh, ow, uh, uw, bh, bw): (usize, usize, usize, usize, i32, i32),
) -> Result<(Spec, Params)> {
    let spec = spec
        .bool("SUBPIXEL", true)
        .u32("KH", 2)
        .u32("KW", 2)
        .u32("SH", 1)
        .u32("SW", 1)
        .u32("DH", 1)
        .u32("DW", 1)
        .i32("PH", -bh)
        .i32("PW", -bw);
    let p = gemm_params(g)?.at(24).uz(oh)?.uz(ow)?.uz(uh)?.uz(uw)?.uz(d.h)?.uz(d.w)?;
    Ok((spec, p))
}

pub(crate) const PHASE_PIXEL: &str = "struct PPix { a: u32, b: u32 }\n\
    fn ppix_at(j: u32) -> PPix { return PPix(j / pu(33u), j % pu(33u)); }\n\
    fn ppix_off(p: PPix) -> u32 { return (pu(28u) + SH * p.a) * pu(25u) + pu(29u) + SW * p.b; }\n\
    fn ppix_next(p: ptr<function, PPix>) { (*p).b += 1u; if ((*p).b == pu(33u)) { (*p).b = 0u; (*p).a += 1u; } }\n";

/// One stride phase of a strided conv's input gradient.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phase {
    pub taps: (usize, usize),
    pub first: (usize, usize),
    pub base: (usize, usize),
    pub size: (usize, usize),
}

impl Phase {
    fn with_taps(d: &Conv2dDesc) -> Vec<Phase> {
        let axis = |r: usize, s: usize, p: usize, k: usize, len: usize| {
            let taps = if r < k { (k - r).div_ceil(s) } else { 0 };
            let first = (r + s - p % s) % s;
            let size = if first < len { (len - first).div_ceil(s) } else { 0 };
            (taps, first, (first + p - r) / s, size)
        };
        let (sh, sw) = d.win.stride;
        let (nh, nw) = (sh.min(d.win.kernel.0), sw.min(d.win.kernel.1));
        let mut out = Vec::with_capacity(nh * nw);
        for rh in 0..nh {
            for rw in 0..nw {
                let h = axis(rh, sh, d.win.padding.0, d.win.kernel.0, d.h);
                let w = axis(rw, sw, d.win.padding.1, d.win.kernel.1, d.w);
                out.push(Phase { taps: (h.0, w.0), first: (h.1, w.1), base: (h.2, w.2), size: (h.3, w.3) });
            }
        }
        out
    }

    pub(crate) fn spec(&self, spec: Spec) -> Spec {
        spec.bool("PHASE", true).u32("PTH", self.taps.0.max(1) as u32).u32("PTW", self.taps.1.max(1) as u32)
    }

    pub(crate) fn params(&self, mut p: Params) -> Result<Params> {
        p = p.at(28);
        for v in [self.first.0, self.first.1, self.base.0, self.base.1, self.size.0, self.size.1] {
            p = p.uz(v)?;
        }
        Ok(p)
    }
}

fn dx_gemm_desc(
    d: &Conv2dDesc,
    (m, n, k): (usize, usize, usize),
    (oh, ow): (usize, usize),
    a_off: usize,
    trans_a: bool,
) -> GemmDesc {
    let (cin_g, cout_g, hw_in, hw_out) = (d.c_in / d.groups, d.c_out / d.groups, d.h * d.w, oh * ow);
    let mut g = GemmDesc::new(m, n, k, trans_a, false, d.n);
    g.batch = (d.n, d.groups);
    g.lda = if trans_a { m } else { k };
    g.ldb = hw_out;
    g.ldc = hw_in;
    g.a = BatchStrides { offset: a_off, outer: 0, inner: m * k };
    g.b = BatchStrides { offset: 0, outer: d.c_out * hw_out, inner: cout_g * hw_out };
    g.c = BatchStrides { offset: 0, outer: d.c_in * hw_in, inner: cin_g * hw_in };
    g.dtype = d.dtype;
    g
}

fn subpixel_dims(d: &Conv2dDesc) -> Option<(usize, usize, usize, usize)> {
    Some((
        (d.c_in / d.groups).checked_mul(4)?,
        (d.c_out / d.groups).checked_mul(4)?,
        d.h.div_ceil(2).checked_mul(d.w.div_ceil(2))?,
        d.n.checked_mul(d.groups)?,
    ))
}

fn subpixel_fits(
    d: &Conv2dDesc,
    coop: bool,
    tile_mn: (usize, usize),
    max_wg: usize,
    max_binding: u64,
) -> bool {
    let cin_g = d.c_in / d.groups;
    if d.win.kernel != (3, 3)
        || d.win.stride != (2, 2)
        || d.win.dilation != (1, 1)
        || d.win.padding.0.max(d.win.padding.1) > i32::MAX as usize
        || d.is_depthwise()
        || (!coop && cin_g > 32)
    {
        return false;
    }
    let Some((m, k, n_cells, batch)) = subpixel_dims(d) else { return false };
    let Some(packed) = d.groups.checked_mul(m).and_then(|v| v.checked_mul(k)) else { return false };
    let z_lim = if coop { max_wg.min(65_535) } else { max_wg };
    packed <= u32::MAX as usize
        && d.dtype.bytes(packed) <= max_binding
        && (packed as u64).div_ceil(256) <= (max_wg as u64).saturating_mul(max_wg as u64)
        && m.div_ceil(tile_mn.0) <= max_wg
        && n_cells.div_ceil(tile_mn.1) <= max_wg
        && batch <= z_lim
}

fn subpixel_eligible(ctx: &GpuContext, d: &Conv2dDesc, coop: bool) -> bool {
    let Some((m, k, n_cells, _)) = subpixel_dims(d) else { return false };
    let tile_mn = if coop {
        coop::stride2_dx_tile(m, n_cells)
    } else {
        let mut g = GemmDesc::new(m, n_cells, k, false, false, d.n);
        g.batch = (d.n, d.groups);
        let cfg = gemm::pick_config_conv(ctx, &g);
        (cfg.bm as usize, cfg.bn as usize)
    };
    let caps = ctx.caps();
    subpixel_fits(
        d,
        coop,
        tile_mn,
        caps.max_workgroups_per_dim as usize,
        caps.max_buffer_size.min(caps.max_storage_buffer_binding_size),
    )
}

fn conv2d_backward_input_subpixel(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    grad: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    coop: bool,
) -> Result<bool> {
    let (oh, ow) = d.output()?;
    let (cin_g, cout_g, uh, uw) = (d.c_in / d.groups, d.c_out / d.groups, d.h.div_ceil(2), d.w.div_ceil(2));
    let (bh, bw) = ((d.win.padding.0 as i32 - 1).div_euclid(2), (d.win.padding.1 as i32 - 1).div_euclid(2));
    let (off_h, off_w) = ((d.win.padding.0 as i32 - 2 * bh) as u32, (d.win.padding.1 as i32 - 2 * bw) as u32);
    let (m, n_cells, k_dim) = (4 * cin_g, uh * uw, 4 * cout_g);
    let threads = prod(&[d.groups, m, k_dim])?;
    let packed = ctx.alloc(d.dtype.bytes(threads))?;
    let pack_k = ctx.kernel(&SUBPIXEL_PACK, Spec::new().f16(d.dtype == DType::F16))?;
    ctx.dispatch(
        &pack_k,
        &[weight, packed.raw()],
        &Params::new().uz(threads)?.uz(cin_g)?.uz(cout_g)?.u(off_h).u(off_w),
        ctx.grid_1d(threads as u64, 256)?,
    )?;
    let g = dx_gemm_desc(d, (m, n_cells, k_dim), (oh, ow), 0, false);
    if coop
        && coop::encode_conv_backward_input_subpixel(
            ctx,
            d,
            &g,
            (oh, ow, uh, uw, bh, bw),
            packed.raw(),
            grad,
            gx,
        )?
    {
        return Ok(true);
    }
    let cfg = gemm::pick_config_conv(ctx, &g);
    let max_wg = ctx.caps().max_workgroups_per_dim as usize;
    if m.div_ceil(cfg.bm as usize) > max_wg || n_cells.div_ceil(cfg.bn as usize) > max_wg {
        return Ok(false);
    }
    gemm::check_config(ctx, cfg)?;
    let (spec, p) = subpixel_spec_params(
        matmul_spec(
            base_spec(&g, cfg),
            &g,
            (cfg.bm, cfg.bn, cfg.bk),
            (true, false, d.w.is_multiple_of(4)),
            1,
        ),
        d,
        &g,
        (oh, ow, uh, uw, bh, bw),
    )?;
    let kernel = ctx.kernel(&GEMM, spec)?;
    ctx.dispatch(
        &kernel,
        &[packed.raw(), grad, ctx.dummy(), gx],
        &p,
        grid_mn(m, n_cells, cfg.bm, cfg.bn, d.n * d.groups, u32::MAX as usize)?,
    )?;
    Ok(true)
}

fn conv2d_backward_input_phased(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    grad: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    coop: bool,
) -> Result<()> {
    let (oh, ow) = d.output()?;
    let ((kh, kw), (sh, sw)) = (d.win.kernel, d.win.stride);
    let (cin_g, cout_g) = (d.c_in / d.groups, d.c_out / d.groups);
    let tmax = kh.div_ceil(sh) * kw.div_ceil(sw);
    let bmax = prod(&[d.c_in, cout_g, tmax])?;
    let phases = Phase::with_taps(d);
    if kh < sh || kw < sw {
        ctx.clear(gx, d.dtype.bytes(prod(&[d.n, d.c_in, d.h, d.w])?));
    }
    let threads = prod(&[phases.len(), bmax])?;
    let packed = ctx.alloc(d.dtype.bytes(threads))?;
    let k = ctx.kernel(&PHASE_PACK, d.win.spec().u32("TMAX", tmax as u32).f16(d.dtype == DType::F16))?;
    let p = Params::new().uz(threads)?.uz(d.groups)?.uz(cin_g)?.uz(cout_g)?.uz(bmax)?.uz(sw.min(kw))?;
    ctx.dispatch(&k, &[weight, packed.raw()], &p, ctx.grid_1d(threads as u64, 256)?)?;
    for (i, ph) in phases.iter().enumerate() {
        let n_ph = ph.size.0 * ph.size.1;
        if n_ph == 0 {
            continue;
        }
        let k_dim = cout_g * ph.taps.0 * ph.taps.1;
        let g = dx_gemm_desc(d, (cin_g, n_ph, k_dim), (oh, ow), i * bmax, false);
        let vec_a = k_dim.is_multiple_of(4) && bmax.is_multiple_of(4);
        if coop && coop::encode_conv_backward_input_phase(ctx, d, &g, ph, vec_a, packed.raw(), grad, gx)? {
            continue;
        }
        let cfg = gemm::pick_config_conv(ctx, &g);
        gemm::check_config(ctx, cfg)?;
        let spec = matmul_spec(base_spec(&g, cfg), &g, (cfg.bm, cfg.bn, cfg.bk), (vec_a, false, false), 2);
        let kernel = ctx.kernel(&GEMM, ph.spec(conv_spec(spec, d)))?;
        let p = ph.params(gemm_params(&g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?)?;
        ctx.dispatch(
            &kernel,
            &[packed.raw(), grad, ctx.dummy(), gx],
            &p,
            grid_mn(cin_g, n_ph, cfg.bm, cfg.bn, d.n * d.groups, u32::MAX as usize)?,
        )?;
    }
    Ok(())
}

/// Gradient of [`conv2d`](crate::kernels::conv::conv2d) with respect to its input (`gx` fully written).
pub fn conv2d_backward_input(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    grad: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    gx: &wgpu::Buffer,
) -> Result<()> {
    let (oh, ow) = check_grad_desc(ctx, d)?;
    let (dt, (kh, kw), (cin_g, cout_g)) = (d.dtype, d.win.kernel, (d.c_in / d.groups, d.c_out / d.groups));
    let total = prod(&[d.n, d.c_in, d.h, d.w])?;
    check_buf(grad, prod(&[d.n, d.c_out, oh, ow])?, dt, "conv2d_backward_input grad")?;
    check_buf(weight, prod(&[d.c_out, cin_g, kh, kw])?, dt, "conv2d_backward_input weight")?;
    check_buf(gx, total, dt, "conv2d_backward_input output")?;
    if total == 0 {
        return Ok(());
    }
    if d.c_out * oh * ow == 0 {
        ctx.clear(gx, dt.bytes(total));
        return Ok(());
    }
    let (hw_in, khkw) = (d.h * d.w, kh * kw);
    if d.is_depthwise() {
        let base_sp =
            d.win.spec().u32("MULT", (d.c_out / d.c_in) as u32).u32("MODE", 0).f16(dt == DType::F16);
        let mk_p = |inv| Params::new().uz(inv)?.uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?.uz(d.c_in);
        let k_ok = |k| (DW_TILED_MIN_K as usize..=DW_TILED_MAX_K as usize).contains(&k);
        let s1 = d.win.stride == (1, 1) && d.win.dilation == (1, 1);
        let max_t = super::weight_grad::MAX_DEPTHWISE_TAPS;
        let tiled = (s1 && k_ok(kh) && k_ok(kw) && d.h >= 64 && d.w >= 64 && total <= u32::MAX as usize)
            .then(|| {
                let (tx, ty) = (d.w.div_ceil(DW_TILE_W as usize), d.h.div_ceil(DW_TILE_H as usize));
                let tt = prod(&[d.n, d.c_in, ty, tx]).ok().filter(|&v| v <= u32::MAX as usize)?;
                let grid = ctx.grid_1d(tt as u64 * 64, 64).ok()?;
                Some((
                    base_sp.clone().bool("TILED", true).bool("VEC4_OUT", d.w.is_multiple_of(4)),
                    mk_p(tt).and_then(|p| p.uz(tx)?.uz(ty)),
                    grid,
                ))
            })
            .flatten();
        let (spec, p, grid) = if let Some((sp, p, grid)) = tiled {
            (sp, p?, grid)
        } else if d.win.stride == (2, 2)
            && d.win.dilation == (1, 1)
            && khkw <= max_t
            && total <= u32::MAX as usize
        {
            let (bh, bw) = (d.h.div_ceil(2), d.w.div_ceil(2));
            let inv = prod(&[d.n, d.c_in, bh, bw])?;
            (
                base_sp.bool("S2", true).bool("VEC2_OUT", d.w.is_multiple_of(2)),
                mk_p(inv)?.uz(bh)?.uz(bw)?,
                ctx.grid_1d(inv as u64, 256)?,
            )
        } else if s1 && khkw <= max_t && total <= u32::MAX as usize {
            let qw = d.w.div_ceil(DW_VX as usize);
            let inv = prod(&[d.n, d.c_in, d.h, qw])?;
            (
                base_sp.bool("VX4", true).bool("VEC4_OUT", d.w.is_multiple_of(4)),
                mk_p(inv)?.uz(qw)?,
                ctx.grid_1d(inv as u64, 256)?,
            )
        } else {
            (
                base_sp.bool("VX4", false).bool("VEC4_OUT", false),
                mk_p(total)?,
                ctx.grid_1d(total as u64, 256)?,
            )
        };
        let k = ctx.kernel(&DEPTHWISE_GRAD, spec)?;
        return ctx.dispatch(&k, &[grad, weight, gx], &p, grid);
    }
    let coop = coop_grad(ctx, d);
    if subpixel_eligible(ctx, d, coop) && conv2d_backward_input_subpixel(ctx, d, grad, weight, gx, coop)? {
        return Ok(());
    }
    if d.win.stride != (1, 1) && d.win.dilation == (1, 1) {
        return conv2d_backward_input_phased(ctx, d, grad, weight, gx, coop);
    }
    if d.is_pointwise() {
        let g = dx_gemm_desc(d, (cin_g, hw_in, cout_g), (oh, ow), 0, true);
        if coop
            && coop::encode_gemm(
                ctx,
                &g,
                DType::F16,
                weight,
                grad,
                ctx.dummy(),
                gx,
                coop::conv_config_batched(ctx, g.m, g.n, d.n.saturating_mul(d.groups)),
            )?
        {
            return Ok(());
        }
        return gemm::gemm_with_config(ctx, &g, weight, grad, None, gx, gemm::pick_config_conv(ctx, &g));
    }
    let k_dim = cout_g * khkw;
    let g = dx_gemm_desc(d, (cin_g, hw_in, k_dim), (oh, ow), 0, false);
    if coop && coop::encode_conv_backward_input(ctx, d, &g, weight, grad, gx)? {
        return Ok(());
    }
    let wt = ctx.alloc(dt.bytes(prod(&[d.c_out, cin_g, khkw])?))?;
    crate::kernels::layout::permute(
        ctx,
        weight,
        wt.raw(),
        &[d.groups, cout_g, cin_g, khkw],
        &[0, 2, 1, 3],
        dt,
    )?;
    split::dispatch_gemm_conv(
        ctx,
        d,
        (&g, &g),
        (oh, ow),
        (wt.raw(), grad, None, gx, split::ConvExtra::None),
        (2, None, None, d.win.stride == (1, 1)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::elementwise::UnaryOp;
    use crate::kernels::pooling::Window2d;

    fn s2_desc(c_in: usize, h: usize, w: usize, c_out: usize) -> Conv2dDesc {
        Conv2dDesc {
            n: 1,
            c_in,
            h,
            w,
            c_out,
            groups: 1,
            win: Window2d::square(3, 2, 1),
            act: UnaryOp::Identity,
            dtype: DType::F16,
        }
    }

    #[test]
    fn subpixel_respects_grid_and_binding_limits() {
        let normal = s2_desc(128, 80, 80, 128);
        assert!(subpixel_fits(&normal, true, coop::stride2_dx_tile(4 * 128, 1600), 65_535, 128 << 20));
        let huge_cin = s2_desc(1_100_000, 3, 3, 1);
        assert!(!subpixel_fits(&huge_cin, true, coop::stride2_dx_tile(4 * 1_100_000, 4), 65_535, u64::MAX));
        let huge_hw = s2_desc(16, 8192, 4096, 16);
        assert!(!subpixel_fits(&huge_hw, true, coop::stride2_dx_tile(64, 4096 * 2048), 65_535, u64::MAX));
        let big_w = s2_desc(2048, 8, 8, 2048);
        assert!(!subpixel_fits(&big_w, true, coop::stride2_dx_tile(4 * 2048, 16), 65_535, 64 << 20));
        assert!(subpixel_fits(&big_w, true, coop::stride2_dx_tile(4 * 2048, 16), 65_535, 128 << 20));
        assert!(!subpixel_fits(&normal, false, (64, 64), 65_535, 128 << 20));
    }
}
