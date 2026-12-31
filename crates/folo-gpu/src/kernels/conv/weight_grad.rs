//! The weight gradient ([`conv2d_backward_weight_as`]): per-image split-K `A·Bᵀ` GEMM for 1×1 convs, implicit
//! GEMM (`CONV_MODE` 3, with `PER_IMG` when splits cover `N`), `conv2d_wgrad_reduce`, and direct depthwise.

use std::fmt::Write as _;

use super::depthwise::DEPTHWISE_GRAD;
use super::{Conv2dDesc, check_grad_desc, conv_spec, coop_grad, dw_rows};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::{
    self, BatchStrides, GEMM, GemmDesc, TileConfig, base_spec, gemm_params, grid_mn, matmul_spec,
};
use crate::kernels::{WGSL_MAIN_64, check_buf, coop, emit_binds, prod};
use crate::pipeline::{Access, Kernel, KernelDef, Params, Spec};

fn gen_wgrad_reduce(spec: &Spec) -> String {
    let head = emit_binds(&[("PART", "vec4<f32>")], &[("GW", "vec4<T>")]);
    if spec.get_bool("FLAT") {
        return format!(
            "{head}{WGSL_MAIN_64}\
             \x20 let wn4 = pu(0u); let splits = pu(1u); let col = linear_id(wid, nwg, lid, 64u); if (col >= wn4) {{ return; }}\n\
             \x20 var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);\n\
             \x20 var s = 0u; var off = col; let step4 = wn4 * 4u;\n\
             \x20 while (s + 4u <= splits) {{ a0 += PART[off]; a1 += PART[off + wn4]; a2 += PART[off + wn4 * 2u]; a3 += PART[off + wn4 * 3u]; s += 4u; off += step4; }}\n\
             \x20 var acc = (a0 + a1) + (a2 + a3); while (s < splits) {{ acc += PART[off]; s += 1u; off += wn4; }}\n\
             \x20 GW[col] = vec4<T>(acc);\n}}\n"
        );
    }
    let (smem_n, wg_attr, extra_args, col_lane, s_init, reduce) = if spec.is_subgroups() {
        (
            64,
            "256",
            "@builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32",
            "let sg = min(sgid, 7u); let l = lane & 31u; let col = (wid.y * nwg.x + wid.x) * 8u + (l & 7u);",
            "sg * 4u + (l >> 3u)",
            "  acc += subgroupShuffleDown(acc, 16u); acc += subgroupShuffleDown(acc, 8u); if (l < 8u) { smem[sg * 8u + l] = acc; } workgroupBarrier();\n\
             \x20 var v = vec4<f32>(0.0); if (sg == 0u) { v = smem[l] + smem[l + 32u]; } v += subgroupShuffleDown(v, 16u); v += subgroupShuffleDown(v, 8u);\n\
             \x20 if (sg == 0u && l < 8u && col < wn4) { GW[col] = vec4<T>(v); }\n",
        )
    } else {
        (
            256,
            "8, 32",
            "@builtin(local_invocation_id) lid: vec3<u32>",
            "let col = (wid.y * nwg.x + wid.x) * 8u + lid.x;",
            "lid.y",
            "  let slot = lid.y * 8u + lid.x; smem[slot] = acc; workgroupBarrier();\n\
             \x20 if (lid.y < 16u) { smem[slot] += smem[slot + 128u]; } workgroupBarrier(); if (lid.y < 8u) { smem[slot] += smem[slot + 64u]; } workgroupBarrier();\n\
             \x20 if (lid.y < 4u) { smem[slot] += smem[slot + 32u]; } workgroupBarrier(); if (lid.y < 2u) { smem[slot] += smem[slot + 16u]; } workgroupBarrier();\n\
             \x20 if (lid.y == 0u && col < wn4) { GW[col] = vec4<T>(smem[lid.x] + smem[lid.x + 8u]); }\n",
        )
    };
    format!(
        "{head}var<workgroup> smem: array<vec4<f32>, {smem_n}>;\n@compute @workgroup_size({wg_attr})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, {extra_args}) {{\n\
         \x20 let wn4 = pu(0u); let splits = pu(1u); {col_lane} var acc = vec4<f32>(0.0);\n\
         \x20 if (col < wn4) {{ for (var s = {s_init}; s < splits; s += 32u) {{ acc += PART[s * wn4 + col]; }} }}\n{reduce}}}\n"
    )
}

pub(super) static WGRAD_REDUCE: KernelDef =
    KernelDef::generated("conv2d_wgrad_reduce", &[Access::Read, Access::ReadWrite], gen_wgrad_reduce);

pub(crate) fn finish_wgrad(
    ctx: &GpuContext,
    tmp: &wgpu::Buffer,
    splits: usize,
    wn: usize,
    gw: &wgpu::Buffer,
    out: DType,
) -> Result<()> {
    if splits == 1 {
        return crate::kernels::layout::cast(ctx, tmp, gw, wn, true);
    }
    if wn.is_multiple_of(4) {
        let wn4 = wn / 4;
        let flat = (wn4 >= 4096 && splits <= 256) || (wn4 >= 2048 && splits <= 64);
        let sg = !flat && crate::kernels::use_subgroups(ctx);
        let k =
            ctx.kernel(&WGRAD_REDUCE, Spec::new().bool("FLAT", flat).f16(out == DType::F16).subgroups(sg))?;
        let groups =
            if flat { ctx.grid_1d(wn4 as u64, 64)? } else { ctx.grid_1d(wn4.div_ceil(8) as u64 * 256, 256)? };
        ctx.dispatch(&k, &[tmp, gw], &Params::new().uz(wn4)?.uz(splits)?, groups)
    } else {
        crate::kernels::reduce::reduce_as(
            ctx,
            crate::kernels::reduce::ReduceOp::Sum,
            (tmp, DType::F32),
            (gw, out),
            1,
            splits,
            wn,
        )
    }
}

/// Shared per-image `GemmDesc` for pointwise (`trans_b = true`) and windowed (`trans_b = false`) weight gradients.
fn wgrad_per_img_desc(d: &Conv2dDesc, ncols: usize, ohow: usize, wn: usize, trans_b: bool) -> GemmDesc {
    let (cin_g, cout_g, hw_in) = (d.c_in / d.groups, d.c_out / d.groups, d.h * d.w);
    let mut gp = GemmDesc::new(cout_g, ncols, ohow, false, trans_b, d.n);
    gp.batch = (d.n, d.groups);
    (gp.lda, gp.ldb, gp.ldc) = (ohow, if trans_b { ohow } else { ncols }, ncols);
    gp.a = BatchStrides { offset: 0, outer: d.c_out * ohow, inner: cout_g * ohow };
    gp.b = BatchStrides { offset: 0, outer: d.c_in * hw_in, inner: cin_g * hw_in };
    gp.c = BatchStrides { offset: 0, outer: wn, inner: cout_g * ncols };
    gp.dtype = d.dtype;
    gp
}

fn target_groups(threads: usize) -> usize {
    (512 * 256 / threads).min(1024)
}

/// Planned weight-gradient launch (pointwise, per-image, or split-K) shared by regular and tensor-core paths.
pub(crate) struct WgradLaunch {
    pub gp: GemmDesc,
    pub p: Params,
    pub groups: [u32; 3],
    pub total_slabs: usize,
    pub wn: usize,
    pub sp: usize,
    pub per_img: bool,
    pub pointwise: bool,
    pub vec_abc: (bool, bool, bool),
}

impl WgradLaunch {
    /// Finishes `base` with `matmul_spec`, `SPLIT`, `PER_IMG`, and (for windowed convs) conv window/spatial specs.
    pub(crate) fn spec(
        &self,
        base: Spec,
        d: &Conv2dDesc,
        tile: (u32, u32, u32),
        (oh, ow): (usize, usize),
    ) -> Spec {
        let mode = if self.pointwise { 0 } else { 3 };
        let mut s = matmul_spec(base, &self.gp, tile, self.vec_abc, mode).bool("SPLIT", self.sp > 1);
        if self.pointwise {
            return s;
        }
        if self.per_img {
            s = s.bool("PER_IMG", true);
        }
        conv_spec(s, d)
            .u32("SP_IH", d.h as u32)
            .u32("SP_IW", d.w as u32)
            .u32("SP_OH", oh as u32)
            .u32("SP_OW", ow as u32)
    }
}

/// Plans a pointwise or windowed weight-gradient GEMM launch for `tile = (bm, bn, bk, threads)`.
pub(crate) fn plan_wgrad_launch(
    d: &Conv2dDesc,
    g: &GemmDesc,
    (oh, ow): (usize, usize),
    (bm, bn, bk, threads): (u32, u32, u32, u32),
    max_wg: usize,
    pointwise: bool,
) -> Result<WgradLaunch> {
    let (ohow, np, wn) = (oh * ow, g.k, g.m * g.n * d.groups);
    let (bmu, bnu, bku, tu) = (bm as usize, bn as usize, bk as usize, threads as usize);
    let tiles = g.m.div_ceil(bmu) * g.n.div_ceil(bnu) * d.groups;
    let plan_img = |min_ct, trans_b| {
        let (sp, chunk) = plan_wgrad_per_img(d, ohow, tiles, bku, tu, wn, min_ct);
        (wgrad_per_img_desc(d, g.n, ohow, wn, trans_b), sp, chunk, d.n * sp, d.n * d.groups * sp)
    };
    let (gp, sp, total_slabs, z_layers, per_img, p, vec_b) = if pointwise {
        let (gp, sp, chunk_p, total_slabs, z_layers) = plan_img((256 / bku).min(8), true);
        let p = if sp > 1 {
            gemm_params(&gp)?.at(28).uz(sp)?.uz(chunk_p)?.uz(d.n * wn)?
        } else {
            gemm_params(&gp)?
        };
        (gp, sp, total_slabs, z_layers, false, p, ohow.is_multiple_of(4))
    } else {
        let want = target_groups(tu)
            .div_ceil(tiles)
            .min(np.div_ceil((16 * bku).min(512)))
            .min(MAX_PARTIAL_ELEMS / wn.max(1))
            .min(65535 / d.groups);
        let per_img = ohow >= bku
            && d.n.saturating_mul(d.groups) <= 65535
            && d.n.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
            && want >= d.n;
        let (gp, sp, chunk, total_slabs, z_layers) = if per_img {
            plan_img((512 / bku).min(16), false)
        } else {
            let ks = np.div_ceil(want.max(1)).next_multiple_of(bku);
            let splits = np.div_ceil(ks);
            (g.clone(), splits, ks, splits, d.groups * splits)
        };
        let mut p = gemm_params(&gp)?.at(24);
        for v in [d.h, d.w, oh, ow, sp, chunk, if per_img { d.n * wn } else { wn }, ohow] {
            p = p.uz(v)?;
        }
        if !per_img {
            p = p.uz(d.c_out * ohow)?.uz(d.c_in * d.h * d.w)?;
        }
        (gp, sp, total_slabs, z_layers, per_img, p, false)
    };
    let groups = grid_mn(gp.m, gp.n, bm, bn, z_layers, max_wg)?;
    Ok(WgradLaunch {
        gp,
        p,
        groups,
        total_slabs,
        wn,
        sp,
        per_img,
        pointwise,
        vec_abc: (ohow.is_multiple_of(4), vec_b, g.n.is_multiple_of(4)),
    })
}

/// Allocates partial slabs if `total_slabs > 1`, records `LAST_ROUTE`, dispatches `kernel`, and reduces into `gw`.
pub(crate) fn wgrad_dispatch_and_finish(
    ctx: &GpuContext,
    kernel: &Kernel,
    (grad, x, gw): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    launch: &WgradLaunch,
    out: DType,
    _route: (bool, (u32, u32)),
) -> Result<()> {
    #[cfg(test)]
    LAST_ROUTE.set(Some((_route.0, _route.1, launch.total_slabs)));
    let tmp = (launch.total_slabs > 1)
        .then(|| ctx.alloc(DType::F32.bytes(prod(&[launch.total_slabs, launch.wn])?)))
        .transpose()?;
    ctx.dispatch(
        kernel,
        &[grad, x, ctx.dummy(), tmp.as_ref().map_or(gw, |t| t.raw())],
        &launch.p,
        launch.groups,
    )?;
    if let Some(t) = &tmp {
        finish_wgrad(ctx, t.raw(), launch.total_slabs, launch.wn, gw, out)?;
    }
    Ok(())
}

pub(crate) fn can_pointwise_wgrad(d: &Conv2dDesc, bk: usize, wn: usize) -> bool {
    d.is_pointwise()
        && !d.is_depthwise()
        && d.h * d.w >= bk
        && d.n.saturating_mul(d.groups) <= 65535
        && d.n.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
}

fn plan_wgrad_per_img(
    d: &Conv2dDesc,
    ohow: usize,
    tiles: usize,
    bk: usize,
    threads: usize,
    wn: usize,
    min_chunk_tiles: usize,
) -> (usize, usize) {
    let max_sp = ohow
        .div_ceil(min_chunk_tiles * bk)
        .min((MAX_PARTIAL_ELEMS / d.n.saturating_mul(wn).max(1)).max(1))
        .min(65535 / d.n.saturating_mul(d.groups).max(1))
        .max(1);
    let want = target_groups(threads).div_ceil(tiles.saturating_mul(d.n).max(1)).min(max_sp).max(1);
    if want <= 1 {
        return (1, ohow);
    }
    let chunk_p = ohow.div_ceil(want).next_multiple_of(bk);
    (ohow.div_ceil(chunk_p), chunk_p)
}

const STEM: TileConfig = TileConfig { bm: 16, bn: 32, bk: 32, tm: 4, tn: 4 };
const SQUARE32: TileConfig = TileConfig { bm: 32, bn: 32, bk: 32, tm: 4, tn: 4 };
// Weight gradients still prefer 256 threads on these two.
const MEDIUM: TileConfig = TileConfig { tm: 4, ..TileConfig::MEDIUM };
const SMALL: TileConfig = TileConfig { tm: 4, ..TileConfig::SMALL };

/// `cfg`, replaced by a larger tile where it doesn't cover `m × n` within the dispatch limit, and made shallower or
/// replaced by a small one where the device has less workgroup memory.
fn fit_tile(mut cfg: TileConfig, limit: u32, m: usize, n: usize) -> TileConfig {
    if !gemm::covers(cfg, m, n) {
        let larger = [SMALL, TileConfig::SMALL_16K, TileConfig::ROWS32, TileConfig::LARGE];
        let fits = |c: &TileConfig| gemm::covers(*c, m, n) && c.workgroup_bytes() <= limit;
        cfg = larger.into_iter().find(fits).unwrap_or(cfg);
    }
    while cfg.workgroup_bytes() > limit && cfg.bk > 16 {
        cfg.bk /= 2;
    }
    if cfg.workgroup_bytes() <= limit {
        cfg
    } else if SMALL.workgroup_bytes() <= limit {
        SMALL
    } else {
        TileConfig::SMALL_16K
    }
}

/// Tile of a per-image 1×1 weight gradient. Both operands are stored along `K` here, one plane per channel, so
/// a tile reads `bk` neighbouring pixels and then jumps to the next plane: deep tiles read memory in longer runs.
/// That outweighs the wide tiles' sharing until both channel counts are large.
fn pick_config_pointwise_wgrad(limit: u32, (m, n): (usize, usize), plane: usize, dt: DType) -> TileConfig {
    let wide = if dt == DType::F16 { 256 } else { 512 };
    let cfg = if m.min(n) >= wide {
        return pick_config_weight_grad(limit, m, n);
    } else if m.max(n) <= 64 && plane >= 64 {
        TileConfig { bk: 64, ..SQUARE32 }
    } else {
        TileConfig { bk: if plane >= 32 { 32 } else { 16 }, ..TileConfig::DEEP }
    };
    fit_tile(cfg, limit, m, n)
}

pub(crate) fn pick_config_weight_grad(limit: u32, m: usize, n: usize) -> TileConfig {
    let cfg = match (m, n) {
        (0..=16, 0..=32) => STEM,
        (_, 0..=32) => SQUARE32,
        (0..=16, _) => TileConfig::ROWS16,
        (0..=32, _) => TileConfig::ROWS32,
        (_, 0..=127) => SMALL,
        _ if m.div_ceil(128) * 128 * 4 <= m * 5 => TileConfig::LARGE,
        _ => MEDIUM,
    };
    fit_tile(cfg, limit, m, n)
}

pub(crate) fn wgrad_pad(cfg: TileConfig, limit: u32) -> bool {
    cfg.workgroup_bytes() + 2 * cfg.bk * 12 <= limit
}

#[cfg(test)]
pub(crate) type WgradRoute = Option<(bool, (u32, u32), usize)>;
#[cfg(test)]
thread_local! {
    pub(crate) static LAST_ROUTE: std::cell::Cell<WgradRoute> = const { std::cell::Cell::new(None) };
}

pub(super) const MAX_DEPTHWISE_TAPS: usize = 49;
const MAX_PARTIAL_ELEMS: usize = 16 << 20;

pub(crate) fn weight_grad_dims(spec: &Spec) -> String {
    if spec.get_u32("SP_OW", 0) > 0 {
        "  let IH = SP_IH; let IW = SP_IW; let OW = SP_OW; let OHOW = SP_OH * SP_OW;\n".into()
    } else {
        "  let IH = pu(24u); let IW = pu(25u); let OW = pu(27u); let OHOW = pu(31u);\n".into()
    }
}

pub(crate) struct WgradUnit {
    pub kq: String,
    pub jj: String,
}

pub(crate) struct WgradPlan {
    pub run: u32,
    pub units: Vec<WgradUnit>,
}

pub(crate) fn wgrad_b_units(threads: u32, bk: u32, bn: u32, run: u32) -> WgradPlan {
    let lanes = threads / run;
    assert!(
        threads.is_multiple_of(run) && bk.is_multiple_of(run),
        "weight-gradient B plan: {threads} / {bk}"
    );
    assert!((bk * bn).is_multiple_of(threads), "weight-gradient B plan: {bk}×{bn} over {threads}");
    let units = (0..bk * bn / threads)
        .map(|u| {
            if bn.is_multiple_of(lanes) {
                let per = bn / lanes;
                WgradUnit { kq: format!("{}u", u / per), jj: format!("(wq + {}u)", lanes * (u % per)) }
            } else {
                assert!(lanes.is_multiple_of(bn), "weight-gradient B plan: {lanes} lanes, {bn} columns");
                WgradUnit { kq: format!("(wq / {bn}u + {}u)", lanes / bn * u), jj: format!("(wq % {bn}u)") }
            }
        })
        .collect();
    WgradPlan { run, units }
}

fn wgrad_cols(plan: &WgradPlan) -> Vec<&str> {
    let mut cols: Vec<&str> = Vec::new();
    for w in &plan.units {
        if !cols.contains(&w.jj.as_str()) {
            cols.push(&w.jj);
        }
    }
    cols
}

pub(crate) fn wgrad_b_setup(plan: &WgradPlan, per_img: bool) -> String {
    let cols = wgrad_cols(plan);
    if cols.len() > 8 {
        return String::new();
    }
    let prefix = if per_img { "offB + " } else { "" };
    let mut s = String::new();
    for (c, jj) in cols.iter().enumerate() {
        let _ = writeln!(
            s,
            "  let wj{c} = n0 + {jj}; let wjok{c} = wj{c} < N;\n\
             \x20 let wci{c} = wj{c} / (KH * KW); let wtap{c} = wj{c} - wci{c} * (KH * KW);\n\
             \x20 let wdh{c} = i32((wtap{c} / KW) * DH); let wdw{c} = i32((wtap{c} % KW) * DW);\n\
             \x20 let wcb{c} = {prefix}wci{c} * (IH * IW);"
        );
    }
    s
}

pub(crate) fn wgrad_b_load(
    plan: &WgradPlan,
    buf: &str,
    reg: impl Fn(usize) -> String,
    cast: &str,
    zero: &str,
    per_img: bool,
    (check_k, check_n): (bool, bool),
) -> String {
    let (mut s, mut runs, cols) = (String::new(), Vec::new(), wgrad_cols(plan));
    let (hoisted, run) = (cols.len() <= 8, plan.run);
    for (u, w) in plan.units.iter().enumerate() {
        let q = match runs.iter().position(|k| *k == w.kq.as_str()) {
            Some(q) => q,
            None => {
                runs.push(w.kq.as_str());
                let q = runs.len() - 1;
                let (kok, r_var, mid) = (
                    if check_k { format!(" let wkok{q} = wk{q} < K;") } else { String::new() },
                    if per_img { format!("wk{q}") } else { format!("wr{q}") },
                    if per_img {
                        String::new()
                    } else {
                        format!(
                            " let wn{q} = wk{q} / OHOW; let wr{q} = wk{q} - wn{q} * OHOW; let wb{q} = offB + wn{q} * SBN;"
                        )
                    },
                );
                let _ = writeln!(
                    s,
                    "    let wk{q} = k0 + {} * {run}u + wl;{kok}{mid}\n    let wih{q} = i32(({r_var} / OW) * SH) - PH; let wiw{q} = i32(({r_var} % OW) * SW) - PW;",
                    w.kq
                );
                q
            }
        };
        let (k_cond, dst) = (if check_k { format!("wkok{q} && ") } else { String::new() }, reg(u));
        let (prep, j_cond, addr) = if hoisted {
            let c = cols.iter().position(|jj| *jj == w.jj).unwrap();
            let wb = if per_img { String::new() } else { format!("wb{q} + ") };
            (
                format!("let ih = wih{q} + wdh{c}; let iw = wiw{q} + wdw{c};"),
                if check_n { format!("wjok{c} && ") } else { String::new() },
                format!("{wb}wcb{c} + u32(ih) * IW + u32(iw)"),
            )
        } else {
            let wb = if per_img { "offB".into() } else { format!("wb{q}") };
            (
                format!(
                    "let j = n0 + {}; let ci = j / (KH * KW); let r = j - ci * (KH * KW); let ih = wih{q} + i32((r / KW) * DH); let iw = wiw{q} + i32((r % KW) * DW);",
                    w.jj
                ),
                if check_n { "j < N && ".into() } else { String::new() },
                format!("{wb} + (ci * IH + u32(ih)) * IW + u32(iw)"),
            )
        };
        let _ = writeln!(
            s,
            "    {{ {prep}\n      if ({k_cond}{j_cond}u32(ih) < IH && u32(iw) < IW) {{ {dst} = {cast}({buf}[{addr}]); }} else {{ {dst} = {zero}; }} }}"
        );
    }
    s
}

/// Gradient of [`conv2d`](crate::kernels::conv::conv2d) with respect to its weight, written as `d.dtype`.
pub fn conv2d_backward_weight(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gw: &wgpu::Buffer,
) -> Result<()> {
    conv2d_backward_weight_as(ctx, d, x, grad, gw, d.dtype)
}

/// Gradient of [`conv2d`](crate::kernels::conv::conv2d) with respect to its weight, written as `out` (f32 or `d.dtype`).
pub fn conv2d_backward_weight_as(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gw: &wgpu::Buffer,
    out: DType,
) -> Result<()> {
    let (oh, ow) = check_grad_desc(ctx, d)?;
    if out != DType::F32 && out != d.dtype {
        return Err(crate::error::GpuError::DType { op: "conv2d_backward_weight output", dtype: out });
    }
    let (dt, (kh, kw), (cin_g, cout_g)) = (d.dtype, d.win.kernel, (d.c_in / d.groups, d.c_out / d.groups));
    let khkw = kh * kw;
    let wn = prod(&[d.c_out, cin_g, khkw])?;
    check_buf(x, prod(&[d.n, d.c_in, d.h, d.w])?, dt, "conv2d_backward_weight input")?;
    check_buf(grad, prod(&[d.n, d.c_out, oh, ow])?, dt, "conv2d_backward_weight grad")?;
    check_buf(gw, wn, out, "conv2d_backward_weight output")?;
    if wn == 0 {
        return Ok(());
    }
    let (ohow, np) = (oh * ow, prod(&[d.n, oh, ow])?);
    if np == 0 {
        ctx.clear(gw, out.bytes(wn));
        return Ok(());
    }
    if d.is_depthwise() && khkw <= MAX_DEPTHWISE_TAPS {
        // The row kernels walk blocks of `rows × 4` gradient pixels, the generic one single pixels.
        let rows = if dw_rows::eligible(&d.win) && d.h * d.w > 0 { dw_rows::weight_rows(oh) } else { 0 };
        let per_row = if rows > 0 { ow.div_ceil(4) } else { ow };
        let per_image = oh / rows.max(1) * per_row;
        let np_u = prod(&[d.n, per_image])?;
        let mut spec = d
            .win
            .spec()
            .u32("MULT", (d.c_out / d.c_in) as u32)
            .u32("MODE", 1)
            .f16(dt == DType::F16)
            .subgroups(crate::kernels::use_subgroups(ctx));
        if rows > 0 {
            spec = spec.u32("ROWS", rows as u32).bool("VEC4", d.w.is_multiple_of(4) && ow.is_multiple_of(4));
        }
        let chunks = 1024usize
            .div_ceil(d.c_out)
            .clamp(1, np.div_ceil(4096))
            .min(MAX_PARTIAL_ELEMS / wn)
            .min(np_u)
            .max(1);
        let ps = np_u.div_ceil(chunks);
        let chunks = np_u.div_ceil(ps);
        let tmp = (chunks > 1 || out != DType::F32)
            .then(|| ctx.alloc(DType::F32.bytes(prod(&[chunks, wn])?)))
            .transpose()?;
        let k = ctx.kernel(&DEPTHWISE_GRAD, spec)?;
        let p = [d.c_out, chunks, ps, np_u, per_image, per_row, d.h, d.w, ow];
        let p = crate::kernels::push_uz(Params::new(), &p)?;
        ctx.dispatch(
            &k,
            &[grad, x, tmp.as_ref().map_or(gw, |t| t.raw())],
            &p,
            ctx.grid_1d((d.c_out * chunks) as u64 * 256, 256)?,
        )?;
        if let Some(t) = &tmp {
            finish_wgrad(ctx, t.raw(), chunks, wn, gw, out)?;
        }
        return Ok(());
    }
    let ncols = cin_g * khkw;
    let mut g = GemmDesc::new(cout_g, ncols, np, false, false, 1);
    g.batch = (1, d.groups);
    (g.lda, g.ldb, g.ldc) = (ohow, ncols, ncols);
    g.a = BatchStrides { offset: 0, outer: 0, inner: cout_g * ohow };
    g.b = BatchStrides { offset: 0, outer: 0, inner: cin_g * d.h * d.w };
    g.c = BatchStrides { offset: 0, outer: 0, inner: cout_g * ncols };
    g.dtype = dt;
    if coop_grad(ctx, d) && coop::encode_conv_backward_weight(ctx, d, &g, out, grad, x, gw)? {
        return Ok(());
    }
    let limit = ctx.caps().max_workgroup_storage;
    let pw_cfg = pick_config_pointwise_wgrad(limit, (cout_g, cin_g), ohow, dt);
    let pw = can_pointwise_wgrad(d, pw_cfg.bk as usize, wn);
    let cfg = if pw { pw_cfg } else { pick_config_weight_grad(limit, cout_g, ncols) };
    gemm::check_config(ctx, cfg)?;
    let launch =
        plan_wgrad_launch(d, &g, (oh, ow), (cfg.bm, cfg.bn, cfg.bk, cfg.threads()), u32::MAX as usize, pw)?;
    let mut spec = launch
        .spec(base_spec(&launch.gp, cfg), d, (cfg.bm, cfg.bn, cfg.bk), (oh, ow))
        .bool("OUT_F32", (launch.total_slabs > 1 || out == DType::F32) && dt == DType::F16);
    if !pw {
        spec = spec.bool("WG_PAD", wgrad_pad(cfg, limit));
    }
    let kernel = ctx.kernel(&GEMM, spec)?;
    wgrad_dispatch_and_finish(ctx, &kernel, (grad, x, gw), &launch, out, (false, (cfg.bm, cfg.bn)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::gen_gemm;

    fn declared_workgroup_bytes(wgsl: &str) -> u32 {
        wgsl.lines()
            .filter_map(|l| l.strip_prefix("var<workgroup> "))
            .map(|l| {
                let (eb, dims) = l
                    .split_once("vec4<f32>, ")
                    .map_or_else(|| (4u32, l.split_once("f32, ").expect("f32 tile").1), |(_, d)| (16u32, d));
                let (inner, rest) = dims.split_once(">, ").expect("inner");
                let outer = rest.split_once('>').expect("outer").0;
                eb * inner.parse::<u32>().unwrap() * outer.parse::<u32>().unwrap()
            })
            .sum()
    }

    #[test]
    fn weight_grad_pad_fits_the_validated_limit() {
        let tiles = [
            TileConfig::LARGE_BK16,
            TileConfig::LARGE,
            TileConfig::MEDIUM,
            TileConfig::SMALL,
            TileConfig::SMALL_16K,
            TileConfig::ROWS32,
            TileConfig::ROWS16,
            TileConfig::DEEP,
            MEDIUM,
            SMALL,
            STEM,
            SQUARE32,
            TileConfig { bk: 64, ..SQUARE32 },
        ];
        for limit in [16384, 32768, 49152] {
            for cfg in tiles.into_iter().filter(|c| c.workgroup_bytes() <= limit) {
                let pad = wgrad_pad(cfg, limit);
                let g = GemmDesc::new(cfg.bm as usize, cfg.bn as usize, 4096, false, false, 1);
                let sp = base_spec(&g, cfg).u32("CONV_MODE", 3).bool("SPLIT", true).bool("WG_PAD", pad);
                let bytes = declared_workgroup_bytes(&gen_gemm(&sp));
                assert_eq!(bytes, cfg.workgroup_bytes() + u32::from(pad) * 2 * cfg.bk * 12, "{cfg:?}");
                assert!(bytes <= limit, "{cfg:?}: {bytes} B > {limit}");
            }
        }
        assert_eq!(TileConfig::SMALL.workgroup_bytes(), 16640);
        assert!(TileConfig::SMALL_16K.workgroup_bytes() <= 16384);
        assert!(wgrad_pad(TileConfig::SMALL_16K, 16384) && wgrad_pad(TileConfig::SMALL, 32768));
    }

    #[test]
    fn weight_grad_tiles_fit_every_device() {
        for limit in [16384, 32768, 49152] {
            for m in [3, 16, 24, 32, 48, 64, 96, 128, 192, 512, 1024] {
                for n in [9, 27, 32, 64, 128, 144, 288, 576, 2304] {
                    let mut tiles = vec![pick_config_weight_grad(limit, m, n)];
                    for (plane, dt) in
                        [(25, DType::F32), (49, DType::F16), (400, DType::F32), (6400, DType::F16)]
                    {
                        let cfg = pick_config_pointwise_wgrad(limit, (m, n), plane, dt);
                        assert!(cfg.bk as usize <= plane.max(16), "{m}x{n} over {plane}: {cfg:?}");
                        tiles.push(cfg);
                    }
                    for cfg in tiles {
                        assert!(cfg.valid() && cfg.workgroup_bytes() <= limit, "{limit}: {m}x{n} {cfg:?}");
                    }
                }
            }
        }
        // More rows or columns than 65,535 of the preferred tiles cover.
        for (m, n) in [(2_097_121, 9), (4_194_240, 100), (4_194_241, 1), (4_194_241, 200)] {
            for limit in [16384, 32768, 49152] {
                for dt in [DType::F32, DType::F16] {
                    for (name, cfg, (m, n)) in [
                        ("tall", pick_config_weight_grad(limit, m, n), (m, n)),
                        ("tall 1x1", pick_config_pointwise_wgrad(limit, (m, n), 400, dt), (m, n)),
                        ("wide", pick_config_weight_grad(limit, n, m), (n, m)),
                        ("wide 1x1", pick_config_pointwise_wgrad(limit, (n, m), 400, dt), (n, m)),
                    ] {
                        assert!(
                            cfg.valid() && cfg.workgroup_bytes() <= limit,
                            "{limit}: {name} {m}x{n} {cfg:?}"
                        );
                        // No tile with 128 rows or columns that weight gradients use fits in 16 KiB.
                        let covered = m.div_ceil(cfg.bm as usize).max(n.div_ceil(cfg.bn as usize)) <= 65_535;
                        assert!(
                            covered || limit == 16384 && m.max(n) > 4_194_240,
                            "{limit}: {name} {m}x{n} {cfg:?}"
                        );
                    }
                }
            }
        }
        // Planes a deep tile would not fit in stay on the per-image path.
        assert_eq!(pick_config_pointwise_wgrad(49152, (256, 256), 25, DType::F32).bk, 16);
    }

    #[test]
    fn gemm_workgroup_tiles_avoid_vec4_lane_writes() {
        let g = GemmDesc::new(64, 64, 64, false, false, 1);
        for (mode, ta, tb, va, vb, subpixel, phase) in [
            (0, false, false, true, true, false, false),
            (0, false, true, true, true, false, false),
            (0, true, false, true, true, false, false),
            (0, false, false, false, false, false, false),
            (1, false, false, true, false, false, false),
            (1, false, false, true, false, true, false),
            (2, false, false, true, false, false, false),
            (2, false, false, true, false, false, true),
            (3, false, false, true, false, false, false),
        ] {
            let spec = base_spec(&g, TileConfig::SMALL)
                .u32("CONV_MODE", mode)
                .bool("TRANS_A", ta)
                .bool("TRANS_B", tb)
                .bool("VEC_A", va)
                .bool("VEC_B", vb)
                .bool("SUBPIXEL", subpixel)
                .bool("PHASE", phase);
            assert!(!gen_gemm(&spec).contains("& 3u] ="), "mode={mode} ta={ta} tb={tb}");
        }
    }

    #[test]
    fn wgrad_reduce_generates_flat_subgroup_and_portable_variants() {
        let flat = gen_wgrad_reduce(&Spec::new().bool("FLAT", true));
        assert!(
            flat.contains("@workgroup_size(64)")
                && !flat.contains("workgroupBarrier()")
                && !flat.contains("var<workgroup>")
        );
        let sg = gen_wgrad_reduce(&Spec::new().bool("FLAT", false).subgroups(true));
        assert!(
            sg.contains("@workgroup_size(256)")
                && sg.contains("@builtin(subgroup_id)")
                && sg.contains("@builtin(subgroup_invocation_id)")
        );
        assert_eq!(sg.matches("workgroupBarrier()").count(), 1);
        assert!(sg.contains("subgroupShuffleDown") && !sg.contains("select("));
        let portable = gen_wgrad_reduce(&Spec::new().bool("FLAT", false).subgroups(false));
        assert!(portable.contains("@workgroup_size(8, 32)") && !portable.contains("subgroupShuffleDown"));
        assert_eq!(portable.matches("workgroupBarrier()").count(), 5);
    }
}
