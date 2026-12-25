//! Fused single-dispatch GPU forward and backward kernels for FOLO v2 `WsQARepConv3x3::effective_weight`:
//!
//! ```text
//! W_eff[co, ci, 3, 3] = w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag_3x3(gamma_id)
//! ```
//!
//! - `ws_repconv_fold_fwd`: 1 thread per `(co, ci)` pair folds all 4–5 linear branches in `F32`
//!   registers with a single IEEE-754 RNE overflow/NaN-safe store to `F32` or `F16` (6 storage
//!   buffers, zero intermediate allocations, zero `[C, C]` identity buffers, WebGPU-portable).
//! - `ws_repconv_fold_bwd`: 1 thread per `(co, ci)` pair extracts `dw1x3`, `dw3x1`, `dw1x1`, and
//!   optional race-free diagonal `dgamma_id` directly from `grad_w_eff` (5 storage buffers; `dw3x3`
//!   is `grad_w_eff` itself and needs no kernel write).

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{check_buf, check_storage_slots, emit_binds, prod, scalar_io};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

const WG: u32 = 64;

/// Kernel definition for `ws_repconv_fold_fwd`.
pub(super) static WS_REPCONV_FOLD_FWD: KernelDef = KernelDef {
    name: "ws_repconv_fold_fwd",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(gen_fwd),
};

/// Kernel definition for `ws_repconv_fold_bwd`.
pub(super) static WS_REPCONV_FOLD_BWD: KernelDef = KernelDef {
    name: "ws_repconv_fold_bwd",
    storage: &[R, RW, RW, RW, RW],
    source: Source::Generated(gen_bwd),
};

fn check_u32_span(elems: usize, op: &'static str) -> Result<()> {
    if elems > u32::MAX as usize {
        return Err(GpuError::Limit(format!("{op}: tensor span {elems} exceeds u32")));
    }
    Ok(())
}

fn gen_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let has_gamma_id = spec.get_bool("HAS_GAMMA_ID");
    let io = scalar_io("E", "ld", Some("st"), f16);
    let binds = emit_binds(
        &[("W3X3", "E"), ("W1X3", "E"), ("W3X1", "E"), ("W1X1", "E"), ("GAMMA_ID", "E")],
        &[("W_EFF", "E")],
    );
    let center_block = if has_gamma_id {
        "  let ci = pu(1u);\n\
         \x20 let c0 = idx / ci;\n\
         \x20 let c1 = idx - c0 * ci;\n\
         \x20 var c11 = (((ld(W3X3[b9 + 4u]) + h1) + v1) + p0);\n\
         \x20 if (c0 == c1) { c11 += ld(GAMMA_ID[c0]); }\n\
         \x20 W_EFF[b9 + 4u] = st(c11);\n"
    } else {
        "  W_EFF[b9 + 4u] = st(((ld(W3X3[b9 + 4u]) + h1) + v1) + p0);\n"
    };
    format!(
        "{io}{binds}\n\
         @compute @workgroup_size({WG})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let idx = linear_id(wid, nwg, lid, {WG}u);\n\
         \x20 if (idx >= pu(0u)) {{ return; }}\n\
         \x20 let b9 = idx * 9u;\n\
         \x20 let b3 = idx * 3u;\n\
         \x20 let h0 = ld(W1X3[b3]);\n\
         \x20 let h1 = ld(W1X3[b3 + 1u]);\n\
         \x20 let h2 = ld(W1X3[b3 + 2u]);\n\
         \x20 let v0 = ld(W3X1[b3]);\n\
         \x20 let v1 = ld(W3X1[b3 + 1u]);\n\
         \x20 let v2 = ld(W3X1[b3 + 2u]);\n\
         \x20 let p0 = ld(W1X1[idx]);\n\
         \x20 W_EFF[b9] = W3X3[b9];\n\
         \x20 W_EFF[b9 + 1u] = st(ld(W3X3[b9 + 1u]) + v0);\n\
         \x20 W_EFF[b9 + 2u] = W3X3[b9 + 2u];\n\
         \x20 W_EFF[b9 + 3u] = st(ld(W3X3[b9 + 3u]) + h0);\n\
         {center_block}\
         \x20 W_EFF[b9 + 5u] = st(ld(W3X3[b9 + 5u]) + h2);\n\
         \x20 W_EFF[b9 + 6u] = W3X3[b9 + 6u];\n\
         \x20 W_EFF[b9 + 7u] = st(ld(W3X3[b9 + 7u]) + v2);\n\
         \x20 W_EFF[b9 + 8u] = W3X3[b9 + 8u];\n\
         }}\n"
    )
}

fn gen_bwd(spec: &Spec) -> String {
    let has_gamma_id = spec.get_bool("HAS_GAMMA_ID");
    let binds =
        emit_binds(&[("GRAD", "T")], &[("DW1X3", "T"), ("DW3X1", "T"), ("DW1X1", "T"), ("DGAMMA_ID", "T")]);
    let gamma_block = if has_gamma_id {
        "  let ci = pu(1u);\n\
         \x20 let c0 = idx / ci;\n\
         \x20 let c1 = idx - c0 * ci;\n\
         \x20 if (c0 == c1) { DGAMMA_ID[c0] = g4; }\n"
    } else {
        ""
    };
    format!(
        "{binds}\n\
         @compute @workgroup_size({WG})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let idx = linear_id(wid, nwg, lid, {WG}u);\n\
         \x20 if (idx >= pu(0u)) {{ return; }}\n\
         \x20 let b9 = idx * 9u;\n\
         \x20 let b3 = idx * 3u;\n\
         \x20 let g1 = GRAD[b9 + 1u];\n\
         \x20 let g3 = GRAD[b9 + 3u];\n\
         \x20 let g4 = GRAD[b9 + 4u];\n\
         \x20 let g5 = GRAD[b9 + 5u];\n\
         \x20 let g7 = GRAD[b9 + 7u];\n\
         \x20 DW1X3[b3] = g3;\n\
         \x20 DW1X3[b3 + 1u] = g4;\n\
         \x20 DW1X3[b3 + 2u] = g5;\n\
         \x20 DW3X1[b3] = g1;\n\
         \x20 DW3X1[b3 + 1u] = g4;\n\
         \x20 DW3X1[b3 + 2u] = g7;\n\
         \x20 DW1X1[idx] = g4;\n\
         {gamma_block}\
         }}\n"
    )
}

/// Dispatches fused `WsQARepConv3x3` weight-space folding forward:
/// `w_eff = w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag_3x3(gamma_id)`.
#[allow(clippy::too_many_arguments)]
pub fn ws_repconv_fold_fwd(
    ctx: &GpuContext,
    w3x3: &wgpu::Buffer,
    w1x3: &wgpu::Buffer,
    w3x1: &wgpu::Buffer,
    w1x1: &wgpu::Buffer,
    gamma_id: Option<&wgpu::Buffer>,
    w_eff: &wgpu::Buffer,
    [co, ci]: [usize; 2],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "ws_repconv_fold_fwd";
    check_storage_slots(ctx, 6, OP)?;
    check_dtype(ctx, dtype, OP)?;
    if gamma_id.is_some() && co != ci {
        return Err(shape_err(format!("{OP}: gamma_id requires co == ci (got co={co}, ci={ci})")));
    }
    let pairs = prod(&[co, ci])?;
    let elems_3x3 = prod(&[pairs, 9])?;
    let elems_3 = prod(&[pairs, 3])?;
    check_u32_span(elems_3x3, OP)?;
    check_buf(w3x3, elems_3x3, dtype, "ws_repconv_fold_fwd w3x3")?;
    check_buf(w1x3, elems_3, dtype, "ws_repconv_fold_fwd w1x3")?;
    check_buf(w3x1, elems_3, dtype, "ws_repconv_fold_fwd w3x1")?;
    check_buf(w1x1, pairs, dtype, "ws_repconv_fold_fwd w1x1")?;
    if let Some(g) = gamma_id {
        check_buf(g, co, dtype, "ws_repconv_fold_fwd gamma_id")?;
    }
    check_buf(w_eff, elems_3x3, dtype, "ws_repconv_fold_fwd w_eff")?;
    if pairs == 0 {
        return Ok(());
    }
    let spec = Spec::new().f16(dtype == DType::F16).bool("HAS_GAMMA_ID", gamma_id.is_some());
    let k = ctx.kernel(&WS_REPCONV_FOLD_FWD, spec)?;
    let p = Params::new().uz(pairs)?.uz(ci)?;
    ctx.dispatch(
        &k,
        &[w3x3, w1x3, w3x1, w1x1, gamma_id.unwrap_or(ctx.dummy()), w_eff],
        &p,
        ctx.grid_1d(pairs as u64, WG)?,
    )
}

/// Dispatches fused `WsQARepConv3x3` weight-space folding backward, extracting `dw1x3`, `dw3x1`,
/// `dw1x1`, and optional diagonal `dgamma_id` from `grad_w_eff` (`dw3x3` equals `grad_w_eff`).
#[allow(clippy::too_many_arguments)]
pub fn ws_repconv_fold_bwd(
    ctx: &GpuContext,
    grad_w_eff: &wgpu::Buffer,
    dw1x3: &wgpu::Buffer,
    dw3x1: &wgpu::Buffer,
    dw1x1: &wgpu::Buffer,
    dgamma_id: Option<&wgpu::Buffer>,
    [co, ci]: [usize; 2],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "ws_repconv_fold_bwd";
    check_storage_slots(ctx, 5, OP)?;
    check_dtype(ctx, dtype, OP)?;
    if dgamma_id.is_some() && co != ci {
        return Err(shape_err(format!("{OP}: dgamma_id requires co == ci (got co={co}, ci={ci})")));
    }
    let pairs = prod(&[co, ci])?;
    let elems_3x3 = prod(&[pairs, 9])?;
    let elems_3 = prod(&[pairs, 3])?;
    check_u32_span(elems_3x3, OP)?;
    check_buf(grad_w_eff, elems_3x3, dtype, "ws_repconv_fold_bwd grad_w_eff")?;
    check_buf(dw1x3, elems_3, dtype, "ws_repconv_fold_bwd dw1x3")?;
    check_buf(dw3x1, elems_3, dtype, "ws_repconv_fold_bwd dw3x1")?;
    check_buf(dw1x1, pairs, dtype, "ws_repconv_fold_bwd dw1x1")?;
    if let Some(dg) = dgamma_id {
        check_buf(dg, co, dtype, "ws_repconv_fold_bwd dgamma_id")?;
    }
    if pairs == 0 {
        return Ok(());
    }
    let spec = Spec::new().f16(dtype == DType::F16).bool("HAS_GAMMA_ID", dgamma_id.is_some());
    let k = ctx.kernel(&WS_REPCONV_FOLD_BWD, spec)?;
    let p = Params::new().uz(pairs)?.uz(ci)?;
    ctx.dispatch(
        &k,
        &[grad_w_eff, dw1x3, dw3x1, dw1x1, dgamma_id.unwrap_or(ctx.dummy())],
        &p,
        ctx.grid_1d(pairs as u64, WG)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::render;
    use crate::tests::{ctx, read_pod, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn ws_repconv_wgsl_is_portable_and_specializes_gamma_id() {
        for &f16 in &[false, true] {
            for &has_gid in &[false, true] {
                let s = Spec::new().f16(f16).bool("HAS_GAMMA_ID", has_gid);
                let fwd = render(&WS_REPCONV_FOLD_FWD, &s);
                let bwd = render(&WS_REPCONV_FOLD_BWD, &s);
                for src in [&fwd, &bwd] {
                    assert!(!src.contains("subgroup"), "unexpected subgroup token:\n{src}");
                    assert!(!src.contains("workgroupBarrier"), "unexpected barrier:\n{src}");
                    if !f16 {
                        assert!(!src.contains("enable f16"), "unexpected enable f16:\n{src}");
                    }
                    assert_eq!(src.contains("let c0 = idx / ci;"), has_gid);
                }
            }
        }
    }

    #[test]
    fn ws_repconv_raw_kernel_matches_cpu_and_validates_errors() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(3201);
        for &(co, ci, has_gid) in &[(1usize, 1usize, true), (16, 16, true), (16, 24, false)] {
            let pairs = co * ci;
            let w3x3: Vec<f32> = (0..pairs * 9).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let w1x3: Vec<f32> = (0..pairs * 3).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let w3x1: Vec<f32> = (0..pairs * 3).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let w1x1: Vec<f32> = (0..pairs).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let gid: Vec<f32> = (0..co).map(|_| rng.uniform(0.5, 1.5)).collect();

            let (b33, b13, b31, b11, bg) = (
                upload_pod(&ctx, &w3x3),
                upload_pod(&ctx, &w1x3),
                upload_pod(&ctx, &w3x1),
                upload_pod(&ctx, &w1x1),
                upload_pod(&ctx, &gid),
            );
            let out = ctx.alloc(DType::F32.bytes(pairs * 9)).unwrap();
            ws_repconv_fold_fwd(
                &ctx,
                b33.raw(),
                b13.raw(),
                b31.raw(),
                b11.raw(),
                has_gid.then_some(bg.raw()),
                out.raw(),
                [co, ci],
                DType::F32,
            )
            .unwrap();
            let got: Vec<f32> = read_pod(&ctx, out.raw(), pairs * 9);
            for (c0, &gid_c0) in gid.iter().enumerate() {
                for c1 in 0..ci {
                    let idx = c0 * ci + c1;
                    let (b9, b3) = (idx * 9, idx * 3);
                    let mut want = [0.0f32; 9];
                    want.copy_from_slice(&w3x3[b9..b9 + 9]);
                    want[3] += w1x3[b3];
                    want[4] += w1x3[b3 + 1];
                    want[5] += w1x3[b3 + 2];
                    want[1] += w3x1[b3];
                    want[4] += w3x1[b3 + 1];
                    want[7] += w3x1[b3 + 2];
                    want[4] += w1x1[idx];
                    if has_gid && c0 == c1 {
                        want[4] += gid_c0;
                    }
                    for k in 0..9 {
                        assert_eq!(got[b9 + k].to_bits(), want[k].to_bits(), "fwd {co}x{ci} idx={idx} k={k}");
                    }
                }
            }

            let grad: Vec<f32> = (0..pairs * 9).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let bgrad = upload_pod(&ctx, &grad);
            let dw13 = ctx.alloc(DType::F32.bytes(pairs * 3)).unwrap();
            let dw31 = ctx.alloc(DType::F32.bytes(pairs * 3)).unwrap();
            let dw11 = ctx.alloc(DType::F32.bytes(pairs)).unwrap();
            let dgid = ctx.alloc(DType::F32.bytes(co)).unwrap();
            ws_repconv_fold_bwd(
                &ctx,
                bgrad.raw(),
                dw13.raw(),
                dw31.raw(),
                dw11.raw(),
                has_gid.then_some(dgid.raw()),
                [co, ci],
                DType::F32,
            )
            .unwrap();
            let g13: Vec<f32> = read_pod(&ctx, dw13.raw(), pairs * 3);
            let g31: Vec<f32> = read_pod(&ctx, dw31.raw(), pairs * 3);
            let g11: Vec<f32> = read_pod(&ctx, dw11.raw(), pairs);
            let gg: Vec<f32> = if has_gid { read_pod(&ctx, dgid.raw(), co) } else { Vec::new() };
            for c0 in 0..co {
                for c1 in 0..ci {
                    let idx = c0 * ci + c1;
                    let (b9, b3) = (idx * 9, idx * 3);
                    assert_eq!(&g13[b3..b3 + 3], &[grad[b9 + 3], grad[b9 + 4], grad[b9 + 5]]);
                    assert_eq!(&g31[b3..b3 + 3], &[grad[b9 + 1], grad[b9 + 4], grad[b9 + 7]]);
                    assert_eq!(g11[idx], grad[b9 + 4]);
                }
            }
            if has_gid {
                for (c0, &got_g) in gg.iter().enumerate() {
                    let idx = c0 * ci + c0;
                    assert_eq!(got_g, grad[idx * 9 + 4]);
                }
            }
        }

        // Validation: co != ci with gamma_id fails cleanly; zero-dim succeeds with no dispatch.
        let d = ctx.alloc(16).unwrap();
        assert!(matches!(
            ws_repconv_fold_fwd(
                &ctx,
                d.raw(),
                d.raw(),
                d.raw(),
                d.raw(),
                Some(d.raw()),
                d.raw(),
                [4, 8],
                DType::F32
            ),
            Err(GpuError::Shape(_))
        ));
        assert!(matches!(
            ws_repconv_fold_bwd(&ctx, d.raw(), d.raw(), d.raw(), d.raw(), Some(d.raw()), [4, 8], DType::F32),
            Err(GpuError::Shape(_))
        ));
        ws_repconv_fold_fwd(&ctx, d.raw(), d.raw(), d.raw(), d.raw(), None, d.raw(), [0, 4], DType::F32)
            .unwrap();
        ws_repconv_fold_bwd(&ctx, d.raw(), d.raw(), d.raw(), d.raw(), None, [0, 4], DType::F32).unwrap();
    }
}
