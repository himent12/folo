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
use crate::error::{Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    WGSL_MAIN_64, check_buf, check_bufs, check_storage_slots, check_u32_span, emit_binds, prod, push_uz,
    scalar_io,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

const WG: u32 = 64;

/// Kernel definition for `ws_repconv_fold_fwd`.
pub(super) static WS_REPCONV_FOLD_FWD: KernelDef =
    KernelDef::generated("ws_repconv_fold_fwd", &[R, R, R, R, R, RW], gen_fwd);

/// Kernel definition for `ws_repconv_fold_bwd`.
pub(super) static WS_REPCONV_FOLD_BWD: KernelDef =
    KernelDef::generated("ws_repconv_fold_bwd", &[R, RW, RW, RW, RW], gen_bwd);

fn gen_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let has_gamma_id = spec.get_bool("HAS_GAMMA_ID");
    let io = scalar_io("E", "ld", Some("st"), f16);
    let binds = emit_binds(
        &[("W3X3", "E"), ("W1X3", "E"), ("W3X1", "E"), ("W1X1", "E"), ("GAMMA_ID", "E")],
        &[("W_EFF", "E")],
    );
    let center_block = if has_gamma_id {
        "  let ci = pu(1u); let c0 = idx / ci; let c1 = idx - c0 * ci;\n\
         \x20 var c11 = (((ld(W3X3[b9 + 4u]) + h1) + v1) + p0);\n\
         \x20 if (c0 == c1) { c11 += ld(GAMMA_ID[c0]); }\n\
         \x20 W_EFF[b9 + 4u] = st(c11);\n"
    } else {
        "  W_EFF[b9 + 4u] = st(((ld(W3X3[b9 + 4u]) + h1) + v1) + p0);\n"
    };
    format!(
        "{io}{binds}\n{WGSL_MAIN_64}\
         \x20 let idx = linear_id(wid, nwg, lid, {WG}u); if (idx >= pu(0u)) {{ return; }}\n\
         \x20 let b9 = idx * 9u; let b3 = idx * 3u;\n\
         \x20 let h0 = ld(W1X3[b3]); let h1 = ld(W1X3[b3 + 1u]); let h2 = ld(W1X3[b3 + 2u]);\n\
         \x20 let v0 = ld(W3X1[b3]); let v1 = ld(W3X1[b3 + 1u]); let v2 = ld(W3X1[b3 + 2u]);\n\
         \x20 let p0 = ld(W1X1[idx]);\n\
         \x20 W_EFF[b9] = W3X3[b9]; W_EFF[b9 + 1u] = st(ld(W3X3[b9 + 1u]) + v0); W_EFF[b9 + 2u] = W3X3[b9 + 2u];\n\
         \x20 W_EFF[b9 + 3u] = st(ld(W3X3[b9 + 3u]) + h0);\n\
         {center_block}\
         \x20 W_EFF[b9 + 5u] = st(ld(W3X3[b9 + 5u]) + h2);\n\
         \x20 W_EFF[b9 + 6u] = W3X3[b9 + 6u]; W_EFF[b9 + 7u] = st(ld(W3X3[b9 + 7u]) + v2); W_EFF[b9 + 8u] = W3X3[b9 + 8u];\n\
         }}\n"
    )
}

fn gen_bwd(spec: &Spec) -> String {
    let has_gamma_id = spec.get_bool("HAS_GAMMA_ID");
    let binds =
        emit_binds(&[("GRAD", "T")], &[("DW1X3", "T"), ("DW3X1", "T"), ("DW1X1", "T"), ("DGAMMA_ID", "T")]);
    let gamma_block = if has_gamma_id {
        "  let ci = pu(1u); let c0 = idx / ci; let c1 = idx - c0 * ci; if (c0 == c1) { DGAMMA_ID[c0] = g4; }\n"
    } else {
        ""
    };
    format!(
        "{binds}\n{WGSL_MAIN_64}\
         \x20 let idx = linear_id(wid, nwg, lid, {WG}u); if (idx >= pu(0u)) {{ return; }}\n\
         \x20 let b9 = idx * 9u; let b3 = idx * 3u;\n\
         \x20 let g1 = GRAD[b9 + 1u]; let g3 = GRAD[b9 + 3u]; let g4 = GRAD[b9 + 4u]; let g5 = GRAD[b9 + 5u]; let g7 = GRAD[b9 + 7u];\n\
         \x20 DW1X3[b3] = g3; DW1X3[b3 + 1u] = g4; DW1X3[b3 + 2u] = g5;\n\
         \x20 DW3X1[b3] = g1; DW3X1[b3 + 1u] = g4; DW3X1[b3 + 2u] = g7;\n\
         \x20 DW1X1[idx] = g4;\n\
         {gamma_block}\
         }}\n"
    )
}

#[allow(clippy::too_many_arguments)]
fn ws_repconv_dispatch(
    ctx: &GpuContext,
    def: &'static KernelDef,
    (need_slots, op): (u32, &'static str),
    (b9_a, b13, b31, b11, gid, b9_b): (
        &wgpu::Buffer,
        &wgpu::Buffer,
        &wgpu::Buffer,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
        Option<&wgpu::Buffer>,
    ),
    [co, ci]: [usize; 2],
    dtype: DType,
) -> Result<()> {
    check_storage_slots(ctx, need_slots, op)?;
    check_dtype(ctx, dtype, op)?;
    if gid.is_some() && co != ci {
        return Err(shape_err(format!("{op}: gamma_id requires co == ci (got co={co}, ci={ci})")));
    }
    let pairs = prod(&[co, ci])?;
    let elems_3x3 = prod(&[pairs, 9])?;
    let elems_3 = prod(&[pairs, 3])?;
    check_u32_span(elems_3x3, op)?;
    check_bufs(
        &[(b9_a, elems_3x3, dtype), (b13, elems_3, dtype), (b31, elems_3, dtype), (b11, pairs, dtype)],
        op,
    )?;
    if let Some(g) = gid {
        check_buf(g, co, dtype, op)?;
    }
    if let Some(out) = b9_b {
        check_buf(out, elems_3x3, dtype, op)?;
    }
    if pairs == 0 {
        return Ok(());
    }
    let k = ctx.kernel(def, Spec::new().f16(dtype == DType::F16).bool("HAS_GAMMA_ID", gid.is_some()))?;
    let p = push_uz(Params::new(), &[pairs, ci])?;
    let g_buf = gid.unwrap_or(ctx.dummy());
    let grid = ctx.grid_1d(pairs as u64, WG)?;
    if let Some(out) = b9_b {
        ctx.dispatch(&k, &[b9_a, b13, b31, b11, g_buf, out], &p, grid)
    } else {
        ctx.dispatch(&k, &[b9_a, b13, b31, b11, g_buf], &p, grid)
    }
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
    dims: [usize; 2],
    dtype: DType,
) -> Result<()> {
    ws_repconv_dispatch(
        ctx,
        &WS_REPCONV_FOLD_FWD,
        (6, "ws_repconv_fold_fwd"),
        (w3x3, w1x3, w3x1, w1x1, gamma_id, Some(w_eff)),
        dims,
        dtype,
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
    dims: [usize; 2],
    dtype: DType,
) -> Result<()> {
    ws_repconv_dispatch(
        ctx,
        &WS_REPCONV_FOLD_BWD,
        (5, "ws_repconv_fold_bwd"),
        (grad_w_eff, dw1x3, dw3x1, dw1x1, dgamma_id, None),
        dims,
        dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::GpuError;
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, read_pod, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn ws_repconv_wgsl_is_portable_and_specializes_gamma_id() {
        for &f16 in &[false, true] {
            for &has_gid in &[false, true] {
                for def in [&WS_REPCONV_FOLD_FWD, &WS_REPCONV_FOLD_BWD] {
                    let src = portable_wgsl(def, Spec::new().f16(f16).bool("HAS_GAMMA_ID", has_gid));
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
        let (mut rng, alloc) = (Rng::seed(3201), |n| ctx.alloc(DType::F32.bytes(n)).unwrap());
        let mut rv = |n, lo, hi| (0..n).map(|_| rng.uniform(lo, hi)).collect::<Vec<f32>>();
        for &(co, ci, has_gid) in &[(1usize, 1usize, true), (16, 16, true), (16, 24, false)] {
            let pairs = co * ci;
            let (w3x3, w1x3, w3x1, w1x1, gid) = (
                rv(pairs * 9, -1.0, 1.0),
                rv(pairs * 3, -1.0, 1.0),
                rv(pairs * 3, -1.0, 1.0),
                rv(pairs, -1.0, 1.0),
                rv(co, 0.5, 1.5),
            );
            let [b33, b13, b31, b11, bg] = [&w3x3, &w1x3, &w3x1, &w1x1, &gid].map(|v| upload_pod(&ctx, v));
            let out = alloc(pairs * 9);
            let gid_opt = has_gid.then_some(bg.raw());
            ws_repconv_fold_fwd(
                &ctx,
                b33.raw(),
                b13.raw(),
                b31.raw(),
                b11.raw(),
                gid_opt,
                out.raw(),
                [co, ci],
                DType::F32,
            )
            .unwrap();
            let got: Vec<f32> = read_pod(&ctx, out.raw(), pairs * 9);
            for (c0, &gid_c0) in gid.iter().enumerate() {
                for c1 in 0..ci {
                    let (idx, b9, b3) = (c0 * ci + c1, (c0 * ci + c1) * 9, (c0 * ci + c1) * 3);
                    let mut want: [f32; 9] = w3x3[b9..b9 + 9].try_into().unwrap();
                    for (slot, delta) in [
                        (3, w1x3[b3]),
                        (4, w1x3[b3 + 1]),
                        (5, w1x3[b3 + 2]),
                        (1, w3x1[b3]),
                        (4, w3x1[b3 + 1]),
                        (7, w3x1[b3 + 2]),
                        (4, w1x1[idx]),
                    ] {
                        want[slot] += delta;
                    }
                    if has_gid && c0 == c1 {
                        want[4] += gid_c0;
                    }
                    for k in 0..9 {
                        assert_eq!(got[b9 + k].to_bits(), want[k].to_bits(), "fwd {co}x{ci} idx={idx} k={k}");
                    }
                }
            }

            let grad = rv(pairs * 9, -2.0, 2.0);
            let bgrad = upload_pod(&ctx, &grad);
            let (dw13, dw31, dw11, dgid) = (alloc(pairs * 3), alloc(pairs * 3), alloc(pairs), alloc(co));
            let dgid_opt = has_gid.then_some(dgid.raw());
            ws_repconv_fold_bwd(
                &ctx,
                bgrad.raw(),
                dw13.raw(),
                dw31.raw(),
                dw11.raw(),
                dgid_opt,
                [co, ci],
                DType::F32,
            )
            .unwrap();
            let (g13, g31, g11): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                read_pod(&ctx, dw13.raw(), pairs * 3),
                read_pod(&ctx, dw31.raw(), pairs * 3),
                read_pod(&ctx, dw11.raw(), pairs),
            );
            for c0 in 0..co {
                for c1 in 0..ci {
                    let (idx, b9, b3) = (c0 * ci + c1, (c0 * ci + c1) * 9, (c0 * ci + c1) * 3);
                    assert_eq!(&g13[b3..b3 + 3], &[grad[b9 + 3], grad[b9 + 4], grad[b9 + 5]]);
                    assert_eq!(&g31[b3..b3 + 3], &[grad[b9 + 1], grad[b9 + 4], grad[b9 + 7]]);
                    assert_eq!(g11[idx], grad[b9 + 4]);
                }
            }
            if has_gid {
                let gg: Vec<f32> = read_pod(&ctx, dgid.raw(), co);
                for (c0, &got_g) in gg.iter().enumerate() {
                    assert_eq!(got_g, grad[(c0 * ci + c0) * 9 + 4]);
                }
            }
        }

        // Validation: co != ci with gamma_id fails cleanly; zero-dim succeeds with no dispatch.
        let d = ctx.alloc(16).unwrap();
        let r = d.raw();
        assert!(matches!(
            ws_repconv_fold_fwd(&ctx, r, r, r, r, Some(r), r, [4, 8], DType::F32),
            Err(GpuError::Shape(_))
        ));
        assert!(matches!(
            ws_repconv_fold_bwd(&ctx, r, r, r, r, Some(r), [4, 8], DType::F32),
            Err(GpuError::Shape(_))
        ));
        ws_repconv_fold_fwd(&ctx, r, r, r, r, None, r, [0, 4], DType::F32).unwrap();
        ws_repconv_fold_bwd(&ctx, r, r, r, r, None, [0, 4], DType::F32).unwrap();
    }
}
