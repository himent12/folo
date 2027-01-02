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
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    WGSL_MAIN_64, check_buf, check_storage_slots, check_u32_span, emit_binds, prod, scalar_io,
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

fn wgsl_fold_head(pre: &str, body: &str) -> String {
    format!(
        "{pre}\n{WGSL_MAIN_64}\
         \x20 let idx = linear_id(wid, nwg, lid, {WG}u); if (idx >= pu(0u)) {{ return; }}\n\
         \x20 let b9 = idx * 9u; let b3 = idx * 3u;\n{body}}}\n"
    )
}

fn gen_fwd(spec: &Spec) -> String {
    let pre = format!(
        "{}{}",
        scalar_io("E", "ld", Some("st"), spec.is_f16()),
        emit_binds(
            &[("W3X3", "E"), ("W1X3", "E"), ("W3X1", "E"), ("W1X1", "E"), ("GAMMA_ID", "E")],
            &[("W_EFF", "E")],
        ),
    );
    let center = if spec.get_bool("HAS_GAMMA_ID") {
        "  let ci = pu(1u); let c0 = idx / ci; let c1 = idx - c0 * ci;\n\
         \x20 var c11 = (((ld(W3X3[b9 + 4u]) + h1) + v1) + p0); if (c0 == c1) { c11 += ld(GAMMA_ID[c0]); }\n\
         \x20 W_EFF[b9 + 4u] = st(c11);\n"
    } else {
        "  W_EFF[b9 + 4u] = st(((ld(W3X3[b9 + 4u]) + h1) + v1) + p0);\n"
    };
    wgsl_fold_head(
        &pre,
        &format!(
            "  let h0 = ld(W1X3[b3]); let h1 = ld(W1X3[b3 + 1u]); let h2 = ld(W1X3[b3 + 2u]);\n\
             \x20 let v0 = ld(W3X1[b3]); let v1 = ld(W3X1[b3 + 1u]); let v2 = ld(W3X1[b3 + 2u]); let p0 = ld(W1X1[idx]);\n\
             \x20 W_EFF[b9] = W3X3[b9]; W_EFF[b9 + 1u] = st(ld(W3X3[b9 + 1u]) + v0); W_EFF[b9 + 2u] = W3X3[b9 + 2u];\n\
             \x20 W_EFF[b9 + 3u] = st(ld(W3X3[b9 + 3u]) + h0);\n{center}\
             \x20 W_EFF[b9 + 5u] = st(ld(W3X3[b9 + 5u]) + h2); W_EFF[b9 + 6u] = W3X3[b9 + 6u];\n\
             \x20 W_EFF[b9 + 7u] = st(ld(W3X3[b9 + 7u]) + v2); W_EFF[b9 + 8u] = W3X3[b9 + 8u];\n"
        ),
    )
}

fn gen_bwd(spec: &Spec) -> String {
    let pre =
        emit_binds(&[("GRAD", "T")], &[("DW1X3", "T"), ("DW3X1", "T"), ("DW1X1", "T"), ("DGAMMA_ID", "T")]);
    let gamma = if spec.get_bool("HAS_GAMMA_ID") {
        "  let ci = pu(1u); let c0 = idx / ci; let c1 = idx - c0 * ci; if (c0 == c1) { DGAMMA_ID[c0] = g4; }\n"
    } else {
        ""
    };
    wgsl_fold_head(
        &pre,
        &format!(
            "  let g1 = GRAD[b9 + 1u]; let g3 = GRAD[b9 + 3u]; let g4 = GRAD[b9 + 4u]; let g5 = GRAD[b9 + 5u]; let g7 = GRAD[b9 + 7u];\n\
             \x20 DW1X3[b3] = g3; DW1X3[b3 + 1u] = g4; DW1X3[b3 + 2u] = g5;\n\
             \x20 DW3X1[b3] = g1; DW3X1[b3 + 1u] = g4; DW3X1[b3 + 2u] = g7; DW1X1[idx] = g4;\n{gamma}"
        ),
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fold(
    ctx: &GpuContext,
    def: &'static KernelDef,
    op: &'static str,
    b33: &wgpu::Buffer,
    b13: &wgpu::Buffer,
    b31: &wgpu::Buffer,
    b11: &wgpu::Buffer,
    gamma: Option<&wgpu::Buffer>,
    extra: Option<&wgpu::Buffer>,
    [co, ci]: [usize; 2],
    dtype: DType,
) -> Result<()> {
    check_storage_slots(ctx, def.storage.len() as u32, op)?;
    check_dtype(ctx, dtype, op)?;
    shape_error_if!(
        gamma.is_some() && co != ci,
        format!("{op}: gamma_id requires co == ci (got co={co}, ci={ci})")
    );
    let pairs = prod(&[co, ci])?;
    let (e9, e3) = (prod(&[pairs, 9])?, prod(&[pairs, 3])?);
    check_u32_span(e9, op)?;
    for (b, n, lbl) in [(b33, e9, "w3x3/grad"), (b13, e3, "1x3"), (b31, e3, "3x1"), (b11, pairs, "1x1")] {
        check_buf(b, n, dtype, format!("{op} {lbl}"))?;
    }
    if let Some(g) = gamma {
        check_buf(g, co, dtype, format!("{op} gamma_id"))?;
    }
    if let Some(e) = extra {
        check_buf(e, e9, dtype, format!("{op} w_eff"))?;
    }
    if pairs == 0 {
        return Ok(());
    }
    let k = ctx.kernel(def, Spec::new().f16(dtype == DType::F16).bool("HAS_GAMMA_ID", gamma.is_some()))?;
    let p = Params::new().uz(pairs)?.uz(ci)?;
    let g = gamma.unwrap_or(ctx.dummy());
    let grid = ctx.grid_1d(pairs as u64, WG)?;
    match extra {
        Some(out) => ctx.dispatch(&k, &[b33, b13, b31, b11, g, out], &p, grid),
        None => ctx.dispatch(&k, &[b33, b13, b31, b11, g], &p, grid),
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
    dispatch_fold(
        ctx,
        &WS_REPCONV_FOLD_FWD,
        "ws_repconv_fold_fwd",
        w3x3,
        w1x3,
        w3x1,
        w1x1,
        gamma_id,
        Some(w_eff),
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
    dispatch_fold(
        ctx,
        &WS_REPCONV_FOLD_BWD,
        "ws_repconv_fold_bwd",
        grad_w_eff,
        dw1x3,
        dw3x1,
        dw1x1,
        dgamma_id,
        None,
        dims,
        dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuError;
    use crate::pipeline::portable_wgsl;
    use crate::tests::{alloc_f32, ctx, read_pod, unif_vec, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn ws_repconv_wgsl_is_portable_and_specializes_gamma_id() {
        for (f16, has_gid) in [(false, false), (false, true), (true, false), (true, true)] {
            for def in [&WS_REPCONV_FOLD_FWD, &WS_REPCONV_FOLD_BWD] {
                let src = portable_wgsl(def, Spec::new().f16(f16).bool("HAS_GAMMA_ID", has_gid));
                assert!(!src.contains("workgroupBarrier") && (f16 || !src.contains("enable f16")));
                assert_eq!(src.contains("let c0 = idx / ci;"), has_gid);
            }
        }
    }

    #[test]
    fn ws_repconv_raw_kernel_matches_cpu_and_validates_errors() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(3201);
        for &(co, ci, has_gid) in &[(1usize, 1usize, true), (16, 16, true), (16, 24, false)] {
            let pairs = co * ci;
            let (w33, w13, w31, w11, gid) = (
                unif_vec(&mut rng, pairs * 9, -1.0, 1.0),
                unif_vec(&mut rng, pairs * 3, -1.0, 1.0),
                unif_vec(&mut rng, pairs * 3, -1.0, 1.0),
                unif_vec(&mut rng, pairs, -1.0, 1.0),
                unif_vec(&mut rng, co, 0.5, 1.5),
            );
            let [b33, b13, b31, b11, bg] = [&w33, &w13, &w31, &w11, &gid].map(|v| upload_pod(&ctx, v));
            let out = alloc_f32(&ctx, pairs * 9);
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
            for (c0, &gc0) in gid.iter().enumerate() {
                for c1 in 0..ci {
                    let (idx, b9, b3) = (c0 * ci + c1, (c0 * ci + c1) * 9, (c0 * ci + c1) * 3);
                    let mut want = [0.0f32; 9];
                    want.copy_from_slice(&w33[b9..b9 + 9]);
                    for (k, v) in [
                        (3, w13[b3]),
                        (4, w13[b3 + 1]),
                        (5, w13[b3 + 2]),
                        (1, w31[b3]),
                        (4, w31[b3 + 1]),
                        (7, w31[b3 + 2]),
                        (4, w11[idx]),
                    ] {
                        want[k] += v;
                    }
                    if has_gid && c0 == c1 {
                        want[4] += gc0;
                    }
                    (0..9).for_each(|k| assert_eq!(got[b9 + k].to_bits(), want[k].to_bits()));
                }
            }
            let grad = unif_vec(&mut rng, pairs * 9, -2.0, 2.0);
            let (bgrad, [dw13, dw31, dw11, dgid]) =
                (upload_pod(&ctx, &grad), [pairs * 3, pairs * 3, pairs, co].map(|n| alloc_f32(&ctx, n)));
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
            let (g13, g31, g11): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                read_pod(&ctx, dw13.raw(), pairs * 3),
                read_pod(&ctx, dw31.raw(), pairs * 3),
                read_pod(&ctx, dw11.raw(), pairs),
            );
            for (idx, &v11) in g11.iter().enumerate() {
                let (b9, b3) = (idx * 9, idx * 3);
                assert_eq!(
                    (&g13[b3..b3 + 3], &g31[b3..b3 + 3], v11),
                    (
                        &[grad[b9 + 3], grad[b9 + 4], grad[b9 + 5]][..],
                        &[grad[b9 + 1], grad[b9 + 4], grad[b9 + 7]][..],
                        grad[b9 + 4]
                    )
                );
            }
            if has_gid {
                read_pod::<f32>(&ctx, dgid.raw(), co)
                    .iter()
                    .enumerate()
                    .for_each(|(c0, &v)| assert_eq!(v, grad[(c0 * ci + c0) * 9 + 4]));
            }
        }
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
