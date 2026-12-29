//! Integration tests for fused `norm_res_fwd` and `gated_res_add` under `PoisonGuard` (`poison_uninit(true)`)
//! and `!shader_f16` fallback safety.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::{
    try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln, try_norm_residual_affine,
};

use crate::{PoisonGuard, assert_all_finite, assert_close, private_no_f16_dev, shared_gpu_locked};

#[test]
fn norm_residual_and_gated_add_poison_guard_and_no_f16_fallback() {
    let Some((_lock, ctx, dev)) = shared_gpu_locked() else { return };
    let _poison = PoisonGuard::enable();
    let _ng = no_grad();
    let mut rng = Rng::seed(9901);

    let has_8 = ctx.caps().max_storage_buffers >= 8;
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        // Cover odd-row warp (`[1, 3, 19]`), vec4 warp (`[2, 5, 64]`), 256-thread cached (`[1, 2, 768]`),
        // and 256-thread streaming (`[1, 1, 4128]`). Every output byte must overwrite the NaN poison.
        for &(shape, label) in &[
            ([1usize, 3, 19], "odd scalar warp"),
            ([2, 5, 64], "vec4 warp"),
            ([1, 2, 768], "256t cached"),
            ([1, 1, 4128], "256t streaming"),
        ] {
            let [b, _, d] = shape;
            let x_c = Tensor::randn(shape, 0.0, 1.0, &mut rng);
            let dl_c = Tensor::randn(shape, 0.0, 1.0, &mut rng);
            let db_c = Tensor::randn([d], 0.0, 0.2, &mut rng);
            let g_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let sc_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let sh_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let to_g = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let (xg, dg, dbg, gg, scg, shg) =
                (to_g(&x_c), to_g(&dl_c), to_g(&db_c), to_g(&g_c), to_g(&sc_c), to_g(&sh_c));

            let x_ref =
                x_c.add(&dl_c.add(&db_c).unwrap().mul(&g_c.reshape([b, 1, d]).unwrap()).unwrap()).unwrap();
            let y_ref = x_ref.layer_norm_adaln(None, None, Some(&sc_c), Some(&sh_c), 1e-5).unwrap();
            let tol = if dt == DType::F16 { 3e-2 } else { 2e-3 };

            if has_8 {
                for write_x in [true, false] {
                    let (xo, y) = try_norm_residual_adaln(
                        &xg,
                        &dg,
                        Some(&dbg),
                        Some(&gg),
                        Some(&scg),
                        Some(&shg),
                        1e-5,
                        write_x,
                        dt,
                    )
                    .unwrap()
                    .expect("norm_res_fwd poison");
                    assert_all_finite(&y.to_dtype(DType::F32).unwrap(), &format!("y {label} {dt}"));
                    assert_close(
                        &y.to_dtype(DType::F32).unwrap(),
                        &y_ref,
                        tol,
                        tol,
                        &format!("adaln y {label} {dt} wx={write_x}"),
                    );
                    if let Some(xo) = xo {
                        assert_all_finite(&xo.to_dtype(DType::F32).unwrap(), &format!("xo {label} {dt}"));
                        assert_close(
                            &xo.to_dtype(DType::F32).unwrap(),
                            &x_ref,
                            tol,
                            tol,
                            &format!("adaln xo {label} {dt}"),
                        );
                    }
                }
            }

            let y_add = try_gated_residual_add(&xg, &dg, Some(&dbg), Some(&gg), dt)
                .unwrap()
                .expect("gated_res_add poison");
            assert_all_finite(&y_add.to_dtype(DType::F32).unwrap(), &format!("add {label} {dt}"));
            assert_close(
                &y_add.to_dtype(DType::F32).unwrap(),
                &x_ref,
                tol,
                tol,
                &format!("add {label} {dt}"),
            );
        }

        // Affine mixed & NCHW poisoned outputs.
        let nx =
            Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let nd =
            Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let ng = Tensor::randn([12], 0.0, 0.3, &mut rng).to_device(dev).unwrap();
        let yn = try_gated_residual_add_nchw(&nx, &nd, None, Some(&ng), dt).unwrap().expect("nchw poison");
        assert_all_finite(&yn.to_dtype(DType::F32).unwrap(), &format!("nchw {dt}"));
    }

    // `!shader_f16` adapter: F32 still fuses cleanly, while any F16 operand returns `Ok(None)` cleanly.
    if let Some((no16_dev, no16_ctx)) = private_no_f16_dev() {
        let x32 = Tensor::randn([1, 4, 16], 0.0, 1.0, &mut rng).to_device(no16_dev).unwrap();
        let d32 = Tensor::randn([1, 4, 16], 0.0, 1.0, &mut rng).to_device(no16_dev).unwrap();
        let w32 = Tensor::ones([16]).to_device(no16_dev).unwrap();
        if no16_ctx.caps().max_storage_buffers >= 8 {
            let (xo, y) =
                try_norm_residual_affine(&x32, &d32, None, None, Some(&w32), None, 1e-5, true, DType::F32)
                    .unwrap()
                    .expect("!shader_f16 F32 must still fuse");
            assert_all_finite(xo.as_ref().unwrap(), "no16 xo");
            assert_all_finite(&y, "no16 y");
        }
        assert!(
            try_norm_residual_affine(&x32, &d32, None, None, Some(&w32), None, 1e-5, true, DType::F16)
                .unwrap()
                .is_none(),
            "!shader_f16 must return Ok(None) when F16 output requested"
        );
        assert!(
            try_gated_residual_add(&x32, &d32, None, None, DType::F16).unwrap().is_none(),
            "!shader_f16 must return Ok(None) for F16 gated_res_add"
        );
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
