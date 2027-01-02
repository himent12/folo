//! Parity, finite-difference gradient, GPU dispatch-trace, and `ForwardPlans` tests for the
//! accelerated [`WorldVae`] / [`SpatialCodec`] inference path (`encode_neg_one`, `decode_neg_one`,
//! commuted `VaeUpBlock` + `conv_halo_up2x`, fused residual `conv_halo_res`, and `conv_halo_out3_tanh`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{Result, SpatialCodec, WorldVae, WorldVaeConfig};

use super::common::{
    assert_all_err, assert_all_finite, assert_close, assert_finite_diff_1d_vs_fd, assert_finite_diff_param,
    f32s, gpu, gpu_dtypes, prep_gpu, private_gpu_ctx, rand_rgb, tiny_vae_cfg, trace_op_names,
};

#[test]
fn spatial_codec_and_world_vae_inference_fast_path_parity() {
    let mut rng = Rng::seed(4101);
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        for (downsample, scale, batch) in [(4usize, 1.0f32, 1usize), (8, 0.45, 2)] {
            let vae = WorldVae::new(
                tiny_vae_cfg(downsample, 4).with_upsample(upsample).with_latent_scale(scale),
                &mut Rng::seed(42 + downsample as u64),
            )
            .unwrap();
            let side = downsample * 2;
            let x01 = rand_rgb([batch, 3, side, side], 0.2, &mut rng);
            let x_neg1 = x01.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
            let (mu_t, _) = vae.encode_dist(&x01).unwrap();
            let z_t = if (scale - 1.0).abs() > 1e-7 { mu_t.mul_scalar(scale).unwrap() } else { mu_t };
            let dec01_t = vae.decode(&z_t).unwrap();
            let dec_neg1_t = dec01_t.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
            let _ng = no_grad();
            assert_close(&vae.encode(&x01).unwrap(), &z_t, 1e-5, 1e-5, "encode");
            assert_close(&vae.encode_neg_one(&x_neg1).unwrap(), &z_t, 1e-5, 1e-5, "encode_neg_one");
            assert_close(&vae.decode(&z_t).unwrap(), &dec01_t, 1e-5, 1e-5, "decode");
            assert_close(&vae.decode_neg_one(&z_t).unwrap(), &dec_neg1_t, 1e-5, 1e-5, "decode_neg_one");
        }
    }
    let vae = WorldVae::new(tiny_vae_cfg(4, 4), &mut Rng::seed(9)).unwrap();
    assert_all_err([Tensor::zeros([1, 4, 8, 8]), Tensor::zeros([1, 3, 6, 8])], |t| vae.encode_neg_one(&t));
    assert!(vae.decode_neg_one(&Tensor::zeros([1, 3, 2, 2])).is_err());
}

#[test]
fn world_vae_commuted_nearest_and_pixel_shuffle_grad_check() {
    let mut rng = Rng::seed(4103);
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        for (downsample, z_side) in [(4usize, 2usize), (8, 1)] {
            let vcfg = WorldVaeConfig {
                downsample,
                latent_channels: 2,
                base_channels: 4,
                groups: 2,
                latent_scale: 1.0,
                upsample,
            };
            let vae = WorldVae::new(vcfg, &mut Rng::seed(77 + downsample as u64)).unwrap();
            let named = vae.named_tensors();
            if upsample == VaeUpsample::Nearest && downsample == 8 {
                assert!(
                    named.iter().all(|n| n.name != "dec.up.0.res.skip.weight")
                        && named.iter().any(|n| n.name == "dec.up.1.res.skip.weight")
                );
            }
            let img_side = z_side * downsample;
            let z = Tensor::randn([1, 2, z_side, z_side], 0.0, 0.35, &mut rng).requires_grad_();
            let weights = Tensor::randn([1, 3, img_side, img_side], 0.0, 1.0, &mut rng);
            let score = |zin: &Tensor| {
                vae.decode_neg_one_unscaled(zin).unwrap().mul(&weights).unwrap().sum_all().unwrap()
            };
            let grads = score(&z).backward().unwrap();
            let eps = 2e-3f32;
            assert_finite_diff_1d_vs_fd(
                &f32s(&z),
                &f32s(grads.get(&z).unwrap()),
                eps,
                2e-3,
                2e-3,
                0,
                &format!("{upsample:?} d={downsample} z"),
                |v| {
                    let _ng = no_grad();
                    score(&Tensor::from_vec(v, [1, 2, z_side, z_side]).unwrap()).item::<f32>().unwrap()
                },
            );
            for target in [
                "dec.up.0.res.norm1.weight",
                "dec.up.0.res.conv1.weight",
                "dec.up.0.res.conv2.weight",
                "dec.up.1.res.skip.weight",
                "dec.out.weight",
            ] {
                let Some(entry) = named.iter().find(|n| n.name == target) else { continue };
                let g_vec = f32s(grads.get(&entry.tensor).unwrap());
                let n = g_vec.len();
                assert_finite_diff_param(
                    &entry.tensor,
                    &g_vec,
                    &[0, n / 2, n - 1],
                    eps,
                    2e-3,
                    target,
                    || score(&z.detach()).item::<f32>().unwrap(),
                );
            }
        }
    }
}

#[test]
fn gpu_world_vae_halo_up2x_out3_parity_dispatch_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    let mut rng = Rng::seed(4104);

    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        let cpu_vae = WorldVae::new(
            tiny_vae_cfg(8, 8).with_upsample(upsample).with_latent_scale(0.7),
            &mut Rng::seed(55),
        )
        .unwrap();
        let rgb_neg1_cpu =
            rand_rgb([2, 3, 64, 64], 0.2, &mut rng).mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
        let (z_cpu, dec_neg1_cpu) = folo_core::with_no_grad(|| {
            let z = cpu_vae.encode_neg_one(&rgb_neg1_cpu).unwrap();
            (z.clone(), cpu_vae.decode_neg_one(&z).unwrap())
        });
        for &dt in gpu_dtypes(dev) {
            let gpu_vae = prep_gpu(cpu_vae.clone_weights().unwrap(), dev, dt, true);
            let rgb_neg1_g = rgb_neg1_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let _ng = no_grad();
            let z_g = gpu_vae.encode_neg_one(&rgb_neg1_g).unwrap();
            let dec_neg1_g = gpu_vae.decode_neg_one(&z_g).unwrap();
            let tol = if dt == DType::F16 { 1.5e-2 } else { 2e-3 };
            assert_close(&z_g, &z_cpu, tol, tol, "gpu encode_neg_one");
            assert_close(&dec_neg1_g, &dec_neg1_cpu, tol, tol, "gpu decode_neg_one");

            let plans = ForwardPlans::new();
            let visit =
                |f: &mut dyn FnMut(&Tensor)| gpu_vae.named_tensors().iter().for_each(|nt| f(&nt.tensor));
            let run3 = |key: u64, inp: &Tensor, op: fn(&WorldVae, &Tensor) -> Result<Tensor>| {
                (0..3)
                    .map(|_| {
                        plans
                            .run(&[key, dt as u64], inp, &visit, |x| {
                                Ok::<_, folo_world::WorldError>(vec![op(&gpu_vae, x)?])
                            })
                            .unwrap()
                            .pop()
                            .unwrap()
                    })
                    .last()
                    .unwrap()
            };
            assert_close(&run3(0, &rgb_neg1_g, WorldVae::encode_neg_one), &z_g, 1e-5, 1e-5, "plan enc");
            assert_close(&run3(1, &z_g, WorldVae::decode_neg_one), &dec_neg1_g, 1e-5, 1e-5, "plan dec");
            assert!(plans.replays() >= 2, "refusal={:?}", plans.refusal());
        }
    }

    if ctx.caps().max_workgroup_storage >= 16_384 && ctx.caps().max_storage_buffers >= 5 {
        let (pctx, pdev) = private_gpu_ctx(9);
        pctx.set_tensor_cores(false);
        for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
            let vae = prep_gpu(
                WorldVae::new(WorldVaeConfig::new(8, 8).with_upsample(upsample), &mut Rng::seed(89)).unwrap(),
                pdev,
                DType::F32,
                true,
            );
            let z = Tensor::randn([1, 8, 32, 32], 0.0, 0.4, &mut rng).to_device(pdev).unwrap();
            let _ng = no_grad();
            let _ = (vae.decode_neg_one(&z).unwrap(), vae.decode(&z).unwrap());
            let ((y_neg1, names_neg1), (_, names_01)) = (
                trace_op_names(&pctx, || vae.decode_neg_one(&z).unwrap()),
                trace_op_names(&pctx, || vae.decode(&z).unwrap()),
            );
            assert_all_finite(&y_neg1, "y_neg1");
            assert!(
                names_neg1.len() + 2 <= names_01.len()
                    && names_neg1.contains(&"conv_halo_out3_tanh")
                    && names_neg1.contains(&"conv_halo_res")
            );
            match upsample {
                VaeUpsample::Nearest => assert!(
                    names_neg1.contains(&"conv_halo_up2x") && !names_neg1.contains(&"conv2d_up2x_pack")
                ),
                VaeUpsample::PixelShuffle => assert!(names_neg1.contains(&"conv_halo")),
            }
            let mut z_nan = vec![0.0f32; 8 * 32 * 32];
            z_nan[0] = f32::NAN;
            assert!(
                vae.decode_neg_one(
                    &Tensor::from_vec(z_nan, [1, 8, 32, 32]).unwrap().to_device(pdev).unwrap()
                )
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .any(|v| v.is_nan())
            );
        }
        assert!(pctx.kernels_without_registry().is_empty());
    }
}
