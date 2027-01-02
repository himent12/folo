//! Parity, finite-difference gradient, GPU dispatch-trace, and `ForwardPlans` tests for the
//! accelerated [`WorldVae`] / [`SpatialCodec`] inference path (`encode_neg_one`, `decode_neg_one`,
//! commuted `VaeUpBlock` + `conv_halo_up2x`, fused residual `conv_halo_res`, and `conv_halo_out3_tanh`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{PIXEL_IDENTITY_CODEC, Result, SpatialCodec, WorldVae, WorldVaeConfig};

use super::common::{
    assert_close, assert_finite_diff_1d_vs_fd, assert_finite_diff_param, f32s, gpu, gpu_dtypes, prep_gpu,
    private_gpu_ctx, rand_rgb, tiny_vae_cfg,
};

/// Minimal custom [`SpatialCodec`] relying on the defaulted `encode_neg_one` / `decode_neg_one`.
struct ScaleOnlyCodec;

impl SpatialCodec for ScaleOnlyCodec {
    fn latent_channels(&self) -> usize {
        3
    }

    fn spatial_downsample(&self) -> usize {
        1
    }

    fn encode(&self, pixels: &Tensor) -> Result<Tensor> {
        Ok(pixels.mul_scalar(0.5)?.add_scalar(0.25)?)
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        Ok(latents.sub_scalar(0.25)?.mul_scalar(2.0)?.clamp(0.0, 1.0)?)
    }
}

#[test]
fn spatial_codec_neg_one_default_and_identity_parity() {
    let mut rng = Rng::seed(4101);
    let rgb01 = rand_rgb([2, 3, 8, 8], 0.25, &mut rng);
    let rgb_neg1 = rgb01.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();

    // Default trait implementations delegate cleanly to encode / decode.
    let custom = ScaleOnlyCodec;
    let z_def = custom.encode_neg_one(&rgb_neg1).unwrap();
    let z_ref = custom.encode(&rgb01).unwrap();
    assert_close(&z_def, &z_ref, 1e-6, 1e-6, "default encode_neg_one");
    let rec_def = custom.decode_neg_one(&z_def).unwrap();
    let rec_ref = custom.decode(&z_def).unwrap().mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
    assert_close(&rec_def, &rec_ref, 1e-6, 1e-6, "default decode_neg_one");

    // PixelIdentityCodec skips redundant rescales and still validates shape + clamps decode.
    assert_close(
        &PIXEL_IDENTITY_CODEC.encode_neg_one(&rgb_neg1).unwrap(),
        &rgb_neg1,
        0.0,
        0.0,
        "identity encode_neg_one",
    );
    let wide = Tensor::from_vec(vec![-2.5f32, -1.0, 0.25, 3.0, -0.5, 1.5], [1, 3, 1, 2]).unwrap();
    let id_dec = PIXEL_IDENTITY_CODEC.decode_neg_one(&wide).unwrap();
    let id_ref = wide.clamp(-1.0, 1.0).unwrap();
    assert_close(&id_dec, &id_ref, 0.0, 0.0, "identity decode_neg_one clamp");
    assert!(PIXEL_IDENTITY_CODEC.encode_neg_one(&Tensor::zeros([1, 4, 4, 4])).is_err());
    assert!(PIXEL_IDENTITY_CODEC.decode_neg_one(&Tensor::zeros([1, 2, 4, 4])).is_err());
    let u8_rgb = Tensor::zeros_with([1, 3, 4, 4], DType::U8, folo_core::Device::Cpu).unwrap();
    assert!(PIXEL_IDENTITY_CODEC.encode_neg_one(&u8_rgb).is_err());
    assert!(PIXEL_IDENTITY_CODEC.decode_neg_one(&u8_rgb).is_err());
}

#[test]
fn world_vae_inference_fast_path_matches_training_and_scales() {
    let mut rng = Rng::seed(4102);
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        for (downsample, scale, batch) in [(4usize, 1.0f32, 1usize), (8, 0.45, 2)] {
            let vcfg = tiny_vae_cfg(downsample, 4).with_upsample(upsample).with_latent_scale(scale);
            let vae = WorldVae::new(vcfg, &mut Rng::seed(42 + downsample as u64)).unwrap();
            let side = downsample * 2;
            let rgb01 = rand_rgb([batch, 3, side, side], 0.2, &mut rng);
            let rgb_neg1 = rgb01.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();

            // Training-mode references (grad enabled -> full enc_out + unfused tanh).
            let (mu_train, _) = vae.encode_dist(&rgb01).unwrap();
            let z_train = if (scale - 1.0).abs() > 1e-7 {
                mu_train.mul_scalar(scale).unwrap()
            } else {
                mu_train.clone()
            };
            let dec01_train = vae.decode(&z_train).unwrap();
            let dec_neg1_train = dec01_train.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();

            // Inference fast path (no_grad -> zero-copy mu half-slice + fused tanh + direct [-1, 1]).
            let (z_inf01, z_inf_neg1, dec01_inf, dec_neg1_inf) = {
                let _ng = no_grad();
                (
                    vae.encode(&rgb01).unwrap(),
                    vae.encode_neg_one(&rgb_neg1).unwrap(),
                    vae.decode(&z_train).unwrap(),
                    vae.decode_neg_one(&z_train).unwrap(),
                )
            };

            assert_close(&z_inf01, &z_train, 1e-5, 1e-5, "encode infer vs train");
            assert_close(&z_inf_neg1, &z_train, 1e-5, 1e-5, "encode_neg_one vs train");
            assert_close(&dec01_inf, &dec01_train, 1e-5, 1e-5, "decode infer vs train");
            assert_close(&dec_neg1_inf, &dec_neg1_train, 1e-5, 1e-5, "decode_neg_one vs train");
        }
    }

    let vae = WorldVae::new(tiny_vae_cfg(4, 4), &mut Rng::seed(9)).unwrap();
    assert!(vae.encode_neg_one(&Tensor::zeros([1, 4, 8, 8])).is_err());
    assert!(vae.encode_neg_one(&Tensor::zeros([1, 3, 6, 8])).is_err());
    assert!(vae.decode_neg_one(&Tensor::zeros([1, 3, 2, 2])).is_err());
    let u8_rgb = Tensor::zeros_with([1, 3, 8, 8], DType::U8, folo_core::Device::Cpu).unwrap();
    let u8_lat = Tensor::zeros_with([1, 4, 2, 2], DType::U8, folo_core::Device::Cpu).unwrap();
    assert!(vae.encode_neg_one(&u8_rgb).is_err());
    assert!(vae.decode_neg_one(&u8_lat).is_err());
}

#[test]
fn world_vae_commuted_nearest_and_pixel_shuffle_grad_check() {
    let mut rng = Rng::seed(4103);
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        // Check both downsample=4 (all up blocks have skip=Some) and downsample=8 (dec.up.0 has
        // in_ch==out_ch -> skip=None, dec.up.1 has skip=Some) so both skip branches are grad-checked.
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
                assert!(named.iter().all(|n| n.name != "dec.up.0.res.skip.weight"));
                assert!(named.iter().any(|n| n.name == "dec.up.1.res.skip.weight"));
            }
            let img_side = z_side * downsample;
            let z = Tensor::randn([1, 2, z_side, z_side], 0.0, 0.35, &mut rng).requires_grad_();
            let weights = Tensor::randn([1, 3, img_side, img_side], 0.0, 1.0, &mut rng);

            let score = |zin: &Tensor| {
                vae.decode_neg_one_unscaled(zin).unwrap().mul(&weights).unwrap().sum_all().unwrap()
            };
            let grads = score(&z).backward().unwrap();
            let eps = 2e-3f32;
            let z_orig = f32s(&z);
            assert_finite_diff_1d_vs_fd(
                &z_orig,
                &f32s(grads.get(&z).expect("latent grad")),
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
            // Check representative decoder parameter gradients (norm1, skip, conv1, conv2, dec_out).
            for target in [
                "dec.up.0.res.norm1.weight",
                "dec.up.0.res.conv1.weight",
                "dec.up.0.res.conv2.weight",
                "dec.up.1.res.skip.weight",
                "dec.out.weight",
            ] {
                let Some(entry) = named.iter().find(|n| n.name == target) else { continue };
                let g_vec =
                    f32s(grads.get(&entry.tensor).unwrap_or_else(|| panic!("missing grad for {target}")));
                let n = g_vec.len();
                assert_finite_diff_param(
                    &entry.tensor,
                    &g_vec,
                    &[0, n / 2, n - 1],
                    eps,
                    2e-3,
                    &format!("{upsample:?} d={downsample} {target}"),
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

    // 1. CPU vs GPU parity for Nearest and PixelShuffle across F32 & F16 with non-unit latent_scale.
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        let vcfg = tiny_vae_cfg(8, 8).with_upsample(upsample).with_latent_scale(0.7);
        let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(55)).unwrap();
        let rgb_neg1_cpu =
            rand_rgb([2, 3, 64, 64], 0.2, &mut rng).mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
        let (z_cpu, dec_neg1_cpu) = {
            let _ng = no_grad();
            let z = cpu_vae.encode_neg_one(&rgb_neg1_cpu).unwrap();
            let d = cpu_vae.decode_neg_one(&z).unwrap();
            (z, d)
        };

        for &dt in gpu_dtypes(dev) {
            let gpu_vae = prep_gpu(cpu_vae.clone_weights().unwrap(), dev, dt, true);
            let rgb_neg1_g = rgb_neg1_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let _ng = no_grad();
            let z_g = gpu_vae.encode_neg_one(&rgb_neg1_g).unwrap();
            let dec_neg1_g = gpu_vae.decode_neg_one(&z_g).unwrap();
            let tol = if dt == DType::F16 { 1.5e-2 } else { 2e-3 };
            assert_close(&z_g, &z_cpu, tol, tol, "gpu encode_neg_one");
            assert_close(&dec_neg1_g, &dec_neg1_cpu, tol, tol, "gpu decode_neg_one");

            // ForwardPlans::run must record and replay both encode_neg_one (with zero-copy
            // enc_out.weight.narrow(0, 0, c_z)) and decode_neg_one cleanly.
            let plans = ForwardPlans::new();
            let visit = |f: &mut dyn FnMut(&Tensor)| {
                gpu_vae.named_tensors().iter().for_each(|nt| f(&nt.tensor));
            };
            let run3 = |key: u64, inp: &Tensor, op: fn(&WorldVae, &Tensor) -> Result<Tensor>| {
                let mut last = None;
                for _ in 0..3 {
                    last = plans
                        .run(&[key, dt as u64], inp, &visit, |x| {
                            Ok::<_, folo_world::WorldError>(vec![op(&gpu_vae, x)?])
                        })
                        .unwrap()
                        .pop();
                }
                last.unwrap()
            };
            let z_plan = run3(0, &rgb_neg1_g, WorldVae::encode_neg_one);
            let dec_plan = run3(1, &z_g, WorldVae::decode_neg_one);
            assert!(plans.replays() >= 2, "expected ForwardPlans replay, refusal={:?}", plans.refusal());
            assert_close(&z_plan, &z_g, 1e-5, 1e-5, "plan encode_neg_one parity");
            assert_close(&dec_plan, &dec_neg1_g, 1e-5, 1e-5, "plan decode_neg_one parity");
        }
    }

    // 2. Dispatch trace at full 256x256 WorldVae d8c8 verifying HALO_UP2X, HALO_RES, HALO_OUT3_TANH,
    //    registry coverage, NaN propagation, and fewer dispatches for decode_neg_one vs decode.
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
            let (_, _) = (vae.decode_neg_one(&z).unwrap(), vae.decode(&z).unwrap());
            let trace = |op: fn(&WorldVae, &Tensor) -> Result<Tensor>| {
                pctx.trace_begin();
                let y = op(&vae, &z).unwrap();
                (y, pctx.trace_end().into_iter().map(|o| o.name).collect::<Vec<_>>())
            };
            let ((y_neg1, names_neg1), (_, names_01)) =
                (trace(WorldVae::decode_neg_one), trace(WorldVae::decode));

            assert!(y_neg1.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
            assert!(
                names_neg1.len() + 2 <= names_01.len(),
                "{upsample:?}: {} vs {}",
                names_neg1.len(),
                names_01.len()
            );
            assert!(
                names_neg1.contains(&"conv_halo_out3_tanh") && names_neg1.contains(&"conv_halo_res"),
                "{names_neg1:?}"
            );
            match upsample {
                VaeUpsample::Nearest => assert!(
                    names_neg1.contains(&"conv_halo_up2x") && !names_neg1.contains(&"conv2d_up2x_pack"),
                    "Nearest: {names_neg1:?}"
                ),
                VaeUpsample::PixelShuffle => {
                    assert!(names_neg1.contains(&"conv_halo"), "PixelShuffle: {names_neg1:?}")
                }
            }

            // NaN propagation check through conv_halo_out3_tanh.
            let mut z_nan = vec![0.0f32; 8 * 32 * 32];
            z_nan[0] = f32::NAN;
            let z_nan_t = Tensor::from_vec(z_nan, [1, 8, 32, 32]).unwrap().to_device(pdev).unwrap();
            assert!(
                vae.decode_neg_one(&z_nan_t).unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.is_nan())
            );
        }
        assert!(
            pctx.kernels_without_registry().is_empty(),
            "unregistered: {:?}",
            pctx.kernels_without_registry()
        );
    }
}
