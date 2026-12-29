//! Parity, finite-difference gradient, GPU dispatch-trace, and `ForwardPlans` tests for the
//! accelerated [`WorldVae`] / [`SpatialCodec`] inference path (`encode_neg_one`, `decode_neg_one`,
//! commuted `VaeUpBlock` + `conv_halo_up2x`, fused residual `conv_halo_res`, and `conv_halo_out3_tanh`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{PIXEL_IDENTITY_CODEC, Result, SpatialCodec, WorldVae, WorldVaeConfig};

use super::common::{assert_close, f32s, gpu, private_gpu_ctx, tiny_vae_cfg};
use super::rand_rgb;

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

            let loss = vae.decode_neg_one_unscaled(&z).unwrap().mul(&weights).unwrap().sum_all().unwrap();
            let grads = loss.backward().unwrap();

            // Check input latent gradient via central finite differences.
            let dz = f32s(grads.get(&z).expect("latent grad"));
            let z_orig = f32s(&z);
            let eps = 2e-3f32;
            for i in 0..z_orig.len() {
                let mut zp = z_orig.clone();
                let mut zm = z_orig.clone();
                zp[i] += eps;
                zm[i] -= eps;
                let lp = {
                    let _ng = no_grad();
                    let t = Tensor::from_vec(zp, [1, 2, z_side, z_side]).unwrap();
                    vae.decode_neg_one_unscaled(&t)
                        .unwrap()
                        .mul(&weights)
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .item::<f32>()
                        .unwrap()
                };
                let lm = {
                    let _ng = no_grad();
                    let t = Tensor::from_vec(zm, [1, 2, z_side, z_side]).unwrap();
                    vae.decode_neg_one_unscaled(&t)
                        .unwrap()
                        .mul(&weights)
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .item::<f32>()
                        .unwrap()
                };
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (dz[i] - fd).abs() <= 2e-3 * (1.0 + fd.abs()),
                    "{upsample:?} d={downsample} z[{i}]: analytic {} vs fd {fd}",
                    dz[i]
                );
            }

            // Check representative decoder parameter gradients (norm1, skip, conv1, conv2, dec_out).
            let target_names = [
                "dec.up.0.res.norm1.weight",
                "dec.up.0.res.conv1.weight",
                "dec.up.0.res.conv2.weight",
                "dec.up.1.res.skip.weight",
                "dec.out.weight",
            ];
            for target in target_names {
                let Some(entry) = named.iter().find(|n| n.name == target) else {
                    continue;
                };
                let g_vec =
                    f32s(grads.get(&entry.tensor).unwrap_or_else(|| panic!("missing grad for {target}")));
                let orig = f32s(&entry.tensor);
                for &idx in &[0usize, orig.len() / 2, orig.len() - 1] {
                    let eval_at = |delta: f32| {
                        let mut v = orig.clone();
                        v[idx] += delta;
                        let _ng = no_grad();
                        entry.tensor.copy_from(&Tensor::from_vec(v, entry.tensor.dims()).unwrap()).unwrap();
                        let out = vae
                            .decode_neg_one_unscaled(&z.detach())
                            .unwrap()
                            .mul(&weights)
                            .unwrap()
                            .sum_all()
                            .unwrap()
                            .item::<f32>()
                            .unwrap();
                        entry
                            .tensor
                            .copy_from(&Tensor::from_vec(orig.clone(), entry.tensor.dims()).unwrap())
                            .unwrap();
                        out
                    };
                    let fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps);
                    assert!(
                        (g_vec[idx] - fd).abs() <= 2e-3 * (1.0 + fd.abs()),
                        "{upsample:?} d={downsample} {target}[{idx}]: analytic {} vs fd {fd}",
                        g_vec[idx]
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_world_vae_halo_up2x_out3_parity_dispatch_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    let f16_ok = ctx.caps().shader_f16;
    let dtypes: &[DType] = if f16_ok { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = Rng::seed(4104);

    // 1. CPU vs GPU parity for Nearest and PixelShuffle across F32 & F16 with non-unit latent_scale.
    for upsample in [VaeUpsample::Nearest, VaeUpsample::PixelShuffle] {
        let vcfg = tiny_vae_cfg(8, 8).with_upsample(upsample).with_latent_scale(0.7);
        let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(55)).unwrap();
        let rgb01_cpu = rand_rgb([2, 3, 64, 64], 0.2, &mut rng);
        let rgb_neg1_cpu = rgb01_cpu.mul_scalar(2.0).unwrap().sub_scalar(1.0).unwrap();
        let z_cpu = {
            let _ng = no_grad();
            cpu_vae.encode_neg_one(&rgb_neg1_cpu).unwrap()
        };
        let dec_neg1_cpu = {
            let _ng = no_grad();
            cpu_vae.decode_neg_one(&z_cpu).unwrap()
        };

        for &dt in dtypes {
            let mut gpu_vae = cpu_vae.clone_weights().unwrap();
            if dt != DType::F32 {
                gpu_vae.to_dtype(dt).unwrap();
            }
            gpu_vae.to_device(dev).unwrap();
            gpu_vae.eval();

            let rgb_neg1_g = rgb_neg1_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let z_g = {
                let _ng = no_grad();
                gpu_vae.encode_neg_one(&rgb_neg1_g).unwrap()
            };
            let dec_neg1_g = {
                let _ng = no_grad();
                gpu_vae.decode_neg_one(&z_g).unwrap()
            };
            let tol = if dt == DType::F16 { 1.5e-2 } else { 2e-3 };
            assert_close(&z_g, &z_cpu, tol, tol, "gpu encode_neg_one");
            assert_close(&dec_neg1_g, &dec_neg1_cpu, tol, tol, "gpu decode_neg_one");

            // ForwardPlans::run must record and replay both encode_neg_one (with zero-copy
            // enc_out.weight.narrow(0, 0, c_z)) and decode_neg_one cleanly.
            let plans = ForwardPlans::new();
            let visit = |f: &mut dyn FnMut(&Tensor)| {
                gpu_vae.named_tensors().iter().for_each(|nt| f(&nt.tensor));
            };
            let _ng = no_grad();
            let run_enc = || {
                plans
                    .run(&[0, dt as u64], &rgb_neg1_g, &visit, |x| {
                        Ok::<_, folo_world::WorldError>(vec![gpu_vae.encode_neg_one(x)?])
                    })
                    .unwrap()
                    .pop()
                    .unwrap()
            };
            let run_dec = || {
                plans
                    .run(&[1, dt as u64], &z_g, &visit, |x| {
                        Ok::<_, folo_world::WorldError>(vec![gpu_vae.decode_neg_one(x)?])
                    })
                    .unwrap()
                    .pop()
                    .unwrap()
            };
            for _ in 0..2 {
                let _ = run_enc();
            }
            let z_plan = run_enc();
            for _ in 0..2 {
                let _ = run_dec();
            }
            let dec_plan = run_dec();
            assert!(
                plans.replays() >= 2,
                "expected ForwardPlans replay for encode/decode, refusal={:?}",
                plans.refusal()
            );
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
            let vcfg = WorldVaeConfig::new(8, 8).with_upsample(upsample);
            let mut vae = WorldVae::new(vcfg, &mut Rng::seed(89)).unwrap();
            vae.to_device(pdev).unwrap();
            vae.eval();

            let z = Tensor::randn([1, 8, 32, 32], 0.0, 0.4, &mut rng).to_device(pdev).unwrap();
            let _ng = no_grad();
            // Warm up pipelines before tracing.
            let _ = vae.decode_neg_one(&z).unwrap();
            let _ = vae.decode(&z).unwrap();

            pctx.trace_begin();
            let y_neg1 = vae.decode_neg_one(&z).unwrap();
            let names_neg1: Vec<&str> = pctx.trace_end().into_iter().map(|o| o.name).collect();
            pctx.trace_begin();
            let _y_01 = vae.decode(&z).unwrap();
            let names_01: Vec<&str> = pctx.trace_end().into_iter().map(|o| o.name).collect();

            assert!(y_neg1.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
            assert!(
                names_neg1.len() + 2 <= names_01.len(),
                "{upsample:?}: decode_neg_one ({}) should skip the 2 rescale dispatches of decode ({})",
                names_neg1.len(),
                names_01.len()
            );
            assert!(
                names_neg1.contains(&"conv_halo_out3_tanh"),
                "{upsample:?}: expected conv_halo_out3_tanh in {names_neg1:?}"
            );
            assert!(
                names_neg1.contains(&"conv_halo_res"),
                "{upsample:?}: expected conv_halo_res in {names_neg1:?}"
            );
            match upsample {
                VaeUpsample::Nearest => {
                    assert!(
                        names_neg1.contains(&"conv_halo_up2x"),
                        "Nearest: expected conv_halo_up2x in {names_neg1:?}"
                    );
                    assert!(
                        !names_neg1.contains(&"conv2d_up2x_pack"),
                        "Nearest 256x256 should not fall back to conv2d_up2x_pack: {names_neg1:?}"
                    );
                }
                VaeUpsample::PixelShuffle => {
                    assert!(
                        names_neg1.contains(&"conv_halo"),
                        "PixelShuffle: expected conv_halo in {names_neg1:?}"
                    );
                }
            }

            // NaN propagation check through conv_halo_out3_tanh.
            let mut z_nan = vec![0.0f32; 8 * 32 * 32];
            z_nan[0] = f32::NAN;
            let z_nan_t = Tensor::from_vec(z_nan, [1, 8, 32, 32]).unwrap().to_device(pdev).unwrap();
            let y_nan = vae.decode_neg_one(&z_nan_t).unwrap().to_vec::<f32>().unwrap();
            assert!(
                y_nan.iter().any(|v| v.is_nan()),
                "{upsample:?}: NaN must propagate through decode_neg_one"
            );
        }
        assert!(
            pctx.kernels_without_registry().is_empty(),
            "unregistered GPU kernels: {:?}",
            pctx.kernels_without_registry()
        );
    }
}
