//! Tests for SOTA [`WorldVae`] upgrades:
//! - Differentiable patch SSIM and 2nd-order Laplacian sharpness losses + finite-difference gradient checks
//! - [`VaeUpsample::PixelShuffle`] architecture, `.folo` IO, header validation, and GPU `ForwardPlans::run_many`
//! - [`WorldVaeTrainer`] KL linear warmup, EMA, AMP, determinism, and reconstruction quality

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_nn::io::{FileKind, FileMetadata, write_weights_any};
use folo_test_support::TestDir;
use folo_world::vae::VaeUpsample;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec, VaeLoss,
    VaeLossConfig, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
    WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, export_world_vae_f16, inspect_world_vae_meta,
    load_world_vae, load_world_vae_from_bytes, save_world_vae, write_world_vae_to_bytes,
};

use crate::{assert_close, bits, f32s, gpu, state_bits, synth_arena_dataset};

fn finite_diff_check_recon(cfg: &VaeLossConfig, shape: [usize; 4], seed: u64, label: &str) {
    let mut rng = Rng::seed(seed);
    let recon_vals: Vec<f32> = f32s(&Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap());
    let target = Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap();
    let mu = Tensor::zeros([shape[0], 2, 2, 2]);
    let logvar = Tensor::zeros([shape[0], 2, 2, 2]);

    let recon = Tensor::from_vec(recon_vals.clone(), shape).unwrap().requires_grad_();
    let loss = VaeLoss::compute(cfg, &recon, &target, &mu, &logvar).unwrap();
    let grads = loss.total.backward().unwrap();
    let analytic = f32s(grads.get(&recon).expect("analytic recon grad"));

    let eps = 1e-3f32;
    let mut max_err = 0.0f32;
    let mut max_abs_grad = 0.0f32;
    for i in 0..recon_vals.len() {
        let mut plus = recon_vals.clone();
        plus[i] += eps;
        let mut minus = recon_vals.clone();
        minus[i] -= eps;
        let lp = VaeLoss::compute(cfg, &Tensor::from_vec(plus, shape).unwrap(), &target, &mu, &logvar)
            .unwrap()
            .total_value;
        let lm = VaeLoss::compute(cfg, &Tensor::from_vec(minus, shape).unwrap(), &target, &mu, &logvar)
            .unwrap()
            .total_value;
        let num = (lp - lm) / (2.0 * eps);
        let ana = analytic[i];
        max_abs_grad = max_abs_grad.max(ana.abs());
        let err = (ana - num).abs();
        max_err = max_err.max(err);
        let tol = 2e-3 + 2e-2 * num.abs().max(ana.abs());
        assert!(err <= tol, "{label}[{i}]: analytic={ana:.6}, numeric={num:.6}, err={err:.6} > tol={tol:.6}");
    }
    assert!(max_abs_grad > 1e-5, "{label}: expected non-zero gradients, got max={max_abs_grad}");
    assert!(max_err.is_finite());
}

fn reference_flat_ssim_loss_f64(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len() as f64;
    let c1 = 0.01f64 * 0.01f64;
    let c2 = 0.03f64 * 0.03f64;
    let mx: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my: f64 = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let vx: f64 = x.iter().map(|&v| (v as f64 - mx).powi(2)).sum::<f64>() / n;
    let vy: f64 = y.iter().map(|&v| (v as f64 - my).powi(2)).sum::<f64>() / n;
    let cxy: f64 = x.iter().zip(y).map(|(&a, &b)| (a as f64 - mx) * (b as f64 - my)).sum::<f64>() / n;
    let ssim = ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
    1.0 - ssim
}

fn check_ssim_flat_and_nan_on_device(dev: Device, label: &str) {
    let ssim_only = VaeLossConfig {
        l1_weight: 0.0,
        mse_weight: 0.0,
        grad_weight: 0.0,
        ssim_weight: 1.0,
        laplacian_weight: 0.0,
        kl_weight: 0.0,
        charbonnier_eps: 1e-3,
    };
    let mu = Tensor::zeros([1, 2, 2, 2]).to_device(dev).unwrap();
    let logvar = Tensor::zeros([1, 2, 2, 2]).to_device(dev).unwrap();

    // 1. Identical constant 5x5 patches at 240/255: exact zero loss and exact zero gradient.
    let v240 = 240.0f32 / 255.0;
    let r240 = Tensor::full([1, 3, 5, 5], v240).to_device(dev).unwrap().requires_grad_();
    let t240 = Tensor::full([1, 3, 5, 5], v240).to_device(dev).unwrap();
    let l240 = VaeLoss::compute(&ssim_only, &r240, &t240, &mu, &logvar).unwrap();
    assert_eq!(l240.ssim_loss, 0.0, "{label}: identical 240/255 should have exact 0 SSIM loss");
    let g240 = f32s(l240.total.backward().unwrap().get(&r240).unwrap());
    let max_g240 = g240.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert_eq!(max_g240, 0.0, "{label}: identical 240/255 should have exact 0 grad");

    // 2. Mismatched flat 5x5 patches at 219/255 vs 220/255: accurate value (~1.0368e-5) and non-zero grad.
    let v219 = 219.0f32 / 255.0;
    let v220 = 220.0f32 / 255.0;
    let r219_vals = vec![v219; 75];
    let t220_vals = vec![v220; 75];
    let ref_219 = reference_flat_ssim_loss_f64(&r219_vals[..25], &t220_vals[..25]) as f32;
    let r219 =
        Tensor::from_vec(r219_vals.clone(), [1, 3, 5, 5]).unwrap().to_device(dev).unwrap().requires_grad_();
    let t220 = Tensor::from_vec(t220_vals.clone(), [1, 3, 5, 5]).unwrap().to_device(dev).unwrap();
    let l219 = VaeLoss::compute(&ssim_only, &r219, &t220, &mu, &logvar).unwrap();
    assert!(
        (l219.ssim_loss - ref_219).abs() < 2e-7,
        "{label}: flat 219/255 vs 220/255 ssim_loss={} != ref={ref_219}",
        l219.ssim_loss
    );
    let g219 = f32s(l219.total.backward().unwrap().get(&r219).unwrap());
    let eps = 5e-4f32;
    let mut plus = r219_vals.clone();
    plus[0] += eps;
    let mut minus = r219_vals;
    minus[0] -= eps;
    let lp = VaeLoss::compute(
        &ssim_only,
        &Tensor::from_vec(plus, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap(),
        &t220,
        &mu,
        &logvar,
    )
    .unwrap()
    .ssim_loss;
    let lm = VaeLoss::compute(
        &ssim_only,
        &Tensor::from_vec(minus, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap(),
        &t220,
        &mu,
        &logvar,
    )
    .unwrap()
    .ssim_loss;
    let num_g0 = (lp - lm) / (2.0 * eps);
    assert!(g219[0].abs() > 1e-5, "{label}: flat 219/255 grad should be non-zero, got {}", g219[0]);
    assert!(
        (g219[0] - num_g0).abs() < 2e-5,
        "{label}: flat 219/255 analytic grad {} != numeric {num_g0}",
        g219[0]
    );

    // 3. Nearly-flat 5x5 patch (219/255 + small pattern vs 220/255): value and grad match reference.
    let mut near_vals = vec![v219; 75];
    for (idx, v) in near_vals.iter_mut().enumerate() {
        *v += if idx % 2 == 0 { 1.5e-3 } else { -1.5e-3 };
    }
    let ref_near = reference_flat_ssim_loss_f64(&near_vals[..25], &t220_vals[..25]) as f32;
    let r_near =
        Tensor::from_vec(near_vals.clone(), [1, 3, 5, 5]).unwrap().to_device(dev).unwrap().requires_grad_();
    let l_near = VaeLoss::compute(&ssim_only, &r_near, &t220, &mu, &logvar).unwrap();
    assert!(
        (l_near.ssim_loss - ref_near).abs() < 1e-5,
        "{label}: nearly-flat ssim_loss={} != ref={ref_near}",
        l_near.ssim_loss
    );
    let g_near = f32s(l_near.total.backward().unwrap().get(&r_near).unwrap());
    let mut p_near = near_vals.clone();
    p_near[0] += eps;
    let mut m_near = near_vals;
    m_near[0] -= eps;
    let lpn = VaeLoss::compute(
        &ssim_only,
        &Tensor::from_vec(p_near, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap(),
        &t220,
        &mu,
        &logvar,
    )
    .unwrap()
    .ssim_loss;
    let lmn = VaeLoss::compute(
        &ssim_only,
        &Tensor::from_vec(m_near, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap(),
        &t220,
        &mu,
        &logvar,
    )
    .unwrap()
    .ssim_loss;
    let num_near = (lpn - lmn) / (2.0 * eps);
    let tol_near = 2e-5 + 5e-3 * num_near.abs();
    assert!(
        (g_near[0] - num_near).abs() <= tol_near,
        "{label}: nearly-flat analytic grad {} != numeric {num_near} (tol={tol_near})",
        g_near[0]
    );

    // 4. NaN and +Inf in recon propagate NaN to ssim_loss, total_value, and gradients (never clamped to finite 2.0).
    for (bad_name, bad_val) in [("NaN", f32::NAN), ("+Inf", f32::INFINITY)] {
        let mut bad_vals = vec![0.5f32; 75];
        bad_vals[12] = bad_val;
        let bad_r =
            Tensor::from_vec(bad_vals, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap().requires_grad_();
        let bad_l = VaeLoss::compute(&ssim_only, &bad_r, &t220, &mu, &logvar).unwrap();
        assert!(
            bad_l.ssim_loss.is_nan(),
            "{label} ({bad_name}): expected NaN ssim_loss, got {}",
            bad_l.ssim_loss
        );
        assert!(
            bad_l.total_value.is_nan(),
            "{label} ({bad_name}): expected NaN total_value, got {}",
            bad_l.total_value
        );
        let bad_g = f32s(bad_l.total.backward().unwrap().get(&bad_r).unwrap());
        assert!(
            bad_g.iter().any(|v| !v.is_finite()),
            "{label} ({bad_name}): expected non-finite recon grad on corrupted batch"
        );
    }
}

#[test]
fn vae_loss_ssim_laplacian_values_serde_and_finite_diff_gradients() {
    // 1. Default sets SOTA weights; legacy JSON omitting them defaults to 0.0.
    let def = VaeLossConfig::default();
    assert_eq!(def.ssim_weight, 0.25);
    assert_eq!(def.laplacian_weight, 0.25);
    def.validate().unwrap();

    let legacy_json =
        r#"{"l1_weight":1.0,"mse_weight":1.0,"grad_weight":0.5,"kl_weight":1e-5,"charbonnier_eps":1e-3}"#;
    let legacy: VaeLossConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy.ssim_weight, 0.0);
    assert_eq!(legacy.laplacian_weight, 0.0);
    assert_eq!(legacy.grad_weight, 0.5);

    let full_json = serde_json::to_string(&def).unwrap();
    let rt: VaeLossConfig = serde_json::from_str(&full_json).unwrap();
    assert_eq!(rt, def);

    // Validation catches invalid ssim/laplacian weights and accepts single-term configs.
    assert!(VaeLossConfig { ssim_weight: -0.1, ..def.clone() }.validate().is_err());
    assert!(VaeLossConfig { laplacian_weight: f32::NAN, ..def.clone() }.validate().is_err());
    assert!(VaeLossConfig { ssim_weight: f32::INFINITY, ..def.clone() }.validate().is_err());
    let zero_cfg = VaeLossConfig {
        l1_weight: 0.0,
        mse_weight: 0.0,
        grad_weight: 0.0,
        ssim_weight: 0.0,
        laplacian_weight: 0.0,
        kl_weight: 0.0,
        charbonnier_eps: 1e-3,
    };
    assert!(zero_cfg.validate().is_err());
    let ssim_only = VaeLossConfig { ssim_weight: 1.0, ..zero_cfg.clone() };
    let lap_only = VaeLossConfig { laplacian_weight: 1.0, ..zero_cfg.clone() };
    ssim_only.validate().unwrap();
    lap_only.validate().unwrap();

    // 2. Identical textured tensors give exact 0 SSIM & Laplacian loss; perturbed tensors > 0.
    let mut rng = Rng::seed(1001);
    let img = Tensor::randn([2, 3, 8, 8], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
    let mu = Tensor::zeros([2, 4, 2, 2]);
    let logvar = Tensor::zeros([2, 4, 2, 2]);

    let identical = VaeLoss::compute(&def, &img, &img, &mu, &logvar).unwrap();
    assert_eq!(identical.l1, 0.0);
    assert_eq!(identical.mse, 0.0);
    assert_eq!(identical.grad, 0.0);
    assert!(identical.ssim_loss.abs() <= 1e-6, "identical ssim_loss={}", identical.ssim_loss);
    assert_eq!(identical.laplacian, 0.0);
    assert!(identical.total_value.abs() <= 1e-6);

    // Constant identical tensor (non-dyadic 0.3) also stays numerically near 0 and non-negative.
    let const_img = Tensor::full([1, 3, 8, 8], 0.3);
    let const_loss = VaeLoss::compute(&ssim_only, &const_img, &const_img, &mu, &logvar).unwrap();
    assert!(
        const_loss.ssim_loss >= 0.0 && const_loss.ssim_loss < 1e-4,
        "constant identical ssim_loss={}",
        const_loss.ssim_loss
    );

    let perturbed =
        img.add(&Tensor::randn([2, 3, 8, 8], 0.0, 0.15, &mut rng)).unwrap().clamp(0.0, 1.0).unwrap();
    let ploss = VaeLoss::compute(&def, &perturbed, &img, &mu, &logvar).unwrap();
    assert!(ploss.ssim_loss > 0.01 && ploss.ssim_loss < 2.0, "perturbed ssim_loss={}", ploss.ssim_loss);
    assert!(ploss.laplacian > 0.01, "perturbed laplacian={}", ploss.laplacian);
    let expected_total = def.l1_weight * ploss.l1
        + def.mse_weight * ploss.mse
        + def.grad_weight * ploss.grad
        + def.ssim_weight * ploss.ssim_loss
        + def.laplacian_weight * ploss.laplacian
        + def.kl_weight * ploss.kl;
    assert!(
        (ploss.total_value - expected_total).abs() < 1e-5,
        "total_value={} != weighted sum {}",
        ploss.total_value,
        expected_total
    );

    // Anti-correlated images produce bounded finite SSIM loss in (0.5, 2.0].
    let inverted = img.mul_scalar(-1.0).unwrap().add_scalar(1.0).unwrap();
    let inv_loss = VaeLoss::compute(&ssim_only, &inverted, &img, &mu, &logvar).unwrap();
    assert!(
        inv_loss.ssim_loss.is_finite() && inv_loss.ssim_loss > 0.5 && inv_loss.ssim_loss <= 2.0,
        "inverted ssim_loss={}",
        inv_loss.ssim_loss
    );

    // Legacy config skips SSIM and Laplacian completely.
    let leg_loss = VaeLoss::compute(&legacy, &perturbed, &img, &mu, &logvar).unwrap();
    assert_eq!(leg_loss.ssim_loss, 0.0);
    assert_eq!(leg_loss.laplacian, 0.0);

    // Small 2x2 frames skip SSIM/Laplacian gracefully (while L1/MSE still work).
    let tiny = Tensor::randn([1, 3, 2, 2], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
    let tiny2 = Tensor::randn([1, 3, 2, 2], 0.5, 0.1, &mut rng).clamp(0.0, 1.0).unwrap();
    let tiny_loss = VaeLoss::compute(&def, &tiny, &tiny2, &mu, &logvar).unwrap();
    assert_eq!(tiny_loss.ssim_loss, 0.0);
    assert_eq!(tiny_loss.laplacian, 0.0);

    // 3. Central finite-difference gradient verification for SSIM (5x5 and 3x3 windows), Laplacian, and composite.
    finite_diff_check_recon(&ssim_only, [1, 3, 6, 6], 401, "ssim_5x5");
    finite_diff_check_recon(&ssim_only, [1, 3, 4, 4], 402, "ssim_3x3");
    finite_diff_check_recon(&lap_only, [1, 3, 5, 5], 403, "laplacian");
    finite_diff_check_recon(&def, [1, 3, 6, 6], 404, "composite_sota");

    // 4. Flat, nearly-flat, and NaN/Inf SSIM checks on CPU.
    check_ssim_flat_and_nan_on_device(Device::Cpu, "cpu");
}

#[test]
fn vae_pixel_shuffle_shapes_serde_compat_io_and_autograd() {
    let dir = TestDir::new("world-vae-pixelshuffle");
    let mut rng = Rng::seed(2028);

    // 1. Default Nearest omits `upsample` in JSON for 100% v1 `.folo` byte compatibility.
    let nearest_cfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4);
    assert_eq!(nearest_cfg.upsample, VaeUpsample::Nearest);
    let nearest_json = serde_json::to_string(&nearest_cfg).unwrap();
    assert!(!nearest_json.contains("upsample"), "default Nearest must omit upsample: {nearest_json}");
    let nearest_back: WorldVaeConfig = serde_json::from_str(&nearest_json).unwrap();
    assert_eq!(nearest_back, nearest_cfg);

    let ps_cfg = nearest_cfg.clone().with_upsample(VaeUpsample::PixelShuffle);
    assert!(!ps_cfg.same_architecture(&nearest_cfg));
    let ps_json = serde_json::to_string(&ps_cfg).unwrap();
    assert!(ps_json.contains("\"upsample\":\"pixel_shuffle\""), "unexpected json: {ps_json}");
    let ps_back: WorldVaeConfig = serde_json::from_str(&ps_json).unwrap();
    assert_eq!(ps_back, ps_cfg);

    // 2. Forward shapes, autograd flow through up_conv + res, and IO round-trip for downsample=4 and 8.
    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let cfg = WorldVaeConfig::new(c_z, ds)
            .with_base_channels(8)
            .with_groups(4)
            .with_latent_scale(0.5)
            .with_upsample(VaeUpsample::PixelShuffle);
        let vae = WorldVae::new(cfg.clone(), &mut rng).unwrap();
        let meta = WorldVaeMeta::from_model(&vae).unwrap();

        let param_names: Vec<String> = vae.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert!(
            param_names.iter().any(|n| n == "dec.up.0.up_conv.weight"),
            "PixelShuffle decoder must expose up_conv parameters: {param_names:?}"
        );
        assert!(
            !param_names.iter().any(|n| n.starts_with("dec.up.") && n.ends_with(".res.skip.weight")),
            "PixelShuffle decoder res blocks keep out_ch == out_ch (no skip conv)"
        );

        let rgb = Tensor::randn([2, 3, 32, 32], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
        let (mu, logvar) = vae.encode_dist(&rgb).unwrap();
        assert_eq!(mu.dims(), &[2, c_z, 32 / ds, 32 / ds]);
        let z = vae.reparameterize(&mu, &logvar, &mut rng).unwrap();
        let recon = vae.decode_unscaled(&z).unwrap();
        assert_eq!(recon.dims(), &[2, 3, 32, 32]);
        for &v in &f32s(&recon) {
            assert!((0.0..=1.0).contains(&v), "PixelShuffle decoded pixel out of [0, 1]: {v}");
        }

        let loss = VaeLoss::compute(&VaeLossConfig::default(), &recon, &rgb, &mu, &logvar).unwrap();
        let grads = loss.total.backward().unwrap();
        for (name, p) in vae.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for `{name}`"));
            let vals = f32s(g);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in `{name}`");
            let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_abs > 0.0, "zero grad in `{name}`");
        }

        // Bytes round-trip (`wasm32`-clean), disk round-trip, and F16 export round-trip.
        let raw_bytes =
            write_world_vae_to_bytes(&vae, &meta, Some(serde_json::json!({"psnr": 35.0}))).unwrap();
        let (from_bytes, from_bytes_meta) = load_world_vae_from_bytes(raw_bytes).unwrap();
        assert_eq!(from_bytes_meta, meta);
        assert_eq!(state_bits(&from_bytes), state_bits(&vae));

        let disk_path = dir.join(format!("vae-ps-d{ds}.folo"));
        save_world_vae(&disk_path, &vae, &meta, None).unwrap();
        assert_eq!(inspect_world_vae_meta(&disk_path).unwrap(), meta);
        let (from_disk, _) = load_world_vae(&disk_path).unwrap();
        assert_eq!(state_bits(&from_disk), state_bits(&vae));

        let f16_path = dir.join(format!("vae-ps-d{ds}-f16.folo"));
        export_world_vae_f16(&f16_path, &vae, &meta, None).unwrap();
        let (from_f16, f16_meta) = load_world_vae(&f16_path).unwrap();
        assert_eq!(f16_meta, meta);

        let _g = no_grad();
        let y_src = vae.decode(&vae.encode(&rgb).unwrap()).unwrap();
        let y_disk = from_disk.decode(&from_disk.encode(&rgb).unwrap()).unwrap();
        let y_f16 = from_f16.decode(&from_f16.encode(&rgb).unwrap()).unwrap();
        assert_eq!(bits(&y_disk), bits(&y_src));
        assert_close(&y_f16, &y_src, 1.5e-2, 1.5e-2, "PixelShuffle F16 parity");
    }

    // 3. Mismatched meta upsample mode is rejected on both write AND read-side header validation.
    let ps_vae = WorldVae::new(ps_cfg.clone(), &mut rng).unwrap();
    let nearest_vae = WorldVae::new(nearest_cfg.clone(), &mut rng).unwrap();
    let ps_meta = WorldVaeMeta::new(ps_cfg.clone()).unwrap();
    let nearest_meta = WorldVaeMeta::new(nearest_cfg).unwrap();
    assert!(write_world_vae_to_bytes(&ps_vae, &nearest_meta, None).is_err());

    // Bypass write_world_vae_to_bytes guard to exercise read-side `validate_vae_header_shapes`:
    // (a) Nearest tensors labeled as PixelShuffle -> missing `dec.up.0.up_conv.weight`.
    let mut bad_nearest_as_ps = Vec::new();
    let fm_ps = FileMetadata::from(ps_meta.to_custom_metadata(FileKind::Weights, None).unwrap());
    write_weights_any(&mut bad_nearest_as_ps, &fm_ps, &nearest_vae).unwrap();
    let err_a = load_world_vae_from_bytes(bad_nearest_as_ps).err().expect("must reject").to_string();
    assert!(err_a.contains("up_conv.weight"), "expected missing up_conv.weight error, got: {err_a}");

    // (b) PixelShuffle tensors labeled as Nearest -> shape mismatch on decoder residual blocks.
    let mut bad_ps_as_nearest = Vec::new();
    let fm_nearest = FileMetadata::from(nearest_meta.to_custom_metadata(FileKind::Weights, None).unwrap());
    write_weights_any(&mut bad_ps_as_nearest, &fm_nearest, &ps_vae).unwrap();
    let err_b = load_world_vae_from_bytes(bad_ps_as_nearest).err().expect("must reject").to_string();
    assert!(
        err_b.contains("dec.up.") || err_b.contains("shape"),
        "expected decoder header shape/key error, got: {err_b}"
    );

    // (c) PixelShuffle tensors with wrong `up_conv.weight` shape (different base_channels) vs meta.
    let wider_ps_vae = WorldVae::new(
        WorldVaeConfig::new(8, 8)
            .with_base_channels(16)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        &mut rng,
    )
    .unwrap();
    let mut bad_ps_shape = Vec::new();
    write_weights_any(&mut bad_ps_shape, &fm_ps, &wider_ps_vae).unwrap();
    let err_c = load_world_vae_from_bytes(bad_ps_shape).err().expect("must reject").to_string();
    assert!(err_c.contains("shape"), "expected header shape mismatch error, got: {err_c}");
}

#[test]
fn vae_trainer_kl_warmup_builders_determinism_and_sota_convergence() {
    // 1. Config defaults, builders, serde backward compat, and KL linear warmup math.
    let def = WorldVaeTrainConfig::default();
    assert_eq!(def.kl_warmup_epochs, 2);
    assert!(def.use_ema);
    assert!(!def.amp);

    let built = def.clone().with_amp(true).with_ema(false).with_kl_warmup_epochs(4);
    assert!(built.amp);
    assert!(!built.use_ema);
    assert_eq!(built.kl_warmup_epochs, 4);

    // Legacy trainer configs omitting `loss` OR providing `"loss": {}` both preserve pre-SOTA weights (0.0).
    let legacy_omit: WorldVaeTrainConfig = serde_json::from_str(r#"{"epochs": 2}"#).unwrap();
    assert_eq!(legacy_omit.epochs, 2);
    assert_eq!(legacy_omit.loss.ssim_weight, 0.0);
    assert_eq!(legacy_omit.loss.laplacian_weight, 0.0);
    assert_eq!(legacy_omit.kl_warmup_epochs, 0);

    let legacy_empty_loss: WorldVaeTrainConfig =
        serde_json::from_str(r#"{"epochs": 2, "loss": {}}"#).unwrap();
    assert_eq!(legacy_empty_loss.loss.ssim_weight, 0.0);
    assert_eq!(legacy_empty_loss.loss.laplacian_weight, 0.0);
    assert_eq!(legacy_empty_loss.kl_warmup_epochs, 0);

    let full_train_json = serde_json::to_string(&def).unwrap();
    let full_train_rt: WorldVaeTrainConfig = serde_json::from_str(&full_train_json).unwrap();
    assert_eq!(full_train_rt.loss.ssim_weight, 0.25);
    assert_eq!(full_train_rt.loss.laplacian_weight, 0.25);
    assert_eq!(full_train_rt.kl_warmup_epochs, 2);

    // Linear KL schedule: epochs=10, kl_warmup_epochs=4 -> 0.25, 0.5, 0.75, 1.0, 1.0.
    let mut sched_cfg = WorldVaeTrainConfig { epochs: 10, kl_warmup_epochs: 4, ..def.clone() };
    sched_cfg.loss.kl_weight = 1e-4;
    assert!((sched_cfg.effective_kl_weight(0) - 0.25e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(1) - 0.50e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(2) - 0.75e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(3) - 1.00e-4).abs() < 1e-9);
    assert!((sched_cfg.effective_kl_weight(9) - 1.00e-4).abs() < 1e-9);

    // Clamped to epochs when kl_warmup_epochs > epochs.
    let mut clamped_cfg = WorldVaeTrainConfig { epochs: 2, kl_warmup_epochs: 10, ..sched_cfg.clone() };
    clamped_cfg.loss.kl_weight = 1e-4;
    assert!((clamped_cfg.effective_kl_weight(0) - 0.5e-4).abs() < 1e-9);
    assert!((clamped_cfg.effective_kl_weight(1) - 1.0e-4).abs() < 1e-9);

    // Disabled when kl_warmup_epochs == 0.
    let disabled_cfg = WorldVaeTrainConfig { kl_warmup_epochs: 0, ..sched_cfg };
    assert_eq!(disabled_cfg.effective_kl_weight(0), 1e-4);

    // 2. Deterministic CPU training with PixelShuffle + SOTA losses (SSIM + Laplacian) + EMA + KL warmup.
    let train_ds = synth_arena_dataset(3, 5, [32, 32], 701);
    let val_ds = synth_arena_dataset(1, 3, [32, 32], 702);
    let sota_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4)
            .with_base_channels(8)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        loss: VaeLossConfig::default(),
        image_size: [32, 32],
        epochs: 6,
        batch_size: 6,
        lr0: 5e-3,
        lrf: 0.1,
        weight_decay: 0.0,
        warmup_iters: 2,
        kl_warmup_epochs: 3,
        use_ema: true,
        amp: false,
        seed: 77,
        device: Device::Cpu,
        eval_every: 3,
        eval_max_batches: 4,
        ..WorldVaeTrainConfig::default()
    };

    let mut tr_a = WorldVaeTrainer::new(sota_cfg.clone(), train_ds.clone(), Some(val_ds.clone())).unwrap();
    let sum_a = tr_a.train().unwrap();
    let best_a = tr_a.into_best_model();

    let mut tr_b = WorldVaeTrainer::new(sota_cfg, train_ds, Some(val_ds)).unwrap();
    let sum_b = tr_b.train().unwrap();
    let best_b = tr_b.into_best_model();

    // Bit-exact CPU determinism across runs.
    assert_eq!(sum_a.final_train_loss.to_bits(), sum_b.final_train_loss.to_bits());
    assert_eq!(sum_a.latent_scale.to_bits(), sum_b.latent_scale.to_bits());
    assert_eq!(state_bits(&best_a), state_bits(&best_b));
    assert_eq!(best_a.config().upsample, VaeUpsample::PixelShuffle);
    assert_eq!(best_a.config().latent_scale.to_bits(), sum_a.latent_scale.to_bits());

    // Strong convergence on sharp synthetic frames.
    assert!(
        sum_a.final_train_loss < sum_a.initial_train_loss * 0.75,
        "expected SOTA PixelShuffle loss drop: {:.4} -> {:.4}",
        sum_a.initial_train_loss,
        sum_a.final_train_loss
    );
    assert!(
        sum_a.final_train_psnr > sum_a.initial_train_psnr + 2.5,
        "expected SOTA PixelShuffle PSNR gain: {:.2} -> {:.2} dB",
        sum_a.initial_train_psnr,
        sum_a.final_train_psnr
    );
    // 3. Verify KL warmup actively anneals epoch-1 KL loss during training and EMA shadow tracks live weights.
    let tiny_ds = synth_arena_dataset(1, 2, [32, 32], 703);
    let mut kl_base = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4)
            .with_base_channels(8)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        image_size: [32, 32],
        epochs: 2,
        batch_size: 3,
        lr0: 2e-3,
        kl_warmup_epochs: 0,
        use_ema: true,
        amp: true,
        calibrate_latent_scale: false,
        seed: 78,
        device: Device::Cpu,
        eval_every: 0,
        ..WorldVaeTrainConfig::default()
    };
    kl_base.loss.kl_weight = 0.2;
    let mut tr_no_warmup = WorldVaeTrainer::new(kl_base.clone(), tiny_ds.clone(), None).unwrap();
    let sum_no_warmup = tr_no_warmup.train().unwrap();
    assert_ne!(
        state_bits(tr_no_warmup.model()),
        state_bits(tr_no_warmup.ema_model().expect("EMA enabled")),
        "PC-PEMA shadow weights should differ from live weights after optimizer steps"
    );

    let mut tr_warmup =
        WorldVaeTrainer::new(kl_base.with_kl_warmup_epochs(2), tiny_ds.clone(), None).unwrap();
    let sum_warmup = tr_warmup.train().unwrap();
    assert!(
        sum_warmup.initial_train_loss < sum_no_warmup.initial_train_loss,
        "KL warmup (0.5x on epoch 1) should reduce epoch-1 total loss: warmup={} vs full={}",
        sum_warmup.initial_train_loss,
        sum_no_warmup.initial_train_loss
    );

    // 4. No-validation fallback checkpoint selection ranks epochs under fixed target kl_weight
    //    so KL warmup ramping up reported train_loss does not falsely freeze vae_best.folo at epoch 1.
    let dir = TestDir::new("world-vae-kl-warmup-best");
    let mut rank_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 3,
        batch_size: 3,
        lr0: 4e-3,
        kl_warmup_epochs: 2,
        use_ema: false,
        amp: false,
        calibrate_latent_scale: false,
        seed: 79,
        device: Device::Cpu,
        eval_every: 0,
        save_dir: Some(dir.path().to_path_buf()),
        ..WorldVaeTrainConfig::default()
    };
    rank_cfg.loss.kl_weight = 1.0;
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_cb = events.clone();
    let mut tr_rank = WorldVaeTrainer::new(rank_cfg, tiny_ds, None)
        .unwrap()
        .with_event_callback(move |ev| events_cb.lock().unwrap().push(ev));
    let sum_rank = tr_rank.train().unwrap();
    let evs = events.lock().unwrap();
    assert_eq!(evs.len(), 3);
    let e1_loss = evs[0].train_loss.unwrap();
    let e2_loss = evs[1].train_loss.unwrap();
    assert!(
        e2_loss > e1_loss,
        "test precondition: annealed epoch-2 loss ({e2_loss}) should exceed epoch-1 ({e1_loss}) due to 2x KL ramp"
    );
    assert_eq!(
        sum_rank.best_epoch,
        Some(3),
        "fixed-KL fallback ranking should pick the improved epoch 3 over under-regularised epoch 1 (events={evs:?})"
    );
    let (best_m, _) = load_world_vae(dir.join("weights/vae_best.folo")).unwrap();
    let (last_m, _) = load_world_vae(dir.join("weights/vae_last.folo")).unwrap();
    assert_eq!(
        state_bits(&best_m),
        state_bits(&last_m),
        "vae_best.folo must contain epoch 3 weights matching vae_last.folo"
    );
}

#[test]
fn gpu_pixel_shuffle_vae_parity_amp_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(3031);

    // 1. PixelShuffle WorldVae + full SOTA VaeLoss (SSIM + Laplacian) forward & backward GPU-vs-CPU parity.
    let vcfg = WorldVaeConfig::new(8, 8)
        .with_base_channels(8)
        .with_groups(4)
        .with_upsample(VaeUpsample::PixelShuffle);
    let cpu_vae = WorldVae::new(vcfg.clone(), &mut Rng::seed(61)).unwrap();
    let mut gpu_vae = WorldVae::new(vcfg, &mut Rng::seed(61)).unwrap();
    gpu_vae.to_device(dev).unwrap();

    let rgb_cpu = Tensor::randn([2, 3, 64, 64], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let rgb_gpu = rgb_cpu.to_device(dev).unwrap();

    let (mu_c, lv_c) = cpu_vae.encode_dist(&rgb_cpu).unwrap();
    let (mu_g, lv_g) = gpu_vae.encode_dist(&rgb_gpu).unwrap();
    let rec_c = cpu_vae.decode_unscaled(&mu_c).unwrap();
    let rec_g = gpu_vae.decode_unscaled(&mu_g).unwrap();
    assert_close(&rec_g, &rec_c, 3e-3, 3e-3, "gpu pixel_shuffle decode");

    let lcfg = VaeLossConfig::default();
    let lc = VaeLoss::compute(&lcfg, &rec_c, &rgb_cpu, &mu_c, &lv_c).unwrap();
    let lg = VaeLoss::compute(&lcfg, &rec_g, &rgb_gpu, &mu_g, &lv_g).unwrap();
    assert!(
        (lg.ssim_loss - lc.ssim_loss).abs() < 3e-3,
        "ssim parity: gpu={} cpu={}",
        lg.ssim_loss,
        lc.ssim_loss
    );
    assert!(
        (lg.laplacian - lc.laplacian).abs() < 3e-3,
        "lap parity: gpu={} cpu={}",
        lg.laplacian,
        lc.laplacian
    );
    assert!(
        (lg.total_value - lc.total_value).abs() < 5e-3,
        "total parity: gpu={} cpu={}",
        lg.total_value,
        lc.total_value
    );

    let gc = lc.total.backward().unwrap();
    let gg = lg.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_vae.named_parameters().into_iter().zip(gpu_vae.named_parameters()) {
        assert_close(
            gg.get(&pg).unwrap(),
            gc.get(&pc).unwrap(),
            1.5e-2,
            1.5e-2,
            &format!("gpu pixel_shuffle grad {name}"),
        );
    }

    // 1b. Flat, nearly-flat, and NaN/Inf SSIM checks on GPU.
    check_ssim_flat_and_nan_on_device(dev, "gpu");

    // 2. PixelShuffle WorldVae inside LatentFlowWorldModel + RolloutEngine ForwardPlans::run_many (F32 & F16).
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    let dtypes: &[DType] = if f16_ok { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let vae_ps = WorldVae::new(
            WorldVaeConfig::new(8, 8)
                .with_base_channels(8)
                .with_groups(4)
                .with_upsample(VaeUpsample::PixelShuffle),
            &mut Rng::seed(71),
        )
        .unwrap();
        let flow = FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [64, 64],
                2,
                WorldActionConfig::Discrete { num_actions: 5 },
            )
            .with_latent_channels(8),
            &mut Rng::seed(72),
        )
        .unwrap();
        let mut planned = LatentFlowWorldModel::new(flow, vae_ps).unwrap();
        let mut eager = LatentFlowWorldModel::new(
            FlowWorldModel::new(planned.config().clone(), &mut Rng::seed(72)).unwrap(),
            planned.vae().clone_weights().unwrap(),
        )
        .unwrap();
        if dt != DType::F32 {
            planned.to_dtype(dt).unwrap();
            eager.to_dtype(dt).unwrap();
        }
        planned.to_device(dev).unwrap();
        eager.to_device(dev).unwrap();
        planned.eval();
        eager.eval();

        let scfg = SampleConfig::new(OdeSolver::Euler, 1);
        let mut eng_p = RolloutEngine::new(planned, scfg, 777).unwrap();
        let mut eng_e = RolloutEngine::new(eager, scfg, 777).unwrap();
        eng_e.set_plans_enabled(false);

        let init_ctx = Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng);
        eng_p.reset_tensor(init_ctx.clone(), Some(777)).unwrap();
        eng_e.reset_tensor(init_ctx, Some(777)).unwrap();

        let tol = if dt == DType::F16 { 1.5e-2 } else { 1e-4 };
        for i in 0..4 {
            let act = Action::Discrete((i % 5) as u32);
            let op = eng_p.step(&act).unwrap();
            let oe = eng_e.step(&act).unwrap();
            assert_eq!(op.frame.dims(), &[1, 3, 64, 64]);
            assert_close(&op.frame, &oe.frame, tol, tol, "PixelShuffle planned vs eager");
        }
        assert!(
            eng_p.plan_replays() >= 2,
            "expected ForwardPlans replays >= 2 for PixelShuffle ({dt}; replays={}, refusal={:?})",
            eng_p.plan_replays(),
            eng_p.plan_refusal()
        );
    }

    // 3. GPU AMP WorldVaeTrainer with PixelShuffle + SOTA loss + EMA + KL warmup.
    if f16_ok {
        let ds = synth_arena_dataset(1, 4, [32, 32], 808);
        let cfg = WorldVaeTrainConfig {
            vae: WorldVaeConfig::new(4, 4)
                .with_base_channels(8)
                .with_groups(4)
                .with_upsample(VaeUpsample::PixelShuffle),
            image_size: [32, 32],
            epochs: 2,
            batch_size: 2,
            lr0: 2e-3,
            kl_warmup_epochs: 2,
            amp: true,
            use_ema: true,
            seed: 808,
            device: dev,
            eval_every: 1,
            ..WorldVaeTrainConfig::default()
        };
        let mut tr = WorldVaeTrainer::new(cfg, ds.clone(), Some(ds)).unwrap();
        let sum = tr.train().unwrap();
        assert_eq!(sum.epochs_completed, 2);
        assert!(sum.steps_completed >= 2);
        assert!(sum.final_train_loss.is_finite());
        assert!(sum.best_val_psnr.is_some_and(f32::is_finite));
        assert!(sum.latent_scale.is_finite());
    }
}
