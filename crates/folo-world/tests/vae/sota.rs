//! Tests for SOTA [`WorldVae`] upgrades: SSIM + Laplacian losses, [`VaeUpsample::PixelShuffle`],
//! KL linear warmup, fixed-KL fallback ranking, and GPU parity + `ForwardPlans::run_many`.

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
    VaeLossConfig, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta,
    WorldVaeTrainConfig, WorldVaeTrainer, export_world_vae_f16, inspect_world_vae_meta, load_world_vae,
    load_world_vae_from_bytes, save_world_vae, write_world_vae_to_bytes,
};

use crate::common::{assert_close, bits, f32s, gpu};
use crate::{state_bits, synth_arena_dataset};

fn finite_diff_check_recon(cfg: &VaeLossConfig, shape: [usize; 4], seed: u64, label: &str) {
    let mut rng = Rng::seed(seed);
    let vals = f32s(&Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap());
    let target = Tensor::randn(shape, 0.5, 0.15, &mut rng).clamp(0.05, 0.95).unwrap();
    let (mu, lv) = (Tensor::zeros([shape[0], 2, 2, 2]), Tensor::zeros([shape[0], 2, 2, 2]));
    let recon = Tensor::from_vec(vals.clone(), shape).unwrap().requires_grad_();
    let analytic = f32s(
        VaeLoss::compute(cfg, &recon, &target, &mu, &lv)
            .unwrap()
            .total
            .backward()
            .unwrap()
            .get(&recon)
            .unwrap(),
    );
    let (eps, mut max_g) = (1e-3f32, 0.0f32);
    for i in 0..vals.len() {
        let (mut p, mut m) = (vals.clone(), vals.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (VaeLoss::compute(cfg, &Tensor::from_vec(p, shape).unwrap(), &target, &mu, &lv)
            .unwrap()
            .total_value
            - VaeLoss::compute(cfg, &Tensor::from_vec(m, shape).unwrap(), &target, &mu, &lv)
                .unwrap()
                .total_value)
            / (2.0 * eps);
        max_g = max_g.max(analytic[i].abs());
        assert!(
            (analytic[i] - num).abs() <= 2e-3 + 2e-2 * num.abs().max(analytic[i].abs()),
            "{label}[{i}]: {} vs {num}",
            analytic[i]
        );
    }
    assert!(max_g > 1e-5, "{label}");
}

fn ref_flat_ssim_loss(x: &[f32], y: &[f32]) -> f32 {
    let (n, c1, c2) = (x.len() as f64, 1e-4f64, 9e-4f64);
    let (mx, my) =
        (x.iter().map(|&v| v as f64).sum::<f64>() / n, y.iter().map(|&v| v as f64).sum::<f64>() / n);
    let vx = x.iter().map(|&v| (v as f64 - mx).powi(2)).sum::<f64>() / n;
    let vy = y.iter().map(|&v| (v as f64 - my).powi(2)).sum::<f64>() / n;
    let cxy = x.iter().zip(y).map(|(&a, &b)| (a as f64 - mx) * (b as f64 - my)).sum::<f64>() / n;
    (1.0 - ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))) as f32
}

fn check_ssim_flat_and_nan(dev: Device, label: &str) {
    let ssim_only = VaeLossConfig {
        l1_weight: 0.0,
        mse_weight: 0.0,
        grad_weight: 0.0,
        ssim_weight: 1.0,
        laplacian_weight: 0.0,
        kl_weight: 0.0,
        charbonnier_eps: 1e-3,
    };
    let (mu, lv) = (
        Tensor::zeros([1, 2, 2, 2]).to_device(dev).unwrap(),
        Tensor::zeros([1, 2, 2, 2]).to_device(dev).unwrap(),
    );
    let eval_s = |vals: Vec<f32>, tgt: &Tensor| {
        VaeLoss::compute(
            &ssim_only,
            &Tensor::from_vec(vals, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap(),
            tgt,
            &mu,
            &lv,
        )
        .unwrap()
        .ssim_loss
    };

    // 1. Identical constant 240/255: exact 0 loss & 0 grad.
    let r240 = Tensor::full([1, 3, 5, 5], 240.0 / 255.0).to_device(dev).unwrap().requires_grad_();
    let t240 = Tensor::full([1, 3, 5, 5], 240.0 / 255.0).to_device(dev).unwrap();
    let l240 = VaeLoss::compute(&ssim_only, &r240, &t240, &mu, &lv).unwrap();
    assert_eq!(l240.ssim_loss, 0.0);
    assert_eq!(
        f32s(l240.total.backward().unwrap().get(&r240).unwrap())
            .into_iter()
            .map(f32::abs)
            .fold(0.0, f32::max),
        0.0
    );

    // 2. Flat (219/255 vs 220/255) & nearly-flat patches: accurate loss & finite-diff grad.
    let t220_v = vec![220.0 / 255.0; 75];
    let t220 = Tensor::from_vec(t220_v.clone(), [1, 3, 5, 5]).unwrap().to_device(dev).unwrap();
    let mut near_v = vec![219.0 / 255.0; 75];
    for (i, v) in near_v.iter_mut().enumerate() {
        *v += if i % 2 == 0 { 1.5e-3 } else { -1.5e-3 };
    }
    for (vals, ltol) in [(vec![219.0 / 255.0; 75], 2e-7f32), (near_v, 1e-5)] {
        let r =
            Tensor::from_vec(vals.clone(), [1, 3, 5, 5]).unwrap().to_device(dev).unwrap().requires_grad_();
        let l = VaeLoss::compute(&ssim_only, &r, &t220, &mu, &lv).unwrap();
        assert!((l.ssim_loss - ref_flat_ssim_loss(&vals[..25], &t220_v[..25])).abs() < ltol, "{label}");
        let g0 = f32s(l.total.backward().unwrap().get(&r).unwrap())[0];
        let (mut p, mut m) = (vals.clone(), vals);
        p[0] += 5e-4;
        m[0] -= 5e-4;
        let num = (eval_s(p, &t220) - eval_s(m, &t220)) / 1e-3;
        assert!(g0.abs() > 1e-5 && (g0 - num).abs() <= 2e-5 + 5e-3 * num.abs(), "{label}: {g0} vs {num}");
    }

    // 3. NaN & +Inf propagate NaN (never clamped).
    for bad_val in [f32::NAN, f32::INFINITY] {
        let mut bv = vec![0.5f32; 75];
        bv[12] = bad_val;
        let br = Tensor::from_vec(bv, [1, 3, 5, 5]).unwrap().to_device(dev).unwrap().requires_grad_();
        let bl = VaeLoss::compute(&ssim_only, &br, &t220, &mu, &lv).unwrap();
        assert!(bl.ssim_loss.is_nan() && bl.total_value.is_nan());
        assert!(f32s(bl.total.backward().unwrap().get(&br).unwrap()).iter().any(|v| !v.is_finite()));
    }
}

#[test]
fn vae_loss_ssim_laplacian_serde_and_finite_diff_gradients() {
    let def = VaeLossConfig::default();
    assert_eq!((def.ssim_weight, def.laplacian_weight), (0.25, 0.25));
    def.validate().unwrap();
    let legacy: VaeLossConfig = serde_json::from_str(
        r#"{"l1_weight":1.0,"mse_weight":1.0,"grad_weight":0.5,"kl_weight":1e-5,"charbonnier_eps":1e-3}"#,
    )
    .unwrap();
    assert_eq!((legacy.ssim_weight, legacy.laplacian_weight, legacy.grad_weight), (0.0, 0.0, 0.5));
    assert_eq!(serde_json::from_str::<VaeLossConfig>(&serde_json::to_string(&def).unwrap()).unwrap(), def);

    let zero = VaeLossConfig {
        l1_weight: 0.0,
        mse_weight: 0.0,
        grad_weight: 0.0,
        ssim_weight: 0.0,
        laplacian_weight: 0.0,
        kl_weight: 0.0,
        charbonnier_eps: 1e-3,
    };
    for bad in [
        VaeLossConfig { ssim_weight: -0.1, ..def.clone() },
        VaeLossConfig { laplacian_weight: f32::NAN, ..def.clone() },
        VaeLossConfig { ssim_weight: f32::INFINITY, ..def.clone() },
        zero.clone(),
    ] {
        assert!(bad.validate().is_err());
    }
    let ssim_only = VaeLossConfig { ssim_weight: 1.0, ..zero.clone() };
    let lap_only = VaeLossConfig { laplacian_weight: 1.0, ..zero };
    ssim_only.validate().unwrap();
    lap_only.validate().unwrap();

    let mut rng = Rng::seed(1001);
    let img = Tensor::randn([2, 3, 8, 8], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
    let (mu, lv) = (Tensor::zeros([2, 4, 2, 2]), Tensor::zeros([2, 4, 2, 2]));
    let id = VaeLoss::compute(&def, &img, &img, &mu, &lv).unwrap();
    assert!(
        id.l1 == 0.0 && id.mse == 0.0 && id.grad == 0.0 && id.ssim_loss.abs() <= 1e-6 && id.laplacian == 0.0
    );
    let ci = Tensor::full([1, 3, 8, 8], 0.3);
    let cl = VaeLoss::compute(&ssim_only, &ci, &ci, &mu, &lv).unwrap();
    assert!((0.0..1e-4).contains(&cl.ssim_loss));

    let pert = img.add(&Tensor::randn([2, 3, 8, 8], 0.0, 0.15, &mut rng)).unwrap().clamp(0.0, 1.0).unwrap();
    let pl = VaeLoss::compute(&def, &pert, &img, &mu, &lv).unwrap();
    let want_t = def.l1_weight * pl.l1
        + def.mse_weight * pl.mse
        + def.grad_weight * pl.grad
        + def.ssim_weight * pl.ssim_loss
        + def.laplacian_weight * pl.laplacian
        + def.kl_weight * pl.kl;
    assert!(
        pl.ssim_loss > 0.01
            && pl.ssim_loss < 2.0
            && pl.laplacian > 0.01
            && (pl.total_value - want_t).abs() < 1e-5
    );
    let inv =
        VaeLoss::compute(&ssim_only, &img.mul_scalar(-1.0).unwrap().add_scalar(1.0).unwrap(), &img, &mu, &lv)
            .unwrap();
    assert!(inv.ssim_loss > 0.5 && inv.ssim_loss <= 2.0);
    let leg = VaeLoss::compute(&legacy, &pert, &img, &mu, &lv).unwrap();
    assert_eq!((leg.ssim_loss, leg.laplacian), (0.0, 0.0));
    let tiny =
        VaeLoss::compute(&def, &Tensor::full([1, 3, 2, 2], 0.4), &Tensor::full([1, 3, 2, 2], 0.6), &mu, &lv)
            .unwrap();
    assert_eq!((tiny.ssim_loss, tiny.laplacian), (0.0, 0.0));

    finite_diff_check_recon(&ssim_only, [1, 3, 6, 6], 401, "ssim_5x5");
    finite_diff_check_recon(&ssim_only, [1, 3, 4, 4], 402, "ssim_3x3");
    finite_diff_check_recon(&lap_only, [1, 3, 5, 5], 403, "laplacian");
    finite_diff_check_recon(&def, [1, 3, 6, 6], 404, "composite");
    check_ssim_flat_and_nan(Device::Cpu, "cpu");
}

#[test]
fn vae_pixel_shuffle_io_header_validation_and_kl_warmup_trainer() {
    let dir = TestDir::new("world-vae-sota");
    let mut rng = Rng::seed(2028);

    // Nearest omits upsample; PixelShuffle serializes & rejects cross-mode headers.
    let ncfg = WorldVaeConfig::new(8, 8).with_base_channels(8).with_groups(4);
    assert!(!serde_json::to_string(&ncfg).unwrap().contains("upsample"));
    let pcfg = ncfg.clone().with_upsample(VaeUpsample::PixelShuffle);
    assert!(
        !pcfg.same_architecture(&ncfg) && serde_json::to_string(&pcfg).unwrap().contains("\"pixel_shuffle\"")
    );
    assert_eq!(serde_json::from_str::<WorldVaeConfig>(&serde_json::to_string(&pcfg).unwrap()).unwrap(), pcfg);

    for (ds, c_z) in [(4usize, 4usize), (8, 8)] {
        let cfg = WorldVaeConfig::new(c_z, ds)
            .with_base_channels(8)
            .with_groups(4)
            .with_latent_scale(0.5)
            .with_upsample(VaeUpsample::PixelShuffle);
        let vae = WorldVae::new(cfg, &mut rng).unwrap();
        let meta = WorldVaeMeta::from_model(&vae).unwrap();
        let names: Vec<_> = vae.named_parameters().into_iter().map(|(n, _)| n).collect();
        assert!(
            names.iter().any(|n| n == "dec.up.0.up_conv.weight")
                && !names.iter().any(|n| n.starts_with("dec.up.") && n.ends_with(".res.skip.weight"))
        );
        let rgb = Tensor::randn([2, 3, 32, 32], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap();
        let (mu, lv) = vae.encode_dist(&rgb).unwrap();
        let rec = vae.decode_unscaled(&vae.reparameterize(&mu, &lv, &mut rng).unwrap()).unwrap();
        assert!(rec.dims() == [2, 3, 32, 32] && f32s(&rec).iter().all(|v| (0.0..=1.0).contains(v)));
        let grads = VaeLoss::compute(&VaeLossConfig::default(), &rec, &rgb, &mu, &lv)
            .unwrap()
            .total
            .backward()
            .unwrap();
        for (n, p) in vae.named_parameters() {
            let v = f32s(grads.get(&p).unwrap());
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 0.0), "{n}");
        }
        let (fb, fbm) =
            load_world_vae_from_bytes(write_world_vae_to_bytes(&vae, &meta, None).unwrap()).unwrap();
        assert_eq!((fbm, state_bits(&fb)), (meta.clone(), state_bits(&vae)));
        let (dp, f16p) = (dir.join(format!("ps-d{ds}.folo")), dir.join(format!("ps-d{ds}-f16.folo")));
        save_world_vae(&dp, &vae, &meta, None).unwrap();
        export_world_vae_f16(&f16p, &vae, &meta, None).unwrap();
        assert_eq!(inspect_world_vae_meta(&dp).unwrap(), meta);
        let ((fd, _), (ff, _)) = (load_world_vae(&dp).unwrap(), load_world_vae(&f16p).unwrap());
        let _g = no_grad();
        let ys = vae.decode(&vae.encode(&rgb).unwrap()).unwrap();
        assert_eq!(bits(&fd.decode(&fd.encode(&rgb).unwrap()).unwrap()), bits(&ys));
        assert_close(&ff.decode(&ff.encode(&rgb).unwrap()).unwrap(), &ys, 1.5e-2, 1.5e-2, "ps f16");
    }

    // Mismatched upsample/shape header checks.
    let (ps_v, nr_v) =
        (WorldVae::new(pcfg.clone(), &mut rng).unwrap(), WorldVae::new(ncfg.clone(), &mut rng).unwrap());
    let (ps_m, nr_m) = (WorldVaeMeta::new(pcfg).unwrap(), WorldVaeMeta::new(ncfg).unwrap());
    assert!(write_world_vae_to_bytes(&ps_v, &nr_m, None).is_err());
    let fm_ps = FileMetadata::from(ps_m.to_custom_metadata(FileKind::Weights, None).unwrap());
    let fm_nr = FileMetadata::from(nr_m.to_custom_metadata(FileKind::Weights, None).unwrap());
    let wide_ps = WorldVae::new(
        WorldVaeConfig::new(8, 8)
            .with_base_channels(16)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        &mut rng,
    )
    .unwrap();
    for (fm, m, expect) in
        [(&fm_ps, &nr_v, "up_conv.weight"), (&fm_nr, &ps_v, "dec.up."), (&fm_ps, &wide_ps, "shape")]
    {
        let mut buf = Vec::new();
        write_weights_any(&mut buf, fm, m).unwrap();
        assert!(load_world_vae_from_bytes(buf).err().unwrap().to_string().contains(expect));
    }

    // KL linear warmup math, legacy serde compat, determinism, SOTA convergence & fixed-KL fallback ranking.
    let def = WorldVaeTrainConfig::default();
    let built = def.clone().with_amp(true).with_ema(false).with_kl_warmup_epochs(4);
    assert!(
        (def.kl_warmup_epochs, def.use_ema, def.amp) == (2, true, false)
            && (built.amp, built.use_ema, built.kl_warmup_epochs) == (true, false, 4)
    );
    for js in [r#"{"epochs":2}"#, r#"{"epochs":2,"loss":{}}"#] {
        let leg: WorldVaeTrainConfig = serde_json::from_str(js).unwrap();
        assert_eq!((leg.loss.ssim_weight, leg.loss.laplacian_weight, leg.kl_warmup_epochs), (0.0, 0.0, 0));
    }
    let mut sc = WorldVaeTrainConfig { epochs: 10, kl_warmup_epochs: 4, ..def };
    sc.loss.kl_weight = 1e-4;
    for (ep, want) in [(0, 0.25e-4), (1, 0.5e-4), (2, 0.75e-4), (3, 1e-4), (9, 1e-4)] {
        assert!((sc.effective_kl_weight(ep) - want).abs() < 1e-9);
    }
    assert!(
        (WorldVaeTrainConfig { epochs: 2, kl_warmup_epochs: 10, ..sc.clone() }.effective_kl_weight(0)
            - 0.5e-4)
            .abs()
            < 1e-9
    );
    assert_eq!(WorldVaeTrainConfig { kl_warmup_epochs: 0, ..sc }.effective_kl_weight(0), 1e-4);

    let (tds, vds) = (synth_arena_dataset(3, 5, 32, 701), synth_arena_dataset(1, 3, 32, 702));
    let sota_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4)
            .with_base_channels(8)
            .with_groups(4)
            .with_upsample(VaeUpsample::PixelShuffle),
        image_size: [32, 32],
        epochs: 6,
        batch_size: 6,
        lr0: 5e-3,
        lrf: 0.1,
        weight_decay: 0.0,
        warmup_iters: 2,
        kl_warmup_epochs: 3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 3,
        eval_max_batches: 4,
        ..WorldVaeTrainConfig::default()
    };
    let (mut ta, mut tb) = (
        WorldVaeTrainer::new(sota_cfg.clone(), tds.clone(), Some(vds.clone())).unwrap(),
        WorldVaeTrainer::new(sota_cfg, tds, Some(vds)).unwrap(),
    );
    let (sa, sb) = (ta.train().unwrap(), tb.train().unwrap());
    let (ba, bb) = (ta.into_best_model(), tb.into_best_model());
    assert_eq!(
        (sa.final_train_loss.to_bits(), sa.latent_scale.to_bits(), state_bits(&ba)),
        (sb.final_train_loss.to_bits(), sb.latent_scale.to_bits(), state_bits(&bb))
    );
    assert!(
        sa.final_train_loss < sa.initial_train_loss * 0.75
            && sa.final_train_psnr > sa.initial_train_psnr + 2.5
    );

    // KL warmup lowers epoch-1 loss; fixed-KL fallback ranking selects epoch 3 despite rising annealed loss.
    let tiny = synth_arena_dataset(1, 2, 32, 703);
    let mut kb = WorldVaeTrainConfig {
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
    kb.loss.kl_weight = 0.2;
    let mut t_nw = WorldVaeTrainer::new(kb.clone(), tiny.clone(), None).unwrap();
    let s_nw = t_nw.train().unwrap();
    assert_ne!(state_bits(t_nw.model()), state_bits(t_nw.ema_model().unwrap()));
    let s_w = WorldVaeTrainer::new(kb.with_kl_warmup_epochs(2), tiny.clone(), None).unwrap().train().unwrap();
    assert!(s_w.initial_train_loss < s_nw.initial_train_loss);

    let mut rcfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 3,
        batch_size: 3,
        lr0: 4e-3,
        kl_warmup_epochs: 2,
        use_ema: false,
        calibrate_latent_scale: false,
        seed: 79,
        device: Device::Cpu,
        eval_every: 0,
        save_dir: Some(dir.join("rank")),
        ..WorldVaeTrainConfig::default()
    };
    rcfg.loss.kl_weight = 1.0;
    let evs = Arc::new(Mutex::new(Vec::new()));
    let evs_cb = evs.clone();
    let s_r = WorldVaeTrainer::new(rcfg, tiny, None)
        .unwrap()
        .with_event_callback(move |e| evs_cb.lock().unwrap().push(e))
        .train()
        .unwrap();
    let ev = evs.lock().unwrap();
    assert!(ev[1].train_loss.unwrap() > ev[0].train_loss.unwrap() && s_r.best_epoch == Some(3));
    assert_eq!(
        state_bits(&load_world_vae(dir.join("rank/weights/vae_best.folo")).unwrap().0),
        state_bits(&load_world_vae(dir.join("rank/weights/vae_last.folo")).unwrap().0)
    );
}

#[test]
fn gpu_pixel_shuffle_vae_parity_amp_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(3031);
    let vcfg = WorldVaeConfig::new(8, 8)
        .with_base_channels(8)
        .with_groups(4)
        .with_upsample(VaeUpsample::PixelShuffle);
    let cpu_v = WorldVae::new(vcfg.clone(), &mut Rng::seed(61)).unwrap();
    let mut gpu_v = WorldVae::new(vcfg, &mut Rng::seed(61)).unwrap();
    gpu_v.to_device(dev).unwrap();

    let rgb_c = Tensor::randn([2, 3, 64, 64], 0.5, 0.15, &mut rng).clamp(0.0, 1.0).unwrap();
    let rgb_g = rgb_c.to_device(dev).unwrap();
    let ((mc, lvc), (mg, lvg)) = (cpu_v.encode_dist(&rgb_c).unwrap(), gpu_v.encode_dist(&rgb_g).unwrap());
    let (rc, rg) = (cpu_v.decode_unscaled(&mc).unwrap(), gpu_v.decode_unscaled(&mg).unwrap());
    assert_close(&rg, &rc, 3e-3, 3e-3, "ps dec");
    let (lc, lg) = (
        VaeLoss::compute(&VaeLossConfig::default(), &rc, &rgb_c, &mc, &lvc).unwrap(),
        VaeLoss::compute(&VaeLossConfig::default(), &rg, &rgb_g, &mg, &lvg).unwrap(),
    );
    assert!(
        (lg.ssim_loss - lc.ssim_loss).abs() < 3e-3
            && (lg.laplacian - lc.laplacian).abs() < 3e-3
            && (lg.total_value - lc.total_value).abs() < 5e-3
    );
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    for ((n, pc), (_, pg)) in cpu_v.named_parameters().into_iter().zip(gpu_v.named_parameters()) {
        assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 1.5e-2, 1.5e-2, &n);
    }
    check_ssim_flat_and_nan(dev, "gpu");

    // PixelShuffle ForwardPlans::run_many (F32 & F16) + GPU AMP trainer.
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    for &dt in if f16_ok { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let vps = WorldVae::new(
            WorldVaeConfig::new(8, 8)
                .with_base_channels(8)
                .with_groups(4)
                .with_upsample(VaeUpsample::PixelShuffle),
            &mut Rng::seed(71),
        )
        .unwrap();
        let fcfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [64, 64],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_latent_channels(8);
        let mut p =
            LatentFlowWorldModel::new(FlowWorldModel::new(fcfg.clone(), &mut Rng::seed(72)).unwrap(), vps)
                .unwrap();
        let mut e = LatentFlowWorldModel::new(
            FlowWorldModel::new(fcfg, &mut Rng::seed(72)).unwrap(),
            p.vae().clone_weights().unwrap(),
        )
        .unwrap();
        for m in [&mut p, &mut e] {
            if dt != DType::F32 {
                m.to_dtype(dt).unwrap();
            }
            m.to_device(dev).unwrap();
            m.eval();
        }
        let (mut ep, mut ee) = (
            RolloutEngine::new(p, SampleConfig::new(OdeSolver::Euler, 1), 777).unwrap(),
            RolloutEngine::new(e, SampleConfig::new(OdeSolver::Euler, 1), 777).unwrap(),
        );
        ee.set_plans_enabled(false);
        let init = Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng);
        ep.reset_tensor(init.clone(), Some(777)).unwrap();
        ee.reset_tensor(init, Some(777)).unwrap();
        let tol = if dt == DType::F16 { 1.5e-2 } else { 1e-4 };
        for i in 0..4 {
            assert_close(
                &ep.step(&Action::Discrete(i % 5)).unwrap().frame,
                &ee.step(&Action::Discrete(i % 5)).unwrap().frame,
                tol,
                tol,
                "ps plan",
            );
        }
        assert!(ep.plan_replays() >= 2, "refusal={:?}", ep.plan_refusal());
    }

    if f16_ok {
        let ds = synth_arena_dataset(1, 4, 32, 808);
        let sum = WorldVaeTrainer::new(
            WorldVaeTrainConfig {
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
            },
            ds.clone(),
            Some(ds),
        )
        .unwrap()
        .train()
        .unwrap();
        assert!(
            sum.epochs_completed == 2
                && sum.steps_completed >= 2
                && sum.final_train_loss.is_finite()
                && sum.latent_scale.is_finite()
        );
    }
}
