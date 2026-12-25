use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{Batch, ImageFormat, Split, open};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{WorldVae, WorldVaeConfig};

use super::step::{
    PendingMicrobatchLoss, encode_vision_batch_chunked, flush_pending_window, snapshot_model_cpu,
};
use crate::model::FoloOmniModel;
use crate::objective::NUM_LOSS_SLOTS;
use crate::test_util::tiny_disc_cfg;
use crate::train::{OmniTrainConfig, OmniTrainer};

fn make_vision_batch(fill: f32) -> Batch {
    Batch {
        images: vec![fill; 3 * 32 * 32],
        images_u8: Vec::new(),
        shape: [1, 3, 32, 32],
        targets: vec![[0.0, 0.0, 0.5, 0.5, 0.25, 0.25]],
        target_weights: None,
        meta: Vec::new(),
        vfm_target: None,
        vfm_mask: None,
        vfm_shape: None,
        vfm_p4_target: None,
        vfm_p4_mask: None,
        vfm_p4_shape: None,
    }
}

fn make_vis_trainer(
    device: Device,
    amp: bool,
    grad_accum_steps: usize,
    grad_clip: f32,
) -> (TestDir, OmniTrainer) {
    let dir = TestDir::new("omni-step-unit");
    write_yolo(
        &SyntheticConfig { images: 2, imgsz: 32, seed: 701, ..Default::default() },
        dir.path(),
        ImageFormat::Png,
    )
    .unwrap();
    let loaded = open(dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let mcfg = tiny_disc_cfg(loaded.classes.len()).with_class_names(loaded.classes.clone());
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 1,
        batch_size: 1,
        grad_accum_steps,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        grad_clip,
        use_ema: false,
        amp,
        val_every: 0,
        seed: 703,
        device,
        ..OmniTrainConfig::default()
    };
    let mut tr = OmniTrainer::new_vision(
        FoloOmniModel::new(mcfg, &mut Rng::seed(702)).unwrap(),
        train_ds,
        None,
        cfg,
        None,
    )
    .unwrap();
    if amp {
        tr.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
    }
    (dir, tr)
}

fn assert_snap_eq(a: &[(String, folo_core::Tensor)], b: &[(String, folo_core::Tensor)]) {
    for ((na, ta), (nb, tb)) in a.iter().zip(b) {
        assert_eq!(na, nb);
        let va: Vec<u32> = ta.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let vb: Vec<u32> = tb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(va, vb, "param `{na}` mutated on skipped step");
    }
}

#[test]
fn encode_vision_batch_chunked_matches_unsplit_and_validates_lengths() {
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut Rng::seed(7301))
            .unwrap();
    vae.eval();
    let images: Vec<f32> = (0..3 * 3 * 32 * 32).map(|i| ((i * 37) % 251) as f32 / 250.0).collect();
    let batch = Batch {
        images: images.clone(),
        images_u8: Vec::new(),
        shape: [3, 3, 32, 32],
        targets: Vec::new(),
        target_weights: None,
        meta: Vec::new(),
        vfm_target: None,
        vfm_mask: None,
        vfm_shape: None,
        vfm_p4_target: None,
        vfm_p4_mask: None,
        vfm_p4_shape: None,
    };
    let full = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 8).unwrap().to_vec::<f32>().unwrap();
    for k in [1usize, 2] {
        let got = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, k).unwrap().to_vec::<f32>().unwrap();
        assert!(full.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-5));
    }
    assert!(
        encode_vision_batch_chunked(&vae, &Batch { images: images[..10].to_vec(), ..batch }, Device::Cpu, 2)
            .is_err()
    );
}

#[test]
fn non_finite_microbatch_and_fused_gpu_amp_overflow_skip_and_recover() {
    let mut configs = vec![(Device::Cpu, false)];
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(gdev) = folo_gpu::init()
    {
        configs.push((gdev, false));
        if ctx.caps().shader_f16 {
            configs.push((gdev, true));
        }
    }

    let batch_good = make_vision_batch(0.4);
    let mut batch_nan = make_vision_batch(0.4);
    batch_nan.images[0] = f32::NAN;

    for (dev, amp) in configs {
        let (_d, mut tr) = make_vis_trainer(dev, amp, 2, 5.0);
        let init_snap = snapshot_model_cpu(tr.model()).unwrap();
        let init_scale = tr.scaler.as_ref().map(|s| s.scale());
        let mut pending = vec![
            (tr.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1),
            (tr.forward_backward_vision_microbatch(&batch_nan, 1.0, 0.5).unwrap(), 1),
        ];
        let (mut sums, mut fs, mut ws, mut wfs) =
            ([0.0f64; NUM_LOSS_SLOTS], 0u64, [0.0f64; NUM_LOSS_SLOTS], 0u64);
        let ok = flush_pending_window(&mut pending, &mut sums, &mut fs, &mut ws, &mut wfs).unwrap();
        assert!(!ok && wfs == 1 && !tr.apply_optimizer_step(2, ok).unwrap() && tr.step_count() == 0);
        if let Some(prev) = init_scale {
            assert!(tr.scaler.as_ref().unwrap().scale() < prev);
        }
        assert_snap_eq(&init_snap, &snapshot_model_cpu(tr.model()).unwrap());
        assert!(!tr.step_vision_batch(&batch_nan).unwrap().is_finite() && tr.step_count() == 0);

        pending.push((tr.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
        pending.push((tr.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
        let (mut ws2, mut wfs2) = ([0.0f64; NUM_LOSS_SLOTS], 0u64);
        assert!(
            tr.flush_and_apply_window_no_aux(&mut pending, 2, &mut sums, &mut fs, &mut ws2, &mut wfs2)
                .unwrap()
        );
        assert_eq!((wfs2, tr.step_count()), (2, 1));
    }

    // Fused GPU path (both grad_clip=5.0 and grad_clip=0.0): injected grad overflow backs off scaler & recovers.
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(gdev) = folo_gpu::init()
    {
        for grad_clip in [5.0f32, 0.0] {
            let (_d, mut tr) = make_vis_trainer(gdev, ctx.caps().shader_f16, 1, grad_clip);
            tr.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
            let init_snap = snapshot_model_cpu(tr.model()).unwrap();
            let init_scale = tr.scaler.as_ref().unwrap().scale();
            let item = tr.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap();
            assert!(matches!(item, PendingMicrobatchLoss::Deferred { known_finite: true, .. }));
            let p = tr.model().encoder.parameters()[0].clone();
            let ovf =
                p.mul_scalar(1e30).unwrap().mul_scalar(1e30).unwrap().sum_all().unwrap().backward().unwrap();
            tr.acc.add(&ovf).unwrap();
            let mut pending = vec![(item, 1)];
            let (mut sums, mut fs, mut ws, mut wfs) =
                ([0.0f64; NUM_LOSS_SLOTS], 0u64, [0.0f64; NUM_LOSS_SLOTS], 0u64);
            assert!(
                !tr.flush_and_apply_window_no_aux(&mut pending, 1, &mut sums, &mut fs, &mut ws, &mut wfs)
                    .unwrap()
            );
            assert!(
                tr.step_count() == 0
                    && !tr.acc.has_grads()
                    && tr.scaler.as_ref().unwrap().scale() < init_scale
            );
            assert_snap_eq(&init_snap, &snapshot_model_cpu(tr.model()).unwrap());

            pending.push((tr.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
            assert!(
                tr.flush_and_apply_window_no_aux(
                    &mut pending,
                    1,
                    &mut sums,
                    &mut fs,
                    &mut [0.0; NUM_LOSS_SLOTS],
                    &mut 0
                )
                .unwrap()
            );
            assert_eq!(tr.step_count(), 1);
        }
    }
}

#[test]
fn vision_microbatch_applies_soft_target_weights_when_gamma_enabled() {
    let mk = |gamma: f32| {
        let (dir, mut tr) = make_vis_trainer(Device::Cpu, false, 1, 0.0);
        let mut ocfg = tr.cfg.objective.clone();
        ocfg.loss_cfg.pseudo_weight_gamma = gamma;
        tr.cfg.objective = ocfg.clone();
        tr.objective = crate::objective::OmniObjective::new(ocfg).unwrap();
        (dir, tr)
    };
    let batch_none = make_vision_batch(0.4);
    let batch_one = Batch { target_weights: Some(vec![1.0]), ..make_vision_batch(0.4) };
    let batch_soft = Batch { target_weights: Some(vec![0.25]), ..make_vision_batch(0.4) };

    // Active gamma > 0: `weight = 1.0` matches unweighted `None`, while `weight = 0.25` scales the loss.
    let (_d1, mut tr_none) = mk(1.5);
    let (_d2, mut tr_one) = mk(1.5);
    let (_d3, mut tr_soft) = mk(1.5);
    let l_none = tr_none.step_vision_batch(&batch_none).unwrap().det;
    let l_one = tr_one.step_vision_batch(&batch_one).unwrap().det;
    let l_soft = tr_soft.step_vision_batch(&batch_soft).unwrap().det;
    assert!(l_none.is_finite() && l_one.is_finite() && l_soft.is_finite());
    assert!((l_none - l_one).abs() < 1e-6, "w=1.0 ({l_one}) must match unweighted ({l_none})");
    assert!((l_soft - l_one).abs() > 1e-4, "w=0.25 ({l_soft}) must differ from w=1.0 ({l_one})");

    // Disabled gamma == 0: `batch.target_weights` is ignored bit-identically.
    let (_d4, mut tr_g0_none) = mk(0.0);
    let (_d5, mut tr_g0_soft) = mk(0.0);
    let g0_none = tr_g0_none.step_vision_batch(&batch_none).unwrap().det;
    let g0_soft = tr_g0_soft.step_vision_batch(&batch_soft).unwrap().det;
    assert_eq!(g0_none.to_bits(), g0_soft.to_bits(), "gamma=0 must ignore target_weights bit-identically");
}
