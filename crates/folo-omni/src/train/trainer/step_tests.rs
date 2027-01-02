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
    PendingMicrobatchLoss, TrainingLosses, encode_vision_batch_chunked, flush_pending_window,
    snapshot_model_cpu,
};
use crate::model::FoloOmniModel;
use crate::test_util::{gpu_ctx, tensor_bits, tiny_disc_cfg};
use crate::train::{OmniTrainConfig, OmniTrainer};

fn empty_batch(images: Vec<f32>, shape: [usize; 4], targets: Vec<[f32; 6]>) -> Batch {
    Batch {
        images,
        images_u8: Vec::new(),
        shape,
        targets,
        target_weights: None,
        meta: Vec::new(),
        vfm_target: None,
        vfm_mask: None,
        vfm_shape: None,
        vfm_p4_target: None,
        vfm_p4_mask: None,
        vfm_p4_shape: None,
        vfm_p3_target: None,
        vfm_p3_mask: None,
        vfm_p3_shape: None,
    }
}

fn make_vision_batch(fill: f32) -> Batch {
    empty_batch(vec![fill; 3 * 32 * 32], [1, 3, 32, 32], vec![[0.0, 0.0, 0.5, 0.5, 0.25, 0.25]])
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
    let m = FoloOmniModel::new(mcfg, &mut Rng::seed(702)).unwrap();
    let mut tr = OmniTrainer::new_vision(m, train_ds, None, cfg, None).unwrap();
    if amp {
        tr.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
    }
    (dir, tr)
}

fn assert_snap_eq(a: &[(String, folo_core::Tensor)], b: &[(String, folo_core::Tensor)]) {
    for ((na, ta), (nb, tb)) in a.iter().zip(b) {
        assert_eq!((na, tensor_bits(ta)), (nb, tensor_bits(tb)), "param `{na}` mutated on skipped step");
    }
}

#[test]
fn encode_vision_batch_chunked_matches_unsplit_and_validates_lengths() {
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut Rng::seed(7301))
            .unwrap();
    vae.eval();
    let images: Vec<f32> = (0..3 * 3 * 32 * 32).map(|i| ((i * 37) % 251) as f32 / 250.0).collect();
    let batch = empty_batch(images.clone(), [3, 3, 32, 32], Vec::new());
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
    let gpu_info =
        gpu_ctx().filter(|(_, c)| c.summary().device_type != "Cpu").map(|(d, c)| (d, c.caps().shader_f16));
    let configs: Vec<_> = [(Device::Cpu, false)]
        .into_iter()
        .chain(
            gpu_info
                .into_iter()
                .flat_map(|(d, f16)| std::iter::once((d, false)).chain(f16.then_some((d, true)))),
        )
        .collect();
    let batch_good = make_vision_batch(0.4);
    let mut batch_nan = make_vision_batch(0.4);
    batch_nan.images[0] = f32::NAN;
    let mb =
        |tr: &mut OmniTrainer, b: &Batch| (tr.forward_backward_vision_microbatch(b, 1.0, 0.5).unwrap(), 1);

    for (dev, amp) in configs {
        let (_d, mut tr) = make_vis_trainer(dev, amp, 2, 5.0);
        let (init_snap, init_scale) =
            (snapshot_model_cpu(tr.model()).unwrap(), tr.scaler.as_ref().map(|s| s.scale()));
        let (mut pending, mut losses) =
            (vec![mb(&mut tr, &batch_good), mb(&mut tr, &batch_nan)], TrainingLosses::default());
        let ok = flush_pending_window(&mut pending, &mut losses).unwrap();
        assert!(
            !ok && losses.window.finite_samples == 1
                && !tr.apply_optimizer_step(2, ok).unwrap()
                && tr.step_count() == 0
        );
        assert!(init_scale.is_none_or(|prev| tr.scaler.as_ref().unwrap().scale() < prev));
        assert_snap_eq(&init_snap, &snapshot_model_cpu(tr.model()).unwrap());
        assert!(!tr.step_vision_batch(&batch_nan).unwrap().is_finite() && tr.step_count() == 0);

        pending.extend([mb(&mut tr, &batch_good), mb(&mut tr, &batch_good)]);
        losses.window = Default::default();
        assert!(tr.flush_and_apply_window_no_aux(&mut pending, 2, &mut losses).unwrap());
        assert_eq!((losses.window.finite_samples, tr.step_count()), (2, 1));
    }

    if let Some((gdev, f16)) = gpu_info {
        for grad_clip in [5.0f32, 0.0] {
            let (_d, mut tr) = make_vis_trainer(gdev, f16, 1, grad_clip);
            tr.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
            let (init_snap, init_scale) =
                (snapshot_model_cpu(tr.model()).unwrap(), tr.scaler.as_ref().unwrap().scale());
            let item = mb(&mut tr, &batch_good);
            assert!(matches!(item.0, PendingMicrobatchLoss::Deferred { known_finite: true, .. }));
            let p = tr.model().encoder.parameters()[0].clone();
            let ovf =
                p.mul_scalar(1e30).unwrap().mul_scalar(1e30).unwrap().sum_all().unwrap().backward().unwrap();
            tr.acc.add(&ovf).unwrap();
            let (mut pending, mut losses) = (vec![item], TrainingLosses::default());
            assert!(!tr.flush_and_apply_window_no_aux(&mut pending, 1, &mut losses).unwrap());
            assert!(
                tr.step_count() == 0
                    && !tr.acc.has_grads()
                    && tr.scaler.as_ref().unwrap().scale() < init_scale
            );
            assert_snap_eq(&init_snap, &snapshot_model_cpu(tr.model()).unwrap());

            pending.push(mb(&mut tr, &batch_good));
            losses.window = Default::default();
            assert!(
                tr.flush_and_apply_window_no_aux(&mut pending, 1, &mut losses).unwrap()
                    && tr.step_count() == 1
            );
        }
    }
}

#[test]
fn vision_microbatch_applies_soft_target_weights_when_gamma_enabled() {
    let run_det = |gamma: f32, batch: &Batch| {
        let (_dir, mut tr) = make_vis_trainer(Device::Cpu, false, 1, 0.0);
        tr.cfg.objective.loss_cfg.pseudo_weight_gamma = gamma;
        tr.objective = crate::objective::OmniObjective::new(tr.cfg.objective.clone()).unwrap();
        tr.step_vision_batch(batch).unwrap().det
    };
    let batch_none = make_vision_batch(0.4);
    let batch_one = Batch { target_weights: Some(vec![1.0]), ..make_vision_batch(0.4) };
    let batch_soft = Batch { target_weights: Some(vec![0.25]), ..make_vision_batch(0.4) };
    let (l_none, l_one, l_soft) =
        (run_det(1.5, &batch_none), run_det(1.5, &batch_one), run_det(1.5, &batch_soft));
    assert!(l_none.is_finite() && l_one.is_finite() && l_soft.is_finite());
    assert!((l_none - l_one).abs() < 1e-6 && (l_soft - l_one).abs() > 1e-4);
    assert_eq!(run_det(0.0, &batch_none).to_bits(), run_det(0.0, &batch_soft).to_bits());
}
