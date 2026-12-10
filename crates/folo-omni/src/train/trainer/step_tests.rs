use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{Batch, ImageFormat, Split, open};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

use super::step::{encode_vision_batch_chunked, flush_pending_window, snapshot_model_cpu};
use crate::config::{OmniModelConfig, OmniScale};
use crate::model::FoloOmniModel;
use crate::objective::NUM_LOSS_SLOTS;
use crate::train::{OmniTrainConfig, OmniTrainer};

#[test]
fn encode_vision_batch_chunked_matches_unsplit_and_validates_lengths() {
    let mut rng = Rng::seed(7301);
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut rng).unwrap();
    vae.eval();

    let (b, c, h, w) = (3usize, 3usize, 32usize, 32usize);
    let images: Vec<f32> = (0..b * c * h * w).map(|i| ((i * 37) % 251) as f32 / 250.0).collect();
    let batch = Batch {
        images: images.clone(),
        images_u8: Vec::new(),
        shape: [b, c, h, w],
        targets: Vec::new(),
        meta: Vec::new(),
    };

    let full = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 8).unwrap();
    let chunked = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 1).unwrap();
    let chunked2 = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 2).unwrap();
    assert_eq!(full.dims(), chunked.dims());
    assert_eq!(full.dims(), chunked2.dims());
    let fv = full.to_vec::<f32>().unwrap();
    let cv = chunked.to_vec::<f32>().unwrap();
    let c2v = chunked2.to_vec::<f32>().unwrap();
    let max_diff_1 = fv.iter().zip(cv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_diff_2 = fv.iter().zip(c2v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff_1 < 1e-5, "chunked max_enc=1 drifted by {max_diff_1}");
    assert!(max_diff_2 < 1e-5, "chunked max_enc=2 drifted by {max_diff_2}");

    let bad_batch = Batch { images: images[..10].to_vec(), ..batch };
    assert!(encode_vision_batch_chunked(&vae, &bad_batch, Device::Cpu, 2).is_err());
}

fn make_vision_batch(fill: f32) -> Batch {
    Batch {
        images: vec![fill; 3 * 32 * 32],
        images_u8: Vec::new(),
        shape: [1, 3, 32, 32],
        targets: vec![[0.0, 0.0, 0.5, 0.5, 0.25, 0.25]],
        meta: Vec::new(),
    }
}

fn verify_non_finite_second_microbatch_in_grad_accum_window(device: Device, amp: bool) {
    let ds_dir = TestDir::new("omni-nan-vision-accum");
    let synth_cfg = SyntheticConfig { images: 2, imgsz: 32, seed: 701, ..Default::default() };
    write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(ds_dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(702)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 1,
        batch_size: 1,
        grad_accum_steps: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        amp,
        val_every: 0,
        seed: 703,
        device,
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_vision(model, train_ds, None, cfg, None).unwrap();
    if amp {
        trainer.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
    }
    let init_snap = snapshot_model_cpu(trainer.model()).unwrap();
    let init_scale = trainer.scaler.as_ref().map(|s| s.scale());

    let batch_good = make_vision_batch(0.4);
    let mut batch_nan = make_vision_batch(0.4);
    batch_nan.images[0] = f32::NAN;

    let mut pending = Vec::with_capacity(2);
    pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
    pending.push((trainer.forward_backward_vision_microbatch(&batch_nan, 1.0, 0.5).unwrap(), 1));

    let mut sums = [0.0f64; NUM_LOSS_SLOTS];
    let mut finite_samples = 0u64;
    let mut win_sums = [0.0f64; NUM_LOSS_SLOTS];
    let mut win_finite_samples = 0u64;
    let win_finite = flush_pending_window(
        &mut pending,
        &mut sums,
        &mut finite_samples,
        &mut win_sums,
        &mut win_finite_samples,
    )
    .unwrap();
    assert!(!win_finite, "window containing a NaN microbatch must report non-finite");
    assert_eq!(win_finite_samples, 1, "finite microbatch 1 loss should still be recorded");

    let applied = trainer.apply_optimizer_step(2, win_finite).unwrap();
    assert!(!applied, "optimizer step must be skipped on non-finite accumulation window");
    assert_eq!(trainer.step_count(), 0);
    if let Some(prev_scale) = init_scale {
        assert!(
            trainer.scaler.as_ref().unwrap().scale() < prev_scale,
            "GradScaler must back off scale after skipped non-finite window"
        );
    }
    let after_skip = snapshot_model_cpu(trainer.model()).unwrap();
    for ((na, ta), (nb, tb)) in init_snap.iter().zip(&after_skip) {
        assert_eq!(na, nb);
        let va: Vec<u32> = ta.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let vb: Vec<u32> = tb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(va, vb, "parameter `{na}` mutated on skipped window");
    }

    let nan_vals = trainer.step_vision_batch(&batch_nan).unwrap();
    assert!(!nan_vals.is_finite());
    assert_eq!(trainer.step_count(), 0);

    let mut win_sums2 = [0.0f64; NUM_LOSS_SLOTS];
    let mut win_finite2 = 0u64;
    pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
    pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
    let applied2 = trainer
        .flush_and_apply_window_no_aux(
            &mut pending,
            2,
            &mut sums,
            &mut finite_samples,
            &mut win_sums2,
            &mut win_finite2,
        )
        .unwrap();
    assert_eq!(win_finite2, 2);
    assert!(applied2, "clean follow-up window must apply optimizer step");
    assert_eq!(trainer.step_count(), 1);
    for nt in trainer.model().named_tensors() {
        let vals = nt.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite model tensor `{}`", nt.name);
    }
}

#[test]
fn vision_only_non_finite_second_microbatch_skips_cleanly_cpu_and_gpu() {
    verify_non_finite_second_microbatch_in_grad_accum_window(Device::Cpu, false);

    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        return;
    };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        return;
    };
    verify_non_finite_second_microbatch_in_grad_accum_window(gpu_dev, false);
    if ctx.caps().shader_f16 {
        verify_non_finite_second_microbatch_in_grad_accum_window(gpu_dev, true);
    }
}
