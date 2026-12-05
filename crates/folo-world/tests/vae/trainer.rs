//! Focused unit & regression tests for [`WorldVaeTrainer`]: `latent_scale` calibration accuracy,
//! earlier-best checkpoint preservation, degenerate/non-finite `mu` fallbacks, cooperative stop
//! handling during training and calibration, `WorldVaeEpochEvent` serde round-trips, and
//! frame-only `WorldRamCache` parity.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{ActionSpace, EpisodeTransitions, InMemoryWorldDataset, WorldDataset};
use folo_data::{DataError, Image, Split};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    SpatialCodec, WorldVaeConfig, WorldVaeEpochEvent, WorldVaeTrainConfig, WorldVaeTrainer,
    inspect_world_vae_meta, load_world_vae,
};

use crate::{f32s, state_bits, synth_arena_dataset};

struct CountingWorldDataset {
    inner: Arc<InMemoryWorldDataset>,
    frame_reads: AtomicUsize,
    fail_transitions: bool,
    stop_at_read: Option<(usize, Arc<AtomicBool>)>,
}

impl WorldDataset for CountingWorldDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &ActionSpace {
        self.inner.action_space()
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.inner.episode_id(ep)
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        let prev = self.frame_reads.fetch_add(1, Ordering::Relaxed);
        if let Some((trigger, ref flag)) = self.stop_at_read
            && prev + 1 == trigger
        {
            flag.store(true, Ordering::Release);
        }
        self.inner.get_frame(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        if self.fail_transitions {
            return Err(DataError::Format("transitions unavailable".into()));
        }
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
}

/// Validation dataset returning mid-gray `[128, 128, 128]` frames on the first validation pass
/// (very high PSNR for a fresh VAE) and extreme `[0, 255, 0]` frames on later passes, guaranteeing
/// `best_epoch == Some(1) < epochs_completed` deterministically.
struct ShiftingValDataset {
    action_space: ActionSpace,
    resolution: [u32; 2],
    frames_per_ep: usize,
    reads: AtomicUsize,
}

impl WorldDataset for ShiftingValDataset {
    fn len(&self) -> usize {
        1
    }
    fn split(&self) -> Split {
        Split::Val
    }
    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }
    fn fps(&self) -> f32 {
        15.0
    }
    fn resolution(&self) -> [u32; 2] {
        self.resolution
    }
    fn has_rewards(&self) -> bool {
        false
    }
    fn has_dones(&self) -> bool {
        false
    }
    fn episode_len(&self, _ep: usize) -> usize {
        self.frames_per_ep
    }
    fn episode_id(&self, _ep: usize) -> &str {
        "val_0"
    }
    fn episode_resolution(&self, _ep: usize) -> [u32; 2] {
        self.resolution
    }
    fn get_frame(&self, _ep: usize, _frame: usize) -> folo_data::Result<Image> {
        let idx = self.reads.fetch_add(1, Ordering::Relaxed);
        let rgb = if idx < self.frames_per_ep { [128u8, 128, 128] } else { [0u8, 255, 0] };
        let [w, h] = self.resolution;
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&rgb);
        }
        Ok(Image { width: w, height: h, data })
    }
    fn get_transitions(&self, _ep: usize) -> folo_data::Result<EpisodeTransitions> {
        Ok(EpisodeTransitions {
            actions_discrete: vec![0; self.frames_per_ep.saturating_sub(1)],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        })
    }
    fn get_meta_json(&self, _ep: usize) -> folo_data::Result<Option<String>> {
        Ok(None)
    }
}

fn dataset_frames_tensor(ds: &InMemoryWorldDataset) -> Tensor {
    let [w, h] = ds.resolution;
    let hw = (w as usize) * (h as usize);
    let mut all = Vec::new();
    let mut n = 0usize;
    for ep in &ds.episodes {
        for img in &ep.frames {
            n += 1;
            let base = all.len();
            all.resize(base + 3 * hw, 0.0f32);
            for p in 0..hw {
                all[base + p] = (img.data[p * 3] as f32) * (1.0 / 255.0);
                all[base + hw + p] = (img.data[p * 3 + 1] as f32) * (1.0 / 255.0);
                all[base + 2 * hw + p] = (img.data[p * 3 + 2] as f32) * (1.0 / 255.0);
            }
        }
    }
    Tensor::from_vec(all, [n, 3, h as usize, w as usize]).unwrap()
}

fn global_std_f64(t: &Tensor) -> f64 {
    let vals = f32s(t);
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = vals.iter().map(|&v| ((v as f64) - mean).powi(2)).sum::<f64>() / n;
    var.sqrt()
}

#[test]
fn vae_trainer_scale_calibration_epoch_events_and_ram_cache_parity() {
    let dir = TestDir::new("world-vae-scale-events-cache");

    // 1. Legacy serde JSON missing the new knobs deserializes with backward-compatible defaults,
    //    and WorldVaeEpochEvent round-trips both finite and non-finite (null) metrics.
    let legacy: WorldVaeTrainConfig = serde_json::from_str("{}").unwrap();
    assert!(legacy.calibrate_latent_scale);
    assert_eq!(legacy.calibrate_max_batches, 16);
    assert!(!legacy.cache_ram);

    let diverged_ev = WorldVaeEpochEvent {
        epoch: 1,
        epochs: 3,
        train_loss: None,
        train_psnr: None,
        val_psnr: None,
        duration_s: 0.25,
    };
    let ev_json = serde_json::to_string(&diverged_ev).unwrap();
    assert!(ev_json.contains("\"train_loss\":null") && ev_json.contains("\"train_psnr\":null"));
    assert_eq!(serde_json::from_str::<WorldVaeEpochEvent>(&ev_json).unwrap(), diverged_ev);

    let train_raw = synth_arena_dataset(3, 4, [32, 32], 123);
    let val_ds = synth_arena_dataset(1, 3, [32, 32], 456);
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);

    let base_cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 3,
        batch_size: 5,
        lr0: 3e-3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 1,
        eval_max_batches: 4,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        cache_ram: false,
        save_dir: Some(dir.join("uncached")),
        ..WorldVaeTrainConfig::default()
    };

    // 2. Uncached run: verify epoch events + latent_scale calibration accuracy on best, last & into_best_model.
    let events = Arc::new(Mutex::new(Vec::<WorldVaeEpochEvent>::new()));
    let ev_sink = events.clone();
    let mut tr_uncached = WorldVaeTrainer::new(base_cfg.clone(), train_raw.clone(), Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| ev_sink.lock().unwrap().push(ev));
    let sum_uncached = tr_uncached.train().unwrap();

    let recorded = events.lock().unwrap().clone();
    assert_eq!(recorded.len(), 3);
    for (i, ev) in recorded.iter().enumerate() {
        assert_eq!(ev.epoch, (i + 1) as u32);
        assert_eq!(ev.epochs, 3);
        assert!(ev.train_loss.is_some_and(f32::is_finite));
        assert!(ev.train_psnr.is_some_and(f32::is_finite));
        assert!(ev.val_psnr.is_some_and(f32::is_finite));
        assert!(ev.duration_s >= 0.0 && ev.duration_s.is_finite());
        let rt: WorldVaeEpochEvent = serde_json::from_str(&serde_json::to_string(ev).unwrap()).unwrap();
        assert_eq!(
            (rt.epoch, rt.epochs, rt.train_loss, rt.train_psnr, rt.val_psnr),
            (ev.epoch, ev.epochs, ev.train_loss, ev.train_psnr, ev.val_psnr)
        );
        assert!((rt.duration_s - ev.duration_s).abs() <= 1e-12);
    }

    assert!(sum_uncached.latent_scale.is_finite());
    assert!((0.05..=20.0).contains(&sum_uncached.latent_scale));
    assert!((sum_uncached.latent_scale - 1.0).abs() > 1e-3);
    assert_eq!(
        tr_uncached.meta().vae.latent_scale.to_bits(),
        tr_uncached.ema_model().unwrap().config().latent_scale.to_bits()
    );

    let (best_loaded, best_meta) = load_world_vae(dir.join("uncached/weights/vae_best.folo")).unwrap();
    let (last_loaded, last_meta) = load_world_vae(dir.join("uncached/weights/vae_last.folo")).unwrap();
    assert_eq!(best_meta.vae.latent_scale.to_bits(), sum_uncached.latent_scale.to_bits());
    assert!((0.05..=20.0).contains(&last_meta.vae.latent_scale));
    let best_in_mem = tr_uncached.into_best_model();
    {
        let _g = no_grad();
        let std_best = global_std_f64(&best_loaded.encode(&all_frames).unwrap());
        let std_last = global_std_f64(&last_loaded.encode(&all_frames).unwrap());
        let std_mem = global_std_f64(&best_in_mem.encode(&all_frames).unwrap());
        assert!((std_best - 1.0).abs() < 1e-3, "best.folo scaled latent std = {std_best}");
        assert!((std_last - 1.0).abs() < 1e-3, "last.folo scaled latent std = {std_last}");
        assert!((std_mem - 1.0).abs() < 1e-3, "into_best_model scaled latent std = {std_mem}");
    }

    // 3. Cached run (`cache_ram: true`): bit-exact parity, frame-only (succeeds even when
    //    `get_transitions` errors), and each training frame decoded exactly once across all epochs + calibration.
    let counting = Arc::new(CountingWorldDataset {
        inner: train_raw.clone(),
        frame_reads: AtomicUsize::new(0),
        fail_transitions: true,
        stop_at_read: None,
    });
    let cached_cfg =
        WorldVaeTrainConfig { cache_ram: true, save_dir: Some(dir.join("cached")), ..base_cfg.clone() };
    let mut tr_cached = WorldVaeTrainer::new(cached_cfg, counting.clone(), Some(val_ds)).unwrap();
    let sum_cached = tr_cached.train().unwrap();
    assert_eq!(
        counting.frame_reads.load(Ordering::Relaxed),
        total_frames,
        "cache_ram must decode each training frame exactly once across all epochs + calibration"
    );
    assert_eq!(sum_cached.final_train_loss.to_bits(), sum_uncached.final_train_loss.to_bits());
    assert_eq!(sum_cached.latent_scale.to_bits(), sum_uncached.latent_scale.to_bits());
    let (cached_best, cached_meta) = load_world_vae(dir.join("cached/weights/vae_best.folo")).unwrap();
    assert_eq!(cached_meta, best_meta);
    assert_eq!(state_bits(&cached_best), state_bits(&best_loaded));

    // 4. Opt-out `calibrate_latent_scale: false` preserves configured latent_scale = 1.0.
    let nocal_cfg = WorldVaeTrainConfig {
        epochs: 1,
        calibrate_latent_scale: false,
        save_dir: Some(dir.join("nocal")),
        ..base_cfg.clone()
    };
    let mut tr_nocal = WorldVaeTrainer::new(nocal_cfg, train_raw.clone(), None).unwrap();
    let sum_nocal = tr_nocal.train().unwrap();
    assert_eq!(sum_nocal.latent_scale, 1.0);
    assert_eq!(
        inspect_world_vae_meta(dir.join("nocal/weights/vae_best.folo")).unwrap().vae.latent_scale,
        1.0
    );

    // 5. Calibration clamps extremes into [0.05, 20.0] and leaves scale unchanged on constant or NaN `mu`.
    let mut tr_clamp = WorldVaeTrainer::new(
        WorldVaeTrainConfig { use_ema: false, save_dir: None, ..base_cfg },
        train_raw,
        None,
    )
    .unwrap();
    {
        let _g = no_grad();
        let (_, w) =
            tr_clamp.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap();
        w.mul_scalar_assign(1e-4).unwrap();
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 20.0);
    {
        let _g = no_grad();
        let (_, w) =
            tr_clamp.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap();
        w.mul_scalar_assign(1e7).unwrap();
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 0.05);
    // Degenerate zero-variance `mu` (both weight and bias zeroed) -> keeps existing scale 0.05 unchanged.
    {
        let _g = no_grad();
        for (n, p) in tr_clamp.model().named_parameters() {
            if n == "enc.out.weight" || n == "enc.out.bias" {
                p.mul_scalar_assign(0.0).unwrap();
            }
        }
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 0.05);
    // Non-finite `mu` -> keeps existing scale 0.05 unchanged.
    {
        let _g = no_grad();
        let (_, w) =
            tr_clamp.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap();
        w.copy_from(&Tensor::full(w.dims(), f32::NAN)).unwrap();
    }
    assert_eq!(tr_clamp.calibrate_latent_scale().unwrap(), 0.05);
}

#[test]
fn vae_trainer_preserves_earlier_best_checkpoint_and_respects_stop_during_calibration() {
    let dir = TestDir::new("world-vae-best-and-stop");
    let train_raw = synth_arena_dataset(3, 4, [32, 32], 321);
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);

    // 1. Force `best_epoch == Some(1) < epochs_completed == 3`: capture epoch-1 best weights during
    //    the epoch-1 callback and prove finalization preserves those exact bits while calibrating scale.
    let shifting_val: Arc<dyn WorldDataset> = Arc::new(ShiftingValDataset {
        action_space: train_raw.action_space.clone(),
        resolution: [32, 32],
        frames_per_ep: 2,
        reads: AtomicUsize::new(0),
    });
    let earlier_dir = dir.join("earlier_best");
    let captured_ep1_best = Arc::new(Mutex::new(None::<Vec<(String, Vec<u32>)>>));
    let cap_sink = captured_ep1_best.clone();
    let best_path_cb = earlier_dir.join("weights/vae_best.folo");

    let cfg = WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs: 3,
        batch_size: 5,
        lr0: 3e-3,
        use_ema: true,
        seed: 91,
        device: Device::Cpu,
        eval_every: 1,
        eval_max_batches: 4,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        cache_ram: false,
        save_dir: Some(earlier_dir.clone()),
        ..WorldVaeTrainConfig::default()
    };
    let mut tr = WorldVaeTrainer::new(cfg.clone(), train_raw.clone(), Some(shifting_val))
        .unwrap()
        .with_event_callback(move |ev| {
            if ev.epoch == 1 {
                let (m, meta) = load_world_vae(&best_path_cb).unwrap();
                assert_eq!(meta.vae.latent_scale, 1.0);
                *cap_sink.lock().unwrap() = Some(state_bits(&m));
            }
        });
    let sum = tr.train().unwrap();
    assert_eq!(sum.epochs_completed, 3);
    assert_eq!(sum.best_epoch, Some(1), "ShiftingValDataset must pin best_epoch to 1");

    let ep1_bits = captured_ep1_best.lock().unwrap().clone().expect("captured epoch-1 best");
    let (final_best, final_best_meta) = load_world_vae(earlier_dir.join("weights/vae_best.folo")).unwrap();
    let (final_last, _) = load_world_vae(earlier_dir.join("weights/vae_last.folo")).unwrap();
    assert_eq!(
        state_bits(&final_best),
        ep1_bits,
        "finalization must preserve earlier best_epoch weights rather than overwriting with final EMA"
    );
    assert_ne!(state_bits(&final_best), state_bits(&final_last));
    assert_eq!(final_best_meta.vae.latent_scale.to_bits(), sum.latent_scale.to_bits());
    assert!((sum.latent_scale - 1.0).abs() > 1e-3);
    {
        let _g = no_grad();
        let std_best = global_std_f64(&final_best.encode(&all_frames).unwrap());
        let std_last = global_std_f64(&final_last.encode(&all_frames).unwrap());
        assert!((std_best - 1.0).abs() < 1e-3, "earlier best scaled std = {std_best}");
        assert!((std_last - 1.0).abs() < 1e-3, "final last scaled std = {std_last}");
    }

    // 2. Mid-epoch stop after epoch 1: no calibration scans run, `stopped == true`, and epoch-1
    //    `vae_last.folo` / `vae_best.folo` remain untouched.
    let mid_dir = dir.join("stop_mid_epoch");
    let mid_stop = Arc::new(AtomicBool::new(false));
    let mid_ds = Arc::new(CountingWorldDataset {
        inner: train_raw.clone(),
        frame_reads: AtomicUsize::new(0),
        fail_transitions: false,
        stop_at_read: Some((total_frames + 1, mid_stop.clone())),
    });
    let ep1_snap = Arc::new(Mutex::new(None::<(Vec<(String, Vec<u32>)>, Vec<(String, Vec<u32>)>)>));
    let ep1_snap_cb = ep1_snap.clone();
    let mid_dir_cb = mid_dir.clone();
    let mut tr_mid = WorldVaeTrainer::new(
        WorldVaeTrainConfig { epochs: 3, batch_size: 3, save_dir: Some(mid_dir.clone()), ..cfg.clone() },
        mid_ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(mid_stop)
    .with_event_callback(move |ev| {
        if ev.epoch == 1 {
            let (last, _) = load_world_vae(mid_dir_cb.join("weights/vae_last.folo")).unwrap();
            let (best, _) = load_world_vae(mid_dir_cb.join("weights/vae_best.folo")).unwrap();
            *ep1_snap_cb.lock().unwrap() = Some((state_bits(&last), state_bits(&best)));
        }
    });
    let mid_sum = tr_mid.train().unwrap();
    assert!(mid_sum.stopped);
    assert_eq!(mid_sum.epochs_completed, 1);
    assert_eq!(mid_sum.latent_scale, 1.0);
    assert!(
        mid_ds.frame_reads.load(Ordering::Relaxed) <= total_frames + 3,
        "mid-epoch stop must not scan calibration passes (reads={})",
        mid_ds.frame_reads.load(Ordering::Relaxed)
    );
    let (ep1_last_bits, ep1_best_bits) = ep1_snap.lock().unwrap().clone().unwrap();
    assert_eq!(state_bits(&load_world_vae(mid_dir.join("weights/vae_last.folo")).unwrap().0), ep1_last_bits);
    assert_eq!(state_bits(&load_world_vae(mid_dir.join("weights/vae_best.folo")).unwrap().0), ep1_best_bits);

    // 3. Stop triggered partway through final calibration: aborts between calibration batches,
    //    reports `stopped == true`, and preserves the completed-epoch checkpoints untouched.
    let cal_dir = dir.join("stop_during_cal");
    let cal_stop = Arc::new(AtomicBool::new(false));
    let cal_ds = Arc::new(CountingWorldDataset {
        inner: train_raw,
        frame_reads: AtomicUsize::new(0),
        fail_transitions: false,
        // Epoch 1 reads `total_frames`; calibration batch 0 reads 3 more frames and flips `cal_stop`.
        stop_at_read: Some((total_frames + 1, cal_stop.clone())),
    });
    let cal_snap = Arc::new(Mutex::new(None::<(Vec<(String, Vec<u32>)>, Vec<(String, Vec<u32>)>)>));
    let cal_snap_cb = cal_snap.clone();
    let cal_dir_cb = cal_dir.clone();
    let mut tr_cal = WorldVaeTrainer::new(
        WorldVaeTrainConfig { epochs: 1, batch_size: 3, save_dir: Some(cal_dir.clone()), ..cfg },
        cal_ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(cal_stop)
    .with_event_callback(move |ev| {
        if ev.epoch == 1 {
            let (last, _) = load_world_vae(cal_dir_cb.join("weights/vae_last.folo")).unwrap();
            let (best, _) = load_world_vae(cal_dir_cb.join("weights/vae_best.folo")).unwrap();
            *cal_snap_cb.lock().unwrap() = Some((state_bits(&last), state_bits(&best)));
        }
    });
    let cal_sum = tr_cal.train().unwrap();
    assert!(cal_sum.stopped, "stop during calibration must report stopped = true");
    assert_eq!(cal_sum.epochs_completed, 1);
    assert_eq!(cal_sum.latent_scale, 1.0);
    assert!(
        cal_ds.frame_reads.load(Ordering::Relaxed) <= total_frames + 3,
        "calibration must abort on next batch after stop (reads={})",
        cal_ds.frame_reads.load(Ordering::Relaxed)
    );
    let (cal_last_bits, cal_best_bits) = cal_snap.lock().unwrap().clone().unwrap();
    let (disk_last, disk_last_meta) = load_world_vae(cal_dir.join("weights/vae_last.folo")).unwrap();
    let (disk_best, disk_best_meta) = load_world_vae(cal_dir.join("weights/vae_best.folo")).unwrap();
    assert_eq!(state_bits(&disk_last), cal_last_bits);
    assert_eq!(state_bits(&disk_best), cal_best_bits);
    assert_eq!(disk_last_meta.vae.latent_scale, 1.0);
    assert_eq!(disk_best_meta.vae.latent_scale, 1.0);
}
