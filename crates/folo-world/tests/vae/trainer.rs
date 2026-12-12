//! Regression tests for [`WorldVaeTrainer`]: `latent_scale` calibration, earlier-best checkpoint
//! preservation, degenerate/NaN `mu` fallbacks, cooperative stop handling, `WorldVaeEpochEvent`,
//! and frame-only `WorldRamCache` parity.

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

use crate::common::f32s;
use crate::{state_bits, synth_arena_dataset};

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

/// Returns mid-gray on first val pass and green later, pinning `best_epoch == Some(1)`.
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
    fn episode_len(&self, _: usize) -> usize {
        self.frames_per_ep
    }
    fn episode_id(&self, _: usize) -> &str {
        "val_0"
    }
    fn episode_resolution(&self, _: usize) -> [u32; 2] {
        self.resolution
    }
    fn get_frame(&self, _: usize, _: usize) -> folo_data::Result<Image> {
        let rgb = if self.reads.fetch_add(1, Ordering::Relaxed) < self.frames_per_ep {
            [128u8, 128, 128]
        } else {
            [0, 255, 0]
        };
        let [w, h] = self.resolution;
        Ok(Image { width: w, height: h, data: rgb.into_iter().cycle().take((w * h * 3) as usize).collect() })
    }
    fn get_transitions(&self, _: usize) -> folo_data::Result<EpisodeTransitions> {
        Ok(EpisodeTransitions {
            actions_discrete: vec![0; self.frames_per_ep - 1],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        })
    }
    fn get_meta_json(&self, _: usize) -> folo_data::Result<Option<String>> {
        Ok(None)
    }
}

fn dataset_frames_tensor(ds: &InMemoryWorldDataset) -> Tensor {
    let [w, h] = ds.resolution;
    let (hw, mut all, mut n) = ((w * h) as usize, Vec::new(), 0usize);
    for ep in &ds.episodes {
        for img in &ep.frames {
            n += 1;
            let base = all.len();
            all.resize(base + 3 * hw, 0.0f32);
            for p in 0..hw {
                for c in 0..3 {
                    all[base + c * hw + p] = (img.data[p * 3 + c] as f32) / 255.0;
                }
            }
        }
    }
    Tensor::from_vec(all, [n, 3, h as usize, w as usize]).unwrap()
}

fn global_std_f64(t: &Tensor) -> f64 {
    let vals = f32s(t);
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    (vals.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt()
}

#[test]
fn vae_trainer_scale_calibration_epoch_events_and_ram_cache_parity() {
    let dir = TestDir::new("world-vae-scale-events-cache");
    let legacy: WorldVaeTrainConfig = serde_json::from_str("{}").unwrap();
    assert!(legacy.calibrate_latent_scale && legacy.calibrate_max_batches == 16 && !legacy.cache_ram);
    let div_ev = WorldVaeEpochEvent {
        epoch: 1,
        epochs: 3,
        train_loss: None,
        train_psnr: None,
        val_psnr: None,
        duration_s: 0.25,
    };
    let ej = serde_json::to_string(&div_ev).unwrap();
    assert!(
        ej.contains("\"train_loss\":null")
            && serde_json::from_str::<WorldVaeEpochEvent>(&ej).unwrap() == div_ev
    );

    let (train_raw, val_ds) = (synth_arena_dataset(3, 4, 32, 123), synth_arena_dataset(1, 3, 32, 456));
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);

    let base = WorldVaeTrainConfig {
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

    let events = Arc::new(Mutex::new(Vec::<WorldVaeEpochEvent>::new()));
    let ev_sink = events.clone();
    let mut tr_u = WorldVaeTrainer::new(base.clone(), train_raw.clone(), Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| ev_sink.lock().unwrap().push(ev));
    let su = tr_u.train().unwrap();
    let rec = events.lock().unwrap();
    assert_eq!(rec.len(), 3);
    for (i, ev) in rec.iter().enumerate() {
        assert!(
            ev.epoch == (i + 1) as u32
                && ev.epochs == 3
                && ev.train_loss.is_some_and(f32::is_finite)
                && ev.val_psnr.is_some_and(f32::is_finite)
                && ev.duration_s >= 0.0
        );
        let rt: WorldVaeEpochEvent = serde_json::from_str(&serde_json::to_string(ev).unwrap()).unwrap();
        assert!(
            (rt.epoch, rt.train_loss, rt.val_psnr) == (ev.epoch, ev.train_loss, ev.val_psnr)
                && (rt.duration_s - ev.duration_s).abs() <= 1e-12
        );
    }
    assert!((0.05..=20.0).contains(&su.latent_scale) && (su.latent_scale - 1.0).abs() > 1e-3);
    assert_eq!(
        tr_u.meta().vae.latent_scale.to_bits(),
        tr_u.ema_model().unwrap().config().latent_scale.to_bits()
    );

    let ((bl, bm), (ll, lm)) = (
        load_world_vae(dir.join("uncached/weights/vae_best.folo")).unwrap(),
        load_world_vae(dir.join("uncached/weights/vae_last.folo")).unwrap(),
    );
    assert!(
        bm.vae.latent_scale.to_bits() == su.latent_scale.to_bits()
            && (0.05..=20.0).contains(&lm.vae.latent_scale)
    );
    let bim = tr_u.into_best_model();
    {
        let _g = no_grad();
        for m in [&bl, &ll, &bim] {
            assert!((global_std_f64(&m.encode(&all_frames).unwrap()) - 1.0).abs() < 1e-3);
        }
    }

    // cache_ram: bit-exact parity, frame-only (succeeds when get_transitions errors), reads each frame once.
    let counting = Arc::new(CountingWorldDataset {
        inner: train_raw.clone(),
        frame_reads: AtomicUsize::new(0),
        fail_transitions: true,
        stop_at_read: None,
    });
    let sc = WorldVaeTrainer::new(
        WorldVaeTrainConfig { cache_ram: true, save_dir: Some(dir.join("cached")), ..base.clone() },
        counting.clone(),
        Some(val_ds),
    )
    .unwrap()
    .train()
    .unwrap();
    assert_eq!(
        (
            counting.frame_reads.load(Ordering::Relaxed),
            sc.final_train_loss.to_bits(),
            sc.latent_scale.to_bits()
        ),
        (total_frames, su.final_train_loss.to_bits(), su.latent_scale.to_bits())
    );
    let (cb, cm) = load_world_vae(dir.join("cached/weights/vae_best.folo")).unwrap();
    assert_eq!((cm, state_bits(&cb)), (bm, state_bits(&bl)));

    // Opt-out calibration + extreme clamping / zero-var / NaN fallbacks.
    let s_nc = WorldVaeTrainer::new(
        WorldVaeTrainConfig {
            epochs: 1,
            calibrate_latent_scale: false,
            save_dir: Some(dir.join("nocal")),
            ..base.clone()
        },
        train_raw.clone(),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    assert_eq!(
        (
            s_nc.latent_scale,
            inspect_world_vae_meta(dir.join("nocal/weights/vae_best.folo")).unwrap().vae.latent_scale
        ),
        (1.0, 1.0)
    );

    let mut tc =
        WorldVaeTrainer::new(WorldVaeTrainConfig { use_ema: false, save_dir: None, ..base }, train_raw, None)
            .unwrap();
    let enc_w = |t: &WorldVaeTrainer| {
        t.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap().1
    };
    {
        let _g = no_grad();
        enc_w(&tc).mul_scalar_assign(1e-4).unwrap();
    }
    assert_eq!(tc.calibrate_latent_scale().unwrap(), 20.0);
    {
        let _g = no_grad();
        enc_w(&tc).mul_scalar_assign(1e7).unwrap();
    }
    assert_eq!(tc.calibrate_latent_scale().unwrap(), 0.05);
    {
        let _g = no_grad();
        for (n, p) in tc.model().named_parameters() {
            if n == "enc.out.weight" || n == "enc.out.bias" {
                p.mul_scalar_assign(0.0).unwrap();
            }
        }
    }
    assert_eq!(tc.calibrate_latent_scale().unwrap(), 0.05);
    {
        let _g = no_grad();
        let w = enc_w(&tc);
        w.copy_from(&Tensor::full(w.dims(), f32::NAN)).unwrap();
    }
    assert_eq!(tc.calibrate_latent_scale().unwrap(), 0.05);
}

#[test]
fn vae_trainer_preserves_earlier_best_and_respects_stop_flags() {
    let dir = TestDir::new("world-vae-best-and-stop");
    let train_raw = synth_arena_dataset(3, 4, 32, 321);
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);

    // 1. Earlier best_epoch=1 preserved on disk while calibrating latent_scale.
    let val: Arc<dyn WorldDataset> = Arc::new(ShiftingValDataset {
        action_space: train_raw.action_space.clone(),
        resolution: [32, 32],
        frames_per_ep: 2,
        reads: AtomicUsize::new(0),
    });
    let earlier_dir = dir.join("earlier_best");
    let cap = Arc::new(Mutex::new(None::<Vec<(String, Vec<u32>)>>));
    let (cap_cb, bp_cb) = (cap.clone(), earlier_dir.join("weights/vae_best.folo"));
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
    let sum = WorldVaeTrainer::new(cfg.clone(), train_raw.clone(), Some(val))
        .unwrap()
        .with_event_callback(move |ev| {
            if ev.epoch == 1 {
                let (m, meta) = load_world_vae(&bp_cb).unwrap();
                assert_eq!(meta.vae.latent_scale, 1.0);
                *cap_cb.lock().unwrap() = Some(state_bits(&m));
            }
        })
        .train()
        .unwrap();
    assert_eq!((sum.epochs_completed, sum.best_epoch), (3, Some(1)));
    let ((fb, fbm), (fl, _)) = (
        load_world_vae(earlier_dir.join("weights/vae_best.folo")).unwrap(),
        load_world_vae(earlier_dir.join("weights/vae_last.folo")).unwrap(),
    );
    assert_eq!(state_bits(&fb), cap.lock().unwrap().clone().unwrap());
    assert!(
        state_bits(&fb) != state_bits(&fl) && fbm.vae.latent_scale.to_bits() == sum.latent_scale.to_bits()
    );
    {
        let _g = no_grad();
        assert!(
            (global_std_f64(&fb.encode(&all_frames).unwrap()) - 1.0).abs() < 1e-3
                && (global_std_f64(&fl.encode(&all_frames).unwrap()) - 1.0).abs() < 1e-3
        );
    }

    // 2. Stop triggered mid-epoch (epochs=3) AND partway through final calibration (epochs=1).
    for (tag, epochs) in [("stop_mid", 3u32), ("stop_cal", 1)] {
        let sdir = dir.join(tag);
        let stop = Arc::new(AtomicBool::new(false));
        let ds = Arc::new(CountingWorldDataset {
            inner: train_raw.clone(),
            frame_reads: AtomicUsize::new(0),
            fail_transitions: false,
            stop_at_read: Some((total_frames + 1, stop.clone())),
        });
        let snap = Arc::new(Mutex::new(None::<(Vec<(String, Vec<u32>)>, Vec<(String, Vec<u32>)>)>));
        let (scb, dcb) = (snap.clone(), sdir.clone());
        let s = WorldVaeTrainer::new(
            WorldVaeTrainConfig { epochs, batch_size: 3, save_dir: Some(sdir.clone()), ..cfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap()
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if ev.epoch == 1 {
                *scb.lock().unwrap() = Some((
                    state_bits(&load_world_vae(dcb.join("weights/vae_last.folo")).unwrap().0),
                    state_bits(&load_world_vae(dcb.join("weights/vae_best.folo")).unwrap().0),
                ));
            }
        })
        .train()
        .unwrap();
        assert!(
            s.stopped
                && s.epochs_completed == 1
                && s.latent_scale == 1.0
                && ds.frame_reads.load(Ordering::Relaxed) <= total_frames + 3,
            "{tag}"
        );
        let (lbits, bbits) = snap.lock().unwrap().clone().unwrap();
        let ((dl, dlm), (db, dbm)) = (
            load_world_vae(sdir.join("weights/vae_last.folo")).unwrap(),
            load_world_vae(sdir.join("weights/vae_best.folo")).unwrap(),
        );
        assert_eq!(
            (state_bits(&dl), state_bits(&db), dlm.vae.latent_scale, dbm.vae.latent_scale),
            (lbits, bbits, 1.0, 1.0)
        );
    }
}
