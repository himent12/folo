//! Regression tests for [`WorldVaeTrainer`]: `latent_scale` calibration, earlier-best checkpoint
//! preservation, degenerate/NaN `mu` fallbacks, cooperative stop handling, `WorldVaeEpochEvent`,
//! and frame-only `WorldRamCache` parity.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::{Device, Tensor};
use folo_data::world::{ActionSpace, EpisodeTransitions, InMemoryWorldDataset, WorldDataset};
use folo_data::{DataError, Image, Split};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    SpatialCodec, WorldVae, WorldVaeEpochEvent, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer,
    inspect_world_vae_meta, load_world_vae,
};

use crate::common::*;
use crate::train_vae;

struct TestWorldDataset {
    inner: Arc<InMemoryWorldDataset>,
    frame_reads: AtomicUsize,
    fail_transitions: bool,
    stop_at_read: Option<(usize, Arc<AtomicBool>)>,
    shift_after: Option<usize>,
}

impl TestWorldDataset {
    fn new(inner: Arc<InMemoryWorldDataset>) -> Self {
        Self {
            inner,
            frame_reads: AtomicUsize::new(0),
            fail_transitions: false,
            stop_at_read: None,
            shift_after: None,
        }
    }
}

macro_rules! fwd {
    ($($fn:ident($($a:ident: $t:ty),*) -> $r:ty;)*) => {
        $(fn $fn(&self, $($a: $t),*) -> $r { self.inner.$fn($($a),*) })*
    };
}

impl WorldDataset for TestWorldDataset {
    fwd! {
        len() -> usize;
        split() -> Split;
        action_space() -> &ActionSpace;
        fps() -> f32;
        resolution() -> [u32; 2];
        has_rewards() -> bool;
        has_dones() -> bool;
        episode_len(ep: usize) -> usize;
        episode_id(ep: usize) -> &str;
        episode_resolution(ep: usize) -> [u32; 2];
        get_meta_json(ep: usize) -> folo_data::Result<Option<String>>;
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        let prev = self.frame_reads.fetch_add(1, Ordering::Relaxed);
        if let Some(thr) = self.shift_after {
            let [w, h] = self.inner.resolution;
            return Ok(Image::new(w, h, if prev < thr { [128u8, 128, 128] } else { [0, 255, 0] }));
        }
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
}

fn dataset_frames_tensor(ds: &InMemoryWorldDataset) -> Tensor {
    let all: Vec<Image> = ds.episodes.iter().flat_map(|e| e.frames.iter().cloned()).collect();
    images_to_rgb01_tensor(&all, false, Device::Cpu)
}

fn load_pair(dir: &std::path::Path) -> ((WorldVae, WorldVaeMeta), (WorldVae, WorldVaeMeta)) {
    (
        load_world_vae(dir.join("weights/vae_best.folo")).unwrap(),
        load_world_vae(dir.join("weights/vae_last.folo")).unwrap(),
    )
}

#[test]
fn vae_trainer_scale_calibration_events_ram_cache_earlier_best_and_stop() {
    let dir = TestDir::new("world-vae-trainer-reg");
    let (train_raw, val_ds) = (arena_ds(3, 4, 32, 123), arena_ds(1, 3, 32, 456));
    let total_frames: usize = train_raw.episodes.iter().map(|e| e.frames.len()).sum();
    let all_frames = dataset_frames_tensor(&train_raw);
    let base = WorldVaeTrainConfig {
        batch_size: 5,
        calibrate_latent_scale: true,
        calibrate_max_batches: 0,
        cache_ram: false,
        save_dir: Some(dir.join("uncached")),
        ..tiny_vae_train_cfg(3)
    };

    let events = Arc::new(Mutex::new(Vec::<WorldVaeEpochEvent>::new()));
    let ev_sink = events.clone();
    let mut tr_u = WorldVaeTrainer::new(base.clone(), train_raw.clone(), Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| ev_sink.lock().unwrap().push(ev));
    let su = tr_u.train().unwrap();
    assert!(
        events.lock().unwrap().len() == 3
            && (0.05..=20.0).contains(&su.latent_scale)
            && (su.latent_scale - 1.0).abs() > 1e-3
    );

    let ((bl, bm), (ll, _)) = load_pair(&dir.join("uncached"));
    assert_eq!(bm.vae.latent_scale.to_bits(), su.latent_scale.to_bits());
    let bim = tr_u.into_best_model();
    folo_core::with_no_grad(|| {
        for m in [&bl, &ll, &bim] {
            assert!((global_std_f64(&m.encode(&all_frames).unwrap()) - 1.0).abs() < 1e-3);
        }
    });

    // RAM cache bit-exact parity & frame-only reading.
    let counting =
        Arc::new(TestWorldDataset { fail_transitions: true, ..TestWorldDataset::new(train_raw.clone()) });
    let sc = train_vae(
        WorldVaeTrainConfig { cache_ram: true, save_dir: Some(dir.join("cached")), ..base.clone() },
        counting.clone(),
        Some(val_ds),
    );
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

    // Calibrate disabled & degenerate/NaN mu clamp fallbacks.
    let s_nc = train_vae(
        WorldVaeTrainConfig {
            epochs: 1,
            calibrate_latent_scale: false,
            save_dir: Some(dir.join("nocal")),
            ..base.clone()
        },
        train_raw.clone(),
        None,
    );
    assert_eq!(
        (
            s_nc.latent_scale,
            inspect_world_vae_meta(dir.join("nocal/weights/vae_best.folo")).unwrap().vae.latent_scale
        ),
        (1.0, 1.0)
    );
    let mut tc = WorldVaeTrainer::new(
        WorldVaeTrainConfig { use_ema: false, save_dir: None, ..base.clone() },
        train_raw.clone(),
        None,
    )
    .unwrap();
    let enc_w = |t: &WorldVaeTrainer| {
        t.model().named_parameters().into_iter().find(|(n, _)| n == "enc.out.weight").unwrap().1
    };
    for (scale, want) in [(1e-4f32, 20.0f32), (1e7, 0.05)] {
        folo_core::with_no_grad(|| enc_w(&tc).mul_scalar_assign(scale).unwrap());
        assert_eq!(tc.calibrate_latent_scale().unwrap(), want);
    }
    folo_core::with_no_grad(|| enc_w(&tc).copy_from(&Tensor::full(enc_w(&tc).dims(), f32::NAN)).unwrap());
    assert_eq!(tc.calibrate_latent_scale().unwrap(), 0.05);

    // Earlier-best checkpoint preservation with post-hoc scale calibration.
    let val_shift: Arc<dyn WorldDataset> = Arc::new(TestWorldDataset {
        shift_after: Some(2),
        ..TestWorldDataset::new(record_env_dataset("arena", 32, 1, 1, 0, Split::Val))
    });
    let earlier_dir = dir.join("earlier_best");
    let cap = Arc::new(Mutex::new(None::<Vec<(String, Vec<u32>)>>));
    let (cap_cb, bp_cb) = (cap.clone(), earlier_dir.join("weights/vae_best.folo"));
    let sum = WorldVaeTrainer::new(
        WorldVaeTrainConfig { seed: 91, save_dir: Some(earlier_dir.clone()), ..base.clone() },
        train_raw.clone(),
        Some(val_shift),
    )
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
    let ((fb, fbm), (fl, _)) = load_pair(&earlier_dir);
    assert!(
        sum.best_epoch == Some(1)
            && state_bits(&fb) == cap.lock().unwrap().clone().unwrap()
            && state_bits(&fb) != state_bits(&fl)
            && fbm.vae.latent_scale.to_bits() == sum.latent_scale.to_bits()
    );

    // Cooperative stop flag aborts cleanly without mutating saved checkpoints.
    let (sdir, stop) = (dir.join("stop_mid"), Arc::new(AtomicBool::new(false)));
    let ds_stop = Arc::new(TestWorldDataset {
        stop_at_read: Some((total_frames + 1, stop.clone())),
        ..TestWorldDataset::new(train_raw)
    });
    let s = WorldVaeTrainer::new(
        WorldVaeTrainConfig { epochs: 3, batch_size: 3, save_dir: Some(sdir.clone()), ..base },
        ds_stop.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .train()
    .unwrap();
    assert!(
        s.stopped
            && s.epochs_completed == 1
            && s.latent_scale == 1.0
            && ds_stop.frame_reads.load(Ordering::Relaxed) <= total_frames + 3
    );
}
