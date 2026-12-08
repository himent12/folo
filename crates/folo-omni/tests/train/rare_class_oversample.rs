//! Integration tests for `OmniTrainConfig::rare_class_oversample`, `SequenceLoader` rare-class
//! window oversampling (minority boost, strided gap-frame exclusion, `Split::Train`-only guard,
//! worker determinism, `max(term, rare)` cap), and `OmniTrainer` (`batches_per_epoch`, `run_steps`
//! with `grad_accum_steps` + Self-Forcing, and bit-exact checkpoint resume).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeTransitions, FrameBox, FrameNormalize, SequenceLoader,
    SequenceLoaderConfig, StartPadding, WindowSampling, WorldBoxSidecar, WorldDataset,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

struct ImbalancedWorldDataset {
    split: Split,
    episodes: Vec<(String, usize)>,
    sidecar: WorldBoxSidecar,
    action_space: ActionSpace,
}

impl ImbalancedWorldDataset {
    fn new(
        num_episodes: usize,
        ep_len: usize,
        classes: Vec<String>,
        boxes_fn: impl Fn(usize, usize) -> Vec<FrameBox>,
    ) -> Self {
        Self::with_split(Split::Train, num_episodes, ep_len, classes, boxes_fn)
    }

    fn with_split(
        split: Split,
        num_episodes: usize,
        ep_len: usize,
        classes: Vec<String>,
        boxes_fn: impl Fn(usize, usize) -> Vec<FrameBox>,
    ) -> Self {
        let mut episodes = Vec::with_capacity(num_episodes);
        let mut ep_map = BTreeMap::new();
        for ep in 0..num_episodes {
            let id = format!("ep_{ep:03}");
            let frames: Vec<Vec<FrameBox>> = (0..ep_len).map(|fi| boxes_fn(ep, fi)).collect();
            episodes.push((id.clone(), ep_len));
            ep_map.insert(id, frames);
        }
        Self {
            split,
            episodes,
            sidecar: WorldBoxSidecar { classes, episodes: ep_map },
            action_space: ActionSpace::Discrete { names: (0..4).map(|i| format!("act_{i}")).collect() },
        }
    }
}

impl WorldDataset for ImbalancedWorldDataset {
    fn split(&self) -> Split {
        self.split
    }
    fn len(&self) -> usize {
        self.episodes.len()
    }
    fn episode_id(&self, ep: usize) -> &str {
        &self.episodes[ep].0
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.episodes[ep].1
    }
    fn resolution(&self) -> [u32; 2] {
        [32, 32]
    }
    fn fps(&self) -> f32 {
        4.0
    }
    fn episode_resolution(&self, _ep: usize) -> [u32; 2] {
        [32, 32]
    }
    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }
    fn has_rewards(&self) -> bool {
        false
    }
    fn has_dones(&self) -> bool {
        false
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
        let v = ((ep * 17 + frame * 31) % 251) as u8;
        let data = vec![v; 32 * 32 * 3];
        Image::from_raw(32, 32, data)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        let steps = self.episodes[ep].1.saturating_sub(1);
        Ok(EpisodeTransitions {
            actions_discrete: vec![0u32; steps],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: Some(vec![DoneFlag::Running; steps]),
        })
    }
    fn get_meta_json(&self, _ep: usize) -> folo_data::Result<Option<String>> {
        Ok(None)
    }
    fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
        Ok(Some(self.sidecar.clone()))
    }
}

fn mk_box(class_id: u32) -> FrameBox {
    FrameBox { class_id, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }
}

fn tensor_bits(m: &dyn Module) -> BTreeMap<String, Vec<u32>> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

#[test]
fn rare_class_oversample_config_validation_and_serde_defaults() {
    let mcfg = tiny_arena_model_cfg(2, 0);

    // Default is 1 (disabled).
    let def = OmniTrainConfig::default();
    assert_eq!(def.rare_class_oversample, 1);
    def.validate(&mcfg).unwrap();

    // Omitting `rare_class_oversample` from legacy JSON defaults to 1.
    let from_empty: OmniTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(from_empty.rare_class_oversample, 1);

    // Explicit value round-trips cleanly.
    let custom = OmniTrainConfig { rare_class_oversample: 6, ..def.clone() };
    custom.validate(&mcfg).unwrap();
    let json = serde_json::to_string(&custom).unwrap();
    let back: OmniTrainConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back.rare_class_oversample, 6);

    // Valid endpoints 1 and 16 pass; 0, 17, usize::MAX fail.
    for ok in [1usize, 2, 16] {
        let c = OmniTrainConfig { rare_class_oversample: ok, ..def.clone() };
        assert!(c.validate(&mcfg).is_ok(), "rare_class_oversample={ok} should validate");
    }
    for bad in [0usize, 17, usize::MAX] {
        let c = OmniTrainConfig { rare_class_oversample: bad, ..def.clone() };
        assert!(c.validate(&mcfg).is_err(), "rare_class_oversample={bad} must be rejected");
    }
}

#[test]
fn rare_class_oversample_boosts_minority_windows_deterministically() {
    // 10 episodes x 8 frames:
    // - class 0 ("vehicle"): present in every frame (80 boxes total)
    // - class 1 ("cyclist"): episodes 2..7, frames 0..6 (5 * 6 = 30 boxes -> floor(80/30) = 2)
    // - class 2 ("pedestrian"): episode 0 frame 4 & episode 1 frame 4 (2 boxes -> floor(80/2) = 40 -> capped to 4)
    let ds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDataset::new(
        10,
        8,
        vec!["vehicle".into(), "cyclist".into(), "pedestrian".into()],
        |ep, fi| {
            let mut out = vec![mk_box(0)];
            if (2..7).contains(&ep) && fi < 6 {
                out.push(mk_box(1));
            }
            if (ep == 0 || ep == 1) && fi == 4 {
                out.push(mk_box(2));
            }
            out
        },
    ));

    // Invalid SequenceLoader rare_class_oversample values rejected cleanly.
    for bad in [0usize, 17, usize::MAX] {
        assert!(
            SequenceLoader::new(
                ds.clone(),
                SequenceLoaderConfig {
                    size: [32, 32],
                    load_boxes: true,
                    rare_class_oversample: bad,
                    ..SequenceLoaderConfig::default()
                },
            )
            .is_err(),
            "SequenceLoader must reject rare_class_oversample={bad}"
        );
    }

    let base_cfg = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 2,
        rollout_len: 1,
        frame_stride: 1,
        size: [32, 32],
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        normalize: FrameNormalize::NegOneToOne,
        workers: 0,
        shuffle: true,
        drop_last: false,
        seed: 77,
        terminal_oversample: 1,
        rare_class_oversample: 1,
        load_boxes: true,
        ..SequenceLoaderConfig::default()
    };

    let l1 = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
    // 10 episodes * 7 valid c_last (0..=6) = 70 base windows.
    assert_eq!(l1.windows_per_epoch(), 70);

    let os_cfg = SequenceLoaderConfig { rare_class_oversample: 4, ..base_cfg.clone() };
    let l4_a = SequenceLoader::new(ds.clone(), os_cfg.clone()).unwrap();
    let l4_b = SequenceLoader::new(ds.clone(), os_cfg.clone()).unwrap();
    let l4_par = SequenceLoader::new(ds.clone(), SequenceLoaderConfig { workers: 4, ..os_cfg }).unwrap();

    // Count how often windows containing pedestrian (class 2) vs cyclist-only appear across epoch 0.
    let count_class_windows = |loader: &SequenceLoader| -> (usize, usize, usize) {
        let (mut total, mut ped_wins, mut cyc_only_wins) = (0usize, 0usize, 0usize);
        for batch in loader.epoch(0) {
            let b = batch.unwrap();
            let fb = b.frame_boxes.as_ref().unwrap();
            for win in fb {
                total += 1;
                // Supervised slots for context_len=2, rollout_len=1 are slots 1 (c_last) and 2 (c_last+1).
                let has_cls = |cid: u32| win[1].iter().chain(&win[2]).any(|box_| box_.class_id == cid);
                if has_cls(2) {
                    ped_wins += 1;
                } else if has_cls(1) {
                    cyc_only_wins += 1;
                }
            }
        }
        (total, ped_wins, cyc_only_wins)
    };

    let (tot1, ped1, cyc1) = count_class_windows(&l1);
    let (tot4, ped4, cyc4) = count_class_windows(&l4_a);

    assert_eq!(tot1, 70);
    assert_eq!(ped1, 4);
    assert_eq!(ped4, ped1 * 4, "pedestrian windows must be oversampled exactly 4x");
    assert_eq!(cyc4, cyc1 * 2, "cyclist windows (count=30 vs max=80 -> 80/30=2) must be oversampled 2x");
    assert!(tot4 > tot1);

    // Determinism across repeated runs and across workers=0 vs workers=4.
    let collect = |loader: &SequenceLoader| -> Vec<_> { loader.epoch(2).map(|r| r.unwrap()).collect() };
    assert_eq!(collect(&l4_a), collect(&l4_b), "same seed must yield identical batches");
    assert_eq!(collect(&l4_a), collect(&l4_par), "workers=0 and workers=4 must yield bit-identical batches");

    // Validation and test splits must NEVER be oversampled even if a training config is reused.
    for non_train_split in [Split::Val, Split::Test] {
        let split_ds: Arc<dyn WorldDataset> = Arc::new(ImbalancedWorldDataset::with_split(
            non_train_split,
            4,
            6,
            vec!["veh".into(), "ped".into()],
            |ep, fi| {
                let mut v = vec![mk_box(0)];
                if ep == 0 && fi == 2 {
                    v.push(mk_box(1));
                }
                v
            },
        ));
        let l_base = SequenceLoader::new(split_ds.clone(), base_cfg.clone()).unwrap();
        let l_os = SequenceLoader::new(
            split_ds,
            SequenceLoaderConfig { rare_class_oversample: 8, ..base_cfg.clone() },
        )
        .unwrap();
        assert_eq!(
            l_base.windows_per_epoch(),
            l_os.windows_per_epoch(),
            "{non_train_split:?} split must never be oversampled by rare_class_oversample"
        );
    }

    // Strided gap-frame exclusion: 5-frame episode with stride=2, rollout_len=2, context_len=1,
    // RepeatFirst has a single window supervising frames {0, 2, 4}. Boxes on unreachable gap frames
    // {1, 3} must NOT affect class counts or repeat factors.
    let stride_ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDataset::new(1, 5, vec!["veh".into(), "ped".into()], |_ep, fi| match fi {
            // Supervised slots {0, 2, 4} are perfectly balanced (3 veh, 3 ped -> repeat must be 1).
            0 | 2 | 4 => vec![mk_box(0), mk_box(1)],
            // Unreachable gap frames {1, 3} carry 20 extra vehicle boxes that would skew repeats if counted!
            1 | 3 => (0..10).map(|_| mk_box(0)).collect(),
            _ => Vec::new(),
        }));
    let stride_cfg = SequenceLoaderConfig {
        context_len: 1,
        rollout_len: 2,
        frame_stride: 2,
        rare_class_oversample: 4,
        ..base_cfg.clone()
    };
    let stride_loader = SequenceLoader::new(stride_ds, stride_cfg).unwrap();
    assert_eq!(
        stride_loader.windows_per_epoch(),
        1,
        "unreachable gap frames (1, 3) under stride=2 must not inflate rare-class repeat factors"
    );

    // Balanced dataset: all classes have identical counts -> rare_class_oversample = 8 must be a no-op!
    let balanced: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDataset::new(4, 6, vec!["a".into(), "b".into(), "c".into()], |_, _| {
            vec![mk_box(0), mk_box(1), mk_box(2)]
        }));
    let lb1 = SequenceLoader::new(balanced.clone(), base_cfg.clone()).unwrap();
    let lb8 =
        SequenceLoader::new(balanced, SequenceLoaderConfig { rare_class_oversample: 8, ..base_cfg.clone() })
            .unwrap();
    assert_eq!(
        lb1.windows_per_epoch(),
        lb8.windows_per_epoch(),
        "balanced dataset must not oversample windows"
    );

    // Combined terminal_oversample + rare_class_oversample uses max(term, rare), never multiplying them.
    struct TermAndRareDs {
        inner: ImbalancedWorldDataset,
    }
    impl WorldDataset for TermAndRareDs {
        fn split(&self) -> Split {
            self.inner.split()
        }
        fn len(&self) -> usize {
            self.inner.len()
        }
        fn episode_id(&self, ep: usize) -> &str {
            self.inner.episode_id(ep)
        }
        fn episode_len(&self, ep: usize) -> usize {
            self.inner.episode_len(ep)
        }
        fn resolution(&self) -> [u32; 2] {
            self.inner.resolution()
        }
        fn fps(&self) -> f32 {
            self.inner.fps()
        }
        fn episode_resolution(&self, ep: usize) -> [u32; 2] {
            self.inner.episode_resolution(ep)
        }
        fn action_space(&self) -> &ActionSpace {
            self.inner.action_space()
        }
        fn has_rewards(&self) -> bool {
            false
        }
        fn has_dones(&self) -> bool {
            true
        }
        fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<Image> {
            self.inner.get_frame(ep, frame)
        }
        fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
            let mut tr = self.inner.get_transitions(ep)?;
            if ep == 0
                && let Some(ref mut d) = tr.dones
                && let Some(last) = d.last_mut()
            {
                *last = DoneFlag::Terminated;
            }
            Ok(tr)
        }
        fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
            self.inner.get_meta_json(ep)
        }
        fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
            self.inner.load_boxes()
        }
    }
    let tr_ds: Arc<dyn WorldDataset> = Arc::new(TermAndRareDs {
        inner: ImbalancedWorldDataset::new(2, 5, vec!["veh".into(), "ped".into()], |ep, fi| {
            let mut v = vec![mk_box(0)];
            if ep == 0 && fi == 4 {
                v.push(mk_box(1));
            }
            v
        }),
    });
    let combined = SequenceLoader::new(
        tr_ds,
        SequenceLoaderConfig { terminal_oversample: 3, rare_class_oversample: 5, ..base_cfg },
    )
    .unwrap();
    // Window (ep=0, c_last=3) is BOTH terminal (3x) and rare (5x) -> repeated max(3, 5) = 5x (+4 windows -> 12 total).
    assert_eq!(combined.windows_per_epoch(), 12);
}

#[test]
fn omni_trainer_rare_class_oversample_boosts_steps_resumes_bit_exactly_and_honors_run_steps() {
    let run_a = TestDir::new("omni-rare-os-a");
    let run_b = TestDir::new("omni-rare-os-b");

    // 4 episodes x 5 frames -> 16 base windows; class 1 appears only in ep 0 frame 2 (1 box vs 20 class 0 boxes).
    let ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDataset::new(4, 5, vec!["vehicle".into(), "pedestrian".into()], |ep, fi| {
            let mut out = vec![mk_box(0)];
            if ep == 0 && fi == 2 {
                out.push(mk_box(1));
            }
            out
        }));

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["vehicle".into(), "pedestrian".into()])
    .with_reward_done(false);

    let make_cfg = |rare_os: usize, epochs: u32| OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.5,
        use_ema: true,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        rare_class_oversample: rare_os,
        val_every: 0,
        seed: 42,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // 1. Compare batches/steps with rare_class_oversample=1 vs 4.
    let tr1 = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        ds.clone(),
        None,
        make_cfg(1, 2),
        None,
    )
    .unwrap();
    let mut tr4_a = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        ds.clone(),
        None,
        make_cfg(4, 2),
        Some(run_a.path().to_path_buf()),
    )
    .unwrap();
    // Base: 16 windows / 4 = 4 batches. Rare: 2 windows containing frame 2 (c_last=1,2) repeated 4x -> 22 windows / 4 = 6 batches.
    assert_eq!(tr1.batches_per_epoch(), 4);
    assert_eq!(tr4_a.batches_per_epoch(), 6);

    let sum_a = tr4_a.run(None, None).unwrap();
    assert_eq!(sum_a.steps_completed, 12);
    assert!(sum_a.final_train_loss.is_finite());

    // 2. Stop after epoch 1, resume bit-exactly for epoch 2, AND verify mismatching rare_class_oversample is rejected.
    let mut tr4_b1 = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap(),
        ds.clone(),
        None,
        make_cfg(4, 2),
        Some(run_b.path().to_path_buf()),
    )
    .unwrap();
    let stop1 = Arc::new(AtomicBool::new(false));
    let stop1_c = stop1.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 1 {
            stop1_c.store(true, Ordering::Release);
        }
    };
    let sum_b1 = tr4_b1.run(Some(stop1), Some(&mut cb)).unwrap();
    assert!(sum_b1.stopped && sum_b1.epochs_completed == 1);
    drop(tr4_b1);

    let ckpt = run_b.path().join("weights").join("last.folo");
    assert!(
        OmniTrainer::resume_with_config(&ckpt, make_cfg(1, 2), ds.clone(), None, None).is_err(),
        "resume must reject mismatched rare_class_oversample"
    );

    let mut tr4_b2 = OmniTrainer::resume(&ckpt, ds.clone(), None, Some(run_b.path().to_path_buf())).unwrap();
    let sum_b2 = tr4_b2.run(None, None).unwrap();
    assert_eq!(sum_b2.steps_completed, sum_a.steps_completed);
    assert_eq!(
        sum_b2.final_train_loss.total.to_bits(),
        sum_a.final_train_loss.total.to_bits(),
        "resumed rare_class_oversample run must be bit-identical"
    );
    assert_eq!(tensor_bits(tr4_a.model()), tensor_bits(tr4_b2.model()));

    // 3. `run_steps` honors `grad_accum_steps = 2` and Self-Forcing prefix identically to `train_epoch`:
    //    6 batches/epoch with grad_accum_steps=2 -> 3 optimizer steps/epoch. Running `run_steps(3)`
    //    must match a 1-epoch `train_epoch` run bit-for-bit!
    let ga_cfg = OmniTrainConfig {
        grad_accum_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_steps: 1,
        warmup_epochs: 0.0,
        self_forcing_ramp_epochs: 0,
        ..make_cfg(4, 1)
    };
    let mut tr_ep = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(9)).unwrap(),
        ds.clone(),
        None,
        ga_cfg.clone(),
        None,
    )
    .unwrap();
    let mut tr_st =
        OmniTrainer::new_world(FoloOmniModel::new(mcfg, &mut Rng::seed(9)).unwrap(), ds, None, ga_cfg, None)
            .unwrap();
    let ep_rep = tr_ep.train_epoch(0, None).unwrap().unwrap();
    let mut step_events = Vec::new();
    let mut on_step = |step_in_run: u64, total_opt: u64, applied: bool, _loss: &folo_omni::OmniLossValues| {
        step_events.push((step_in_run, total_opt, applied));
    };
    let st_out = tr_st.run_steps(3, None, Some(&mut on_step)).unwrap();
    assert_eq!(ep_rep.steps_completed, 3);
    assert_eq!(st_out.steps_taken, 3);
    assert_eq!(st_out.steps_skipped, 0);
    assert_eq!(st_out.steps_completed, 3);
    assert_eq!(st_out.epochs_completed, 1);
    assert_eq!(step_events, vec![(1, 1, true), (2, 2, true), (3, 3, true)]);
    assert_eq!(
        tensor_bits(tr_ep.model()),
        tensor_bits(tr_st.model()),
        "run_steps with grad_accum_steps=2 + Self-Forcing must match train_epoch bit-for-bit"
    );
    assert_eq!(ep_rep.steps_skipped, 0);

    // 3b. Skipped updates (non-finite loss) are accurately reported in both `run` and `run_steps`.
    let make_nan_model = || {
        let model = FoloOmniModel::new(
            OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                2,
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_class_names(vec!["vehicle".into(), "pedestrian".into()])
            .with_reward_done(false),
            &mut Rng::seed(11),
        )
        .unwrap();
        let _ng = folo_core::no_grad();
        let w = &model.encoder.stem_conv.conv.weight;
        let nan_t = folo_core::Tensor::from_vec(vec![f32::NAN; w.numel()], w.dims()).unwrap();
        w.copy_from(&nan_t).unwrap();
        model
    };
    let nan_ds: Arc<dyn WorldDataset> =
        Arc::new(ImbalancedWorldDataset::new(2, 4, vec!["vehicle".into(), "pedestrian".into()], |_, _| {
            vec![mk_box(0), mk_box(1)]
        }));
    let nan_cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 4,
        use_ema: false,
        val_every: 0,
        seed: 11,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut nan_ep_tr =
        OmniTrainer::new_world(make_nan_model(), nan_ds.clone(), None, nan_cfg.clone(), None).unwrap();
    let nan_sum = nan_ep_tr.run(None, None).unwrap();
    assert_eq!(nan_sum.steps_completed, 0);
    assert!(nan_sum.steps_skipped > 0, "epoch run must report skipped non-finite steps");
    assert_eq!(nan_sum.epoch_reports[0].steps_skipped, nan_sum.steps_skipped);

    let mut nan_st_tr = OmniTrainer::new_world(make_nan_model(), nan_ds, None, nan_cfg, None).unwrap();
    let mut saw_skipped = false;
    let mut nan_cb = |_s: u64, _tot: u64, applied: bool, _l: &folo_omni::OmniLossValues| {
        if !applied {
            saw_skipped = true;
        }
    };
    let nan_st = nan_st_tr.run_steps(1, None, Some(&mut nan_cb)).unwrap();
    assert_eq!(nan_st.steps_taken, 1);
    assert_eq!(nan_st.steps_skipped, 1);
    assert_eq!(nan_st.steps_completed, 0);
    assert!(saw_skipped, "run_steps callback must receive applied=false for skipped step");

    // 4. WorldSelfSupervised (no boxes) ignores rare_class_oversample > 1 cleanly with zero effect.
    let unboxed_dir = TestDir::new("omni-rare-os-unboxed");
    let unboxed_ds = make_arena_world_ds(&unboxed_dir, 2, 5, false, 99);
    let ss_mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let ss_tr1 = OmniTrainer::new_world(
        FoloOmniModel::new(ss_mcfg.clone(), &mut Rng::seed(8)).unwrap(),
        unboxed_ds.clone(),
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            epochs: 1,
            batch_size: 4,
            rare_class_oversample: 1,
            val_every: 0,
            ..OmniTrainConfig::default()
        },
        None,
    )
    .unwrap();
    let ss_tr4 = OmniTrainer::new_world(
        FoloOmniModel::new(ss_mcfg, &mut Rng::seed(8)).unwrap(),
        unboxed_ds,
        None,
        OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            epochs: 1,
            batch_size: 4,
            rare_class_oversample: 4,
            val_every: 0,
            ..OmniTrainConfig::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(ss_tr1.batches_per_epoch(), ss_tr4.batches_per_epoch());
}
