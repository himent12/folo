//! Integration tests for Rectified-Flow Self-Consistency / Shortcut distillation loss and
//! Diffusion Forcing per-frame context noise across `FlowObjective`, `FlowWorldModel`,
//! `DiTWorldModel`, `WorldTrainer` (pixel, BPTT, latent), resume, and GPU F16 AMP.

#[path = "common/mod.rs"]
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::{bits, copy_module_tensors, gpu};
use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, is_grad_enabled};
use folo_data::world::{ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Module, TensorKind};
use folo_test_support::TestDir;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver,
    Result, SampleConfig, VelocityOutput, WorldActionConfig, WorldCheckpointParts, WorldModel,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, apply_context_noise, resume_world_checkpoint, save_world_checkpoint,
};

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

fn synthetic_discrete_dataset(size: u32) -> Arc<InMemoryWorldDataset> {
    let episodes = [(0usize, 5usize), (1, 7), (2, 6)]
        .into_iter()
        .map(|(ep, len)| {
            let steps = len - 1;
            let mut dones = vec![DoneFlag::Running; steps];
            dones[steps - 1] = DoneFlag::Terminated;
            InMemoryEpisode {
                id: format!("disc_ep_{ep}"),
                frames: (0..len)
                    .map(|f| {
                        Image::new(
                            size,
                            size,
                            [
                                ((ep * 70 + f * 29 + 15) % 255) as u8,
                                ((ep * 45 + f * 31 + 40) % 255) as u8,
                                (230usize.saturating_sub(f * 23 + ep * 17) % 255) as u8,
                            ],
                        )
                    })
                    .collect(),
                transitions: EpisodeTransitions {
                    actions_discrete: (0..steps).map(|s| ((ep + s) % 3) as u32).collect(),
                    actions_continuous: Vec::new(),
                    rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect()),
                    dones: Some(dones),
                },
                meta_json: None,
            }
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn train_ep1(tr: WorldTrainer) {
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    assert_eq!(
        tr.with_stop_flag(stop)
            .with_event_callback(move |ev| {
                if let WorldEvent::Epoch(ep) = ev
                    && ep.epoch == 1
                {
                    scb.store(true, Ordering::Release);
                }
            })
            .train()
            .unwrap()
            .epochs_completed,
        1
    );
}

fn base_pixel_cfg(context_len: usize) -> WorldTrainConfig {
    WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            context_len,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 2,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.5,
        use_ema: true,
        seed: 73,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    }
}

#[test]
fn config_validation_zero_parity_and_legacy_checkpoint_compat() {
    let df = FlowObjectiveConfig::default();
    assert!(
        (df.shortcut_consistency_weight, df.shortcut_dt, df.shortcut_batch_fraction) == (0.0, 0.25, 0.25)
            && df.validate().is_ok()
    );
    let bf = FlowObjectiveConfig::default()
        .with_shortcut_consistency(0.5, 0.5, 1.0)
        .with_shortcut_consistency_weight(0.25)
        .with_shortcut_dt(0.125)
        .with_shortcut_batch_fraction(0.5);
    assert!(
        (bf.shortcut_consistency_weight, bf.shortcut_dt, bf.shortcut_batch_fraction) == (0.25, 0.125, 0.5)
            && bf.validate().is_ok()
    );
    for bad in [-0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(FlowObjectiveConfig::default().with_shortcut_consistency_weight(bad).validate().is_err());
        assert!(WorldTrainConfig::default().with_context_noise_std(bad).validate().is_err());
    }
    for bad in [0.0, -0.25, 0.5001, 1.0, f32::NAN, f32::INFINITY] {
        assert!(FlowObjectiveConfig::default().with_shortcut_dt(bad).validate().is_err());
    }
    for bad in [0.0, -0.1, 1.0001, f32::NAN, f32::INFINITY] {
        assert!(FlowObjectiveConfig::default().with_shortcut_batch_fraction(bad).validate().is_err());
    }
    assert!(WorldTrainConfig::default().with_context_noise_std(0.15).validate().is_ok());
    let lf: FlowObjectiveConfig = serde_json::from_str("{}").unwrap();
    let af: FlowObjectiveConfig = serde_json::from_str(r#"{"shortcut_fraction":0.5}"#).unwrap();
    let lt: WorldTrainConfig = serde_json::from_str("{}").unwrap();
    assert!(
        (
            lf.shortcut_consistency_weight,
            lf.shortcut_dt,
            lf.shortcut_batch_fraction,
            af.shortcut_batch_fraction,
            lt.context_noise_std
        ) == (0.0, 0.25, 0.25, 0.5, 0.0)
    );

    let ctx = Tensor::zeros([2, 6, 8, 8]);
    let mut rng = Rng::seed(1);
    for (l, c, std) in [(2, 3, -0.1), (2, 3, f32::NAN), (0, 3, 0.1), (2, 0, 0.1), (3, 3, 0.1)] {
        assert!(apply_context_noise(&ctx, l, c, std, false, &mut rng).is_err());
    }

    // Zero-weight FlowObjective & zero-noise apply_context_noise bit-exact parity + zero extra RNG.
    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(mcfg, &mut Rng::seed(11)).unwrap();
    let (x1, ctx4, act, rew, done) = (
        Tensor::randn([4, 3, 16, 16], 0.0, 0.5, &mut Rng::seed(12)),
        Tensor::randn([4, 6, 16, 16], 0.0, 0.5, &mut Rng::seed(13)),
        Tensor::from_slice(&[0u32, 1, 2, 1, 0, 2, 1, 0], [4, 2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.5, -0.2, 1.0], [4]).unwrap(),
        Tensor::from_slice(&[0u8, 0, 0, 1], [4]).unwrap(),
    );
    let (mut ra, mut rb) = (Rng::seed(99), Rng::seed(99));
    let la = FlowObjective::new(FlowObjectiveConfig::default())
        .unwrap()
        .compute_loss(&model, &x1, &ctx4, &act, Some(&rew), Some(&done), &mut ra)
        .unwrap();
    let lb = FlowObjective::new(FlowObjectiveConfig::default().with_shortcut_consistency(0.0, 0.5, 1.0))
        .unwrap()
        .compute_loss_with_teacher(&model, Some(&model), &x1, &ctx4, &act, Some(&rew), Some(&done), &mut rb)
        .unwrap();
    assert_eq!(
        (la.shortcut, lb.shortcut, la.total_value.to_bits(), ra.next_u64()),
        (0.0, 0.0, lb.total_value.to_bits(), rb.next_u64())
    );
    let (mut rc, mut rd) = (Rng::seed(101), Rng::seed(101));
    assert_eq!(
        apply_context_noise(&ctx4, 2, 3, 0.0, false, &mut rc).unwrap().to_vec::<f32>().unwrap(),
        ctx4.to_vec::<f32>().unwrap()
    );
    assert_eq!(rc.next_u64(), rd.next_u64());

    // WorldTrainer zero-parity & legacy checkpoint compat.
    let dir = TestDir::new("world-sc-df-zero");
    let ds = synthetic_discrete_dataset(16);
    let ref_cfg = base_pixel_cfg(2);
    let mut full = WorldTrainer::new(ref_cfg.clone(), ds.clone(), None).unwrap();
    let sfull = full.train().unwrap();
    let (fl, fe) = (state_bits(full.model()), state_bits(full.ema_model().unwrap()));
    let mut tz = WorldTrainer::new(
        WorldTrainConfig {
            flow: ref_cfg.flow.clone().with_shortcut_consistency(0.0, 0.25, 0.25),
            context_noise_std: 0.0,
            ..ref_cfg.clone()
        },
        ds.clone(),
        None,
    )
    .unwrap();
    assert_eq!(
        (
            tz.train().unwrap().final_train_loss.total.to_bits(),
            state_bits(tz.model()),
            state_bits(tz.ema_model().unwrap())
        ),
        (sfull.final_train_loss.total.to_bits(), fl.clone(), fe.clone())
    );

    let ep1 = dir.join("ep1");
    train_ep1(
        WorldTrainer::new(
            WorldTrainConfig { save_dir: Some(ep1.clone()), ..ref_cfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap(),
    );
    let leg = dir.join("legacy.folo");
    let tm = FlowWorldModel::new(ref_cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut to = ref_cfg.build_optimizer(&tm).unwrap();
    let mut te =
        folo_nn::ModelEma::with_power(tm.clone_structure(2).unwrap(), &tm, ref_cfg.ema_power).unwrap();
    let raw =
        resume_world_checkpoint(ep1.join("weights/last.folo"), &tm, to.as_mut(), Some(&mut te)).unwrap();
    let mut lj = raw.resumed.train_config.clone();
    if let Some(obj) = lj.as_object_mut() {
        obj.remove("context_noise_std");
        if let Some(fo) = obj.get_mut("flow").and_then(|v| v.as_object_mut()) {
            for k in ["shortcut_consistency_weight", "shortcut_dt", "shortcut_batch_fraction"] {
                fo.remove(k);
            }
        }
    }
    save_world_checkpoint(
        &leg,
        &WorldCheckpointParts {
            model: &tm,
            meta: &raw.meta,
            ema: Some(&te),
            optimizer: to.as_ref(),
            schedule: &raw.resumed.schedule,
            scaler: raw.scaler.as_ref(),
            rng: &raw.resumed.rng,
            epoch: raw.resumed.epoch,
            best: raw.resumed.best,
            best_from_val: raw.best_from_val.unwrap_or(false),
            train_config: &lj,
            metrics: None,
        },
    )
    .unwrap();
    let mut res = WorldTrainer::resume(&leg, ref_cfg.clone(), ds.clone(), None).unwrap();
    assert_eq!(
        (
            res.train().unwrap().final_train_loss.total.to_bits(),
            state_bits(res.model()),
            state_bits(res.ema_model().unwrap())
        ),
        (sfull.final_train_loss.total.to_bits(), fl, fe)
    );
    assert!(
        WorldTrainer::resume(&leg, ref_cfg.clone().with_context_noise_std(0.1), ds.clone(), None).is_err()
    );
    assert!(
        WorldTrainer::resume(
            &leg,
            WorldTrainConfig { flow: ref_cfg.flow.clone().with_shortcut_consistency_weight(0.25), ..ref_cfg },
            ds,
            None
        )
        .is_err()
    );
}

#[test]
fn shortcut_teacher_detachment_curved_distillation_and_df_noise_independence() {
    #[derive(Clone)]
    struct CallInfo {
        batch: usize,
        grad: bool,
        t: Vec<f32>,
        x: Vec<f32>,
    }
    struct CurvedSpy {
        cfg: WorldModelConfig,
        param: Tensor,
        state_gain: f32,
        curve: f32,
        calls: Mutex<Vec<CallInfo>>,
    }
    impl CurvedSpy {
        fn new(cfg: &WorldModelConfig, p: f32, state_gain: f32, curve: f32, grad: bool) -> Self {
            let t = Tensor::from_slice(&[p], [1, 1, 1, 1]).unwrap();
            Self {
                cfg: cfg.clone(),
                param: if grad { t.requires_grad_() } else { t },
                state_gain,
                curve,
                calls: Mutex::new(Vec::new()),
            }
        }
    }
    impl Module for CurvedSpy {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("param", &self.param, TensorKind::Parameter);
        }
    }
    impl WorldModel for CurvedSpy {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _: &Tensor,
            t: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<VelocityOutput> {
            let (b, c, h, w) = x_t.dims4()?;
            self.calls.lock().unwrap().push(CallInfo {
                batch: b,
                grad: is_grad_enabled(),
                t: t.detach().to_vec::<f32>()?,
                x: x_t.detach().to_vec::<f32>()?,
            });
            let mut v = self.param.broadcast_to([b, c, h, w])?.contiguous()?;
            if self.state_gain != 0.0 {
                v = v.add(&x_t.mul_scalar(self.state_gain)?)?;
            }
            if self.curve != 0.0 {
                v = v.add(&t.reshape([b, 1, 1, 1])?.broadcast_to([b, c, h, w])?.mul_scalar(self.curve)?)?;
            }
            Ok(VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }

    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(false);
    let (x1, ctx, act) = (
        Tensor::zeros([4, 3, 8, 8]),
        Tensor::zeros([4, 6, 8, 8]),
        Tensor::from_slice(&[0u32, 1, 0, 1], [4]).unwrap(),
    );
    let clean_flow = FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        x1_loss_weighting: false,
        l1_loss_weight: 0.0,
        edge_loss_weight: 0.0,
        ..Default::default()
    };

    // 1. Straight flow -> 0 shortcut loss, detached teacher on k=1, zero teacher grad.
    let (st, tc) = (CurvedSpy::new(&cfg, 0.75, 0.0, 0.0, true), CurvedSpy::new(&cfg, 0.75, 0.0, 0.0, true));
    let fl = FlowObjective::new(clean_flow.clone().with_shortcut_consistency(1.0, 0.25, 0.25))
        .unwrap()
        .compute_loss_with_teacher(&st, Some(&tc), &x1, &ctx, &act, None, None, &mut Rng::seed(1))
        .unwrap();
    let (tcalls, scalls) = (tc.calls.lock().unwrap().clone(), st.calls.lock().unwrap().clone());
    assert!(
        fl.shortcut < 1e-10
            && tcalls.len() == 2
            && tcalls.iter().all(|c| !c.grad && c.batch == 1)
            && (tcalls[1].t[0] - (tcalls[0].t[0] + 0.25)).abs() < 1e-6
    );
    assert!(
        scalls.len() == 2 && scalls[0].grad && scalls[0].batch == 4 && scalls[1].grad && scalls[1].batch == 1
    );
    let g = fl.total.backward().unwrap();
    assert!(g.get(&st.param).is_some() && g.get(&tc.param).is_none());

    // 2. State-dependent midpoint x_mid = x_t + dt*v_1 + small dt t_mid <= 0.95 cap.
    let sspy = CurvedSpy::new(&cfg, 0.4, 1.5, 0.0, true);
    let fl_s = FlowObjective::new(clean_flow.clone().with_shortcut_consistency(1.0, 0.25, 0.5))
        .unwrap()
        .compute_loss(&sspy, &x1, &ctx, &act, None, None, &mut Rng::seed(3))
        .unwrap();
    let stc = sspy.calls.lock().unwrap().clone();
    let mut want_mse = 0.0f64;
    for (&xt, &xm) in stc[1].x.iter().zip(&stc[2].x) {
        let v1 = 0.4 + 1.5 * xt;
        let exm = xt + 0.25 * v1;
        assert!((xm - exm).abs() < 1e-5);
        want_mse += ((v1 - 0.5 * (v1 + 0.4 + 1.5 * exm)) as f64).powi(2);
    }
    assert!((fl_s.shortcut as f64 - want_mse / stc[1].x.len() as f64).abs() < 1e-4);
    let small_spy = CurvedSpy::new(&cfg, 0.4, 0.0, 0.0, true);
    FlowObjective::new(clean_flow.clone().with_shortcut_consistency(1.0, 0.01, 1.0))
        .unwrap()
        .compute_loss(&small_spy, &x1, &ctx, &act, None, None, &mut Rng::seed(23))
        .unwrap();
    let tms = &small_spy.calls.lock().unwrap()[2].t;
    assert!(tms.iter().all(|&tm| tm <= 0.95 + 1e-6) && tms.iter().any(|&tm| tm > 0.90));

    // 3. Self-teacher detachment analytic gradient (-0.5 * curve) + curved->straight distillation >10x error drop.
    let obj05 = FlowObjective::new(
        FlowObjectiveConfig { t_zero_prob: 1.0, ..clean_flow.clone() }
            .with_shortcut_consistency(1.0, 0.5, 1.0),
    )
    .unwrap();
    let obj00 = FlowObjective::new(obj05.config().clone().with_shortcut_consistency_weight(0.0)).unwrap();
    let (w0, w1) = (CurvedSpy::new(&cfg, 0.3, 0.0, 2.0, true), CurvedSpy::new(&cfg, 0.3, 0.0, 2.0, true));
    let (l0, l1) = (
        obj00.compute_loss(&w0, &x1, &ctx, &act, None, None, &mut Rng::seed(7)).unwrap(),
        obj05.compute_loss(&w1, &x1, &ctx, &act, None, None, &mut Rng::seed(7)).unwrap(),
    );
    assert!((l1.shortcut - 0.25).abs() < 1e-5);
    let g0 = l0.total.backward().unwrap().get(&w0.param).unwrap().to_vec::<f32>().unwrap()[0];
    let g1 = l1.total.backward().unwrap().get(&w1.param).unwrap().to_vec::<f32>().unwrap()[0];
    assert!(((g1 - g0) - (-1.0)).abs() < 1e-4);

    for (dt, s_big, s_t) in [(0.5f32, 1usize, 2usize), (0.25, 2, 4)] {
        let (teacher, student) =
            (CurvedSpy::new(&cfg, 0.5, 0.0, 2.0, false), CurvedSpy::new(&cfg, 0.5, 0.0, 0.0, true));
        let end = |m: &CurvedSpy, n: usize| {
            let (p, h) = (m.param.detach().to_vec::<f32>().unwrap()[0], 1.0 / n as f32);
            (0..n).map(|s| h * (p + m.curve * s as f32 * h)).sum::<f32>()
        };
        let tgt = end(&teacher, s_t);
        let err0 = (end(&student, s_big) - tgt).abs();
        let obj = FlowObjective::new(clean_flow.clone().with_shortcut_consistency(10.0, dt, 1.0)).unwrap();
        let mut opt = AdamW::new(StandardGroups::from_module(&student).into_groups(0.05, 0.9, 0.0)).unwrap();
        let (mut rng, xt) =
            (Rng::seed(23), Tensor::full_with([4, 3, 8, 8], tgt as f64, DType::F32, Device::Cpu).unwrap());
        for _ in 0..80 {
            opt.step(
                &obj.compute_loss_with_teacher(
                    &student,
                    Some(&teacher),
                    &xt,
                    &ctx,
                    &act,
                    None,
                    None,
                    &mut rng,
                )
                .unwrap()
                .total
                .backward()
                .unwrap(),
            )
            .unwrap();
        }
        assert!((end(&student, s_big) - tgt).abs() < err0 * 0.1);
    }

    // 4. Diffusion Forcing per-frame independence & pixel clamping vs latent unclamped.
    let px_ctx =
        Tensor::from_vec([vec![0.95f32; 4 * 3 * 256], vec![-0.95f32; 4 * 3 * 256]].concat(), [2, 12, 16, 16])
            .unwrap();
    let px_n = apply_context_noise(&px_ctx, 4, 3, 0.6, false, &mut Rng::seed(31)).unwrap();
    assert!(
        !px_n.requires_grad()
            && px_n.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    let zv = apply_context_noise(&Tensor::zeros([1, 12, 32, 32]), 4, 3, 0.25, false, &mut Rng::seed(33))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let stds: Vec<f32> = (0..4)
        .map(|k| (zv[k * 3072..(k + 1) * 3072].iter().map(|&v| v * v).sum::<f32>() / 3072.0).sqrt())
        .collect();
    assert!(
        stds.iter().copied().fold(0.0f32, f32::max) - stds.iter().copied().fold(f32::INFINITY, f32::min)
            > 0.03
    );
    let lat_n = apply_context_noise(
        &Tensor::full_with([2, 12, 8, 8], 2.5, DType::F32, Device::Cpu).unwrap(),
        3,
        4,
        0.5,
        true,
        &mut Rng::seed(35),
    )
    .unwrap();
    assert!(
        !lat_n.requires_grad()
            && lat_n.to_vec::<f32>().unwrap().into_iter().fold(f32::NEG_INFINITY, f32::max) > 2.6
    );
}

#[test]
fn models_trainers_resume_and_gpu_f16_amp_with_shortcut_and_df() {
    // 1. FlowWorldModel & DiTWorldModel converge with shortcut + DF context noise.
    let mut rng = Rng::seed(55);
    let (x1, ctx, act) = (
        Tensor::randn([4, 3, 16, 16], 0.0, 0.3, &mut rng),
        Tensor::randn([4, 6, 16, 16], 0.0, 0.3, &mut rng),
        Tensor::from_slice(&[0u32, 1, 2, 0, 1, 2, 0, 1], [4, 2]).unwrap(),
    );
    let unet = FlowWorldModel::new(
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(false),
        &mut Rng::seed(56),
    )
    .unwrap();
    let obj_u = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_shortcut_consistency(0.5, 0.25, 0.5),
    )
    .unwrap();
    let mut opt_u = AdamW::new(StandardGroups::from_module(&unet).into_groups(3e-3, 0.9, 0.0)).unwrap();
    let (mut sr, mut first, mut last, mut saw_sc) = (Rng::seed(57), 0.0, 0.0, false);
    for i in 0..8 {
        let fl = obj_u
            .compute_loss(
                &unet,
                &x1,
                &apply_context_noise(&ctx, 2, 3, 0.05, false, &mut sr).unwrap(),
                &act,
                None,
                None,
                &mut sr,
            )
            .unwrap();
        saw_sc |= fl.shortcut > 0.0;
        if i == 0 {
            first = fl.total_value;
        }
        last = fl.total_value;
        opt_u.step(&fl.total.backward().unwrap()).unwrap();
    }
    assert!(saw_sc && last < first);

    let dit = DiTWorldModel::new(
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(false),
        &mut Rng::seed(58),
    )
    .unwrap();
    let dit_t = dit.clone_structure(59).unwrap();
    let dit_b = state_bits(&dit);
    let obj_d = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_shortcut_consistency(0.5, 0.5, 0.5),
    )
    .unwrap();
    let mut opt_d = AdamW::new(StandardGroups::from_module(&dit).into_groups(3e-3, 0.9, 0.0)).unwrap();
    for _ in 0..6 {
        let fl = obj_d
            .compute_loss_with_teacher(
                &dit,
                Some(&dit_t),
                &x1,
                &apply_context_noise(&ctx, 2, 3, 0.05, false, &mut sr).unwrap(),
                &act,
                None,
                None,
                &mut sr,
            )
            .unwrap();
        assert!(fl.total_value.is_finite() && fl.shortcut.is_finite());
        opt_d.step(&fl.total.backward().unwrap()).unwrap();
    }
    assert_ne!(state_bits(&dit), dit_b);

    // 2. Pixel, BPTT memory, and Latent WorldTrainer bit-exact resume with shortcut + DF.
    let dir = TestDir::new("world-shortcut-df-trainers");
    let (ds16, ds32) = (synthetic_discrete_dataset(16), synthetic_discrete_dataset(32));
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(81),
    )
    .unwrap();
    vae.eval();

    for (tag, mem_ch, bptt, dt, latent) in
        [("px", 0usize, 1usize, 0.25f32, false), ("bptt", 8, 2, 0.5, false), ("lat", 0, 1, 0.25, true)]
    {
        let mut cfg = WorldTrainConfig {
            flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
                .with_shortcut_consistency(0.25, dt, 0.5),
            bptt_steps: bptt,
            context_noise_std: 0.15,
            ..base_pixel_cfg(2)
        };
        let ds = if latent {
            cfg.model = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_latent_channels(4)
            .with_reward_done(true);
            cfg.seed = 83;
            ds32.clone()
        } else {
            cfg.model = cfg.model.with_memory_channels(mem_ch);
            ds16.clone()
        };
        let mk = |c: WorldTrainConfig| {
            if latent {
                WorldTrainer::new_latent(c, vae.clone_weights().unwrap(), ds.clone(), None).unwrap()
            } else {
                WorldTrainer::new(c, ds.clone(), None).unwrap()
            }
        };
        let mut full = mk(cfg.clone());
        let sf = full.train().unwrap();
        let fl = state_bits(full.model());
        let fe = full.ema_model().map(|m| state_bits(m));
        let rdir = dir.join(tag);
        train_ep1(mk(WorldTrainConfig { save_dir: Some(rdir.clone()), ..cfg.clone() }));
        let ckpt = rdir.join("weights/last.folo");
        let mut res = if latent {
            WorldTrainer::resume_latent(&ckpt, cfg, vae.clone_weights().unwrap(), ds, None).unwrap()
        } else {
            WorldTrainer::resume(&ckpt, cfg, ds, None).unwrap()
        };
        assert_eq!(
            (
                res.train().unwrap().final_train_loss.total.to_bits(),
                state_bits(res.model()),
                res.ema_model().map(|m| state_bits(m)),
            ),
            (sf.final_train_loss.total.to_bits(), fl, fe),
            "{tag}"
        );
    }

    // 3. GPU F16 AMP smoke: pixel, BPTT, latent trainers + DiTWorldModel.
    let Some(dev) = gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
    else {
        return;
    };
    for (mem_ch, bptt, dt, latent, seed) in
        [(0, 1, 0.25, false, 211u64), (8, 2, 0.5, false, 213), (0, 1, 0.25, true, 217)]
    {
        let mut cfg = WorldTrainConfig {
            flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
                .with_shortcut_consistency(0.25, dt, 0.5),
            epochs: 1,
            warmup_iters: 0,
            bptt_steps: bptt,
            self_forcing_prob: 0.5,
            context_noise_std: 0.15,
            amp: true,
            use_ema: true,
            device: dev,
            seed,
            ..base_pixel_cfg(2)
        };
        let mut tr = if latent {
            cfg.model = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_latent_channels(4)
            .with_reward_done(true);
            WorldTrainer::new_latent(cfg, vae.clone_weights().unwrap(), ds32.clone(), None).unwrap()
        } else {
            cfg.model = cfg.model.with_memory_channels(mem_ch);
            WorldTrainer::new(cfg, ds16.clone(), None).unwrap()
        };
        let before = state_bits(tr.model());
        assert!(tr.train().unwrap().final_train_loss.total.is_finite() && state_bits(tr.model()) != before);
    }

    let mut gdit = DiTWorldModel::new(
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(false),
        &mut Rng::seed(219),
    )
    .unwrap();
    gdit.to_device(dev).unwrap();
    let gdit_t = gdit.clone_structure(220).unwrap();
    copy_module_tensors(&gdit_t, &gdit);
    let mut gr = Rng::seed(221);
    let (gx1, gctx, gact) = (
        Tensor::randn_on([4, 3, 16, 16], 0.0, 0.5, DType::F32, dev, &mut gr).unwrap(),
        Tensor::randn_on([4, 6, 16, 16], 0.0, 0.5, DType::F32, dev, &mut gr).unwrap(),
        act.to_device(dev).unwrap(),
    );
    let gfl = {
        let _amp = folo_core::autocast();
        FlowObjective::new(FlowObjectiveConfig::default().with_shortcut_consistency(0.5, 0.25, 0.5))
            .unwrap()
            .compute_loss_with_teacher(
                &gdit,
                Some(&gdit_t),
                &gx1,
                &apply_context_noise(&gctx, 2, 3, 0.15, false, &mut gr).unwrap(),
                &gact,
                None,
                None,
                &mut gr,
            )
            .unwrap()
    };
    assert!(gfl.total_value.is_finite() && gfl.shortcut.is_finite());
    let gbefore = state_bits(&gdit);
    AdamW::new(StandardGroups::from_module(&gdit).into_groups(1e-3, 0.9, 0.0))
        .unwrap()
        .step(&gfl.total.backward().unwrap())
        .unwrap();
    assert_ne!(state_bits(&gdit), gbefore);
}
