//! Shared compact fixtures, tensor comparison helpers, GPU adapter helper, and dataset/model
//! builders reused across `crates/folo-world/tests/*`.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
    Policy, PolicyKind, ScriptedPolicy, create_env,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig, FlowWorldModel,
    LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldCheckpointParts,
    WorldEvalConfig, WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig,
    WorldTrainSummary, WorldTrainer, WorldVae, WorldVaeConfig, WorldVaeTrainConfig, WorldValueHeadConfig,
    resume_world_checkpoint, save_world_checkpoint,
};

pub fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

pub fn gpu_f16() -> Option<Device> {
    gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
}

pub fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

pub fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub fn continuous_space_range(dim: usize, low: f32, high: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        names: (0..dim).map(|d| format!("axis_{d}")).collect(),
        low: vec![low; dim],
        high: vec![high; dim],
    }
}

pub fn continuous_space(dim: usize) -> ActionSpace {
    continuous_space_range(dim, -1.0, 1.0)
}

pub fn assert_close_f32(got: f32, want: f32, atol: f32, rtol: f32, label: &str) {
    assert!(got.is_finite() && (got - want).abs() <= atol + rtol * want.abs(), "{label}: {got} vs {want}");
}

pub fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

pub fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub fn assert_slice_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch ({} vs {})", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    assert_slice_close(&f32s(got), &f32s(want), atol, rtol, label);
}

pub fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous(), "{label}: expected contiguous");
    assert_eq!(t.layout().offset(), 0, "{label}: expected zero offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

pub fn copy_module_tensors(dst: &impl Module, src: &impl Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        let mut t = s.tensor.to_device(Device::Cpu).unwrap();
        if t.device() != d.tensor.device() {
            t = t.to_device(d.tensor.device()).unwrap();
        }
        if t.dtype() != d.tensor.dtype() {
            t = t.to_dtype(d.tensor.dtype()).unwrap();
        }
        d.tensor.copy_from(&t).unwrap();
    }
}

fn finish_clone<M: Module>(mut dst: M, src: &M, dev: Device) -> M {
    copy_module_tensors(&dst, src);
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

pub fn clone_flow_model(src: &FlowWorldModel, dev: Device) -> FlowWorldModel {
    finish_clone(FlowWorldModel::new(src.config().clone(), &mut Rng::seed(999)).unwrap(), src, dev)
}

pub fn clone_dit_model(src: &DiTWorldModel, dev: Device) -> DiTWorldModel {
    finish_clone(DiTWorldModel::new(src.dit_config().clone(), &mut Rng::seed(999)).unwrap(), src, dev)
}

pub fn clone_latent_model(src: &LatentFlowWorldModel, dev: Device) -> LatentFlowWorldModel {
    let mut dst = LatentFlowWorldModel::new(
        clone_flow_model(src.flow(), Device::Cpu),
        src.vae().clone_weights().unwrap(),
    )
    .unwrap();
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

pub fn perturb_layers(model: &impl Module, seed: u64, std: f32, patterns: &[&str]) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if patterns.iter().any(|pat| name.contains(pat)) {
            let init = Tensor::randn(p.dims(), 0.0, std, &mut rng)
                .to_dtype(p.dtype())
                .unwrap()
                .to_device(p.device())
                .unwrap();
            p.copy_from(&init).unwrap();
        }
    }
}

pub fn randomize_zero_init_layers(model: &impl Module, seed: u64, std: f32) {
    perturb_layers(
        model,
        seed,
        std,
        &["out_conv.", "film.proj.", "fuse_out.", "reward_head.", "done_head.", "final_proj.", "adaln.proj."],
    );
}

pub fn tiny_cfg(size: u32, ctx_len: usize, num_actions: usize) -> WorldModelConfig {
    WorldModelConfig::new(
        WorldScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}

pub fn tiny_dit_cfg(size: u32, ctx_len: usize, num_actions: usize) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}

pub fn tiny_value_cfg(
    in_ch: usize,
    channels: Vec<usize>,
    hidden_dim: usize,
    num_bins: usize,
    max_symlog: f32,
) -> WorldValueHeadConfig {
    WorldValueHeadConfig::new(in_ch)
        .with_channels(channels)
        .with_hidden_dim(hidden_dim)
        .with_groups(4)
        .with_num_bins(num_bins)
        .with_max_symlog(max_symlog)
}

pub fn test_eval_cfg(
    sample: SampleConfig,
    horizon: usize,
    max_episodes: usize,
    cf: usize,
    cf_h: usize,
    seed: u64,
) -> WorldEvalConfig {
    WorldEvalConfig {
        sample,
        horizon,
        max_episodes,
        counterfactual_pairs: cf,
        counterfactual_horizon: cf_h,
        entity_color_tol: 36,
        seed,
        eval_batch_size: 1,
    }
}

pub fn make_flow(cfg: WorldModelConfig, seed: u64, dev: Device) -> FlowWorldModel {
    let mut m = FlowWorldModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    randomize_zero_init_layers(&m, seed ^ 0xA5A5, 0.15);
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

pub fn make_latent(fcfg: WorldModelConfig, seed: u64, dev: Device) -> LatentFlowWorldModel {
    let flow = make_flow(fcfg, seed, Device::Cpu);
    let vae = tiny_vae(4, 4, seed ^ 0x5A5A);
    let mut m = LatentFlowWorldModel::new(flow, vae).unwrap();
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

pub fn assert_param_grads_close(
    cpu_m: &impl Module,
    gpu_m: &impl Module,
    gc: &folo_core::Grads,
    gg: &folo_core::Grads,
    tol: f32,
    require_all: bool,
    label: &str,
) {
    let mut checked = 0usize;
    for ((name, pc), (_, pg)) in cpu_m.named_parameters().into_iter().zip(gpu_m.named_parameters()) {
        match (gc.get(&pc), gg.get(&pg)) {
            (Some(g_ref), Some(g_got)) => {
                assert_close(g_got, g_ref, tol, tol, &format!("{label} {name}"));
                checked += 1;
            }
            (None, None) if !require_all => {}
            (r, g) => panic!(
                "{label} {name}: grad presence mismatch (ref={}, got={}, require_all={require_all})",
                r.is_some(),
                g.is_some()
            ),
        }
    }
    assert!(checked > 0, "{label}: no parameter gradients checked");
}

pub fn flow_without_cfg_dropout(context_noise_prob: f32) -> FlowObjective {
    FlowObjective::new(FlowObjectiveConfig { context_noise_prob, cfg_drop_prob: 0.0, ..Default::default() })
        .unwrap()
}

pub fn trace_inputs(size: usize, dev: Device, rng: &mut Rng) -> [Tensor; 4] {
    [
        Tensor::randn([1, 3, size, size], 0.0, 0.5, rng).to_device(dev).unwrap(),
        Tensor::randn([1, 6, size, size], 0.0, 0.5, rng).to_device(dev).unwrap(),
        Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(dev).unwrap(),
    ]
}

pub fn assert_velocity_plan_replay(model: &impl WorldModel, inputs: [&Tensor; 5], op: &'static str) {
    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut snaps = Vec::new();
    for _ in 0..4 {
        let outs = plans
            .run_many(
                &[1],
                &inputs,
                &|visit| {
                    for nt in model.named_tensors() {
                        visit(&nt.tensor);
                    }
                },
                |ins| {
                    let y = model
                        .predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4])
                        .map_err(|e| folo_core::Error::InvalidArgument { op, msg: e.to_string() })?;
                    Ok::<Vec<Tensor>, folo_core::Error>(vec![y.velocity])
                },
            )
            .unwrap();
        snaps.push(outs[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2 && snaps[0] == snaps[3], "{op}: ForwardPlans bit-identical replay failed");
}

#[allow(clippy::too_many_arguments)]
pub fn assert_gpu_world_model_parity<W: WorldModel>(
    cpu_model: &W,
    gpu_model: &W,
    dev: Device,
    size: usize,
    mem_shape: Option<[usize; 4]>,
    act_c: &Tensor,
    tol: f32,
    grad_tol: f32,
    rng: &mut Rng,
) {
    let ctx_c_ch = 3 * cpu_model.config().context_len;
    let (xc, ctxc) = (
        Tensor::randn([2, 3, size, size], 0.0, 0.5, rng).requires_grad_(),
        Tensor::randn([2, ctx_c_ch, size, size], 0.0, 0.5, rng),
    );
    let (tc, tauc) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap(),
    );
    let (xg, ctxg, tg, taug, actg) = (
        xc.detach().to_device(dev).unwrap().requires_grad_(),
        ctxc.to_device(dev).unwrap(),
        tc.to_device(dev).unwrap(),
        tauc.to_device(dev).unwrap(),
        act_c.to_device(dev).unwrap(),
    );
    let mem_c = mem_shape.map(|s| Tensor::randn(s, 0.0, 0.3, rng));
    let mem_g = mem_c.as_ref().map(|m| m.to_device(dev).unwrap());
    let yc = cpu_model.predict_velocity_with_memory(&xc, &ctxc, &tc, &tauc, act_c, mem_c.as_ref()).unwrap();
    let yg = gpu_model.predict_velocity_with_memory(&xg, &ctxg, &tg, &taug, &actg, mem_g.as_ref()).unwrap();
    assert_close(&yg.velocity, &yc.velocity, tol, tol, "gpu vel");
    assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), tol, tol, "gpu rew");
    assert_close(yg.done_logits.as_ref().unwrap(), yc.done_logits.as_ref().unwrap(), tol, tol, "gpu done");
    if mem_shape.is_some() {
        assert_close(yg.memory_out.as_ref().unwrap(), yc.memory_out.as_ref().unwrap(), tol, tol, "gpu mem");
    }
    let obj = flow_without_cfg_dropout(0.0);
    let (rewc, donec) =
        (Tensor::from_slice(&[1.0f32, -0.5], [2]).unwrap(), Tensor::from_slice(&[0u8, 1], [2]).unwrap());
    let (rewg, doneg) = (rewc.to_device(dev).unwrap(), donec.to_device(dev).unwrap());
    let lc = obj
        .compute_loss(cpu_model, &xc.detach(), &ctxc, act_c, Some(&rewc), Some(&donec), &mut Rng::seed(33))
        .unwrap();
    let lg = obj
        .compute_loss(gpu_model, &xg.detach(), &ctxg, &actg, Some(&rewg), Some(&doneg), &mut Rng::seed(33))
        .unwrap();
    assert!((lg.total_value - lc.total_value).abs() < tol);
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    assert_param_grads_close(cpu_model, gpu_model, &gc, &gg, grad_tol, true, "gpu grad");
}

pub fn assert_rollout_gpu_parity<W: WorldModel>(
    cpu_model: W,
    gpu_model: W,
    size: usize,
    seed: u64,
    rng: &mut Rng,
) -> RolloutEngine<W> {
    let ctx_ch = 3 * cpu_model.config().context_len;
    let init_ctx = Tensor::randn([1, ctx_ch, size, size], 0.0, 0.5, rng);
    let mut ce = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), seed).unwrap();
    let mut ge = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), seed).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(seed)).unwrap();
    ge.reset_tensor(init_ctx, Some(seed)).unwrap();
    for (i, a) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)]
        .iter()
        .enumerate()
    {
        assert_close(
            &ge.step(a).unwrap().frame,
            &ce.step(a).unwrap().frame,
            5e-3,
            5e-3,
            &format!("rollout {i}"),
        );
    }
    assert!(ge.plan_replays() >= 1, "refusal={:?}", ge.plan_refusal());
    ge
}

pub struct FnWorldModel<F> {
    pub cfg: WorldModelConfig,
    pub action_history: bool,
    pub f: F,
}

impl<F> FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> folo_world::Result<folo_world::VelocityOutput>
        + Send
        + Sync
        + 'static,
{
    pub fn new(cfg: WorldModelConfig, f: F) -> Self {
        Self { cfg, action_history: false, f }
    }
}

impl<F: Send + Sync + 'static> Module for FnWorldModel<F> {}

impl<F> WorldModel for FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> folo_world::Result<folo_world::VelocityOutput>
        + Send
        + Sync
        + 'static,
{
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn supports_action_history(&self) -> bool {
        self.action_history
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> folo_world::Result<folo_world::VelocityOutput> {
        (self.f)(x, ctx, t, tau, a)
    }
}

pub fn vel_only(velocity: Tensor) -> folo_world::VelocityOutput {
    folo_world::VelocityOutput { velocity, reward: None, done_logits: None, memory_out: None }
}

pub fn tiny_vae(downsample: usize, latent_ch: usize, seed: u64) -> WorldVae {
    let cfg = WorldVaeConfig::new(latent_ch, downsample).with_base_channels(8).with_groups(4);
    WorldVae::new(cfg, &mut Rng::seed(seed)).unwrap()
}

pub fn tiny_vae_eval(downsample: usize, latent_ch: usize, scale: f32, seed: u64) -> WorldVae {
    let cfg = WorldVaeConfig::new(latent_ch, downsample)
        .with_base_channels(8)
        .with_groups(4)
        .with_latent_scale(scale);
    let vae = WorldVae::new(cfg, &mut Rng::seed(seed)).unwrap();
    vae.eval();
    vae
}

pub fn tiny_train_cfg(size: u32, ctx_len: usize, num_actions: usize, epochs: u32) -> WorldTrainConfig {
    WorldTrainConfig {
        model: tiny_cfg(size, ctx_len, num_actions).with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        use_ema: true,
        seed: 41,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    }
}

pub fn tiny_vae_train_cfg(epochs: u32) -> WorldVaeTrainConfig {
    WorldVaeTrainConfig {
        vae: WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        image_size: [32, 32],
        epochs,
        batch_size: 4,
        lr0: 3e-3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 1,
        eval_max_batches: 4,
        ..WorldVaeTrainConfig::default()
    }
}

pub fn stop_after_epoch(tr: WorldTrainer, target: u32) -> WorldTrainSummary {
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    tr.with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == target
            {
                scb.store(true, Ordering::Release);
            }
        })
        .train()
        .unwrap()
}

pub fn verify_bit_exact_resume(
    dir: &Path,
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> Vec<(String, Vec<u32>)> {
    let mk = |c: WorldTrainConfig| match vae {
        Some(v) => WorldTrainer::new_latent(c, v.clone_weights().unwrap(), ds.clone(), None).unwrap(),
        None => WorldTrainer::new(c, ds.clone(), None).unwrap(),
    };
    let mut full = mk(cfg.clone());
    let sf = full.train().unwrap();
    assert!(sf.final_train_loss.total.is_finite());
    let (fl, fe) = (state_bits(full.model()), full.ema_model().map(|m| state_bits(m)));
    let s1 = stop_after_epoch(mk(WorldTrainConfig { save_dir: Some(dir.to_path_buf()), ..cfg.clone() }), 1);
    assert!(s1.epochs_completed == 1 && s1.stopped);
    let ckpt = dir.join("weights/last.folo");
    let mut res = match vae {
        Some(v) => WorldTrainer::resume_latent(&ckpt, cfg, v.clone_weights().unwrap(), ds, None).unwrap(),
        None => WorldTrainer::resume(&ckpt, cfg, ds, None).unwrap(),
    };
    let sr = res.train().unwrap();
    assert_eq!(
        (
            sr.steps_completed,
            sr.final_train_loss.total.to_bits(),
            state_bits(res.model()),
            res.ema_model().map(|m| state_bits(m)),
        ),
        (sf.steps_completed, sf.final_train_loss.total.to_bits(), fl.clone(), fe)
    );
    fl
}

pub fn rewrite_ckpt_train_json(
    src: &Path,
    dst: &Path,
    cfg: &WorldTrainConfig,
    mutate: impl FnOnce(&mut serde_json::Value),
) {
    let tm = FlowWorldModel::new(cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut to = cfg.build_optimizer(&tm).unwrap();
    let mut te = folo_nn::ModelEma::with_power(tm.clone_structure(2).unwrap(), &tm, cfg.ema_power).unwrap();
    let raw = resume_world_checkpoint(src, &tm, to.as_mut(), Some(&mut te)).unwrap();
    let mut json = raw.resumed.train_config.clone();
    mutate(&mut json);
    save_world_checkpoint(
        dst,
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
            train_config: &json,
            metrics: None,
        },
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn build_synth_dataset(
    size: u32,
    split: Split,
    fps: f32,
    action_space: ActionSpace,
    ep_lens: &[usize],
    prefix: &str,
    rgb_fn: impl Fn(usize, usize) -> [u8; 3],
    trans_fn: impl Fn(usize, usize) -> EpisodeTransitions,
) -> Arc<InMemoryWorldDataset> {
    let episodes = ep_lens
        .iter()
        .enumerate()
        .map(|(ep, &len)| InMemoryEpisode {
            id: format!("{prefix}_{ep}"),
            frames: (0..len).map(|f| Image::new(size, size, rgb_fn(ep, f))).collect(),
            transitions: trans_fn(ep, len - 1),
            meta_json: None,
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split,
        action_space,
        fps,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

pub fn synth_disc_dataset(size: u32, ep_lens: &[usize], interior_dones: bool) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        Split::Train,
        10.0,
        ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        ep_lens,
        "disc_ep",
        |ep, f| {
            [
                ((ep * 70 + f * 29 + 15) % 255) as u8,
                ((ep * 45 + f * 31 + 40) % 255) as u8,
                (230usize.saturating_sub(f * 23 + ep * 17) % 255) as u8,
            ]
        },
        |ep, steps| {
            let mut dones = vec![DoneFlag::Running; steps];
            if interior_dones && steps >= 5 {
                dones[3] = if ep % 2 == 0 { DoneFlag::Terminated } else { DoneFlag::Truncated };
            }
            dones[steps - 1] = DoneFlag::Terminated;
            EpisodeTransitions {
                actions_discrete: (0..steps).map(|s| ((ep + s) % 3) as u32).collect(),
                actions_continuous: Vec::new(),
                rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect()),
                dones: Some(dones),
            }
        },
    )
}

pub fn synth_cont_dataset(size: u32, dim: usize) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        Split::Train,
        10.0,
        continuous_space(dim),
        &[3, 7],
        "cont_ep",
        |ep, f| {
            [
                ((ep * 80 + f * 33 + 25) % 255) as u8,
                ((ep * 35 + f * 27 + 60) % 255) as u8,
                (210usize.saturating_sub(f * 19) % 255) as u8,
            ]
        },
        |ep, steps| {
            let mut dones = vec![DoneFlag::Running; steps];
            dones[steps - 1] = DoneFlag::Terminated;
            EpisodeTransitions {
                actions_discrete: Vec::new(),
                actions_continuous: (0..steps)
                    .flat_map(|s| {
                        (0..dim).map(move |d| (((ep + s + d) as f32 * 0.25) - 0.5).clamp(-1.0, 1.0))
                    })
                    .collect(),
                rewards: Some(vec![0.0; steps]),
                dones: Some(dones),
            }
        },
    )
}

pub fn synth_image(w: u32, h: u32, salt: u8) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            data[idx] = ((x * 7 + y * 3 + salt as usize * 19) & 0xFF) as u8;
            data[idx + 1] = ((x * 5 + y * 11 + salt as usize * 31) & 0xFF) as u8;
            data[idx + 2] = ((x * 13 + y * 2 + salt as usize * 47) & 0xFF) as u8;
        }
    }
    Image { width: w, height: h, data }
}

pub fn record_env_dataset(
    env_name: &str,
    size: u32,
    num_episodes: usize,
    steps_per_ep: usize,
    seed: u64,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [size, size], max_steps: steps_per_ep as u32, ..EnvConfig::default() };
    let mut episodes = Vec::with_capacity(num_episodes);
    let mut space = ActionSpace::Discrete { names: vec!["a0".into()] };
    for ep in 0..num_episodes {
        let mut env = create_env(env_name, env_cfg.clone()).unwrap();
        space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::default());
        pol.reset();
        let mut rng = folo_data::Rng::new(seed + ep as u64);
        let init = env.reset(seed * 31 + ep as u64);
        let mut frames = vec![init.frame];
        let mut info = init.info;
        let mut actions_discrete = Vec::new();
        let mut actions_continuous = Vec::new();
        let mut rewards = Vec::with_capacity(steps_per_ep);
        let mut dones = Vec::with_capacity(steps_per_ep);
        for _ in 0..steps_per_ep {
            let a = pol.act(env_name, &space, &info, &mut rng);
            match &a {
                folo_data::world::Action::Discrete(i) => actions_discrete.push(*i),
                folo_data::world::Action::Continuous(v) => actions_continuous.extend_from_slice(v),
            }
            let out = env.step(&a);
            frames.push(out.frame);
            rewards.push(out.reward);
            dones.push(out.done);
            info = out.info;
            if !matches!(out.done, DoneFlag::Running) {
                break;
            }
        }
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous,
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: space,
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

pub fn make_solid_dataset(
    size: u32,
    num_episodes: usize,
    steps: usize,
    num_actions: usize,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    build_synth_dataset(
        size,
        split,
        15.0,
        discrete_space(num_actions),
        &vec![steps + 1; num_episodes],
        "ep",
        |ep, s| {
            let v = ((ep * 37 + s * 29) % 256) as u8;
            [v, v.wrapping_add(50), v.wrapping_add(100)]
        },
        |ep, steps| EpisodeTransitions {
            actions_discrete: (0..steps).map(|s| ((ep + s) % num_actions) as u32).collect(),
            actions_continuous: Vec::new(),
            rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.0 }).collect()),
            dones: Some(
                (0..steps)
                    .map(|s| if s + 1 == steps { DoneFlag::Terminated } else { DoneFlag::Running })
                    .collect(),
            ),
        },
    )
}
