//! Unified single-stream ([`RolloutEngine`]) and batched ([`BatchedRolloutCore`]) rollout
//! evaluation helpers for [`super::WorldEvaluator`].
//!
//! Batches multi-episode environment rollouts, counterfactual ACS pairs (preserving exact Common
//! Random Numbers per pair), held-out dataset rollouts, 1-step dataset ACS probes, and latent-only
//! terminal-aligned reward/done probes while preserving per-episode Philox noise parity with
//! single-stream [`crate::RolloutEngine`].

use std::collections::HashMap;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Environment, Policy, PolicyKind, ScriptedPolicy, StepInfo,
    StepOut, WorldDataset, create_env, l1, mean_tracking_error, track_entities_by_color, visibility_recall,
};
use folo_data::{Image, Rng, mix_seed};

use super::WorldEvalConfig;
use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, contrasting_action, pair_actions};
use super::dataset::{
    QualifiedEpisode, extract_action, fit_frame, prefix_already_terminated, record_dataset_rd,
    terminal_probe_window,
};
use crate::batched_rollout::helpers::select_state_rows;
use crate::batched_rollout::{BatchedRolloutCore, BatchedRolloutState};
use crate::config::WorldActionConfig;
use crate::error::Result;
use crate::model::WorldModel;
use crate::rollout::{RolloutEngine, RolloutState};
use crate::sampler::SampleConfig;

/// Reusable pool of [`BatchedRolloutCore`] instances keyed by batch size `B` so GPU
/// [`folo_gpu::ForwardPlans::run_many`] command lists compile once per batch size and replay across
/// chunks, counterfactual pairs, 1-step ACS probes, and terminal-aligned probes.
pub(super) struct BatchedCorePool {
    cores: HashMap<usize, BatchedRolloutCore>,
    sample_cfg: SampleConfig,
    plans_enabled: bool,
}

impl BatchedCorePool {
    pub(super) fn new(sample_cfg: SampleConfig, plans_enabled: bool) -> Self {
        Self { cores: HashMap::new(), sample_cfg, plans_enabled }
    }

    pub(super) fn get_or_create<W: WorldModel>(
        &mut self,
        model: &W,
        batch_size: usize,
        seed: u64,
    ) -> Result<&mut BatchedRolloutCore> {
        if !self.cores.contains_key(&batch_size) {
            let core = BatchedRolloutCore::new(model, self.sample_cfg, batch_size, seed)?;
            core.set_plans_enabled(self.plans_enabled);
            self.cores.insert(batch_size, core);
        }
        Ok(self.cores.get_mut(&batch_size).expect("inserted above"))
    }
}

enum EvalRunner<'a, W: WorldModel> {
    Single(&'a mut RolloutEngine<W>),
    Batched { model: &'a W, pool: &'a mut BatchedCorePool },
}

enum ChunkSnapshot {
    Single(RolloutState),
    Batched(BatchedRolloutState),
}

// Keep a single stream inline. Larger batches can adopt the engine's existing vectors.
type Batch<T> = smallvec::SmallVec<[T; 1]>;

struct ChunkStepOut {
    frames: Option<Batch<(bool, Image)>>,
    rewards: Option<Batch<f32>>,
    dones: Option<Batch<Option<DoneFlag>>>,
    z0: Option<Tensor>,
}

struct StepSpec<'a> {
    actions: &'a mut Batch<Action>,
    seeds: &'a [u64],
    rng_counter: u64,
    sample: &'a SampleConfig,
    decode_frames: bool,
    need_rew: bool,
    need_done: bool,
    keep_z0: bool,
    padded_b: usize,
}

impl<'a, W: WorldModel> EvalRunner<'a, W> {
    fn model(&self) -> &W {
        match self {
            Self::Single(eng) => eng.model(),
            Self::Batched { model, .. } => model,
        }
    }

    fn needs_padding(&self) -> bool {
        // Querying the device may walk the model. A single stream is never padded.
        matches!(self, Self::Batched { model, .. } if !model.device().is_cpu())
    }

    fn reset_chunk(
        &mut self,
        mut specs: Batch<(&[Image], &[Action])>,
        mut seeds: Batch<u64>,
        padded_b: usize,
    ) -> Result<Batch<u64>> {
        let seed = seeds[0];
        match self {
            Self::Single(eng) => eng.reset_frames_with_actions(specs[0].0, specs[0].1, Some(seed))?,
            Self::Batched { model, pool } => {
                if specs.len() < padded_b {
                    let first = specs[0];
                    specs.resize(padded_b, first);
                    seeds.resize(padded_b, seed);
                }
                pool.get_or_create(*model, padded_b, seed)?.reset_batch_frames_with_actions(
                    *model,
                    &specs,
                    Some(seed),
                )?;
            }
        }
        Ok(seeds)
    }

    fn fork_chunk(&mut self, padded_b: usize, seed0: u64) -> Result<ChunkSnapshot> {
        match self {
            Self::Single(eng) => Ok(ChunkSnapshot::Single(eng.fork_state())),
            Self::Batched { model, pool } => {
                Ok(ChunkSnapshot::Batched(pool.get_or_create(*model, padded_b, seed0)?.fork_state()))
            }
        }
    }

    fn step_chunk(&mut self, s: StepSpec<'_>, timer: Option<&mut StepTimer>) -> Result<ChunkStepOut> {
        match self {
            Self::Single(eng) => {
                let t0 = timer.as_ref().map(|t| t.mark());
                let pred = eng.step_with_config(&s.actions[0], s.sample)?;
                let checked = if s.decode_frames { pred.frame_image_checked()? } else { None };
                if let (Some(tm), Some(mark)) = (timer, t0) {
                    tm.record(mark);
                }
                // The single-stream timer excludes fallback decoding and result packing.
                let frames = match checked {
                    Some(img) => Some(Batch::from_buf([(true, img)])),
                    None if s.decode_frames => Some(Batch::from_buf([(false, pred.frame_image()?)])),
                    None => None,
                };
                let rewards = if s.need_rew { pred.reward()?.map(|r| Batch::from_buf([r])) } else { None };
                let dones =
                    if s.need_done { pred.done_checked()?.map(|d| Batch::from_buf([d])) } else { None };
                Ok(ChunkStepOut { frames, rewards, dones, z0: None })
            }
            Self::Batched { model, pool } => {
                let active_len = s.actions.len();
                s.actions.resize_with(s.padded_b, || default_valid_action(&model.config().action));
                let core = pool.get_or_create(*model, s.padded_b, s.seeds[0])?;
                let (device, dtype) = (core.device(), core.dtype());
                let t0 = timer.as_ref().map(|t| t.mark());
                let z0 = build_per_branch_z0(*model, s.seeds, s.rng_counter, s.sample, device, dtype)?;
                let z0_saved = s.keep_z0.then(|| z0.clone());
                let pred = core.step_batch_inner(*model, s.actions, Some(z0), s.sample, s.decode_frames)?;
                let frames = s.decode_frames.then(|| pred.frame_images_checked()).transpose()?;
                if let (Some(tm), Some(mark)) = (timer, t0) {
                    tm.record_batch(mark, active_len as u64);
                }
                let rewards = if s.need_rew { pred.rewards_raw()? } else { None };
                let dones = if s.need_done { pred.dones_checked()? } else { None };
                Ok(ChunkStepOut {
                    frames: frames.map(Batch::from_vec),
                    rewards: rewards.map(Batch::from_vec),
                    dones: dones.map(Batch::from_vec),
                    z0: z0_saved,
                })
            }
        }
    }
}

/// Shared metric accumulators updated in deterministic episode order by [`evaluate_env_episodes`].
pub(super) struct EnvBatchAccum<'a> {
    pub acc: &'a mut HorizonAccum,
    pub reward_acc: &'a mut RewardDoneAccum,
    pub timer: &'a mut StepTimer,
    pub ent_err_sum: &'a mut f64,
    pub ent_err_n: &'a mut u64,
    pub ent_vis_sum: &'a mut f64,
    pub ent_vis_n: &'a mut u64,
}

fn default_valid_action(cfg: &WorldActionConfig) -> Action {
    match *cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; dim]),
    }
}

impl EnvBatchAccum<'_> {
    #[allow(clippy::too_many_arguments)]
    fn record_step(
        &mut self,
        step_i: usize,
        ctx_last: &Image,
        pred_prev: &mut Image,
        gt_prev: &mut Image,
        gt_already_terminated: &mut bool,
        is_finite: bool,
        pred_img: Image,
        gt: StepOut,
        pred_r: Option<f32>,
        pred_d: Option<Option<DoneFlag>>,
        entity_color_tol: u8,
    ) -> Result<()> {
        if is_finite {
            self.acc.add_step(step_i, ctx_last, pred_prev, &pred_img, gt_prev, &gt.frame)?;
            if !gt.info.entities.is_empty() {
                let tracks = track_entities_by_color(&pred_img, &gt.info.entities, entity_color_tol);
                if let Some(err) = mean_tracking_error(&tracks) {
                    *self.ent_err_sum += err as f64;
                    *self.ent_err_n += 1;
                }
                *self.ent_vis_sum += visibility_recall(&tracks) as f64;
                *self.ent_vis_n += 1;
            }
        } else {
            self.acc.mark_non_finite(step_i);
        }
        *pred_prev = pred_img;
        self.reward_acc.record(pred_r, gt.reward, pred_d, gt.done, *gt_already_terminated);
        if matches!(gt.done, DoneFlag::Terminated) {
            *gt_already_terminated = true;
        }
        *gt_prev = gt.frame;
        Ok(())
    }
}

fn rollout_gt_counterfactual_pair(
    env: &dyn Environment,
    a1: &Action,
    a2: &Action,
    cf_h: usize,
) -> (Vec<Image>, Vec<Image>) {
    let (mut e1, mut e2) = (env.clone_box(), env.clone_box());
    let (mut gt1, mut gt2) = (Vec::with_capacity(cf_h), Vec::with_capacity(cf_h));
    for _ in 0..cf_h {
        gt1.push(e1.step(a1).frame);
        gt2.push(e2.step(a2).frame);
    }
    (gt1, gt2)
}

fn score_counterfactual_pair(
    gt1: &[Image],
    gt2: &[Image],
    preds: Option<(&[Image], &[Image])>,
    eligible: &mut u64,
    matched: &mut u64,
    div_sum: &mut f64,
) -> Result<()> {
    let cf_h = gt1.len();
    let mut gdiv = 0.0;
    for t in 0..cf_h {
        gdiv += l1(&gt1[t], &gt2[t])?;
    }
    if gdiv > 0.0 {
        *eligible += 1;
    }
    if let Some((p1, p2)) = preds {
        let (mut l11, mut l22, mut l12, mut l21, mut pdiv) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for t in 0..cf_h {
            l11 += l1(&p1[t], &gt1[t])?;
            l22 += l1(&p2[t], &gt2[t])?;
            l12 += l1(&p1[t], &gt2[t])?;
            l21 += l1(&p2[t], &gt1[t])?;
            pdiv += l1(&p1[t], &p2[t])?;
        }
        *div_sum += pdiv / (cf_h as f64);
        if gdiv > 0.0 && (l11 + l22) < (l12 + l21) {
            *matched += 1;
        }
    }
    Ok(())
}

struct EnvWarmup {
    env: Box<dyn Environment>,
    space: ActionSpace,
    pol_rng: Rng,
    policy: ScriptedPolicy,
    cur_info: StepInfo,
    ctx_frames: Vec<Image>,
    ctx_actions: Vec<Action>,
    prefix_terminated: bool,
}

fn warmup_env_prefix(
    env_name: &str,
    env_cfg: &EnvConfig,
    ep_seed: u64,
    pol_seed_parts: &[u64],
    ctx_len: usize,
) -> Result<EnvWarmup> {
    let mut env = create_env(env_name, env_cfg.clone())?;
    let space = env.action_space();
    let mut pol_rng = Rng::derive(pol_seed_parts);
    let mut policy = ScriptedPolicy::new(PolicyKind::default());
    policy.reset();
    let init = env.reset(ep_seed);
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
    ctx_frames.push(init.frame);
    let mut cur_info = init.info;
    let mut prefix_terminated = matches!(init.done, DoneFlag::Terminated);
    for _ in 0..ctx_len.saturating_sub(1) {
        let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
        let step_out = env.step(&a);
        prefix_terminated |= matches!(step_out.done, DoneFlag::Terminated);
        ctx_actions.push(a);
        ctx_frames.push(step_out.frame);
        cur_info = step_out.info;
    }
    Ok(EnvWarmup { env, space, pol_rng, policy, cur_info, ctx_frames, ctx_actions, prefix_terminated })
}

fn load_dataset_context(
    ds: &dyn WorldDataset,
    q: &QualifiedEpisode,
    space: &ActionSpace,
    start: usize,
    ctx_len: usize,
    target_size: [u32; 2],
) -> Result<(Vec<Image>, Vec<Action>)> {
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
    for k in 0..ctx_len {
        ctx_frames.push(fit_frame(ds.get_frame(q.ep, start + k)?, target_size));
        if k + 1 < ctx_len {
            ctx_actions.push(extract_action(&q.trans, space, start + k));
        }
    }
    Ok((ctx_frames, ctx_actions))
}

fn build_per_branch_z0<W: WorldModel>(
    model: &W,
    seeds: &[u64],
    rng_counter: u64,
    cfg: &SampleConfig,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let b = seeds.len();
    let codec = model.codec();
    let (c_z, ds) = (codec.latent_channels(), codec.spatial_downsample());
    let [w, h] = model.config().image_size;
    let (lh, lw) = ((h as usize) / ds, (w as usize) / ds);
    if cfg.deterministic_init {
        return Ok(Tensor::zeros_with([b, c_z, lh, lw], dtype, device)?);
    }
    let _ng = no_grad();
    let mut cache: Vec<(u64, Tensor)> = Vec::with_capacity(b);
    let mut parts: Vec<Tensor> = Vec::with_capacity(b);
    for &seed in seeds {
        if let Some((_, cached)) = cache.iter().find(|&&(s, _)| s == seed) {
            parts.push(cached.clone());
        } else {
            let mut step_rng = folo_core::rng::Rng::seed(mix_seed(&[seed, rng_counter, 0x574F_524C]));
            let z = Tensor::randn_on([1, c_z, lh, lw], 0.0, 1.0, dtype, device, &mut step_rng)?;
            cache.push((seed, z.clone()));
            parts.push(z);
        }
    }
    if b == 1 { Ok(parts.pop().expect("non-empty")) } else { Ok(Tensor::cat(&parts, 0)?) }
}

fn gather_state_subset(state: &BatchedRolloutState, slots: &[usize]) -> Result<BatchedRolloutState> {
    let (context, action_history, memory) = select_state_rows(
        &state.context,
        &state.action_history,
        state.memory.as_ref(),
        slots,
        state.context.device(),
        false,
    )?;
    Ok(BatchedRolloutState { context, action_history, memory, batch_size: slots.len(), ..*state })
}

/// Evaluate `cfg.max_episodes` built-in environment rollouts using either single-stream
/// [`RolloutEngine`] (`pool = None` or `max_episodes == 1`) or batched [`BatchedCorePool`].
pub(super) fn evaluate_env_episodes<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    pool: Option<&mut BatchedCorePool>,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
    out: &mut EnvBatchAccum<'_>,
) -> Result<()> {
    let total_eps = cfg.max_episodes;
    let use_batched = pool.is_some() && total_eps > 1;
    let batch_size = if use_batched { cfg.eval_batch_size.min(total_eps) } else { 1 };
    let mut runner = match pool {
        Some(p) if use_batched => EvalRunner::Batched { model: engine.model(), pool: p },
        _ => EvalRunner::Single(engine),
    };
    let ctx_len = runner.model().config().context_len;
    let is_gpu = runner.needs_padding();

    struct EnvSlot {
        w: EnvWarmup,
        ctx_last: Image,
        pred_prev: Image,
        gt_prev: Image,
    }

    for ep_start in (0..total_eps).step_by(batch_size) {
        let ep_end = (ep_start + batch_size).min(total_eps);
        let active_len = ep_end - ep_start;
        let padded_b = if is_gpu { batch_size } else { active_len };

        let mut slots = Batch::with_capacity(active_len);
        let mut raw_seeds = Batch::with_capacity(padded_b);
        for ep_idx in ep_start..ep_end {
            let ep_seed = mix_seed(&[cfg.seed, 0xE7A1_0001, ep_idx as u64]);
            let w = warmup_env_prefix(
                env_name,
                env_cfg,
                ep_seed,
                &[cfg.seed, 0xE7A1_0002, ep_idx as u64],
                ctx_len,
            )?;
            let ctx_last = w.ctx_frames.last().expect("non-empty").clone();
            slots.push(EnvSlot { w, pred_prev: ctx_last.clone(), gt_prev: ctx_last.clone(), ctx_last });
            raw_seeds.push(mix_seed(&[cfg.seed, ep_idx as u64]));
        }

        let ep_specs: Batch<(&[Image], &[Action])> =
            slots.iter().map(|s| (s.w.ctx_frames.as_slice(), s.w.ctx_actions.as_slice())).collect();
        let seeds = runner.reset_chunk(ep_specs, raw_seeds, padded_b)?;

        for step_i in 0..cfg.horizon {
            let mut step_actions = Batch::with_capacity(padded_b);
            let mut gts = Batch::with_capacity(active_len);
            for slot in &mut slots {
                let a = slot.w.policy.act(env_name, &slot.w.space, &slot.w.cur_info, &mut slot.w.pol_rng);
                let gt = slot.w.env.step(&a);
                slot.w.cur_info = gt.info.clone();
                step_actions.push(a);
                gts.push(gt);
            }
            let step = runner.step_chunk(
                StepSpec {
                    actions: &mut step_actions,
                    seeds: &seeds,
                    rng_counter: step_i as u64,
                    sample: &cfg.sample,
                    decode_frames: true,
                    need_rew: true,
                    need_done: true,
                    keep_z0: false,
                    padded_b,
                },
                Some(out.timer),
            )?;
            for ((slot_idx, slot), (gt, (is_finite, pred_img))) in
                slots.iter_mut().enumerate().zip(gts.into_iter().zip(step.frames.expect("env frames")))
            {
                out.record_step(
                    step_i,
                    &slot.ctx_last,
                    &mut slot.pred_prev,
                    &mut slot.gt_prev,
                    &mut slot.w.prefix_terminated,
                    is_finite,
                    pred_img,
                    gt,
                    step.rewards.as_ref().map(|v| v[slot_idx]),
                    step.dones.as_ref().map(|v| v[slot_idx]),
                    cfg.entity_color_tol,
                )?;
            }
        }
    }
    Ok(())
}

/// Evaluate `cfg.counterfactual_pairs` built-in environment ACS pairs with exact per-pair Common
/// Random Numbers, either single-stream (`pool = None`) or batched (`pool = Some`).
pub(super) fn evaluate_env_counterfactuals<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    pool: Option<&mut BatchedCorePool>,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
) -> Result<(f32, f32)> {
    let total_pairs = cfg.counterfactual_pairs;
    if total_pairs == 0 {
        return Ok((0.0, 0.0));
    }
    let ctx_len = engine.model().config().context_len;
    let cf_h = cfg.counterfactual_horizon;
    let dummy = pool.as_ref().map(|_| default_valid_action(&engine.model().config().action));
    let is_gpu = pool.is_some() && !engine.model().device().is_cpu();
    let pairs_per_chunk = if pool.is_some() { (cfg.eval_batch_size / 2).max(1).min(total_pairs) } else { 1 };
    let mut runner = match pool {
        Some(p) => EvalRunner::Batched { model: engine.model(), pool: p },
        None => EvalRunner::Single(engine),
    };
    let (mut eligible, mut matched, mut div_sum) = (0u64, 0u64, 0.0f64);

    for pair_start in (0..total_pairs).step_by(pairs_per_chunk) {
        let pair_end = (pair_start + pairs_per_chunk).min(total_pairs);
        let active_pairs = pair_end - pair_start;

        let mut warmups = Batch::with_capacity(active_pairs);
        let mut pairs = Batch::with_capacity(active_pairs);
        for pair_idx in pair_start..pair_end {
            let w = warmup_env_prefix(
                env_name,
                env_cfg,
                mix_seed(&[cfg.seed, 0xCF01_0001, pair_idx as u64]),
                &[cfg.seed, 0xCF01_0002, pair_idx as u64],
                ctx_len,
            )?;
            let (a1, a2) = pair_actions(&w.space, pair_idx);
            let (gt1, gt2) = rollout_gt_counterfactual_pair(w.env.as_ref(), &a1, &a2, cf_h);
            let seed = mix_seed(&[cfg.seed, 0xCF02, pair_idx as u64]);
            warmups.push((w.ctx_frames, w.ctx_actions, seed));
            pairs.push((a1, a2, gt1, gt2, Vec::with_capacity(cf_h), Vec::with_capacity(cf_h), true));
        }

        match &mut runner {
            EvalRunner::Single(eng) => {
                let (ref f, ref a, seed) = warmups[0];
                let (ref a1, ref a2, _, _, ref mut p1, ref mut p2, ref mut fin) = pairs[0];
                eng.reset_frames_with_actions(f, a, Some(seed))?;
                let branch = eng.fork_state();
                let advance =
                    |eng: &mut RolloutEngine<W>, act: &Action, dst: &mut Vec<Image>| -> Result<bool> {
                        for _ in 0..cf_h {
                            let Some(frame) =
                                eng.step_with_config(act, &cfg.sample)?.frame_image_checked()?
                            else {
                                return Ok(false);
                            };
                            dst.push(frame);
                        }
                        Ok(true)
                    };
                let first = advance(eng, a1, p1)?;
                eng.restore_state(branch)?;
                *fin = first && advance(eng, a2, p2)?;
            }
            EvalRunner::Batched { .. } => {
                let dummy = dummy.as_ref().expect("batched rollout");
                let padded_branches = (if is_gpu { pairs_per_chunk } else { active_pairs }) * 2;
                let mut ep_specs = Batch::with_capacity(padded_branches);
                let mut raw_seeds = Batch::with_capacity(padded_branches);
                for (f, a, seed) in &warmups {
                    for _ in 0..2 {
                        ep_specs.push((f.as_slice(), a.as_slice()));
                        raw_seeds.push(*seed);
                    }
                }
                let seeds = runner.reset_chunk(ep_specs, raw_seeds, padded_branches)?;
                for t in 0..cf_h {
                    if !pairs.iter().any(|p| p.6) {
                        break;
                    }
                    let mut acts = Batch::with_capacity(padded_branches);
                    for (a1, a2, _, _, _, _, fin) in &pairs {
                        let (b1, b2) = if *fin { (a1, a2) } else { (dummy, dummy) };
                        acts.push(b1.clone());
                        acts.push(b2.clone());
                    }
                    let step = runner.step_chunk(
                        StepSpec {
                            actions: &mut acts,
                            seeds: &seeds,
                            rng_counter: t as u64,
                            sample: &cfg.sample,
                            decode_frames: true,
                            need_rew: false,
                            need_done: false,
                            keep_z0: false,
                            padded_b: padded_branches,
                        },
                        None,
                    )?;
                    let mut iter = step.frames.expect("cf frames").into_iter();
                    for (_, _, _, _, p1, p2, fin) in &mut pairs {
                        let ((f1, i1), (f2, i2)) = (iter.next().unwrap(), iter.next().unwrap());
                        if *fin && f1 && f2 {
                            p1.push(i1);
                            p2.push(i2);
                        } else {
                            *fin = false;
                        }
                    }
                }
            }
        }

        for (_, _, gt1, gt2, p1, p2, fin) in &pairs {
            score_counterfactual_pair(
                gt1,
                gt2,
                fin.then_some((p1.as_slice(), p2.as_slice())),
                &mut eligible,
                &mut matched,
                &mut div_sum,
            )?;
        }
    }

    let acc = if eligible > 0 { (matched as f64 / eligible as f64) as f32 } else { 0.0 };
    let div = (div_sum / (total_pairs as f64)) as f32;
    Ok((acc, div))
}

/// Metrics shared across calls to [`evaluate_dataset_episodes`].
pub(super) struct DatasetAccum {
    pub acc: HorizonAccum,
    pub reward_acc: RewardDoneAccum,
    pub timer: StepTimer,
    pub acs_div_sum: f64,
    pub acs_acc_hits: u64,
    pub acs_pairs: u64,
}

/// Evaluate `qualifying` held-out dataset episodes using either single-stream [`RolloutEngine`]
/// (`cfg.eval_batch_size == 1 || qualifying.len() == 1`) or batched [`BatchedCorePool`], including
/// 1-step ACS probes and terminal-aligned reward/done probes.
pub(super) fn evaluate_dataset_episodes<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    ds: &dyn WorldDataset,
    qualifying: &[QualifiedEpisode],
    cfg: &WorldEvalConfig,
    out: &mut DatasetAccum,
) -> Result<()> {
    let use_batched = cfg.eval_batch_size > 1 && qualifying.len() > 1;
    let batch_size = if use_batched { cfg.eval_batch_size.min(qualifying.len()) } else { 1 };
    let mut pool = use_batched.then(|| BatchedCorePool::new(cfg.sample, engine.plans_enabled()));
    let mut runner = match pool.as_mut() {
        Some(p) => EvalRunner::Batched { model: engine.model(), pool: p },
        None => EvalRunner::Single(engine),
    };

    let ctx_len = runner.model().config().context_len;
    let target_size = runner.model().config().image_size;
    let h_steps = cfg.horizon;
    let space = ds.action_space();
    let is_gpu = runner.needs_padding();
    let initial_end_t = ctx_len - 1 + h_steps;

    let mut terminal_probes: Batch<(usize, usize, usize, usize, bool)> = Batch::new();

    struct DatasetSlot {
        qual_idx: usize,
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        ctx_last: Image,
        pred_prev: Image,
        gt_prev: Image,
        first_step: Option<(Image, Image, Action)>,
        has_rew: bool,
        has_done: bool,
        gt_already_terminated: bool,
        initial_saw_done: bool,
    }

    for chunk_start in (0..qualifying.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(qualifying.len());
        let active_len = chunk_end - chunk_start;
        let padded_b = if is_gpu { batch_size } else { active_len };

        let mut slots = Batch::with_capacity(active_len);
        let mut raw_seeds = Batch::with_capacity(padded_b);
        let (mut any_has_rew, mut any_has_done) = (false, false);
        for (offset, q) in qualifying[chunk_start..chunk_end].iter().enumerate() {
            let (ctx_frames, ctx_actions) = load_dataset_context(ds, q, space, 0, ctx_len, target_size)?;
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            let has_rew = ds.has_rewards() && q.trans.rewards.is_some();
            let has_done = ds.has_dones() && q.trans.dones.is_some();
            any_has_rew |= has_rew;
            any_has_done |= has_done;
            slots.push(DatasetSlot {
                qual_idx: chunk_start + offset,
                ctx_frames,
                ctx_actions,
                pred_prev: ctx_last.clone(),
                gt_prev: ctx_last.clone(),
                ctx_last,
                first_step: None,
                has_rew,
                has_done,
                gt_already_terminated: prefix_already_terminated(&q.trans, ctx_len, has_done),
                initial_saw_done: false,
            });
            raw_seeds.push(mix_seed(&[cfg.seed, q.ep as u64]));
        }

        let ep_specs: Batch<(&[Image], &[Action])> =
            slots.iter().map(|s| (s.ctx_frames.as_slice(), s.ctx_actions.as_slice())).collect();
        let seeds = runner.reset_chunk(ep_specs, raw_seeds, padded_b)?;
        let need_acs_budget = out.acs_pairs < cfg.counterfactual_pairs as u64;
        let initial_state = need_acs_budget.then(|| runner.fork_chunk(padded_b, seeds[0])).transpose()?;
        let mut step0_z0: Option<Tensor> = None;

        for step_i in 0..h_steps {
            let t_idx = ctx_len - 1 + step_i;
            let mut step_actions = Batch::with_capacity(padded_b);
            let mut gt_frames = Batch::with_capacity(active_len);
            for slot in &slots {
                let q = &qualifying[slot.qual_idx];
                step_actions.push(extract_action(&q.trans, space, t_idx));
                gt_frames.push(fit_frame(ds.get_frame(q.ep, ctx_len + step_i)?, target_size));
            }
            let step = runner.step_chunk(
                StepSpec {
                    actions: &mut step_actions,
                    seeds: &seeds,
                    rng_counter: step_i as u64,
                    sample: &cfg.sample,
                    decode_frames: true,
                    need_rew: any_has_rew,
                    need_done: any_has_done,
                    keep_z0: step_i == 0 && need_acs_budget,
                    padded_b,
                },
                Some(&mut out.timer),
            )?;
            if step_i == 0 && need_acs_budget {
                step0_z0 = step.z0;
            }
            for ((slot_idx, slot), (gt_frame, (is_finite, pred_img))) in
                slots.iter_mut().enumerate().zip(gt_frames.into_iter().zip(step.frames.expect("ds frames")))
            {
                if is_finite {
                    if step_i == 0 {
                        slot.first_step =
                            Some((gt_frame.clone(), pred_img.clone(), step_actions[slot_idx].clone()));
                    }
                    out.acc.add_step(
                        step_i,
                        &slot.ctx_last,
                        &slot.pred_prev,
                        &pred_img,
                        &slot.gt_prev,
                        &gt_frame,
                    )?;
                } else {
                    out.acc.mark_non_finite(step_i);
                }
                slot.pred_prev = pred_img;
                if slot.has_rew || slot.has_done {
                    let q = &qualifying[slot.qual_idx];
                    record_dataset_rd(
                        &mut out.reward_acc,
                        &q.trans,
                        t_idx,
                        slot.has_rew,
                        slot.has_done,
                        slot.has_rew.then(|| step.rewards.as_ref().map(|v| v[slot_idx])).flatten(),
                        slot.has_done.then(|| step.dones.as_ref().map(|v| v[slot_idx])).flatten(),
                        &mut slot.gt_already_terminated,
                        Some(&mut slot.initial_saw_done),
                    );
                }
                slot.gt_prev = gt_frame;
            }
        }

        // 1-step counterfactual divergence & accuracy probe against contrasting actions.
        if let Some(init_snap) = initial_state {
            let mut eligible_acs = Batch::new();
            let mut remaining = (cfg.counterfactual_pairs as u64).saturating_sub(out.acs_pairs);
            for (slot_idx, slot) in slots.iter_mut().enumerate() {
                if remaining == 0 {
                    break;
                }
                if let Some((gt1, pred1, act1)) = slot.first_step.take()
                    && let Some(alt) = contrasting_action(space, &act1)
                {
                    eligible_acs.push((slot_idx, gt1, pred1, alt));
                    remaining -= 1;
                }
            }
            if !eligible_acs.is_empty() {
                let (alt_frames, indexed_by_slot) = match (&mut runner, init_snap) {
                    (EvalRunner::Single(eng), ChunkSnapshot::Single(st)) => {
                        eng.restore_state(st)?;
                        let step = eng.step_with_config(&eligible_acs[0].3, &cfg.sample)?;
                        // A non-finite counterfactual counts as a miss without a second download.
                        let alt = step.frame_image_checked()?.map(|img| (true, img));
                        (alt.into_iter().collect(), false)
                    }
                    (EvalRunner::Batched { model, pool }, ChunkSnapshot::Batched(init_state)) => {
                        let z0_first = step0_z0.expect("saved step-0 z0");
                        if is_gpu || eligible_acs.len() == padded_b {
                            let core = pool.get_or_create(*model, padded_b, seeds[0])?;
                            core.restore_state(*model, init_state)?;
                            let mut alt_actions =
                                vec![default_valid_action(&model.config().action); padded_b];
                            for (slot_idx, _, _, alt) in &eligible_acs {
                                alt_actions[*slot_idx] = alt.clone();
                            }
                            let all = core
                                .step_batch_inner(*model, &alt_actions, Some(z0_first), &cfg.sample, true)?
                                .frame_images_checked()?;
                            (Batch::from_vec(all), true)
                        } else {
                            let sub_slots: Vec<usize> = eligible_acs.iter().map(|(i, ..)| *i).collect();
                            let sub_state = gather_state_subset(&init_state, &sub_slots)?;
                            let sub_z0 = {
                                let _ng = no_grad();
                                let ids: Vec<u32> = sub_slots.iter().map(|&s| s as u32).collect();
                                z0_first.index_select(0, &Tensor::from_vec(ids, [sub_slots.len()])?)?
                            };
                            let alt_actions: Vec<Action> =
                                eligible_acs.iter().map(|(_, _, _, a)| a.clone()).collect();
                            let sub_core =
                                pool.get_or_create(*model, sub_slots.len(), seeds[sub_slots[0]])?;
                            sub_core.restore_state(*model, sub_state)?;
                            let sub = sub_core
                                .step_batch_inner(*model, &alt_actions, Some(sub_z0), &cfg.sample, true)?
                                .frame_images_checked()?;
                            (Batch::from_vec(sub), false)
                        }
                    }
                    _ => unreachable!(),
                };
                for (i, (slot_idx, gt1, pred1, _)) in eligible_acs.iter().enumerate() {
                    let idx = if indexed_by_slot { *slot_idx } else { i };
                    if let Some((true, pred_alt)) = alt_frames.get(idx) {
                        out.acs_div_sum += l1(pred1, pred_alt)?;
                        if l1(pred1, gt1)? < l1(pred_alt, gt1)? {
                            out.acs_acc_hits += 1;
                        }
                    }
                    out.acs_pairs += 1;
                }
            }
        }

        let model_predicts_rd = runner.model().config().predict_reward_done;
        for slot in &slots {
            let q = &qualifying[slot.qual_idx];
            if let Some((probe_first_t, probe_ctx_start)) = terminal_probe_window(
                &q.trans,
                slot.has_done,
                model_predicts_rd || slot.initial_saw_done,
                ctx_len,
                h_steps,
                initial_end_t,
                q.expected_trans,
            ) {
                terminal_probes.push((slot.qual_idx, q.ep, probe_first_t, probe_ctx_start, slot.has_rew));
            }
        }
    }

    // Latent-only (`decode_frames = false`) terminal-aligned reward/done probes.
    if !terminal_probes.is_empty() {
        let term_batch = if use_batched { cfg.eval_batch_size.min(terminal_probes.len()) } else { 1 };
        for probe_chunk in terminal_probes.chunks(term_batch) {
            let active_len = probe_chunk.len();
            let padded_b = if is_gpu { term_batch } else { active_len };
            let mut ctx_data = Batch::with_capacity(active_len);
            let mut raw_seeds = Batch::with_capacity(padded_b);
            let mut any_has_rew = false;
            for &(qual_idx, ep, _, probe_ctx_start, has_rew) in probe_chunk {
                any_has_rew |= has_rew;
                ctx_data.push(load_dataset_context(
                    ds,
                    &qualifying[qual_idx],
                    space,
                    probe_ctx_start,
                    ctx_len,
                    target_size,
                )?);
                raw_seeds.push(mix_seed(&[cfg.seed, 0x7E43_0001, ep as u64]));
            }
            let ep_specs: Batch<(&[Image], &[Action])> =
                ctx_data.iter().map(|(f, a)| (f.as_slice(), a.as_slice())).collect();
            let seeds = runner.reset_chunk(ep_specs, raw_seeds, padded_b)?;

            // The single-stream probe advances through the overlap without reading its heads.
            let skip = if use_batched { 0 } else { initial_end_t.saturating_sub(probe_chunk[0].2) };
            for step_i in 0..h_steps {
                let mut step_actions = Batch::with_capacity(padded_b);
                for &(qi, _, pft, ..) in probe_chunk {
                    step_actions.push(extract_action(&qualifying[qi].trans, space, pft + step_i));
                }
                let step = runner.step_chunk(
                    StepSpec {
                        actions: &mut step_actions,
                        seeds: &seeds,
                        rng_counter: step_i as u64,
                        sample: &cfg.sample,
                        decode_frames: false,
                        need_rew: step_i >= skip && any_has_rew,
                        need_done: step_i >= skip,
                        keep_z0: false,
                        padded_b,
                    },
                    None,
                )?;
                for (slot_idx, &(qual_idx, _, probe_first_t, _, has_rew)) in probe_chunk.iter().enumerate() {
                    let t_idx = probe_first_t + step_i;
                    if t_idx >= initial_end_t {
                        let mut dummy_term = false;
                        record_dataset_rd(
                            &mut out.reward_acc,
                            &qualifying[qual_idx].trans,
                            t_idx,
                            has_rew,
                            true,
                            has_rew.then(|| step.rewards.as_ref().map(|v| v[slot_idx])).flatten(),
                            step.dones.as_ref().map(|v| v[slot_idx]),
                            &mut dummy_term,
                            None,
                        );
                    }
                }
            }
        }
    }

    Ok(())
}
