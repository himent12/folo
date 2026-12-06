//! Batched GPU rollout evaluation helpers over [`BatchedRolloutCore`] for [`super::WorldEvaluator`].
//!
//! Batches multi-episode environment rollouts, counterfactual ACS pairs (preserving exact Common
//! Random Numbers per pair), held-out dataset rollouts, 1-step dataset ACS probes, and latent-only
//! terminal-aligned reward/done probes while preserving per-episode Philox noise parity with
//! single-stream [`crate::RolloutEngine`].

use std::collections::HashMap;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, DoneFlag, EnvConfig, Environment, Policy, PolicyKind, ScriptedPolicy, WorldDataset, create_env,
    l1, mean_tracking_error, track_entities_by_color, visibility_recall,
};
use folo_data::{Image, Rng, mix_seed};

use super::WorldEvalConfig;
use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, contrasting_action, pair_actions};
use super::dataset::{QualifiedEpisode, extract_action, fit_frame};
use crate::batched_rollout::{BatchedRolloutCore, BatchedRolloutState};
use crate::config::WorldActionConfig;
use crate::error::Result;
use crate::model::WorldModel;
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

/// Shared metric accumulators updated in deterministic episode order by
/// [`evaluate_env_episodes_batched`].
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

/// Construct a `[B, C_z, H_z, W_z]` device-resident Philox noise batch whose `i`-th slice matches
/// `RolloutEngine` seeded with `seeds[i]` at `rng_counter`.
///
/// Deduplicates repeated seeds (such as Common Random Numbers counterfactual pairs `[s0, s0, s1, s1]`
/// or inactive GPU padding slots) so each unique seed runs only one on-device Philox dispatch.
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
    let c_z = codec.latent_channels();
    let ds = codec.spatial_downsample();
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
    let _ng = no_grad();
    let ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
    let mut idx = Tensor::from_vec(ids, [slots.len()])?;
    let dev = state.context.device();
    if !dev.is_cpu() {
        idx = idx.to_device(dev)?;
    }
    let context = state.context.index_select(0, &idx)?;
    let action_history = state.action_history.index_select(0, &idx)?;
    let memory = state.memory.as_ref().map(|m| m.index_select(0, &idx)).transpose()?;
    Ok(BatchedRolloutState {
        context,
        action_history,
        memory,
        batch_size: slots.len(),
        step: state.step,
        seed: state.seed,
        rng_counter: state.rng_counter,
    })
}

/// Evaluate `cfg.max_episodes` built-in environment rollouts in parallel batches of up to
/// `cfg.eval_batch_size`, preserving per-episode RNG/noise parity and deterministic metric order.
pub(super) fn evaluate_env_episodes_batched<W: WorldModel>(
    model: &W,
    pool: &mut BatchedCorePool,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
    out: &mut EnvBatchAccum<'_>,
) -> Result<()> {
    let ctx_len = model.config().context_len;
    let h_steps = cfg.horizon;
    let total_eps = cfg.max_episodes;
    let batch_size = cfg.eval_batch_size.min(total_eps);
    let is_gpu = !model.device().is_cpu();
    let dummy_action = default_valid_action(&model.config().action);

    struct EnvSlot {
        env: Box<dyn Environment>,
        space: folo_data::world::ActionSpace,
        pol_rng: Rng,
        policy: ScriptedPolicy,
        cur_info: folo_data::world::StepInfo,
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        ctx_last: Image,
        pred_prev: Image,
        gt_prev: Image,
        gt_already_terminated: bool,
        rollout_seed: u64,
    }

    let mut ep_start = 0usize;
    while ep_start < total_eps {
        let ep_end = (ep_start + batch_size).min(total_eps);
        let active_len = ep_end - ep_start;
        let padded_b = if is_gpu { batch_size } else { active_len };

        let mut slots = Vec::with_capacity(active_len);
        for ep_idx in ep_start..ep_end {
            let mut env = create_env(env_name, env_cfg.clone())?;
            let space = env.action_space();
            let ep_seed = mix_seed(&[cfg.seed, 0xE7A1_0001, ep_idx as u64]);
            let mut pol_rng = Rng::derive(&[cfg.seed, 0xE7A1_0002, ep_idx as u64]);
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
                if matches!(step_out.done, DoneFlag::Terminated) {
                    prefix_terminated = true;
                }
                ctx_actions.push(a);
                ctx_frames.push(step_out.frame);
                cur_info = step_out.info;
            }
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            let pred_prev = ctx_last.clone();
            let gt_prev = ctx_last.clone();
            slots.push(EnvSlot {
                env,
                space,
                pol_rng,
                policy,
                cur_info,
                ctx_frames,
                ctx_actions,
                ctx_last,
                pred_prev,
                gt_prev,
                gt_already_terminated: prefix_terminated,
                rollout_seed: mix_seed(&[cfg.seed, ep_idx as u64]),
            });
        }

        let mut ep_specs: Vec<(&[Image], &[Action])> = Vec::with_capacity(padded_b);
        let mut seeds = Vec::with_capacity(padded_b);
        for slot in &slots {
            ep_specs.push((&slot.ctx_frames, &slot.ctx_actions));
            seeds.push(slot.rollout_seed);
        }
        while ep_specs.len() < padded_b {
            ep_specs.push((&slots[0].ctx_frames, &slots[0].ctx_actions));
            seeds.push(slots[0].rollout_seed);
        }

        let core = pool.get_or_create(model, padded_b, seeds[0])?;
        core.reset_batch_frames_with_actions(model, &ep_specs, Some(seeds[0]))?;
        let device = core.device();
        let dtype = core.dtype();

        for step_i in 0..h_steps {
            let mut step_actions = Vec::with_capacity(padded_b);
            let mut gts = Vec::with_capacity(active_len);
            for slot in &mut slots {
                let a = slot.policy.act(env_name, &slot.space, &slot.cur_info, &mut slot.pol_rng);
                let gt = slot.env.step(&a);
                slot.cur_info = gt.info.clone();
                step_actions.push(a);
                gts.push(gt);
            }
            while step_actions.len() < padded_b {
                step_actions.push(dummy_action.clone());
            }

            let z0 = build_per_branch_z0(model, &seeds, step_i as u64, &cfg.sample, device, dtype)?;
            let t0 = out.timer.mark();
            let pred = core.step_batch_inner(model, &step_actions, Some(z0), &cfg.sample, true)?;
            let checked_frames = pred.frame_images_checked()?;
            out.timer.record_batch(t0, active_len as u64);

            let rewards_opt = pred.rewards_raw()?;
            let dones_opt = pred.dones_checked()?;

            for ((slot_idx, slot), (gt, (is_finite, pred_img))) in
                slots.iter_mut().enumerate().zip(gts.into_iter().zip(checked_frames))
            {
                if is_finite {
                    out.acc.add_step(
                        step_i,
                        &slot.ctx_last,
                        &slot.pred_prev,
                        &pred_img,
                        &slot.gt_prev,
                        &gt.frame,
                    )?;
                    if !gt.info.entities.is_empty() {
                        let tracks =
                            track_entities_by_color(&pred_img, &gt.info.entities, cfg.entity_color_tol);
                        if let Some(err) = mean_tracking_error(&tracks) {
                            *out.ent_err_sum += err as f64;
                            *out.ent_err_n += 1;
                        }
                        *out.ent_vis_sum += visibility_recall(&tracks) as f64;
                        *out.ent_vis_n += 1;
                    }
                    slot.pred_prev = pred_img;
                } else {
                    out.acc.mark_non_finite(step_i);
                    slot.pred_prev = pred_img;
                }
                let pred_r = rewards_opt.as_ref().map(|v| v[slot_idx]);
                let pred_d = dones_opt.as_ref().map(|v| v[slot_idx]);
                out.reward_acc.record(pred_r, gt.reward, pred_d, gt.done, slot.gt_already_terminated);
                if matches!(gt.done, DoneFlag::Terminated) {
                    slot.gt_already_terminated = true;
                }
                slot.gt_prev = gt.frame;
            }
        }

        ep_start = ep_end;
    }
    Ok(())
}

/// Evaluate `cfg.counterfactual_pairs` built-in environment ACS pairs in parallel batches of
/// `[pair_0_A, pair_0_B, pair_1_A, pair_1_B, ...]` with exact per-pair Common Random Numbers.
pub(super) fn evaluate_env_counterfactuals_batched<W: WorldModel>(
    model: &W,
    pool: &mut BatchedCorePool,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
) -> Result<(f32, f32)> {
    let total_pairs = cfg.counterfactual_pairs;
    if total_pairs == 0 {
        return Ok((0.0, 0.0));
    }
    let ctx_len = model.config().context_len;
    let cf_h = cfg.counterfactual_horizon;
    let pairs_per_chunk = (cfg.eval_batch_size / 2).max(1).min(total_pairs);
    let is_gpu = !model.device().is_cpu();
    let dummy_action = default_valid_action(&model.config().action);

    let mut eligible = 0u64;
    let mut matched = 0u64;
    let mut div_sum = 0.0f64;

    struct CfPair {
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        a1: Action,
        a2: Action,
        gt1: Vec<Image>,
        gt2: Vec<Image>,
        p1: Vec<Image>,
        p2: Vec<Image>,
        seed: u64,
        finite: bool,
    }

    let mut pair_start = 0usize;
    while pair_start < total_pairs {
        let pair_end = (pair_start + pairs_per_chunk).min(total_pairs);
        let active_pairs = pair_end - pair_start;
        let padded_pairs = if is_gpu { pairs_per_chunk } else { active_pairs };
        let padded_branches = padded_pairs * 2;

        let mut pairs = Vec::with_capacity(active_pairs);
        for pair_idx in pair_start..pair_end {
            let mut env = create_env(env_name, env_cfg.clone())?;
            let space = env.action_space();
            let ep_seed = mix_seed(&[cfg.seed, 0xCF01_0001, pair_idx as u64]);
            let mut pol_rng = Rng::derive(&[cfg.seed, 0xCF01_0002, pair_idx as u64]);
            let mut policy = ScriptedPolicy::new(PolicyKind::default());
            policy.reset();

            let init = env.reset(ep_seed);
            let mut ctx_frames = Vec::with_capacity(ctx_len);
            let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
            ctx_frames.push(init.frame);
            let mut cur_info = init.info;
            for _ in 0..ctx_len.saturating_sub(1) {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let out = env.step(&a);
                ctx_actions.push(a);
                ctx_frames.push(out.frame);
                cur_info = out.info;
            }

            let (a1, a2) = pair_actions(&space, pair_idx);
            let mut gt_env1 = env.clone_box();
            let mut gt_env2 = env.clone_box();
            let mut gt1 = Vec::with_capacity(cf_h);
            let mut gt2 = Vec::with_capacity(cf_h);
            for _ in 0..cf_h {
                gt1.push(gt_env1.step(&a1).frame);
                gt2.push(gt_env2.step(&a2).frame);
            }

            pairs.push(CfPair {
                ctx_frames,
                ctx_actions,
                a1,
                a2,
                gt1,
                gt2,
                p1: Vec::with_capacity(cf_h),
                p2: Vec::with_capacity(cf_h),
                seed: mix_seed(&[cfg.seed, 0xCF02, pair_idx as u64]),
                finite: true,
            });
        }

        let mut ep_specs: Vec<(&[Image], &[Action])> = Vec::with_capacity(padded_branches);
        let mut seeds = Vec::with_capacity(padded_branches);
        for pair in &pairs {
            ep_specs.push((&pair.ctx_frames, &pair.ctx_actions));
            ep_specs.push((&pair.ctx_frames, &pair.ctx_actions));
            seeds.push(pair.seed);
            seeds.push(pair.seed);
        }
        while ep_specs.len() < padded_branches {
            ep_specs.push((&pairs[0].ctx_frames, &pairs[0].ctx_actions));
            seeds.push(pairs[0].seed);
        }

        let core = pool.get_or_create(model, padded_branches, seeds[0])?;
        core.reset_batch_frames_with_actions(model, &ep_specs, Some(seeds[0]))?;
        let device = core.device();
        let dtype = core.dtype();

        for t in 0..cf_h {
            if !pairs.iter().any(|p| p.finite) {
                break;
            }
            let mut step_actions = Vec::with_capacity(padded_branches);
            for pair in &pairs {
                if pair.finite {
                    step_actions.push(pair.a1.clone());
                    step_actions.push(pair.a2.clone());
                } else {
                    step_actions.push(dummy_action.clone());
                    step_actions.push(dummy_action.clone());
                }
            }
            while step_actions.len() < padded_branches {
                step_actions.push(dummy_action.clone());
            }

            let z0 = build_per_branch_z0(model, &seeds, t as u64, &cfg.sample, device, dtype)?;
            let step = core.step_batch_inner(model, &step_actions, Some(z0), &cfg.sample, true)?;
            let checked = step.frame_images_checked()?;
            let mut iter = checked.into_iter();
            for pair in &mut pairs {
                let (fin1, img1) = iter.next().expect("branch A");
                let (fin2, img2) = iter.next().expect("branch B");
                if !pair.finite {
                    continue;
                }
                if fin1 && fin2 {
                    pair.p1.push(img1);
                    pair.p2.push(img2);
                } else {
                    pair.finite = false;
                }
            }
        }

        for pair in &pairs {
            let mut gdiv = 0.0;
            for t in 0..cf_h {
                gdiv += l1(&pair.gt1[t], &pair.gt2[t])?;
            }
            if gdiv > 0.0 {
                eligible += 1;
            }
            if pair.finite {
                let (mut l11, mut l22, mut l12, mut l21, mut pdiv) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for t in 0..cf_h {
                    l11 += l1(&pair.p1[t], &pair.gt1[t])?;
                    l22 += l1(&pair.p2[t], &pair.gt2[t])?;
                    l12 += l1(&pair.p1[t], &pair.gt2[t])?;
                    l21 += l1(&pair.p2[t], &pair.gt1[t])?;
                    pdiv += l1(&pair.p1[t], &pair.p2[t])?;
                }
                div_sum += pdiv / (cf_h as f64);
                if gdiv > 0.0 && (l11 + l22) < (l12 + l21) {
                    matched += 1;
                }
            }
        }

        pair_start = pair_end;
    }

    let acc = if eligible > 0 { (matched as f64 / eligible as f64) as f32 } else { 0.0 };
    let div = (div_sum / (total_pairs as f64)) as f32;
    Ok((acc, div))
}

/// Result accumulators produced by [`evaluate_dataset_batched`].
pub(super) struct DatasetBatchOutput {
    pub acc: HorizonAccum,
    pub reward_acc: RewardDoneAccum,
    pub timer: StepTimer,
    pub acs_div_sum: f64,
    pub acs_acc_hits: u64,
    pub acs_pairs: u64,
}

/// Evaluate `qualifying` held-out dataset episodes in parallel batches of up to
/// `cfg.eval_batch_size`, including batched 1-step ACS probes and latent-only batched
/// terminal-aligned reward/done probes.
pub(super) fn evaluate_dataset_batched<W: WorldModel>(
    model: &W,
    plans_enabled: bool,
    ds: &dyn WorldDataset,
    qualifying: &[QualifiedEpisode],
    cfg: &WorldEvalConfig,
) -> Result<DatasetBatchOutput> {
    let ctx_len = model.config().context_len;
    let target_size = model.config().image_size;
    let h_steps = cfg.horizon;
    let space = ds.action_space();
    let batch_size = cfg.eval_batch_size.min(qualifying.len());
    let is_gpu = !model.device().is_cpu();
    let dummy_action = default_valid_action(&model.config().action);
    let initial_end_t = ctx_len - 1 + h_steps;

    let mut acc = HorizonAccum::new(h_steps);
    let mut reward_acc = RewardDoneAccum::default();
    let mut timer = StepTimer::new();
    let mut acs_div_sum = 0.0f64;
    let mut acs_acc_hits = 0u64;
    let mut acs_pairs = 0u64;

    let mut pool = BatchedCorePool::new(cfg.sample, plans_enabled);

    struct TerminalProbeSpec {
        qual_idx: usize,
        ep: usize,
        probe_first_t: usize,
        probe_ctx_start: usize,
        has_rew: bool,
    }
    let mut terminal_probes: Vec<TerminalProbeSpec> = Vec::new();

    struct DatasetSlot {
        qual_idx: usize,
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        ctx_last: Image,
        pred_prev: Image,
        gt_prev: Image,
        first_gt: Option<Image>,
        first_pred: Option<Image>,
        first_act: Option<Action>,
        has_rew: bool,
        has_done: bool,
        gt_already_terminated: bool,
        initial_saw_done: bool,
        rollout_seed: u64,
    }

    let mut chunk_start = 0usize;
    while chunk_start < qualifying.len() {
        let chunk_end = (chunk_start + batch_size).min(qualifying.len());
        let active_len = chunk_end - chunk_start;
        let padded_b = if is_gpu { batch_size } else { active_len };

        let mut slots = Vec::with_capacity(active_len);
        let mut any_has_rew = false;
        let mut any_has_done = false;
        for (offset, q) in qualifying[chunk_start..chunk_end].iter().enumerate() {
            let mut ctx_frames = Vec::with_capacity(ctx_len);
            let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
            for k in 0..ctx_len {
                ctx_frames.push(fit_frame(ds.get_frame(q.ep, k)?, target_size));
                if k + 1 < ctx_len {
                    ctx_actions.push(extract_action(&q.trans, space, k));
                }
            }
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            let has_rew = ds.has_rewards() && q.trans.rewards.is_some();
            let has_done = ds.has_dones() && q.trans.dones.is_some();
            any_has_rew |= has_rew;
            any_has_done |= has_done;
            let gt_already_terminated = has_done
                && q.trans.dones.as_ref().is_some_and(|d| {
                    d[..ctx_len.saturating_sub(1)].iter().any(|f| matches!(f, DoneFlag::Terminated))
                });
            let pred_prev = ctx_last.clone();
            let gt_prev = ctx_last.clone();
            slots.push(DatasetSlot {
                qual_idx: chunk_start + offset,
                ctx_frames,
                ctx_actions,
                ctx_last,
                pred_prev,
                gt_prev,
                first_gt: None,
                first_pred: None,
                first_act: None,
                has_rew,
                has_done,
                gt_already_terminated,
                initial_saw_done: false,
                rollout_seed: mix_seed(&[cfg.seed, q.ep as u64]),
            });
        }

        let mut ep_specs: Vec<(&[Image], &[Action])> = Vec::with_capacity(padded_b);
        let mut seeds = Vec::with_capacity(padded_b);
        for slot in &slots {
            ep_specs.push((&slot.ctx_frames, &slot.ctx_actions));
            seeds.push(slot.rollout_seed);
        }
        while ep_specs.len() < padded_b {
            ep_specs.push((&slots[0].ctx_frames, &slots[0].ctx_actions));
            seeds.push(slots[0].rollout_seed);
        }

        let core = pool.get_or_create(model, padded_b, seeds[0])?;
        core.reset_batch_frames_with_actions(model, &ep_specs, Some(seeds[0]))?;
        let need_acs_budget = acs_pairs < cfg.counterfactual_pairs as u64;
        let initial_state = need_acs_budget.then(|| core.fork_state());
        let device = core.device();
        let dtype = core.dtype();
        let mut step0_z0: Option<Tensor> = None;

        for step_i in 0..h_steps {
            let t_idx = ctx_len - 1 + step_i;
            let mut step_actions = Vec::with_capacity(padded_b);
            let mut gt_frames = Vec::with_capacity(active_len);
            for slot in &slots {
                let q = &qualifying[slot.qual_idx];
                step_actions.push(extract_action(&q.trans, space, t_idx));
                gt_frames.push(fit_frame(ds.get_frame(q.ep, ctx_len + step_i)?, target_size));
            }
            while step_actions.len() < padded_b {
                step_actions.push(dummy_action.clone());
            }

            let z0 = build_per_branch_z0(model, &seeds, step_i as u64, &cfg.sample, device, dtype)?;
            if step_i == 0 && need_acs_budget {
                step0_z0 = Some(z0.clone());
            }

            let t0 = timer.mark();
            let pred = core.step_batch_inner(model, &step_actions, Some(z0), &cfg.sample, true)?;
            let checked_frames = pred.frame_images_checked()?;
            timer.record_batch(t0, active_len as u64);

            let rewards_opt = if any_has_rew { pred.rewards_raw()? } else { None };
            let dones_opt = if any_has_done { pred.dones_checked()? } else { None };

            for ((slot_idx, slot), (gt_frame, (is_finite, pred_img))) in
                slots.iter_mut().enumerate().zip(gt_frames.into_iter().zip(checked_frames))
            {
                if is_finite {
                    if step_i == 0 {
                        slot.first_gt = Some(gt_frame.clone());
                        slot.first_pred = Some(pred_img.clone());
                        slot.first_act = Some(step_actions[slot_idx].clone());
                    }
                    acc.add_step(
                        step_i,
                        &slot.ctx_last,
                        &slot.pred_prev,
                        &pred_img,
                        &slot.gt_prev,
                        &gt_frame,
                    )?;
                    slot.pred_prev = pred_img;
                } else {
                    acc.mark_non_finite(step_i);
                    slot.pred_prev = pred_img;
                }
                if slot.has_rew || slot.has_done {
                    let q = &qualifying[slot.qual_idx];
                    let gt_r =
                        if slot.has_rew { q.trans.rewards.as_ref().map_or(0.0, |v| v[t_idx]) } else { 0.0 };
                    let gt_d = if slot.has_done {
                        q.trans.dones.as_ref().map_or(DoneFlag::Running, |v| v[t_idx])
                    } else {
                        DoneFlag::Running
                    };
                    let pred_r = if slot.has_rew { rewards_opt.as_ref().map(|v| v[slot_idx]) } else { None };
                    let pred_d = if slot.has_done { dones_opt.as_ref().map(|v| v[slot_idx]) } else { None };
                    if pred_d.is_some() {
                        slot.initial_saw_done = true;
                    }
                    reward_acc.record(pred_r, gt_r, pred_d, gt_d, slot.gt_already_terminated);
                    if matches!(gt_d, DoneFlag::Terminated) {
                        slot.gt_already_terminated = true;
                    }
                }
                slot.gt_prev = gt_frame;
            }
        }

        // Batched 1-step counterfactual divergence & accuracy probe against contrasting actions.
        if let (Some(init_state), Some(z0_first)) = (initial_state, step0_z0) {
            let mut eligible_acs: Vec<(usize, Image, Image, Action)> = Vec::new();
            let mut remaining = (cfg.counterfactual_pairs as u64).saturating_sub(acs_pairs);
            for (slot_idx, slot) in slots.iter_mut().enumerate() {
                if remaining == 0 {
                    break;
                }
                if let (Some(gt1), Some(pred1), Some(act1)) =
                    (slot.first_gt.take(), slot.first_pred.take(), slot.first_act.take())
                    && let Some(alt) = contrasting_action(space, &act1)
                {
                    eligible_acs.push((slot_idx, gt1, pred1, alt));
                    remaining -= 1;
                }
            }
            if !eligible_acs.is_empty() {
                if is_gpu || eligible_acs.len() == padded_b {
                    let core = pool.get_or_create(model, padded_b, seeds[0])?;
                    core.restore_state(model, init_state)?;
                    let mut alt_actions = vec![dummy_action.clone(); padded_b];
                    for (slot_idx, _, _, alt) in &eligible_acs {
                        alt_actions[*slot_idx] = alt.clone();
                    }
                    let alt_step =
                        core.step_batch_inner(model, &alt_actions, Some(z0_first), &cfg.sample, true)?;
                    let alt_frames = alt_step.frame_images_checked()?;
                    for (slot_idx, gt1, pred1, _) in &eligible_acs {
                        let (is_finite, ref pred_alt) = alt_frames[*slot_idx];
                        if is_finite {
                            let div = l1(pred1, pred_alt)?;
                            acs_div_sum += div;
                            if l1(pred1, gt1)? < l1(pred_alt, gt1)? {
                                acs_acc_hits += 1;
                            }
                        }
                        acs_pairs += 1;
                    }
                } else {
                    let sub_slots: Vec<usize> = eligible_acs.iter().map(|(idx, _, _, _)| *idx).collect();
                    let sub_state = gather_state_subset(&init_state, &sub_slots)?;
                    let sub_z0 = {
                        let _ng = no_grad();
                        let ids: Vec<u32> = sub_slots.iter().map(|&s| s as u32).collect();
                        let idx = Tensor::from_vec(ids, [sub_slots.len()])?;
                        z0_first.index_select(0, &idx)?
                    };
                    let alt_actions: Vec<Action> =
                        eligible_acs.iter().map(|(_, _, _, alt)| alt.clone()).collect();
                    let sub_core = pool.get_or_create(model, sub_slots.len(), seeds[sub_slots[0]])?;
                    sub_core.restore_state(model, sub_state)?;
                    let alt_step =
                        sub_core.step_batch_inner(model, &alt_actions, Some(sub_z0), &cfg.sample, true)?;
                    let alt_frames = alt_step.frame_images_checked()?;
                    for ((_, gt1, pred1, _), (is_finite, pred_alt)) in
                        eligible_acs.iter().zip(alt_frames.iter())
                    {
                        if *is_finite {
                            let div = l1(pred1, pred_alt)?;
                            acs_div_sum += div;
                            if l1(pred1, gt1)? < l1(pred_alt, gt1)? {
                                acs_acc_hits += 1;
                            }
                        }
                        acs_pairs += 1;
                    }
                }
            }
        }

        // Queue qualifying terminal-aligned reward/done probes in deterministic episode order.
        for slot in &slots {
            let q = &qualifying[slot.qual_idx];
            if slot.has_done
                && (model.config().predict_reward_done || slot.initial_saw_done)
                && let Some(term_t) = q
                    .trans
                    .dones
                    .as_ref()
                    .and_then(|d| d.iter().position(|f| matches!(f, DoneFlag::Terminated)))
                && term_t >= initial_end_t
                && term_t < q.expected_trans
            {
                let probe_first_t = term_t + 1 - h_steps;
                let probe_ctx_start = probe_first_t - (ctx_len - 1);
                terminal_probes.push(TerminalProbeSpec {
                    qual_idx: slot.qual_idx,
                    ep: q.ep,
                    probe_first_t,
                    probe_ctx_start,
                    has_rew: slot.has_rew,
                });
            }
        }

        chunk_start = chunk_end;
    }

    // Batched latent-only (`decode_frames = false`) terminal-aligned reward/done probes.
    if !terminal_probes.is_empty() {
        let term_batch = cfg.eval_batch_size.min(terminal_probes.len());
        let mut p_start = 0usize;
        while p_start < terminal_probes.len() {
            let p_end = (p_start + term_batch).min(terminal_probes.len());
            let active_len = p_end - p_start;
            let padded_b = if is_gpu { term_batch } else { active_len };
            let probe_chunk = &terminal_probes[p_start..p_end];

            let mut ctx_frames_all = Vec::with_capacity(active_len);
            let mut ctx_actions_all = Vec::with_capacity(active_len);
            let mut seeds = Vec::with_capacity(padded_b);
            let mut any_has_rew = false;
            for probe in probe_chunk {
                let q = &qualifying[probe.qual_idx];
                any_has_rew |= probe.has_rew;
                let mut probe_ctx_frames = Vec::with_capacity(ctx_len);
                let mut probe_ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
                for k in 0..ctx_len {
                    probe_ctx_frames
                        .push(fit_frame(ds.get_frame(probe.ep, probe.probe_ctx_start + k)?, target_size));
                    if k + 1 < ctx_len {
                        probe_ctx_actions.push(extract_action(&q.trans, space, probe.probe_ctx_start + k));
                    }
                }
                ctx_frames_all.push(probe_ctx_frames);
                ctx_actions_all.push(probe_ctx_actions);
                seeds.push(mix_seed(&[cfg.seed, 0x7E43_0001, probe.ep as u64]));
            }
            let mut ep_specs: Vec<(&[Image], &[Action])> = Vec::with_capacity(padded_b);
            for (f, a) in ctx_frames_all.iter().zip(ctx_actions_all.iter()) {
                ep_specs.push((f.as_slice(), a.as_slice()));
            }
            while ep_specs.len() < padded_b {
                ep_specs.push((ctx_frames_all[0].as_slice(), ctx_actions_all[0].as_slice()));
                seeds.push(seeds[0]);
            }

            let core = pool.get_or_create(model, padded_b, seeds[0])?;
            core.reset_batch_frames_with_actions(model, &ep_specs, Some(seeds[0]))?;
            let device = core.device();
            let dtype = core.dtype();

            for step_i in 0..h_steps {
                let mut step_actions = Vec::with_capacity(padded_b);
                for probe in probe_chunk {
                    let q = &qualifying[probe.qual_idx];
                    step_actions.push(extract_action(&q.trans, space, probe.probe_first_t + step_i));
                }
                while step_actions.len() < padded_b {
                    step_actions.push(dummy_action.clone());
                }

                let z0 = build_per_branch_z0(model, &seeds, step_i as u64, &cfg.sample, device, dtype)?;
                // Terminal-aligned probes only score reward/done heads; skipping RGB decode saves
                // full VAE decode work on latent-space models while preserving identical dynamics.
                let pred = core.step_batch_inner(model, &step_actions, Some(z0), &cfg.sample, false)?;
                let rewards_opt = if any_has_rew { pred.rewards_raw()? } else { None };
                let dones_opt = pred.dones_checked()?;

                for (slot_idx, probe) in probe_chunk.iter().enumerate() {
                    let t_idx = probe.probe_first_t + step_i;
                    if t_idx >= initial_end_t {
                        let q = &qualifying[probe.qual_idx];
                        let gt_r = if probe.has_rew {
                            q.trans.rewards.as_ref().map_or(0.0, |v| v[t_idx])
                        } else {
                            0.0
                        };
                        let gt_d = q.trans.dones.as_ref().map_or(DoneFlag::Running, |v| v[t_idx]);
                        let pred_r =
                            if probe.has_rew { rewards_opt.as_ref().map(|v| v[slot_idx]) } else { None };
                        let pred_d = dones_opt.as_ref().map(|v| v[slot_idx]);
                        reward_acc.record(pred_r, gt_r, pred_d, gt_d, false);
                    }
                }
            }

            p_start = p_end;
        }
    }

    Ok(DatasetBatchOutput { acc, reward_acc, timer, acs_div_sum, acs_acc_hits, acs_pairs })
}
