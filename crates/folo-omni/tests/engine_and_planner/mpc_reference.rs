//! Planner results against rollouts that download and score every step on its own.

use folo_core::with_no_grad;
use folo_data::mix_seed;
use folo_world::{BatchedNoiseMode, PlannerConfig, WorldValueHead, WorldValueHeadConfig};

use super::*;

const SEED: u64 = 23;

fn objectives() -> Vec<OmniPlanObjective> {
    let class = |s: &str| s.to_string();
    vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: class("actor"),
            target_class: class("target"),
            weight: 2.0,
        },
        OmniPlanObjective::KeepVisible { class_name: class("hazard"), bonus: 0.5 },
    ]
}

fn config(planner: PlannerConfig) -> OmniPlannerConfig {
    let planner = planner.with_seed(SEED).with_discount(0.9).with_terminal_penalty(1.5);
    let mut cfg = plan_cfg(planner, objectives()).with_nms(NmsConfig { conf: 1e-3, ..permissive_nms() });
    cfg.horizon_reliability_decay = 0.1;
    cfg.confidence_weighted_objectives = true;
    cfg
}

fn frames() -> [Image; 2] {
    [make_test_image(32, 32, 3), make_test_image(32, 32, 9)]
}

/// Return and survival of every sequence. Nothing is shared between steps, sequences or downloads.
fn step_by_step(
    engine: &mut BatchedOmniRolloutEngine<FoloOmniModel>,
    cfg: &OmniPlannerConfig,
    sequences: &[Vec<Action>],
) -> Vec<(f64, f64)> {
    let scorer = ObjectAwareBranchScorer::new(
        cfg.objectives.clone(),
        &engine.omni_model().config().class_names.clone(),
        engine.omni_model().config().num_classes,
    )
    .unwrap();
    let (batch, p) = (engine.batch_size(), &cfg.planner);
    let (mut out, mut boxes) = (Vec::new(), 0);
    for chunk in sequences.chunks(batch) {
        engine.reset_broadcast(&frames(), &[], Some(mix_seed(&[SEED, 0, 0x504C_414E]))).unwrap();
        let mut acc = vec![(0.0f64, 1.0f64); chunk.len()];
        for t in 0..chunk[0].len() * p.action_repeat {
            let lane = |b: usize| chunk[b.min(chunk.len() - 1)][t / p.action_repeat].clone();
            let step = engine.step_batch_latents(&(0..batch).map(lane).collect::<Vec<_>>()).unwrap();
            let dets = engine
                .decode_branch_detections(step.future_pyramid.as_ref().unwrap(), &cfg.nms, cfg.iou_alpha)
                .unwrap();
            boxes += dets.iter().map(Vec::len).sum::<usize>();
            let rewards = step.rewards().unwrap().unwrap();
            let logits = to_cpu_f32(step.done_logits.as_ref().unwrap());
            let reliability = (-f64::from(cfg.horizon_reliability_decay) * (t + 1) as f64).exp();
            let gamma = f64::from(p.discount).powi(t as i32);
            for (b, (ret, alive)) in acc.iter_mut().enumerate() {
                let score = scorer
                    .score_branch_with_reliability(
                        &dets[b],
                        [32, 32],
                        rewards[b],
                        reliability,
                        cfg.confidence_weighted_objectives,
                    )
                    .unwrap();
                let done = 1.0 / (1.0 + (f64::from(logits[2 * b]) - f64::from(logits[2 * b + 1])).exp());
                *ret += gamma * *alive * (score - f64::from(p.terminal_penalty) * done);
                *alive *= 1.0 - done;
            }
        }
        out.extend(acc);
    }
    assert!(boxes > 0, "the objectives never saw a box");
    out
}

fn targets() -> Vec<(Device, DType)> {
    let mut out = vec![(Device::Cpu, DType::F32)];
    out.extend(gpu().into_iter().flat_map(|dev| gpu_dtypes(dev).map(move |dt| (dev, dt))));
    out
}

fn assert_scores(label: &str, plan: &folo_world::PlanResult, want: (f64, f64)) {
    let got = (f64::from(plan.expected_return), f64::from(plan.survival_prob));
    assert!((got.0 - want.0).abs() < 2e-5 && (got.1 - want.1).abs() < 1e-5, "{label}: {got:?} vs {want:?}");
}

#[test]
fn deferred_object_scores_match_step_by_step_rollouts() {
    let _gpu = gpu_plan_lock();
    let model = make_tiny_model(disc_act(4), 2, 4, false, 805);
    for (dev, dtype) in targets() {
        for (label, planner, batch) in [
            ("cem, partial chunk", PlannerConfig::cem(3, 6, 2, 2), 4),
            ("mppi, repeat", PlannerConfig::mppi(2, 4, 1.0).with_action_repeat(2), 4),
            // Two chunks of nine steps cross the queue's step limit.
            ("cem, long horizon", PlannerConfig::cem(9, 3, 1, 1), 2),
            ("beam in place", PlannerConfig::beam_search(3, 2), 8),
            ("beam chunked, repeat", PlannerConfig::beam_search(2, 2).with_action_repeat(2), 3),
        ] {
            let label = format!("{label} {dev:?} {dtype}");
            let cfg = config(planner);
            let make = || clone_eval_on(&model, dev, dtype);
            let plan = planner_eng(make(), batch, 1, false, 5, disc_space(4), cfg.clone())
                .plan_from_context_frames(&frames())
                .unwrap();
            let mut engine = batched_eng(make(), batch, 1, false, 5);
            let want = step_by_step(&mut engine, &cfg, std::slice::from_ref(&plan.action_sequence))[0];
            assert_scores(&label, &plan, want);
        }
    }
}

#[test]
fn exhaustive_search_shares_prefixes_and_matches_full_rollouts() {
    let _gpu = gpu_plan_lock();
    let model = make_tiny_model(disc_act(2), 2, 4, false, 811);
    let sequences: Vec<Vec<Action>> = (0..8).map(|i| disc_acts(&[i / 4, i / 2 % 2, i % 2])).collect();
    for (dev, dtype) in targets() {
        let make = || clone_eval_on(&model, dev, dtype);
        for (batch, repeat) in [(1, 1), (3, 2), (8, 1)] {
            let label = format!("batch {batch} repeat {repeat} {dev:?} {dtype}");
            let cfg = config(PlannerConfig::exhaustive(3).with_action_repeat(repeat));
            let want = step_by_step(&mut batched_eng(make(), batch, 1, false, 5), &cfg, &sequences);
            let best = (1..8).fold(0, |b, i| if want[i].0 > want[b].0 { i } else { b });

            let plan = planner_eng(make(), batch, 1, false, 5, disc_space(2), cfg)
                .plan_from_context_frames(&frames())
                .unwrap();
            assert_scores(&label, &plan, want[best]);
            assert_eq!(plan.action_sequence, sequences[best], "{label}");
            assert_eq!((plan.branches_evaluated, plan.imagined_steps), (8, 24 * repeat), "{label}");
        }
    }

    // A beam wide enough to keep every prefix sees the same sequences under the same replica seeds.
    let replicas = |planner| {
        let cfg = config(planner).with_uncertainty_replicas(3).with_flow_uncertainty_beta(0.5);
        planner_eng(model.clone_weights().unwrap(), 3, 1, false, 5, disc_space(2), cfg)
            .plan_from_context_frames_report(&frames())
            .unwrap()
    };
    let (tree, beam) = (
        replicas(PlannerConfig::exhaustive(2)),
        replicas(PlannerConfig::beam_search(2, 2).with_warm_start(false)),
    );
    assert_eq!(tree.plan.action_sequence, beam.plan.action_sequence);
    assert!((tree.plan.expected_return - beam.plan.expected_return).abs() < 1e-5);
    assert!((tree.flow_return_std.unwrap() - beam.flow_return_std.unwrap()).abs() < 1e-5);
}

#[test]
fn non_finite_scores_fail_every_search_and_leave_the_engine_usable() {
    let model = make_tiny_model(disc_act(4), 2, 4, false, 805);
    let bias = find_param(&model, "dynamics.reward_done_head.reward_out.bias");
    let clean = Tensor::from_vec(to_cpu_f32(&bias), bias.dims()).unwrap();
    let mut root = {
        let mut engine = batched_eng(model.clone_weights().unwrap(), 1, 1, true, 5);
        engine.reset_broadcast(&frames(), &[], Some(1)).unwrap();
        engine.fork_state().branch_state(0).unwrap()
    };
    (root.step, root.philox_counter) = (u64::MAX - 1, u64::MAX - 1);
    let mut planner =
        planner_eng(model, 4, 1, true, 5, disc_space(4), config(PlannerConfig::cem(2, 4, 2, 1)));
    let want = planner.plan_from_context_frames(&frames()).unwrap();
    for search in
        [PlannerConfig::cem(2, 4, 2, 1), PlannerConfig::beam_search(2, 1), PlannerConfig::exhaustive(2)]
    {
        planner.set_config(config(search)).unwrap();
        with_no_grad(|| bias.copy_from(&Tensor::full(bias.dims(), f32::NAN)).unwrap());
        let err = planner.plan_from_context_frames(&frames()).unwrap_err().to_string();
        assert!(err.contains("non-finite"), "{err}");
        with_no_grad(|| bias.copy_from(&clean).unwrap());
    }
    // The bad score must also surface before a later step overflows the counters of a caller's state.
    with_no_grad(|| bias.copy_from(&Tensor::full(bias.dims(), f32::NAN)).unwrap());
    for search in [PlannerConfig::cem(3, 4, 2, 1), PlannerConfig::beam_search(1, 1).with_action_repeat(3)] {
        planner.set_config(config(search)).unwrap();
        let err = planner.plan_from_state(&root).unwrap_err().to_string();
        assert!(err.contains("non-finite"), "{err}");
    }
    with_no_grad(|| bias.copy_from(&clean).unwrap());

    planner.set_config(config(PlannerConfig::cem(2, 4, 2, 1))).unwrap();
    planner.reset_warm_start();
    assert_eq!(planner.plan_from_context_frames(&frames()).unwrap().expected_return, want.expected_return);
}

#[test]
fn search_waits_once_per_iteration_and_shares_prefixes() {
    let Some((dev, ctx)) = private_gpu(9) else { return };
    let model = make_tiny_model(disc_act(4), 2, 4, false, 805);
    // Waits and dispatches of one decision, after the plans are recorded.
    let work = |batch: usize, planner: PlannerConfig| {
        let mut p = planner_eng(
            clone_eval_on(&model, dev, DType::F32),
            batch,
            1,
            true,
            5,
            disc_space(4),
            config(planner.with_warm_start(false)).with_value_weight(0.5),
        );
        let critic = WorldValueHeadConfig::new(3).with_channels(vec![8, 16]);
        let critic = WorldValueHead::new(critic, &mut Rng::seed(7)).unwrap();
        p.set_value_head(Some(to_dev_eval(critic, dev))).unwrap();
        for _ in 0..3 {
            p.plan_from_context_frames(&frames()).unwrap();
        }
        let count = || {
            let s = ctx.work_stats();
            (s.spin_waits + s.blocked_waits, s.dispatches)
        };
        let before = count();
        p.plan_from_context_frames(&frames()).unwrap();
        let after = count();
        (after.0 - before.0, after.1 - before.1)
    };
    // Three chunks of four samples and four steps. The final nominal rollout may add one more wait.
    let iterations = 2;
    assert!(work(4, PlannerConfig::cem(4, 12, 3, iterations)).0 <= iterations as u64 + 1);
    // Beam search picks survivors after each step.
    assert!(work(4, PlannerConfig::beam_search(3, 1)).0 <= 3);
    // Shared noise takes 1 + 4 batched steps. Independent noise takes 4 × 2.
    let tree = work(4, PlannerConfig::exhaustive(2)).1;
    let full = work(4, PlannerConfig::exhaustive(2).with_noise_mode(BatchedNoiseMode::Independent)).1;
    assert!(tree * 4 < full * 3, "{tree} dispatches with shared prefixes, {full} without");
    // One batch holds all 16 sequences, so nothing is shared and both steps' scores come back together.
    assert_eq!(work(16, PlannerConfig::exhaustive(2)).0, 1);
    // A rollout that exactly fills the queue still downloads its last scores with the terminal critic.
    assert_eq!(work(4, PlannerConfig::exhaustive(1).with_action_repeat(16)).0, 1);
    assert_eq!(work(4, PlannerConfig::exhaustive(1).with_action_repeat(17)).0, 2);
}
