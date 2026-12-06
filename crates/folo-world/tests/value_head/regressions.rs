//! Edge-case and review regression tests for `SymlogTwoHot`, `WorldValueHead`, `ValueHeadTrainer`,
//! and `ValueBootstrappedScorer`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, TaskKind, write_weights_any};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_world::{
    BranchScoreContext, BranchScorer, LatentEpisodeCache, OdeSolver, PlannerConfig, Result, SampleConfig,
    SymlogTwoHot, ValueBootstrappedScorer, ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainer,
    VelocityOutput, WORLD_VALUE_FAMILY, WORLD_VALUE_FORMAT_SPEC, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig, WorldValueHead,
    WorldValueHeadConfig, WorldValueHeadMeta, symlog_f32, world_value_task_kind,
};

use super::{assert_close_f32, build_synthetic_value_dataset, gpu, solid_image};

#[test]
fn symlog_twohot_nan_inf_scale_and_antisymmetry_cpu_and_gpu() {
    // Subnormal max_symlog where `half_k / max_symlog` overflows f32 must be rejected.
    assert!(SymlogTwoHot::new(255, 1e-38).is_err());

    // Unvalidated struct literals must never panic in `bin_step()` or `bin_centers()`.
    let degenerate = SymlogTwoHot { num_bins: 0, max_symlog: 1.0 };
    assert_eq!(degenerate.bin_step(), 0.0);
    assert!(degenerate.bin_centers().is_empty());

    // Exact bit-for-bit antisymmetry across odd bin counts and non-power-of-2 max_symlog.
    for &(k, max_s) in &[(255usize, 20.0f32), (51, 3.0), (11, 6.0)] {
        let codec = SymlogTwoHot::new(k, max_s).unwrap();
        let centers = codec.bin_centers();
        assert_eq!(centers[k / 2], 0.0);
        for i in 0..(k / 2) {
            assert_eq!(
                centers[i].to_bits(),
                (-centers[k - 1 - i]).to_bits(),
                "antisymmetry mismatch for k={k}, max={max_s}, i={i}"
            );
        }
    }

    let check_on_device = |dev: Device, label: &str| {
        let codec = SymlogTwoHot::new(11, 6.0).unwrap();
        let to_dev = |t: Tensor| if dev.is_cpu() { t } else { t.to_device(dev).unwrap() };
        let to_cpu = |t: Tensor| if t.device().is_cpu() { t } else { t.to_device(Device::Cpu).unwrap() };

        // 1. encode_twohot: NaN propagates NaN, +/-Inf saturates to endpoints, 0.0 maps to center bin.
        let targets =
            to_dev(Tensor::from_vec(vec![f32::NAN, f32::NEG_INFINITY, 0.0, f32::INFINITY], [4]).unwrap());
        let w = to_cpu(codec.encode_twohot(&targets).unwrap()).to_vec::<f32>().unwrap();
        assert!(w[0..11].iter().all(|v| v.is_nan()), "{label}: NaN target must produce NaN weights");
        assert_eq!(w[11], 1.0, "{label}: -Inf must saturate to bin 0");
        assert!(w[12..22].iter().all(|&v| v == 0.0));
        assert_eq!(w[22 + 5], 1.0, "{label}: 0.0 must map exactly to center bin 5");
        assert_eq!(w[33 + 10], 1.0, "{label}: +Inf must saturate to bin 10");
        assert!(w[33..43].iter().all(|&v| v == 0.0));

        // 2. decode_expectation: NaN, +Inf, and all--Inf logits must decode to NaN (never -symexp(max)).
        let mut bad_logits = vec![0.0f32; 4 * 11];
        bad_logits[3] = f32::NAN;
        bad_logits[11 + 2] = f32::INFINITY;
        for v in &mut bad_logits[22..33] {
            *v = f32::NEG_INFINITY;
        }
        // Row 3 is valid finite zeros (should decode to 0.0).
        let bad_t = to_dev(Tensor::from_vec(bad_logits, [4, 11]).unwrap());
        let dec = to_cpu(codec.decode_expectation(&bad_t).unwrap()).to_vec::<f32>().unwrap();
        assert!(dec[0].is_nan(), "{label}: NaN logit decoded to {}", dec[0]);
        assert!(dec[1].is_nan(), "{label}: +Inf logit decoded to {}", dec[1]);
        assert!(dec[2].is_nan(), "{label}: all--Inf logits decoded to {}", dec[2]);
        assert_close_f32(dec[3], 0.0, 1e-5, 0.0, &format!("{label}: valid row"));

        // 3. loss: -Inf logit at a zero-weight bin must remain finite (no `0 * -inf = NaN`),
        //    and gradients must stay finite!
        let mut mask_logits = vec![0.0f32; 11];
        mask_logits[0] = f32::NEG_INFINITY;
        let ml = to_dev(Tensor::from_vec(mask_logits, [1, 11]).unwrap()).requires_grad_();
        let zero_tgt = to_dev(Tensor::from_vec(vec![0.0f32], [1]).unwrap());
        let ce = codec.loss(&ml, &zero_tgt).unwrap();
        let ce_val = to_cpu(ce.clone()).item::<f32>().unwrap();
        assert!(ce_val.is_finite(), "{label}: -Inf in zero-weight bin produced non-finite loss {ce_val}");
        // Exact CE for 10 equal-logit bins and 1 -Inf bin: ln(10).
        assert_close_f32(ce_val, 10.0f32.ln(), 1e-4, 0.0, &format!("{label}: masked -Inf CE"));
        let grads = ce.backward().unwrap();
        let g = to_cpu(grads.get(&ml).unwrap().clone()).to_vec::<f32>().unwrap();
        assert!(
            g.iter().all(|v| v.is_finite()),
            "{label}: non-finite grad with -Inf zero-weight logit: {g:?}"
        );

        // 4. loss with NaN target must propagate NaN.
        let ok_l = to_dev(Tensor::zeros([1, 11]));
        let nan_tgt = to_dev(Tensor::from_vec(vec![f32::NAN], [1]).unwrap());
        let nan_ce = to_cpu(codec.loss(&ok_l, &nan_tgt).unwrap()).item::<f32>().unwrap();
        assert!(nan_ce.is_nan(), "{label}: NaN target produced finite loss {nan_ce}");
    };

    check_on_device(Device::Cpu, "cpu");
    if let Some(dev) = gpu() {
        check_on_device(dev, "gpu");
    }
}

struct DummyModule {
    tensors: Vec<(String, Tensor)>,
}

impl Module for DummyModule {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
        for (name, t) in &self.tensors {
            f(name, t, folo_nn::TensorKind::Parameter);
        }
    }
}

#[test]
fn world_value_head_rejects_malformed_folo_headers_and_overflow_channels() {
    // 1. Overflowing channels rejected in config validation & from_bytes before allocating.
    let overflow_cfg = WorldValueHeadConfig::new(3).with_channels(vec![usize::MAX / 2 + 1]);
    assert!(overflow_cfg.validate().is_err());

    let dummy = DummyModule { tensors: vec![("stages.0.conv.weight".into(), Tensor::zeros([1]))] };

    // Craft a .folo buffer with overflowing channels metadata directly.
    let bad_overflow_meta = serde_json::json!({
        "family": WORLD_VALUE_FAMILY,
        "spec": WORLD_VALUE_FORMAT_SPEC,
        "value_head": {
            "in_channels": 3,
            "channels": [usize::MAX / 2 + 1],
            "hidden_dim": 16,
            "groups": 1,
            "dist": { "num_bins": 11, "max_symlog": 5.0 }
        }
    });
    let cm =
        CustomMetadata::new(world_value_task_kind(), FileKind::Weights, "bad", &bad_overflow_meta).unwrap();
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &FileMetadata::from(cm), &dummy).unwrap();
    assert!(WorldValueHead::from_bytes(buf, Device::Cpu).is_err());

    // 2. Wrong folo.task rejected.
    let valid_cfg = WorldValueHeadConfig::new(3)
        .with_channels(vec![4])
        .with_hidden_dim(8)
        .with_groups(4)
        .with_num_bins(11);
    let valid_meta = WorldValueHeadMeta::new(valid_cfg.clone()).unwrap();
    let wrong_task_cm =
        CustomMetadata::new(TaskKind::Other("world-vae".into()), FileKind::Weights, "wrong", &valid_meta)
            .unwrap();
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &FileMetadata::from(wrong_task_cm), &dummy).unwrap();
    assert!(WorldValueHead::from_bytes(buf, Device::Cpu).is_err());

    // 3. Mismatched tensor shape rejected.
    let mismatch_cm = valid_meta.to_custom_metadata(FileKind::Weights, None).unwrap();
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &FileMetadata::from(mismatch_cm), &dummy).unwrap();
    assert!(WorldValueHead::from_bytes(buf, Device::Cpu).is_err());

    // 4. Stray `ema.*` tensor in an untrusted raw safetensors `.folo` header triggers `file.has_ema()`
    //    validation and rejects incomplete EMA set before loading weights.
    let good_head = WorldValueHead::new(valid_cfg, &mut Rng::seed(5)).unwrap();
    let valid_bytes = good_head.to_bytes().unwrap();
    let hdr_len = u64::from_le_bytes(valid_bytes[..8].try_into().unwrap()) as usize;
    let mut hdr_json: serde_json::Value = serde_json::from_slice(&valid_bytes[8..8 + hdr_len]).unwrap();
    let obj = hdr_json.as_object_mut().unwrap();
    let first_entry = obj.get("stages.0.conv.weight").unwrap().clone();
    obj.insert("ema.stray".into(), first_entry);
    let patched_hdr = serde_json::to_vec(&hdr_json).unwrap();
    let mut patched_bytes = Vec::with_capacity(8 + patched_hdr.len() + (valid_bytes.len() - 8 - hdr_len));
    patched_bytes.extend_from_slice(&(patched_hdr.len() as u64).to_le_bytes());
    patched_bytes.extend_from_slice(&patched_hdr);
    patched_bytes.extend_from_slice(&valid_bytes[8 + hdr_len..]);
    assert!(WorldValueHead::from_bytes(patched_bytes, Device::Cpu).is_err());
}

/// Deterministic mock world supporting configurable `context_len`, exact `done_logits`, and
/// configurable immediate reward magnitudes to verify `f64` precision, multi-frame context slicing,
/// and `survival_weighting = false` semantics.
struct PrecisionMockWorld {
    cfg: WorldModelConfig,
    immediate_reward: f32,
    done_logits_per_step: Vec<[f32; 2]>,
    unclamped_overshoot: bool,
}

impl PrecisionMockWorld {
    fn new(
        context_len: usize,
        immediate_reward: f32,
        done_logits_per_step: Vec<[f32; 2]>,
        unclamped_overshoot: bool,
    ) -> Self {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            context_len,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_reward_done(true);
        Self { cfg, immediate_reward, done_logits_per_step, unclamped_overshoot }
    }
}

impl Module for PrecisionMockWorld {
    fn named_tensors(&self) -> Vec<NamedTensor> {
        Vec::new()
    }
    fn to_device(&mut self, _device: Device) -> NnResult<()> {
        Ok(())
    }
    fn to_dtype(&mut self, _dtype: DType) -> NnResult<()> {
        Ok(())
    }
    fn eval(&self) {}
    fn train(&self) {}
}

impl WorldModel for PrecisionMockWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, ctx_c, h, w) = context.dims4()?;
        let c = self.cfg.latent_channels;
        let plane = h * w;
        let last_off = ctx_c - c;
        let ctx_vals = context.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let acts = action.to_vec::<u32>()?;

        let mut next_frame = vec![0.0f32; b * c * plane];
        let mut rew = Vec::with_capacity(b);
        let mut dones = Vec::with_capacity(b * 2);

        for (bi, &act) in acts.iter().enumerate().take(b) {
            let step_idx = (ctx_vals[bi * ctx_c * plane + last_off * plane] * 10.0).round().max(0.0) as usize;
            let next_step_enc = ((step_idx + 1).min(9) as f32) * 0.1;
            let val = if act == 1 { if self.unclamped_overshoot { 3.0f32 } else { 0.9f32 } } else { -0.9f32 };
            let dst = &mut next_frame[bi * c * plane..(bi + 1) * c * plane];
            dst[..plane].fill(next_step_enc);
            dst[plane..2 * plane].fill(val);
            dst[2 * plane..3 * plane].fill(val);

            rew.push(symlog_f32(self.immediate_reward));
            let dl = self.done_logits_per_step[step_idx.min(self.done_logits_per_step.len() - 1)];
            dones.push(dl[0]);
            dones.push(dl[1]);
        }

        let target = Tensor::from_vec(next_frame, [b, c, h, w])?;
        Ok(VelocityOutput {
            velocity: target.sub(x_t)?,
            reward: Some(Tensor::from_vec(rew, [b, 1])?),
            done_logits: Some(Tensor::from_vec(dones, [b, 2])?),
            memory_out: None,
        })
    }
}

/// Build a tiny constant-bias `WorldValueHead` with exact known outputs for `-0.9` vs `+0.9` inputs
/// (or a large positive constant via `out.bias`).
fn make_peaked_bias_value_head(
    in_channels: usize,
    target_bin: usize,
    num_bins: usize,
    max_symlog: f32,
) -> WorldValueHead {
    let cfg = WorldValueHeadConfig::new(in_channels)
        .with_channels(vec![4])
        .with_hidden_dim(4)
        .with_groups(4)
        .with_num_bins(num_bins)
        .with_max_symlog(max_symlog);
    let head = WorldValueHead::new(cfg, &mut Rng::seed(1)).unwrap();
    {
        let _ng = no_grad();
        let mut bias = vec![-40.0f32; num_bins];
        bias[target_bin] = 40.0;
        for (name, p) in head.named_parameters() {
            if name == "out.bias" {
                p.copy_from(&Tensor::from_vec(bias.clone(), [num_bins]).unwrap()).unwrap();
            }
        }
    }
    head.eval();
    head
}

#[test]
fn value_bootstrapped_scorer_f64_precision_survival_disabled_and_multiframe_context() {
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        context_noise_level: 0.0,
        clamp_output: true,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let init = solid_image(8, 8, [128, 128, 128]);

    // 1. Exact f64 alive probability preservation: done_logits = [0, 20] => p_alive = 1/(1 + exp(20)) ≈ 2.0611536e-9,
    //    paired with V(s_H) = symexp(20.0) ≈ 4.85165e8 => survival * V(s_H) ≈ 1.0 (which f32 `1 - p_done` would zero!).
    let high_v_head = make_peaked_bias_value_head(3, 254, 255, 20.0);
    let p_alive_f64 = 1.0f64 / (1.0 + 20.0f64.exp());
    let v_max = f64::from(folo_world::symexp_f32(20.0));
    let expected_boot = p_alive_f64 * v_max;
    assert!(expected_boot > 0.99 && expected_boot < 1.01, "expected ~1.0, got {expected_boot}");

    let cfg_hi = PlannerConfig::exhaustive(1)
        .with_discount(1.0)
        .with_terminal_penalty(0.0)
        .with_survival_weighting(true);
    let mut planner_hi = WorldPlanner::new(
        PrecisionMockWorld::new(1, 0.0, vec![[0.0, 20.0]], false),
        sample_cfg,
        space.clone(),
        cfg_hi.clone(),
    )
    .unwrap();
    let mut scorer_hi = ValueBootstrappedScorer::from_planner_config(&high_v_head, &cfg_hi).unwrap();
    let res_hi = planner_hi
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut scorer_hi)
        .unwrap();
    assert_close_f32(
        res_hi.expected_return,
        expected_boot as f32,
        1e-2,
        1e-3,
        "f64 alive_prob * symexp(20) must not cancel to zero",
    );

    // 2. f64 return accumulation avoids f32 cancellation of small terminal bonus (+0.99) next to huge immediate reward (1e8).
    //    Use a 2-action value head that gives Action 1 a +1.0 bonus and Action 0 a 0.0 bonus on top of r = 1e8.
    let small_v_head = super::build_trained_mock_value_head();
    let cfg_big_r = PlannerConfig::exhaustive(1)
        .with_discount(0.1) // scales V(~5) down to ~0.5, which is way below f32 ULP at 1e8 (= 8.0)!
        .with_survival_weighting(true);
    let mut planner_big_r = WorldPlanner::new(
        PrecisionMockWorld::new(1, 1e8, vec![[20.0, 0.0]], false),
        sample_cfg,
        space.clone(),
        cfg_big_r.clone(),
    )
    .unwrap();
    let mut scorer_big_r = ValueBootstrappedScorer::from_planner_config(&small_v_head, &cfg_big_r).unwrap();
    let res_big_r = planner_big_r
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut scorer_big_r)
        .unwrap();
    assert_eq!(
        res_big_r.best_action,
        Action::Discrete(1),
        "f64 accumulation must preserve small terminal value difference beside 1e8 immediate reward"
    );

    // 3. `survival_weighting = false` with `action_repeat = 2` and `terminal_penalty = 0.5`:
    //    - `from_planner_config` inherits `survival_weighting = false` => terminal bootstrap is unweighted `gamma^2 * V`.
    //    - `.with_survival_weighting(true)` applies FULL cumulative `S_H = (1 - d_0) * (1 - d_1)` =>
    //      with `d = [1.0, 0.0]`, `S_2 = 0.0`, so terminal bootstrap is exact `0.0`!
    let cfg_nosurv = PlannerConfig::exhaustive(1)
        .with_action_repeat(2)
        .with_discount(0.9)
        .with_terminal_penalty(0.5)
        .with_survival_weighting(false);
    let const_v_head = make_peaked_bias_value_head(3, 8, 11, 5.0);
    let v_const =
        const_v_head.predict_value(&Tensor::zeros([1, 3, 8, 8])).unwrap().to_vec::<f32>().unwrap()[0];

    let mut p_nosurv = WorldPlanner::new(
        PrecisionMockWorld::new(1, 0.0, vec![[0.0, 0.0]], false),
        sample_cfg,
        space.clone(),
        cfg_nosurv.clone(),
    )
    .unwrap();
    let make_inner = || {
        |ctx: &BranchScoreContext<'_>| {
            let d = if ctx.rollout_step == 0 { 1.0f32 } else { 0.0f32 };
            Ok((vec![1.0f32; ctx.active_branches], vec![d; ctx.active_branches]))
        }
    };

    // 3a: unweighted bootstrap (from_planner_config inherits false).
    let mut sc_unweighted = ValueBootstrappedScorer::from_planner_config(&const_v_head, &cfg_nosurv)
        .unwrap()
        .with_inner(make_inner());
    assert!(!sc_unweighted.survival_weighting());
    let res_unw = p_nosurv
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_unweighted)
        .unwrap();
    // step 0: (1.0 - 0.5 * 1.0) = 0.5; step 1: 0.9 * (1.0 - 0.0) = 0.9; terminal: 0.9^2 * v_const
    let want_unw = 0.5 + 0.9 + 0.81 * v_const;
    assert_close_f32(res_unw.expected_return, want_unw, 1e-3, 1e-4, "survival_weighting=false unweighted");

    // 3b: full-S_H survival-weighted bootstrap on `[done=1.0, done=0.0]` must yield 0.0 terminal contribution!
    let mut sc_full_surv = ValueBootstrappedScorer::from_planner_config(&const_v_head, &cfg_nosurv)
        .unwrap()
        .with_survival_weighting(true)
        .with_inner(make_inner());
    let res_full = p_nosurv
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_full_surv)
        .unwrap();
    assert_close_f32(res_full.expected_return, 0.5 + 0.9, 1e-4, 0.0, "full S_H zeroes bootstrap on [1, 0]");

    // 3c: value_weight = 0.0 skips terminal bootstrap cleanly.
    let mut sc_zero_w = ValueBootstrappedScorer::from_planner_config(&const_v_head, &cfg_nosurv)
        .unwrap()
        .with_value_weight(0.0)
        .unwrap()
        .with_inner(make_inner());
    let res_zw = p_nosurv
        .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_zero_w)
        .unwrap();
    assert_close_f32(res_zw.expected_return, 0.5 + 0.9, 1e-4, 0.0, "value_weight=0 skips bootstrap");

    // 4. Multi-frame `context_len = 2` (6-channel) critic works with `context_len = 2` world model,
    //    and fails fast before search when paired with a `context_len = 1` world model!
    let head_6ch = make_peaked_bias_value_head(6, 8, 11, 5.0);
    let cfg_ctx2 = PlannerConfig::exhaustive(1).with_discount(0.95);
    let mut sc_6ch = ValueBootstrappedScorer::from_planner_config(&head_6ch, &cfg_ctx2).unwrap();

    // Incompatible context_len = 1 world model fails fast via validate_for_rollout.
    let mut p_ctx1 = WorldPlanner::new(
        PrecisionMockWorld::new(1, 0.0, vec![[20.0, 0.0]], false),
        sample_cfg,
        space.clone(),
        cfg_ctx2.clone(),
    )
    .unwrap();
    assert!(
        p_ctx1.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_6ch).is_err()
    );

    // Compatible context_len = 2 world model slices trailing 6 post-step context channels cleanly!
    let mut p_ctx2 = WorldPlanner::new(
        PrecisionMockWorld::new(2, 0.0, vec![[20.0, 0.0]], true),
        sample_cfg,
        space,
        cfg_ctx2,
    )
    .unwrap();
    let res_ctx2 =
        p_ctx2.plan_from_context_frames_with_scorer(&[init.clone(), init], &[], &mut sc_6ch).unwrap();
    assert_close_f32(res_ctx2.expected_return, 0.95 * v_const, 1e-3, 1e-4, "6-ch context_len=2 critic");

    // 5. Direct `score_step` with mismatched `model_rewards` length returns Err instead of panicking.
    let step = folo_world::BatchedRolloutStep {
        frames: None,
        raw_latents: Tensor::zeros([2, 3, 8, 8]),
        reward_tensor: None,
        done_logits: None,
        step: 1,
    };
    let bad_ctx = BranchScoreContext {
        step: &step,
        active_branches: 2,
        horizon_step: 0,
        repeat_step: 0,
        rollout_step: 0,
        actions: &[Action::Discrete(0), Action::Discrete(1)],
        model_rewards: &[0.0], // mismatched len 1 != 2
        model_done_probs: &[0.0, 0.0],
    };
    let mut sc_direct = ValueBootstrappedScorer::new(&const_v_head, 1, 0.99).unwrap();
    assert!(sc_direct.score_step(&bad_ctx).is_err());
}

#[test]
fn value_head_trainer_from_latent_cache_context_len_amp_and_cross_device_codec() {
    let ds = build_synthetic_value_dataset();
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(77)).unwrap();
    vae.eval();

    // 1. Train via `from_latent_cache` with `context_len = 2` (in_channels = 4 * 2 = 8) and `amp = true`.
    let cache = LatentEpisodeCache::build(&ds, &vae, [16, 16], 16).unwrap();
    let model_cfg = WorldValueHeadConfig::new(8)
        .with_channels(vec![8])
        .with_hidden_dim(16)
        .with_groups(4)
        .with_num_bins(31)
        .with_max_symlog(6.0);
    let train_cfg = ValueHeadTrainConfig::new(model_cfg, [16, 16])
        .with_context_len(2)
        .with_epochs(3)
        .with_batch_size(16)
        .with_amp(true)
        .with_lr(2e-3, ValueHeadLrSchedule::Cosine)
        .with_seed(55);
    let mut trainer = ValueHeadTrainer::from_latent_cache(train_cfg, &cache).unwrap();
    let report = trainer.train().unwrap();
    assert_eq!(report.epoch_losses.len(), 3);
    assert!(report.final_twohot_ce.is_finite());
    assert!(report.final_mse.is_finite());

    // 2. GPU regression: GPU trainer given a CPU `WorldVae` succeeds via DeviceMismatch fallback + AMP!
    if let Some(dev) = gpu() {
        let gpu_model_cfg = WorldValueHeadConfig::new(4)
            .with_channels(vec![8])
            .with_hidden_dim(16)
            .with_groups(4)
            .with_num_bins(31)
            .with_max_symlog(6.0);
        let gpu_cfg = ValueHeadTrainConfig::new(gpu_model_cfg, [16, 16])
            .with_device(dev)
            .with_epochs(2)
            .with_batch_size(16)
            .with_amp(true)
            .with_lr(2e-3, ValueHeadLrSchedule::Constant)
            .with_seed(88);
        // `vae` resides on Device::Cpu while `gpu_cfg.device` is GPU!
        let mut gpu_trainer = ValueHeadTrainer::new(gpu_cfg, &ds, Some(&vae)).unwrap();
        let gpu_report = gpu_trainer.train().unwrap();
        assert_eq!(gpu_report.epoch_losses.len(), 2);
        assert!(gpu_report.final_twohot_ce.is_finite());
        assert!(gpu_report.final_mae.is_finite());
    }
}
