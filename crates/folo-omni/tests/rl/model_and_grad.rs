//! Tests for `OmniActorCritic` feature extraction (`ctx`, `state`, `batched_state`, `future`),
//! zero-init invariants, finite-difference `grad_check` (discrete actor, continuous actor, twin
//! distributional critics), `SymlogTwoHot` parity, and GPU vs CPU parity.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_world::{SampleConfig, SymlogTwoHot, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg, OmniRolloutEngine,
    extract_rl_features_from_batched_state, extract_rl_features_from_ctx, extract_rl_features_from_future,
    extract_rl_features_from_state,
};

use super::{assert_close, gpu, make_test_image, make_tiny_model};

fn map_omni_err(e: folo_omni::OmniError) -> folo_core::Error {
    folo_core::Error::InvalidArgument { op: "rl_grad_check", msg: e.to_string() }
}

/// Finite-difference check on sampled scalar entries of every parameter tensor in `params`.
fn check_param_grads(params: &[Tensor], loss_fn: impl Fn() -> Tensor, eps: f32, atol: f32, rtol: f32) {
    let loss = loss_fn();
    let grads = loss.backward().unwrap();
    for (p_idx, p) in params.iter().enumerate() {
        let g = grads.get(p).expect("parameter must receive gradient").to_vec::<f32>().unwrap();
        let orig = p.to_vec::<f32>().unwrap();
        let step = (orig.len() / 4).max(1);
        for elem in (0..orig.len()).step_by(step) {
            let mut plus = orig.clone();
            plus[elem] += eps;
            let mut minus = orig.clone();
            minus[elem] -= eps;
            let f_plus = {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(plus, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            let f_minus = {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(minus, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(orig.clone(), p.dims()).unwrap()).unwrap();
            }
            let num = (f_plus - f_minus) / (2.0 * eps);
            let ana = g[elem];
            assert!(
                (ana - num).abs() <= atol + rtol * ana.abs().max(num.abs()),
                "param[{p_idx}][{elem}]: analytic={ana}, numeric={num}"
            );
        }
    }
}

#[test]
fn feature_extraction_layouts_and_zero_init_invariants() {
    let sample_1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };
    for mem_ch in [0usize, 8usize] {
        let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, mem_ch, 11);
        let ac_cfg = OmniActorCriticConfig::for_model(model.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2);
        ac_cfg.validate().unwrap();
        let expected_dim = OmniActorCriticConfig::feature_dim_for_model(model.config());
        assert_eq!(ac_cfg.feature_dim, expected_dim);

        let mut engine = OmniRolloutEngine::new(model, sample_1, 7).unwrap();
        let frames = vec![make_test_image(32, 32, 0), make_test_image(32, 32, 1)];
        engine.reset_frames(&frames, Some(7)).unwrap();
        let step = engine.step(&folo_data::world::Action::Discrete(1)).unwrap();

        let state = engine.state();
        let f_state = extract_rl_features_from_state(engine.omni_model(), state).unwrap();
        assert_eq!(f_state.as_tensor().dims(), &[1, expected_dim]);

        let pctx = engine.omni_model().extract_perception_context(&state.context).unwrap();
        let f_ctx = extract_rl_features_from_ctx(&pctx, state.memory.as_ref()).unwrap();
        assert_close(f_state.as_tensor(), f_ctx.as_tensor(), 1e-5, 1e-5, "state vs ctx features");

        let fp = step.future_pyramid.as_ref().expect("future_pyramid emitted");
        let f_fut =
            extract_rl_features_from_future(engine.omni_model(), fp, None, state.memory.as_ref()).unwrap();
        assert_eq!(f_fut.as_tensor().dims(), &[1, expected_dim]);

        let mut batched = BatchedOmniRolloutEngine::new(
            make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, mem_ch, 11),
            sample_1,
            4,
            7,
        )
        .unwrap();
        batched.reset_from_rollout_state(state).unwrap();
        let f_batch =
            extract_rl_features_from_batched_state(batched.omni_model(), batched.state(), Some(2)).unwrap();
        assert_eq!(f_batch.as_tensor().dims(), &[2, expected_dim]);
        assert_close(
            &f_batch.as_tensor().narrow(0, 0, 1).unwrap(),
            f_state.as_tensor(),
            1e-5,
            1e-5,
            "batched[0]",
        );

        let mut rng = Rng::seed(99);
        let ac = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
        let v0 = ac.predict_value(f_state.as_tensor()).unwrap().to_vec::<f32>().unwrap();
        assert!(v0[0].abs() < 1e-6, "zero-init critic must start at 0.0, got {}", v0[0]);

        let dist = ac.forward_actor(f_state.as_tensor()).unwrap();
        let ent = dist.entropy().unwrap().to_vec::<f32>().unwrap()[0];
        let max_ent = (4.0f32).ln();
        assert!((ent - max_ent).abs() < 0.05, "step-0 entropy {ent} should be near ln(4)={max_ent}");
    }
}

#[test]
fn twohot_cached_methods_match_folo_world_reference() {
    let mut rng = Rng::seed(123);
    let twohot = SymlogTwoHot::new(31, 12.0).unwrap();
    let cfg = OmniActorCriticConfig {
        feature_dim: 8,
        action: WorldActionConfig::Discrete { num_actions: 3 },
        hidden_dim: 16,
        num_layers: 1,
        num_critics: 2,
        critic_agg: OmniCriticAgg::Min,
        twohot,
        ..OmniActorCriticConfig::default()
    };
    let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
    let logits = Tensor::randn([5, 31], 0.0, 0.8, &mut rng);
    let targets = Tensor::from_vec(vec![-50.0f32, -1.5, 0.0, 3.25, 120.0], [5]).unwrap();

    let v_ac = ac.decode_critic_logits(&logits).unwrap();
    let v_ref = twohot.decode_expectation(&logits).unwrap();
    assert_close(&v_ac, &v_ref, 1e-5, 1e-5, "decode_critic_logits vs SymlogTwoHot");

    let l_ac = ac.twohot_loss_from_logits(&logits, &targets, None).unwrap();
    let l_ref = twohot.loss(&logits, &targets).unwrap();
    assert_close(&l_ac, &l_ref, 1e-5, 1e-5, "twohot_loss_from_logits vs SymlogTwoHot");
}

#[test]
fn finite_difference_grad_check_discrete_actor_continuous_actor_and_critics() {
    let gc = GradCheck { eps: 5e-3, atol: 5e-3, rtol: 3e-2, max_checks: 32, seed: 77 };

    // 1. Discrete Actor (unimix log_prob + entropy) grad check on both input features and parameters.
    {
        let mut rng = Rng::seed(1001);
        let cfg = OmniActorCriticConfig {
            feature_dim: 6,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 8,
            num_layers: 2,
            num_critics: 2,
            unimix: 0.05,
            ..OmniActorCriticConfig::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        let feats = Tensor::randn([3, 6], 0.0, 0.7, &mut rng);
        let act_idx = Tensor::from_vec(vec![0u32, 2, 3], [3, 1]).unwrap();
        let adv = Tensor::from_vec(vec![0.8f32, -0.5, 1.2], [3]).unwrap();

        grad_check_with(
            |ins| {
                let dist = ac.forward_actor(&ins[0]).map_err(map_omni_err)?;
                let lp = dist.log_prob_discrete(&act_idx).map_err(map_omni_err)?;
                let ent = dist.entropy().map_err(map_omni_err)?;
                let pg = adv.mul(&lp)?.mean_all()?.neg()?;
                pg.sub(&ent.mean_all()?.mul_scalar(0.05)?)
            },
            std::slice::from_ref(&feats),
            &gc,
        )
        .expect("discrete actor input grad_check");

        check_param_grads(
            &ac.actor.parameters(),
            || {
                let dist = ac.forward_actor(&feats).unwrap();
                let lp = dist.log_prob_discrete(&act_idx).unwrap();
                let ent = dist.entropy().unwrap();
                adv.mul(&lp)
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .neg()
                    .unwrap()
                    .sub(&ent.mean_all().unwrap().mul_scalar(0.05).unwrap())
                    .unwrap()
            },
            1e-3,
            3e-3,
            2e-2,
        );
    }

    // 2. Continuous Actor (tanh-squashed log_prob_continuous_raw + Gaussian entropy) grad check.
    {
        let mut rng = Rng::seed(1002);
        let cfg = OmniActorCriticConfig {
            feature_dim: 6,
            action: WorldActionConfig::Continuous { dim: 2 },
            hidden_dim: 8,
            num_layers: 2,
            num_critics: 2,
            log_std_min: -5.0,
            log_std_max: 2.0,
            ..OmniActorCriticConfig::default()
        };
        let space = ActionSpace::Continuous {
            dim: 2,
            low: vec![-2.0, -1.0],
            high: vec![2.0, 3.0],
            names: vec!["x".into(), "y".into()],
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        let feats = Tensor::randn([3, 6], 0.0, 0.7, &mut rng);
        let raw_u = Tensor::randn([3, 2], 0.0, 0.6, &mut rng);
        let adv = Tensor::from_vec(vec![0.7f32, -0.4, 0.9], [3]).unwrap();

        grad_check_with(
            |ins| {
                let dist = ac.forward_actor(&ins[0]).map_err(map_omni_err)?;
                let lp = dist.log_prob_continuous_raw(&raw_u, &space).map_err(map_omni_err)?;
                let ent = dist.entropy().map_err(map_omni_err)?;
                let pg = adv.mul(&lp)?.mean_all()?.neg()?;
                pg.sub(&ent.mean_all()?.mul_scalar(0.1)?)
            },
            std::slice::from_ref(&feats),
            &gc,
        )
        .expect("continuous actor input grad_check");

        check_param_grads(
            &ac.actor.parameters(),
            || {
                let dist = ac.forward_actor(&feats).unwrap();
                let lp = dist.log_prob_continuous_raw(&raw_u, &space).unwrap();
                let ent = dist.entropy().unwrap();
                adv.mul(&lp)
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .neg()
                    .unwrap()
                    .sub(&ent.mean_all().unwrap().mul_scalar(0.1).unwrap())
                    .unwrap()
            },
            1e-3,
            3e-3,
            2e-2,
        );
    }

    // 3. Twin Distributional Critics (SymlogTwoHot CE + slow-target reg) grad check.
    {
        let mut rng = Rng::seed(1003);
        let cfg = OmniActorCriticConfig {
            feature_dim: 6,
            action: WorldActionConfig::Discrete { num_actions: 3 },
            hidden_dim: 8,
            num_layers: 2,
            num_critics: 2,
            critic_agg: OmniCriticAgg::Min,
            twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
            ..OmniActorCriticConfig::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for nt in ac.critics.named_tensors() {
                if nt.name.ends_with(".out.weight") {
                    nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.2, &mut rng)).unwrap();
                }
            }
        }
        let feats = Tensor::randn([3, 6], 0.0, 0.7, &mut rng);
        let targets = Tensor::from_vec(vec![-2.5f32, 0.4, 6.0], [3]).unwrap();
        let slow_v = Tensor::from_vec(vec![-1.0f32, 0.2, 3.0], [3]).unwrap();
        let weights = Tensor::from_vec(vec![1.0f32, 0.8, 0.6], [3]).unwrap();

        grad_check_with(
            |ins| {
                let logits_list = ac.forward_critic_logits(&ins[0]).map_err(map_omni_err)?;
                let l0 = ac
                    .twohot_loss_from_logits(&logits_list[0], &targets, Some(&weights))
                    .map_err(map_omni_err)?;
                let r0 = ac
                    .twohot_loss_from_logits(&logits_list[0], &slow_v, Some(&weights))
                    .map_err(map_omni_err)?;
                let l1 = ac
                    .twohot_loss_from_logits(&logits_list[1], &targets, Some(&weights))
                    .map_err(map_omni_err)?;
                let r1 = ac
                    .twohot_loss_from_logits(&logits_list[1], &slow_v, Some(&weights))
                    .map_err(map_omni_err)?;
                l0.add(&r0)?.add(&l1)?.add(&r1)?.mul_scalar(0.5)
            },
            std::slice::from_ref(&feats),
            &gc,
        )
        .expect("twin critic input grad_check");

        check_param_grads(
            &ac.critics.parameters(),
            || {
                let logits_list = ac.forward_critic_logits(&feats).unwrap();
                let l0 = ac.twohot_loss_from_logits(&logits_list[0], &targets, Some(&weights)).unwrap();
                let r0 = ac.twohot_loss_from_logits(&logits_list[0], &slow_v, Some(&weights)).unwrap();
                let l1 = ac.twohot_loss_from_logits(&logits_list[1], &targets, Some(&weights)).unwrap();
                let r1 = ac.twohot_loss_from_logits(&logits_list[1], &slow_v, Some(&weights)).unwrap();
                l0.add(&r0).unwrap().add(&l1).unwrap().add(&r1).unwrap().mul_scalar(0.5).unwrap()
            },
            1e-3,
            3e-3,
            2e-2,
        );
    }
}

#[test]
fn gpu_vs_cpu_parity_actor_critic_features_policy_and_critics() {
    let Some(dev) = gpu() else {
        return;
    };
    let sample_1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };

    for (act_cfg, space) in [
        (
            WorldActionConfig::Discrete { num_actions: 5 },
            ActionSpace::Discrete {
                names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into(), "a4".into()],
            },
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            ActionSpace::Continuous {
                dim: 2,
                low: vec![-1.0, -2.0],
                high: vec![1.0, 2.0],
                names: vec!["x".into(), "y".into()],
            },
        ),
    ] {
        let model_cpu = make_tiny_model(act_cfg.clone(), 2, 8, 55);
        let mut model_gpu = model_cpu.clone_weights().unwrap();
        model_gpu.to_device(dev).unwrap();
        model_gpu.eval();

        let ac_cfg = OmniActorCriticConfig::for_model(model_cpu.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2);
        let mut rng = Rng::seed(77);
        let ac_cpu = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for nt in ac_cpu.critics.named_tensors() {
                if nt.name.ends_with(".out.weight") {
                    nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.2, &mut rng)).unwrap();
                }
            }
        }
        ac_cpu.eval();
        let mut ac_gpu = ac_cpu.clone_weights().unwrap();
        ac_gpu.to_device(dev).unwrap();
        ac_gpu.eval();

        let frames = vec![make_test_image(32, 32, 2), make_test_image(32, 32, 5)];
        let mut eng_cpu = OmniRolloutEngine::new(model_cpu, sample_1, 9).unwrap();
        let mut eng_gpu = OmniRolloutEngine::new(model_gpu, sample_1, 9).unwrap();
        eng_cpu.reset_frames(&frames, Some(9)).unwrap();
        eng_gpu.reset_frames(&frames, Some(9)).unwrap();

        let f_cpu = extract_rl_features_from_state(eng_cpu.omni_model(), eng_cpu.state()).unwrap();
        let f_gpu = extract_rl_features_from_state(eng_gpu.omni_model(), eng_gpu.state()).unwrap();
        assert_close(f_gpu.as_tensor(), f_cpu.as_tensor(), 2e-3, 2e-3, "GPU vs CPU RL features");

        let d_cpu = ac_cpu.forward_actor(f_cpu.as_tensor()).unwrap();
        let d_gpu = ac_gpu.forward_actor(f_gpu.as_tensor()).unwrap();
        assert_close(&d_gpu.entropy().unwrap(), &d_cpu.entropy().unwrap(), 2e-3, 2e-3, "GPU vs CPU entropy");

        let g_cpu = d_cpu.greedy_actions(&space).unwrap();
        let g_gpu = d_gpu.greedy_actions(&space).unwrap();
        let lp_cpu = d_cpu.log_prob_actions(&g_cpu, &space).unwrap();
        let lp_gpu = d_gpu.log_prob_actions(&g_gpu, &space).unwrap();
        assert_close(&lp_gpu, &lp_cpu, 3e-3, 3e-3, "GPU vs CPU log_prob");

        let v_cpu = ac_cpu.predict_value(f_cpu.as_tensor()).unwrap();
        let v_gpu = ac_gpu.predict_value(f_gpu.as_tensor()).unwrap();
        assert_close(&v_gpu, &v_cpu, 3e-3, 3e-3, "GPU vs CPU critic value");

        let mut r1 = Rng::seed(12);
        let mut r2 = Rng::seed(12);
        let _a_cpu =
            ac_cpu.select_action(eng_cpu.omni_model(), eng_cpu.state(), &space, true, &mut r1).unwrap();
        let _a_gpu =
            ac_gpu.select_action(eng_gpu.omni_model(), eng_gpu.state(), &space, true, &mut r2).unwrap();
        assert_eq!(ac_gpu.device(), dev);
        assert_eq!(ac_cpu.device(), Device::Cpu);
    }
}
