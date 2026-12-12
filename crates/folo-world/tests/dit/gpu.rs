//! GPU vs CPU parity, `ForwardPlans::run_many` multi-step ODE replay (single, batched, and
//! depth-1 F16), and real F16 AMP `grad_checkpoint` parity tests for [`DiTWorldModel`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel,
};

use crate::common::{assert_close, clone_dit_model, f32s, gpu, randomize_zero_init_layers, synth_image};

#[test]
fn dit_gpu_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_patch_size(2)
    .with_reward_done(true)
    .with_memory_channels(8);

    let cpu_model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(12)).unwrap();
    randomize_zero_init_layers(&cpu_model, 73, 0.1);
    let gpu_model = clone_dit_model(&cpu_model, dev);

    // 1. Forward & backward parity on GPU vs CPU (velocity, reward, done, recurrent memory).
    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c, mem_c) = (
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.25], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap(),
        Tensor::randn([2, 8, 8, 8], 0.0, 0.3, &mut rng),
    );
    let (x_g, ctx_g, t_g, tau_g, act_g, mem_g) = (
        x_c.detach().to_device(dev).unwrap().requires_grad_(),
        ctx_c.to_device(dev).unwrap(),
        t_c.to_device(dev).unwrap(),
        tau_c.to_device(dev).unwrap(),
        act_c.to_device(dev).unwrap(),
        mem_c.to_device(dev).unwrap(),
    );
    let yc =
        cpu_model.predict_velocity_with_memory(&x_c, &ctx_c, &t_c, &tau_c, &act_c, Some(&mem_c)).unwrap();
    let yg =
        gpu_model.predict_velocity_with_memory(&x_g, &ctx_g, &t_g, &tau_g, &act_g, Some(&mem_g)).unwrap();
    assert_close(&yg.velocity, &yc.velocity, 3e-3, 3e-3, "gpu dit vel");
    assert_close(yg.reward.as_ref().unwrap(), yc.reward.as_ref().unwrap(), 3e-3, 3e-3, "gpu dit rew");
    assert_close(
        yg.done_logits.as_ref().unwrap(),
        yc.done_logits.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit done",
    );
    assert_close(yg.memory_out.as_ref().unwrap(), yc.memory_out.as_ref().unwrap(), 3e-3, 3e-3, "gpu dit mem");

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (rew_c, done_c) =
        (Tensor::from_slice(&[1.0f32, -0.5], [2]).unwrap(), Tensor::from_slice(&[0u8, 1], [2]).unwrap());
    let (rew_g, done_g) = (rew_c.to_device(dev).unwrap(), done_c.to_device(dev).unwrap());
    let lc = obj
        .compute_loss(
            &cpu_model,
            &x_c.detach(),
            &ctx_c,
            &act_c,
            Some(&rew_c),
            Some(&done_c),
            &mut Rng::seed(33),
        )
        .unwrap();
    let lg = obj
        .compute_loss(
            &gpu_model,
            &x_g.detach(),
            &ctx_g,
            &act_g,
            Some(&rew_g),
            Some(&done_g),
            &mut Rng::seed(33),
        )
        .unwrap();
    assert!((lg.total_value - lc.total_value).abs() < 3e-3);
    let (gc, gg) = (lc.total.backward().unwrap(), lg.total.backward().unwrap());
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 8e-3, 8e-3, &format!("gpu dit grad {name}"));
    }

    // 2. RolloutEngine GPU-vs-CPU parity & ForwardPlans replay.
    let init_ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let mut ce = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    let mut ge = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(555)).unwrap();
    ge.reset_tensor(init_ctx, Some(555)).unwrap();
    for (i, a) in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)]
        .iter()
        .enumerate()
    {
        assert_close(
            &ge.step(a).unwrap().frame,
            &ce.step(a).unwrap().frame,
            5e-3,
            5e-3,
            &format!("step {i}"),
        );
    }
    assert!(ge.plan_replays() >= 1, "refusal={:?}", ge.plan_refusal());

    // 3. BatchedRolloutEngine ForwardPlans replay on GPU.
    let mut gbm = DiTWorldModel::new(cfg, &mut Rng::seed(12)).unwrap();
    randomize_zero_init_layers(&gbm, 73, 0.1);
    gbm.to_device(dev).unwrap();
    let mut be = BatchedRolloutEngine::new(gbm, SampleConfig::new(OdeSolver::Euler, 2), 2, 77).unwrap();
    be.reset_broadcast(&[synth_image(16, 16, 5), synth_image(16, 16, 6)], &[Action::Discrete(0)], Some(77))
        .unwrap();
    for _ in 0..3 {
        be.step_batch(&[Action::Discrete(1), Action::Discrete(4)]).unwrap();
    }
    assert!(be.plan_replays() >= 1, "refusal={:?}", be.plan_refusal());

    // 4. Depth-1 F16 rollout replay + GPU AMP grad_checkpoint parity.
    if folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16) {
        let cfg_d1 = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_patch_size(2)
        .with_dims(64, 1, 4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let mut gf16 = DiTWorldModel::new(cfg_d1.clone(), &mut Rng::seed(81)).unwrap();
        randomize_zero_init_layers(&gf16, 82, 0.08);
        gf16.to_dtype(DType::F16).unwrap();
        gf16.to_device(dev).unwrap();
        let mut ef16 = RolloutEngine::new(gf16, SampleConfig::new(OdeSolver::Euler, 2), 83).unwrap();
        ef16.reset_frames(&[synth_image(16, 16, 1), synth_image(16, 16, 2)], Some(83)).unwrap();
        for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)] {
            assert!(f32s(&ef16.step(&a).unwrap().frame).iter().all(|v| v.is_finite()));
        }
        assert!(ef16.plan_replays() >= 1);

        let mut gamp = DiTWorldModel::new(cfg_d1, &mut Rng::seed(84)).unwrap();
        randomize_zero_init_layers(&gamp, 85, 0.08);
        gamp.to_device(dev).unwrap();
        let (xa, ca, aa) = (
            Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
            Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
            Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap().to_device(dev).unwrap(),
        );
        let (ra, da) = (
            Tensor::from_slice(&[0.5f32, -0.5], [2]).unwrap().to_device(dev).unwrap(),
            Tensor::from_slice(&[0u8, 1], [2]).unwrap().to_device(dev).unwrap(),
        );
        let (lp, gp) = with_autocast(true, || {
            assert_eq!(
                gamp.predict_velocity(&xa, &ca, &t_g, &tau_g, &aa).unwrap().velocity.dtype(),
                DType::F16
            );
            let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(86)).unwrap();
            (l.total_value, l.total.backward().unwrap())
        });
        gamp.set_grad_checkpoint(true);
        let (lc, gc) = with_autocast(true, || {
            let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(86)).unwrap();
            (l.total_value, l.total.backward().unwrap())
        });
        assert!((lc - lp).abs() < 1e-3);
        for (name, p) in gamp.named_parameters() {
            assert_close(gc.get(&p).unwrap(), gp.get(&p).unwrap(), 5e-3, 5e-3, &format!("amp ckpt {name}"));
        }
    }
}
