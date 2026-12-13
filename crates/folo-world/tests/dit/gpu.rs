//! GPU vs CPU parity, `ForwardPlans::run_many` multi-step ODE replay (single, batched, and
//! depth-1 F16), and real F16 AMP `grad_checkpoint` parity tests for [`DiTWorldModel`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, DiTWorldModel, FlowObjective, FlowObjectiveConfig, OdeSolver, RolloutEngine,
    SampleConfig, WorldModel,
};

use crate::common::{
    assert_gpu_world_model_parity, assert_param_grads_close, assert_rollout_gpu_parity, clone_dit_model,
    f32s, gpu, gpu_f16, randomize_zero_init_layers, synth_image, tiny_dit_cfg,
};

#[test]
fn dit_gpu_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let cfg = tiny_dit_cfg(16, 2, 5).with_patch_size(2).with_reward_done(true).with_memory_channels(8);
    let cpu_model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(12)).unwrap();
    randomize_zero_init_layers(&cpu_model, 73, 0.1);
    let gpu_model = clone_dit_model(&cpu_model, dev);

    // 1. Forward & backward parity on GPU vs CPU (velocity, reward, done, recurrent memory).
    assert_gpu_world_model_parity(
        &cpu_model,
        &gpu_model,
        dev,
        16,
        Some([2, 8, 8, 8]),
        &Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap(),
        3e-3,
        8e-3,
        &mut rng,
    );

    // 2. RolloutEngine GPU-vs-CPU parity & ForwardPlans replay.
    let _ = assert_rollout_gpu_parity(cpu_model, gpu_model, 16, 555, &mut rng);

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
    let Some(_) = gpu_f16() else { return };
    let cfg_d1 = tiny_dit_cfg(16, 2, 4)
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
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (xa, ca, aa, ra, da, t_g, tau_g) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
        Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0.5f32, -0.5], [2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0u8, 1], [2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.25], [2]).unwrap().to_device(dev).unwrap(),
    );
    let (lp, gp) = with_autocast(true, || {
        assert_eq!(gamp.predict_velocity(&xa, &ca, &t_g, &tau_g, &aa).unwrap().velocity.dtype(), DType::F16);
        let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(86)).unwrap();
        (l.total_value, l.total.backward().unwrap())
    });
    gamp.set_grad_checkpoint(true);
    let (lc, gc) = with_autocast(true, || {
        let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(86)).unwrap();
        (l.total_value, l.total.backward().unwrap())
    });
    assert!((lc - lp).abs() < 1e-3);
    assert_param_grads_close(&gamp, &gamp, &gp, &gc, 5e-3, true, "amp ckpt");
}
