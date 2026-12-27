//! GPU vs CPU parity, `ForwardPlans::run_many` multi-step ODE replay (single, batched, and
//! depth-1 F16), and real F16 AMP `grad_checkpoint` parity tests for [`DiTWorldModel`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{BatchedRolloutEngine, DiTWorldModel, OdeSolver, SampleConfig, WorldModel};

use crate::common::*;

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
        &t_u32(&[1, 3, 2, 4], [2, 2]),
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
    be.reset_broadcast(&synth_images(16, &[5, 6]), &[Action::Discrete(0)], Some(77)).unwrap();
    for _ in 0..3 {
        be.step_batch(&disc_acts(&[1, 4])).unwrap();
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
    assert_rollout_plan_replays(
        gf16,
        SampleConfig::new(OdeSolver::Euler, 2),
        &synth_images(16, &[1, 2]),
        &[0, 1, 2],
        83,
        1,
        "dit f16",
    );

    let mut gamp = DiTWorldModel::new(cfg_d1, &mut Rng::seed(84)).unwrap();
    randomize_zero_init_layers(&gamp, 85, 0.08);
    gamp.to_device(dev).unwrap();
    let obj = flow_without_cfg_dropout(0.0);
    let (xa, ca, aa, ra, da, t_g, tau_g) = (
        to_dev(&Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng), dev),
        to_dev(&Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng), dev),
        to_dev(&t_u32(&[0, 1, 2, 3], [2, 2]), dev),
        to_dev(&t_f32(&[0.5, -0.5], [2]), dev),
        to_dev(&t_u8(&[0, 1], [2]), dev),
        to_dev(&t_f32(&[0.25, 0.75], [2]), dev),
        to_dev(&t_f32(&[0.0, 0.25], [2]), dev),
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
    assert_abs_lt(lc, lp, 1e-3, "amp ckpt loss");
    assert_param_grads_close(&gamp, &gamp, &gp, &gc, 5e-3, true, "amp ckpt");
}
