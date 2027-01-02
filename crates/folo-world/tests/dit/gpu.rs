//! GPU vs CPU parity, `ForwardPlans::run_many` multi-step ODE replay (single, batched, and
//! depth-1 F16), and real F16 AMP `grad_checkpoint` parity tests for [`DiTWorldModel`].

use folo_core::rng::Rng;
use folo_core::{DType, with_autocast};
use folo_data::world::Action;
use folo_world::WorldModel;

use crate::common::*;

#[test]
fn dit_gpu_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let cfg = tiny_dit_cfg(16, 2, 5).with_patch_size(2).with_reward_done(true).with_memory_channels(8);
    let cpu_model = dit_raw(cfg, 12);
    randomize_zero_init_layers(&cpu_model, 73, 0.1);
    let (gpu_model, gbm) = (clone_dit_model(&cpu_model, dev), clone_dit_model(&cpu_model, dev));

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
    let _ = assert_rollout_gpu_parity(cpu_model, gpu_model, 16, 555, &mut rng);

    let mut be = batched_e(gbm, euler(2), 2, 77);
    be.reset_broadcast(&synth_images(16, &[5, 6]), &[Action::Discrete(0)], Some(77)).unwrap();
    (0..3).for_each(|_| {
        be.step_batch(&disc_acts(&[1, 4])).unwrap();
    });
    assert!(be.plan_replays() >= 1, "refusal={:?}", be.plan_refusal());

    let Some(_) = gpu_f16() else { return };
    let cfg_d1 = tiny_dit_cfg(16, 2, 4)
        .with_patch_size(2)
        .with_dims(64, 1, 4)
        .with_memory_channels(8)
        .with_reward_done(true);
    let gf16 = dit_raw(cfg_d1.clone(), 81);
    randomize_zero_init_layers(&gf16, 82, 0.08);
    assert_rollout_plan_replays(
        prep_gpu(gf16, dev, DType::F16, false),
        euler(2),
        &synth_images(16, &[1, 2]),
        &[0, 1, 2],
        83,
        1,
        "dit f16",
    );

    let mut gamp = dit_raw(cfg_d1, 84);
    randomize_zero_init_layers(&gamp, 85, 0.08);
    gamp = prep_gpu(gamp, dev, DType::F32, false);
    let obj = flow_without_cfg_dropout(0.0);
    let (xa_c, ca_c) = rand_x_ctx(2, 3, 2, 16, 16, 0.5, &mut rng);
    let (xa, ca, aa, ra, da, t_g, tau_g) = (
        to_dev(&xa_c, dev),
        to_dev(&ca_c, dev),
        to_dev(&t_u32(&[0, 1, 2, 3], [2, 2]), dev),
        to_dev(&t_f32(&[0.5, -0.5], [2]), dev),
        to_dev(&t_u8(&[0, 1], [2]), dev),
        to_dev(&t_f32(&[0.25, 0.75], [2]), dev),
        to_dev(&t_f32(&[0.0, 0.25], [2]), dev),
    );
    let run_amp = |m: &folo_world::DiTWorldModel, check_f16: bool| {
        with_autocast(true, || {
            if check_f16 {
                assert_eq!(
                    m.predict_velocity(&xa, &ca, &t_g, &tau_g, &aa).unwrap().velocity.dtype(),
                    DType::F16
                );
            }
            let l = obj.compute_loss(m, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(86)).unwrap();
            (l.total_value, l.total.backward().unwrap())
        })
    };
    let (lp, gp) = run_amp(&gamp, true);
    gamp.set_grad_checkpoint(true);
    let (lc, gc) = run_amp(&gamp, false);
    assert_abs_lt(lc, lp, 1e-3, "amp ckpt loss");
    assert_param_grads_close(&gamp, &gamp, &gp, &gc, 5e-3, true, "amp ckpt");
}
