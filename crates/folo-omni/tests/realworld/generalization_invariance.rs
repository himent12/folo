//! Integration tests for PR-2 generalization features in `folo-omni`:
//! appearance-normalized `ObjectPriorInjector` and training-only MixStyle feature jitter.

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OMNI_FORMAT_SPEC, OmniObjective, OmniObjectiveConfig};
use folo_world::OdeSolver;

#[test]
fn normalize_scene_prior_folo_spec1_backward_compat_and_roundtrip() {
    let default_cfg = tiny_cfg(32, 32, 2, 2);
    assert!(!default_cfg.normalize_scene_prior);
    assert_json_omits_and_roundtrips(&default_cfg, &["normalize_scene_prior"]);

    let norm_cfg = default_cfg.clone().with_normalize_scene_prior(true);
    assert!(!default_cfg.same_architecture(&norm_cfg));
    let m_default = new_model(default_cfg, 7001);
    let m_norm = new_model(norm_cfg.clone(), 7001);
    assert_eq!(m_default.param_count(), m_norm.param_count());
    let mut rng = Rng::seed(7002);
    perturb_zero_inits(&m_norm, &mut rng);
    m_norm.eval();

    let (loaded, loaded_meta) = roundtrip_omni_bytes(&m_norm, OdeSolver::Euler, 2, None);
    assert!(
        loaded_meta.spec == OMNI_FORMAT_SPEC
            && loaded_meta.model == norm_cfg
            && loaded.config().normalize_scene_prior
    );
    assert!(loaded.object_prior.as_ref().unwrap().normalize_scene_prior());

    let _ng = no_grad();
    let (x, ctx) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.3f32], [1]).unwrap(),
        Tensor::zeros([1]),
        Tensor::from_slice(&[1u32], [1]).unwrap(),
    );
    assert_bits_eq(
        &loaded.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, false).unwrap().velocity,
        &m_norm.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, false).unwrap().velocity,
        "normalize_scene_prior round-trip",
    );
}

#[test]
fn omni_objective_mix_style_training_only_bit_identity_and_latent_support() {
    let base_ocfg = OmniObjectiveConfig {
        t_zero_prob: 0.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        temporal_corrupt_prob: 0.0,
        temporal_det_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        det_loss_weight: 0.5,
        ..OmniObjectiveConfig::default()
    };
    assert!(
        base_ocfg.feature_style_jitter_prob == 0.0
            && (base_ocfg.feature_style_jitter_alpha - 0.3).abs() < 1e-6
    );
    for bad in [
        OmniObjectiveConfig { feature_style_jitter_prob: -0.1, ..base_ocfg.clone() },
        OmniObjectiveConfig { feature_style_jitter_prob: 1.1, ..base_ocfg.clone() },
        OmniObjectiveConfig { feature_style_jitter_alpha: 0.0, ..base_ocfg.clone() },
        OmniObjectiveConfig { feature_style_jitter_alpha: 1.5, ..base_ocfg.clone() },
    ] {
        assert!(OmniObjective::new(bad).is_err());
    }

    let obj_off = OmniObjective::new(base_ocfg.clone()).unwrap();
    let obj_on = OmniObjective::new(OmniObjectiveConfig {
        feature_style_jitter_prob: 1.0,
        feature_style_jitter_alpha: 0.5,
        ..base_ocfg
    })
    .unwrap();

    let mut rng = Rng::seed(7101);
    let model = perturbed_model(tiny_cfg(32, 32, 2, 2).with_normalize_scene_prior(true), &mut rng);
    let (x1, ctx) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.7, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.7, &mut rng),
    );
    let act = Tensor::from_slice(&[1u32, 2], [2]).unwrap();
    let boxes = vec![vec![mk_box(0, 0.45, 0.55, 0.25, 0.25)], vec![mk_box(1, 0.45, 0.55, 0.25, 0.25)]];

    let step = |obj: &OmniObjective, m: &FoloOmniModel, x: &Tensor, context: &Tensor, seed| {
        obj.compute_joint_step(
            m,
            None,
            x,
            context,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(seed),
        )
        .unwrap()
        .0
    };
    model.train();
    let l_off_a = step(&obj_off, &model, &x1, &ctx, 900);
    let l_off_b = step(&obj_off, &model, &x1, &ctx, 900);
    assert_eq!(
        (l_off_a.total_value.to_bits(), l_off_a.det.to_bits()),
        (l_off_b.total_value.to_bits(), l_off_b.det.to_bits())
    );

    let l_on = step(&obj_on, &model, &x1, &ctx, 900);
    assert!(l_on.total_value.is_finite() && l_on.det.is_finite() && (l_on.det - l_off_a.det).abs() > 1e-5);
    assert_all_grads_finite(&model, &l_on.total, "mixstyle pixel");

    model.eval();
    let (l_eval_off, l_eval_on) =
        (step(&obj_off, &model, &x1, &ctx, 901), step(&obj_on, &model, &x1, &ctx, 901));
    assert_eq!(
        (l_eval_off.total_value.to_bits(), l_eval_off.det.to_bits()),
        (l_eval_on.total_value.to_bits(), l_eval_on.det.to_bits())
    );

    let lat_model =
        new_model(tiny_cfg(128, 128, 2, 2).with_latent(4, 4).with_normalize_scene_prior(true), 7201);
    perturb_zero_inits(&lat_model, &mut rng);
    lat_model.train();
    let (z1, z_ctx) = (
        Tensor::randn([2, 4, 32, 32], 0.0, 0.8, &mut rng),
        Tensor::randn([2, 8, 32, 32], 0.0, 0.8, &mut rng),
    );
    let (lat_off, lat_on) =
        (step(&obj_off, &lat_model, &z1, &z_ctx, 902), step(&obj_on, &lat_model, &z1, &z_ctx, 902));
    assert!(lat_on.total_value.is_finite() && (lat_on.det - lat_off.det).abs() > 1e-5);
    assert_all_grads_finite(&lat_model, &lat_on.total, "mixstyle latent");

    let legacy_empty: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert!(
        legacy_empty == OmniObjectiveConfig::default()
            && legacy_empty.feature_style_jitter_prob == 0.0
            && legacy_empty.feature_style_jitter_alpha == 0.3
    );
    legacy_empty.validate().unwrap();

    let v_imgs = Tensor::randn([2, 3, 32, 32], 0.0, 0.8, &mut Rng::seed(7301));
    let v_targets = [[0.0f32, 0.0, 0.5, 0.5, 0.25, 0.25], [1.0, 1.0, 0.4, 0.6, 0.25, 0.25]];
    let v_model = new_model(tiny_cfg(32, 32, 2, 2), 7302);
    v_model.train();
    let v_clean = obj_on.compute_vision_only_step_with_rng(&v_model, &v_imgs, &v_targets, 0.5, None).unwrap();
    let v_jitter = obj_on
        .compute_vision_only_step_with_rng(&v_model, &v_imgs, &v_targets, 0.5, Some(&mut Rng::seed(7303)))
        .unwrap();
    assert!(v_jitter.total_value.is_finite() && (v_jitter.det - v_clean.det).abs() > 1e-6);
}
