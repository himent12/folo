//! Integration tests for PR-2 generalization features in `folo-omni`:
//! - Appearance-normalized `ObjectPriorInjector` (`.folo` spec-1 backward compatibility & round-trip)
//! - Training-only MixStyle feature jitter wiring inside `OmniObjective` (pixel & latent models,
//!   exact bit-identity when `feature_style_jitter_prob == 0.0`, eval isolation, and finite gradients).

use crate::common;

use common::{assert_bits_eq, perturb_zero_inits, tiny_cfg, to_cpu_f32};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OMNI_FORMAT_SPEC, OmniModelConfig, OmniObjective, OmniObjectiveConfig, OmniWeightsMeta,
    load_omni_weights_from_bytes, write_omni_weights_to_bytes,
};
use folo_world::OdeSolver;

fn sample_boxes(b: usize) -> Vec<Vec<FrameBox>> {
    (0..b)
        .map(|i| vec![FrameBox { class_id: (i % 2) as u32, cx: 0.45, cy: 0.55, w: 0.25, h: 0.25 }])
        .collect()
}

#[test]
fn normalize_scene_prior_folo_spec1_backward_compat_and_roundtrip() {
    // 1. Legacy JSON without `normalize_scene_prior` deserializes cleanly to `false`.
    let default_cfg = tiny_cfg(32, 32, 2, 2);
    assert!(!default_cfg.normalize_scene_prior);
    let json_default = serde_json::to_string(&default_cfg).unwrap();
    assert!(
        !json_default.contains("normalize_scene_prior"),
        "default false flag should be omitted by skip_serializing_if"
    );
    let back_default: OmniModelConfig = serde_json::from_str(&json_default).unwrap();
    assert!(!back_default.normalize_scene_prior);

    // 2. Model with `normalize_scene_prior = true` keeps spec = 1 and zero extra parameters,
    //    and round-trips bit-identically through `.folo` bytes.
    let norm_cfg = default_cfg.clone().with_normalize_scene_prior(true);
    assert!(!default_cfg.same_architecture(&norm_cfg));
    let m_default = FoloOmniModel::new(default_cfg, &mut Rng::seed(7001)).unwrap();
    let m_norm = FoloOmniModel::new(norm_cfg.clone(), &mut Rng::seed(7001)).unwrap();
    assert_eq!(m_default.param_count(), m_norm.param_count());
    let mut rng = Rng::seed(7002);
    perturb_zero_inits(&m_norm, &mut rng);
    m_norm.eval();

    let meta = OmniWeightsMeta::new(norm_cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
    assert_eq!(meta.spec, OMNI_FORMAT_SPEC);
    let bytes = write_omni_weights_to_bytes(&m_norm, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded_meta, meta);
    assert!(loaded.config().normalize_scene_prior);
    assert!(loaded.object_prior.as_ref().unwrap().normalize_scene_prior());

    let _ng = no_grad();
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.3f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[1u32], [1]).unwrap();
    let v0 = m_norm.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, false).unwrap();
    let v1 = loaded.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, false).unwrap();
    assert_bits_eq(&v1.velocity, &v0.velocity, "normalize_scene_prior .folo round-trip");
}

#[test]
fn omni_objective_mix_style_training_only_bit_identity_and_latent_support() {
    // Config validation for feature_style_jitter_{prob,alpha}.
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
    assert_eq!(base_ocfg.feature_style_jitter_prob, 0.0);
    assert!((base_ocfg.feature_style_jitter_alpha - 0.3).abs() < 1e-6);
    assert!(
        OmniObjective::new(OmniObjectiveConfig { feature_style_jitter_prob: -0.1, ..base_ocfg.clone() })
            .is_err()
    );
    assert!(
        OmniObjective::new(OmniObjectiveConfig { feature_style_jitter_prob: 1.1, ..base_ocfg.clone() })
            .is_err()
    );
    assert!(
        OmniObjective::new(OmniObjectiveConfig { feature_style_jitter_alpha: 0.0, ..base_ocfg.clone() })
            .is_err()
    );
    assert!(
        OmniObjective::new(OmniObjectiveConfig { feature_style_jitter_alpha: 1.5, ..base_ocfg.clone() })
            .is_err()
    );

    let obj_off = OmniObjective::new(base_ocfg.clone()).unwrap();
    let obj_on = OmniObjective::new(OmniObjectiveConfig {
        feature_style_jitter_prob: 1.0,
        feature_style_jitter_alpha: 0.5,
        ..base_ocfg.clone()
    })
    .unwrap();

    // 1. Pixel-space model: training mode applies MixStyle (changes det loss & flows finite grads),
    //    eval mode skips MixStyle bit-identically, and prob == 0.0 is bit-identical across runs.
    let mut rng = Rng::seed(7101);
    let model =
        FoloOmniModel::new(tiny_cfg(32, 32, 2, 2).with_normalize_scene_prior(true), &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);

    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.7, &mut rng);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.7, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2], [2]).unwrap();
    let boxes = sample_boxes(2);

    model.train();
    let (l_off_a, _) = obj_off
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(900),
        )
        .unwrap();
    let (l_off_b, _) = obj_off
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(900),
        )
        .unwrap();
    assert_eq!(l_off_a.total_value.to_bits(), l_off_b.total_value.to_bits());
    assert_eq!(l_off_a.det.to_bits(), l_off_b.det.to_bits());

    let (l_on, _) = obj_on
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(900),
        )
        .unwrap();
    assert!(l_on.total_value.is_finite() && l_on.det.is_finite());
    assert!(
        (l_on.det - l_off_a.det).abs() > 1e-5,
        "training-mode MixStyle should alter neck features & det loss: off={}, on={}",
        l_off_a.det,
        l_on.det
    );
    let grads = l_on.total.backward().unwrap();
    assert!(
        model
            .parameters()
            .iter()
            .all(|p| grads.get(p).is_none_or(|g| to_cpu_f32(g).iter().all(|v| v.is_finite()))),
        "all gradients with MixStyle enabled must be finite"
    );

    // Eval mode: MixStyle MUST NOT run -> exact bit-identity between obj_off and obj_on.
    model.eval();
    let (l_eval_off, _) = obj_off
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(901),
        )
        .unwrap();
    let (l_eval_on, _) = obj_on
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(901),
        )
        .unwrap();
    assert_eq!(l_eval_off.total_value.to_bits(), l_eval_on.total_value.to_bits());
    assert_eq!(l_eval_off.det.to_bits(), l_eval_on.det.to_bits());

    // 2. Latent-space model (`latent_channels = 4, latent_downsample = 4`): MixStyle works directly
    //    on pre-encoded latent features without pixel HSV!
    let lat_cfg = tiny_cfg(128, 128, 2, 2).with_latent(4, 4).with_normalize_scene_prior(true);
    let lat_model = FoloOmniModel::new(lat_cfg, &mut Rng::seed(7201)).unwrap();
    perturb_zero_inits(&lat_model, &mut rng);
    lat_model.train();
    let z1 = Tensor::randn([2, 4, 32, 32], 0.0, 0.8, &mut rng);
    let z_ctx = Tensor::randn([2, 8, 32, 32], 0.0, 0.8, &mut rng);
    let (lat_off, _) = obj_off
        .compute_joint_step(
            &lat_model,
            None,
            &z1,
            &z_ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(902),
        )
        .unwrap();
    let (lat_on, _) = obj_on
        .compute_joint_step(
            &lat_model,
            None,
            &z1,
            &z_ctx,
            &act,
            None,
            None,
            Some(&boxes),
            None,
            None,
            &mut Rng::seed(902),
        )
        .unwrap();
    assert!(lat_on.total_value.is_finite() && (lat_on.det - lat_off.det).abs() > 1e-5);
    let lat_grads = lat_on.total.backward().unwrap();
    assert!(
        lat_model
            .parameters()
            .iter()
            .all(|p| lat_grads.get(p).is_none_or(|g| to_cpu_f32(g).iter().all(|v| v.is_finite())))
    );

    // 3. Pre-PR OmniObjectiveConfig JSON omitting `feature_style_jitter_*` deserializes to valid
    //    defaults (`prob = 0.0`, `alpha = 0.3`) and passes `validate()`.
    let legacy_empty: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_empty, OmniObjectiveConfig::default());
    assert_eq!(legacy_empty.feature_style_jitter_prob, 0.0);
    assert_eq!(legacy_empty.feature_style_jitter_alpha, 0.3);
    legacy_empty.validate().unwrap();

    // 4. Public `compute_vision_only_step_with_rng` applies MixStyle when an RNG is passed.
    let v_imgs = Tensor::randn([2, 3, 32, 32], 0.0, 0.8, &mut Rng::seed(7301));
    let v_targets = [[0.0f32, 0.0, 0.5, 0.5, 0.25, 0.25], [1.0, 1.0, 0.4, 0.6, 0.25, 0.25]];
    let v_model = FoloOmniModel::new(tiny_cfg(32, 32, 2, 2), &mut Rng::seed(7302)).unwrap();
    v_model.train();
    let v_clean = obj_on.compute_vision_only_step_with_rng(&v_model, &v_imgs, &v_targets, 0.5, None).unwrap();
    let v_jitter = obj_on
        .compute_vision_only_step_with_rng(&v_model, &v_imgs, &v_targets, 0.5, Some(&mut Rng::seed(7303)))
        .unwrap();
    assert!(v_jitter.total_value.is_finite());
    assert!(
        (v_jitter.det - v_clean.det).abs() > 1e-6,
        "compute_vision_only_step_with_rng with prob=1.0 must apply MixStyle ({} vs {})",
        v_jitter.det,
        v_clean.det
    );
}
