//! Unified Vision-World (`FoloOmniModel`) wire types: scales, training configuration,
//! step and forecast inference reports, object-aware MPC planning objectives, and the
//! 6-axis unified evaluation report.

use serde::{Deserialize, Serialize};

use crate::ScoredBox;

/// Serialize an optional `f64` metric, collapsing any non-finite value (`±inf`, `NaN`) to `null`.
fn serialize_finite_opt_f64<S: serde::Serializer>(value: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match value.filter(|v| v.is_finite()) {
        Some(v) => s.serialize_f64(v),
        None => s.serialize_none(),
    }
}

/// Deserialize an optional `f64` metric, turning `null` or non-finite values into `None`.
fn deserialize_finite_opt_f64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let v = Option::<f64>::deserialize(d)?;
    Ok(v.filter(|x| x.is_finite()))
}

api_enums! {
    /// Unified Vision-World (`FoloOmniModel`) architecture scale.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    OmniScale {
        Tiny => "Tiny unified model for fast tests and lightweight prototyping.",
        #[default] N => "Nano unified model.",
        S => "Small unified model.",
        M => "Medium unified model.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A scale this build does not know (from a newer server or client): decodes instead of failing the record. Never sent; not in the schema.",
    }
    /// Training objective mode for a unified Vision-World model.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    OmniTrainMode {
        #[default] Joint => "Train detection and world-model objectives jointly.",
        VisionOnly => "Train only the vision detection pathway.",
        WorldSelfSupervised => "Train only the self-supervised world-model pathway.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A training mode this build does not know (from a newer server or client): decodes instead of failing the record. Never sent; not in the schema.",
    }
    /// Image coordinate axis for [`OmniPlanObjective::AlignAxis`].
    #[serde(rename_all = "lowercase")]
    [Hash]
    OmniAxis {
        X => "Horizontal (`x`) image axis.",
        Y => "Vertical (`y`) image axis.",
    }
}

enum_str!(OmniScale [ALL, parse] {
    Tiny => "tiny",
    N => "n",
    S => "s",
    M => "m",
} extra {
    Unknown => "unknown",
});

enum_str!(OmniTrainMode [ALL, parse] {
    Joint => "joint",
    VisionOnly => "vision_only",
    WorldSelfSupervised => "world_self_supervised",
} extra {
    Unknown => "unknown",
});

enum_str!(OmniAxis [ALL, parse] {
    X => "x",
    Y => "y",
});

api_structs! {
    /// Structural summary and capability flags of a unified Vision-World (`FoloOmniModel`) model.
    OmniModelSummary {
        pub arch: String => "Architecture identifier, e.g. `folo-omni-n`.",
        pub scale: OmniScale => "Model scale (`tiny`, `n`, `s`, `m`).",
        pub image_size: [u32; 2] => "Input and output frame resolution `[width, height]` in pixels.",
        pub num_classes: u32 => "Number of object detection classes.",
        #[serde(default)] pub class_names: Vec<String> => "Class names in class index order.",
        pub context_len: u32 => "Number of past context frames conditioned on per transition.",
        pub memory_channels: u32 => "Recurrent spatial memory channels (`0` disables recurrent memory).",
        #[serde(default)] pub has_reward_done: bool =>
            "True when auxiliary reward and terminal (`done`) prediction heads are enabled.",
        #[serde(default)] pub has_iou_head: bool =>
            "True when the detection head predicts box IoU quality scores.",
        #[serde(default)] pub has_o2o: bool =>
            "True when the NMS-free one-to-one detection head branch is enabled.",
        #[serde(default)] pub latent_space: bool =>
            "True when world transitions operate in a spatial VAE latent space.",
        #[serde(default)] pub object_prior_enabled: bool =>
            "True when detected object priors condition the world transition backbone.",
        #[serde(default)] pub predictive_fusion_enabled: bool =>
            "True when world-model predictive features fuse into the detection head.",
        pub params: u64 => "Total parameter count.",
    }
    /// Joint Vision-World training configuration. Every field has a default so partial configs deserialize cleanly.
    #[serde(default)]
    OmniTrainConfig {
        pub dataset: String => "Dataset path or registered dataset id.",
        pub mode: OmniTrainMode => "Training mode (`joint`, `vision_only`, or `world_self_supervised`).",
        pub scale: OmniScale => "Model scale (`tiny`, `n`, `s`, `m`).",
        pub epochs: u32 => "Total training epochs.",
        pub batch_size: u32 => "Minibatch size.",
        pub lr0: f64 => "Initial peak learning rate.",
        pub amp: bool => "Enable automatic mixed-precision training (f16).",
        pub use_ema: bool => "Maintain an EMA shadow copy of model weights for evaluation and export.",
        pub bptt_steps: u32 => "Truncated BPTT rollout steps per training batch (`>= 1`).",
        pub self_forcing_prob: f32 => "Self-Forcing context substitution probability in `[0, 1]`.",
        pub self_forcing_steps: u32 => "Chained single-step Self-Forcing rollout steps (`>= 1`).",
        pub self_forcing_ramp_epochs: u32 =>
            "Linear ramp duration in epochs for Self-Forcing probability (`0` disables ramping).",
        pub context_noise_std: f32 =>
            "Diffusion Forcing independent per-context-frame Gaussian noise standard deviation (`0.0` disables).",
        pub shortcut_consistency_weight: f32 =>
            "Shortcut self-consistency distillation loss weight (`0.0` disables).",
        pub det_loss_weight: f32 => "Weight applied to the current-frame object detection loss.",
        pub obj_flow_weight: f32 => "Object-focused weighting factor applied to flow-matching targets.",
        pub future_det_weight: f32 => "Weight applied to anticipated future-frame detection supervision.",
        pub temporal_corrupt_prob: f32 =>
            "Probability in `[0, 1]` of applying temporal frame corruption during training to encourage predictive recovery.",
        pub seed: u64 => "Deterministic master RNG seed.",
    }
    /// One unified perception-and-world step report, including current and anticipated detections.
    OmniStepReport {
        pub step: u64 => "0-based step index within the episode or rollout.",
        #[serde(default)] pub action_desc: String => "Human-readable description of the applied action.",
        #[serde(default)] pub detections: Vec<ScoredBox> => "Current-frame object detections, highest score first.",
        #[serde(default)] pub anticipated_detections: Vec<ScoredBox> =>
            "Anticipated next-frame object detections produced by the predictive pathway.",
        #[serde(default)] pub reward: Option<f32> =>
            "Predicted scalar reward, or `null` when reward prediction is disabled.",
        #[serde(default)] pub done_prob: Option<f32> =>
            "Predicted terminal (`done`) probability in `0..=1`, or `null` when unavailable.",
        #[serde(default)] pub done: Option<bool> =>
            "Thresholded terminal (`done`) prediction, or `null` when unavailable.",
        pub step_ms: f64 => "Wall-clock latency for this unified step in milliseconds.",
    }
    /// Predicted detections and auxiliary scalars at a single future rollout horizon.
    OmniForecastStep {
        pub horizon: u32 => "1-based rollout horizon offset from the current frame.",
        #[serde(default)] pub detections: Vec<ScoredBox> => "Predicted object detections at this horizon.",
        #[serde(default)] pub reward: Option<f32> =>
            "Predicted scalar reward at this horizon, or `null` when unavailable.",
        #[serde(default)] pub done_prob: Option<f32> =>
            "Predicted terminal (`done`) probability in `0..=1`, or `null` when unavailable.",
    }
    /// Axis 1 of [`OmniEvalReport`]: clean single-frame and temporal detection accuracy.
    [Copy, Default]
    OmniDetectionAxis {
        pub map50: f64 => "Mean Average Precision at IoU 0.50.",
        pub map50_95: f64 => "Mean Average Precision averaged across IoU 0.50:0.95.",
        pub precision: f64 => "Detection precision.",
        pub recall: f64 => "Detection recall.",
        pub f1: f64 => "Detection F1 score.",
        pub num_frames: u64 => "Number of evaluated frames.",
    }
    /// Axis 2 of [`OmniEvalReport`]: detection accuracy under a degraded stress condition, comparing stateless vs temporal recovery.
    OmniStressDetectionAxis {
        pub condition: String => "Stress condition name, e.g. `motion_blur`, `blackout`, or `occlusion`.",
        pub severity: u8 => "Stress severity tier (typically `1..=5`).",
        #[serde(default)] pub stateless_map50: Option<f64> =>
            "Stateless (single-frame) mAP@0.50 under this condition, when a stateless baseline was measured.",
        pub temporal_map50: f64 => "Temporal (predictive-fusion) mAP@0.50 under this condition.",
        pub temporal_map50_95: f64 => "Temporal (predictive-fusion) mAP@0.50:0.95 under this condition.",
        pub recall: f64 => "Temporal detection recall under this condition.",
        #[serde(default)] pub recovery_delta_map50: Option<f64> =>
            "mAP@0.50 recovery gain (`temporal_map50 - stateless_map50`), when `stateless_map50` is present.",
    }
    /// Axis 3 of [`OmniEvalReport`]: anticipatory detection accuracy on imagined future frames at a given horizon.
    [Copy, Default]
    OmniForecastAxis {
        pub horizon: u32 => "1-based future rollout horizon.",
        pub map50: f64 => "Forecast detection mAP@0.50 against ground-truth future boxes.",
        pub map50_95: f64 => "Forecast detection mAP@0.50:0.95 against ground-truth future boxes.",
        pub recall: f64 => "Forecast detection recall.",
    }
    /// Axis 4 of [`OmniEvalReport`]: generative world-model fidelity, action controllability, entity tracking, and auxiliary heads.
    [Copy, Default]
    OmniWorldAxis {
        #[serde(default, serialize_with = "serialize_finite_opt_f64", deserialize_with = "deserialize_finite_opt_f64")]
        pub psnr_1: Option<f64> => "1-step predicted frame PSNR (dB), or `null` when non-finite / unavailable.",
        #[serde(default, serialize_with = "serialize_finite_opt_f64", deserialize_with = "deserialize_finite_opt_f64")]
        pub psnr_mean: Option<f64> => "Mean PSNR (dB) across the evaluated rollout horizon, or `null` when non-finite / unavailable.",
        pub ssim_1: f64 => "1-step predicted frame SSIM.",
        pub ssim_mean: f64 => "Mean SSIM across the evaluated rollout horizon.",
        #[serde(default, serialize_with = "serialize_finite_opt_f64", deserialize_with = "deserialize_finite_opt_f64")]
        pub copy_last_delta_psnr: Option<f64> => "PSNR gain (dB) over copying the last context frame, or `null` when undefined / non-finite.",
        #[serde(default)] pub acs_accuracy: Option<f64> =>
            "Pixel-level action-conditioning sensitivity accuracy, when evaluated.",
        pub acs_divergence: f64 => "Action-conditioning sensitivity divergence (mean L1 pixel diff).",
        #[serde(default)] pub object_acs_accuracy: Option<f64> =>
            "Object-level action-conditioning sensitivity accuracy, when evaluated.",
        #[serde(default)] pub entity_centroid_err: Option<f64> =>
            "Mean normalized centroid error of tracked entities across rollouts, when available.",
        #[serde(default)] pub entity_f1: Option<f64> =>
            "Entity detection F1 across rolled-out frames, when available.",
        #[serde(default)] pub reward_mae: Option<f64> =>
            "Mean absolute error of reward predictions, or `null` when unavailable.",
        #[serde(default)] pub done_f1: Option<f64> =>
            "F1 score of terminal (`done`) predictions, or `null` when unavailable.",
    }
    /// Axis 5 of [`OmniEvalReport`]: detection, rollout, and MPC planning throughput and latency.
    [Copy, Default]
    OmniSpeedAxis {
        pub detect_ms: f64 => "Mean single-frame detection latency in milliseconds.",
        pub rollout_step_ms: f64 => "Mean autoregressive world rollout step latency in milliseconds.",
        pub rollout_fps: f64 => "Achieved rollout frame rate (`1000.0 / rollout_step_ms`).",
        #[serde(default)] pub plan_hz: Option<f64> =>
            "Achieved closed-loop MPC planning frequency in Hz, when planning was benchmarked.",
    }
    /// 6-axis unified Vision-World evaluation report: clean detection, stress recovery, anticipatory forecast,
    /// world fidelity, runtime speed, and closed-loop MPC episode return.
    OmniEvalReport {
        pub entry_name: String => "Evaluated model or benchmark entry name.",
        pub env_name: String => "Environment or dataset name.",
        pub engine_version: u32 => "Evaluation engine version used to compute these metrics.",
        pub fingerprint: String => "Deterministic fingerprint identifying the evaluation inputs and configuration.",
        pub detection: OmniDetectionAxis => "Axis 1: clean detection accuracy.",
        #[serde(default)] pub stress_detection: Vec<OmniStressDetectionAxis> =>
            "Axis 2: detection accuracy and temporal recovery under stress conditions.",
        #[serde(default)] pub forecast: Vec<OmniForecastAxis> =>
            "Axis 3: anticipatory detection accuracy across future horizons.",
        pub world: OmniWorldAxis => "Axis 4: generative world-model fidelity and controllability.",
        pub speed: OmniSpeedAxis => "Axis 5: detection, rollout, and planning latency/throughput.",
        #[serde(default)] pub mpc_episode_return: Option<f64> =>
            "Axis 6: mean closed-loop MPC episode return, or `null` when planning was not run.",
    }
}

impl Default for OmniTrainConfig {
    fn default() -> Self {
        Self {
            dataset: String::new(),
            mode: OmniTrainMode::Joint,
            scale: OmniScale::N,
            epochs: 50,
            batch_size: 16,
            lr0: 3e-4,
            amp: false,
            use_ema: true,
            bptt_steps: 1,
            self_forcing_prob: 0.2,
            self_forcing_steps: 1,
            self_forcing_ramp_epochs: 0,
            context_noise_std: 0.0,
            shortcut_consistency_weight: 0.0,
            det_loss_weight: 1.0,
            obj_flow_weight: 1.0,
            future_det_weight: 0.5,
            temporal_corrupt_prob: 0.15,
            seed: 0,
        }
    }
}

/// Object-aware MPC planning objective evaluated over imagined future detections and neural rewards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OmniPlanObjective {
    /// Weight the world model's predicted scalar neural reward head.
    NeuralReward {
        /// Weight applied to predicted scalar rewards.
        #[serde(default = "crate::default_one_f32")]
        weight: f32,
    },
    /// Encourage an actor object class to move closer to a target object class.
    Approach {
        /// Class name of the controlled actor object.
        actor_class: String,
        /// Class name of the target object to approach.
        target_class: String,
        /// Positive weight on distance reduction.
        #[serde(default = "crate::default_one_f32")]
        weight: f32,
    },
    /// Penalize an actor object class coming within `min_dist_norm` of a hazard object class.
    Avoid {
        /// Class name of the controlled actor object.
        actor_class: String,
        /// Class name of the hazard object to avoid.
        hazard_class: String,
        /// Normalized minimum safe distance in `[0, 1]` frame coordinates.
        min_dist_norm: f32,
        /// Penalty applied when the actor enters the hazard margin.
        penalty: f32,
    },
    /// Encourage an actor object class to align with a target object class along `"x"` or `"y"`.
    AlignAxis {
        /// Class name of the controlled actor object.
        actor_class: String,
        /// Class name of the target object to align with.
        target_class: String,
        /// Image axis to align along (`"x"` or `"y"`).
        axis: OmniAxis,
        /// Weight on axis alignment error reduction.
        #[serde(default = "crate::default_one_f32")]
        weight: f32,
    },
    /// Reward keeping at least one instance of `class_name` visible across the imagined rollout.
    KeepVisible {
        /// Class name that should remain detected.
        class_name: String,
        /// Reward bonus per step where the class is detected.
        bonus: f32,
    },
}

#[cfg(test)]
mod tests {
    use serde::{Serialize, de::DeserializeOwned};
    use serde_json::json;

    use super::*;

    fn round_trip<T>(value: &T) -> T
    where
        T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let text = serde_json::to_string(value).unwrap();
        let back: T = serde_json::from_str(&text).unwrap();
        assert_eq!(&back, value, "round-trip mismatch for {text}");
        back
    }

    fn sample_box(class: u32, name: &str, score: f32) -> ScoredBox {
        ScoredBox { class, name: name.into(), score, x1: 10.0, y1: 12.0, x2: 34.0, y2: 40.0 }
    }

    #[test]
    fn scales_and_train_modes_wire_names() {
        assert_eq!(OmniScale::ALL, [OmniScale::Tiny, OmniScale::N, OmniScale::S, OmniScale::M]);
        assert_eq!(OmniScale::default(), OmniScale::N);
        for (scale, wire) in
            [(OmniScale::Tiny, "tiny"), (OmniScale::N, "n"), (OmniScale::S, "s"), (OmniScale::M, "m")]
        {
            assert_eq!(scale.as_str(), wire);
            assert_eq!(OmniScale::parse(wire), Some(scale));
            assert_eq!(serde_json::to_value(scale).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<OmniScale>(json!(wire)).unwrap(), scale);
        }
        assert_eq!(OmniScale::parse("xl"), None);
        assert_eq!(serde_json::from_value::<OmniScale>(json!("xl")).unwrap(), OmniScale::Unknown);
        assert_eq!(OmniScale::Unknown.as_str(), "unknown");

        assert_eq!(
            OmniTrainMode::ALL,
            [OmniTrainMode::Joint, OmniTrainMode::VisionOnly, OmniTrainMode::WorldSelfSupervised]
        );
        assert_eq!(OmniTrainMode::default(), OmniTrainMode::Joint);
        for (mode, wire) in [
            (OmniTrainMode::Joint, "joint"),
            (OmniTrainMode::VisionOnly, "vision_only"),
            (OmniTrainMode::WorldSelfSupervised, "world_self_supervised"),
        ] {
            assert_eq!(mode.as_str(), wire);
            assert_eq!(OmniTrainMode::parse(wire), Some(mode));
            assert_eq!(serde_json::to_value(mode).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<OmniTrainMode>(json!(wire)).unwrap(), mode);
        }
        assert_eq!(OmniTrainMode::parse("invalid"), None);
        assert_eq!(
            serde_json::from_value::<OmniTrainMode>(json!("future_mode")).unwrap(),
            OmniTrainMode::Unknown
        );
        assert_eq!(OmniTrainMode::Unknown.as_str(), "unknown");

        assert_eq!(OmniAxis::ALL, [OmniAxis::X, OmniAxis::Y]);
        for (axis, wire) in [(OmniAxis::X, "x"), (OmniAxis::Y, "y")] {
            assert_eq!(axis.as_str(), wire);
            assert_eq!(OmniAxis::parse(wire), Some(axis));
            assert_eq!(serde_json::to_value(axis).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<OmniAxis>(json!(wire)).unwrap(), axis);
        }
        assert_eq!(OmniAxis::parse("z"), None);
        assert!(serde_json::from_value::<OmniAxis>(json!("z")).is_err());
        assert!(serde_json::from_value::<OmniAxis>(json!("X")).is_err());
    }

    #[test]
    fn model_summary_and_train_config_round_trip_and_defaults() {
        let summary = OmniModelSummary {
            arch: "folo-omni-s".into(),
            scale: OmniScale::S,
            image_size: [128, 128],
            num_classes: 3,
            class_names: vec!["paddle".into(), "ball".into(), "brick".into()],
            context_len: 4,
            memory_channels: 16,
            has_reward_done: true,
            has_iou_head: true,
            has_o2o: true,
            latent_space: false,
            object_prior_enabled: true,
            predictive_fusion_enabled: true,
            params: 6_420_000,
        };
        round_trip(&summary);

        // Minimal OmniModelSummary omitting #[serde(default)] fields.
        let min_summary: OmniModelSummary = serde_json::from_value(json!({
            "arch": "folo-omni-tiny",
            "scale": "tiny",
            "image_size": [64, 64],
            "num_classes": 4,
            "context_len": 4,
            "memory_channels": 0,
            "params": 123456
        }))
        .unwrap();
        assert!(min_summary.class_names.is_empty());
        assert!(!min_summary.has_reward_done);
        assert!(!min_summary.object_prior_enabled);
        assert!(!min_summary.predictive_fusion_enabled);

        let from_empty: OmniTrainConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, OmniTrainConfig::default());
        assert_eq!(from_empty.mode, OmniTrainMode::Joint);
        assert_eq!(from_empty.scale, OmniScale::N);
        assert_eq!(from_empty.epochs, 50);
        assert_eq!(from_empty.batch_size, 16);
        assert!(from_empty.use_ema);
        assert_eq!(from_empty.bptt_steps, 1);
        assert_eq!(from_empty.self_forcing_steps, 1);
        round_trip(&from_empty);

        // Partial OmniTrainConfig inherits defaults for omitted fields.
        let partial: OmniTrainConfig =
            serde_json::from_value(json!({"dataset": "/data/arena", "epochs": 10})).unwrap();
        assert_eq!(partial.dataset, "/data/arena");
        assert_eq!(partial.epochs, 10);
        assert_eq!(partial.batch_size, 16);
        assert!(partial.use_ema);
        assert_eq!(partial.bptt_steps, 1);
        assert_eq!(partial.det_loss_weight, 1.0);

        let custom: OmniTrainConfig = serde_json::from_value(json!({
            "dataset": "/data/arena",
            "mode": "world_self_supervised",
            "scale": "tiny",
            "epochs": 20,
            "batch_size": 8,
            "lr0": 1e-4,
            "amp": true,
            "use_ema": false,
            "bptt_steps": 4,
            "self_forcing_prob": 0.35,
            "self_forcing_steps": 2,
            "self_forcing_ramp_epochs": 5,
            "context_noise_std": 0.05,
            "shortcut_consistency_weight": 0.25,
            "det_loss_weight": 0.0,
            "obj_flow_weight": 1.5,
            "future_det_weight": 0.25,
            "temporal_corrupt_prob": 0.2,
            "seed": 42
        }))
        .unwrap();
        assert_eq!(custom.dataset, "/data/arena");
        assert_eq!(custom.mode, OmniTrainMode::WorldSelfSupervised);
        assert_eq!(custom.scale, OmniScale::Tiny);
        assert_eq!(custom.bptt_steps, 4);
        assert_eq!(custom.self_forcing_steps, 2);
        assert_eq!(custom.self_forcing_ramp_epochs, 5);
        assert_eq!(custom.seed, 42);
        round_trip(&custom);
    }

    #[test]
    fn inference_and_forecast_reports_round_trip() {
        let step = OmniStepReport {
            step: 7,
            action_desc: "move_up".into(),
            detections: vec![sample_box(0, "paddle", 0.96), sample_box(1, "ball", 0.89)],
            anticipated_detections: vec![sample_box(1, "ball", 0.84)],
            reward: Some(0.5),
            done_prob: Some(0.02),
            done: Some(false),
            step_ms: 6.4,
        };
        round_trip(&step);

        let forecast = OmniForecastStep {
            horizon: 4,
            detections: vec![sample_box(1, "ball", 0.78)],
            reward: Some(1.0),
            done_prob: Some(0.15),
        };
        round_trip(&forecast);

        // Minimal payloads with omitted optional fields and > u32::MAX step decode cleanly.
        let minimal_step: OmniStepReport =
            serde_json::from_value(json!({"step": 4_294_967_296_u64, "step_ms": 5.0})).unwrap();
        assert_eq!(minimal_step.step, 4_294_967_296_u64);
        assert!(minimal_step.detections.is_empty());
        assert!(minimal_step.anticipated_detections.is_empty());
        assert_eq!((minimal_step.reward, minimal_step.done_prob, minimal_step.done), (None, None, None));

        let minimal_forecast: OmniForecastStep = serde_json::from_value(json!({"horizon": 1})).unwrap();
        assert!(minimal_forecast.detections.is_empty());
        assert_eq!((minimal_forecast.reward, minimal_forecast.done_prob), (None, None));
    }

    #[test]
    fn plan_objectives_tagged_serde_round_trip() {
        let objectives = vec![
            (OmniPlanObjective::NeuralReward { weight: 1.5 }, "neural_reward"),
            (
                OmniPlanObjective::Approach {
                    actor_class: "agent".into(),
                    target_class: "goal".into(),
                    weight: 2.0,
                },
                "approach",
            ),
            (
                OmniPlanObjective::Avoid {
                    actor_class: "agent".into(),
                    hazard_class: "lava".into(),
                    min_dist_norm: 0.2,
                    penalty: 5.0,
                },
                "avoid",
            ),
            (
                OmniPlanObjective::AlignAxis {
                    actor_class: "paddle".into(),
                    target_class: "ball".into(),
                    axis: OmniAxis::Y,
                    weight: 1.25,
                },
                "align_axis",
            ),
            (OmniPlanObjective::KeepVisible { class_name: "ball".into(), bonus: 0.5 }, "keep_visible"),
        ];

        for (obj, expected_kind) in &objectives {
            let v = serde_json::to_value(obj).unwrap();
            assert_eq!(v["kind"], json!(expected_kind));
            round_trip(obj);
        }

        // Default weights when omitted.
        let nr: OmniPlanObjective = serde_json::from_value(json!({"kind": "neural_reward"})).unwrap();
        assert_eq!(nr, OmniPlanObjective::NeuralReward { weight: 1.0 });

        let approach: OmniPlanObjective = serde_json::from_value(json!({
            "kind": "approach",
            "actor_class": "player",
            "target_class": "star"
        }))
        .unwrap();
        assert_eq!(
            approach,
            OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "star".into(),
                weight: 1.0,
            }
        );

        let align: OmniPlanObjective = serde_json::from_value(json!({
            "kind": "align_axis",
            "actor_class": "paddle",
            "target_class": "ball",
            "axis": "x"
        }))
        .unwrap();
        assert_eq!(
            align,
            OmniPlanObjective::AlignAxis {
                actor_class: "paddle".into(),
                target_class: "ball".into(),
                axis: OmniAxis::X,
                weight: 1.0,
            }
        );

        // Invalid axis fails deserialization.
        assert!(
            serde_json::from_value::<OmniPlanObjective>(json!({
                "kind": "align_axis",
                "actor_class": "paddle",
                "target_class": "ball",
                "axis": "z"
            }))
            .is_err()
        );
    }

    #[test]
    fn eval_report_six_axes_round_trip() {
        let report = OmniEvalReport {
            entry_name: "folo-omni-n".into(),
            env_name: "pong".into(),
            engine_version: 1,
            fingerprint: "omni-v1-a1b2c3d4".into(),
            detection: OmniDetectionAxis {
                map50: 0.94,
                map50_95: 0.72,
                precision: 0.91,
                recall: 0.93,
                f1: 0.92,
                num_frames: 256,
            },
            stress_detection: vec![OmniStressDetectionAxis {
                condition: "blackout".into(),
                severity: 3,
                stateless_map50: Some(0.12),
                temporal_map50: 0.81,
                temporal_map50_95: 0.56,
                recall: 0.84,
                recovery_delta_map50: Some(0.69),
            }],
            forecast: vec![
                OmniForecastAxis { horizon: 1, map50: 0.89, map50_95: 0.65, recall: 0.88 },
                OmniForecastAxis { horizon: 4, map50: 0.76, map50_95: 0.51, recall: 0.79 },
            ],
            world: OmniWorldAxis {
                psnr_1: Some(31.4),
                psnr_mean: Some(27.8),
                ssim_1: 0.95,
                ssim_mean: 0.89,
                copy_last_delta_psnr: Some(4.3),
                acs_accuracy: Some(0.97),
                acs_divergence: 0.085,
                object_acs_accuracy: Some(0.96),
                entity_centroid_err: Some(0.018),
                entity_f1: Some(0.94),
                reward_mae: Some(0.03),
                done_f1: Some(0.91),
            },
            speed: OmniSpeedAxis {
                detect_ms: 2.1,
                rollout_step_ms: 5.8,
                rollout_fps: 172.4,
                plan_hz: Some(28.5),
            },
            mpc_episode_return: Some(14.5),
        };
        round_trip(&report);

        // Zero-MSE (+inf PSNR) and static-clip (NaN delta PSNR) normalize cleanly to null/None.
        let mut non_finite = report.world;
        non_finite.psnr_1 = Some(f64::INFINITY);
        non_finite.psnr_mean = Some(f64::NEG_INFINITY);
        non_finite.copy_last_delta_psnr = Some(f64::NAN);
        let serialized = serde_json::to_string(&non_finite).unwrap();
        let decoded: OmniWorldAxis = serde_json::from_str(&serialized).unwrap();
        assert_eq!(decoded.psnr_1, None);
        assert_eq!(decoded.psnr_mean, None);
        assert_eq!(decoded.copy_last_delta_psnr, None);

        // Minimal OmniEvalReport omitting optional/defaulted fields decodes cleanly.
        let minimal: OmniEvalReport = serde_json::from_value(json!({
            "entry_name": "test",
            "env_name": "arena",
            "engine_version": 1,
            "fingerprint": "abc",
            "detection": {"map50": 0.5, "map50_95": 0.3, "precision": 0.5, "recall": 0.5, "f1": 0.5, "num_frames": 4_294_967_296_u64},
            "world": {"ssim_1": 0.9, "ssim_mean": 0.8, "acs_divergence": 0.01},
            "speed": {"detect_ms": 1.0, "rollout_step_ms": 2.0, "rollout_fps": 500.0}
        }))
        .unwrap();
        assert_eq!(minimal.detection.num_frames, 4_294_967_296_u64);
        assert!(minimal.stress_detection.is_empty());
        assert!(minimal.forecast.is_empty());
        assert_eq!(minimal.world.psnr_1, None);
        assert_eq!(minimal.mpc_episode_return, None);
    }

    #[cfg(feature = "schema")]
    #[test]
    fn omni_schemas_generate() {
        let scale_schema = serde_json::to_value(schemars::schema_for!(OmniScale)).unwrap().to_string();
        for wire in ["\"tiny\"", "\"n\"", "\"s\"", "\"m\""] {
            assert!(scale_schema.contains(wire), "OmniScale schema missing {wire}: {scale_schema}");
        }
        assert!(!scale_schema.contains("\"unknown\""), "OmniScale schema leaked unknown: {scale_schema}");

        let mode_schema = serde_json::to_value(schemars::schema_for!(OmniTrainMode)).unwrap().to_string();
        for wire in ["\"joint\"", "\"vision_only\"", "\"world_self_supervised\""] {
            assert!(mode_schema.contains(wire), "OmniTrainMode schema missing {wire}: {mode_schema}");
        }
        assert!(!mode_schema.contains("\"unknown\""), "OmniTrainMode schema leaked unknown: {mode_schema}");

        let axis_schema = serde_json::to_value(schemars::schema_for!(OmniAxis)).unwrap().to_string();
        assert!(axis_schema.contains("\"x\"") && axis_schema.contains("\"y\""), "{axis_schema}");

        let obj_schema = serde_json::to_value(schemars::schema_for!(OmniPlanObjective)).unwrap().to_string();
        for wire in ["\"neural_reward\"", "\"approach\"", "\"avoid\"", "\"align_axis\"", "\"keep_visible\""] {
            assert!(obj_schema.contains(wire), "OmniPlanObjective schema missing {wire}: {obj_schema}");
        }

        let _ = [
            serde_json::to_value(schemars::schema_for!(OmniScale)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniTrainMode)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniModelSummary)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniTrainConfig)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniStepReport)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniForecastStep)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniPlanObjective)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniDetectionAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniStressDetectionAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniForecastAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniWorldAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniSpeedAxis)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniEvalReport)).unwrap(),
        ];
    }
}
