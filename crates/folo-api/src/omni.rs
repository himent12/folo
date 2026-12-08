//! Unified Vision-World (`FoloOmniModel`) wire types: scales, training configuration,
//! step and forecast inference reports, object-aware MPC planning objectives, and the
//! 6-axis unified evaluation report.

use serde::{Deserialize, Serialize};

use crate::ScoredBox;

api_enums! {
    /// Unified Vision-World (`FoloOmniModel`) architecture scale.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    OmniScale {
        Tiny => "Tiny unified model for fast tests and lightweight prototyping.",
        #[default] N => "Nano unified model.",
        S => "Small unified model.",
        M => "Medium unified model.",
    }
    /// Training objective mode for a unified Vision-World model.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    OmniTrainMode {
        #[default] Joint => "Train detection and world-model objectives jointly.",
        VisionOnly => "Train only the vision detection pathway.",
        WorldSelfSupervised => "Train only the self-supervised world-model pathway.",
    }
}

enum_str!(OmniScale [ALL, parse] {
    Tiny => "tiny",
    N => "n",
    S => "s",
    M => "m",
});

enum_str!(OmniTrainMode [ALL, parse] {
    Joint => "joint",
    VisionOnly => "vision_only",
    WorldSelfSupervised => "world_self_supervised",
});

api_structs! {
    /// Structural summary and capability flags of a unified Vision-World (`FoloOmniModel`) model.
    OmniModelSummary {
        pub arch: String => "Architecture identifier, e.g. `folo-omni-n`.",
        pub scale: OmniScale => "Model scale (`tiny`, `n`, `s`, `m`).",
        pub image_size: [u32; 2] => "Input and output frame resolution `[width, height]` in pixels.",
        pub num_classes: usize => "Number of object detection classes.",
        #[serde(default)] pub class_names: Vec<String> => "Class names in class index order.",
        pub context_len: usize => "Number of past context frames conditioned on per transition.",
        pub memory_channels: usize => "Recurrent spatial memory channels (`0` disables recurrent memory).",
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
        pub batch_size: usize => "Minibatch size.",
        pub lr0: f64 => "Initial peak learning rate.",
        pub amp: bool => "Enable automatic mixed-precision training (f16).",
        pub use_ema: bool => "Maintain an EMA shadow copy of model weights for evaluation and export.",
        pub bptt_steps: usize => "Truncated BPTT rollout steps per training batch (`>= 1`).",
        pub self_forcing_prob: f32 => "Self-Forcing context substitution probability in `[0, 1]`.",
        pub self_forcing_steps: usize => "Chained single-step Self-Forcing rollout steps (`>= 1`).",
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
        pub step: usize => "0-based step index within the episode or rollout.",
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
        pub horizon: usize => "1-based rollout horizon offset from the current frame.",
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
        pub num_frames: usize => "Number of evaluated frames.",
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
        pub horizon: usize => "1-based future rollout horizon.",
        pub map50: f64 => "Forecast detection mAP@0.50 against ground-truth future boxes.",
        pub map50_95: f64 => "Forecast detection mAP@0.50:0.95 against ground-truth future boxes.",
        pub recall: f64 => "Forecast detection recall.",
    }
    /// Axis 4 of [`OmniEvalReport`]: generative world-model fidelity, action controllability, entity tracking, and auxiliary heads.
    [Copy, Default]
    OmniWorldAxis {
        pub psnr_1: f64 => "1-step predicted frame PSNR (dB).",
        pub psnr_mean: f64 => "Mean PSNR (dB) across the evaluated rollout horizon.",
        pub ssim_1: f64 => "1-step predicted frame SSIM.",
        pub ssim_mean: f64 => "Mean SSIM across the evaluated rollout horizon.",
        pub copy_last_delta_psnr: f64 => "PSNR gain (dB) over copying the last context frame.",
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
        axis: String,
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
        assert!(serde_json::from_value::<OmniScale>(json!("xl")).is_err());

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

        // Minimal payloads with omitted optional fields decode cleanly.
        let minimal_step: OmniStepReport =
            serde_json::from_value(json!({"step": 0, "step_ms": 5.0})).unwrap();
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
                    axis: "y".into(),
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
                axis: "x".into(),
                weight: 1.0,
            }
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
                psnr_1: 31.4,
                psnr_mean: 27.8,
                ssim_1: 0.95,
                ssim_mean: 0.89,
                copy_last_delta_psnr: 4.3,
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
    }

    #[cfg(feature = "schema")]
    #[test]
    fn omni_schemas_generate() {
        let scale_schema = serde_json::to_value(schemars::schema_for!(OmniScale)).unwrap().to_string();
        for wire in ["\"tiny\"", "\"n\"", "\"s\"", "\"m\""] {
            assert!(scale_schema.contains(wire), "OmniScale schema missing {wire}: {scale_schema}");
        }

        let mode_schema = serde_json::to_value(schemars::schema_for!(OmniTrainMode)).unwrap().to_string();
        for wire in ["\"joint\"", "\"vision_only\"", "\"world_self_supervised\""] {
            assert!(mode_schema.contains(wire), "OmniTrainMode schema missing {wire}: {mode_schema}");
        }

        let obj_schema = serde_json::to_value(schemars::schema_for!(OmniPlanObjective)).unwrap().to_string();
        for wire in ["\"neural_reward\"", "\"approach\"", "\"avoid\"", "\"align_axis\"", "\"keep_visible\""] {
            assert!(obj_schema.contains(wire), "OmniPlanObjective schema missing {wire}: {obj_schema}");
        }

        let _ = [
            serde_json::to_value(schemars::schema_for!(OmniScale)).unwrap(),
            serde_json::to_value(schemars::schema_for!(OmniTrainMode)).unwrap(),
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
