//! Unified Vision-World (`FoloOmniModel`) wire types: scales, training configuration,
//! step and forecast inference reports, object-aware MPC planning objectives, and the
//! 6-axis unified evaluation report.

use serde::{Deserialize, Serialize};

use crate::ScoredBox;

mod finite_f64 {
    use serde::{Deserialize, Deserializer, Serializer, de, ser};
    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.is_finite() {
            s.serialize_f64(*v)
        } else {
            Err(ser::Error::custom(format!("expected finite f64, got {v}")))
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        let v = f64::deserialize(d)?;
        if v.is_finite() { Ok(v) } else { Err(de::Error::custom(format!("expected finite f64, got {v}"))) }
    }
}

mod finite_opt_f64 {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        match v.filter(|x| x.is_finite()) {
            Some(x) => s.serialize_f64(x),
            None => s.serialize_none(),
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.filter(|x| x.is_finite()))
    }
}

api_enums! {
    /// Unified Vision-World (`FoloOmniModel`) architecture scale.
    #[serde(rename_all = "snake_case")] [Default, Hash] OmniScale(ALL, parse) {
        Tiny = "tiny" => "Tiny unified model for fast tests and lightweight prototyping.",
        #[default] N = "n" => "Nano unified model.", S = "s" => "Small unified model.", M = "m" => "Medium unified model.",
        @other #[cfg_attr(feature = "schema", schemars(skip))] Unknown = "unknown" =>
            "A scale this build does not know (from a newer server or client): decodes instead of failing the record. Never sent; not in the schema.",
    }
    /// Training objective mode for a unified Vision-World model.
    #[serde(rename_all = "snake_case")] [Default, Hash] OmniTrainMode(ALL, parse) {
        #[default] Joint = "joint" => "Train detection and world-model objectives jointly.",
        VisionOnly = "vision_only" => "Train only the vision detection pathway.",
        WorldSelfSupervised = "world_self_supervised" => "Train only the self-supervised world-model pathway.",
        @other #[cfg_attr(feature = "schema", schemars(skip))] Unknown = "unknown" =>
            "A training mode this build does not know (from a newer server or client): decodes instead of failing the record. Never sent; not in the schema.",
    }
    /// Image coordinate axis for [`OmniPlanObjective::AlignAxis`].
    #[serde(rename_all = "lowercase")] [Hash] OmniAxis(ALL, parse) { X = "x" => "Horizontal (`x`) image axis.", Y = "y" => "Vertical (`y`) image axis." }
}

api_structs! {
    /// Structural summary and capability flags of a unified Vision-World (`FoloOmniModel`) model.
    OmniModelSummary {
        pub arch: String => "Architecture identifier, e.g. `folo-omni-n`.", pub scale: OmniScale => "Model scale (`tiny`, `n`, `s`, `m`).",
        pub image_size: [u32; 2] => "Input and output frame resolution `[width, height]` in pixels.",
        pub num_classes: u32 => "Number of object detection classes.", @def pub class_names: Vec<String> => "Class names in class index order.",
        pub context_len: u32 => "Number of past context frames conditioned on per transition.",
        pub memory_channels: u32 => "Recurrent spatial memory channels (`0` disables recurrent memory).",
        @def pub has_reward_done: bool => "True when auxiliary reward and terminal (`done`) prediction heads are enabled.",
        @def pub has_iou_head: bool => "True when the detection head predicts box IoU quality scores.",
        @def pub has_o2o: bool => "True when the NMS-free one-to-one detection head branch is enabled.",
        @def pub latent_space: bool => "True when world transitions operate in a spatial VAE latent space.",
        @def pub object_prior_enabled: bool => "True when detected object priors condition the world transition backbone.",
        @def pub predictive_fusion_enabled: bool => "True when world-model predictive features fuse into the detection head.",
        pub params: u64 => "Total parameter count.",
    }
    /// Joint Vision-World training configuration. Every field has a default so partial configs deserialize cleanly.
    #[serde(default)] OmniTrainConfig {
        pub dataset: String => "Dataset path or registered dataset id.",
        pub mode: OmniTrainMode => "Training mode (`joint`, `vision_only`, or `world_self_supervised`).",
        pub scale: OmniScale => "Model scale (`tiny`, `n`, `s`, `m`).", pub epochs: u32 => "Total training epochs.",
        pub batch_size: u32 => "Minibatch size.", pub lr0: f64 => "Initial peak learning rate.",
        pub amp: bool => "Enable automatic mixed-precision training (f16).",
        pub use_ema: bool => "Maintain an EMA shadow copy of model weights for evaluation and export.",
        pub bptt_steps: u32 => "Truncated BPTT rollout steps per training batch (`>= 1`).",
        pub self_forcing_prob: f32 => "Self-Forcing context substitution probability in `[0, 1]`.",
        pub self_forcing_steps: u32 => "Chained single-step Self-Forcing rollout steps (`>= 1`).",
        pub self_forcing_ramp_epochs: u32 => "Linear ramp duration in epochs for Self-Forcing probability (`0` disables ramping).",
        pub context_noise_std: f32 => "Diffusion Forcing independent per-context-frame Gaussian noise standard deviation (`0.0` disables).",
        pub shortcut_consistency_weight: f32 => "Shortcut self-consistency distillation loss weight (`0.0` disables).",
        pub det_loss_weight: f32 => "Weight applied to the current-frame object detection loss.",
        pub obj_flow_weight: f32 => "Object-focused weighting factor applied to flow-matching targets.",
        pub future_det_weight: f32 => "Weight applied to anticipated future-frame detection supervision.",
        pub temporal_corrupt_prob: f32 => "Probability in `[0, 1]` of applying temporal frame corruption during training to encourage predictive recovery.",
        pub seed: u64 => "Deterministic master RNG seed.",
    }
    /// Compact predictive uncertainty, surprise, and reliability-gating summary for one omni step or forecast horizon.
    [Copy, Default] OmniUncertaintySummary {
        pub surprise_l1: f32 => "Mean absolute prediction-vs-observation neck surprise across pyramid levels.",
        pub surprise_rel: f32 => "Mean relative surprise `mean_l(mean(|f_l - n_l|) / (mean(|n_l|) + eps))` across pyramid levels.",
        pub obs_energy_ratio: f32 => "Ratio of current observation energy to its running EMA baseline (drops under blackout/low-light).",
        pub reliability: f32 => "Scalar reliability score in `[0.0, 1.0]`.",
        pub abstained_prior: bool => "True when predictive prior fusion was abstained due to OOD mismatch or prior staleness.",
        pub ood_flagged: bool => "True when observation surprise exceeded the reliability threshold on a healthy-energy frame.",
        @opt pub flow_dispersion: Option<f32> => "Optional multi-sample flow latent dispersion across ensemble trajectories.",
        @opt pub future_feat_dispersion: Option<f32> => "Optional multi-sample FuturePyramid feature dispersion across ensemble trajectories.",
        @opt pub reward_std: Option<f32> => "Optional standard deviation of predicted scalar rewards across ensemble trajectories.",
        @opt pub done_entropy: Option<f32> => "Optional predictive Shannon entropy of terminal (`done`) probabilities in nats.",
        @opt pub done_bald_mi: Option<f32> => "Optional BALD mutual information of terminal (`done`) probabilities across ensemble trajectories in nats.",
    }
    /// One unified perception-and-world step report, including current and anticipated detections.
    OmniStepReport {
        pub step: u64 => "0-based step index within the episode or rollout.", @def pub action_desc: String => "Human-readable description of the applied action.",
        @def pub detections: Vec<ScoredBox> => "Current-frame object detections, highest score first.",
        @def pub anticipated_detections: Vec<ScoredBox> => "Anticipated next-frame object detections produced by the predictive pathway.",
        @def pub reward: Option<f32> => "Predicted scalar reward, or `null` when reward prediction is disabled.",
        @def pub done_prob: Option<f32> => "Predicted terminal (`done`) probability in `0..=1`, or `null` when unavailable.",
        @def pub done: Option<bool> => "Thresholded terminal (`done`) prediction, or `null` when unavailable.",
        pub step_ms: f64 => "Wall-clock latency for this unified step in milliseconds.",
        @opt pub uncertainty: Option<OmniUncertaintySummary> => "Optional predictive uncertainty, surprise, and reliability-gating telemetry.",
    }
    /// Predicted detections and auxiliary scalars at a single future rollout horizon.
    OmniForecastStep {
        pub horizon: u32 => "1-based rollout horizon offset from the current frame.",
        @def pub detections: Vec<ScoredBox> => "Predicted object detections at this horizon.",
        @def pub reward: Option<f32> => "Predicted scalar reward at this horizon, or `null` when unavailable.",
        @def pub done_prob: Option<f32> => "Predicted terminal (`done`) probability in `0..=1`, or `null` when unavailable.",
        @opt pub uncertainty: Option<OmniUncertaintySummary> => "Optional predictive uncertainty, horizon reliability, and ensemble dispersion telemetry.",
    }
    /// Axis 1 of [`OmniEvalReport`]: clean single-frame and temporal detection accuracy.
    [Copy, Default] OmniDetectionAxis {
        pub map50: f64 => "Mean Average Precision at IoU 0.50.", pub map50_95: f64 => "Mean Average Precision averaged across IoU 0.50:0.95.",
        pub precision: f64 => "Detection precision.", pub recall: f64 => "Detection recall.",
        pub f1: f64 => "Detection F1 score.", pub num_frames: u64 => "Number of evaluated frames.",
    }
    /// Axis 2 of [`OmniEvalReport`]: detection accuracy under a degraded stress condition, comparing stateless vs temporal recovery.
    OmniStressDetectionAxis {
        pub condition: String => "Stress condition name, e.g. `motion_blur`, `blackout`, or `occlusion`.", pub severity: u8 => "Stress severity tier (typically `1..=5`).",
        @def pub stateless_map50: Option<f64> => "Stateless (single-frame) mAP@0.50 under this condition, when a stateless baseline was measured.",
        pub temporal_map50: f64 => "Temporal (predictive-fusion) mAP@0.50 under this condition.",
        pub temporal_map50_95: f64 => "Temporal (predictive-fusion) mAP@0.50:0.95 under this condition.",
        pub recall: f64 => "Temporal detection recall under this condition.",
        @def pub recovery_delta_map50: Option<f64> => "mAP@0.50 recovery gain (`temporal_map50 - stateless_map50`), when `stateless_map50` is present.",
    }
    /// Axis 3 of [`OmniEvalReport`]: anticipatory detection accuracy on imagined future frames at a given horizon.
    [Copy, Default] OmniForecastAxis {
        pub horizon: u32 => "1-based future rollout horizon.", pub map50: f64 => "Forecast detection mAP@0.50 against ground-truth future boxes.",
        pub map50_95: f64 => "Forecast detection mAP@0.50:0.95 against ground-truth future boxes.", pub recall: f64 => "Forecast detection recall.",
    }
    /// Axis 4 of [`OmniEvalReport`]: generative world-model fidelity, action controllability, entity tracking, and auxiliary heads.
    [Copy, Default] OmniWorldAxis {
        @fin_opt pub psnr_1: Option<f64> => "1-step predicted frame PSNR (dB), or `null` when non-finite / unavailable.",
        @fin_opt pub psnr_mean: Option<f64> => "Mean PSNR (dB) across the evaluated rollout horizon, or `null` when non-finite / unavailable.",
        pub ssim_1: f64 => "1-step predicted frame SSIM.", pub ssim_mean: f64 => "Mean SSIM across the evaluated rollout horizon.",
        @fin_opt pub copy_last_delta_psnr: Option<f64> => "PSNR gain (dB) over copying the last context frame, or `null` when undefined / non-finite.",
        @def pub acs_accuracy: Option<f64> => "Pixel-level action-conditioning sensitivity accuracy, when evaluated.",
        pub acs_divergence: f64 => "Action-conditioning sensitivity divergence (mean L1 pixel diff).",
        @def pub object_acs_accuracy: Option<f64> => "Object-level action-conditioning sensitivity accuracy, when evaluated.",
        @def pub entity_centroid_err: Option<f64> => "Mean normalized centroid error of tracked entities across rollouts, when available.",
        @def pub entity_f1: Option<f64> => "Entity detection F1 across rolled-out frames, when available.",
        @def pub reward_mae: Option<f64> => "Mean absolute error of reward predictions, or `null` when unavailable.",
        @def pub done_f1: Option<f64> => "F1 score of terminal (`done`) predictions, or `null` when unavailable.",
    }
    /// Unprivileged action-free autonomous world-model fidelity, optional action forecast accuracy, and oracle-action vs autonomous forecast mAP gap (Axis 3b of [`OmniEvalReport`]).
    [Copy, Default] OmniAutonomousWorldAxis {
        @fin_opt pub psnr_1: Option<f64> => "1-step autonomous predicted frame PSNR (dB), or `null` when non-finite / unavailable.",
        @fin_opt pub psnr_mean: Option<f64> => "Mean autonomous PSNR (dB) across the evaluated rollout horizon, or `null` when non-finite / unavailable.",
        @def_fin pub ssim_1: f64 => "1-step autonomous predicted frame SSIM.", @def_fin pub ssim_mean: f64 => "Mean autonomous SSIM across the evaluated rollout horizon.",
        @fin_opt pub copy_last_delta_psnr: Option<f64> => "Autonomous PSNR gain (dB) over copying the last context frame, or `null` when undefined / non-finite.",
        @fin_opt pub entity_centroid_err: Option<f64> => "Mean normalized centroid error of tracked entities across autonomous rollouts, when available.",
        @fin_opt pub entity_f1: Option<f64> => "Entity detection F1 across autonomous rolled-out frames, when available.",
        @fin_opt pub action_forecast_accuracy: Option<f64> => "Exact-match accuracy of self-predicted discrete actions against ground-truth future actions, when available.",
        @fin_opt pub action_forecast_mae: Option<f64> => "Mean absolute error of self-predicted continuous actions against ground-truth future actions, when available.",
        @fin_opt pub oracle_gap_map50_h1: Option<f64> => "Oracle-action minus autonomous forecast mAP@0.50 at horizon +1, when horizon +1 is evaluated.",
        @fin_opt pub oracle_gap_map50_mean: Option<f64> => "Mean oracle-action minus autonomous forecast mAP@0.50 across active horizons, when evaluated.",
    }
    /// Axis 5 of [`OmniEvalReport`]: detection, rollout, and MPC planning throughput and latency.
    [Copy, Default] OmniSpeedAxis {
        pub detect_ms: f64 => "Mean single-frame detection latency in milliseconds.",
        pub rollout_step_ms: f64 => "Mean autoregressive world rollout step latency in milliseconds.",
        pub rollout_fps: f64 => "Achieved rollout frame rate (`1000.0 / rollout_step_ms`).",
        @def pub plan_hz: Option<f64> => "Achieved closed-loop MPC planning frequency in Hz, when planning was benchmarked.",
    }
    /// 6-axis unified Vision-World evaluation report: clean detection, stress recovery, anticipatory forecast, world fidelity, runtime speed, and closed-loop MPC episode return.
    OmniEvalReport {
        pub entry_name: String => "Evaluated model or benchmark entry name.", pub env_name: String => "Environment or dataset name.",
        pub engine_version: u32 => "Evaluation engine version used to compute these metrics.",
        pub fingerprint: String => "Deterministic fingerprint identifying the evaluation inputs and configuration.",
        pub detection: OmniDetectionAxis => "Axis 1: clean detection accuracy.",
        @def pub stress_detection: Vec<OmniStressDetectionAxis> => "Axis 2: detection accuracy and temporal recovery under stress conditions.",
        @def pub forecast: Vec<OmniForecastAxis> => "Axis 3: anticipatory detection accuracy across future horizons.",
        pub world: OmniWorldAxis => "Axis 4: generative world-model fidelity and controllability.",
        pub speed: OmniSpeedAxis => "Axis 5: detection, rollout, and planning latency/throughput.",
        @def pub mpc_episode_return: Option<f64> => "Axis 6: mean closed-loop MPC episode return, or `null` when planning was not run.",
        @vec pub autonomous_forecast: Vec<OmniForecastAxis> => "Axis 3b: unprivileged action-free anticipatory detection accuracy across future horizons (omitted when not evaluated).",
        @opt pub autonomous_world: Option<OmniAutonomousWorldAxis> => "Axis 3b: unprivileged action-free autonomous world fidelity, optional action forecast metrics, and oracle gap (omitted when not evaluated).",
        @vec pub passive_stress_detection: Vec<OmniStressDetectionAxis> => "Axis 2b: passive (action-free, `prev_action = None`) stress detection recovery (omitted when not evaluated).",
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
    use serde_json::json;

    use super::*;
    use crate::test_util::check_wire_enums;

    #[test]
    fn enums_defaults_objectives_and_non_finite_serde() {
        assert_eq!((OmniScale::default(), OmniTrainMode::default()), (OmniScale::N, OmniTrainMode::Joint));
        check_wire_enums! {
            OmniScale => [(Tiny, "tiny"), (N, "n"), (S, "s"), (M, "m")];
            OmniTrainMode => [(Joint, "joint"), (VisionOnly, "vision_only"), (WorldSelfSupervised, "world_self_supervised")];
            OmniAxis => [(X, "x"), (Y, "y")];
        }
        assert_eq!(
            (serde_json::from_value::<OmniScale>(json!("xl")).unwrap(), OmniScale::Unknown.as_str()),
            (OmniScale::Unknown, "unknown")
        );
        assert_eq!(serde_json::from_value::<OmniTrainMode>(json!("future")).unwrap(), OmniTrainMode::Unknown);
        assert!(OmniAxis::parse("z").is_none() && serde_json::from_value::<OmniAxis>(json!("X")).is_err());

        assert_eq!(serde_json::from_str::<OmniTrainConfig>("{}").unwrap(), OmniTrainConfig::default());
        let p: OmniTrainConfig = serde_json::from_value(json!({"dataset": "/d", "epochs": 10})).unwrap();
        assert_eq!((p.dataset.as_str(), p.epochs, p.batch_size, p.use_ema), ("/d", 10, 16, true));

        for (raw, kind, has_default_w) in [
            (json!({"kind": "neural_reward"}), "neural_reward", true),
            (json!({"kind": "approach", "actor_class": "p", "target_class": "s"}), "approach", true),
            (
                json!({"kind": "avoid", "actor_class": "a", "hazard_class": "l", "min_dist_norm": 0.2, "penalty": 5.0}),
                "avoid",
                false,
            ),
            (
                json!({"kind": "align_axis", "actor_class": "p", "target_class": "b", "axis": "x"}),
                "align_axis",
                true,
            ),
            (json!({"kind": "keep_visible", "class_name": "b", "bonus": 0.5}), "keep_visible", false),
        ] {
            let v = serde_json::to_value(serde_json::from_value::<OmniPlanObjective>(raw).unwrap()).unwrap();
            assert_eq!(v["kind"], json!(kind));
            if has_default_w {
                assert_eq!(v["weight"], json!(1.0));
            }
        }
        assert!(
            serde_json::from_value::<OmniPlanObjective>(
                json!({"kind": "align_axis", "actor_class": "p", "target_class": "b", "axis": "z"})
            )
            .is_err()
        );

        let nf = OmniWorldAxis {
            psnr_1: Some(f64::INFINITY),
            psnr_mean: Some(f64::NEG_INFINITY),
            copy_last_delta_psnr: Some(f64::NAN),
            ..Default::default()
        };
        let back: OmniWorldAxis = serde_json::from_str(&serde_json::to_string(&nf).unwrap()).unwrap();
        assert_eq!((back.psnr_1, back.psnr_mean, back.copy_last_delta_psnr), (None, None, None));

        let aw_nf = OmniAutonomousWorldAxis {
            psnr_1: Some(f64::INFINITY),
            psnr_mean: Some(f64::NEG_INFINITY),
            copy_last_delta_psnr: Some(f64::NAN),
            entity_centroid_err: Some(f64::INFINITY),
            entity_f1: Some(f64::NAN),
            action_forecast_accuracy: Some(f64::INFINITY),
            action_forecast_mae: Some(f64::NEG_INFINITY),
            oracle_gap_map50_h1: Some(f64::NAN),
            oracle_gap_map50_mean: Some(f64::INFINITY),
            ..Default::default()
        };
        assert_eq!(
            serde_json::from_str::<OmniAutonomousWorldAxis>(&serde_json::to_string(&aw_nf).unwrap()).unwrap(),
            OmniAutonomousWorldAxis::default()
        );
        for bad in [
            OmniAutonomousWorldAxis { ssim_1: f64::NAN, ..Default::default() },
            OmniAutonomousWorldAxis { ssim_1: f64::INFINITY, ..Default::default() },
            OmniAutonomousWorldAxis { ssim_mean: f64::NAN, ..Default::default() },
            OmniAutonomousWorldAxis { ssim_mean: f64::NEG_INFINITY, ..Default::default() },
        ] {
            assert!(serde_json::to_string(&bad).is_err(), "non-finite ssim must fail serialization");
        }

        let rep_min: OmniEvalReport = serde_json::from_value(json!({
            "entry_name": "e", "env_name": "arena", "engine_version": 1, "fingerprint": "0".repeat(32),
            "detection": OmniDetectionAxis::default(), "world": OmniWorldAxis::default(), "speed": OmniSpeedAxis::default()
        })).unwrap();
        let rep_v = serde_json::to_value(&rep_min).unwrap();
        let obj = rep_v.as_object().unwrap();
        for k in ["autonomous_forecast", "autonomous_world", "passive_stress_detection"] {
            assert!(!obj.contains_key(k));
        }
        assert_eq!(serde_json::from_value::<OmniEvalReport>(rep_v).unwrap(), rep_min);
    }

    #[cfg(feature = "schema")]
    #[test]
    fn omni_schemas_generate() {
        use crate::test_util::{check_schemas, schema_json as s};
        assert!(s::<OmniScale>().contains("\"tiny\"") && !s::<OmniScale>().contains("\"unknown\""));
        assert!(s::<OmniTrainMode>().contains("\"joint\"") && !s::<OmniTrainMode>().contains("\"unknown\""));
        assert!(s::<OmniAxis>().contains("\"x\"") && s::<OmniPlanObjective>().contains("\"align_axis\""));
        assert!(s::<OmniAutonomousWorldAxis>().contains("\"oracle_gap_map50_h1\""));
        let report = s::<OmniEvalReport>();
        assert!(
            report.contains("\"autonomous_forecast\"")
                && report.contains("\"autonomous_world\"")
                && report.contains("\"passive_stress_detection\"")
        );
        check_schemas!(
            OmniModelSummary,
            OmniTrainConfig,
            OmniUncertaintySummary,
            OmniStepReport,
            OmniForecastStep
        );
    }
}
