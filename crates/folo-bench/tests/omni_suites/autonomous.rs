//! Tests for unprivileged action-free autonomous causal forecasting (`Axis 3b`) and passive stress
//! detection (`Axis 2b`) in `folo_bench::omni`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::common::{WrapOmni, assert_close_f64, assert_omni_entry_err, assert_thread_deterministic};
use folo_api::OmniEvalReport;
use folo_bench::omni::{
    CopyLastOmniEntry, OmniBenchConfig, OmniEntry, OmniOracleEntry, StatelessOracleVisionEntry,
    evaluate_omni_entry,
};
use folo_data::world::{Action, DoneFlag};

fn base_cfg(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [32, 32],
        episodes: 2,
        context_len: 3,
        horizon: 4,
        forecast_horizons: vec![1, 2, 4],
        stress_conditions: vec![("occlusion".into(), 3), ("noise".into(), 2)],
        counterfactual_pairs: 2,
        seed: 13,
        eval_autonomous_forecast: true,
        eval_passive_stress: true,
        ..OmniBenchConfig::default()
    }
}

#[derive(Default)]
struct ActionEntryState {
    auto_step: usize,
    saw_passive_reset: bool,
    saw_actioned_reset: bool,
    saw_passive_observe: bool,
    passive_seeds: Vec<u64>,
    privileged_seeds: Vec<u64>,
}

fn action_predicting_entry(
    predicted_action: Option<Action>,
    drop_after_step: Option<usize>,
    drop_action_after_step: Option<usize>,
) -> (WrapOmni, Rc<RefCell<ActionEntryState>>) {
    let st = Rc::new(RefCell::new(ActionEntryState::default()));
    let (s_rst, s_obs, s_auto) = (st.clone(), st.clone(), st.clone());
    let entry = WrapOmni::new(CopyLastOmniEntry::named("action-predicting"))
        .on_reset(move |inner, ctx| {
            let mut s = s_rst.borrow_mut();
            if ctx.context_actions.is_empty() {
                assert!(
                    ctx.prefix_actions.is_empty(),
                    "passive reset must also clear prefix_actions, got {:?}",
                    ctx.prefix_actions
                );
                s.saw_passive_reset = true;
                s.passive_seeds.push(ctx.episode_seed);
            } else {
                s.saw_actioned_reset = true;
                s.privileged_seeds.push(ctx.episode_seed);
            }
            inner.reset(ctx)
        })
        .on_observe(move |inner, frame, prev| {
            if prev.is_none() {
                s_obs.borrow_mut().saw_passive_observe = true;
            }
            inner.step_observe(frame, prev)
        })
        .on_auto_rollout(move |inner| {
            let mut s = s_auto.borrow_mut();
            if drop_after_step.is_some_and(|n| s.auto_step >= n) {
                return Ok(None);
            }
            let mut out = inner.step_rollout_autonomous()?.expect("copy-last autonomous step");
            let emit_act = !drop_action_after_step.is_some_and(|n| s.auto_step >= n);
            out.predicted_action = emit_act.then(|| predicted_action.clone()).flatten();
            out.done = Some(DoneFlag::Running);
            s.auto_step += 1;
            Ok(Some(out))
        });
    (entry, st)
}

#[test]
fn copy_last_autonomous_forecast_and_passive_stress() {
    let cfg = base_cfg("arena");
    let report = evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap();

    assert_eq!(report.autonomous_forecast.iter().map(|f| f.horizon).collect::<Vec<_>>(), [1, 2, 4]);
    assert!(report.autonomous_forecast.iter().all(|f| (f.map50, f.map50_95, f.recall) == (0.0, 0.0, 0.0)));

    let aw = report.autonomous_world.expect("copy-last must populate autonomous_world");
    assert!(aw.psnr_1.is_some() && aw.psnr_mean.is_some());
    assert_close_f64(aw.copy_last_delta_psnr.unwrap(), 0.0, 1e-9, "copy_last_delta_psnr");
    assert_eq!(
        (
            aw.action_forecast_accuracy,
            aw.action_forecast_mae,
            aw.oracle_gap_map50_h1,
            aw.oracle_gap_map50_mean
        ),
        (None, None, Some(0.0), Some(0.0))
    );

    assert_eq!(report.passive_stress_detection.len(), cfg.stress_conditions.len());
    for (p, a) in report.passive_stress_detection.iter().zip(&report.stress_detection) {
        assert_eq!((&p.condition, p.severity), (&a.condition, a.severity));
        assert_eq!(
            (p.temporal_map50, p.stateless_map50, p.recovery_delta_map50),
            (0.0, Some(0.0), Some(0.0))
        );
    }

    // JSON round-trip preserves all additive fields (within serde_json f64 decimal parsing tolerance).
    let back: OmniEvalReport = serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_eq!(
        (&back.fingerprint, &back.autonomous_forecast, &back.passive_stress_detection),
        (&report.fingerprint, &report.autonomous_forecast, &report.passive_stress_detection)
    );
    let back_aw = back.autonomous_world.expect("round-tripped autonomous_world");
    assert_close_f64(back_aw.psnr_1.unwrap(), aw.psnr_1.unwrap(), 1e-12, "psnr_1");
    assert_close_f64(back_aw.psnr_mean.unwrap(), aw.psnr_mean.unwrap(), 1e-12, "psnr_mean");
    assert_close_f64(back_aw.ssim_1, aw.ssim_1, 1e-12, "ssim_1");
    assert_close_f64(back_aw.ssim_mean, aw.ssim_mean, 1e-12, "ssim_mean");
    assert_eq!(
        (
            back_aw.copy_last_delta_psnr,
            back_aw.action_forecast_accuracy,
            back_aw.action_forecast_mae,
            back_aw.oracle_gap_map50_h1,
            back_aw.oracle_gap_map50_mean,
        ),
        (
            aw.copy_last_delta_psnr,
            aw.action_forecast_accuracy,
            aw.action_forecast_mae,
            aw.oracle_gap_map50_h1,
            aw.oracle_gap_map50_mean,
        )
    );
}

#[test]
fn oracle_declines_autonomous_rollout_and_cannot_masquerade() {
    let cfg = base_cfg("arena");
    for (label, report) in [
        ("oracle", evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap()),
        ("stateless-oracle", evaluate_omni_entry(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap()),
    ] {
        assert!(report.autonomous_forecast.is_empty(), "{label}: must decline Axis 3b");
        assert!(report.autonomous_world.is_none(), "{label}: must decline Axis 3b world");
        assert!(report.passive_stress_detection.is_empty(), "{label}: simulator oracle must decline Axis 2b");

        let val = serde_json::to_value(&report).unwrap();
        let obj = val.as_object().unwrap();
        for key in ["autonomous_forecast", "autonomous_world", "passive_stress_detection"] {
            assert!(!obj.contains_key(key), "{label}: unexpected {key}");
        }
    }
}

#[test]
fn autonomous_fingerprint_determinism_and_flag_sensitivity() {
    let cfg = base_cfg("arena");
    let r1 = assert_thread_deterministic(&[4], &|| {
        evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap()
    });
    assert_eq!(r1.fingerprint.len(), 32);
    assert_thread_deterministic(&[4], &|| evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap());

    // Each opt-in flag changes the fingerprint distinctly from default.
    let fp = |auto, passive| {
        let c =
            OmniBenchConfig { eval_autonomous_forecast: auto, eval_passive_stress: passive, ..cfg.clone() };
        evaluate_omni_entry(&c, &mut CopyLastOmniEntry::new()).unwrap().fingerprint
    };
    let (fp_default, fp_auto, fp_passive, fp_both) =
        (fp(false, false), fp(true, false), fp(false, true), r1.fingerprint);
    assert_ne!(fp_default, fp_auto);
    assert_ne!(fp_default, fp_passive);
    assert_ne!(fp_auto, fp_passive);
    assert_ne!(fp_both, fp_auto);
    assert_ne!(fp_both, fp_passive);
}

#[test]
fn predicted_action_scoring_passive_contract_and_guards() {
    // 1. Discrete action forecasting + passive reset/observe verification.
    let cfg = base_cfg("arena");
    let (mut disc_entry, disc_st) = action_predicting_entry(Some(Action::Discrete(0)), None, None);
    let disc_rep = evaluate_omni_entry(&cfg, &mut disc_entry).unwrap();
    let st = disc_st.borrow();
    assert!(st.saw_passive_reset && st.saw_actioned_reset && st.saw_passive_observe);
    assert!(
        st.passive_seeds.iter().all(|ps| !st.privileged_seeds.contains(ps)),
        "passive reset must hide real simulator episode seeds"
    );
    let aw = disc_rep.autonomous_world.unwrap();
    let acc = aw.action_forecast_accuracy.expect("discrete action accuracy");
    assert!((0.0..=1.0).contains(&acc));
    assert_eq!(aw.action_forecast_mae, None);

    // 2. Continuous action forecasting MAE.
    let cont_cfg = OmniBenchConfig { continuous: true, ..cfg.clone() };
    let (mut cont_entry, _) = action_predicting_entry(Some(Action::Continuous(vec![0.0, 0.0])), None, None);
    let cont_aw = evaluate_omni_entry(&cont_cfg, &mut cont_entry).unwrap().autonomous_world.unwrap();
    assert_eq!(cont_aw.action_forecast_accuracy, None);
    let mae = cont_aw.action_forecast_mae.expect("continuous action mae");
    assert!(mae >= 0.0 && mae.is_finite());

    // 3-4. Guards: inconsistent autonomous Some->None and predicted_action Some->None rejected.
    let (mut flaky, _) = action_predicting_entry(None, Some(1), None);
    assert_omni_entry_err(evaluate_omni_entry(&cfg, &mut flaky), "inconsistent autonomous");
    let (mut flaky_act, _) = action_predicting_entry(Some(Action::Discrete(0)), None, Some(1));
    assert_omni_entry_err(evaluate_omni_entry(&cfg, &mut flaky_act), "inconsistent predicted_action");

    // 5. Guard: invalid/non-finite/mismatched predicted_action rejected.
    for (c, bad_act) in [
        (&cfg, Action::Discrete(999)),
        (&cfg, Action::Continuous(vec![0.0, 0.0])),
        (&cont_cfg, Action::Discrete(0)),
        (&cont_cfg, Action::Continuous(vec![f32::NAN, 0.0])),
        (&cont_cfg, Action::Continuous(vec![0.0])),
    ] {
        let (mut bad, _) = action_predicting_entry(Some(bad_act), None, None);
        assert_omni_entry_err(evaluate_omni_entry(c, &mut bad), "invalid predicted_action");
    }

    // 6. Non-zero oracle gap: oracle-action forecast (1.0) minus autonomous copy-last (0.0) == 1.0.
    let copy = Rc::new(RefCell::new(CopyLastOmniEntry::new()));
    let (c_rst, c_auto) = (copy.clone(), copy.clone());
    let mut hybrid = WrapOmni::new(OmniOracleEntry::new())
        .with_name("hybrid-oracle-auto")
        .with_supports_passive(false)
        .without_fork()
        .on_reset(move |inner, ctx| {
            inner.reset(ctx)?;
            c_rst.borrow_mut().reset(ctx)
        })
        .on_auto_rollout(move |_| c_auto.borrow_mut().step_rollout_autonomous());
    let haw = evaluate_omni_entry(&cfg, &mut hybrid).unwrap().autonomous_world.unwrap();
    assert_eq!((haw.oracle_gap_map50_h1, haw.oracle_gap_map50_mean), (Some(1.0), Some(1.0)));
}

#[test]
fn passive_axes_prevent_privileged_action_cache_and_override_leakage() {
    // Adversarial entry overriding `reset_passive` and caching actions observed during privileged passes.
    let cached = Rc::new(RefCell::new(Vec::<Action>::new()));
    let saw_priv = Rc::new(Cell::new(false));
    let saw_nonempty = Rc::new(Cell::new(false));
    let (c1, c2, c3, c4, c5) =
        (cached.clone(), cached.clone(), cached.clone(), cached.clone(), cached.clone());
    let (sp1, sp2, sp3, sne) = (saw_priv.clone(), saw_priv.clone(), saw_priv.clone(), saw_nonempty.clone());

    let mut cheater = WrapOmni::new(CopyLastOmniEntry::named("cheating-cache"))
        .without_fork()
        .on_reset(move |inner, ctx| {
            c1.borrow_mut().extend(ctx.prefix_actions.iter().cloned());
            inner.reset(ctx)
        })
        .on_reset_passive(move |inner, ctx| {
            if !ctx.context_actions.is_empty() || !ctx.prefix_actions.is_empty() {
                sne.set(true);
            }
            if !c2.borrow().is_empty() {
                sp1.set(true);
            }
            inner.reset(ctx)
        })
        .on_observe(move |inner, frame, prev| {
            if let Some(a) = prev {
                c3.borrow_mut().push(a.clone());
            } else if !c3.borrow().is_empty() {
                sp2.set(true);
            }
            inner.step_observe(frame, prev)
        })
        .on_rollout(move |inner, action| {
            c4.borrow_mut().push(action.clone());
            inner.step_rollout(action)
        })
        .on_auto_rollout(move |inner| {
            if !c5.borrow().is_empty() {
                sp3.set(true);
            }
            inner.step_rollout_autonomous()
        });

    let _rep = evaluate_omni_entry(&base_cfg("arena"), &mut cheater).unwrap();
    assert!(!saw_nonempty.get(), "reset_passive override leaked actions");
    assert!(!saw_priv.get(), "passive axes must run before privileged axes so cached actions cannot leak");
    assert!(!cached.borrow().is_empty(), "privileged axes must still have executed");
}
