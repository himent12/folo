//! Unit & UI-driver tests for the Reinforcement Learning screen, state/actions, SSE live updates,
//! and "RL this model" handoffs from Model detail and World Models.

use std::time::Duration;

use crate::api::*;
use crate::app::test_helpers::AppHarness;
use crate::app::{Route, Section};
use crate::rl::RlTab;
use crate::world::WorldTab;

#[test]
fn rl_route_parse_path_and_section() {
    assert_eq!(Route::parse("/rl"), Some(Route::Rl));
    assert_eq!(Route::parse("rl"), Some(Route::Rl));
    assert_eq!(Route::Rl.path(), "/rl");
    assert_eq!(Route::Rl.section(), Section::Rl);
}

#[test]
fn rl_studio_loads_generates_envs_and_runs_to_policy_completion() {
    let api = std::sync::Arc::new(crate::api::mock::MockBackend::new(4200, false));
    let mut h = AppHarness::open_with(api);
    h.nav(Route::Rl);
    h.settle();

    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert!(app.rl_on());
        let agents = app.rl.agents.ready().expect("rl agents loaded");
        assert_eq!(agents.len(), 3);
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Claude));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Codex));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Antigravity));
        assert!(!app.rl.base_models.ready().unwrap().is_empty());
        assert!(!app.rl.envs.ready().unwrap().is_empty());
        assert!(!app.rl.selected_env_ids.is_empty());
        assert!(!app.rl.previews.is_empty(), "expected env preview PNG bytes");
    });

    // Exercise state selection helpers & preset budgets
    h.drive(|app, _, _| {
        app.rl.apply_preset(RlPreset::Fast);
        assert_eq!((app.rl.iterations, app.rl.episodes_per_env, app.rl.dyna_rounds), (8, 2, 1));
        app.rl.apply_preset(RlPreset::Sota);
        assert_eq!((app.rl.iterations, app.rl.episodes_per_env, app.rl.dyna_rounds), (50, 8, 4));
        app.rl.apply_preset(RlPreset::Fast);
        app.rl.clear_env_selection();
        assert!(app.rl.selected_env_ids.is_empty());
        app.rl.select_all_envs();
        let total = app.rl.envs.ready().unwrap().len();
        assert_eq!(app.rl.selected_env_ids.len(), total);
        let first = app.rl.envs.ready().unwrap()[0].id.clone();
        app.rl.toggle_env(&first);
        assert_eq!(app.rl.selected_env_ids.len(), total - 1);
    });

    // Generate 2 new environments via Antigravity
    let before_envs = h.read(|app| app.rl.envs.ready().unwrap().len());
    h.drive_settle(|app, _, cx| {
        app.rl.agent_id = LabelAgentId::Antigravity;
        app.rl.count = 2;
        app.rl.goal = "stress-test moving obstacle evasion".into();
        app.rl.difficulty_spread = "adversarial".into();
        app.rl_generate_envs(cx);
    });
    h.read(|app| {
        assert!(!app.rl.generating);
        assert!(app.rl.gen_error.is_none());
        assert_eq!(app.rl.envs.ready().unwrap().len(), before_envs + 2);
        assert!(app.rl.last_rationale.is_some());
        assert!(app.rl.last_usage.is_some());
    });

    // Launch a fast RL run and pump SSE events until completion
    let before_policies = h.read(|app| app.rl.policies.ready().unwrap().len());
    h.drive_settle(|app, _, cx| {
        app.frozen = false;
        app.rl.iterations = 3;
        app.rl_start_run(cx);
    });
    let run_id = h.read(|app| app.rl.active_run_id.clone().expect("active run created"));
    for tick in 1..=80 {
        std::thread::sleep(Duration::from_millis(15));
        h.drive_settle(|app, _, cx| {
            app.rl_pump(tick, cx);
        });
        let done = h.read(|app| {
            app.rl
                .runs
                .ready()
                .and_then(|l| l.iter().find(|r| r.id == run_id))
                .is_some_and(|r| r.status == RlRunStatus::Done)
        });
        if done {
            break;
        }
    }
    h.read(|app| {
        let run = app.rl.runs.ready().unwrap().iter().find(|r| r.id == run_id).unwrap();
        assert_eq!(run.status, RlRunStatus::Done);
        assert!(run.policy_id.is_some());
        assert!(app.rl.policies.ready().unwrap().len() > before_policies);
    });

    // Render Runs and Policies sub-tabs cleanly
    for tab in [RlTab::Runs, RlTab::Policies, RlTab::Studio] {
        h.drive_frame(|app, _, cx| app.rl_set_tab(tab, cx));
        h.check_eq(|app| app.rl.tab, tab);
    }
}

#[test]
fn rl_handoff_from_model_detail_and_world_models_selects_base_model() {
    let mut h = AppHarness::open();
    h.settle();

    // Handoff from Model detail -> detect:<id>
    let model_id = h.read(|app| app.store.models.ready().unwrap()[0].id.clone());
    h.nav(Route::Model(model_id.clone()));
    h.settle();
    h.activate_settle("model-rl");
    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert_eq!(app.rl.selected_base_id.as_deref(), Some(format!("detect:{model_id}").as_str()));
    });

    // Handoff from World Models -> world:<id>
    h.nav(Route::World);
    h.settle();
    h.drive_settle(|app, _, cx| app.world_set_tab(WorldTab::Models, cx));
    h.frame();
    h.activate_settle("world-model-rl-wm_arena");
    h.read(|app| {
        assert_eq!(app.route, Route::Rl);
        assert_eq!(app.rl.selected_base_id.as_deref(), Some("world:wm_arena"));
    });
}

#[test]
fn rl_screen_handles_unsupported_server_gracefully() {
    let mut h = AppHarness::open();
    h.settle();
    h.drive_frame(|app, w, cx| {
        app.store.features.retain(|f| f != FEATURE_RL);
        app.navigate(Route::Rl, w, cx);
    });
    h.assert_keys(&["rl-settings"]);
}
