//! Stream termination and wire tests for the RL routes.

use crate::api::RlEvent;

pub(super) fn is_final(ev: &RlEvent) -> bool {
    matches!(ev, RlEvent::Done(_) | RlEvent::Failed(_) | RlEvent::Stopped)
        || matches!(ev, RlEvent::Status(s) if !s.status.is_active())
}

#[cfg(test)]
mod tests {
    use super::super::{
        HttpBackend,
        tests::{assert_api, canned_server, http_resp, json, no_content, ok_json, png_resp},
    };
    use crate::api::*;

    #[test]
    fn rl_http_endpoints_hit_their_paths_and_decode() {
        let agent_j = r#"{"id":"codex","name":"Codex","available":true,"version":"0.42.0","models":[{"id":"o3","label":"o3","fast":true}],"default_model":"o3","default_effort":"medium","fast":true}"#;
        let base_j = r#"{"id":"omni:om_1","source_id":"om_1","kind":"omni","name":"arena-omni","arch":"folo-omni-n","classes":["player","goal"],"resolution":[64,64],"action_space":{"kind":"discrete","names":["stay","up","down","left","right"]},"predict_reward_done":true,"size_bytes":4096,"created":"2026-11-08T06:00:00Z","ready_for_direct_rl":true}"#;
        let env_j = r#"{"id":"rlenv_1","name":"Arena Chase","description":"Reach goal","source":"agent","difficulty":"hard","base_model_id":"omni:om_1","base_model_kind":"omni","rationale":"Tests evasion","goal":"evade hazards","generated_by":{"agent":"codex","model":"o3","effort":"high"},"resolution":[64,64],"fps":15.0,"max_steps":120,"action_space":{"kind":"discrete","names":["stay","up","down","left","right"]},"classes":["player","goal"],"objectives":[],"preview_url":"/api/rl/envs/rlenv_1/preview","created":"2026-11-08T06:05:00Z"}"#;
        let cfg_j = r#"{"base_model_id":"omni:om_1","env_ids":["rlenv_1"],"preset":"balanced","iterations":10,"episodes_per_env":4,"dyna_rounds":2,"horizon":6,"batch_size":8,"adapt_epochs":1,"device":"auto","amp":false,"ranked":false,"seed":42}"#;
        let run_j = format!(
            r#"{{"id":"rlrun_1","name":"arena-rl","status":"running","phase":"training_rl","phase_detail":"iter 1/10","base_model_id":"omni:om_1","base_model_kind":"omni","base_model_name":"arena-omni","env_ids":["rlenv_1"],"env_names":["Arena Chase"],"config":{cfg_j},"iteration":1,"total_iterations":10,"mean_return":6.5,"best_return":6.5,"env_scores":[],"created":"2026-11-08T06:10:00Z"}}"#
        );
        let metrics_j = r#"{"run_id":"rlrun_1","iterations":[{"iteration":1,"total_iterations":10,"actor_loss":0.2,"critic_loss":0.3,"entropy":0.8,"mean_return":6.5,"elapsed_s":1.2}],"env_scores":[{"env_id":"rlenv_1","env_name":"Arena Chase","mean_return":6.5,"episodes":4}]}"#;
        let policy_j = r#"{"id":"rlpol_1","name":"arena-rl-policy","run_id":"rlrun_1","base_model_id":"omni:om_1","base_model_kind":"omni","base_model_name":"arena-omni","env_ids":["rlenv_1"],"action_space":{"kind":"discrete","names":["stay","up","down","left","right"]},"mean_return":12.4,"size_bytes":2048,"created":"2026-11-08T06:15:00Z"}"#;
        let sse = "event: phase\ndata: {\"phase\":\"training_rl\"}\n\nevent: done\ndata: {\"mean_return\":12.4,\"best_return\":12.4,\"policy_id\":\"rlpol_1\"}\n\n";
        let fake_png = b"\x89PNG\r\n\x1a\nRLPNG";

        let (url, reqs) = canned_server(vec![
            ok_json(&format!(r#"{{"agents":[{agent_j}]}}"#)),
            ok_json(&format!(r#"{{"models":[{base_j}]}}"#)),
            json("201 Created", base_j),
            ok_json(&format!(r#"{{"envs":[{env_j}]}}"#)),
            json(
                "201 Created",
                &format!(
                    r#"{{"envs":[{env_j}],"rationale":"Curriculum","usage":{{"calls":1,"input_tokens":1200,"cached_input_tokens":0,"output_tokens":450,"cost_usd":0.01}}}}"#
                ),
            ),
            png_resp(fake_png),
            no_content(),
            ok_json(&format!(r#"{{"runs":[{run_j}]}}"#)),
            json("201 Created", &run_j),
            ok_json(&run_j),
            ok_json(&run_j.replace("\"running\"", "\"stopped\"")),
            ok_json(metrics_j),
            http_resp("200 OK", "content-type: text/event-stream\r\n", sse),
            no_content(),
            ok_json(&format!(r#"{{"policies":[{policy_j}]}}"#)),
            no_content(),
        ]);
        let api = HttpBackend::new(&url);

        assert_eq!(api.rl_agents().unwrap()[0].id, LabelAgentId::Codex);
        assert_api(&reqs, "GET", "/rl/agents");
        assert_eq!(api.rl_base_models().unwrap()[0].id, "omni:om_1");
        assert_api(&reqs, "GET", "/rl/base-models");
        assert_eq!(
            api.register_rl_base_model(&RegisterRlBaseModel {
                name: Some("arena-omni".into()),
                path: "/tmp/arena.folo".into(),
                vae_path: None,
            })
            .unwrap()
            .id,
            "omni:om_1"
        );
        assert_api(&reqs, "POST", "/rl/base-models");
        assert_eq!(api.rl_envs().unwrap()[0].id, "rlenv_1");
        assert_api(&reqs, "GET", "/rl/envs");
        let generated = api
            .generate_rl_envs(&GenerateRlEnvsRequest {
                agent: LabelAgentId::Codex,
                model: Some("o3".into()),
                effort: Some(LabelEffort::High),
                fast: Some(true),
                base_model_id: "omni:om_1".into(),
                goal: "evade hazards".into(),
                count: 4,
                difficulty_spread: Some("curriculum".into()),
                resolution: None,
                action_space: None,
            })
            .unwrap();
        assert_eq!(generated.envs.len(), 1);
        assert_api(&reqs, "POST", "/rl/envs/generate");
        assert_eq!(api.rl_env_preview("rlenv_1", 7).unwrap(), fake_png);
        assert_api(&reqs, "GET", "/rl/envs/rlenv_1/preview?seed=7");
        api.delete_rl_env("rlenv_1").unwrap();
        assert_api(&reqs, "DELETE", "/rl/envs/rlenv_1");

        assert_eq!(api.rl_runs().unwrap()[0].id, "rlrun_1");
        assert_api(&reqs, "GET", "/rl/runs");
        let cfg: RlRunConfig = serde_json::from_str(cfg_j).unwrap();
        assert_eq!(api.create_rl_run(&cfg).unwrap().id, "rlrun_1");
        assert_api(&reqs, "POST", "/rl/runs");
        assert_eq!(api.rl_run("rlrun_1").unwrap().iteration, 1);
        assert_api(&reqs, "GET", "/rl/runs/rlrun_1");
        assert_eq!(api.stop_rl_run("rlrun_1").unwrap().status, RlRunStatus::Stopped);
        assert_api(&reqs, "POST", "/rl/runs/rlrun_1/stop");
        assert_eq!(api.rl_run_metrics("rlrun_1").unwrap().iterations.len(), 1);
        assert_api(&reqs, "GET", "/rl/runs/rlrun_1/metrics");
        let sub = api.rl_run_events("rlrun_1").unwrap();
        assert_api(&reqs, "GET", "/rl/runs/rlrun_1/events");
        let evs: Vec<RlEvent> = std::iter::from_fn(|| sub.recv().ok()).collect();
        assert!(evs.len() == 2 && matches!(evs[1], RlEvent::Done(_)));
        api.delete_rl_run("rlrun_1").unwrap();
        assert_api(&reqs, "DELETE", "/rl/runs/rlrun_1");
        assert_eq!(api.rl_policies().unwrap()[0].id, "rlpol_1");
        assert_api(&reqs, "GET", "/rl/policies");
        api.delete_rl_policy("rlpol_1").unwrap();
        assert_api(&reqs, "DELETE", "/rl/policies/rlpol_1");
    }

    #[test]
    fn rl_run_events_closes_on_terminal_status() {
        for (wire, expected) in [
            ("completed", RunStatus::Completed),
            ("failed", RunStatus::Failed),
            ("stopped", RunStatus::Stopped),
        ] {
            let sse = format!(
                "event: status\ndata: {{\"status\":\"running\"}}\n\nevent: status\ndata: {{\"status\":\"{wire}\"}}\n\nevent: phase\ndata: {{\"phase\":\"training_rl\"}}\n\n"
            );
            let (url, _reqs) =
                canned_server(vec![http_resp("200 OK", "content-type: text/event-stream\r\n", &sse)]);
            let sub = HttpBackend::new(&url).rl_run_events("rlrun_1").unwrap();
            let evs: Vec<RlEvent> = std::iter::from_fn(|| sub.recv().ok()).collect();
            assert_eq!(evs.len(), 2, "stream should stop after terminal status {wire}");
            assert!(matches!(&evs[0], RlEvent::Status(s) if s.status == RunStatus::Running));
            assert!(matches!(&evs[1], RlEvent::Status(s) if s.status == expected));
        }
    }
}
