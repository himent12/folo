//! HTTP + SSE client methods for `/api/rl/*` (agents, base models, agent-generated environments,
//! preview renders, RL training runs, live SSE progress events, metrics, and trained policies).

use crate::api::*;

use super::{HttpBackend, IMAGE_LIMIT, seg};

impl HttpBackend {
    pub(super) fn rl_agents_impl(&self) -> ApiResult<Vec<LabelAgent>> {
        self.get::<LabelAgentList>("/rl/agents").map(|l| l.agents)
    }

    pub(super) fn rl_base_models_impl(&self) -> ApiResult<Vec<RlBaseModel>> {
        self.get::<RlBaseModelList>("/rl/base-models").map(|l| l.models)
    }

    #[allow(dead_code)]
    pub(super) fn register_rl_base_model_impl(&self, req: &RegisterRlBaseModel) -> ApiResult<RlBaseModel> {
        self.post("/rl/base-models", req)
    }

    pub(super) fn rl_envs_impl(&self) -> ApiResult<Vec<RlEnv>> {
        self.get::<RlEnvList>("/rl/envs").map(|l| l.envs)
    }

    pub(super) fn generate_rl_envs_impl(
        &self,
        req: &GenerateRlEnvsRequest,
    ) -> ApiResult<GenerateRlEnvsResponse> {
        self.post_slow("/rl/envs/generate", req)
    }

    pub(super) fn delete_rl_env_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/rl/envs/{}", seg(id)))
    }

    pub(super) fn rl_env_preview_impl(&self, id: &str, seed: u64) -> ApiResult<Vec<u8>> {
        self.get_bytes(&format!("/rl/envs/{}/preview?seed={seed}", seg(id)), IMAGE_LIMIT)
    }

    pub(super) fn rl_runs_impl(&self) -> ApiResult<Vec<RlRun>> {
        self.get::<RlRunList>("/rl/runs").map(|l| l.runs)
    }

    pub(super) fn create_rl_run_impl(&self, cfg: &RlRunConfig) -> ApiResult<RlRun> {
        self.post("/rl/runs", cfg)
    }

    #[allow(dead_code)]
    pub(super) fn rl_run_impl(&self, id: &str) -> ApiResult<RlRun> {
        self.get(&format!("/rl/runs/{}", seg(id)))
    }

    pub(super) fn stop_rl_run_impl(&self, id: &str) -> ApiResult<RlRun> {
        self.post_empty(&format!("/rl/runs/{}/stop", seg(id)))
    }

    pub(super) fn delete_rl_run_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/rl/runs/{}", seg(id)))
    }

    pub(super) fn rl_run_metrics_impl(&self, id: &str) -> ApiResult<RlRunMetrics> {
        self.get(&format!("/rl/runs/{}/metrics", seg(id)))
    }

    pub(super) fn rl_run_events_impl(&self, id: &str) -> ApiResult<RlSubscription> {
        self.sse_stream(&format!("/rl/runs/{}/events", seg(id)), RlEvent::from_sse, |ev| {
            matches!(ev, RlEvent::Done(_) | RlEvent::Failed(_) | RlEvent::Stopped)
                || matches!(ev, RlEvent::Status(s) if !s.status.is_active())
        })
    }

    pub(super) fn rl_policies_impl(&self) -> ApiResult<Vec<RlPolicy>> {
        self.get::<RlPolicyList>("/rl/policies").map(|l| l.policies)
    }

    pub(super) fn delete_rl_policy_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/rl/policies/{}", seg(id)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_req_line, canned_server, http_resp, json};
    use super::*;

    fn png_resp(body: &[u8]) -> Vec<u8> {
        [
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            )
            .as_bytes(),
            body,
        ]
        .concat()
    }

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
            json("200 OK", &format!(r#"{{"agents":[{agent_j}]}}"#)),
            json("200 OK", &format!(r#"{{"models":[{base_j}]}}"#)),
            json("201 Created", base_j),
            json("200 OK", &format!(r#"{{"envs":[{env_j}]}}"#)),
            json(
                "201 Created",
                &format!(
                    r#"{{"envs":[{env_j}],"rationale":"Curriculum","usage":{{"calls":1,"input_tokens":1200,"cached_input_tokens":0,"output_tokens":450,"cost_usd":0.01}}}}"#
                ),
            ),
            png_resp(fake_png),
            http_resp("204 No Content", "", ""),
            json("200 OK", &format!(r#"{{"runs":[{run_j}]}}"#)),
            json("201 Created", &run_j),
            json("200 OK", &run_j),
            json("200 OK", &run_j.replace("\"running\"", "\"stopped\"")),
            json("200 OK", metrics_j),
            http_resp("200 OK", "content-type: text/event-stream\r\n", sse),
            http_resp("204 No Content", "", ""),
            json("200 OK", &format!(r#"{{"policies":[{policy_j}]}}"#)),
            http_resp("204 No Content", "", ""),
        ]);
        let api = HttpBackend::new(&url);

        assert_eq!(api.rl_agents().unwrap()[0].id, LabelAgentId::Codex);
        assert_req_line(&reqs, "GET /api/rl/agents HTTP/1.1");
        assert_eq!(api.rl_base_models().unwrap()[0].id, "omni:om_1");
        assert_req_line(&reqs, "GET /api/rl/base-models HTTP/1.1");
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
        assert_req_line(&reqs, "POST /api/rl/base-models HTTP/1.1");
        assert_eq!(api.rl_envs().unwrap()[0].id, "rlenv_1");
        assert_req_line(&reqs, "GET /api/rl/envs HTTP/1.1");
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
        assert_req_line(&reqs, "POST /api/rl/envs/generate HTTP/1.1");
        assert_eq!(api.rl_env_preview("rlenv_1", 7).unwrap(), fake_png);
        assert_req_line(&reqs, "GET /api/rl/envs/rlenv_1/preview?seed=7 HTTP/1.1");
        api.delete_rl_env("rlenv_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/rl/envs/rlenv_1 HTTP/1.1");

        assert_eq!(api.rl_runs().unwrap()[0].id, "rlrun_1");
        assert_req_line(&reqs, "GET /api/rl/runs HTTP/1.1");
        let cfg = RlRunConfig {
            name: None,
            base_model_id: "omni:om_1".into(),
            env_ids: vec!["rlenv_1".into()],
            preset: RlPreset::Balanced,
            iterations: 10,
            episodes_per_env: 4,
            dyna_rounds: 2,
            horizon: 6,
            batch_size: 8,
            adapt_epochs: 1,
            device: "auto".into(),
            amp: false,
            ranked: false,
            seed: 42,
            objectives: Vec::new(),
        };
        assert_eq!(api.create_rl_run(&cfg).unwrap().id, "rlrun_1");
        assert_req_line(&reqs, "POST /api/rl/runs HTTP/1.1");
        assert_eq!(api.rl_run("rlrun_1").unwrap().iteration, 1);
        assert_req_line(&reqs, "GET /api/rl/runs/rlrun_1 HTTP/1.1");
        assert_eq!(api.stop_rl_run("rlrun_1").unwrap().status, RlRunStatus::Stopped);
        assert_req_line(&reqs, "POST /api/rl/runs/rlrun_1/stop HTTP/1.1");
        assert_eq!(api.rl_run_metrics("rlrun_1").unwrap().iterations.len(), 1);
        assert_req_line(&reqs, "GET /api/rl/runs/rlrun_1/metrics HTTP/1.1");
        let sub = api.rl_run_events("rlrun_1").unwrap();
        assert_req_line(&reqs, "GET /api/rl/runs/rlrun_1/events HTTP/1.1");
        let evs: Vec<RlEvent> = std::iter::from_fn(|| sub.recv().ok()).collect();
        assert_eq!(evs.len(), 2);
        assert!(matches!(evs[1], RlEvent::Done(_)));
        api.delete_rl_run("rlrun_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/rl/runs/rlrun_1 HTTP/1.1");
        assert_eq!(api.rl_policies().unwrap()[0].id, "rlpol_1");
        assert_req_line(&reqs, "GET /api/rl/policies HTTP/1.1");
        api.delete_rl_policy("rlpol_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/rl/policies/rlpol_1 HTTP/1.1");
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
            let api = HttpBackend::new(&url);
            let sub = api.rl_run_events("rlrun_1").unwrap();
            let evs: Vec<RlEvent> = std::iter::from_fn(|| sub.recv().ok()).collect();
            assert_eq!(evs.len(), 2, "stream should stop after terminal status {wire}");
            assert!(matches!(&evs[0], RlEvent::Status(s) if s.status == RunStatus::Running));
            assert!(matches!(&evs[1], RlEvent::Status(s) if s.status == expected));
        }
    }
}
