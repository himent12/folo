//! HTTP client methods for `/api/world/*` (world environments, episode datasets, training runs,
//! models, and interactive rollout sessions).

use crate::api::*;

use super::{HttpBackend, IMAGE_LIMIT, seg};

impl HttpBackend {
    pub(super) fn world_envs_impl(&self) -> ApiResult<WorldEnvList> {
        self.get("/world/envs")
    }

    pub(super) fn world_datasets_impl(&self) -> ApiResult<WorldDatasetList> {
        self.get("/world/datasets")
    }

    #[allow(dead_code)]
    pub(super) fn world_dataset_impl(&self, id: &str) -> ApiResult<WorldDataset> {
        self.get(&format!("/world/datasets/{}", seg(id)))
    }

    pub(super) fn world_create_synthetic_dataset_impl(
        &self,
        req: &SyntheticWorldDataset,
    ) -> ApiResult<WorldDataset> {
        self.post_slow("/world/datasets/synthetic", req)
    }

    pub(super) fn world_delete_dataset_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/datasets/{}", seg(id)))
    }

    pub(super) fn world_episodes_impl(
        &self,
        id: &str,
        split: Option<Split>,
        offset: u64,
        limit: u64,
    ) -> ApiResult<WorldEpisodePage> {
        let mut path = format!("/world/datasets/{}/episodes?offset={offset}&limit={limit}", seg(id));
        if let Some(s) = split {
            path.push_str(&format!("&split={}", s.as_str()));
        }
        self.get(&path)
    }

    #[allow(dead_code)]
    pub(super) fn world_episode_impl(&self, id: &str, episode_id: &str) -> ApiResult<WorldEpisodeDetail> {
        self.get(&format!("/world/datasets/{}/episodes/{}", seg(id), seg(episode_id)))
    }

    #[allow(dead_code)]
    pub(super) fn world_episode_frame_impl(
        &self,
        id: &str,
        episode_id: &str,
        frame: u32,
    ) -> ApiResult<ImageData> {
        let path = format!("/world/datasets/{}/episodes/{}/frames/{frame}", seg(id), seg(episode_id));
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }

    pub(super) fn world_runs_impl(&self) -> ApiResult<WorldRunList> {
        self.get("/world/runs")
    }

    #[allow(dead_code)]
    pub(super) fn world_run_impl(&self, id: &str) -> ApiResult<WorldRun> {
        self.get(&format!("/world/runs/{}", seg(id)))
    }

    pub(super) fn world_create_run_impl(&self, req: &WorldTrainConfig) -> ApiResult<WorldRun> {
        self.post("/world/runs", req)
    }

    pub(super) fn world_stop_run_impl(&self, id: &str) -> ApiResult<WorldRun> {
        self.post_empty(&format!("/world/runs/{}/stop", seg(id)))
    }

    pub(super) fn world_delete_run_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/runs/{}", seg(id)))
    }

    pub(super) fn world_run_metrics_impl(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        self.get(&format!("/world/runs/{}/metrics", seg(id)))
    }

    pub(super) fn world_models_impl(&self) -> ApiResult<WorldModelList> {
        self.get("/world/models")
    }

    #[allow(dead_code)]
    pub(super) fn world_model_impl(&self, id: &str) -> ApiResult<WorldModel> {
        self.get(&format!("/world/models/{}", seg(id)))
    }

    pub(super) fn world_eval_model_impl(
        &self,
        id: &str,
        req: &WorldEvalRequest,
    ) -> ApiResult<WorldEvalReport> {
        self.post_slow(&format!("/world/models/{}/eval", seg(id)), req)
    }

    pub(super) fn world_export_model_impl(
        &self,
        id: &str,
        req: &WorldExportSpec,
    ) -> ApiResult<WorldExportResult> {
        self.post_slow(&format!("/world/models/{}/export", seg(id)), req)
    }

    pub(super) fn world_create_session_impl(&self, req: &CreateWorldSession) -> ApiResult<WorldSession> {
        self.post("/world/sessions", req)
    }

    pub(super) fn world_step_session_impl(
        &self,
        id: &str,
        req: &WorldStepRequest,
    ) -> ApiResult<WorldStepResponse> {
        self.post(&format!("/world/sessions/{}/step", seg(id)), req)
    }

    pub(super) fn world_reset_session_impl(
        &self,
        id: &str,
        req: &WorldResetRequest,
    ) -> ApiResult<WorldSession> {
        self.post(&format!("/world/sessions/{}/reset", seg(id)), req)
    }

    pub(super) fn world_rollout_session_impl(
        &self,
        id: &str,
        req: &WorldRolloutRequest,
    ) -> ApiResult<WorldRolloutResponse> {
        self.post_slow(&format!("/world/sessions/{}/rollout", seg(id)), req)
    }

    pub(super) fn world_session_frame_impl(&self, id: &str, key: &str) -> ApiResult<ImageData> {
        let path = format!("/world/sessions/{}/frames/{}", seg(id), seg(key));
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }

    pub(super) fn world_delete_session_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/sessions/{}", seg(id)))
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

    fn base_cfg() -> WorldTrainConfig {
        WorldTrainConfig {
            name: "arena-n".into(),
            dataset_id: "wds_1".into(),
            arch: WorldArch::FoloWorldN,
            epochs: 10,
            batch: 16,
            imgsz: 64,
            context_frames: 4,
            rollout_horizon: 8,
            denoise_steps: 4,
            solver: WorldOdeSolver::Euler,
            lr0: 3e-4,
            optimizer: Optimizer::Adamw,
            device: "auto".into(),
            amp: false,
            seed: 42,
            predict_reward: true,
            predict_done: true,
            width: None,
            height: None,
            memory_channels: 0,
            bptt_steps: 1,
            self_forcing_prob: None,
            terminal_oversample: None,
            cache_ram: false,
            flip_augment: false,
            vae_id: None,
            compute: None,
        }
    }

    fn req_body_json(raw: String) -> serde_json::Value {
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    #[test]
    fn world_http_endpoints_hit_their_paths_and_decode() {
        let env_j = r#"{"id":"arena","name":"Arena","description":"2D arena","default_resolution":64,"fps":15.0,"action_space":{"kind":"discrete","names":["Stay","Up"]},"default_steps":64}"#;
        let ds_j = r#"{"id":"wds_1","name":"arena-64","path":"/tmp/arena","format":"packed","env":"arena","resolution":64,"fps":15.0,"action_space":{"kind":"discrete","names":["Stay","Up"]},"episodes":4,"frames":100,"splits":{"train":3,"val":1,"test":0},"has_rewards":true,"has_dones":true,"created":"2026-11-08T06:00:00Z","stats":null}"#;
        let ep_s = r#"{"id":"ep_0","split":"train","frames":25,"total_reward":2.5,"terminated":false,"thumb_url":"/api/world/datasets/wds_1/episodes/ep_0/frames/0"}"#;
        let ep_d = r#"{"id":"ep_0","dataset_id":"wds_1","split":"train","frames":2,"resolution":64,"actions":[0],"rewards":[0.5],"dones":[false],"frame_urls":["/api/world/datasets/wds_1/episodes/ep_0/frames/0"]}"#;
        let cfg_j = r#"{"name":"arena-n","dataset_id":"wds_1","arch":"folo-world-n","epochs":10,"batch":16,"imgsz":64,"context_frames":4,"rollout_horizon":8,"denoise_steps":4,"solver":"euler","lr0":0.0003,"optimizer":"adamw","device":"auto","amp":false,"seed":42,"predict_reward":true,"predict_done":true}"#;
        let run_j = format!(
            r#"{{"id":"wrun_1","name":"arena-n","status":"running","config":{cfg_j},"created":"2026-11-08T06:00:00Z","started":"2026-11-08T06:00:01Z","finished":null,"epoch":2,"epochs":10,"step":8,"steps_per_epoch":4,"eta_s":12.0,"best":null,"device":"cpu","model_id":null,"error":null,"error_code":null,"queue_position":null,"dataset_name":"arena-64"}}"#
        );
        let eval_j = r#"{"psnr_1step":28.5,"ssim_1step":0.91,"copy_last_delta_psnr":4.2,"acs_acc":0.93,"acs_div":0.08,"rollout":[{"horizon":1,"psnr":28.5,"ssim":0.91,"mse":0.0014,"delta_l1":0.02}],"step_ms":11.5,"fps":86.9,"reward_mae":0.04,"done_f1":0.95}"#;
        let mod_j = format!(
            r#"{{"id":"wm_1","name":"arena-n","arch":"folo-world-n","imgsz":64,"context_frames":4,"denoise_steps":4,"solver":"euler","action_space":{{"kind":"discrete","names":["Stay","Up"]}},"predict_reward":true,"predict_done":true,"params":3400000,"bytes":13600000,"created":"2026-11-08T07:00:00Z","run_id":"wrun_1","dataset_id":"wds_1","eval":{eval_j},"precision":"f32","path":null}}"#
        );
        let f0 = r#"{"index":0,"width":64,"height":64,"url":"/api/world/sessions/ws_1/frames/0","png_base64":null}"#;
        let f1 = r#"{"index":1,"width":64,"height":64,"url":"/api/world/sessions/ws_1/frames/1","png_base64":null}"#;
        let sess_j = format!(
            r#"{{"id":"ws_1","model_id":"wm_1","arch":"folo-world-n","resolution":64,"action_space":{{"kind":"discrete","names":["Stay","Up"]}},"denoise_steps":4,"solver":"euler","step":0,"created":"2026-11-08T07:00:00Z","frame":{f0}}}"#
        );
        let fake_png = b"\x89PNG\r\n\x1a\nFAKE";

        let (url, reqs) = canned_server(vec![
            json("200 OK", &format!(r#"{{"envs":[{env_j}]}}"#)),
            json("200 OK", &format!(r#"{{"datasets":[{ds_j}]}}"#)),
            json("200 OK", ds_j),
            json("201 Created", ds_j),
            json("200 OK", &format!(r#"{{"total":1,"episodes":[{ep_s}]}}"#)),
            json("200 OK", ep_d),
            png_resp(fake_png),
            http_resp("204 No Content", "", ""),
            json("200 OK", &format!(r#"{{"runs":[{run_j}]}}"#)),
            json("200 OK", &run_j),
            json("201 Created", &run_j),
            json("200 OK", &run_j.replace("\"running\"", "\"stopped\"")),
            json("200 OK", r#"{"steps":[],"epochs":[]}"#),
            http_resp("204 No Content", "", ""),
            json("200 OK", &format!(r#"{{"models":[{mod_j}]}}"#)),
            json("200 OK", &mod_j),
            json("200 OK", eval_j),
            json("200 OK", r#"{"path":"/tmp/arena-n.f16.folo","bytes":6800000,"format":"folo-f16"}"#),
            json("201 Created", &sess_j),
            json(
                "200 OK",
                &format!(
                    r#"{{"session_id":"ws_1","step":1,"frame":{f1},"reward":0.5,"done":false,"latency_ms":9.5}}"#
                ),
            ),
            json("400 Bad Request", r#"{"error":{"code":"invalid_action","message":"action out of range"}}"#),
            json("200 OK", &sess_j),
            json(
                "200 OK",
                &format!(
                    r#"{{"session_id":"ws_1","start_step":1,"branches":[{{"index":0,"frames":[{f1}],"rewards":[0.25],"dones":[false]}}],"latency_ms":14.0}}"#
                ),
            ),
            png_resp(fake_png),
            http_resp("204 No Content", "", ""),
        ]);
        let api = HttpBackend::new(&url);

        assert_eq!(api.world_envs().unwrap().envs.len(), 1);
        assert_req_line(&reqs, "GET /api/world/envs HTTP/1.1");
        assert_eq!(api.world_datasets().unwrap().datasets[0].id, "wds_1");
        assert_req_line(&reqs, "GET /api/world/datasets HTTP/1.1");
        assert_eq!(api.world_dataset("wds_1").unwrap().name, "arena-64");
        assert_req_line(&reqs, "GET /api/world/datasets/wds_1 HTTP/1.1");
        assert_eq!(
            api.world_create_synthetic_dataset(&SyntheticWorldDataset {
                name: "arena-64".into(),
                env: "arena".into(),
                episodes: 4,
                steps: 24,
                resolution: 64,
                val_fraction: 0.25,
                seed: 42
            })
            .unwrap()
            .id,
            "wds_1"
        );
        assert_req_line(&reqs, "POST /api/world/datasets/synthetic HTTP/1.1");
        assert_eq!(api.world_episodes("wds_1", Some(Split::Train), 0, 24).unwrap().total, 1);
        assert_req_line(
            &reqs,
            "GET /api/world/datasets/wds_1/episodes?offset=0&limit=24&split=train HTTP/1.1",
        );
        assert_eq!(api.world_episode("wds_1", "ep_0").unwrap().frames, 2);
        assert_req_line(&reqs, "GET /api/world/datasets/wds_1/episodes/ep_0 HTTP/1.1");
        assert!(
            matches!(api.world_episode_frame("wds_1", "ep_0", 0).unwrap(), ImageData::Encoded(b) if b == fake_png)
        );
        assert_req_line(&reqs, "GET /api/world/datasets/wds_1/episodes/ep_0/frames/0 HTTP/1.1");
        api.world_delete_dataset("wds_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/world/datasets/wds_1 HTTP/1.1");

        assert_eq!(api.world_runs().unwrap().runs[0].id, "wrun_1");
        assert_req_line(&reqs, "GET /api/world/runs HTTP/1.1");
        assert_eq!(api.world_run("wrun_1").unwrap().epoch, 2);
        assert_req_line(&reqs, "GET /api/world/runs/wrun_1 HTTP/1.1");
        assert_eq!(api.world_create_run(&base_cfg()).unwrap().id, "wrun_1");
        let raw_create = reqs.recv().unwrap();
        assert!(
            raw_create.starts_with("POST /api/world/runs HTTP/1.1")
                && req_body_json(raw_create)["amp"] == false
        );
        assert_eq!(api.world_stop_run("wrun_1").unwrap().status, RunStatus::Stopped);
        assert_req_line(&reqs, "POST /api/world/runs/wrun_1/stop HTTP/1.1");
        assert!(api.world_run_metrics("wrun_1").unwrap().epochs.is_empty());
        assert_req_line(&reqs, "GET /api/world/runs/wrun_1/metrics HTTP/1.1");
        api.world_delete_run("wrun_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/world/runs/wrun_1 HTTP/1.1");

        assert_eq!(api.world_models().unwrap().models[0].id, "wm_1");
        assert_req_line(&reqs, "GET /api/world/models HTTP/1.1");
        assert_eq!(api.world_model("wm_1").unwrap().arch, WorldArch::FoloWorldN);
        assert_req_line(&reqs, "GET /api/world/models/wm_1 HTTP/1.1");
        assert_eq!(
            api.world_eval_model("wm_1", &WorldEvalRequest::default()).unwrap().psnr_1step,
            Some(28.5)
        );
        assert_req_line(&reqs, "POST /api/world/models/wm_1/eval HTTP/1.1");
        assert_eq!(
            api.world_export_model(
                "wm_1",
                &WorldExportSpec { format: WorldExportFormat::FoloF16, dynamic: false }
            )
            .unwrap()
            .format,
            WorldExportFormat::FoloF16
        );
        assert_req_line(&reqs, "POST /api/world/models/wm_1/export HTTP/1.1");

        let mk_step = |a| WorldStepRequest {
            action: WorldAction::Discrete(a),
            steps: 1,
            denoise_steps: Some(4),
            solver: Some(WorldOdeSolver::Euler),
            format: WorldStepFormat::Url,
        };
        assert_eq!(
            api.world_create_session(&CreateWorldSession {
                model_id: "wm_1".into(),
                run_id: None,
                checkpoint: None,
                init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 42 },
                denoise_steps: Some(4),
                solver: Some(WorldOdeSolver::Euler),
                seed: 42,
                format: WorldStepFormat::Url
            })
            .unwrap()
            .id,
            "ws_1"
        );
        assert_req_line(&reqs, "POST /api/world/sessions HTTP/1.1");
        let step = api.world_step_session("ws_1", &mk_step(1)).unwrap();
        assert_eq!((step.step, step.reward, step.done), (1, Some(0.5), Some(false)));
        assert_req_line(&reqs, "POST /api/world/sessions/ws_1/step HTTP/1.1");
        let bad = api.world_step_session("ws_1", &mk_step(99)).unwrap_err();
        assert_eq!((bad.code.as_str(), bad.status), ("invalid_action", Some(400)));
        assert_req_line(&reqs, "POST /api/world/sessions/ws_1/step HTTP/1.1");
        assert_eq!(api.world_reset_session("ws_1", &WorldResetRequest::default()).unwrap().step, 0);
        assert_req_line(&reqs, "POST /api/world/sessions/ws_1/reset HTTP/1.1");
        let ro = api
            .world_rollout_session(
                "ws_1",
                &WorldRolloutRequest {
                    branches: vec![vec![WorldAction::Discrete(1)]],
                    denoise_steps: Some(4),
                    solver: Some(WorldOdeSolver::Euler),
                    seed: Some(42),
                    format: WorldStepFormat::Url,
                },
            )
            .unwrap();
        assert_eq!((ro.start_step, ro.branches.len()), (1, 1));
        assert_req_line(&reqs, "POST /api/world/sessions/ws_1/rollout HTTP/1.1");
        assert!(
            matches!(api.world_session_frame("ws_1", "1").unwrap(), ImageData::Encoded(b) if b == fake_png)
        );
        assert_req_line(&reqs, "GET /api/world/sessions/ws_1/frames/1 HTTP/1.1");
        api.world_delete_session("ws_1").unwrap();
        assert_req_line(&reqs, "DELETE /api/world/sessions/ws_1 HTTP/1.1");
    }

    #[test]
    fn world_wxh_sota_cloud_and_mid_run_session_wire_roundtrip() {
        let cfg_j = r#"{"name":"wide-s","dataset_id":"wds_1","arch":"folo-world-s","epochs":25,"batch":16,"imgsz":128,"context_frames":4,"rollout_horizon":8,"denoise_steps":4,"solver":"midpoint","lr0":0.0003,"optimizer":"adamw","device":"auto","amp":true,"seed":42,"predict_reward":true,"predict_done":true,"width":128,"height":72,"memory_channels":32,"bptt_steps":4,"self_forcing_prob":0.5,"terminal_oversample":4,"cache_ram":true,"flip_augment":true,"vae_id":"vae_128","compute":{"connection_id":"cc_4d2a","offer_id":"o_4090","max_hours":6.0}}"#;
        let run_j = format!(
            r#"{{"id":"wrun_wide","name":"wide-s","status":"running","config":{cfg_j},"created":"2026-11-08T06:00:00Z","started":"2026-11-08T06:00:01Z","finished":null,"epoch":5,"epochs":25,"step":20,"steps_per_epoch":4,"eta_s":40.0,"best":null,"device":"RTX 4090 at RunPod","model_id":null,"error":null,"error_code":null,"queue_position":null,"dataset_name":"arena-64","has_checkpoint":true,"has_best":true,"cloud":{{"connection_id":"cc_4d2a","provider":"runpod","offer":{{"id":"o_4090","gpu":"RTX 4090","gpu_count":1,"vram_bytes":25769803776,"price_per_hour":0.69,"availability":"high"}},"instance_id":"inst_1","phase":"training","max_hours":6.0}}}}"#
        );
        let sess_j = r#"{"id":"ws_wide","model_id":"wm_wide","arch":"folo-world-s","resolution":128,"width":128,"height":72,"memory_channels":32,"latent_space":true,"action_space":{"kind":"discrete","names":["Stay","Up"]},"denoise_steps":4,"solver":"midpoint","step":0,"created":"2026-11-08T07:00:00Z","frame":{"index":0,"width":128,"height":72,"url":"/api/world/sessions/ws_wide/frames/0","png_base64":null}}"#;
        let (url, reqs) = canned_server(vec![json("201 Created", &run_j), json("201 Created", sess_j)]);
        let api = HttpBackend::new(&url);

        let cfg = WorldTrainConfig {
            name: "wide-s".into(),
            arch: WorldArch::FoloWorldS,
            epochs: 25,
            imgsz: 128,
            solver: WorldOdeSolver::Midpoint,
            amp: true,
            width: Some(128),
            height: Some(72),
            memory_channels: 32,
            bptt_steps: 4,
            self_forcing_prob: Some(0.5),
            terminal_oversample: Some(4),
            cache_ram: true,
            flip_augment: true,
            vae_id: Some("vae_128".into()),
            compute: Some(Compute {
                connection_id: "cc_4d2a".into(),
                offer_id: "o_4090".into(),
                max_hours: 6.0,
                disk_gb: None,
                swarm_size: 1,
            }),
            ..base_cfg()
        };
        let run = api.world_create_run(&cfg).unwrap();
        assert!(
            run.config.resolved_size() == [128, 72]
                && run.has_best
                && run.has_checkpoint
                && run.cloud.as_ref().unwrap().phase == CloudPhase::Training
        );
        let body = req_body_json(reqs.recv().unwrap());
        assert_eq!(
            (
                &body["width"],
                &body["height"],
                &body["memory_channels"],
                &body["bptt_steps"],
                &body["self_forcing_prob"],
                &body["terminal_oversample"],
                &body["cache_ram"],
                &body["flip_augment"],
                &body["vae_id"],
                &body["compute"]["connection_id"]
            ),
            (
                &serde_json::json!(128),
                &serde_json::json!(72),
                &serde_json::json!(32),
                &serde_json::json!(4),
                &serde_json::json!(0.5),
                &serde_json::json!(4),
                &serde_json::json!(true),
                &serde_json::json!(true),
                &serde_json::json!("vae_128"),
                &serde_json::json!("cc_4d2a")
            )
        );

        let sess = api
            .world_create_session(&CreateWorldSession {
                model_id: String::new(),
                run_id: Some("wrun_wide".into()),
                checkpoint: Some("best".into()),
                init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
                denoise_steps: Some(4),
                solver: Some(WorldOdeSolver::Midpoint),
                seed: 7,
                format: WorldStepFormat::Url,
            })
            .unwrap();
        assert_eq!(
            (sess.width, sess.height, sess.memory_channels, sess.latent_space),
            (Some(128), Some(72), 32, true)
        );
        let sbody = req_body_json(reqs.recv().unwrap());
        assert_eq!(
            (&sbody["run_id"], &sbody["checkpoint"]),
            (&serde_json::json!("wrun_wide"), &serde_json::json!("best"))
        );
    }
}
