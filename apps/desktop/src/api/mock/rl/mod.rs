//! Deterministic in-process mock reinforcement-learning store for `MockBackend`:
//! coding agents (Claude Code, Codex, Antigravity), base models, agent-generated environments
//! with PNG previews, live simulated RL runs (`runs.rs`), and policies.

mod runs;
mod seed;

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use crate::api::time;
use crate::api::*;
use crate::synth::{Rng, hash};

use super::{ensure, err};
use seed::{default_discrete_actions, seed_rl_inner};

pub(super) struct MockRlRunEntry {
    pub(super) run: RlRun,
    pub(super) metrics: RlRunMetrics,
    pub(super) subscribers: Vec<Sender<RlEvent>>,
    pub(super) stop_flag: Arc<AtomicBool>,
}

pub(super) struct MockRlInner {
    pub(super) agents: Vec<LabelAgent>,
    pub(super) base_models: Vec<RlBaseModel>,
    pub(super) envs: Vec<RlEnv>,
    pub(super) runs: Vec<MockRlRunEntry>,
    pub(super) policies: Vec<RlPolicy>,
    pub(super) seq: u64,
}

impl MockRlInner {
    pub(super) fn base_model(&self, id: &str) -> ApiResult<&RlBaseModel> {
        self.base_models
            .iter()
            .find(|m| m.id == id)
            .ok_or_else(|| err("base_model_not_found", format!("No RL base model '{id}'")))
    }

    pub(super) fn env(&self, id: &str) -> ApiResult<&RlEnv> {
        self.envs.iter().find(|e| e.id == id).ok_or_else(|| err("env_not_found", format!("No RL env '{id}'")))
    }

    pub(super) fn run_entry(&self, id: &str) -> ApiResult<&MockRlRunEntry> {
        self.runs
            .iter()
            .find(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No RL run '{id}'")))
    }

    pub(super) fn run_entry_mut(&mut self, id: &str) -> ApiResult<&mut MockRlRunEntry> {
        self.runs
            .iter_mut()
            .find(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No RL run '{id}'")))
    }
}

pub(super) struct MockRl {
    pub(super) inner: Mutex<MockRlInner>,
    pub(super) frozen: bool,
}

impl MockRl {
    pub(super) fn new(frozen: bool) -> Arc<Self> {
        Arc::new(Self { inner: Mutex::new(seed_rl_inner()), frozen })
    }

    pub(super) fn agents(&self) -> ApiResult<Vec<LabelAgent>> {
        Ok(self.inner.lock().unwrap().agents.clone())
    }

    pub(super) fn base_models(&self, empty: bool) -> ApiResult<Vec<RlBaseModel>> {
        if empty {
            return Ok(Vec::new());
        }
        Ok(self.inner.lock().unwrap().base_models.clone())
    }

    pub(super) fn register_base_model(&self, req: &RegisterRlBaseModel, now: i64) -> ApiResult<RlBaseModel> {
        let path = req.path.trim();
        ensure!(!path.is_empty(), err("invalid_body", "Weights path cannot be empty"));
        let mut g = self.inner.lock().unwrap();
        g.seq += 1;
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("custom-omni");
        let name = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(stem);
        let source_id = format!("om_{:04x}", (hash(path) ^ g.seq) & 0xFFFF);
        let model = RlBaseModel {
            id: format!("omni:{source_id}"),
            source_id,
            kind: RlBaseModelKind::Omni,
            name: name.into(),
            arch: "folo-omni-n".into(),
            classes: vec!["agent".into(), "target".into()],
            resolution: [64, 64],
            action_space: Some(default_discrete_actions()),
            predict_reward_done: true,
            size_bytes: 16_000_000,
            created: time::format(now),
            path: Some(path.into()),
            ready_for_direct_rl: true,
        };
        g.base_models.insert(0, model.clone());
        Ok(model)
    }

    pub(super) fn envs(&self, empty: bool) -> ApiResult<Vec<RlEnv>> {
        if empty {
            return Ok(Vec::new());
        }
        Ok(self.inner.lock().unwrap().envs.clone())
    }

    pub(super) fn generate_envs(
        &self,
        req: &GenerateRlEnvsRequest,
        now: i64,
    ) -> ApiResult<GenerateRlEnvsResponse> {
        ensure!((1..=16).contains(&req.count), err("invalid_body", "Count must be between 1 and 16"));
        let mut g = self.inner.lock().unwrap();
        let base = g.base_model(&req.base_model_id)?.clone();
        let spread = req.difficulty_spread.as_deref().unwrap_or("curriculum");
        let tiers = match spread {
            "adversarial" => [
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
            ],
            "balanced" => [
                RlEnvDifficulty::Medium,
                RlEnvDifficulty::Medium,
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Easy,
            ],
            _ => [
                RlEnvDifficulty::Easy,
                RlEnvDifficulty::Medium,
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
            ],
        };
        let templates = [
            ("Target Pursuit", "Smooth target tracking with clear sightlines and sparse obstacles."),
            ("Occluded Intercept", "Moving blockers periodically break line-of-sight to the goal."),
            ("Chokepoint Gauntlet", "Narrow passages with rhythmic hazards requiring lookahead."),
            ("Decoy Shift Stress", "Adversarial distractors and abrupt velocity reversals."),
            ("Multi-Goal Relay", "Sequential waypoints rewarding efficient path chaining."),
            ("Drift Recovery", "Momentum perturbations testing closed-loop stabilization."),
        ];
        let goal_text = req.goal.trim();
        let goal_opt = (!goal_text.is_empty()).then(|| goal_text.to_string());
        let resolution = req.resolution.unwrap_or([64, 64]);
        let action_space =
            req.action_space.clone().or(base.action_space.clone()).unwrap_or_else(default_discrete_actions);
        let classes = if base.classes.is_empty() {
            vec!["agent".into(), "target".into(), "hazard".into()]
        } else {
            base.classes.clone()
        };
        let created = time::format(now);
        let mut generated = Vec::with_capacity(req.count as usize);
        for i in 0..req.count as usize {
            g.seq += 1;
            let diff = tiers[i % tiers.len()];
            let (title, desc) = templates[(i + g.seq as usize) % templates.len()];
            let id = format!("rlenv_{:04x}", (hash(&base.id) ^ hash(title) ^ g.seq) & 0xFFFF);
            let env = RlEnv {
                id: id.clone(),
                name: format!("{title} #{}", i + 1),
                description: match &goal_opt {
                    Some(gl) => format!("{desc} Tailored for: {gl}."),
                    None => desc.into(),
                },
                source: RlEnvSource::Agent,
                difficulty: diff,
                base_model_id: Some(base.id.clone()),
                base_model_kind: Some(base.kind),
                rationale: Some(format!(
                    "{} tier stage calibrated for {} ({}) with {} classes.",
                    diff.label(),
                    base.name,
                    base.arch,
                    classes.len()
                )),
                goal: goal_opt.clone(),
                generated_by: Some(RlEnvGenerator {
                    agent: req.agent,
                    model: req.model.clone(),
                    effort: req.effort,
                }),
                resolution,
                fps: 15.0,
                max_steps: 100 + (i as u32 % 4) * 30,
                action_space: action_space.clone(),
                classes: classes.clone(),
                objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
                spec: Some(serde_json::json!({
                    "template": title.to_lowercase().replace(' ', "_"),
                    "difficulty": diff.as_str(),
                    "stage": i + 1,
                    "seed": 42 + g.seq,
                })),
                preview_url: format!("/api/rl/envs/{id}/preview"),
                created: created.clone(),
            };
            g.envs.insert(i, env.clone());
            generated.push(env);
        }
        let rationale = format!(
            "Synthesized {} {} environments via {} for {} ({}).",
            req.count,
            spread,
            req.agent.display_name(),
            base.name,
            base.arch
        );
        Ok(GenerateRlEnvsResponse {
            envs: generated,
            rationale: Some(rationale),
            usage: LabelUsage {
                calls: 1,
                input_tokens: 2_450 + u64::from(req.count) * 320,
                cached_input_tokens: 640,
                output_tokens: 980 + u64::from(req.count) * 410,
                cost_usd: Some(0.018 + f64::from(req.count) * 0.004),
            },
        })
    }

    pub(super) fn delete_env(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let pos = g
            .envs
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| err("env_not_found", format!("No RL env '{id}'")))?;
        ensure!(
            g.envs[pos].source != RlEnvSource::Builtin,
            err("invalid_action", "Built-in RL environments cannot be deleted")
        );
        g.envs.remove(pos);
        Ok(())
    }

    pub(super) fn env_preview(&self, id: &str, seed: u64) -> ApiResult<Vec<u8>> {
        let env = self.inner.lock().unwrap().env(id)?.clone();
        let (w, h) = (64i64, 64i64);
        let mut rng = Rng::new(hash(&env.id) ^ seed.wrapping_mul(0x9E37_79B9));
        let bg = match env.difficulty {
            RlEnvDifficulty::Easy => [20u8, 32, 44],
            RlEnvDifficulty::Medium => [26, 28, 46],
            RlEnvDifficulty::Hard => [38, 24, 40],
            RlEnvDifficulty::Adversarial => [44, 20, 28],
        };
        let mut img = folo_data::Image::new(w as u32, h as u32, bg);
        let grid = [bg[0].saturating_add(14), bg[1].saturating_add(14), bg[2].saturating_add(16)];
        for x in (8..w).step_by(16) {
            img.fill_rect(x, 0, x + 1, h, grid);
        }
        for y in (8..h).step_by(16) {
            img.fill_rect(0, y, w, y + 1, grid);
        }
        let border = [bg[0].saturating_add(36), bg[1].saturating_add(40), bg[2].saturating_add(48)];
        img.fill_rect(0, 0, w, 2, border);
        img.fill_rect(0, h - 2, w, h, border);
        img.fill_rect(0, 0, 2, h, border);
        img.fill_rect(w - 2, 0, w, h, border);
        let hazards = match env.difficulty {
            RlEnvDifficulty::Easy => 2,
            RlEnvDifficulty::Medium => 3,
            RlEnvDifficulty::Hard => 5,
            RlEnvDifficulty::Adversarial => 7,
        };
        for _ in 0..hazards {
            let hx = 6 + i64::from(rng.below((w - 18) as u32));
            let hy = 6 + i64::from(rng.below((h - 18) as u32));
            img.fill_rect(hx, hy, hx + 8, hy + 8, [224, 78, 86]);
        }
        let tx = 8 + i64::from(rng.below((w - 20) as u32));
        let ty = 8 + i64::from(rng.below((h - 20) as u32));
        img.fill_rect(tx, ty, tx + 9, ty + 9, [64, 214, 148]);
        let ax = 6 + i64::from(rng.below((w - 18) as u32));
        let ay = 6 + i64::from(rng.below((h - 18) as u32));
        img.fill_rect(ax, ay, ax + 8, ay + 8, [74, 184, 255]);
        folo_data::encode(&img, folo_data::ImageFormat::Png)
            .map_err(|e| err("internal", format!("Could not encode RL preview PNG: {e}")))
    }

    pub(super) fn policies(&self, empty: bool) -> ApiResult<Vec<RlPolicy>> {
        if empty {
            return Ok(Vec::new());
        }
        Ok(self.inner.lock().unwrap().policies.clone())
    }

    pub(super) fn delete_policy(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let pos = g
            .policies
            .iter()
            .position(|p| p.id == id)
            .ok_or_else(|| err("policy_not_found", format!("No RL policy '{id}'")))?;
        g.policies.remove(pos);
        g.base_models.retain(|m| m.source_id != id || m.kind != RlBaseModelKind::OmniRl);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use crate::api::mock::MockBackend;
    use crate::api::*;

    #[test]
    fn mock_rl_flow_agents_base_models_generate_preview_run_and_policies() {
        let api = MockBackend::new(4200, false);
        assert!(api.system().unwrap().features.iter().any(|f| f == FEATURE_RL));

        let agents = api.rl_agents().unwrap();
        assert_eq!(agents.len(), 3);
        assert!(agents.iter().all(|a| a.available));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Claude));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Codex));
        assert!(agents.iter().any(|a| a.id == LabelAgentId::Antigravity));

        let bases = api.rl_base_models().unwrap();
        assert!(bases.iter().any(|m| m.kind == RlBaseModelKind::Detect));
        assert!(bases.iter().any(|m| m.kind == RlBaseModelKind::World));
        assert!(bases.iter().any(|m| m.kind == RlBaseModelKind::Omni));

        let generated = api
            .generate_rl_envs(&GenerateRlEnvsRequest {
                agent: LabelAgentId::Antigravity,
                model: Some("gemini-4-neon".into()),
                effort: Some(LabelEffort::High),
                fast: None,
                base_model_id: "omni:om_arena_n".into(),
                goal: "avoid moving hazards".into(),
                count: 3,
                difficulty_spread: Some("curriculum".into()),
                resolution: None,
                action_space: None,
            })
            .unwrap();
        assert_eq!(generated.envs.len(), 3);
        assert!(generated.rationale.is_some());
        assert!(generated.usage.calls >= 1);

        let env_id = generated.envs[0].id.clone();
        let png = api.rl_env_preview(&env_id, 42).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded = image::load_from_memory(&png).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (64, 64));

        let run = api
            .create_rl_run(&RlRunConfig {
                name: Some("test-rl".into()),
                base_model_id: "omni:om_arena_n".into(),
                env_ids: vec![env_id.clone()],
                preset: RlPreset::Fast,
                iterations: 4,
                episodes_per_env: 2,
                dyna_rounds: 1,
                horizon: 4,
                batch_size: 8,
                adapt_epochs: 1,
                device: "auto".into(),
                amp: false,
                ranked: false,
                seed: 42,
                objectives: Vec::new(),
            })
            .unwrap();
        let sub = api.rl_run_events(&run.id).unwrap();
        let mut saw_iter = false;
        let mut policy_id = None;
        for _ in 0..64 {
            match sub.recv_timeout(Duration::from_secs(5)) {
                Ok(RlEvent::Iteration(_)) => saw_iter = true,
                Ok(RlEvent::Done(done)) => {
                    policy_id = done.policy_id;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(saw_iter, "expected iteration SSE events");
        let pid = policy_id.expect("expected policy created on RL run completion");
        let policies = api.rl_policies().unwrap();
        assert!(policies.iter().any(|p| p.id == pid));
        let final_run = api.rl_run(&run.id).unwrap();
        assert_eq!(final_run.status, RlRunStatus::Done);
        assert_eq!(api.rl_run_metrics(&run.id).unwrap().iterations.len(), 4);

        api.delete_rl_policy(&pid).unwrap();
        assert!(!api.rl_policies().unwrap().iter().any(|p| p.id == pid));
        api.delete_rl_run(&run.id).unwrap();
        api.delete_rl_env(&env_id).unwrap();
    }

    #[test]
    fn mock_rl_rejects_mismatched_action_spaces_and_duplicate_envs() {
        let api = MockBackend::new(4200, true);
        let cfg = |base_model_id: &str, env_ids: &[&str]| RlRunConfig {
            name: None,
            base_model_id: base_model_id.into(),
            env_ids: env_ids.iter().map(|s| (*s).into()).collect(),
            preset: RlPreset::Fast,
            iterations: 2,
            episodes_per_env: 1,
            dyna_rounds: 1,
            horizon: 2,
            batch_size: 4,
            adapt_epochs: 0,
            device: "auto".into(),
            amp: false,
            ranked: false,
            seed: 42,
            objectives: Vec::new(),
        };

        // Mixing 5-way discrete arena and 3-way discrete breakout must be rejected.
        let mixed = api
            .create_rl_run(&cfg("omni:om_arena_n", &["builtin_arena_chase", "builtin_breakout_rally"]))
            .unwrap_err();
        assert_eq!(mixed.code, "invalid_config");

        // Duplicate env_ids must be rejected.
        let dup = api
            .create_rl_run(&cfg("omni:om_arena_n", &["builtin_arena_chase", "builtin_arena_chase"]))
            .unwrap_err();
        assert_eq!(dup.code, "invalid_config");

        // Base model with explicit 3-way discrete action space rejects 5-way env.
        let mismatch_base =
            api.create_rl_run(&cfg("world:wm_breakout", &["builtin_arena_chase"])).unwrap_err();
        assert_eq!(mismatch_base.code, "invalid_config");

        // Base model with explicit continuous action space rejects discrete env.
        let mismatch_cont = api.create_rl_run(&cfg("world:wm_drive", &["builtin_arena_chase"])).unwrap_err();
        assert_eq!(mismatch_cont.code, "invalid_config");

        // Same-arity discrete spaces with different/reordered names must be rejected (full equality).
        let up_down_env = api
            .generate_rl_envs(&GenerateRlEnvsRequest {
                agent: LabelAgentId::Codex,
                model: None,
                effort: None,
                fast: None,
                base_model_id: "detect:m_44c0".into(),
                goal: "vertical dodge".into(),
                count: 1,
                difficulty_spread: None,
                resolution: None,
                action_space: Some(WorldActionSpace::Discrete {
                    names: vec!["stay".into(), "up".into(), "down".into()],
                }),
            })
            .unwrap()
            .envs
            .remove(0);
        // `world:wm_breakout` declares ["stay", "left", "right"] != ["stay", "up", "down"].
        let mismatch_names =
            api.create_rl_run(&cfg("world:wm_breakout", &[up_down_env.id.as_str()])).unwrap_err();
        assert_eq!(mismatch_names.code, "invalid_config");
        // Mixing `builtin_breakout_rally` (["stay", "left", "right"]) with ["stay", "up", "down"].
        let mismatch_env_names = api
            .create_rl_run(&cfg("detect:m_44c0", &["builtin_breakout_rally", up_down_env.id.as_str()]))
            .unwrap_err();
        assert_eq!(mismatch_env_names.code, "invalid_config");

        // Compatible multi-env selection succeeds.
        assert!(
            api.create_rl_run(&cfg("omni:om_arena_n", &["builtin_arena_chase", "rlenv_evasion_01"])).is_ok()
        );
        // Base model with no explicit action space (detector) accepts any consistent env space.
        assert!(api.create_rl_run(&cfg("detect:m_44c0", &["builtin_breakout_rally"])).is_ok());
    }
}
