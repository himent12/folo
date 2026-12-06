//! Pure Neural Dream Mode:
//! seeds the world model with initial real game frame(s), then imagines `--steps` purely inside
//! the neural world model driven by autonomous MPC (`WorldPlanner`), a deterministic scripted
//! action pattern, or sticky random actions. Exports a PNG contact sheet, `dream_report.json`, and
//! an optional self-contained interactive HTML5 dream viewer.

use std::path::PathBuf;
use std::time::Instant;

use folo_data::{
    Image, Rng, mix_seed,
    world::{Action, ActionSpace, Policy, PolicyKind, ScriptedPolicy},
};
use folo_world::{Result, RolloutEngine, WorldActionConfig, WorldError, WorldModel, WorldPlanner};
use serde::{Deserialize, Serialize};

use crate::args::{DreamArgs, DreamControl};
use crate::games::{find_game, format_action};
use crate::model_io::{LoadedModelInfo, load_any_world_model, resolve_device};
use crate::rollout_util::{init_rollout_state, step_rollout_state};
use crate::viewer::{DreamViewerFrame, write_contact_sheet, write_dream_html};

/// Structured JSON summary written to `<out>/dream_report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamReport {
    pub game: String,
    pub category: String,
    pub model_info: LoadedModelInfo,
    pub control: DreamControl,
    pub seed_frames: usize,
    pub dream_steps: usize,
    pub predicted_cumulative_reward: f32,
    pub final_survival_prob: f32,
    pub fps: f64,
    pub duration_s: f64,
    pub contact_sheet: PathBuf,
    pub html_viewer: Option<PathBuf>,
}

fn deterministic_pattern_action(space: &ActionSpace, step: usize) -> Action {
    match space {
        ActionSpace::Discrete { names } => {
            let n = names.len().max(1);
            // Hold each action for 3 steps so imagined trajectories show sustained motion.
            let idx = if n > 1 { 1 + ((step / 3) % (n - 1)) } else { 0 };
            Action::Discrete(idx as u32)
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let phase = (step as f32) * 0.35;
            let vals: Vec<f32> = (0..*dim)
                .map(|d| {
                    let wave = if d == 0 { phase.sin() * 0.7 } else { 0.65 };
                    let mid = 0.5 * (low[d] + high[d]);
                    let half = 0.5 * (high[d] - low[d]);
                    (mid + wave * half).clamp(low[d], high[d])
                })
                .collect();
            Action::Continuous(vals)
        }
    }
}

/// Run pure neural dream imagination rollout from seeded real frame(s).
pub fn run_dream(args: &DreamArgs) -> Result<DreamReport> {
    if args.steps == 0 {
        return Err(WorldError::Invalid("dream requires --steps >= 1".into()));
    }
    let spec = find_game(&args.game)?;
    let device = resolve_device(args.device)?;
    let sample_cfg = args.sampling.to_sample_config()?;
    let (model, info) = load_any_world_model(&args.model, args.vae.as_deref(), device)?;

    let inferred_continuous = match args.continuous {
        Some(c) => Some(c),
        None => Some(model.config().action.is_continuous()),
    };
    let resolution = info.image_size;
    let seed_len = info.context_len.max(1);

    let mut env = spec.make_env(Some(resolution), seed_len + 4, inferred_continuous)?;
    let action_space = env.action_space();
    let env_act_cfg = WorldActionConfig::from_action_space(&action_space)?;
    if env_act_cfg != model.config().action {
        return Err(WorldError::Invalid(format!(
            "game action space {env_act_cfg:?} does not match loaded model action config {:?}",
            model.config().action
        )));
    }

    // Collect `seed_len` real initial frames + transitions using the game's expert policy.
    let ep_seed = mix_seed(&[args.seed, 0xD8EA_3001]);
    let init = env.reset(ep_seed);
    let mut seed_frames: Vec<Image> = Vec::with_capacity(seed_len);
    let mut seed_actions: Vec<Action> = Vec::with_capacity(seed_len.saturating_sub(1));
    seed_frames.push(init.frame.clone());
    let mut info_state = init.info;
    let mut expert = ScriptedPolicy::new(PolicyKind::Expert);
    expert.reset();
    let mut seed_rng = Rng::derive(&[ep_seed, 0x5EED_0001]);

    let mut viewer_frames: Vec<DreamViewerFrame> = Vec::with_capacity(seed_len + args.steps);
    let mut sheet_frames: Vec<Image> = Vec::with_capacity(seed_len + args.steps);
    viewer_frames.push(DreamViewerFrame {
        step: 0,
        is_seed: true,
        action_label: "seed".into(),
        frame: init.frame.clone(),
        pred_reward: None,
        done_prob: None,
        cumulative_pred_reward: 0.0,
    });
    sheet_frames.push(init.frame);

    for s in 1..seed_len {
        let act = expert.act(spec.name, &action_space, &info_state, &mut seed_rng);
        let out = env.step(&act);
        seed_actions.push(act.clone());
        seed_frames.push(out.frame.clone());
        viewer_frames.push(DreamViewerFrame {
            step: s,
            is_seed: true,
            action_label: format_action(&act, &action_space),
            frame: out.frame.clone(),
            pred_reward: Some(out.reward),
            done_prob: Some(if out.done.is_done() { 1.0 } else { 0.0 }),
            cumulative_pred_reward: 0.0,
        });
        sheet_frames.push(out.frame);
        info_state = out.info;
        if out.done.is_done() {
            break;
        }
    }

    println!(
        "=== FOLO World Game Player: DREAM (Pure Neural Imagination) ===\n  game={} ({}) | model={} ({}/{}) | control={} | seed_frames={} | dream_steps={} | device={:?}",
        spec.name,
        spec.category.label(),
        info.arch,
        info.backbone.as_str(),
        info.mode.as_str(),
        args.control.as_str(),
        seed_frames.len(),
        args.steps,
        device
    );

    let mut cum_pred_reward = 0.0f32;
    let mut survival_prob = 1.0f32;
    let t0 = Instant::now();

    match args.control {
        DreamControl::Mpc => {
            let planner_cfg = spec.planner_config(
                &action_space,
                args.planner.planner,
                args.planner.horizon,
                args.planner.branches,
                args.planner.beam_width,
                args.planner.iterations,
                args.planner.discount,
                args.planner.terminal_penalty,
                args.seed,
            )?;
            let mut planner = WorldPlanner::new(model, sample_cfg, action_space.clone(), planner_cfg)?;
            let mut state =
                init_rollout_state(planner.engine().model(), &seed_frames, &seed_actions, args.seed)?;
            for step_i in 0..args.steps {
                let plan = planner.plan_from_state(&state)?;
                let decoded =
                    step_rollout_state(planner.engine().model(), &mut state, &plan.best_action, &sample_cfg)?;
                if let Some(r) = decoded.reward {
                    cum_pred_reward += r;
                }
                if let Some(dp) = decoded.done_prob {
                    survival_prob *= (1.0 - dp).clamp(0.0, 1.0);
                }
                sheet_frames.push(decoded.frame.clone());
                viewer_frames.push(DreamViewerFrame {
                    step: seed_frames.len() + step_i,
                    is_seed: false,
                    action_label: format_action(&plan.best_action, &action_space),
                    frame: decoded.frame,
                    pred_reward: decoded.reward,
                    done_prob: decoded.done_prob,
                    cumulative_pred_reward: cum_pred_reward,
                });
            }
        }
        DreamControl::Scripted | DreamControl::Random => {
            let mut engine = RolloutEngine::new(model, sample_cfg, args.seed)?;
            engine.reset_frames_with_actions(&seed_frames, &seed_actions, Some(args.seed))?;
            let mut rand_pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.35 });
            rand_pol.reset();
            let mut rand_rng = Rng::derive(&[args.seed, 0xD8EA_0042]);
            for step_i in 0..args.steps {
                let act = if args.control == DreamControl::Scripted {
                    deterministic_pattern_action(&action_space, step_i)
                } else {
                    rand_pol.act(spec.name, &action_space, &info_state, &mut rand_rng)
                };
                let step = engine.step(&act)?;
                let img = step.frame_image()?;
                let rew = step.reward()?;
                let dp = step.done_prob().ok().flatten();
                if let Some(r) = rew {
                    cum_pred_reward += r;
                }
                if let Some(p) = dp {
                    survival_prob *= (1.0 - p).clamp(0.0, 1.0);
                }
                sheet_frames.push(img.clone());
                viewer_frames.push(DreamViewerFrame {
                    step: seed_frames.len() + step_i,
                    is_seed: false,
                    action_label: format_action(&act, &action_space),
                    frame: img,
                    pred_reward: rew,
                    done_prob: dp,
                    cumulative_pred_reward: cum_pred_reward,
                });
            }
        }
    }

    let duration_s = t0.elapsed().as_secs_f64();
    let fps = if duration_s > 1e-9 { (args.steps as f64) / duration_s } else { 0.0 };

    std::fs::create_dir_all(&args.out)?;
    let sheet_path = args.sheet_out.clone().unwrap_or_else(|| args.out.join("dream_sheet.png"));
    write_contact_sheet(&sheet_frames, 8, &sheet_path)?;

    if let Some(ref html_path) = args.html_out {
        let title = format!("FOLO Neural Dream — {}", spec.title);
        let subtitle = format!(
            "{} ({}) | {} ({}/{}) | control={} | {:.1} FPS | pred return {:+.2}",
            spec.name,
            spec.category.label(),
            info.arch,
            info.backbone.as_str(),
            info.mode.as_str(),
            args.control.as_str(),
            fps,
            cum_pred_reward
        );
        write_dream_html(html_path, &title, &subtitle, &viewer_frames)?;
        println!("   Saved interactive HTML5 dream viewer -> {}", html_path.display());
    }

    let report = DreamReport {
        game: spec.name.into(),
        category: spec.category.label().into(),
        model_info: info,
        control: args.control,
        seed_frames: seed_frames.len(),
        dream_steps: args.steps,
        predicted_cumulative_reward: cum_pred_reward,
        final_survival_prob: survival_prob,
        fps,
        duration_s,
        contact_sheet: sheet_path.clone(),
        html_viewer: args.html_out.clone(),
    };
    let report_path = args.out.join("dream_report.json");
    let report_json =
        serde_json::to_string_pretty(&report).map_err(|e| WorldError::Invalid(e.to_string()))?;
    std::fs::write(&report_path, report_json)?;

    println!(
        "   Dreamed {} steps in {:.2}s ({:.1} FPS) | pred return={:+.2} | survival={:.1}%\n   Contact sheet -> {} | Report -> {}",
        args.steps,
        duration_s,
        fps,
        cum_pred_reward,
        survival_prob * 100.0,
        sheet_path.display(),
        report_path.display()
    );

    Ok(report)
}
