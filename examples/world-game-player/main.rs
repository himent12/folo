//! Flagship 2D & 3D Game-Playing World Model runner (`world-game-player`).
//!
//! Trains, evaluates, autonomously plays (GPU MPC via `WorldPlanner`), dreams, and visualizes FOLO
//! World Models across all 9 built-in 2D & 3D games (`arena`, `breakout`, `pong`, `snake`,
//! `shooter`, `pacman`, `fps3d`, `flight3d`, `racer3d`).
//!
//! Run from the repository root:
//! ```sh
//! cargo run --release -p folo-world --example world-game-player -- games
//! cargo run --release -p folo-world --example world-game-player -- demo --game pong --out runs/pong
//! ```

mod args;
mod cli_types;
mod dit_batch;
mod dit_train;
mod dream;
mod games;
mod model_io;
mod play;
mod rollout_util;
mod train;
mod viewer;

use folo_world::Result;

use args::{Command, DemoArgs, DreamArgs, PlayArgs, parse_args, usage_text};
use dream::run_dream;
use games::GAME_SPECS;
use play::run_play;
use train::run_train;

fn print_games() {
    println!("Supported 2D & 3D Games ({}):\n", GAME_SPECS.len());
    println!(
        "{:<10} {:<10} {:<9} {:<11} {:<11} DESCRIPTION",
        "GAME", "CATEGORY", "RES", "ACTIONS", "PLANNER"
    );
    println!("{}", "-".repeat(92));
    for spec in &GAME_SPECS {
        let act = if spec.default_continuous { "continuous" } else { "discrete" };
        let planner = format!("{:?}", spec.default_planner);
        println!(
            "{:<10} {:<10} {:>3}x{:<5} {:<11} {:<11} {}",
            spec.name,
            spec.category.label(),
            spec.default_resolution[0],
            spec.default_resolution[1],
            act,
            planner,
            spec.summary,
        );
    }
}

fn run_demo(args: &DemoArgs) -> Result<()> {
    let train_report = run_train(&args.train)?;
    let play_args = PlayArgs {
        model: train_report.model_path.clone(),
        vae: train_report.vae_path.clone(),
        game: args.train.game.clone(),
        continuous: args.train.continuous,
        planner: args.planner,
        steps: args.play_steps,
        episodes: args.play_episodes,
        seed: args.train.seed,
        device: args.train.device,
        sampling: args.sampling,
        out: args.train.out.clone(),
        html_out: Some(args.train.out.join("play_replay.html")),
    };
    let _play_report = run_play(&play_args)?;

    let dream_args = DreamArgs {
        model: train_report.model_path,
        vae: train_report.vae_path,
        game: args.train.game.clone(),
        continuous: args.train.continuous,
        control: args.dream_control,
        planner: args.planner,
        steps: args.dream_steps,
        seed: args.train.seed,
        device: args.train.device,
        sampling: args.sampling,
        out: args.train.out.clone(),
        html_out: Some(args.train.out.join("dream_viewer.html")),
        sheet_out: Some(args.train.out.join("dream_sheet.png")),
    };
    let _dream_report = run_dream(&dream_args)?;
    Ok(())
}

fn run_cli(raw_args: &[String]) -> Result<()> {
    match parse_args(raw_args)? {
        Command::Help => {
            println!("{}", usage_text());
            Ok(())
        }
        Command::ListGames => {
            print_games();
            Ok(())
        }
        Command::Train(cfg) => {
            run_train(&cfg)?;
            Ok(())
        }
        Command::Play(cfg) => {
            run_play(&cfg)?;
            Ok(())
        }
        Command::Dream(cfg) => {
            run_dream(&cfg)?;
            Ok(())
        }
        Command::Demo(cfg) => run_demo(&cfg),
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run_cli(&raw) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use args::{Backbone, DeviceChoice, DreamControl, ModelMode, ModelSize, PlannerChoice, TrainArgs};
    use folo_data::world::{Policy, ScriptedPolicy};
    use folo_test_support::TestDir;
    use games::{GAME_NAMES, find_game};

    fn to_strings(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn all_nine_games_construct_envs_policies_and_planners() {
        assert_eq!(GAME_NAMES.len(), 9);
        assert_eq!(GAME_SPECS.len(), 9);
        for &name in &GAME_NAMES {
            let spec = find_game(name).expect("registered game");
            assert_eq!(spec.name, name);
            let mut env = spec.make_env(Some([32, 32]), 8, None).expect("make_env");
            let space = env.action_space();
            let init = env.reset(7);
            assert_eq!(init.frame.width, 32);
            assert_eq!(init.frame.height, 32);

            let mut policy = ScriptedPolicy::new(spec.data_policy());
            policy.reset();
            let mut rng = folo_data::Rng::new(11);
            let act = policy.act(name, &space, &init.info, &mut rng);
            let out = env.step(&act);
            assert_eq!(out.frame.width, 32);
            assert!(!games::format_action(&act, &space).is_empty());

            let planner_cfg = spec
                .planner_config(&space, PlannerChoice::Auto, Some(2), None, Some(2), Some(1), 0.99, None, 1)
                .expect("valid default planner config");
            planner_cfg.validate(&space).expect("planner config validates");
        }
    }

    #[test]
    fn cli_parses_train_play_dream_and_demo() {
        match parse_args(&to_strings(&[
            "train",
            "--game",
            "racer3d",
            "--mode",
            "latent",
            "--backbone",
            "dit",
            "--size",
            "tiny",
            "--width",
            "64",
            "--height",
            "64",
            "--episodes",
            "4",
            "--epochs",
            "2",
            "--vae-epochs",
            "2",
            "--bptt",
            "2",
            "--self-forcing",
            "0.2",
            "--amp",
            "--device",
            "cpu",
            "--seed",
            "9",
        ]))
        .expect("parse train")
        {
            Command::Train(t) => {
                assert_eq!(t.game, "racer3d");
                assert_eq!(t.mode, ModelMode::Latent);
                assert_eq!(t.backbone, Backbone::Dit);
                assert_eq!(t.size, ModelSize::Tiny);
                assert_eq!(t.width, Some(64));
                assert_eq!(t.height, Some(64));
                assert_eq!(t.bptt, 2);
                assert!(t.amp);
                assert_eq!(t.device, DeviceChoice::Cpu);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        match parse_args(&to_strings(&[
            "play",
            "--game",
            "pong",
            "--model",
            "m.folo",
            "--planner",
            "beam",
            "--horizon",
            "3",
            "--beam-width",
            "4",
            "--steps",
            "12",
            "--episodes",
            "2",
            "--html-out",
            "out.html",
        ]))
        .expect("parse play")
        {
            Command::Play(p) => {
                assert_eq!(p.game, "pong");
                assert_eq!(p.planner.planner, PlannerChoice::BeamSearch);
                assert_eq!(p.planner.horizon, Some(3));
                assert_eq!(p.planner.beam_width, Some(4));
                assert_eq!(p.steps, 12);
                assert_eq!(p.episodes, 2);
                assert!(p.html_out.is_some());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        match parse_args(&to_strings(&[
            "dream",
            "--game",
            "fps3d",
            "--model",
            "m.folo",
            "--control",
            "scripted",
            "--steps",
            "10",
            "--solver",
            "heun",
            "--ode-steps",
            "2",
            "--deterministic-init",
        ]))
        .expect("parse dream")
        {
            Command::Dream(d) => {
                assert_eq!(d.game, "fps3d");
                assert_eq!(d.control, DreamControl::Scripted);
                assert_eq!(d.steps, 10);
                assert!(d.sampling.deterministic_init);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        match parse_args(&to_strings(&[
            "all-in-one",
            "--game",
            "snake",
            "--planner",
            "mppi",
            "--play-steps",
            "8",
            "--dream-steps",
            "6",
        ]))
        .expect("parse all-in-one")
        {
            Command::Demo(demo) => {
                assert_eq!(demo.train.game, "snake");
                assert_eq!(demo.planner.planner, PlannerChoice::Mppi);
                assert_eq!(demo.play_steps, 8);
                assert_eq!(demo.dream_steps, 6);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        assert!(parse_args(&to_strings(&["train", "--bogus"])).is_err());
    }

    #[test]
    fn smoke_2d_pong_pixel_unet_train_play_dream_and_html() {
        let dir = TestDir::new("wgp-pong-2d");
        let demo = DemoArgs {
            train: TrainArgs {
                game: "pong".into(),
                mode: ModelMode::Pixel,
                backbone: Backbone::Unet,
                size: ModelSize::Tiny,
                width: Some(32),
                height: Some(32),
                episodes: 2,
                val_episodes: 1,
                episode_len: Some(6),
                context_len: 2,
                memory_channels: 8,
                patch_size: None,
                continuous: Some(false),
                vae_epochs: 1,
                epochs: 1,
                batch_size: 4,
                lr: 1e-3,
                bptt: 1,
                self_forcing: 0.0,
                amp: false,
                device: DeviceChoice::Cpu,
                out: dir.path().to_path_buf(),
                seed: 7,
            },
            planner: args::PlannerArgs {
                planner: PlannerChoice::Exhaustive,
                horizon: Some(2),
                branches: Some(16),
                beam_width: None,
                iterations: None,
                discount: 0.99,
                terminal_penalty: Some(1.0),
            },
            play_steps: 4,
            play_episodes: 1,
            dream_steps: 4,
            dream_control: DreamControl::Mpc,
            sampling: args::SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
        };
        run_demo(&demo).expect("2D pong demo succeeds");

        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("summary.json")).unwrap()).unwrap();
        assert_eq!(summary["game"], "pong");
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("play_report.json")).unwrap())
                .unwrap();
        assert_eq!(report["game"], "pong");
        assert_eq!(report["mpc"]["episodes"], 1);
        let play_html = std::fs::read_to_string(dir.path().join("play_replay.html")).unwrap();
        assert!(play_html.contains("<!doctype html>") && play_html.contains("data:image/png;base64,"));
        assert!(play_html.contains("<svg"));
        let dream_html = std::fs::read_to_string(dir.path().join("dream_viewer.html")).unwrap();
        assert!(dream_html.contains("PURE NEURAL DREAM") && dream_html.contains("data:image/png;base64,"));
        assert!(dir.path().join("dream_sheet.png").metadata().unwrap().len() > 100);
    }

    #[test]
    fn smoke_3d_racer3d_latent_dit_continuous_cem_play_and_dream() {
        let dir = TestDir::new("wgp-racer3d-3d");
        let demo = DemoArgs {
            train: TrainArgs {
                game: "racer3d".into(),
                mode: ModelMode::Latent,
                backbone: Backbone::Dit,
                size: ModelSize::Tiny,
                width: Some(32),
                height: Some(32),
                episodes: 2,
                val_episodes: 1,
                episode_len: Some(6),
                context_len: 2,
                memory_channels: 8,
                patch_size: Some(2),
                continuous: Some(true),
                vae_epochs: 1,
                epochs: 1,
                batch_size: 4,
                lr: 1e-3,
                bptt: 2,
                self_forcing: 0.25,
                amp: false,
                device: DeviceChoice::Cpu,
                out: dir.path().to_path_buf(),
                seed: 13,
            },
            planner: args::PlannerArgs {
                planner: PlannerChoice::Cem,
                horizon: Some(2),
                branches: Some(4),
                beam_width: None,
                iterations: Some(1),
                discount: 0.99,
                terminal_penalty: Some(1.0),
            },
            play_steps: 3,
            play_episodes: 1,
            dream_steps: 3,
            dream_control: DreamControl::Scripted,
            sampling: args::SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
        };
        run_demo(&demo).expect("3D racer3d latent DiT demo succeeds");

        assert!(dir.path().join("vae.folo").exists());
        assert!(dir.path().join("model.folo").exists());
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("summary.json")).unwrap()).unwrap();
        assert_eq!(summary["game"], "racer3d");
        assert_eq!(summary["mode"], "latent");
        assert_eq!(summary["backbone"], "dit");
        assert_eq!(summary["continuous_actions"], true);
        let play_html = std::fs::read_to_string(dir.path().join("play_replay.html")).unwrap();
        assert!(play_html.contains("3D Circuit Racer") && play_html.contains("data:image/png;base64,"));
        let dream_report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("dream_report.json")).unwrap())
                .unwrap();
        assert_eq!(dream_report["dream_steps"], 3);
    }
}
