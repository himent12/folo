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
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_sota;
mod train;
mod value_io;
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

pub(crate) fn run_demo(args: &DemoArgs) -> Result<()> {
    // Pre-validate play/dream parameters before spending compute on training.
    if args.play_steps == 0 || args.play_episodes == 0 || args.dream_steps == 0 {
        return Err(folo_world::WorldError::Invalid(
            "demo requires --play-steps, --play-episodes, and --dream-steps all >= 1".into(),
        ));
    }
    args.sampling.to_sample_config()?;
    value_io::validate_value_weight(args.value_weight)?;
    if args.train.value_head
        && (!args.train.value_gamma.is_finite()
            || !args.planner.discount.is_finite()
            || (args.train.value_gamma - args.planner.discount).abs() > 1e-6)
    {
        return Err(folo_world::WorldError::Invalid(format!(
            "demo with --value-head requires --value-gamma ({}) to match planner --discount ({})",
            args.train.value_gamma, args.planner.discount
        )));
    }
    let spec = games::find_game(&args.train.game)?;
    let probe_res = [
        args.train.width.unwrap_or(spec.default_resolution[0]),
        args.train.height.unwrap_or(spec.default_resolution[1]),
    ];
    let probe_env = spec.make_env(Some(probe_res), args.play_steps, args.train.continuous)?;
    spec.planner_config(
        &probe_env.action_space(),
        args.planner.planner,
        args.planner.horizon,
        args.planner.branches,
        args.planner.beam_width,
        args.planner.iterations,
        args.planner.discount,
        args.planner.terminal_penalty,
        args.train.seed,
    )?;

    let train_report = run_train(&args.train)?;
    let play_args = PlayArgs {
        model: train_report.model_path.clone(),
        vae: train_report.vae_path.clone(),
        value_head: train_report.value_head_path.clone(),
        value_weight: args.value_weight,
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
        value_head: train_report.value_head_path,
        value_weight: args.value_weight,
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
