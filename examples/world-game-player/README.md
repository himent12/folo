# World Game Player: 2D & 3D Game-Playing World Model Runner

`examples/world-game-player/` is FOLO's unified end-to-end runner for training, evaluating, autonomously playing (GPU Model Predictive Control), dreaming, and visualizing FOLO World Models across **all 9 built-in 2D & 3D games** with zero external downloads:

- **2D Core:** `arena`, `breakout`
- **2D Arcade:** `pong`, `snake`, `shooter`, `pacman`
- **3D Games:** `fps3d` (3D raycast corridor shooter), `flight3d` (3D perspective starfighter), `racer3d` (3D continuous circuit racer)

It supports both **pixel** and **latent** (`WorldVae` with PixelShuffle, SSIM + Laplacian loss, AMP, EMA, and KL warmup) modes, both **UNet** (`FlowWorldModel`) and **DiT** (`DiTWorldModel`) backbones with optional ConvGRU recurrent spatial memory (`--memory-channels`), truncated BPTT (`--bptt`), and Self-Forcing (`--self-forcing`), plus all four `WorldPlanner` MPC algorithms (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`).

## Quickstart

List all 9 games and their default resolutions, action spaces, and MPC planners:

```sh
cargo run --release -p folo-world --example world-game-player -- games
```

### 2D Arcade (Pong / Breakout / Snake / Pac-Man / Space Shooter / Arena)

Run the all-in-one pipeline (`train` → closed-loop MPC `play` vs Random & Scripted Oracle → pure neural `dream` + interactive HTML5 viewers):

```sh
# 2D Pong: pixel UNet + Exhaustive MPC tree search + HTML5 replay & dream viewers
cargo run --release -p folo-world --example world-game-player -- demo \
  --game pong --size n --episodes 24 --epochs 25 --out runs/pong

# 2D Snake / Pac-Man / Space Shooter with ConvGRU memory + BeamSearch MPC
cargo run --release -p folo-world --example world-game-player -- demo \
  --game snake --size n --memory-channels 16 --bptt 2 --planner beam --out runs/snake
```

### 3D Games (`racer3d`, `fps3d`, `flight3d`)

Train a latent **DiT** or **UNet** world model with `WorldVae` (PixelShuffle + SSIM/Laplacian + AMP + KL warmup), play with **CEM / MPPI / BeamSearch** MPC, and dream purely inside the neural world model:

```sh
# 3D Circuit Racer (continuous steer + throttle) with Latent DiT + CEM MPC
cargo run --release -p folo-world --example world-game-player -- train \
  --game racer3d --mode latent --backbone dit --size n --width 128 --height 128 \
  --episodes 32 --vae-epochs 12 --epochs 30 --bptt 2 --self-forcing 0.2 --amp \
  --out runs/racer3d

cargo run --release -p folo-world --example world-game-player -- play \
  --game racer3d --model runs/racer3d/model.folo --planner cem --horizon 5 \
  --branches 32 --iterations 3 --steps 96 --episodes 5 \
  --out runs/racer3d --html-out runs/racer3d/play_replay.html

# 3D Corridor FPS or 3D Starfighter Flight pure neural dream mode
cargo run --release -p folo-world --example world-game-player -- demo \
  --game fps3d --mode latent --backbone unet --size n --width 128 --height 128 \
  --planner beam --beam-width 8 --dream-control mpc --dream-steps 48 --amp \
  --out runs/fps3d
```

## Subcommands & Outputs

| subcommand | what it does | outputs written under `--out` |
|---|---|---|
| `train` | Synthesizes mixed oracle + exploration episodes, optionally trains `WorldVae`, trains `FlowWorldModel` or `DiTWorldModel` | `model.folo`, optional `vae.folo`, `summary.json` |
| `play` | Runs matched-seed **MPC World Model**, **Random**, and **Scripted Oracle** policies; captures 1-step predictions & latency/Hz | `play_report.json`, optional self-contained HTML5 replay (`--html-out`) |
| `dream` | Seeds the world model with real frame(s) and rolls out purely in imagination (`--control mpc\|scripted\|random`) | `dream_report.json`, `dream_sheet.png`, optional HTML5 dream viewer (`--html-out`) |
| `demo` (`all-in-one`) | Runs `train` → `play` → `dream` end to end | all of the above + `play_replay.html` & `dream_viewer.html` |
| `games` | Prints the table of all 9 built-in 2D & 3D games | stdout |

The generated HTML5 viewers (`play_replay.html` and `dream_viewer.html`) are 100% self-contained with zero external CDN links — open them directly in any browser for Play/Pause, Step, Speed (`1x–10x`), Frame Scrubber, Real vs Predicted side-by-side frames, live reward/done HUD, and an inline SVG return comparison chart.

## Related docs

- [docs/WORLD.md](../../docs/WORLD.md): world-model architecture, `WorldVae`, `DiTWorldModel`, `WorldPlanner`, and benchmarks.
- [crates/folo-world/README.md](../../crates/folo-world/README.md): crate module map and tests.
- [examples/README.md](../README.md): all worked examples.
