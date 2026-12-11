# Omni PoE2: Path of Exile 2 Perception, Imagination & RL+MPC Bot

`examples/omni-poe2/` is a full end-to-end **Path of Exile 2 (PoE2)** benchmark, bot, and data/Colab GPU pipeline for
**`FoloOmniModel`** (`crates/folo-omni/`). It exercises the unified pure-Rust + WGSL Vision + World + DreamerV3/TD-MPC2
RL stack on **both**:

1. **Real, high-action Path of Exile 2 combat footage** (`192×192` or `256×256` @ 4 Hz, 260–700+ train clips + 32–64+
   held-out validation clips from temporally disjoint held-out segments + 1 fully unseen video (`youtube-hZMpdgHb75U`) +
   7 held-out `1280×720` @ 20 FPS boss/map-clear HUD demo clips), with causal **PoE2 HUD Life/Mana orb
   parsing**, **inverse isometric optical-flow action extraction**, **Colab GPU open-vocabulary (GroundingDINO-Tiny /
   v3 GroundingDINO-Base split-prompt) + domain-fused entity auto-labeling**, and a **`1280×720` @ 20 FPS Tactical
   Brain HUD video renderer**.
2. **A deterministic pure-Rust PoE2 Boss Arena Tactical Simulator** (`sim/`), implementing
   `folo_data::world::Environment` with zero external downloads — enabling reproducible closed-loop RL + GPU MPC
   stress-tests across boss AoE slam telegraphs, aimed projectile volleys, melee adds, Dodge Roll i-frames, boss stagger
   burst windows, Life Flask management, and loot drops.

## Tactical schema (5 classes · 8 actions)

Both the real-gameplay dataset and the pure-Rust simulator share one exact schema:

| Entity Class ID | Name | Combat Signal |
|---:|---|---|
| `0` | `player` | Center-tracked hero (`(0.50, 0.46)`) |
| `1` | `enemy` | Monsters, elites, and act/endgame bosses |
| `2` | `aoe_hazard` | Expanding telegraphed ground slams, beams, and fire/arcane/frost pools |
| `3` | `projectile` | Flying orbs, bolts, arrows, and boss projectile spreads |
| `4` | `loot` | Colored item-drop plates and currency labels |

| Action ID | Name | Causal Real-Footage Extraction (`download_poe2.py`) | Simulator Mechanics (`sim/`) |
|---:|---|---|---|
| `0` | `Hold/Attack` | Stationary flow + no burst/flask trigger | Primary attack toward nearest enemy |
| `1` | `Move/Kite North` | Steady southward background flow (`vy > 0`) | Move North (`-y`) |
| `2` | `Move/Kite South` | Steady northward background flow (`vy < 0`) | Move South (`+y`) |
| `3` | `Move/Kite West` | Steady eastward background flow (`vx > 0`) | Move West (`-x`) |
| `4` | `Move/Kite East` | Steady westward background flow (`vx < 0`) | Move East (`+x`) |
| `5` | `Dodge Roll` | High-speed camera-flow burst (`speed > roll_thresh`) | Fast dash + 2-tick i-frames (`4`-tick CD) |
| `6` | `Skill Burst` | Sharp Mana Orb drop (`Δmana < -0.05`) | High-damage AoE burst (`1.6×` during Boss Stagger) |
| `7` | `Life Flask` | Rapid Life Orb recovery (`Δhp > +0.06`) | Restores `+38%` HP from flask charges |

> **Asymmetric PoE2 HUD note:** Path of Exile 2 anchors the crimson **Life Orb** bottom-left and the sapphire **Mana
> Orb** bottom-right. Horizontal flip augmentation swaps Life and Mana semantics, so `omni-poe2 train` defaults to
> `--flip-lr 0.0` (opt-in via `--flip-lr <prob>`).

---

## Quickstart A — Zero-download PoE2 Boss Arena Simulator

Anyone with Rust stable and a Vulkan/DX12/Metal GPU can reproduce the entire synthetic PoE2 Boss Arena pipeline with no
external footage or Python dependencies:

```sh
# 1. Generate deterministic 96x96 @ 4 Hz boss arena dataset (96 train + 16 val episodes)
cargo run --release -p folo-omni --example omni-poe2 -- pack \
  --work-dir work-omni-poe2 --from-sim \
  --sim-train-eps 96 --sim-val-eps 16 --sim-steps 36 --sim-size 96

# 2. Train FoloOmniModel (Wave-3 sota_v2 + adaptive balance) + GeoSpatial SimNorm 65-bin Q-Critic RL
cargo run --release -p folo-omni --example omni-poe2 -- train \
  --work-dir work-omni-poe2 --from-sim --scale n \
  --epochs 12 --batch 16 --lr 4e-4 --amp --tensor-cores --rl-iters 150 --vh-epochs 0

# 3. Evaluate perception, +0.5s..+2.0s imagination, blackout recovery, and 8-action ACS (F16 + FuturePyramidReuse)
cargo run --release -p folo-omni --example omni-poe2 -- eval \
  --work-dir work-omni-poe2 --from-sim --sample-steps 4 --tensor-cores --f16

# 4. Run 5-policy closed-loop Boss Arena showdown (fast FuturePyramid MPC + F16 world model + F32 Q-Critic)
cargo run --release -p folo-omni --example omni-poe2 -- sim-eval \
  --work-dir work-omni-poe2 --episodes 10 --max-steps 36 --horizon 3 --beam-width 4 --tensor-cores --f16
```

### Measured PoE2 Boss Arena Simulator results (RTX 4080 SUPER)

Trained `folo-omni-n` (`10.96 M` params, `96×96` @ 4 Hz, 12 epochs, `--amp`, `491 s`) + `OmniActorCritic` (`150`
imagination RL iterations, `B=16`, `H=6`, `52.1 s`):

#### Open-loop perception, imagination & blackout recovery (`eval --from-sim`)

| Axis | Metric | Result | Baseline / Reference |
|---|---|---:|---:|
| Clean `t = 0` detection | `mAP@50` / `F1` | **0.942** / **0.930** | Per-class: `player 1.000`, `enemy 0.990`, `aoe 1.000`, `proj 0.822`, `loot 0.899` |
| Open-loop `+0.5 s` (`h=2`) | PSNR / SSIM / `Omni-FP` mAP@50 | **22.30 dB** / **0.884** / **0.653** | Copy `16.63 dB` / `0.318` · Linear `0.382` · Pixel Re-enc `0.645` |
| Open-loop `+1.0 s` (`h=4`) | PSNR / SSIM / `Omni-FP` mAP@50 | **19.41 dB** / **0.791** / **0.491** | Copy `16.23 dB` / `0.215` · Linear `0.201` · Pixel Re-enc `0.460` |
| Open-loop `+1.5 s` (`h=6`) | PSNR / SSIM / `Omni-FP` mAP@50 | **18.69 dB** / **0.755** / **0.366** | Copy `15.85 dB` / `0.227` · Linear `0.200` · Pixel Re-enc `0.329` |
| Open-loop `+2.0 s` (`h=8`) | PSNR / SSIM / `Omni-FP` mAP@50 | **19.12 dB** / **0.779** / **0.368** | Copy `15.70 dB` / `0.218` · Linear `0.200` · Pixel Re-enc `0.343` |
| 1-frame blackout recovery | Stateless → `TemporalDetectEngine` | `0.000` → **0.788** (`0.851` in `sim-eval`) | `+0.788` mAP@50 recovered from memory |
| 2-frame sustained blackout | Stateless → `TemporalDetectEngine` | `0.000` → **0.500** | `+0.500` mAP@50 across 0.5 s total sensor loss |
| 8-action batched ACS (`+1.0 s`) | Mean L1 (`W/E`, `N/S`, `Atk/Dodge`) | **0.0427** (`0.0434`, `0.0462`, `0.0227`) | Distinct spatial & combat branch separation |

#### Closed-loop 5-policy Boss Arena showdown (`sim-eval`, 10 unseen seeds × 36 steps)

| Policy | Mean Return | Boss Kill Rate | Hero Death Rate | Dmg Dealt / Taken | Clutch Dodges | Latency (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| **Omni Imagination RL Actor** (`OmniActorCritic`) | **+8.14** | **100.0%** | **0.0%** | `5.81 / 0.53` | `3.30` | **5.63 ms (177.5 Hz)** |
| **Omni Policy-Guided GPU MPC** (`OmniPlanner` + AC) | **+8.23** | **90.0%** | `10.0%` | `5.81 / 0.53` | `2.80` | `408.05 ms (2.5 Hz)` |
| **Omni Object-Aware GPU MPC** (`OmniPlanner`) | **+8.24** | **80.0%** | `10.0%` | `5.84 / 0.66` | `2.90` | `247.70 ms (4.0 Hz)` |
| Scripted PoE2 Tactical Oracle *(reference)* | `+8.87` | `10.0%` | `0.0%` | `5.36 / 0.49` | `5.20` | `0.005 ms` |
| Random 8-Action Baseline | `-0.97` | `10.0%` | `80.0%` | `3.28 / 1.55` | `0.90` | `0.001 ms` |

Notably, the learned **`OmniActorCritic`** learned an aggressive stagger-punish DPS rhythm (`6.8` Skill Bursts + `3.3`
clutch i-frame dodges per fight) that achieved a **100% boss kill rate with 0% hero deaths at 177.5 Hz**, finishing
bosses cleanly inside 21.2 steps where the conservative scripted oracle over-kited and timed out 90% of fights.

---

## Quickstart B — Real Path of Exile 2 Gameplay Pipeline + Colab GPU Labeling + HUD Video

Prerequisites: Rust stable, a GPU, `ffmpeg` on `PATH`, Python 3.10+ with
`pip install av numpy pillow opencv-python-headless`, and a GPU
runtime (such as Google Colab T4/L4/A100 via [examples/colab/README.md](../colab/README.md)) with
`pip install torch transformers pillow numpy opencv-python-headless` for open-vocabulary auto-labeling.

### 1. Download clean PoE2 footage & extract HUD vitals + inverse optical-flow actions

Downloads clean, zero-webcam public Archive.org PoE2 gameplay videos, parses the bottom-left red Life Orb and
bottom-right blue Mana Orb per frame, computes inverse isometric camera optical flow for all 8 actions, and exports
`frames_192/`, `frames_640/`, `dataset_meta.json`, and 7 unseen `1280×720` @ 20 FPS HUD clips:

```sh
python examples/omni-poe2/scripts/download_poe2.py \
  --work-dir work-omni-poe2 --max-train 260 --max-val 32 --demo-clips 7
```

### 2. GPU auto-label entities (`player`, `enemy`, `aoe_hazard`, `projectile`, `loot`)

Runs batched FP16 **GroundingDINO-Tiny** (`IDEA-Research/grounding-dino-tiny`) fused with PoE2 domain signals (crimson
overhead enemy HP bars, camera-compensated independent foreground motion for monsters/projectiles, warm/arcane/frost
AoE telegraph segmentation, and dark-backed crisp-text loot plates) on a GPU (e.g. Google Colab T4/L4/A100).

Wave 3 enables three labeling quality upgrades by default (toggleable with `--no-*` for ablations):
- **`--clahe`** *(default on)*: feeds a gentle LAB L-channel CLAHE (`clipLimit=2.2`, `tileGridSize=(8,8)`) RGB copy into
  GroundingDINO so dark gothic PoE2 monsters and bosses pop clearly without blowing out bright spells (domain HSV/RGB
  detectors still operate on raw RGB).
- **`--filter-static-ruins`** *(default on)*: drops low-confidence (`score < 0.44`) GroundingDINO `enemy` boxes without
  an overlapping overhead crimson HP bar (`IoU < 0.15`) whenever camera-compensated foreground motion inside the box is
  near zero (`mean_diff < 9.0` and `p90_diff < 24.0`), eliminating static stone ruins, statues, pillars, and cliff corners.
- **`--temporal-smooth`** *(default on)*: applies 3-frame IoU-matched (`>= 0.35`) coordinate smoothing `(0.20, 0.60, 0.20)`
  across `(t-1, t, t+1)` for `enemy`/`aoe_hazard`/`projectile` and bridges single-frame dropouts for `enemy`/`aoe_hazard`
  (`score >= 0.50`).

```sh
python examples/omni-poe2/scripts/label_poe2_colab.py \
  --work-dir work-omni-poe2 --out-labels-subdir labels_v2 \
  --model IDEA-Research/grounding-dino-tiny \
  --batch-size 4 --img-short-edge 384 --device cuda:0
```

Outputs `work-omni-poe2/<out-labels-subdir>/train_boxes.json`, `val_boxes.json` (in FOLO's native `WorldBoxSidecar`
schema), and a 2×4 visual QA grid at `work-omni-poe2/<out-labels-subdir>/label_preview.jpg`.

### 3. Pack `.fep` world shards, train (Wave-3 SOTA v2 + GeoSpatial Q-Critic), evaluate & render HD HUD MP4

Wave 3 defaults in `omni-poe2`:
- **`train`**: defaults to `OmniObjectiveConfig::sota_v2()` (2-octave Spectral Laplacian Pyramid flow loss, Two-Point
  Straight-Flow trajectory rectification, Straight-Through `prior_grad_scale = 0.25`, Small-Entity Occlusion Curriculum
  `small_entity_knockout_prob = 0.35`, and multi-frame `context_corrupt_prob = 0.25`) + `adaptive_task_balance = true`,
  and defaults Stage 2B RL to `OmniActorCriticConfig::sota_for_model` (`GeoSpatial` moments/dipoles/quadrants/pairwise +
  `SimNorm(8)` + 65-bin Distributional `Q(s,a)` critic ensemble) + `OmniRlTrainConfig::sota()` (Exact Expected-Q PPO,
  survival-gated epistemic curiosity, global PER, `use_future_pyramid_features = true`, `actor_lr = 5e-4`,
  `critic_lr = 2e-3`). Use `--legacy-objective` / `--legacy-rl` / `--no-adaptive-balance` for Phase-1 ablations,
  `--laplacian-flow`, `--straight-flow`, `--prior-grad-scale`, `--occlusion-prob`, `--rl-actor-lr`, `--rl-critic-lr`
  for overrides, `--skip-world` to load an existing `omni_poe2.folo` and retrain Stage 2B/2C independently, and
  `--tensor-cores` to request cooperative-matrix Tensor Cores before GPU init. Warm-start coverage warnings
  (`rep.low_coverage_warning`) and Stage 2A/2B GPU peak/total VRAM telemetry are printed automatically.
- **`eval`, `sim-eval`, `video-infer`**: support `--tensor-cores`, `--f16` (converts `FoloOmniModel` to `DType::F16` on
  `SHADER_F16` GPUs while keeping `OmniActorCritic` / `WorldValueHead` in strict `F32` under `with_autocast(false)`),
  `--dataset-subdir` (in `pack`, `train`, `eval`), and `--demo-subdir` (in `video-infer` & `render_poe2_hud.py`, reusing
  raw `clips_manifest.json`, `model_192/`, and `hd_720/` from `work-omni-poe2/video_demo/` without clobbering Phase 1).
  `eval` and `video-infer` default to `BatchedPriorMode::FuturePyramidReuse` (opt out with `--full-encode-prior`), and
  `sim-eval` enables `.with_fast_future_prior(true).with_fast_future_rl_features(true)` on both MPC planners (opt out
  with `--no-fast-mpc`).
- **`render_poe2_hud.py`**: prints exact current-tick numeric telemetry everywhere (banner, vitals, KPIs, narrative,
  and all 8 action rows), resets sparklines and animation-only bar-fill smoothing (`lerp = 0.55`) cleanly at every clip
  boundary with guaranteed chosen-bar monotonicity, de-overlaps viewport tag pills (`HERO`/`ENEMY`/`AOE`/`PROJ`/`LOOT`),
  and displays dynamic resolution (`192×192` / `256×256`), `precision`, active `SpatialMemory` (`MEM <n>`), and
  `rl_mode` badges in the top header.

```sh
# Pack 192x192 @ 4 Hz real PoE2 .fep shards from v2 labels without clobbering Phase 1
cargo run --release -p folo-omni --example omni-poe2 -- pack \
  --work-dir work-omni-poe2 --boxes-dir work-omni-poe2/labels_v2 --dataset-subdir dataset_v2

# Train FoloOmniModel (sota_v2 + adaptive task balance) + GeoSpatial 65-bin Q-Critic RL
# (on 16 GB Windows GPUs with ~13.6 GiB free VRAM, use --batch 8 --grad-accum 2 --sf-steps 1)
cargo run --release -p folo-omni --example omni-poe2 -- train \
  --work-dir work-omni-poe2 --dataset-subdir dataset_v2 --out-subdir out_v2 \
  --scale n --epochs 12 --batch 8 --grad-accum 2 --lr 4e-4 --sf 0.30 --sf-steps 1 \
  --amp --tensor-cores --rl-iters 200 --rl-batch 12 --vh-epochs 0 --workers 0

# Optional: re-train Stage 2B RL independently on an already-trained omni_poe2.folo
cargo run --release -p folo-omni --example omni-poe2 -- train \
  --work-dir work-omni-poe2 --dataset-subdir dataset_v2 --out-subdir out_v2 \
  --skip-world --amp --tensor-cores --rl-iters 250 --vh-epochs 0

# Evaluate on the held-out real PoE2 validation clips (F16 world model + F32 Q-Critic + FuturePyramidReuse)
cargo run --release -p folo-omni --example omni-poe2 -- eval \
  --work-dir work-omni-poe2 --dataset-subdir dataset_v2 --out-subdir out_v2 \
  --sample-steps 4 --tensor-cores --f16

# Run live 4 Hz TemporalDetectEngine + 8-branch BatchedOmniRolloutEngine on unseen HD clips
cargo run --release -p folo-omni --example omni-poe2 -- video-infer \
  --work-dir work-omni-poe2 --out-subdir out_v2 --demo-subdir video_demo_v2 \
  --tensor-cores --f16

# Render the 1280x720 @ 20 FPS H.264 PoE2 Tactical Brain HUD MP4
python examples/omni-poe2/scripts/render_poe2_hud.py \
  --work-dir work-omni-poe2 --demo-subdir video_demo_v2
```

### 4. v3 High-Resolution (`256×256`) + GroundingDINO-Base + `folo-omni-m` + `SpatialMemoryCell` Workflow

The v3 pipeline upgrades resolution, data scale, label precision, and model capacity without breaking or overwriting
existing `192×192` Phase-1/v2 artifacts:

- **Expanded clean dataset (`download_poe2.py --v3-expanded --img-size 256`)**: extracts from an expanded set of
  verified 100% zero-webcam Archive.org PoE2 segments across the same three held-out validation sources with expanded
  Jerma validation windows (`450 s × 2` vs `320 s`): a `50 s` train/val gap on `youtube-6-NcZw_Rh1Q` (`1,490 s` →
  `1,540..1,770 s`), an exact `1,180 s` train/val gap on `jerma-streams-path-of-exile-2-with-ster` (`12,620 s` →
  `13,800 s`), plus the 100% unseen `youtube-hZMpdgHb75U` validation video. Uses bounded-RAM two-pass streaming
  extraction (scanning with a 20-frame window and decoding only final selected clips per MP4), writes `frames_256/`,
  `frames_640_v3/` (configurable via `--frames-640-subdir`, recorded as `"frames_640_subdir"` in `<meta_name>` so
  Phase-1/v2 `frames_640/` is never clobbered), `<demo_subdir>/model_256/` (recorded as `"model_frames_subdir"` in
  `clips_manifest.json`), and `"img_size": 256` into `<meta_name>`, reuses cached segments by default (pass
  `--redownload` to force re-fetch; `--keep-segments` retains newly downloaded files), and scopes cleanup strictly to
  segments freshly downloaded by the current run.
- **High-precision v3 auto-labeler (`label_poe2_colab.py --v3` + `label_poe2_post.py`)**: defaults to
  `IDEA-Research/grounding-dino-base` at `--img-short-edge 640`, reads `"frames_640_subdir"` from `<meta_name>`
  automatically (falling back to `frames_640` for legacy v1/v2 metadata, or overriding via `--frames-640-subdir`),
  probes the selected CUDA device's native compute capability (`SM >= 8.0`) for `torch.bfloat16` autocast (strictly
  `torch.float16` on T4) and casts outputs to FP32 before post-processing, splits GroundingDINO into two focused passes
  per batch (`--split-prompts`: entities vs hazards/projectiles/loot), and runs `--temporal-persist` (with symmetric
  GDINO/motion corroboration) before per-class capping via `scripts/label_poe2_post.py` (unit-tested in
  `scripts/test_poe2_scripts.py`).
- **Dynamic resolution packing & inference**: `omni-poe2 pack` reads `--img-size` (or infers `"img_size"` from
  `--meta-name`) for any multiple of 32 (`>= 32`), validates `frames_<size>/`, writes `[size, size]` into `.fep`
  headers and `WorldManifest`, and atomically stages `dataset_meta.json` inside `<dataset_subdir>/` (which
  `omni-poe2 eval` prefers first). `omni-poe2 video-infer` supports `--sample-steps <N>`, resolves `clips_manifest.json`
  and `model_<res>/` atomically within a single demo directory (preferring the manifest's `"model_frames_subdir"` hint
  first, then `model_<res_w>/`, then `model_192/`, then any existing `model_*` inside that manifest directory, resizing
  cleanly with Catmull-Rom), and records
  `memory_channels` in `telemetry.json` so `render_poe2_hud.py` renders `MEM <n>` and `256×256` badges in the HUD header.

```sh
# 1. Extract expanded 256x256 @ 4 Hz clean v3 clips + frames_640_v3/ + 256px HUD demo ticks
python examples/omni-poe2/scripts/download_poe2.py \
  --work-dir work-omni-poe2 --v3-expanded --img-size 256 \
  --meta-name dataset_v3_meta.json --demo-subdir video_demo_v3 \
  --max-train 700 --max-val 64 --demo-clips 7 \
  --keep-segments --skip-existing-segments

# 2. High-precision v3 GPU auto-labeling (auto-reads frames_640_v3 from dataset_v3_meta.json;
#    GroundingDINO-Base @ 640px, split prompts, temporal persistence, native SM>=8 bf16 / T4 fp16)
python examples/omni-poe2/scripts/label_poe2_colab.py \
  --work-dir work-omni-poe2 --v3 \
  --meta-name dataset_v3_meta.json --out-labels-subdir labels_v3 \
  --batch-size 4 --device cuda:0

# 3. Pack 256x256 @ 4 Hz .fep shards (infers img_size=256 from dataset_v3_meta.json and stages dataset_meta.json)
cargo run --release -p folo-omni --example omni-poe2 -- pack \
  --work-dir work-omni-poe2 --meta-name dataset_v3_meta.json \
  --boxes-dir work-omni-poe2/labels_v3 --dataset-subdir dataset_v3 --img-size 256

# 4. Train folo-omni-m @ 256x256 with recurrent SpatialMemoryCell (16 channels, BPTT=2) + GeoSpatial Q-Critic RL
# (recommended on A100/H100 40-80 GB GPUs; tune --batch / --grad-accum for smaller VRAM)
cargo run --release -p folo-omni --example omni-poe2 -- train \
  --work-dir work-omni-poe2 --dataset-subdir dataset_v3 --out-subdir out_v3 \
  --scale m --memory-channels 16 --bptt 2 \
  --epochs 20 --batch 8 --grad-accum 2 --lr 3e-4 --sf 0.30 --sf-steps 1 \
  --amp --tensor-cores --rl-iters 250 --rl-batch 16 --vh-epochs 0 --workers 4

# 5. Evaluate unseen v3 validation clips (eval automatically prefers dataset_v3/dataset_meta.json)
cargo run --release -p folo-omni --example omni-poe2 -- eval \
  --work-dir work-omni-poe2 --dataset-subdir dataset_v3 --out-subdir out_v3 \
  --sample-steps 4 --tensor-cores --f16

# 6. Run live 4 Hz inference on unseen HD clips (resolves video_demo_v3/clips_manifest.json + model_256 atomically)
cargo run --release -p folo-omni --example omni-poe2 -- video-infer \
  --work-dir work-omni-poe2 --out-subdir out_v3 --demo-subdir video_demo_v3 \
  --sample-steps 4 --tensor-cores --f16

# 7. Render the 1280x720 @ 20 FPS PoE2 Tactical Brain HUD MP4 (shows 256x256 + MEM 16 + precision + RL badges)
python examples/omni-poe2/scripts/render_poe2_hud.py \
  --work-dir work-omni-poe2 --demo-subdir video_demo_v3
```

### Measured real Path of Exile 2 results (Phase-1 Nano, RTX 4080 SUPER)

Dataset: **260 train clips (5,200 frames)** + **32 held-out val clips (640 frames)** from temporally disjoint held-out
segments (40 s–70 min gap) + 1 fully unseen video (`youtube-hZMpdgHb75U`), extracted from
zero-webcam PoE2 gameplay at `192×192 @ 4 Hz`, labeled on Google Colab **Tesla T4** with batched FP16
**GroundingDINO-Tiny** (`short_edge=384`) + PoE2 domain fusion (`train`: `5,200` player, `7,626` enemy, `9,099`
aoe\_hazard, `4,944` projectile, `3,396` loot; `val`: `640 / 835 / 864 / 541 / 509`), trained `folo-omni-n`
(`10.96 M`, 8 epochs, `bs=8×2`, `--amp`, `25.3 min`) + `OmniActorCritic` (`150` iters, `105.9 s`) + TD(λ)
`WorldValueHead` (`25` epochs, `twohot_ce = 1.283`, `MAE = 0.2037`, `307.2 s`):

| Axis | Metric | Measured Result | Baseline / Notes |
|---|---|---:|---|
| Open-loop `+0.5 s` (`h=2`) | PSNR / SSIM / `Omni-FP` mAP@50 | **21.67 dB** / **0.699** / **0.264** | Beats Copy (`21.05 dB` / `0.668` / `0.257`) & Linear (`0.248`); Pixel Re-enc `0.269` |
| Open-loop `+1.0 s` (`h=4`) | PSNR / SSIM / `Omni-FP` mAP@50 | **20.46 dB** / **0.616** / **0.248** | Beats Copy (`19.89 dB` / `0.586` / `0.242`) & Linear (`0.237`); Pixel Re-enc `0.251` |
| Open-loop `+1.5 s` (`h=6`) | PSNR / SSIM / `Omni-FP` mAP@50 | **20.19 dB** / **0.582** / `0.224` | Beats Copy PSNR (`19.58 dB` / `0.557`) by `+0.61 dB` |
| Open-loop `+2.0 s` (`h=8`) | PSNR / SSIM / `Omni-FP` mAP@50 | **19.89 dB** / **0.551** / `0.232` | Beats Copy PSNR (`19.55 dB` / `0.548`) by `+0.34 dB` |
| Clean `t = 0` detection | `mAP@50` / `F1` | `0.347` / `0.333` | `player 1.000`, `loot 0.451`, `aoe 0.169`, `proj 0.078`, `enemy 0.035` *(see Findings)* |
| Dark Boss Arena (`15%`) | Stateless → `TemporalDetectEngine` | `0.339` → **0.344** (`+0.005`) | Predictive fusion recovers low-light recall |
| 1-frame / 2-frame Blackout | Stateless → `TemporalDetectEngine` | `0.204` → **0.283** / `0.203` → **0.245** | `+0.080` / `+0.042` mAP@50 recovered across non-stationary combat classes |
| 8-action batched ACS (`+1.0 s`) | Mean L1 (`W/E`, `N/S`, `Atk/Dodge`) | **0.0361** (`0.0266`, `0.0364`, **0.0691**) | Strong counterfactual divergence between `Hold/Attack` & `Dodge Roll` |
| Offline RL+MPC (TD(λ) Critic) | Return / Risk / Safe% | **+0.941** / **0.333** / **56.2%** | Beats Always Hold/Attack (`-0.126` / `0.744` / `25.0%`) & Random (`+0.132` / `0.435` / `50.0%`) |
| Live HD HUD Video | `1280×720 @ 20 FPS` H.264 MP4 | `35.0 s` (`700` frames, `140` ticks) | 7 unseen boss & combat clips (`12.45 MB`, `67.7 s` live GPU inference) |

---

## FOLO-Omni Stress-Test Findings (Addressed in Wave 2 & Wired in Wave 3)

Stress-testing `crates/folo-omni/` end-to-end on both real PoE2 boss/map-clear footage and the deterministic Boss Arena
Simulator surfaced **nine** concrete engineering opportunities, which have since landed across Wave 2 (`crates/folo-gpu`,
`crates/folo-omni`) and are wired by default in `examples/omni-poe2/` (Wave 3):

1. **Windows Vulkan/wgpu `0xc0000005` (`STATUS_ACCESS_VIOLATION`) under VRAM pressure at `192×192 B=16 sf=2`:**
   On an RTX 4080 SUPER with `13.6 GiB` free VRAM (`16 GiB` total minus desktop), Phase-1 `OmniTrainer` at `192×192`,
   `batch_size=16`, `self_forcing_steps=2`, `perceptual_loss_weight=0.08`, `--amp` hit a hard driver `0xc0000005`
   access violation during Epoch 1 instead of returning a graceful Rust OOM error; dropping to `--batch 8 --grad-accum 2
   --sf-steps 1 --workers 0` (same effective batch `16`) ran all 8 epochs + RL + ValueHead cleanly for 32 minutes.
   Wave 2 added VRAM budgeting, proactive pool trims / graceful OOM recovery, and `GpuContext::vram_stats()` in
   `crates/folo-gpu`, and Wave 3 wired automatic Stage 2A/2B GPU VRAM peak/total telemetry into `omni-poe2 train`
   (while `--batch 8 --grad-accum 2 --sf-steps 1` remains the recommended preset on 16 GB desktop GPUs).
2. **Double perception encoding inside `OmniPlanner` + `OmniActorCritic` (`+160 ms` MPC latency penalty):** Adding
   `.with_actor_critic(...)` to Phase-1 `BeamSearch` (`horizon=3, beam_width=4, 8 actions → B=32`) increased per-tick
   planning latency from `247.7 ms (4.0 Hz)` to `408.1 ms (2.5 Hz)` because `extract_rl_features_from_batched_state`
   re-ran the full perception encoder on the `B=32` rollout batch instead of reusing `BatchedOmniRolloutEngine`'s
   `FuturePyramid`. Wave 2 added `BatchedPriorMode::FuturePyramidReuse`, fast `FuturePyramid` RL feature extraction
   (`fast_future_prior` / `fast_future_rl_features`), and expanded forward-plan caching, and Wave 3 enabled them by
   default across `eval`, `sim-eval`, and `video-infer`.
3. **`FuturePyramid` collapse on tiny fast-moving projectiles (`0.822` at `t=0` → `0.041` at `+0.5 s`):** Even in the
   crisp synthetic Boss Arena where `t=0` clean detection hits `0.942 mAP@50` (`player 1.000`, `enemy 0.990`,
   `aoe_hazard 1.000`, `projectile 0.822`), Phase-1 open-loop `+0.5 s` `FuturePyramid` AP for `projectile` dropped to
   `0.041` (`0.017` at `+1.0 s`) while large objects remained strong (`player 1.000`, `enemy 0.857`, `aoe_hazard 0.722`,
   `loot 0.646`). Wave 2 shipped `OmniObjectiveConfig::sota_v2()` (2-octave Spectral Laplacian Pyramid flow loss,
   Two-Point Straight-Flow rectification, Straight-Through `prior_grad_scale = 0.25`, Small-Entity Occlusion Curriculum,
   and adaptive task balancing), which Wave 3 enabled by default in `omni-poe2 train` (while dedicated P2 temporal skips
   and NWD-IoU remain optional future R&D).
4. **Slow 255-bin SymlogTwoHot critic warmup in short `OmniActorCritic` RL runs (vs TD(λ) `WorldValueHead`):**
   After 150 Phase-1 imagination RL iterations at `critic_lr = 3e-4`, `OmniActorCritic` `critic_loss` remained at
   `5.246` (sim) and `5.136` (real PoE2) — close to the uniform `ln(255) = 5.54` prior — whereas standalone
   `WorldValueHead` reached `twohot_ce = 1.283, MAE = 0.204` in 25 epochs (`307 s`) on the exact same real PoE2 dataset.
   Wave 2 introduced `OmniActorCriticConfig::sota_for_model` (`GeoSpatial + SimNorm(8) + 65-bin Distributional Q(s,a)`)
   and `OmniRlTrainConfig::sota()` (Exact Expected-Q PPO, `actor_lr = 5e-4`, `critic_lr = 2e-3`, curiosity, global PER,
   and `FuturePyramid` RL features), now enabled by default in Wave 3 `omni-poe2 train`.
5. **Silent low-coverage warm-start in `transfer_from_world_or_vision`:** Passing v1 `folo-n-coco.folo` (`BatchNorm2d`)
   to pure-`GroupNorm` `FoloOmniModel` (`folo-omni-n`) previously succeeded quietly while transferring only **`12 / 384`
   tensors** (`372` skipped), forcing the Phase-1 real-PoE2 Nano detector to learn almost from scratch in 8 epochs.
   Wave 2 added `low_coverage_warning` to `transfer_from_world_or_vision` when backbone coverage is low, and Wave 3
   prints it prominently during `omni-poe2 train`.
6. **Offline-RL selection bias (confounding) on reactive healing actions (`Life Flask`):** In passive real gameplay
   recordings, `Life Flask` (`action 7`) occurs almost exclusively right before positive `hp_delta > 0` healing ticks.
   An offline reward model therefore learns an inflated conditional reward `E[r | a=7]` unless corrected; `video-infer`
   applies HP-aware flask gating on offline rollouts, while closed-loop `sim-eval` avoids passive-dataset confounding.
7. **Dark gothic enemy recall vs high-contrast classes (`loot 0.451` vs `enemy 0.035` in 8-epoch Nano):** On Phase-1
   real PoE2 at `192×192`, high-contrast `loot` plates (`0.451` AP) and glowing `aoe_hazard` telegraphs (`0.169` AP)
   converged quickly, while low-contrast dark gothic monsters on dark stone floors lagged (`0.035` AP) due to
   frame-to-frame zero-shot GroundingDINO jitter and short 8-epoch Nano training from scratch. Wave 3 shipped LAB-L
   CLAHE enhancement, compensated-motion static-ruin rejection, and 3-frame IoU-matched temporal smoothing + dropout
   bridging in `label_poe2_colab.py` (enabled by default); scaling real-footage training to `folo-omni-s` (`28.31 M`)
   for 20+ epochs on Colab H100/A100 remains a high-leverage accuracy step.
8. **Sign convention ergonomics on `PlannerConfig::terminal_penalty`:** `PlannerConfig::validate` rejects negative
   values (`terminal_penalty must be finite and >= 0.0`) because the planner subtracts `terminal_penalty * done_prob`
   internally; this non-negative magnitude convention is documented on the field and builder.
9. **Windows `[profile.release]` LTO memory spikes & `[profile.dev]` `folo-omni` optimization:** Fat workspace LTO
   (`lto = true, codegen-units = 1`) previously triggered transient `rustc` `0xc0000005` crashes under concurrent
   Windows builds, while `folo-omni` lacked a `[profile.dev.package]` override. The root `Cargo.toml` now uses
   `lto = "thin"` in `[profile.release]` and compiles `folo-omni` at `opt-level = 3` in `[profile.dev.package]`.

## Live 60+ Hz PoE2 Tactical Co-Pilot HUD, Opt-In Controller & Build Advisor

`omni-poe2 live` + `examples/omni-poe2/scripts/live_poe2_hud.py` run the trained `FoloOmniModel` (`OmniReflexRunner`
60–220+ Hz single-plan GPU path, dual-rate `Hybrid` mode with strided `TemporalDetectEngine` `SpatialMemoryCell` +
`FuturePyramid`, or full 8-action counterfactual `BatchedOmniRolloutEngine` MPC + F32 `OmniActorCritic` /
`WorldValueHead`) in real time as a **1280×720 Dark Tactical Brain Co-Pilot HUD** with virtual mouse-aim crosshair,
live keybind strip (`W A S D · LMB · RMB · Q · SPACE · 1`), 60 Hz tactical radar PIP, opt-in user-space Windows
`SendInput` control, and a PoE2 SSF meta build / passive-tree / `Ctrl+C` clipboard weapon & gear scorer.

> **Safety & transparency boundaries:**
> - **ZERO game memory reading, ZERO DLL injection, ZERO hooking, ZERO anti-cheat bypass.** All perception runs purely
>   on screen/video pixels, and item scoring parses PoE2's built-in `Ctrl+C` clipboard tooltip text.
> - **Dry-run / read-only by default:** OS keyboard/mouse dispatch (`live_poe2_control.py`, standard user-space Win32
>   `SendInput` only) is **disabled unless explicitly opted in with `--enable-control`** and still starts **DISARMED**
>   until the user toggles **`F8`**.
> - **Fail-safe guards when `--enable-control` is armed:** `--enable-control` requires `--window <title>` capture so
>   both screen capture and `SendInput` focus checks are pinned to the exact same captured `HWND` and desktop-clipped
>   client rect (excluding our own HUD PID and rejecting `--monitor`/`--region`); `F9` or `Esc` disarms and releases
>   all held keys (polled at ~40 Hz via standard `GetAsyncKeyState` with zero global keyboard hooks, and kill always
>   dominates `F8`); moving the mouse manually (`> 120 px`) triggers `USER OVERRIDE` pause + key release; failed key-up
>   events stay tracked and are retried on every poll/tick (`RELEASE RETRY`); and `atexit` / `close()` release held keys.
>   Video replay (`--video`) always forces dry-run.

### Measured 60+ Hz GPU latency (`folo-omni-m` 60.24 M @ `256×256`, F16 + Tensor Cores, Colab NVIDIA L4)

| Mode | Mean Latency | p50 / p95 Latency | Throughput | Peak Live VRAM | Notes |
|---|---:|---:|---:|---:|---|
| `mpc` (`h=2, steps=2`) | `661.03 ms` | `661.0 / 676.3 ms` | `1.51 Hz` | `1296.9 MiB` | Full 8-action counterfactual diffusion rollout |
| **`hybrid` (`stride=15`)** | **`5.64 ms`** | **`4.82 / 16.55 ms`** | **`177.24 Hz`** | **`261.9 MiB`** | **Recommended 60+ Hz**: single-plan reflex + 4 Hz live `SpatialMemoryCell` & `FuturePyramid` |
| **`reflex`** | **`4.55 ms`** | **`4.55 / 4.59 ms`** | **`219.80 Hz`** | **`261.9 MiB`** | Pure System-1 single-plan GPU reflex (100% plan replays, zero dynamics UNet passes) |

### Dependencies

- **Core (required):** Rust stable + Python 3.10+ with `pip install numpy pillow` (pure-NumPy 2D FFT phase correlation
  and Pillow `ImageGrab` work out of the box).
- **Optional:**
  - `mss` (`pip install mss`): fast low-overhead screen/window/multi-monitor capture (recommended on Windows/Linux/macOS;
    without `mss`, Windows still supports `--monitor N` via Win32 `EnumDisplayMonitors` + `ImageGrab`, while non-Windows
    multi-monitor capture requires `mss`).
  - `av` (`pip install av`): PyAV for `--video <clip.mp4>`, `[R]` live H.264 MP4 recording, and `--headless-out`.
  - `opencv-python-headless` (`pip install opencv-python-headless`): optional faster `cv2.phaseCorrelate` (falls back
    automatically to pure-NumPy 2D FFT).

### Checkpoint paths

By default, `omni-poe2 live` loads weights from `<work-dir>/<out-subdir>/`:

- World + detection model: `<work-dir>/<out-subdir>/omni_poe2.folo`
- Terminal critic (auto-discovered in priority order, or passed explicitly via `--actor-critic <path>` /
  `--value-head <path>`):
  1. `<work-dir>/<out-subdir>/omni_actor_critic_poe2.folo`
  2. `<work-dir>/<out-subdir>/value_head_poe2.folo`

### Launch commands

```sh
# 1. Build the release binary once (avoids `cargo run` startup delay)
cargo build --release -p folo-omni --example omni-poe2

# 2. Benchmark synthetic live-tick latency (no screen capture or Python needed)
#    Modes: `--mode reflex` (200+ Hz single GPU plan), `--mode hybrid --reflex-stride 15`
#    (170+ Hz dual-rate reflex + 4 Hz SpatialMemoryCell refresh), `--mode fast`, or `--mode mpc`.
cargo run --release -p folo-omni --example omni-poe2 -- live \
  --work-dir work-omni-poe2 --out-subdir out_v3 \
  --device gpu --tensor-cores --f16 --mode hybrid --reflex-stride 15 --benchmark-ticks 60 --warmup 5

# 3. 60+ Hz Live Co-Pilot HUD in DRY-RUN mode with PoE2 SSF build advisor + virtual aim cursor
python examples/omni-poe2/scripts/live_poe2_hud.py \
  --window "Path of Exile 2" --mode hybrid --reflex-stride 15 --model-hz 60 \
  --build ed_contagion_lich --level 45 \
  --work-dir work-omni-poe2 --out-subdir out_v3 --device gpu --tensor-cores --f16

# 4. Opt-in 60+ Hz Win32 SendInput control (starts DISARMED; press F8 in-game to arm, F9/Esc to kill)
python examples/omni-poe2/scripts/live_poe2_hud.py \
  --window "Path of Exile 2" --enable-control --move-style wasd \
  --build lightning_arrow_deadeye --level 72 \
  --work-dir work-omni-poe2 --out-subdir out_v3 --device gpu --tensor-cores --f16

# 5. Ultra-low-latency headless terminal control loop (zero Pillow/Tkinter GUI overhead)
python examples/omni-poe2/scripts/live_poe2_hud.py \
  --window "Path of Exile 2" --no-gui --enable-control \
  --mode hybrid --reflex-stride 15 --model-hz 60 \
  --work-dir work-omni-poe2 --out-subdir out_v3 --device gpu --tensor-cores --f16

# 6. PoE2 SSF meta builds, passive skill tree guide & Ctrl+C weapon/gear upgrade scorer
python examples/omni-poe2/scripts/live_poe2_hud.py --list-builds --level 45
python examples/omni-poe2/scripts/live_poe2_hud.py --build lightning_arrow_deadeye --score-item path/to/item.txt

# 7. Replay an MP4 gameplay clip in the HUD or export a headless 1280x720 MP4 (always dry-run)
python examples/omni-poe2/scripts/live_poe2_hud.py \
  --video path/to/poe2_boss.mp4 --mode hybrid --reflex-stride 15 --model-hz 60 \
  --build ed_contagion_lich --headless-out work-omni-poe2/live_copilot_60hz.mp4 \
  --work-dir work-omni-poe2 --out-subdir out_v3 --device gpu --tensor-cores --f16
```

### Curated PoE2 SSF Builds & Weapon/Gear Scorer (`poe2_builds.json` + `live_poe2_build.py`)

Includes six current-meta PoE2 SSF / endgame build profiles (`ed_contagion_lich`, `shield_wall_smith`,
`stormblast_tactician`, `lightning_arrow_deadeye`, `ice_strike_monk`, `minion_infernalist`), each with preferred
weapons, weapon/armor stat weights, ordered level 1–100 passive-tree checkpoints, and 60 Hz keybind/movement defaults.
Hover any item in Path of Exile 2, press `Ctrl+C`, and press **`[C]`** in the HUD (or pass `--score-item <file>`) to
rate the item `0–100` (`S` UPGRADE → `D` VENDOR) with pDPS/eDPS, `+Skill Levels`, resists, and missing priority mods.

### Capture options & interactive HUD hotkeys

- **Capture sources (pick one):** `--window <title-substring>` (default `"Path of Exile 2"`), `--monitor <1-based-index>`,
  `--region <x,y,w,h>`, or `--video <path.mp4>` (loops by default with automatic temporal-memory reset on wrap; pass
  `--no-loop` to stop at EOF, or `--headless-out <out.mp4>` with optional `--out-fps <N>`).
- **Cadence & control knobs:** `--mode <reflex|hybrid|fast|mpc>` (defaults to `hybrid` when `--enable-control` or
  `--no-gui` is set, else `mpc`), `--reflex-stride <N>` (default `15`), `--model-hz <Hz>` (defaults to `60.0` in
  `reflex`/`hybrid`, `4.0` in `mpc`; `0` = uncapped), `--enable-control`, `--move-style <wasd|click>`, `--no-gui`,
  `--no-cursor`, `--build <id>`, `--level <1..100>`, `--list-builds`, `--score-item <path>`, `--horizon <1..4>`,
  `--sample-steps <1..8>`, `--fast-actor-only`, `--full-encode-prior`, `--target-fps <N>`.
- **Interactive hotkeys:**

| Key | Action |
|---|---|
| `F8` | Arm / disarm opt-in Win32 `SendInput` control (global hotkey when `--enable-control` is set) |
| `F9` / `Esc` | Emergency kill-switch: immediately disarm and release all held keys & mouse buttons (`Esc` also quits when HUD focused) |
| `Q` | Cleanly shut down the RPC engine, release all inputs, and close the HUD |
| `C` | Score the PoE2 item currently on your clipboard (`Ctrl+C` in-game) against the active `--build` |
| `Space` | Reset `TemporalDetectEngine` recurrent memory, signal extractor, and HUD sparklines |
| `F` | Cycle runtime engine mode (among modes supported by the active Rust `LiveSession`) |
| `H` | Toggle MPC lookahead horizon (`2` = `+0.5 s` / `4` = `+1.0 s`) |
| `I` | Toggle the 60 Hz Tactical Radar / Imagined Future PIP card |
| `B` | Toggle live & anticipated bounding-box overlays |
| `S` | Toggle frame-locked viewport sync |
| `P` | Pause / resume live capture (releases held keys while paused) |
| `R` | Start / stop H.264 MP4 HUD recording (requires `av`) |

---

## Related docs

- [docs/OMNI.md](../../docs/OMNI.md): FOLO-Omni architecture, bridges, training modes, and inference engines.
- [examples/omni-dashcam/README.md](../omni-dashcam/README.md): real-world urban dashcam Vision + World + RL/MPC pipeline.
- [examples/omni-arena/README.md](../omni-arena/README.md): synthetic 6-axis Vision + World showdown.
- [examples/colab/README.md](../colab/README.md): running FOLO training and GPU labeling on Google Colab.
- [examples/README.md](../README.md): all worked FOLO examples.
