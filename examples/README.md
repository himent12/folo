# examples

Complete, reproducible runs of FOLO with the commands that produced them, and one script for outside models.

| path | what it is | prerequisites & expected runtime |
|---|---|---|
| [`shapes/`](shapes/README.md) | the convergence smoke test ([docs/MODEL.md §10.6](../docs/MODEL.md#106-convergence-smoke-test-m2-gate)): folo-n from scratch on folo-data's synthetic shapes, 320 px, with the bar it must reach (`mAP@0.5 ≥ 0.90`, `mAP@0.5:0.95 ≥ 0.75` by epoch 30, with no non-finite loss) and measured CPU and GPU runs | Rust stable only, no downloads (~60 MB generated in ~3 s); historical AdamW reference runs took ~2.8 min on an RTX 4080 SUPER GPU and ~72 min on CPU (current `auto` selects MuSGD) |
| [`world-arena/`](world-arena/README.md) | end-to-end flow-matching world model walkthrough ([docs/WORLD.md](../docs/WORLD.md)): synthesise `arena` episodes, train `FlowWorldModel`, roll out with `RolloutEngine`, and evaluate with `WorldEvaluator` + `folo-bench` | Rust stable only, no downloads (~5 s on CPU for `folo-world-tiny` @ 32×32; GPU supported with `--gpu`) |
| [`world-game-player/`](world-game-player/README.md) | unified 2D & 3D game-playing world model runner across all 9 games (`arena`, `breakout`, `pong`, `snake`, `shooter`, `pacman`, `fps3d`, `flight3d`, `racer3d`): trains pixel/latent UNet & DiT models, benchmarks GPU MPC (`WorldPlanner`) vs Random & Scripted Oracle, dreams purely inside the model, and exports self-contained HTML5 replay & dream viewers | Rust stable only, no downloads (fast CPU smoke tests with `--size tiny`; GPU + `--amp` recommended for 128×128 latent 3D runs) |
| [`omni-arena/`](omni-arena/README.md) | 6-axis head-to-head Vision + World SOTA showdown (`FoloOmniModel` vs standalone `FlowWorldModel` & `FoloV2Model`) on identical box-annotated `arena` and `breakout` splits (clean detection, temporal occlusion recovery, zero-reencode anticipatory future detection, world rollout fidelity & counterfactual ACS, and closed-loop GPU MPC), plus RTX 4080 SUPER speed microbenchmarks (`omni_speed`) | Rust stable only, no downloads (~25 min on RTX 4080 SUPER for both 64×64 Nano environments at 200 train eps / 12 epochs; `--fast-smoke` runs in ~1 min) |
| [`omni-dashcam/`](omni-dashcam/README.md) | real-world urban dashcam Vision + World + RL/MPC pipeline on `vijpandaturtle/roadscapes-video` (576 train + 32 disjoint unseen test clips @ 4 Hz, 192×192): 4-view TTA auto-labeling, COCO warm-started `folo-omni-s` (`28.31 M`) with EMA Self-Perceptual flow loss + TD(λ) `WorldValueHead`, `+0.5 s..+2.0 s` open-loop imagination (`20.64 → 16.32 dB`) & `FuturePyramid` box anticipation (`0.398` @ `+0.5 s`), blackout recovery, and a `1280×720` live telemetry HUD video renderer | Rust stable, GPU (RTX 4080 SUPER or Colab A100), Python (`av`, `numpy`, `pillow`), `folo-s-coco` teacher weights (~3.2 h on A100 for 20 epochs of `folo-omni-s`) |
| [`omni-poe2/`](omni-poe2/README.md) | Path of Exile 2 (PoE2) real-gameplay & Boss Arena simulator Vision + World + DreamerV3/TD-MPC2 Imagination RL/MPC bot (`192×192` @ 4 Hz, 5 combat classes `player/enemy/aoe_hazard/projectile/loot`, 8 tactical actions): HUD Life/Mana orb parser + inverse isometric optical flow, Colab GPU open-vocab + domain-fused auto-labeling, deterministic pure-Rust `Poe2BossArenaEnv` closed-loop showdown (`OmniActorCritic` 100% boss kill rate @ `177.5 Hz`), batched 8-action GPU MPC, and a `1280×720` 20 FPS Tactical Brain HUD video renderer | Rust stable (pure-Rust `sim-eval` needs zero downloads; ~9 min on RTX 4080 SUPER for `folo-omni-n` + RL); real-footage pipeline uses Python (`av`, `numpy`, `pillow`, `opencv-python-headless`) + GPU auto-labeling (`transformers` GroundingDINO / `ultralytics`) |
| [`coco/`](coco/README.md) | `folo-n`, `folo-s`, and `folo2-s` plus trained on COCO 2017: data, training, evaluation (cross-checked with pycocotools) and how the published weights (`folo-n-coco*`, `folo-s-coco`, `folo2-s-plus-coco`) were made | COCO 2017 (~26 GB extracted, plus ~20 GB if keeping ZIPs), a local or cloud GPU ([docs/CLOUD.md](../docs/CLOUD.md); `--amp` recipes require GPU tensor cores), and Python with `pycocotools` for the optional cross-check; 50–208 epochs for `folo-n` (0.314 → 0.383 val2017 AP), 56 epochs for `folo-s` (0.416 AP), or 140 epochs for `folo2-s` plus (0.430 AP, 8.11 M fused params) |
| [`colab/`](colab/README.md) | one-click Google Colab GPU worker notebook (`folo_worker.ipynb`): runs `folo serve` on a Colab T4/L4/A100/H100 runtime using your Google AI Ultra / Colab Pro+ compute units over an authenticated HTTPS tunnel (supports both release binaries and building dev branches from source) | Google Colab GPU runtime (~1 min setup for release binary; ~4 min if building from source) |
| [`bench_external.py`](bench_external.py) | runs any model on a FOLO vision benchmark and submits it as an external entry over the HTTP API (chunks passes into ≤ 32 MiB parts before the JSON wrapper — the server accepts up to 64 MiB — and ≤ 1,000 boxes/image); fill in its `predict` function ([docs/BENCH.md, Who can run](../docs/BENCH.md#who-can-run)) | Python 3.9+ standard library + your model's runtime, and a running `folo serve` with a benchmark (`bn_*`); runtime scales with your detector and benchmark pass count |

The example READMEs are pages of the docs site as well ([site/README.md](../site/README.md)). `bench_external.py` needs only the Python
standard library plus whatever the model needs:

```sh
python examples/bench_external.py --bench <benchmark id> --name my-detector
python examples/bench_external.py --server http://127.0.0.1:7878 --bench <benchmark id> --name fast --no-conditions
```

`--server` defaults to `$FOLO_SERVER`, else `http://127.0.0.1:7878`, and `--token` to `$FOLO_TOKEN`. For FOLO's own
models, a benchmark entry needs no script: see [docs/BENCH.md](../docs/BENCH.md). The measurement harnesses that
compare FOLO with Ultralytics are in [bench/](../bench/README.md).

Related guides: [docs/QUICKSTART.md](../docs/QUICKSTART.md) · [docs/MODEL.md](../docs/MODEL.md) ·
[docs/BENCH.md](../docs/BENCH.md) · [docs/BENCHMARKS.md](../docs/BENCHMARKS.md)

[Back to the repository README](../README.md)
