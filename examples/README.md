# FOLO Examples

All worked FOLO examples, applications, Colab notebooks, and showcase pipelines now live in their own dedicated
repository to keep the core [`folo`](https://github.com/himent12/folo) repository lean:

**[https://github.com/himent12/folo-examples](https://github.com/himent12/folo-examples)**

| Example | Description |
|---|---|
| [`omni-poe2`](https://github.com/himent12/folo-examples/tree/main/omni-poe2) | Path of Exile 2 60+ Hz FOLO-Omni Co-Pilot (`177–220 Hz` Hybrid/Reflex GPU path, continuous aim/keybind HUD, opt-in Win32 `SendInput` controller, and current-meta SSF build/skill-tree/item advisor) |
| [`omni-dashcam`](https://github.com/himent12/folo-examples/tree/main/omni-dashcam) | Real-world urban dashcam Vision + World + TD(λ) RL/MPC pipeline & HUD renderer |
| [`omni-arena`](https://github.com/himent12/folo-examples/tree/main/omni-arena) | 6-axis unified Vision + World showdown (`FoloOmniModel` vs standalone baselines) |
| [`world-arena`](https://github.com/himent12/folo-examples/tree/main/world-arena) | Flow-matching pixel world model synth → train → rollout → eval walkthrough |
| [`world-game-player`](https://github.com/himent12/folo-examples/tree/main/world-game-player) | Interactive 2D & 3D world-model MPC game player and dream viewer |
| [`shapes`](https://github.com/himent12/folo-examples/tree/main/shapes) | Synthetic shapes detector convergence gate (`folo train` / `folo val`) |
| [`coco`](https://github.com/himent12/folo-examples/tree/main/coco) | COCO `train2017` pretraining recipes and published baseline runs |
| [`colab`](https://github.com/himent12/folo-examples/tree/main/colab) | Google Colab GPU worker notebook (`folo_worker.ipynb`) |
| [`bench_external.py`](https://github.com/himent12/folo-examples/blob/main/bench_external.py) | Reference external detector runner for `folo bench` |

## Quickstart

```sh
git clone https://github.com/himent12/folo-examples.git
cd folo-examples
cargo build --release --bin omni-dashcam
```
