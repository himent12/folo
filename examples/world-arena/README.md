# World Arena: end-to-end flow world model walkthrough

`examples/world-arena/` runs a complete, self-contained world-model loop with zero external downloads:

1. **Synthesise** deterministic `arena` episodes in memory via `folo_data::world::create_env("arena")`.
2. **Train** a `FlowWorldModel` with `WorldTrainer` (Linear Rectified Flow, AdamW, WSD learning-rate schedule, auxiliary symlog reward & done heads).
3. **Roll out** autoregressively through `RolloutEngine` (with `ForwardPlans::run_many` on GPU).
4. **Evaluate** 1-step & multi-step horizon metrics, copy-last delta PSNR, counterfactual action sensitivity (ACS), and colour-signature entity tracking via `WorldEvaluator` and `folo_bench::world::evaluate_world_entry`.

## Commands

```sh
# Fast CPU walkthrough (`folo-world-tiny` @ 32×32, 14 epochs, ~5 s)
cargo run --release -p folo-world --example world-arena

# GPU interactive scale (`folo-world-n` @ 64×64, 25 epochs)
cargo run --release -p folo-world --example world-arena -- --gpu --scale folo-world-n --size 64 --epochs 25
```

## Flags

| flag | default | description |
|---|---|---|
| `--cpu` / `--gpu` | `--cpu` | Execution device (`Device::Cpu` or `folo_gpu::init()`) |
| `--scale` | `folo-world-tiny` | Model scale (`folo-world-tiny`, `folo-world-n`, `folo-world-s`, `folo-world-m`) |
| `--size` | `32` | Square frame resolution (must be `>= 32` and divisible by `8`) |
| `--epochs` | `14` | Training epochs |
| `--episodes` | `8` | Synthetic training episodes |
| `--steps` | `16` | Transitions per episode |

## Related docs

- [docs/WORLD.md](../../docs/WORLD.md): architecture, Rectified Flow objective, training recipe, and RTX 4080 SUPER benchmarks.
- [crates/folo-world/README.md](../../crates/folo-world/README.md): module map and tests.
- [examples/README.md](../README.md): all worked examples.
