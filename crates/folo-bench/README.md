# folo-bench

folo-bench is the engine of FOLO's vision benchmarks ([BENCH.md](../../docs/BENCH.md)): the stress conditions that
make variants of an image, the catalog and plans, and every number of an entry's score. It is a pure library: no
files, no threads of its own (rayon data parallelism only), no server types, and every result is a function of its
inputs alone. It depends on folo-api (the wire types the scores are returned in), folo-core (the seeded RNG),
folo-data (the image decoder datasets use) and folo-vision (AP comes from its `Evaluator` and `CocoEval`, never a
second implementation). folo-server depends on it: `src/bench/` stores and schedules benchmarks and
`src/routes/bench_label.rs` serves `/api/bench`. FOLO Desktop uses it in `apps/desktop/src/api/mock_bench/`.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | `ENGINE_VERSION`, the `Error` type, the re-exports |
| `src/conditions/` | `mod.rs` (`Condition` and the parameter tables, per severity), `catalog.rs` (id, name, group, description, parameters, and the docs table), `transform.rs` (`apply`: a condition on pixels and boxes), `encoding.rs` (variant seeds, decoding, the canonical JPEG), `jpeg.rs` (its encoder: the bytes of the `image` crate's, in parallel bands; see [NOTICE.md](NOTICE.md)), `render.rs` (image file to canonical JPEG), `tests.rs` |
| `src/pixels.rs`, `src/pixels/tests.rs` | Pixel kernels: sRGB tables, seeded noise, band-streamed separable & sparse convolution, band-streamed resampling, and bit-exact parity tests |
| `src/plan.rs` | `catalog` (`GET /api/bench/catalog`), `default_plan`, `check_plan`, `variants`, and their unit tests |
| `src/source.rs` | Deterministic generated-image benchmark source (`GeneratedSourceSpec`, `GeneratedSource`, `generate_images`) wrapping `folo-data::synthetic` |
| `src/score.rs` | `evaluate`, `map`, `robustness`, `score`, `outcome`, `labels`: docs/BENCH.md's *Definitions* |
| `src/score/bootstrap.rs` | Pre-matched, bit-exact bootstrap CI resampling for `mAP@0.5:0.95` |
| `src/score/tests.rs` | Hand-worked cases and numerical parity tests for every number of the definitions |
| `src/world/` | `mod.rs` (`WORLD_BENCH_ENGINE_VERSION`, `WorldEntry`, `WorldStepPrediction`, `OracleEnvEntry`, `CopyLastEntry`, `ConstantActionEntry`, `NoisyOracleEntry`, `NoForkEntry`), `config.rs` (`WorldBenchConfig` + validation), `report.rs` (`WorldEnvReport`, `WorldBenchReport`, `WorldBenchSummary`, deterministic `fingerprint()`) |
| `src/world/eval/` | 4-axis evaluation engine: `mod.rs` (`evaluate_world_suite`, `evaluate_world_entry`, validation), `horizon.rs` (ground-truth episode generation & horizon/reward/done scoring), `counterfactual.rs` (Axis 2 case generation, rollout & scoring), `tracking.rs` (Axis 3 entity colour probes, HUD cropping & tracking metrics) |
| `src/omni/` | 6-axis unified Vision-World benchmark suite (`folo_api::OmniEvalReport`), opt-in unprivileged action-free autonomous forecasting (`Axis 3b`) and passive stress detection (`Axis 2b`), zero-shot unseen-venue generalization benchmark, Stochastic Ambiguity multimodal testbed, plus zero-`libm` calibration & OOD metrics: `mod.rs` (`OmniEntry` with optional `last_uncertainty`, `OmniStepOut`, `OmniForecastOut`, `OmniBenchError`), `config.rs` (`OMNI_BENCH_ENGINE_VERSION`, `OmniBenchConfig`), `stress.rs` (deterministic zero-`libm` `occlusion`, opt-in `sustained_occlusion`, `noise`, `low_light`, `motion_blur`), `eval/` (`mod.rs`, `autonomous.rs`, `counterfactual.rs`, `fingerprint.rs`, `calibration.rs`: `evaluate_omni_entry`, `evaluate_omni_calibration`, `OmniCalibrationReport`, `compute_ece_brier`, `compute_aurc`, `compute_auroc`, prior-mismatch OOD probe, and 128-bit FNV-1a fingerprints), `entries.rs` (`OmniOracleEntry`, `CopyLastOmniEntry`, `StatelessOracleVisionEntry`), `generalization/` (`mod.rs`, `venues.rs`, `entries.rs`: `evaluate_omni_generalization`, `OmniGeneralizationConfig::default_rooms`, `LightingShift`, `CameraShift`, box-IoU entity tracking, `ProceduralOracleOmniEntry`, `ProceduralCopyLastEntry`), `multimodal/` (`mod.rs`, `scenarios.rs`, `baselines.rs`, `eval.rs`: `AmbiguousScenario`, `MultimodalOmniEntry`, `evaluate_omni_multimodal`, Best-of-K / CRPS / Brier / spread-skill metrics, and `OracleMultimodalEntry` / `ModeAverageBaselineEntry` / `CopyLastMultimodalEntry`), `tracker_entry/` (`mod.rs`: `StaticFrameDetector`, `PredictorFrameDetector`, `ClosureFrameDetector`, `DetectorTrackerOmniEntry`, `OracleDetectorTrackerEntry`; `compare.rs`: zero-`libm` `evaluate_tracker_comparison` head-to-head linear/nonlinear & tracking identity evaluator), `readiness/` (`mod.rs`, `tracker.rs`, `eval.rs`: 8-capability real-world readiness evaluator `evaluate_omni_readiness` + `DetectorKalmanTrackerEntry` baseline), and `long_memory/` (`mod.rs`, `scene.rs`, `baselines.rs`: 1, 5, 10, and 30 second anti-shortcut fixed-occluder long-horizon occlusion memory benchmark, `LONG_MEMORY_BENCH_VERSION`, `LongMemoryConfig`, `LongMemoryEntry`, `evaluate_long_memory`, `OmniEntryLongMemoryAdapter`, and 3 reference baselines) |
| `tests/common/mod.rs` | Shared integration test helpers (`in_pool`, `assert_thread_deterministic`, `assert_json_roundtrip`, NaN-safe `assert_close_f64`, error assertions, `fnv64`, and composable `WrapOmni` test wrapper) |
| `tests/golden.rs` | Golden digests of every condition's pixels, the canonical JPEG, and one score |
| `tests/determinism.rs` | Variants and scores are identical for 1, 2, 3 and 8 rayon threads |
| `tests/world_bench.rs` | Oracle vs copy-last separation, golden fingerprints across rayon thread counts, config validation & JSON safety, counterfactual fork-vs-reset parity |
| `tests/omni.rs` | 6-axis unified Vision-World oracle upper bounds, copy-last & stateless-vision separation, occlusion recovery, determinism & 128-bit fingerprint stability, fork parity, MPC, and JSON round-trip |
| [tests/omni_suites/main.rs](tests/omni_suites/main.rs) | Specialized Omni benchmark tests in one binary. Run a single topic with `cargo test -p folo-bench --test omni_suites long_memory::`. |
| `tests/omni_suites/autonomous.rs` | Unprivileged action-free autonomous forecast (`Axis 3b`) and passive stress detection (`Axis 2b`) separation (`CopyLastOmniEntry` vs `OmniOracleEntry`), optional action forecasting, consistency guards, and 128-bit fingerprint determinism |
| `tests/omni_suites/calibration.rs` | Analytical zero-`libm` ECE, Brier, AURC, and Mann-Whitney U AUROC checks, thread-independent `evaluate_omni_calibration` determinism, and prior-mismatch OOD / abstention probe tests |
| `tests/omni_suites/generalization.rs` | Zero-shot unseen-venue generalization oracle/copy-last separation, `LightingShift` & `CameraShift` transforms, box-IoU entity tracking, 128-bit fingerprint stability across rayon threads, and JSON round-trip |
| `tests/omni_suites/long_memory.rs` | 1, 5, 10, and 30 second (`[30, 150, 300, 900]` frames @ 30 FPS) long-horizon occlusion memory curves across stateless, short-buffer (30-frame), and persistent-slot baselines, anti-shortcut fixed-occluder & anti-gaming checks, continuous boundary displacement checks, temporal adapter tests, determinism, JSON round-trip, and config validation |
| `tests/omni_suites/multimodal.rs` | Stochastic ambiguity testbed strict-properness proof (oracle vs mode-average, single-mode collapse & copy-last on CRPS, min-FDE, oracle-K mAP@50, and mode coverage) and rayon thread-count determinism |
| `tests/omni_suites/readiness.rs` | 8-capability Omni real-world readiness determinism across rayon threads & `detect_ms`, Kalman tracker vs stateless occlusion separation, oracle upper bounds, config validation, and `OMNI_BENCH_ENGINE_VERSION == 1` guard |
| `tests/omni_suites/tracker_h2h.rs` | Head-to-head `OmniOracleEntry` vs `OracleDetectorTrackerEntry` vs `StatelessOracleVisionEntry` separation across alternating occlusion, `sustained_occlusion`, linear vs nonlinear event forecasts, Object ACS, and tracking identity |
| `benches/conditions.rs` | Every condition at severity 3 on a 1280 x 720 image (`FOLO_BENCH_IMAGE=<file>` for a real one) |
| `benches/score.rs` | Scoring 500 images, at about 30 and at 300 detections per image |
| `examples/contact_sheet.rs` | Contact sheets of every condition at every severity, for looking at a real photo |

## Start here

1. `Condition` in `src/conditions/mod.rs`: the twelve conditions, and the rules on resolution and determinism.
2. `apply` in `src/conditions/transform.rs` and `render` in `src/conditions/render.rs`: how a variant is made.
3. `check_plan` and `default_plan` in `src/plan.rs`: what a plan may contain.
4. The module docs of `src/score.rs`, then `evaluate` and `score`: how an entry is graded.
5. `ENGINE_VERSION` in `src/lib.rs` and `tests/golden.rs`: what makes two benchmark results comparable.

## The golden test and `ENGINE_VERSION`

`ENGINE_VERSION` goes into every benchmark's fingerprint, so entries graded by different engines never compare as
equal. `tests/golden.rs` pins the pixels of every condition, the canonical JPEG of two variants and the total of a
hand-built entry, on every machine and thread count. A failure there means the engine computes something else than it
did. If that is intended (a condition or a definition of the score changed on purpose), bump `ENGINE_VERSION`, update
the `assert_eq!(ENGINE_VERSION, ..)` in the test, and re-bless the constants with the values the failure prints. If it
is not intended, the change has a bug.

## Common changes

| To do this | Touch these files |
|---|---|
| Change what a condition does | Its parameter table in `src/conditions/mod.rs` or its code in `transform.rs` / `src/pixels.rs`; `src/conditions/tests.rs`; bump `ENGINE_VERSION` and re-bless `tests/golden.rs`; BENCH.md (Conditions): regenerate its table with `FOLO_BLESS=1 cargo test -p folo-bench docs_table_is_in_step` |
| Add a condition | A variant of `Condition` and its parameter table (`src/conditions/mod.rs`); `ALL`, `id`, `name`, `group`, `description` and the parameters in `catalog.rs`; its arm in `apply` (`transform.rs`); `src/conditions/tests.rs`; a `PIXELS` entry in `tests/golden.rs` (in `Condition::ALL` order) with an `ENGINE_VERSION` bump; the count in the `src/lib.rs` docs; BENCH.md (the table, as above) |
| Change a definition of the score | `src/score.rs`; `src/score/tests.rs`; bump `ENGINE_VERSION` and re-bless `tests/golden.rs`; BENCH.md (*Definitions*) |
| Change what a plan may contain | `check_plan` and its unit tests in `src/plan.rs`; API.md (*Vision benchmarks*) |
| Change world-model benchmark metrics or probes | `src/world/{config,report,mod}.rs` and `src/world/eval/`; bump `WORLD_BENCH_ENGINE_VERSION` and re-bless `tests/world_bench.rs`; BENCH.md (*World model benchmarks*) |
| Change unified Vision-World (`omni`) metrics or stress generators | `src/omni/{mod,config,stress,entries}.rs` and `src/omni/eval/`; bump `OMNI_BENCH_ENGINE_VERSION`; update `tests/omni.rs` |
| Change the 1–30s long-horizon occlusion memory benchmark | `src/omni/long_memory/{mod,scene,baselines}.rs`; bump `LONG_MEMORY_BENCH_VERSION`; update `tests/omni_suites/long_memory.rs`, `docs/BENCH.md`, and `docs/OMNI.md` |

## Tests and benchmarks

```sh
cargo test -p folo-bench
cargo bench -p folo-bench --bench conditions
cargo bench -p folo-bench --bench score
cargo run -p folo-bench --release --example contact_sheet -- <image> <out dir> [<COCO instances.json>]
```

Nothing here needs a GPU, and no test is `#[ignore]`d. CI runs the golden test on Linux and Windows.

## Further reading

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [BENCH.md](../../docs/BENCH.md): what a benchmark is, the conditions, the score and its definitions.
- [API.md](../../docs/API.md), *Vision benchmarks*: the HTTP side, served by folo-server.
- Neighbours: [folo-vision](../folo-vision/README.md) (AP), [folo-data](../folo-data/README.md) (decoding),
  [folo-server](../folo-server/README.md) (storage, scheduling, routes).
