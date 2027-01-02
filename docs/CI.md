# CI

Eight workflows check the code, one per part of the repo (a ninth, `release.yml`, builds releases: docs/RELEASE.md).
A pull request runs only the ones whose files it touches (`paths` filters). A push to `main` runs all of them, so a
filter that misses a dependency shows up there; only `arm.yml` keeps its filter on `main`. During a series of merges
not every one is tested ([Rust workspace](#rust-workspace)).

| workflow | runs for | what it does |
|---|---|---|
| `ci.yml` | everything except `apps/studio/`, `site/`, `design/`, `apps/desktop/`, `docs/img/` and the other workflows (plus the few files in those folders that a Rust test reads: the package versions and Studio's command-line fixtures) | Three Rust shards on each of Linux and Windows (`check`, `engine`, `apps`). Linux also checks formatting and requires ONNX parity. |
| `arm.yml` | `crates/folo-core/`, `Cargo.toml`, `Cargo.lock`, `.cargo/**`, `rust-toolchain.toml`, `tools/test-tmp.sh` and `.github/workflows/arm.yml`, on `main` too | `cargo test --locked -p folo-core` on 64-bit ARM Linux ([ARM](#arm)) |
| `web.yml` | `apps/studio/`, `design/`, the shared leaderboard exporter in `tools/charts/` and `.github/workflows/web.yml` | `check`: `npm ci`, `npm run check`, `npm test` and `node --test ../../tools/charts/leaderboard.test.mjs` (from `apps/studio/`). `qa (1/3)` to `qa (3/3)`: `npm run qa`, the layout checks on the production build (blank sections, overflow, covered controls and cut selects at tablet and phone sizes, and Overview at 1280 px, apps/studio/DESIGN_DIRECTION.md §6; the runner's Chrome, else Playwright's headless Chromium), a third of the states each (`FOLO_QA_SHARD`); the first shard also runs `scripts/load-faults.mjs` (Studio recovers from a stylesheet or the mock module that failed to load) and the second `scripts/leaks.mjs` (the labeling pages are freed when they are left) |
| `site.yml` | every pull request (the Markdown links to files all over the repo) | `bash tools/file-size.sh` (no source file of 1000 lines or more, AGENTS.md), `python3 tools/changelog.py --check` and its test (the entries in [changelog.d](../changelog.d/README.md)), `node tools/charts/render.mjs --check` (the committed charts match their data, docs/BENCHMARKS.md, Charts), then the docs site: `npm ci && npm run check && npm run build` in `site/`, which fails on a broken link, anchor or image in the Markdown (site/README.md). Chrome checks figure layouts, interactive settings and downloads with `npm run check:charts` and `npm run check:detectors`. Runners without Chrome use Playwright’s headless Chromium for both checks. Successful pushes to `main` also package the [offline detector chart](../site/README.md#compare-detectors-offline) as the `folo-detectors` artifact |
| `wasm.yml` | `crates/folo-wasm/` and the crates it depends on, `Cargo.toml`, `Cargo.lock`, `.cargo/**`, `rust-toolchain.toml`, `scripts/build-wasm.sh` and `.github/workflows/wasm.yml` | the browser build: `cargo clippy --locked --target wasm32-unknown-unknown -p folo-wasm -- -D warnings`, `scripts/build-wasm.sh` with the wasm-bindgen CLI matching `Cargo.lock` (docs/WASM.md), `node crates/folo-wasm/tests/js_api.mjs` (Node 22) to check how the built module reads JS values, `node crates/folo-wasm/tests/native_boxes.mjs` to compare its boxes with those of the native build, and `tsc -p crates/folo-wasm/demo/tsconfig.json` to type-check the documented JS API against the generated declarations |
| `desktop.yml` | `apps/desktop/` (the app and folo-ui), `design/`, the crates the app builds, root `Cargo.toml`, `.cargo/**`, `tools/test-tmp.sh` and `.github/workflows/desktop.yml` | FOLO Desktop and folo-ui (below). `desktop (windows)`: fmt, clippy and the tests of both, again for folo-ui with its portable-text and winit features, and the temp-dir hygiene test. `desktop (linux)`: clippy and the tests, a headless screenshot, and folo-ui type-checked for macOS |
| `python.yml` | `python/`, `tools/test-tmp.sh` and `.github/workflows/python.yml` | the Python SDK's tests without its native library and without a Rust build: `sdk (linux, 3.9)` on the oldest Python that it supports, and `sdk (windows, 3.12)`. Both run them with no package installed, and again with NumPy and Pillow. Tests of native code skip here and run in `ci.yml` |
| `wheels.yml` | `scripts/*.py`, `python/folo/`, `python/pyproject.toml`, `python/README.md`, the license files and `.github/workflows/wheels.yml` | `python -m unittest discover -s scripts` on Linux and Windows: the packager of the Python wheels (`scripts/build_wheel.py`) on synthetic binaries, with Python 3.11, in seconds and without a Rust build. `release.yml` builds the real wheels, installs them and runs them (docs/RELEASE.md, Python wheels) |

## Rust workspace
`ci.yml` runs three shards in parallel on each OS.

- **`check`** runs `cargo clippy --locked --workspace --all-targets -- -D warnings`, which also fails on an outdated
  `Cargo.lock`. On Linux it first runs `cargo fmt --all -- --check`, and at the end `cargo check --all-targets --target
  aarch64-apple-darwin` for the engine crates and `folo-ffi`. That type-checks them with their tests and benches for
  macOS, where FOLO is built from source. Nothing is linked or run there. It also shows when a test uses something that
  only x86-64 has: then `cargo test --workspace` would not compile on any ARM machine. `folo-cli`, `folo-server` and the
  crates around them are not part of it, because TLS libraries (`ring`, `aws-lc-sys`) compile C and would need a macOS
  compiler.
- **`engine`** runs `cargo test` for `folo-core`, `folo-gpu`, `folo-nn`, `folo-data`, `folo-vision`, `folo-world`
  and `folo-omni`.
- **`apps`** runs `cargo test --workspace` with `--exclude` for exactly those seven crates. Together the test
  shards cover the whole workspace on each OS. New crates under `crates/*` automatically run in `apps`.

A new push to a pull request cancels the run before it. A push to `main` leaves the run alone that has started, and
replaces the one that waits behind it, so some merges are never tested on their own. A green run on `main` holds for its
own commit, which can be some merges old: compare its SHA with the newest commit before you rely on it. `arm.yml` does
the same. The other workflows in the table still cancel on `main` too.

`rust (linux, engine)` and `rust (linux, apps)` require ONNX export parity (docs/CLI.md, ONNX export):
`crates/folo-vision/tests/model/onnx.rs` (in `engine`) and `crates/folo-cli/tests/onnx.rs` (in `apps`) run the
exported graphs in onnxruntime. Both Linux test shards provide a Python 3.12 venv with pinned `onnx`,
`onnxruntime`, `numpy`, `pillow` and `pycocotools` and set
`FOLO_ONNX_REQUIRED=1` so a missing or broken venv fails the test.

The Linux engine job also runs `python -m unittest discover -s bench/baselines -p "test_*.py"`.
These standard-library tests check the benchmark schedule, recompute [detector latency](BENCHMARKS.md#prediction-latency)
from the individual timings and verify the published table. CI needs no detector weights or COCO images for this check.
It then runs `scripts/test_convert_backbone.py` ([scripts/README.md](../scripts/README.md)) with the ONNX venv: that
test needs NumPy, so `wheels.yml` skips it. With the same venv it runs the tests of
[`bench/rf100vl`](../bench/rf100vl/README.md): the scoring against pycocotools, and the runner, its variants and the report
with a stand-in for `folo`. They train nothing and download nothing. Last come the tests of `bench/fusion`, on small
made-up data: the [paired AP intervals](../bench/README.md#paired-coco-ap-from-saved-results) against pycocotools on really
copied images, and the scripts that fit the detector's calibration tables. Without pycocotools they fail instead of skipping.
The Linux `apps` job similarly builds `folo-ffi` and `folo-cli` and runs the stdlib-only Python SDK test suite
(`python -m unittest discover -s python/tests -p "test_*.py"`) through `tools/test-tmp.sh` against the freshly built
`libfolo_ffi.so` ([PYTHON.md](PYTHON.md)). It then runs `TestImageNormalization`, `test_runtimes`, `test_solutions` and
`test_docs_examples` with the pinned ONNX interpreter, requiring its packages so that the array tests and the parity of
exported models with the weights run even on a clean runner.

`test_docs_examples` runs every Python example of [PYTHON.md](PYTHON.md), [QUICKSTART.md](QUICKSTART.md) and
[python/README.md](../python/README.md) in a folder of its own, with tiny models and with stand-ins for OpenCV and ffmpeg,
which check neither the source nor most of the other arguments. No example should need a network: connections from Python are
refused, and the address for weights leads nowhere. This is no sandbox, though. The `folo` program is a process of its own.

An example fails when it stops with an error, or when it uses a name that neither it nor an earlier one on the page defines.
The message names the file and the line. The lists at the top of the test hold the names that the text leaves to the reader
(`LEFT_OPEN`) and what is not run as written, such as 100 epochs (`SHORTER`). The test does not check whether a comment in an
example is true. Its output lists the seconds of each example, the slowest first, and the most memory that one process of the
tests has used up to then.

The Windows `apps` job runs the same suite with Python 3.12. It uses the `folo.exe` and `folo_ffi.dll` that `test apps`
has just built, so it only costs the time of the tests. `FOLO_LIB` names the library in both jobs: then a missing one fails the tests
instead of skipping them.

On GitHub-hosted runners, each shard sets `CARGO_BUILD_JOBS=$(nproc)` to match the available CPUs and uses its
own `Swatinem/rust-cache` key. The default `jobs = 8` in `.cargo/config.toml` would schedule twice as many build
jobs as a 4-vCPU runner has CPUs.

The Linux SDK step cannot reuse all artifacts from the preceding `test apps` step because the Rust tests enable
extra dependency features, including `serde_json/float_roundtrip`, which forces `cargo build -p folo-ffi -p folo-cli`
to rebuild `serde_json` and its dependents. To reduce that rebuild time, this command alone overrides `opt-level = 0`
for `folo-world` and `folo-omni` (normally `3`) and for `folo-server`, `folo-mcp` and `folo-cli` (normally `1` in
`[profile.dev.package]`). The SDK test suite uses the CLI to generate a dataset, train a small detector and compare
predictions. The shared library and its entire dependency tree keep the normal dev settings. The overrides leave
Rust tests, local builds and releases unchanged.

On Windows, `ci.yml` sets `CARGO_PROFILE_DEV_DEBUG=0` and adds `-C link-arg=/DEBUG:NONE` to `RUSTFLAGS` so
rust-lld skips merging and writing a PDB for each test binary. Failures still report the test name and panic
location (`file:line`). Local builds keep `debug = "line-tables-only"` for backtraces.

## ARM
`arm.yml` runs the tests of `folo-core` on GitHub's `ubuntu-24.04-arm`. All other jobs run on x86-64, where the CPU
kernels use AVX2 or AVX-512. An ARM machine runs the portable kernels instead, and the arm64 Linux wheel and the macOS
program ship them (docs/RELEASE.md).

- It tests results, not speed. The times of a shared runner say nothing about an ARM machine.
- The finished ARM wheel predicts only in `release.yml`, where it has to find the boxes of the x86 build
  (docs/RELEASE.md, Python wheels).
- It runs only when `folo-core` or what builds it changes, on `main` too: hosted jobs share one limit, and `folo-core`
  depends on no other crate of this repository.
- `--no-fail-fast` shows every failure of a run, not only those of the first test program.
- Tests of AVX2 and AVX-512 code do nothing there.
- There is no Rust cache. `folo-core` needs few other crates, and a cache would push a larger one out of the 10 GB that
  the repository has.

## FOLO Desktop
`desktop.yml` checks the desktop workspace (`apps/desktop`: the app and `ui/`, folo-ui) with `--workspace`, since a
bare `cargo test` there builds only the app.

- **`desktop (windows)`**, where the app ships: `cargo fmt --check`; clippy of the workspace; clippy of folo-ui with
  `--features portable-text,winit,test-support` (the cosmic-text backend the deterministic text tests use, and
  the winit backend, both opt-in on Windows); the tests of the workspace and of folo-ui with those features,
  through `tools/test-tmp.sh`; and the temp-dir hygiene test (ci.yml does not run for a change to the app alone).
- **`desktop (linux)`**: clippy and the tests of the workspace (through `tools/test-tmp.sh`) on Linux, where the winit backend and cosmic-text are
  plain dependencies. Every test is headless, so no display is needed. Building needs no system package: wayland
  and Xlib are loaded at run time (`wayland-sys` and `tiny-xlib` on their `dlopen` features; pkg-config is only
  asked for the library folder and may be missing), `drm-sys` ships its bindings, and the C crypto code (`aws-lc-sys`, for
  the HTTP client's TLS) needs only the runner's C compiler. Then a smoke test: `folo-desktop --scenario overview
  --shot <png>` must exit 0 and write a 1280 x 800 PNG, which runs the whole UI stack (runtime, layout,
  cosmic-text, the renderer) on the headless platform.
- **macOS, in the Linux job:** `apps/desktop/tools/cross-check.sh` with `CROSS_TARGETS="aarch64-apple-darwin
  x86_64-apple-darwin"` runs `cargo check` and `cargo clippy -D warnings` on folo-ui for both targets. This proves
  that folo-ui (the winit backend and cosmic-text on macOS, AppKit through objc2) type-checks and lints for macOS.
  It does not prove that it links or runs there: nothing is linked or run on macOS, and no macOS runner is used.
  The app crate is not checked for macOS: `aws-lc-sys` (the HTTP client's TLS) compiles C for the target in its build
  script, so `cargo check -p folo-desktop --target aarch64-apple-darwin` needs a C compiler for macOS. On
  Windows it fails there (`failed to find tool "cc"`); a Linux runner has no macOS SDK either.

## Keeping CI fast
- **Tests are quick or they are not in the suite.** A test trains the smallest model on a handful of small images
  for a few steps; several tests that need the same run or server share it. Aim for under a second per test.
  `#[ignore]` is for tests that need what CI does not have (network, credentials, a download) and for a documented
  manual acceptance run (docs/MODEL.md §10.4, the overfit test), not for slow ones.
- **The dev profile** (root `Cargo.toml`) defaults to `opt-level = 3` for runtime dependencies and the six crates
  that tests use to train and predict (folo-core, folo-nn, folo-data, folo-vision, folo-world and folo-omni).
  Add new non-engine crates to `[profile.dev.package]` at level 1 for faster rebuilds. Each named override
  also applies to the crate's own build script. Setting `CARGO_PROFILE_DEV_OPT_LEVEL=0` locally lowers the
  default for the engine and runtime dependencies and can slow training tests. Named overrides still win.
  A level 3 wildcard (`[profile.dev.package."*"]`) would override Cargo's cheaper settings for third-party
  build scripts, procedural macros and their dependencies, adding work even to a clean `cargo clippy`.
  To check a profile change with default settings, run `cargo clippy -p folo-core -p folo-api --lib --timings -vv`
  with an empty target directory. Check the compiler commands for level 0 on `syn` and `thiserror-impl`
  (no `-C opt-level` flag), `-C opt-level=1` on `folo-api` and `-C opt-level=3` on `folo-core` and `rayon`.
  Local builds keep line tables for backtraces, reducing the debug info each test binary needs to link.
  FOLO Desktop's dev profile (`apps/desktop/Cargo.toml`) follows the same pattern: `[profile.dev]` defaults to
  `opt-level = 2` with `debug = "line-tables-only"` for engine and runtime dependencies, and `[profile.dev.package]`
  overrides `folo-desktop` and `folo-ui` to `opt-level = 1` (each named override also applies to that crate's own
  build script). Setting `CARGO_PROFILE_DEV_OPT_LEVEL=0` locally lowers the default for engine and runtime
  dependencies while keeping the two named overrides at level 1. Avoiding a wildcard override keeps third-party build
  scripts, procedural macros and their host dependencies at Cargo's level 0 default. With the default profile
  settings and matching features, it also stops Cargo from rebuilding shared host crates (and on Linux, the
  `aws-lc-sys` and `ring` native build scripts via `cc` → `libc`) between `cargo clippy --workspace --all-targets`
  and `cargo test --workspace`. To check the Desktop profile with default settings, run
  `cargo clippy -p folo-ui --lib --timings -vv` in `apps/desktop` with an empty target directory and check the
  compiler commands for level 0 (no `-C opt-level` flag) on host `syn` (`--emit=dep-info,metadata,link`) and
  procedural macros such as `thiserror-impl` (Linux) or `windows-implement` (Windows), `-C opt-level=1` on `folo-ui`
  and `-C opt-level=2` on `taffy`. On Windows, every build links with rust-lld, which ships with the toolchain
  (`linker` in `.cargo/config.toml`), instead of link.exe; it needs no extra install on a runner
  (apps/desktop/README.md has the numbers).
- **A new job needs a reason to run on every pull request.** Give a new part of the repo its own workflow with a
  `paths` filter, as above. If a Rust test starts reading a file under `apps/studio/`, `site/`, `design/` or
  `apps/desktop/`, add that file to `ci.yml`'s `paths`.
- **The layout QA runs on the production build**, served as static files: every state opens a fresh browser context
  with an empty cache, and the build is one script where the dev server answers a request per module. Phone states
  are checked once, under a coarse pointer (the stricter case). A state still costs a few CPU seconds of browser
  work (the page runs seconds of simulated time), so CI splits the states over three runners.

## Test temp dirs
Tests make their scratch folders with `folo_test_support::TestDir` (`crates/folo-test-support`): a fresh
`folo-<tag>-<pid>-<n>` folder under `FOLO_TEST_TMP` when that is set, else the system temp dir, removed when the guard
drops, also when the test panics. A spawned `folo serve` / `folo train` / `folo mcp` sits in a `ChildGuard` that kills
it first, since Windows cannot delete files a running process holds open. `crates/folo-test-support/tests/hygiene.rs`
fails on any `std::env::temp_dir()` in a crate's `src/` or `tests/` (and in `apps/desktop/src`, and folo-ui's `src/`,
`tests/` and `examples/`), so a new test cannot
bypass the guard by accident. (Before this, `cargo test --workspace` runs left `folo-*` folders behind; 3,209 of them,
about 20 GB, once filled a system drive.)

CI runs `cargo test` (the `rust` jobs in `ci.yml` and the `desktop` jobs in `desktop.yml`) through `tools/test-tmp.sh`. The script points `FOLO_TEST_TMP` and
the temp dir itself (`TMPDIR`, `TMP`, `TEMP`) at a new `$RUNNER_TEMP/test-tmp.XXXXXX`, one per run, so concurrent runs
never share it. Test files therefore land on the runner's work drive, not in the user's %TEMP%.
After the run it fails the step, listing the entries, if any `folo-*` entry is left there. Because the temp dir is
redirected too, the check also catches a binary that writes to the temp dir. Locally:
`TEST_TMP=/tmp/folo-test-tmp bash tools/test-tmp.sh cargo test --workspace` (`TEST_TMP` is the parent folder).
`FOLO_TEST_TMP` must be an absolute path, since cargo runs each test binary in its own package folder.

## Runners
All workflows run on GitHub-hosted runners:

- `ubuntu-latest` for Linux CI and release jobs (except `sdk (linux, 3.9)` in `python.yml`, which pins `ubuntu-24.04`,
  and the Linux CLI build, x86-64 manylinux wheel, and Linux install test in `release.yml`, which use `ubuntu-22.04`,
  docs/RELEASE.md, Runners)
- `windows-latest` for Windows CI and release jobs
- `macos-latest` for optional macOS release builds (`FOLO_RELEASE_MACOS=false` skips them)
- `ubuntu-24.04-arm` for `arm.yml` and the optional arm64 Linux Python wheel (`FOLO_RELEASE_LINUX_ARM64=false` skips it)

GitHub-hosted runners have no GPU, so tests that require a GPU skip there.

CI jobs cache their builds with `Swatinem/rust-cache` and the npm cache of `actions/setup-node`. Release builds
(`release.yml`) are the exception: they always start from an empty `CARGO_TARGET_DIR` in `$RUNNER_TEMP` with no
`rust-cache`, so no stale artifact reaches a shipped binary (docs/RELEASE.md, Runners).
