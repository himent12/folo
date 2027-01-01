# Releasing FOLO

Releases are built by `.github/workflows/release.yml`. Nothing is published automatically: a tag produces a
**draft** GitHub Release that a person reviews and publishes.

## Version
`[workspace.package] version` in the root `Cargo.toml` is the single source of truth. Every workspace crate
inherits it (`version.workspace = true`), `folo --version` and `folo-desktop --version` print it, and
`crates/folo-cli/tests/version.rs` fails when `apps/studio/package.json`, `site/package.json`, their lock files,
`python/pyproject.toml` or `apps/desktop/Cargo.toml` (its own cargo workspace, so it cannot inherit) disagree. The release workflow refuses a tag that is not `v<version>`; a version
with a pre-release suffix (`0.2.0-rc.1`) makes a pre-release.

Between releases, `main` has a development version: the next release's number with `-dev` (`0.2.0-dev`; `0.2.0.dev0`
in a wheel's name). So a build of `main` is not taken for the last release, and pip installs it over that release. It
is never released: the workflow refuses its tag. Builds without a tag, such as a pull request's, accept it.

## Cutting a release
1. **Bump the version** on a branch (`release/v0.2.0`):
   - `Cargo.toml`: `[workspace.package] version = "0.2.0"`
   - `apps/studio/package.json` and `site/package.json`: `"version": "0.2.0"`, then `npm install` in `apps/studio/` and in `site/`
     to refresh their `package-lock.json`
   - `apps/desktop/Cargo.toml`: `[package] version = "0.2.0"`
   - `python/pyproject.toml`: `[project] version = "0.2.0"`, and `__version__` in `python/folo/__init__.py`
   - refresh both lock files, which the release builds use with `--locked`: `cargo check --workspace` at the root
     and `cargo check --workspace` in `apps/desktop/`
   - `cargo test -p folo-cli --test version` checks they agree.
   - `python3 tools/changelog.py` moves the entries of [changelog.d/](../changelog.d/README.md) into `CHANGELOG.md`, under
     Unreleased, and deletes their files. It changes nothing if an entry or a heading has a mistake.
   - turn that list into the version's section by hand (grouped as Engine, Training, Inference and export,
     Server/API/MCP, Studio, Desktop, Docs, Known issues; compare it with `gh pr list --state merged`), and leave an
     empty `## Unreleased` above it. Open the PR as usual and land it.
2. **Rehearse the tag** on the merged `main`, without creating anything:
   ```sh
   gh workflow run release.yml --ref main -f tag=v0.2.0          # add -f macos=false to skip the macOS build
   gh run watch "$(gh run list --workflow release.yml --event workflow_dispatch --limit 1 --json databaseId --jq '.[0].databaseId')"
   ```
   This is the tag build minus the release: the tag check against the version, every build and smoke test, the
   checksums, the install-script test, and (in the `release` job's summary) a preview of the generated release
   notes and what would happen to the draft. The assets are uploaded as the run's `release-<version>` artifact.
   Download it (`gh run download <run id> -n release-0.2.0 -D dist`) to try the binaries before tagging (see
   [Checking a build](#checking-a-build)).
   A green run is not enough for the optional wheels (Linux on arm64, macOS): look in its summary for `this release has
   no … wheel`. That wheel failed to build, or it did not find the [recorded boxes](#python-wheels). A wheel that a
   repository variable switches off ([Runners](#runners)) is not named there.
3. **Check that no changelog entry came in late.** An entry that was merged after step 1 would appear under the next
   version, although its change is in this one. Look at the very commit that you release:
   ```sh
   git fetch origin && git ls-tree --name-only origin/main changelog.d/    # must print only changelog.d/README.md
   git rev-parse origin/main                                              # the commit to tag or to dispatch
   ```
   With another entry, run the script again, and move its entries from Unreleased into the version's section. If `main`
   moves on before the next step, check again: the tag, or the commit that the dispatched run shows, must be this one.
4. **Create the draft**, either way:
   - **Tag `main`** and push the tag:
     ```sh
     git switch main && git pull --ff-only
     git tag -a v0.2.0 -m "FOLO 0.2.0" && git push origin v0.2.0
     ```
     The workflow runs again for the tag and creates the draft release `FOLO 0.2.0` with generated notes and every
     asset.
   - **Or dispatch with `draft`**, which creates the same draft without creating the tag:
     ```sh
     gh workflow run release.yml --ref main -f tag=v0.2.0 -f draft=true
     ```
     The draft targets the dispatched commit, and GitHub creates the tag `v0.2.0` there when the draft is published.
     This also works from the release branch, to review a draft before the PR lands; then dispatch again on the
     merged `main` before publishing, so the draft (and the tag publishing creates) points at `main`'s commit. A
     re-run for an existing draft moves its target to the new commit and replaces its assets. It refuses when the
     tag already exists at another commit.
5. **Review the draft** (`gh release view v0.2.0`, or Releases on GitHub):
   - the assets: three CLI archives (macOS may be missing if its optional build failed or was skipped, see
     [Runners](#runners); the run's summary says so), `folo-desktop-x86_64-pc-windows-msvc.zip`,
     `folo-wasm.tar.gz`, `install.sh` and `install.ps1`, the [Python wheels](#python-wheels) (up to four), a `.sha256`
     per asset and `SHA256SUMS`;
   - the notes: edit them into the release notes (highlights, benchmarks, known issues; from the CHANGELOG section),
     `gh release edit v0.2.0 --notes-file notes.md`. A re-run of the workflow for the draft keeps them;
   - optionally download an archive and run the [checks below](#checking-a-build).
6. **Publish**: `gh release edit v0.2.0 --draft=false --latest` (or "Publish release" on GitHub, with "Set as the
   latest release" ticked; [Weights releases](#weights-releases) says why the flag matters). Only now do
   `releases/latest/download/...` and the install scripts (`scripts/install.sh`, `scripts/install.ps1`) see it.
   Check with a fresh install: `sh scripts/install.sh --dir /tmp/folo-check && /tmp/folo-check/folo --version`.
   Users install with `curl -fsSL https://github.com/himent12/folo/releases/latest/download/install.sh | sh`
   (Linux) or `irm https://github.com/himent12/folo/releases/latest/download/install.ps1 | iex` (Windows
   PowerShell); no account is needed. The scripts' token path (`GH_TOKEN`, `GITHUB_TOKEN`, else a logged-in `gh`)
   is for private forks and mirrors.

7. **Open the next version**: a PR that sets the next development version (`0.3.0-dev`) in the same files as step 1,
   without a CHANGELOG section. Merge it while nobody measures speed: the version is part of the GPU shader cache's
   key, so the first run after it compiles the shaders again.

Re-running the workflow for a tag whose draft already exists replaces that draft's assets (and removes any asset
the run did not build, so a draft never mixes commits); it refuses to touch a release that is already published. To abandon a draft, delete it and the tag
(`gh release delete v0.2.0 --cleanup-tag`) and fix forward with a new version: a published version is never
rebuilt.

## Dry runs
| how | what runs | creates a release |
|---|---|---|
| a PR touching the workflow, the install scripts, `scripts/build-wasm.sh`, `scripts/build_wheel.py`, the recorded boxes (`native_model.mjs` and `native_boxes.json` in `crates/folo-wasm/tests/`), `python/pyproject.toml`, the `Dockerfile` or `.dockerignore`, or the build scripts behind `--version` and `embed-web` | everything except macOS | no |
| `gh workflow run release.yml --ref <branch or tag>` (Actions → release → Run workflow) | everything; `macos` (default on) adds the macOS build unless `FOLO_RELEASE_MACOS` is `false` | no |
| the same with `-f tag=vX.Y.Z` | also the tag check and the notes preview | no |
| the same with `-f tag=vX.Y.Z -f draft=true` | everything | a draft (the tag is created on publish) |
| pushing a tag `v*` | everything (macOS unless `FOLO_RELEASE_MACOS` is `false`) | a draft |

A dispatch runs the workflow file of the ref it is given, so a branch can rehearse changes to the workflow itself.
To rehearse a commit that is not on a branch, put a throwaway tag on it that does not start with `v` (pushing a `v*`
tag starts a real tag build), dispatch on it, and delete it afterwards:
```sh
git tag dryrun-0.2.0 <commit> && git push origin dryrun-0.2.0
gh workflow run release.yml --ref dryrun-0.2.0 -f tag=v0.2.0
git push origin :refs/tags/dryrun-0.2.0 && git tag -d dryrun-0.2.0     # once the run is done
```

## What the workflow builds
| job | runner | output |
|---|---|---|
| `plan` | Linux | the version, the tag check (tag builds, and dispatches with `tag`) and the build matrix |
| `web` | Linux | `apps/studio/dist`: folo-wasm first (`scripts/build-wasm.sh` with SIMD128, wasm-bindgen-cli at the `Cargo.lock` version, binaryen's `wasm-opt` pinned by version and checksum), then `npm ci && npm run build`; fails unless `dist/folo-wasm/` has the module. Shared with every CLI build. Also the recorded boxes for the check of the [Python wheels](#python-wheels), and `folo-wasm.tar.gz`: a `folo-wasm/` folder with the ES module, the `.wasm`, the TypeScript declarations, docs/WASM.md as `README.md` and the licenses |
| `cli` | Windows, Linux (built in an `ubuntu:22.04` container), macOS (hosted `macos-latest`) | `folo-<target>.zip` (Windows) / `.tar.gz`: a `folo-<target>/` folder with the binary (built with `--features embed-web`), `README.md`, the licenses and `NOTICE-IJG.md` ([folo-bench's](../crates/folo-bench/NOTICE.md)) |
| `desktop` | Windows | `folo-desktop-x86_64-pc-windows-msvc.zip` with `folo-desktop.exe`, the licenses and `NOTICE-IJG.md`; built with `--profile dist` (thin LTO, one codegen unit; apps/desktop's plain `release` profile is the faster-building development one) |
| `wheel` | Windows, Linux x86_64 and arm64 (built in `manylinux_2_28` containers), macOS | `folo-<version>-py3-none-<platform>.whl`: the [Python wheels](#python-wheels) |
| `docker` | Linux | nothing: builds the [`Dockerfile`](DOCKER.md) and checks the image (its user, `folo doctor` with the embedded Studio, `folo serve` on a published port, a clean `docker stop`). No registry gets the image |
| `release` | Linux | adds `install.sh` and `install.ps1` from `scripts/`, checks every `.sha256`, writes `SHA256SUMS`, uploads everything as the `release-<version>` artifact, creates or refreshes the draft release (tags, and dispatches with `tag` and `draft`) or previews it (dispatches with `tag` only) |
| `install-test` | Linux, Windows | runs the `install.sh` / `install.ps1` assets against those assets (`--base-url`), checks the installed `folo` (and `folo-desktop`), runs the `PATH` line that `install.sh` prints, checks that a tampered archive is refused, and runs the installed Linux `folo` in an `ubuntu:22.04` container, where it must start without loader warnings |

Targets: `x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu` (runs on glibc 2.35 and newer, see below) and
`aarch64-apple-darwin` (macOS 11+). The Windows programs, `folo.exe` and `folo-desktop.exe`, have the C runtime linked
in (`+crt-static`), and their jobs fail if they link anything that a clean Windows does not have (the wheels' check,
below).
The macOS build is optional: it can fail without blocking the release, and tag builds and dispatches skip it when
the repository variable `FOLO_RELEASE_MACOS` is `false`. The desktop and wheel jobs are separate for the same reason;
the release goes out with whatever desktop build and wheels succeeded.

### Python wheels
`scripts/build_wheel.py` ([scripts/README.md](../scripts/README.md#build_wheelpy)) packs the Python SDK, the `folo-ffi`
library and the `folo` program (with Studio) into one wheel per platform:

| wheel | built on | installed and run on |
|---|---|---|
| `win_amd64` | the Windows runner | the runner, with Python 3.13 and 3.9 |
| `manylinux_2_28_x86_64` | the Linux runner, in PyPA's `manylinux_2_28` image | the runner with Python 3.13, and glibc 2.28 with Python 3.9 in that image |
| `manylinux_2_28_aarch64` (optional) | GitHub-hosted `ubuntu-24.04-arm`, the same way | the same |
| `macosx_11_0_arm64` (optional, with the macOS build) | GitHub-hosted `macos-latest` | the runner, with Python 3.13 |

"Installed and run" is `--verify`: pip installs the wheel offline into a fresh venv, `import folo` has to load the
wheel's own library, `folo.devices()` has to list the CPU, and `folo --version` has to print the release's version.

With `--boxes`, as in every wheel job, the installed wheel also predicts on the CPU and has to find the 23 boxes that the
native x86 build finds, up to rounding (0.0001 in a score, 0.05 px). The model and the picture come from formulas
(`crates/folo-wasm/tests/native_model.mjs`), so the check needs no download. It is an untrained folo-n in F32 on two
canvases. It does not cover F16, int8, the GPU or the other tasks. The job's summary shows the number of boxes, the
largest differences and the seconds. A change of `folo-core` alone does not start this workflow, so a wrong kernel in a
wheel shows up in the rehearsal, not in its own pull request.

The packager also reads the binaries and refuses a wheel whose tag promises an older glibc or macOS than they need, or
that needs the Visual C++ runtime, which Windows does not come with (the job links it in, `+crt-static`).
glibc 2.28 (RHEL 8, Debian 10, Ubuntu 20.04) is as old as it gets: the `folo` program calls `renameat2`, which is not in
2.17, the next older manylinux version. The Linux archive is a separate build and needs glibc 2.35 (see below).

The wheels are release assets only. Nothing uploads them to PyPI. Their names carry the version, since pip reads it
from there, so they have no `releases/latest/download/` address.

## Runners
The Linux and Windows jobs use the runners of `ci.yml` (docs/CI.md): the repository variables `RUNS_ON_LINUX` and
`RUNS_ON_WINDOWS` (JSON `runs-on` values) select self-hosted runners.
When a variable is unset the jobs run on GitHub-hosted runners: `ubuntu-22.04` for the Linux CLI build and
the Linux install test, `ubuntu-latest` for the other Linux jobs, `windows-latest` for Windows. The `plan` job
writes the chosen `runs-on` into each CLI matrix entry, and its summary lists them.

- **Linux on arm64 has no self-hosted runner**: its wheel always builds on GitHub-hosted `ubuntu-24.04-arm`, and the
  release waits for it. When hosted runners are unavailable, skip it with
  `gh variable set FOLO_RELEASE_LINUX_ARM64 --body false`. The release then has no arm64 Linux wheel.
- **macOS has no self-hosted runner** either: the macOS build always runs on GitHub-hosted `macos-latest`. Set
  `FOLO_RELEASE_MACOS` to `false` (`gh variable set FOLO_RELEASE_MACOS --body false`) whenever hosted runners are
  unavailable, so tag builds and dispatches skip it instead of queueing a job GitHub refuses to start (for example
  when the account's billing blocks hosted runners). A release built that way ships without the macOS archive, so
  `scripts/install.sh` fails on macOS for it and macOS users build from source.
- **Clean builds.** Every release build starts from an empty `CARGO_TARGET_DIR` in `$RUNNER_TEMP` (the runner
  deletes it after the job), on hosted and self-hosted runners alike, and there is no `rust-cache`. Release builds
  are rare and their binaries ship, so they never reuse CI's persistent target dirs: nothing stale (an older
  embedded Studio, another commit's `FOLO_GIT_SHA`, a different profile's build-script output) can reach an asset.
  The cost is a full build per run (about as long as a hosted runner took).
- **Tools.** The jobs install what they need: the Rust toolchain and targets (`dtolnay/rust-toolchain`),
  wasm-bindgen-cli at the `Cargo.lock` version (`taiki-e/install-action`, checksummed), binaryen's `wasm-opt`
  (pinned and checksummed), Node 22 (`actions/setup-node`) and Python (`actions/setup-python`, for the wheels and the
  check of the Windows programs). They rely on the runner for `bash`, `curl`, `tar`, `sha256sum`, `jq` (Linux),
  `objdump` (Linux), `docker` (Linux: the Ubuntu 22.04 build and check, with network access for apt and crates.io) and
  `gh` (Linux, the `release` job); the hosted images have them. Windows zips are written with Windows' own `tar.exe`
  (bsdtar), so 7-Zip is not needed.
- **glibc 2.35.** The Linux CLI is linked inside an `ubuntu:22.04` container (pinned by digest; `gcc` and
  `libc6-dev` from apt, the job's Rust toolchain mounted read-only, cargo running as the runner's user), so it gets
  Ubuntu 22.04's glibc whatever the runner runs. Linked on Ubuntu 24.04, std's weak `pidfd_spawnp` /
  `pidfd_getpid` imports carry a `GLIBC_2.39` version, and the loader then prints ``weak version `GLIBC_2.39' not
  found`` on every start on older systems. Two checks hold the line: the `cli` job fails when `objdump -T` shows any
  symbol version above 2.35 (weak ones included), and `install-test` runs the installed binary in `ubuntu:22.04` and
  fails if `folo --version` writes anything to stderr.
- **No debug info in the Linux programs.** It would be inside the program there: 324 of 447 MB in 0.1.0. So the `cli`
  and `wheel` jobs and the `Dockerfile` build with `CARGO_PROFILE_RELEASE_STRIP=debuginfo`, and the `cli` job fails when
  its archive still has any. A backtrace (`RUST_BACKTRACE=1`) then names functions without files and lines. To find the
  line, build the commit that `folo --version` shows without that variable. Addresses can differ, so go by the
  function's name.
- **Windows retries.** The Windows `cargo build` steps run through `tools/ci-retry.sh`, which retries once on
  the maintainers' self-hosted Windows runner when rustc crashes (docs/CI.md, Unstable self-hosted Windows host).
- **Isolation.** The CLI smoke test and the install test use a throwaway `FOLO_HOME` in `$RUNNER_TEMP`, so they
  never read the runner account's own `~/.folo` (on a self-hosted runner, a person's own). The `release` job runs
  with a `contents: write` token on the Linux runner; if that is ever a self-hosted one, docs/CI.md, Self-hosted runners, applies.

Each CLI build is smoke-tested before packaging: `folo --version`; `folo doctor --json` must report the embedded
Studio (`web_source: embedded`) with folo-wasm in it (`web_folo_wasm: true`); `folo serve --mock --port 0` must
serve `/api/health`, `/`, an SPA route, and `/folo-wasm/folo_wasm_bg.wasm` as `application/wasm` (a real module,
not the SPA fallback). The desktop build must answer `--version` with the release version and `--help`.

Apart from the wheels', asset names carry no version, so `https://github.com/himent12/folo/releases/latest/download/<asset>` always points
at the newest published release. Every archive has a `<asset>.sha256` (`<hex>  <asset>`, the `sha256sum` format);
`SHA256SUMS` lists them all.

## Weights releases

The [models-v2 release](https://github.com/himent12/folo/releases/tag/models-v2) holds
`folo-n.folo`, `folo-s.folo` and `SHA256SUMS` (the previous [`models`](https://github.com/himent12/folo/releases/tag/models) release remains up for older builds). Each detector has one public name
and one file for inference and fine-tuning. `folo_api::weights::PUBLISHED` maps the
names to the selected release and assets. The CLI, Studio, MCP and Desktop share
this catalog.

Use a new release tag for a new set of files and keep the model names stable.
Create the release with `--latest=false` so it leaves the binary installer links
alone. Include the measured settings and the minimum source revision that can
read the files. Verify both the checksums and an anonymous `folo weights pull`
from a fresh cache before retiring a previous set. Existing caches retain their
files until `pull --force`. See [Weights](CLI.md#weights) for paths and mirrors.

Before you publish a detector trained on COCO, decide about its [COCO mark](CLI.md#coco-mark):

1. Mark a copy with `folo weights tables best.folo -o marked.folo --coco-fit`.
2. Compare both files on development images that the model was not trained on and that no published result uses. Run
   `folo val` with `--preset balanced` and with `--preset accurate`, which adds the edge rules.
3. Publish the marked file if it is better with both presets. If it is better with only one of them, say so in the
   release notes, or fit tables for this model and attach them.
4. Check `coco_fit` in `folo describe FILE --json` for the file that you upload.

**If "latest" is a weights release.** When no published release is marked latest, GitHub picks one, which can be
a weights release. Then `releases/latest/download/...` and `install.sh` without `--version` do not find the
binaries. The fix is one flag on the newest FOLO release: `gh release edit v0.2.0 --latest`.

## Building a release binary locally
```sh
sh scripts/build-wasm.sh --locked              # apps/studio/public/folo-wasm (or: powershell -File scripts\build-wasm.ps1 -Locked)
(cd apps/studio && npm ci && npm run build)    # apps/studio/dist, with folo-wasm/ copied in
cargo build --release --locked -p folo-cli --features embed-web
```
Without the first step the binary still builds (cargo prints a warning) but its Playground can only run models on
the server. `FOLO_WEB_DIST=/path/to/dist` embeds another build of the Studio; `FOLO_GIT_SHA` and
`SOURCE_DATE_EPOCH` override the commit and build date that `folo --version` reports.
The release workflow also passes `FOLO_RELEASE_TAG=v<version>` for tagged and draft releases so Colab
swarms can use the matching Linux binary even when the build container lacks Git or the tag has yet to be
published. Leave this unset for development builds. They select a matching Git tag or the exact public source.

## Checking a build
On a release binary (from a dry run's artifact, a draft's assets or a local build):
```sh
folo --version && folo doctor              # "browser   folo-wasm in the embedded Studio; ..."
folo-desktop --version
```
The in-browser Playground end to end: `apps/studio/scripts/release-smoke.mjs` starts the binary's `folo serve` on a
throwaway data dir with a synthetic dataset and a model, opens the embedded Studio's Playground in headless Chrome
(`playwright-core` from `apps/studio/node_modules`, so `npm ci` in `apps/studio/` first) and detects a sample image on the server,
then in the browser on WebGPU and on the CPU:
```sh
node apps/studio/scripts/release-smoke.mjs --folo ./folo-x86_64-pc-windows-msvc/folo.exe --weights path/to/model.folo
```
Any `.folo` weights or checkpoint works (a run's `weights/best.folo`). It exits non-zero on a page error, a failed
request or a backend that does not produce detections.
