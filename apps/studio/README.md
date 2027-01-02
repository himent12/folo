# FOLO Studio

FOLO's web app for datasets, labeling, training, benchmarks, object detection and interactive world models.
TypeScript + Vite on fw, our own UI framework (`framework/`: JSX compiled to cloned DOM templates and fine-grained
signals, scoped CSS), with our own design system (no UI kit, no CSS framework). It talks only to the HTTP API in
[docs/API.md](../../docs/API.md), through the typed client in `src/lib/api/`, and has an in-browser mock of that API for
development, screenshots and tests.

Related: the [root README](../../README.md), [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) (how Studio fits with the
server and the engine), [framework/README.md](framework/README.md) (fw), [design/README.md](../../design/README.md)
(tokens, type, colour) and [FOLO Desktop](../desktop/README.md), the native app with the same design language
and main screens. Both apps support agent labeling, run, trained model and benchmark comparisons, external predictions and
World Models. Studio also adapts to touch and phone layouts.

## Commands

```sh
npm ci
npm run dev       # http://localhost:5173, proxies /api to FOLO_API (default http://127.0.0.1:7878)
npm run check     # generated tokens are fresh, contrast (and its tests), icons vendored, tsc (app, framework, scripts), spacing lint
npm test          # vitest (logic, components, the framework, the scripts' own tests)
npm run build     # -> dist/, served by `folo serve`; fails if a built stylesheet lost an unprefixed declaration
npm run preview   # serves dist/ (vite preview)
npm run artwork   # regenerates both apps’ logos, navigation SVGs, favicon and Windows icon from design/artwork.json
npm run tokens    # regenerates src/lib/design/tokens.css and tokens.ts from ../../design/tokens.json
npm run shoot r1  # screenshots of every screen/state -> shots/r1/ (uses the installed Chrome); -- --theme paper: one theme
npm run qa        # the shoot's layout checks on the production build at tablet/phone sizes, no shots, then
                  # scripts/load-faults.mjs (a stylesheet or the mock failing to load) and scripts/leaks.mjs
                  # (labeling pages that stay in memory after they are left); fails on any (CI)
FOLO_API=http://127.0.0.1:7979 npm run smoke   # core routes (excludes Labeling and Benchmarks) against a running `folo serve`, reports errors
npm run live-smoke -- <out dir>                # a short training run through New run, watched (usage: its header)
npm run label-smoke -- <out dir> --images <dir> # agent labeling end to end with a real agent CLI (spends tokens)
npm run parity    # scripts/parity.mjs --run (Screenshot parity and performance, below)
npm run perf      # scripts/perf.mjs
node scripts/release-smoke.mjs --folo <binary> --weights <model.folo>   # a release build's embedded Studio
```

Each script under `scripts/` starts with a comment giving its usage and options.

CI (`.github/workflows/web.yml`) runs on pull requests that touch `apps/studio/`, `design/`, the shared
[leaderboard chart exporter](../../tools/charts/README.md#export-your-own-leaderboard), the retry helpers or the workflow, and on every push
to `main`: `npm ci`, `npm run check` and `npm test` in one job, and `npm run qa` split over three runners
(`FOLO_QA_SHARD`).

`npm run build` copies `public/` into `dist/`. The Playground's in-browser inference needs folo-wasm there:
`sh ../../scripts/build-wasm.sh` (or `../../scripts/build-wasm.ps1`) writes it to `public/folo-wasm/` (git-ignored) before
the build (docs/WASM.md). Without it the Playground's Run on choices WebGPU and CPU are off: models run on the server.

Playground offers **Fast**, **Balanced** and **Accurate** when the active server or browser runtime
supports presets. Older WASM bundles without `FoloDetector.profile` use plain NMS and disable profiling.
The effective settings and JSON show the IoU used for filtering. For Fast single-pass predictions,
Studio filters loose candidates locally as you move the slider. An explicit slider choice overrides the default, including
when you choose 0.70. A shared URL preserves the override as `iou=0.7`. **Reset to preset** or choosing
a new preset restores the checkpoint default and keeps the confidence, class thresholds and detection limit.

In Compare, the badge identifies which side falls back to Fast when only one target supports presets.
**Auto-profile** measures Model A in Standard mode. Editing the budget or switching to SAHI or TTA clears the report.
After cancelling a browser profile, wait for **Cancelling…** to clear before starting another measurement.

## Data source

The server Studio was served from, or in dev `/api` proxied to `FOLO_API` (default `folo serve` on `127.0.0.1:7878`;
try `folo serve --mock`). The proxy is `server.proxy` in `vite.config.ts`: the client's requests are same-origin
`/api/...`, and Vite forwards them. Settings › Connection can name another server (`prefs.serverUrl`). Studio's
built-in mock (`src/lib/api/mock`) is used only when it is asked for: `?mock=1` in the address (what the screenshot,
QA, parity and perf scripts open, so they are deterministic; `?scenario=` picks a state, listed at the top of
`src/lib/api/mock/server.ts`). You can also choose **Use demo data** in Settings › Connection or on a disconnected
Overview. When the server is slow or unavailable, Studio says "Connecting…", then "Server offline" with "Can't reach
folo serve. Retrying…", and keeps checking (`src/lib/api/index.ts`) until it answers with FOLO's health payload. An
address that answers with something else says what came back ("This address answered, but not as a FOLO server",
"This server asks for sign-in (401)", `src/lib/api/handshake.ts`) and is checked again the same way; so does a FOLO
server started with `--token`, whose health is open but whose runs list answers 401 ("This server needs a token
(folo serve --token), which Studio can't send"). That token check (`HEAD /api/runs`) is asked after the health has
passed; a copy of it also goes out with the health, a round trip less on a remote server, and its answer is used only
when it is a FOLO server's (401: the wall; 200: none). Anything else (another status, no answer, or none within
`TOKEN_GRACE`, 250 ms, of the health's) is set aside and the check after the health decides, as it always did: the
table in `#reachServer`. A server that starts refusing Studio while it is open (a proxy that sent the token stops)
is said in the same words, kept apart from whether it answers at all (`Reach` in `src/lib/api/reach.ts`, unchanged by it):
`Access` (also in `src/lib/api/reach.ts`) changes only on the token check's own answer (401 or 403: refused; 2xx: let in; anything else:
no change). A 401 or 403 on any `/api/` request only asks for that check (one at a time, and one more when the
refused request went out after the check out had started), and while refused the check repeats until Studio is let in
again, which brings it back by itself. Settings › Connection › Test asks both as well: no answer, a refusal (red), a
token check that cannot tell (neither red nor green), or a server Studio can use (green). So `npm run dev` without a
server shows that offline state: start `folo serve`, or open `http://localhost:5173/?mock=1`.

## Where things are

| Path | What it holds |
|---|---|
| `index.html` | The page: applies the saved mode and theme (custom ones included) before first paint, loads `src/main.tsx` |
| `src/main.tsx` | Entry: loads the tokens and base CSS, renders `App` into `#app` |
| `src/firstScreen.ts` | Starts fetching the first screen's chunk before the rest of the app has run |
| `src/App.tsx` | The shell (sidebar, top bar, tab bar, palette, shortcuts, toasts, run watch) and the current screen |
| `src/routes.ts` | The route table: which file in `src/routes/` renders each route; each screen is a chunk of its own |
| `src/ScreenError.tsx` | A screen whose chunk failed to load: Retry, or Reload when the module failed to evaluate or "Studio was updated"; `DemoError`, when the demo chunk threw while evaluating; `ScreenCrash`, a screen that threw while created |
| `src/routes/` | The screens (table below) plus shared route plumbing in `routeUi.ts` (live-region announcer, URL list sync, `useDialogForm`, `useConfirmAction`, `useCloudResources`); each screen's parts in the folder beside it |
| `src/lib/api/` | `index.ts` (`hub`: live server or mock), `client.ts` (the `Api` interface, `HttpApi`, and fetch-backed SSE `openEventStream`), `archHydrate.ts` (bounded canonical `folo2-*` arch hydration), `types.ts` (docs/API.md's types), `resource.ts`, `live*.ts`, `reach.ts` (`Reach` and `Access`), `handshake.ts`, `upload.ts`, `mock/`, and `testHelpers.testing.tsx` for tests |
| `src/lib/router.ts` | The hash router (`router`, `href`, `RouteName`) |
| `src/lib/shell/` | App chrome: `Sidebar` (Workspace and Tools groups, including Labeling on `G L` and RL on `G E`), `Topbar`, `TabBar`, `CommandPalette` (parts in `commandPalette/`: `providers.ts`, `scoring.ts`), `GChordIndicator`, `Page` (the page frame), `nav.ts`, `crumbs.ts`, `shortcuts.ts`, `RunWatch` |
| `src/lib/ui/` | The design system's components (`Button`, `Panel`, `Dialog`, `Menu`, `Segmented`, `KpiStrip`, `Stat`, `StatusBadge`, `Field`, ...), their helpers (`focus.ts`, `motion.ts`, `toast.ts`, `internal.ts`), and tests (`displayAndNav.test.tsx`, `tooltipAndToast.test.tsx`) |
| `src/lib/charts/` | SVG/canvas charts (`LineChart` with folded end-label, legend, tooltip, and swatch rendering, `Sparkline`, `Histogram` with folded category-bar geometry, `ConfusionMatrix` with folded overview paging, `XYChart`), and their geometry/pointer helpers (`lineAxes.ts` with folded end-label layout and path memoization, `grown.ts` for series marked `grows`: a live run's points are read once each, however long the run gets, `linePath.ts` for the path text of straight lines, `lineHover.ts`, `pin.ts`, `domain.ts`, `endLabels.ts`, `rampInk.ts` for contrast on a theme's heatmap, ...) |
| `src/lib/detect/` | Images with detection boxes (`DetectionView`, `DatasetImage`), label chips (`chips.ts`; while a box is dragged only the chips it can reach are placed again), stopping an image's download without Chrome keeping the image (`cancelImage.ts`), NMS run in the browser (the Playground filters the server's candidates with it) |
| `src/lib/inference/` | `browser.ts`, `options.ts`: FOLO v1/v2 models in this browser through folo-wasm, on WebGPU or the wasm CPU (single-pass, Fast/Balanced/Accurate presets, live `profile()` latency-budget profiling, SAHI tiled `detectTiled`, TTA `detectTta`, and `FoloTracker` ByteTrack with capability detection) |
| [`src/lib/video/`](src/lib/video/README.md) | Video active-learning engine (`dhash.ts` bit-exact 64-bit `dHash` + `64×36` local luminance verification, `sampling.ts` bounded burst & independent representative holdout planning, `signals.ts` uncertainty/disappearance/flicker/disagreement extraction, `effective.ts` `EffectiveInference` execution-settings compatibility checks, `ranking.ts` deterministic diverse top-K selection & matched-settings before/after comparison, `scanner.ts` video frame capture/ByteTrack orchestration, `handoff.ts` test-first labeling upload, leakage-safe export, confirmed fine-tune & pinned `/api/val` evaluation, `fixtures.ts` deterministic synthetic clip generators) |
| [`tools/charts/leaderboard.mjs`](../../tools/charts/leaderboard.mjs) | Renders [Export leaderboard chart (SVG)](../../docs/BENCH.md#export-a-leaderboard-chart) in the benchmark menu and command palette with the same renderer as the standalone tool |
| `src/lib/api/mock/thumbnails.ts` and `thumbnailWorker.ts` | Render queued demo dataset thumbnails with up to two workers, drop requests for unmounted tiles and fall back to the original renderer when workers are unavailable. `thumbnails.test.ts` covers shared requests, failure and shutdown. |
| `src/lib/bench/` | Vision benchmarks' rules, score functions, and external prediction validation (`external.ts`, `externalParse.ts`, `externalWorker.ts`), shared by the screens and the mock |
| `src/lib/design/` | `tokens.css` and `tokens.ts` (generated from `design/tokens.json`, never edited by hand: every built-in theme's palette too), `themes.ts` (custom theme files checked, themes resolved and listed), `applyTheme.ts` (a theme onto `<html>`), `base.css`, `classInk.ts` |
| `src/lib/*.ts` | Shared rules and wording: `arch.ts` (FOLO v1/v2 architecture families, scales, and `folo2_arch` capability helpers), `chunkError.ts` (retryable chunk fetch vs reload-only evaluation errors), `failedStyles.ts` (stylesheets that failed to load, loaded again before the next chunk), `format.ts`, `prefs.ts` (preferences in localStorage: the mode, each mode's theme, the custom themes in `folo.themes`), `keys.ts`, `tableExport.ts` (CSV/JSON table export with RFC-4180 quoting and spreadsheet formula neutralization), `trainCli.ts`, `throughput.ts`, `cloud.ts`, `label.ts`, ... |
| `framework/` | fw, the UI framework: [framework/README.md](framework/README.md) |
| `public/` | Copied as is into `dist/`: `favicon.svg`, and `folo-wasm/` once `scripts/build-wasm.sh` has built it |
| `scripts/` | `artwork.mjs` (shared SVGs and app icon), `tokens.mjs` (built-in theme resolution and token generation), `lint-spacing.mjs`, `builtCss.mjs` (the build's CSS check), `shoot.mjs` with `scenes.mjs` and `scenes/` (screenshots and QA), `load-faults.mjs` (recovery from a stylesheet or the mock that failed to load), `leaks.mjs` (DOM nodes left behind by the labeling pages), `parity.mjs` (with its PNG codec), `perf.mjs` (with CDP wire accounting), `entries.mjs`, `scripts.test.mjs`, the smoke tests |
| `shots/`, `dist/` | Output of `npm run shoot` and `npm run build`; git-ignored |
| `notes/` | The design review rubric (`REVIEW_RUBRIC.md`) each design review round was scored against |
| `DESIGN_DIRECTION.md` | The design rules Studio's code follows |
| `vite.config.ts` | The fw plugin, the `$lib` and `fw` aliases, the dev proxy, the vitest settings |
| `tsconfig.json`, `tsconfig.node.json` | Types of the app and the framework runtime; of `vite.config.ts` and `scripts/` |

Screens (`src/routes/`):

| Section | Routes | Screen files | Parts in |
|---|---|---|---|
| Overview | `#/` | `Overview.tsx` | `overview/` (`GettingStarted.tsx` for setup and reconnection, using the local image and annotations in `../../design/fasteners.webp` and `../../design/fasteners.json`, `newDatasets.ts` for dataset presence, training-slot selection, Best models footnotes, and live GPU matching; `LiveRunCard.tsx` with folded `MachineFoot` & `AlsoRunning`; `RecentRuns.tsx`; `BestModels.tsx`) |
| Datasets | `#/datasets`, `#/datasets/<id>` | `Datasets.tsx`, `Dataset.tsx` | `datasets/` (mosaic cards or `#/datasets?view=list` on tablets and larger screens), `dataset/` (images grid with class-balance & annotation-quality insights strip surfacing duplicate-image/label audit counts, shell-safe `folo dataset` `check --perceptual`/`split`/`filter`/`merge`/`convert`/`export --format coco` CLI helper, inspector, `IssueList` tagging exact split-leakage / duplicate warnings returned by the server check, statistics with CSV/JSON health report export, health checks) |
| Labeling | `#/datasets/label`, `#/datasets/label/video`, `#/datasets/label/<id>` | `LabelJobs.tsx`, `VideoActiveLearning.tsx`, `LabelJob.tsx` | `label/` (class, status, video selection-reason, and split-role filters shared by the image grid and editor, `Provenance.tsx` tile badges and editor inspector card, empty-frame confirmation & model-proposal approval, leakage-safe `DatasetDialog` with live `/dataset/preview` split & audit summary, explicit touch drawing mode, in-session undo/redo history, `1–9` quick class pick, `D` duplicate box, `P` copy previous labeled frame boxes, `U` next-unlabeled & `J`/`K` navigation, agent review) and [`video/`](src/routes/video/README.md) (4-step active learning from local video: bounded multi-clip scan with live progress & cancellation, protected untouched test holdout & ranked review queue, review gate + confirmed fine-tune launch, matched-settings before/after held-out evaluation, plus Playground video handoff) |
| Runs | `#/runs`, `#/runs/new`, `#/runs/compare`, `#/runs/<id>` | `Runs.tsx`, `RunNew.tsx`, `RunCompare.tsx`, `Run.tsx` | `runs/`, `runnew/` (`state.ts`, `ModelSection.tsx` with FOLO v1 / FOLO v2 family selector, `TrainingSection.tsx` with cloud `Spot auto-resume` retry budget, `SummaryRail.tsx` with local `--set auto_batch=true` and cloud `--cloud`/`--offer`/`--max-hours`/`--max-preempt-retries` CLI preview parity, sections, estimation & validation), `compare/` (`state.ts` config & chart derivation, `RunChips.tsx` legend chips, add-run picker & phone manage sheet, `CompareTable.tsx` side-by-side diffs & CSV/Markdown report export; overlaid curve plot in `RunCompare.tsx`), `run/` (`RunCharts.tsx` with the shared So far / All epochs selector on Overview and Run, metrics CSV/JSON export, `CheckpointCli` `folo val --save-thresholds` / `folo predict --thresholds` quick-copy, `CloudPanel.tsx` structured `cloud_preemption` & log-derived spot preemption auto-resume status, charts, per-class AP, logs, config) |
| Models | `#/models`, `#/models/compare`, `#/models/<id>` | `Models.tsx`, `ModelCompare.tsx`, `Model.tsx` (owns the model page section definitions) | `models/` (`state.ts` URL state & list export, `Versus.tsx` engine speed table with Markdown & CSV report export), `modelCompare/` (`state.ts` ordered URL selection and per-model evaluation reads, `data.ts` class alignment and score context, `Tables.tsx` responsive tables, `report.ts` CSV and Markdown reports), `model/` (`helpers.ts` confusion/PR/epoch/CLI/threshold helpers, `SummaryPanels.tsx` KPI strip, details list & calibrated per-class F1 `ThresholdsBar` with `thresholds.json` download & Playground handoff, `PrCurves.tsx` with its inline class tracer, `ConfusionPanel.tsx` with ranked errors and a phone matrix that keeps the selected classes and exact counts visible, `ExportDialog.tsx` with folded CLI snippets for FOLO f16 / dynamic-axis ONNX `folo export`, `folo val --save-thresholds`, `folo predict --thresholds` & selective-f32 `folo quantize`). Models of other vision tasks (`task`) are listed too; pages that need a detector read `detectorsResource()` or `isDetector()` from `lib/api/models.ts` |
| Benchmarks | `#/benchmarks`, `#/benchmarks/<id>`, `…/<id>/entries/<entryId>`, `…/<id>/compare`, `…/<id>/loops/<loopId>` | `Benchmarks.tsx`, `Benchmark.tsx`, `BenchEntry.tsx`, `BenchCompare.tsx`, `BenchLoop.tsx` | `bench/` (including `dialogForm.tsx` confirm dialog, gated footer & live-region announcement helpers, re-exporting `useDialogForm`/`useConfirmAction` from `../routeUi.ts`, `NewBenchDialog` with dataset, labeling-job & deterministic generated-scene sources, `compare/SideBySide.tsx` + `compare/CompareCli.tsx` + `compare/cli.ts` (`folo bench compare` CI regression-gate CLI handoff) + `export.ts` Markdown & CSV side-by-side + stress-condition comparison export, and `entry/` Per-Image Error-Analysis Explorer with FP/FN/IoU diagnostic filters, GT/Pred/Error layer toggles & filtered FP/FN/localization CSV/JSON failure export in `errorExport.ts`) |
| Playground | `#/playground` | `Playground.tsx` | `playground/` (single & A/B visual compare with linked zoom, keyboard and pointer panning, a split relative to the visible image and compact phone model controls, per-class `Both`/`Only A`/`Only B` diff breakdown & one-click side-by-side PNG / Compare JSON export, per-class confidence threshold overrides & `ThresholdCalibration` JSON import/export in `perClassConf.ts`/`PerClassThresholds.tsx`, Fast/Balanced/Accurate inference preset selector, effective-settings readout & live device/model latency-budget auto-profiler in `PresetProfile.tsx`, collapsible SAHI tiled, TTA & browser precision (`auto`/`f32`/`f16`/`int8`) inference options with backend/WASM capability & fallback reporting, multi-image batch filmstrip with QA filtering (`All`/`With detections`/`Empty`/class), sequential Run All & Batch JSON / CSV / Summary CSV export, annotated PNG & JSON export, inline local video frame scrubber & live webcam detection with `folo-wasm` `FoloTracker` ByteTrack IDs, motion trails, bounded trajectory history, live per-class unique track summary (an ID counts after one second, the JSON export also has the number of all IDs) & JSON/CSV track export in `tracking.ts`/`useTracking.ts`, and `folo2` browser engine info) |
| World Models | `#/world` | `World.tsx` | `world/` (interactive **World Playground** in `PlaygroundTab.tsx`/`playgroundState.ts`/`worldCanvas.ts` supporting Server, Browser WebGPU & Browser CPU via `folo-wasm` `FoloWorld` with optional VAE latent support, rectangular W×H pixelated canvas, previous-step indicators and frame retry, Real vs Model split view, mid-run checkpoint sessions via `run_id` + `best`/`last`, directional pad with Arena diagonals and mapped keyboard hints, continuous axis sliders, ODE solver & denoise step controls, synchronized, non-mutating Counterfactual Branching rollout filmstrips, and live latency/reward sparklines; **Datasets** tab with generation budget, paged recordings and an episode timeline with incoming actions, rewards, completion flags and frame retry; **Runs** tab (`RunsTab.tsx`, `NewWorldRunDialog.tsx`, `WorldRunDetail.tsx`) with rectangular W×H presets, memory/BPTT/self-forcing/cache/flip/VAE SOTA controls, cloud compute picker, live SSE loss, per-horizon rollout PSNR/SSIM decay & ACS charts, responsive `HorizonTable.tsx` shared with model evaluation, rollout filmstrips, and one-click mid-run Playground launch; **Models** tab with W×H/memory/latent badges, Evaluate horizon-decay report, Export dialog & weights download). **RL Lab** (`?tab=rl`) uses `RlLab.tsx`, `RlResults.tsx` and `rlSession.ts` for recorded and live Omni policy experiments, cancellation, charts, simulator replay and JSON export. |
| RL | `#/rl` | `Rl.tsx` | `rl/` (`state.ts` shared labels, presets & base-model quick prompts; `Controls.tsx` shared class chips, gated submissions and policy actions; `BaseModelSection.tsx` unified picker across Vision Detectors, World Models, Omni & RL Policies with `.folo` disk checkpoint registration and `?base=<id>` deep-link pre-selection; `AgentEnvGenerator.tsx` Codex/Antigravity/Claude Code environment suite generator reusing `AgentChoice` + `AgentFields` with goal prompt, count & difficulty spread; `EnvGallery.tsx` preview cards with deterministic re-seeding, source filtering & multi-env selection; `RunPanel.tsx` & `LiveRunMonitor.tsx` multi-env RL launch with live SSE phase stepper, transfer summary, return/loss sparklines & per-env scores; `PoliciesTab.tsx` runs history & saved `.folo` policies with download & Continue RL) |
| Settings | `#/settings` | `Settings.tsx` | section links in a sticky rail on desktop and a scrollable strip on tablets and a section picker on phones, `settings/` (including theme swatches in `Appearance.tsx`, `capabilities.ts` & `DiagnosticsPanel.tsx` surfacing `/api/system` GPU capabilities and `cpu_simd` int8 SIMD kernel tier) |
| (any other) | | `NotFound.tsx`, rendered by `App` | |

Overview uses `src/routes/playground/openImage.ts` to pass a local image to the next Playground visit on the
same connection. On a run, `src/routes/run/Samples.tsx` uses `sampleErrors.ts` for the validation sample filters,
worst-first sorting and the sequence of images in the inspector.

Tests sit next to what they test (`*.test.ts`, `*.test.tsx`); tests of a whole screen are `src/routes/*.test.tsx` (sharing `src/routes/routeTestHarness.testing.tsx`).

## Routing

Routing is hash based (`#/runs/run_7d1e`) so any static server works; a path URL is moved to its hash route on
load. `src/lib/router.ts` holds the `RouteName` union, the table of path patterns and their params, `section()` (which
sidebar entry a route highlights) and `router`. Screens read `router.route`, the route on display: while the next
screen's chunk loads, the screen still shown keeps its own route (`router.location` is the URL's); a chunk that fails
to load shows an error with Retry (`src/ScreenError.tsx`), or, when the server's index.html now names another entry
script (Studio was updated under the open page), "Studio was updated" with Reload; a screen that throws while it is
created shows "This page could not be shown" with Reload in its place (`ScreenCrash`), never the previous screen under
the new URL. `src/routes.ts` maps each route name to its file in `src/routes/` (`ROUTES`), and `import.meta.glob`
makes each of those files a chunk. A cold Overview fetches the entry (the shell and its imports),
`shared` and Overview itself, along with their stylesheets. Playground and video labeling also share
`video-tools`. Benchmark screens that create benchmarks or loops share `bench-dialogs`. These two groups
keep the tools out of unrelated pages while limiting extra requests over HTTP/1.1
(`build.rolldownOptions` in `vite.config.ts`). The load checks in `scripts/load-faults.mjs` verify the
requests with idle preloading disabled. The bundler's preload helper never asks for a stylesheet twice
on the same page. When a screen's chunk or the demo's mock module loads, each
stylesheet that failed earlier is asked for again (`src/lib/failedStyles.ts`), in the place of its failed link and with
its attributes, so the stylesheets keep a clean load's order. Nothing waits for it: the screen loads as it would
without it (a screen whose own stylesheet failed still says it could not load, and shows without it after Retry while
the stylesheet is gone, as before), and the stylesheet applies when it arrives. `scripts/load-faults.mjs` (in
`npm run qa`) holds that. The sidebar, the phone tab bar, the palette's navigation and the `G` shortcuts all come from
`mainNav` and `settingsNav` in `src/lib/shell/nav.ts`. When the browser reports Save-Data, Studio skips
speculative screen loads from idle time, link hover or focus, touch, the command palette and the `G` shortcut.
Opening a page still loads it on demand. A screen sets its breadcrumbs with `setCrumbs`
(`src/lib/shell/crumbs.ts`).

## State and live updates

- **In a component:** fw's `signal`, `computed` and `effect` ([framework/README.md](framework/README.md), API).
- **App-wide:** a few module singletons: `hub` (`src/lib/api/index.ts`: the API in use, `mode`, `offline`), `router`,
  `prefs` (`src/lib/prefs.ts`, kept in localStorage) and the page's crumbs (`src/lib/shell/crumbs.ts`).
- **Server data:** `new Resource((signal) => hub.api.x(signal), { poll? })` in a component body
  (`src/lib/api/resource.ts`). It fetches again when a reactive value it read changes, drops its data when the hub
  reconnects (`hub.epoch`), and retries or refreshes when the server answers again after an outage (`hub.back`).
  Identical reads issued in the same turn are one request (`src/lib/api/share.ts`). `startFrom` names another Resource
  that reads the same thing: the first fetch takes the answer it is loading, or one under 2 s old, and asks for itself
  when that read fails or has not answered by its first poll (Overview's run list from the shell, the machine foot's
  system info from Overview).
- **Live updates (SSE):** `openEventStream` (`src/lib/api/client.ts`) reads the stream with `fetch` (EventSource hides
  the server's 15 s keep-alive comments) and reopens, with exponential backoff, a stream that ended, failed, was refused
  or passed no byte for `STREAM_SILENCE_MS` (45 s: three keep-alives missed); each reopening asks its view to read the
  history again (`reconnect`). `LiveRun` (`live.ts`, a run's
  `GET /api/runs/{id}/events`), `LiveLabelJob` (`liveLabel.ts`) and `LiveBench` (`liveBench.ts`) subscribe before they
  fetch history and merge the two; `LiveRun` publishes new steps once per animation frame (`version`). A resumed run
  repeats steps the view already held: each one cuts the held history back to its position, and a step past the end only
  appends. The server goes back before it tells anyone, so a history asked for since then counts in full and the stream
  only adds to its end. A cloud run goes back without a status event: a repeated step or epoch, the `provisioning` phase, or
  a run and history that are both behind after a (re)connect, show it (`liveRollback.test.ts`).
- **Run list:** the shell polls it every 2 s (`src/lib/shell/RunWatch.tsx`, `runList.ts`) for the sidebar's live row
  and the toast when a run ends.
- **Offline:** `src/lib/api/reach.ts` hears every request and stream and sets `hub.offline`; screens then show what
  they had as a last known state (`src/lib/api/freshness.ts`).

## Common changes

**Add a screen.** Add the name to `RouteName` and its pattern to the table in `src/lib/router.ts` (and to `section()`
when it belongs under another section), map it to a file in `ROUTES` in `src/routes.ts` (the `Record` type makes tsc
fail until every route has one), and write `src/routes/<Name>.tsx` with a default export that renders `Page`
(`src/lib/shell/Page.tsx`) and calls `setCrumbs`: `src/routes/NotFound.tsx` is the smallest example. A top-level
section also gets an entry in `mainNav` (`src/lib/shell/nav.ts`). Add its states to the shoot
(`scripts/scenes/`, each file listed in `scripts/scenes.mjs`) so `npm run qa` checks its layout, and its path to
`scripts/smoke.mjs`. A scene can specify `qaViewports` when its layout check needs an extra width.
Only `npm run qa` uses that list. Screenshots and parity use the scene’s ordinary `viewports`.

**Add an API call.** The endpoint is specified in [docs/API.md](../../docs/API.md) first (its server side is
`crates/folo-server/src/routes/` with types in `crates/folo-api`). In Studio: add the types to
`src/lib/api/types.ts` (it mirrors docs/API.md; change both together), the method to the `Api` interface and to `HttpApi`
in `src/lib/api/client.ts` (as `throughput()`: `this.#get<ThroughputTable>('/system/throughput', signal)`), and the
same method to the mock: `src/lib/api/mock/server.ts` (system, datasets, models, cloud) or
`index.ts` (runs, labeling, benchmarks, inference), answering through `this.call(...)` as `MockServer.throughput()` does.
`MockApi` implements `Api`, so tsc fails until the mock has the method too. A GET method also goes into `READS` in
`src/lib/api/share.ts`; without it, identical requests issued together are not shared.

**Add a component.** A `.tsx` file in `src/lib/ui/` (or in the screen's folder when only that screen uses it) with a
default-exported function and one `css\`...\`` block of scoped styles that uses the tokens' CSS variables
(`var(--radius-sm)`, `var(--type-sm-size)`); `src/lib/ui/Badge.tsx` is a short example, and `framework/GUIDE.md`
lists more. `scripts/lint-spacing.mjs` (in `npm run check`) rejects px values off the grid and font sizes off the
scale. A test is `<Name>.test.tsx` beside it, starting with `// @vitest-environment happy-dom` and using `render` from
`framework/testing.ts` and `flush` from `fw` (as in `src/lib/ui/displayAndNav.test.tsx` and
`src/lib/ui/tooltipAndToast.test.tsx`; API and route tests share `src/lib/api/testHelpers.testing.tsx` and
`src/routes/routeTestHarness.testing.tsx`).

**Add or change a theme.** The built-in themes are `themes` in `design/tokens.json` (`design/THEMES.md`: a mode
and overrides over that mode's base; the first of each mode is its default and has none). Edit it there, run `npm run
tokens` (it writes one `:root[data-theme-id="<id>"]` block per non-default theme into `tokens.css` and every theme's
resolved palette, `themeIds` and `colorVars` into `tokens.ts`, and fails naming the path of a malformed theme), and
`npm run check` (`design/contrast.mjs` holds every theme to its mode's pairings). `npm run tokens` also rewrites the
data line (`const T = …`) of `index.html`'s first-paint script: the built-in ids, the id pattern (`THEME_ID` in
`scripts/tokens.mjs`, also `themeIdPattern` in `tokens.ts`, which `themes.ts` checks ids with) and every colour token's
custom property, which it checks a stored custom theme against (`npm run check` fails while it is stale). The rules of a
custom theme file are `checkCustomTheme` in `src/lib/design/themes.ts`, and a picked file's bytes go through
`readThemeFile` (size, one byte order mark, strict UTF-8, `design/json-scan.mjs`'s check of what Desktop's JSON
parser refuses, JSON; it never rejects, so one bad file can't stop a pick), both held to `design/theme-cases.json` (the same
cases `contrast.mjs` and Desktop replay) by `src/lib/design/design.test.ts`, which also holds the first-paint script
(repeating the entry rules) to the app on every one of those cases; change them together. Settings › Appearance is
`src/routes/settings/Appearance.tsx`, the palette's "Theme: …" commands `src/lib/shell/themeCommands.ts`. Colours reach
components only as CSS variables, so a theme repaints everything; canvas or SVG code that needs a colour as a value
reads `prefs.activeTheme.color`, never `color.dark` / `color.light` by mode. `node scripts/shoot.mjs --theme <id>`
shoots a theme (`settings-appearance-custom` imports the example `design/themes/night-shift.json`).

**Add or change a token.** Edit `design/tokens.json` (format rules in `design/README.md`), run `npm run tokens`, and use
the new CSS variable in a `css` block, or import it from `$lib/design/tokens` in canvas or SVG code. `npm run check`
fails while the generated files are stale. A new colour pairing gets a rule in `design/contrast.mjs`. Desktop and the
docs site generate their theme from the same file on their next build (`design/README.md`).

## Conventions

- Design tokens come from `../../design/tokens.json` (see `../../design/README.md`). After editing it, run `npm run tokens`.
- The look is one with FOLO Desktop's: `../../design/UNIFIED.md` says screen by screen what each shows, and
  `DESIGN_DIRECTION.md` the rules Studio's code follows. Screens build from the shared parts, never their own copies:
  `shell/Page` (title, status `badge`, the facts line), `ui/Panel`, `ui/KpiStrip` and `ui/Stat`, `ui/StatusBadge`,
  `ui/Segmented`, `ui/SortHeader`, `ui/Ident` (names in sans, ids and paths in mono) and the `.table` class.
- Components are `.tsx` files: JSX with HTML attribute names, a `css\`...\`` block of scoped styles. How to write one:
  `framework/README.md` (design, API) and `framework/GUIDE.md` (every construct, pattern, and pitfall).
- Imports: `$lib/...` is `src/lib/`, `fw` is the framework runtime (`vite.config.ts`, `tsconfig.json`).
- Icons: `import X from '$icons/x'` (lucide). Their data is vendored in `framework/icons/lucide.json`;
  `node framework/tools/icons.mjs --add` vendors a newly imported one (`npm run check` fails until it is).
- A source file starts with a comment saying what it holds.
- Dates and numbers go through `src/lib/format.ts`, which keeps its `Intl` formatters: `toLocaleString` with options builds
  a new one on every call (about 60 µs), which a table or a log of hundreds of rows feels.

## Screenshot parity and performance

Studio moved from Svelte 5 to fw with every screen and state pixel-identical (CHANGELOG, "Studio on fw"); the DOM
of that comparison differed only where the Svelte app had bugs (its palette kept a page's commands after leaving it)
or was not deterministic (the Overview's live numbers, the phone label grid). The same tools keep later changes
honest: shoot every state, compare it with a stored shoot, and measure against another version's build.

```sh
node scripts/shoot.mjs --exact --prod --out <dir>            # a stored shoot of this version, to compare with later
node scripts/parity.mjs --run --baseline <dir> --only runs   # shoot the app (exact mode) and diff with a stored shoot
node scripts/parity.mjs --run --baseline <dir> --out <dir>   # all states, results in --out
node scripts/parity.mjs --run --self          # shoot it twice: the determinism check
node scripts/parity.mjs <dirA> <dirB>         # compare two shot folders
node scripts/perf.mjs --runs 5                # load, memory and CPU of this version
node scripts/perf.mjs --ref origin/main       # against another git ref (its Studio built in a temporary worktree)
node scripts/perf.mjs --baseline-dist <dir>   # against a stored build (another version's dist/)
node scripts/perf.mjs --folo <folo binary> --net 50,20 --only cold,warm   # served by folo serve, a remote server's network (Chrome's network throttling)
```

- `shoot.mjs --exact` (what parity uses) makes a shot reproducible to the pixel: the clock paused as for `--qa`,
  `Math.random` constant (the mock's latency jitter), real-time work (blobs, image loads and decodes, chunks, fonts)
  awaited before and after every clock step (`--qa` does that too, so a loaded machine cannot run a scene's clock out
  before its page is in), Chrome drawing in software, animations frozen at the shot. It also writes a
  normalized DOM (`<shot>.dom.txt`) and `shoot.json` (failed states and why). `--out`, `--base <url>`, `--prod`,
  `--jobs N`; `--only a,b` takes a comma list. Scope classes `fw-*` (`FOLO_SCOPE_PREFIX` names another prefix) and
  `svelte-*` (so the Svelte app's stored shoots stay comparable) are left out of the DOM dumps.
- `parity.mjs` reports per shot: identical, N differing pixels + bounding box, size mismatch, or missing (a setup that
  timed out); `parity.md`, `parity.json` and `diff/<shot>.png` (magenta over a dimmed copy) in the out dir, with the
  first difference of the two DOM dumps. A state that differs is shot again (`--retries 1`) and passes if any of its
  shots matches. Pass `--baseline <dir>` (a folder of `shoot.mjs --exact` shots) or `--self`: the built-in default
  is the maintainers' stored shoot of the last Svelte build, which is not in the repository. Exit 1 on any difference.
- `perf.mjs` measures the production build (built into `<out>/.dist`, `vite preview`, Chrome + CDP): the bundle, cold
  loads of the main screens (FCP, content shown, script/task/layout/style time, long tasks, heap after GC, nodes,
  listeners), hash navigation cycles (with the heap growth), 15 s live on the Run page and Overview (busy %, rAF/s),
  and the dataset grid scrolled end to end. With a baseline (`--baseline-dist`, `--ref`) both are measured,
  alternated, and compared. `--api <url>` uses a running `folo serve --mock` instead of `?mock=1`; `--folo <binary>`
  serves each build with that binary (`folo serve --mock --web-dir`, so the server's own headers and compression are in
  the numbers; `--base-folo` serves the baseline with another one), and `--net <rtt ms>,<Mbit/s>` emulates a network
  for the cold loads and the `warm` ones with Chrome's network throttling (a delay per request and a bandwidth cap; it
  does not model TCP connection set-up or slow start, which cost one large file more round trips than many small
  ones, so its numbers are that emulation's, not a real link's). `--served base=<url>,app=<url>` measures builds a
  server already serves there instead (another machine, or a relay over a link with real delay); the bundle figures
  still come from the builds on disk, so each served `index.html` must be the one on disk and every file a page loads
  must be in it, or the run fails. A load's requests and KB are counted from CDP's Network events, each at its own
  time, cut at the moment the content showed (the page's mark, on CDP's clock through the document's navigation
  start): the HTTP requests sent by then (each redirect hop one, one still waiting for its first byte too) and the
  bytes received by then as Chrome counts them on the wire (encoded; every response's headers and body, a redirect
  hop's too; a response still arriving with what had arrived; the document's own body, which Chrome reports only
  whole, when it finished). `wireOf` in `scripts/perf.mjs` does the counting (`scripts/scripts.test.mjs`). `warm` is a reload of the
  same build from a filled cache, after the first load went quiet (no request but an event stream out, nothing on the
  wire for 500 ms): the requests and KB that still went out (revalidations count, what the cache answered does not),
  not a return visit after a release, where a new build renames almost every chunk (on main too).
  `--only bundle,cold,warm,nav,live,large` (default all but warm). Writes `perf.md` (median, min–max, change %) and `perf.json` (every sample).
