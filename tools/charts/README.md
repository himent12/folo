# Benchmark charts

The [docs home page](../../docs/HOME.md) and the guides for [detectors](../../docs/BENCHMARKS.md),
[FOLO-Omni](../../docs/OMNI.md#verified-rtx-4080-super-benchmarks) and
[world models](../../docs/WORLD.md#december-2026-rollout-measurements) use these standalone SVGs.
Each figure has a wide and a phone layout in both light and dark themes.
Use Node.js 22.12 or later to render the figures locally. No additional packages are required.

## Export your own leaderboard

Use [Export leaderboard chart (SVG)](../../docs/BENCH.md#export-a-leaderboard-chart) in Studio.
For a different theme or width, start with **Export leaderboard JSON** or save the
[CLI output](../../docs/CLI.md#vision-benchmarks) and run the exporter from the repository root.

```sh
folo bench show bn_3f9a0c1e5b7d --json > leaderboard.json
node tools/charts/export.mjs leaderboard.json report.svg
node tools/charts/export.mjs leaderboard.json phone.svg --dark --narrow
```

The [November COCO example](../../docs/BENCH.md#two-measured-runs) uses the same renderer.
It reads scores and intervals directly from the original report, which predates JSON exports.

Choose a new output path. Each file is self-contained. The wide layout is 800 pixels
across and the narrow layout is 400. The figure includes up to 12 scored entries from
the current benchmark version, with complete entries ahead of partial ones. The
accuracy intervals apply to the mAP column only. Partial rows include their image
coverage or “Image count unavailable” for older exports without per-entry counts.
Check the names in the file before sharing.

Run `node --test tools/charts/leaderboard.test.mjs` to check both input formats.

## Update a measurement

1. Check the source listed in [data.json](data.json). Keep COCO scores in points, file sizes in
   bytes and the original per-epoch validation curves in fractions. Update the source table,
   figure data, related prose and image descriptions together. For the four detectors, use
   [the packed FOLO results](../../bench/baselines/results-blackwell.json) and the
   [YOLO26 head evaluations](../../bench/baselines/results-yolo26-coco.json).
   Update the detector tables in the [project README](../../README.md#choose-a-detector) and
   [docs home page](../../docs/HOME.md#object-detection). Pair each score with the timing for the same box selection method. The keys are
   `rank` and `edges` for FOLO, `e2e` and `nms` for YOLO26.
2. For new [predictor timings](../../bench/baselines/README.md#matched-prediction-latency),
   update the raw result file and regenerate the latency table. The chart reads the
   individual times directly. Keep measured latency separate from the COCO scoring run.
3. Regenerate and verify the figures from the repository root.

```sh
node tools/charts/render.mjs
node tools/charts/render.mjs --check
cd site
npm ci
npm run check
npm run check:charts
npm run build
npm run check:detectors
```

CI checks the committed files against the renderer. The additional `check:charts` command uses
installed Chrome to check for clipping and text collisions in Geist, the system font and Arial.
Review the figures at both widths before committing [the SVGs](../../docs/img/charts/).
Check that the marks match their labels, that color is never the only key and that the
measurement settings and limitations travel with each chart.

The [interactive version](../../site/README.md#compare-detectors-offline) uses the same scores and
timings. The initial comparison uses FOLO with edge refinement and YOLO26 end-to-end.
After the site build, open `site/dist/folo-detectors.html` directly or run
`npm run check:detectors` from `site/` to test all settings in Chrome.

## Files

| File | Responsibility |
|---|---|
| [data.json](data.json) | Model specifications and scores, solver throughput, forecast and training curves, fine-tuning spreads and historical runs |
| [records.mjs](records.mjs) | Check the model selector, both releases, costs, forecast horizons, solver throughput, dataset sizes and per-model seed ranges. Verify historical CPU, GPU, trainer and memory comparisons against raw runs and recompute latency summaries from all 4,096 calls |
| [render.mjs](render.mjs) | Build the figure set and check for missing, stale or unexpected files |
| [lib.mjs](lib.mjs) | SVG elements, scales, [tokens](../../design/tokens.json), [wordmark](../../design/artwork.json) and text alternatives |
| [leaderboard.mjs](leaderboard.mjs) and [its types](leaderboard.d.mts) | Shared renderer for Studio and CLI leaderboard data |
| [export.mjs](export.mjs) and [tests](leaderboard.test.mjs) | Save a standalone chart from JSON |
| [columns.mjs](columns.mjs) | Grouped bars from a shared zero baseline for COCO scores and rollout throughput |
| [detectors.mjs](detectors.mjs) | Directly labeled AP versus download size |
| [latency.mjs](latency.mjs) | Predictor medians and 90th percentiles |
| [comparisons.mjs](comparisons.mjs) | Fine-tuning means and seed ranges, historical speed ratios, training throughput and memory |
| [lines.mjs](lines.mjs) | Forecast horizons in doublings and training curves by epoch |
| [check-charts.ts](../../site/scripts/check-charts.ts) | Chrome layout checks |

## Embed a chart

Use the four sources below in this order. The [site](../../site/README.md) recognizes this
pattern so the theme switch and the width choice work independently. Use relative paths from
the Markdown file and provide a short summary of the plotted values.

```html
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="docs/img/charts/accuracy-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="docs/img/charts/accuracy-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/charts/accuracy-dark.svg">
    <img src="docs/img/charts/accuracy-light.svg" alt="Nano gained 1.48 AP and Small gained 2.02 AP over the previous release." width="800">
  </picture>
</p>
```
