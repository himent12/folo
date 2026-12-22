# tools/charts: the charts of the README and docs

The benchmark and curve charts in [README.md](../../README.md), [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md) and
[examples/coco](https://github.com/himent12/folo-examples/blob/main/coco/README.md) are static SVG files in `docs/img/charts/`, drawn by this generator.
It is plain Node (no dependencies, no `npm install`) and takes its colours and fonts from `design/tokens.json`. The
rules for changing a number are in [docs/BENCHMARKS.md, Charts](../../docs/BENCHMARKS.md#charts).

| file | what it does |
|---|---|
| [`data.json`](data.json) | every number the charts show; each group's `source` names the document section or the run records it was copied from (`coco_curves`: the runs' `metrics.jsonl`) |
| [`render.mjs`](render.mjs) | the chart definitions; writes `docs/img/charts/<name>-light.svg` and `<name>-dark.svg`, or with `--check` compares them |
| [`grid.mjs`](grid.mjs) | the multi-card dashboard layout used for `speed`, `accuracy` and `models-v2` |
| [`bars.mjs`](bars.mjs) | the horizontal grouped bar layout used for `speed-by-size` |
| [`lines.mjs`](lines.mjs) | line charts for consecutive epochs (`coco-curves`) and sampled horizons (`omni-forecast`) |
| [`lib.mjs`](lib.mjs) | shared pieces: the theme read from `design/tokens.json`, SVG primitives, gradients, pills, and text-width estimates |

`render.mjs` draws six charts in light and dark themes. The README uses `speed`, `models-v2`, `accuracy` and `omni-forecast`.
The forecast chart uses the two Axis 3 tables in [the Omni benchmarks](../../docs/OMNI.md#verified-rtx-4080-super-benchmarks).
The detection benchmarks use `models-v2`, `speed-by-size`, `accuracy` and `coco-curves`.

## Changing a number

1. Change it in the document it comes from (the `source` of its group in `data.json`).
2. Change it in `data.json`. A row's `text` is the value as printed, and must equal its `values` entry rounded to
   the digits it shows; `render.mjs` refuses to run otherwise.
3. Run `node tools/charts/render.mjs` from the repository root and commit the changed SVG files with the data.

`node tools/charts/render.mjs --check` exits 1 when a committed chart is missing, differs from what the data gives,
or is a file in `docs/img/charts/` that the script does not draw. CI runs it in `.github/workflows/site.yml`, step
"charts", on every pull request. The README, docs and the alt text of each `<img>` carry the same numbers as prose,
and `--check` does not read those: keep them in step by hand.

[Up: tools/](../README.md)
