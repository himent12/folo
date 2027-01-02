# Vision benchmarks

A validation score tells you how a model does on images like the ones it trained on. A benchmark asks the
questions you care about before you rely on a model: does it still work in bad light, in murky water, far away?
Can you trust its confidence? Could it label new images well enough to train its successor?

FOLO lets you make such a benchmark from your own images and run **any vision model** on it: a FOLO model, a
coding agent (Claude Code, Codex, Antigravity) looking at the images, or a model that runs somewhere else and sends its
predictions.

```
labeled images ──► benchmark ──► entries ──► leaderboard, charts
 (a dataset split,   (frozen images     (FOLO models,      (score, five axes,
  a labeling job,     + truth, a plan    agents, external    per condition, per class,
  or generated        of conditions)     predictions)        per image)
  scenes)                                     │
                                              └──► self-improvement loop: the model labels a pool,
                                                   a student trains on those labels, the benchmark
                                                   grades the student
```

This is not the speed benchmark ([BENCHMARKS.md](BENCHMARKS.md), `cargo bench`): that one times a model, this one
grades what a model sees.

## What a benchmark is
- **Images and truth, frozen.** A benchmark copies its images and their true boxes when it is made, from a split of
  a dataset, from the labeled images of a labeling job ([LABELING.md](LABELING.md)), or directly from FOLO's
  deterministic generated-image source (`folo_bench::generate_images`, backed by `folo-data`'s procedural shapes
  generator — same spec and seed yields byte-identical images and boxes with no external dataset download). They
  never change after that, whatever happens to the source. Up to 5000 images; when a dataset or labeling job has
  more, a seeded sample.
- **A plan of conditions.** Each condition is a deterministic change to every image that keeps its size (the
  catalog is below), at severities 1 to 5. The plan says which conditions run, at which severities, and how much
  each counts. It can change only while the benchmark has no finished (`done`) and no active entry: from the first
  one on the benchmark is a fixed test (failed and stopped entries do not count: they compare with nothing).
- **A fingerprint.** A hash of the images, the truth, the plan, the seed and the version of the engine that
  grades (the conditions' pixels and the score's definitions). Two entries compare when their fingerprints agree.
  An entry graded before an upgrade changed the engine keeps its old fingerprint: it stays on the leaderboard
  below the current ones, marked, until it is run again.

Keep benchmark images out of training. A benchmark made from a dataset's `val` or `test` split is held out from a
run that trains on its `train` split; one made from the split a model trained on measures memory, not sight.

## Conditions
Every condition takes an image and gives back an image of the same size, the same way every time (the
benchmark's seed, the image and the severity decide where noise falls). Severity 1 is barely visible; severity 5
is severe, and a person can still do the job.

<!-- conditions:begin (crates/folo-bench/src/conditions/mod.rs is the source; its test keeps this table in step) -->
| id | Name | Group | What it does | Parameter | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|
| `low_light` | Low light | light | Darkens the scene as a short exposure does and adds the sensor noise that comes with it: dusk, indoors, night. | gain in linear light, noise `n` (σ = n·√(signal + 0.004)) | ×0.6 n 0.02 | ×0.4 n 0.03 | ×0.25 n 0.04 | ×0.15 n 0.05 | ×0.08 n 0.06 |
| `overexposure` | Overexposure | light | Brightens the scene as a long exposure does, clipping highlights to white: glare, a bright sky, a flash too close. | gain in linear light, clipped | ×1.3 | ×1.6 | ×2 | ×2.5 | ×3.2 |
| `low_contrast` | Low contrast | light | Pulls every pixel toward the image's mean grey: flat light, an overcast day, a washed-out screen. | share of the deviation from the mean kept | 0.75 | 0.58 | 0.45 | 0.34 | 0.25 |
| `defocus` | Defocus | blur | Blurs the image as a lens out of focus does. | Gaussian σ, px at 640 | 1 | 2 | 3 | 4.5 | 6 |
| `motion_blur` | Motion blur | blur | Smears the image along one direction, as a moving camera or subject does during the exposure. | length, px at 640 | 4 | 8 | 13 | 19 | 26 |
| `sensor_noise` | Sensor noise | noise | Adds grain to every pixel and channel, as a small or hot sensor does. | σ, of 255 | 5 | 12 | 22 | 34 | 50 |
| `haze` | Haze | medium | Scatters light: blends the scene toward a bright veil and softens detail, as fog, smoke or murky water do. | transmission `t`, blur σ px at 640 | t 0.82 σ 0.4 | t 0.66 σ 0.8 | t 0.52 σ 1.2 | t 0.4 σ 1.6 | t 0.3 σ 2 |
| `color_cast` | Colour cast | medium | Absorbs red and tints the scene blue-green, as water does with depth (or tinted light). | red kept in linear light | ×0.8 | ×0.6 | ×0.45 | ×0.33 | ×0.22 |
| `jpeg` | JPEG compression | digital | Re-encodes the image as a low-quality JPEG, with the blocks and smeared colour of strong compression. | quality | 40 | 20 | 12 | 8 | 5 |
| `low_resolution` | Low resolution | digital | Downscales the image and scales it back up, so fine detail is lost: a cheap camera, a digital zoom. | downscale factor at 640 (at least 1) | 1.5× | 2× | 3× | 4× | 6× |
| `distance` | Distance | geometry | Shrinks the whole scene onto a canvas of the same size, so every object is smaller, as if seen from farther away; the true boxes move with it. | scale of the scene | ×0.8 | ×0.65 | ×0.5 | ×0.375 | ×0.25 |
| `occlusion` | Occlusion | geometry | Covers part of every object with a flat patch, as something in front of it would; the true boxes stay. | share of each box covered | 10% | 20% | 30% | 40% | 50% |
<!-- conditions:end -->

The image a contestant gets under a condition is a JPEG at quality 95 of the changed pixels, the same bytes for
every contestant of a server: `GET /api/bench/benchmarks/{id}/images/{image_id}?condition=haze&severity=3`.
Unchanged images are served as their original files. Under the hood, `crates/folo-bench` runs register-tiled `u8`
separable/sparse convolution and vertical resampling kernels (with a fused haze epilogue) in `src/pixels.rs` and
256-entry linear-gain and noise-σ lookup tables for `low_light` in `src/conditions/transform.rs`. The JPEGs come from
`src/conditions/jpeg.rs`, which writes the exact bytes of the `image` crate's encoder in parallel bands. The conditions'
pixels and the JPEG are pinned by golden tests (`crates/folo-bench/tests/golden.rs`, a digest of every condition and of
two canonical JPEGs) that CI runs on Linux and Windows, so they are the same bytes on both and for every thread count;
a change to them is a new version of the engine and a new fingerprint.

## The score
An entry gets one number from 0 to 100, the weighted mean of five axes, each between 0 and 1:

| Axis | Weight | What it asks | How it is computed |
|---|---:|---|---|
| Accuracy | 35% | Does it find the objects, with tight boxes? | mAP@0.5:0.95 on the unchanged images ([METRICS.md](METRICS.md)) |
| Robustness | 25% | How much of that survives hard conditions? | the weighted mean, over the plan's conditions, of the accuracy kept |
| Self-labeling | 20% | Could its own labels train a model? | the share of all objects it labels while at least 9 in 10 of its labels are right |
| Calibration | 10% | Can you trust its confidence? | 1 − expected calibration error |
| Localization | 10% | How tight are its correct boxes? | mean IoU of correct detections, rescaled from 0.5..1 to 0..1 |

`score = 100 · Σ weight · axis / Σ weight`, over the axes that were measured. An axis that could not be measured
(calibration for a contestant without confidences, robustness for an entry that ran no conditions) is left out
and the entry is marked **partial**, as is an entry that ran a part of the images or of the plan's conditions:
it ranks on the leaderboard with a mark, because its number compares only loosely with complete entries. (A
benchmark whose plan has no conditions has no robustness axis for anyone; its entries are not partial for that.)

Speed is reported for FOLO models (milliseconds per image on the server's device) and is not part of the score:
it depends on the machine, and an external model's cannot be measured here.

### Definitions
All of this is computed in `crates/folo-bench` (`src/score.rs` computes headline AP with chunked parallel
`folo_vision::Evaluator`, `map75` and size buckets with chunked parallel `CocoEval`, and calibration, localization,
self-labeling and per-image outcomes with class-indexed per-image matching; `src/score/bootstrap.rs` precomputes
per-image greedy matching once in parallel and evaluates the 200 resamples eight at a time, reproducing `Evaluator`'s
`mAP@0.5:0.95` of each bit-identically); every number is tested against a hand-worked case.

**Matching.** Wherever "right" is used below: on the unchanged images, per image and class, detections in
descending confidence are matched one by one to the still unmatched true box of that class with the highest IoU,
if that IoU is at least 0.5 (the matching of AP at IoU 0.5). A matched detection is right, an unmatched one wrong.

**Accuracy.** `mAP@0.5:0.95` exactly as [METRICS.md](METRICS.md) defines it (COCO's 101-point AP, class mean
over the classes that have true boxes). Its 95% interval is a bootstrap over images: 200 resamples of the images
with replacement (seeded by the benchmark), the 2.5th and 97.5th percentile of their mAP@0.5:0.95, shifted so
that the resamples' mean sits on the measured value (with rare classes a resample can leave a hard class out of
the class mean, so resamples run a little higher than the measurement; the shift keeps the interval around the
number it belongs to). Two entries whose intervals overlap are not clearly different on this benchmark; more
images make the interval narrower.
Also reported: mAP@0.5, mAP@0.75, mAP for small / medium / large objects (COCO's area ranges), per-class AP, and
precision / recall / F1 at the confidence with the best F1 (`best_conf`, the highest on ties). When F1 is 0 at every
confidence (`f1` is 0) there is no best F1 and `best_conf` is not one: it reads 1 (every confidence ties), or 0 when
no class has a true box (no class is evaluated). F1 can be 0 with a right detection among many wrong ones: like COCO,
the scorer counts only the 100 highest-scoring detections of an image and class. The apps then say F1 is 0 at every
confidence, and the entry's images hold every detection it made (`conf` 0 on its images page; an entry graded by an
older FOLO kept only those from `best_conf` up, and says so).

**Robustness.** For condition `c` at severity `s`, `kept(c, s) = min(1, mAP(c, s) / mAP(unchanged))` with
mAP@0.5:0.95 on both sides. A condition's value is the mean of `kept` over its severities; the axis is the mean of
the conditions' values weighted by the plan's weights. When the unchanged mAP is 0 the axis is 0. A geometric
condition moves the true boxes with the image.

**Self-labeling.** Keep the detections with confidence at least `t`. Their *precision* is the share that is
right, their *recall* the share of all true boxes they match (over all classes together, not a class mean: this
is about a pile of labels, not about each class). The threshold `t*` is the lowest `t` on the grid
`0.00, 0.01, ..., 1.00` with precision at least **0.9** on at least **10** kept detections (a precision measured
on fewer is no support: a weak model can be right on its one most confident detection); the axis is the recall
at `t*`, or 0 when no threshold qualifies. A contestant without confidences has one operating point: the axis is
its recall if it has at least 10 detections and their precision is at least 0.9, else 0. The verdict is `ready`
from 0.5 (it labels at least half of all objects by itself at that precision), `partial` from 0.25, else
`not_ready`. Also reported at `t*` (over all detections when there is no `t*`): the precision, the number of
labels kept, the mean IoU of the right ones, labels per image, and the whole precision / recall curve.

This is a measurement on images whose truth is known. Whether training on such labels helps is what a
[self-improvement loop](#self-improvement-loops) measures.

**Calibration.** The detections with confidence at least 0.1 go into ten bins of confidence, `[0, 0.1)` to
`[0.9, 1]`. `ECE = Σ (n_bin / n) · |mean confidence of the bin − share of the bin that is right|`; the axis is
`1 − ECE`. Not measured without confidences, or when no detection reaches 0.1.

**Localization.** The mean IoU of the right detections at or above the best-F1 confidence (all right detections
without confidences) with the true boxes they match; the axis is `(mean IoU − 0.5) / 0.5`, and 0 when nothing is
right.

### Reading it
- The score is a summary. Open the entry: the condition chart shows where a model breaks, the reliability chart
  whether to believe its 0.9, the label chart what a confidence threshold costs in coverage.
- Compare entries of one benchmark (one fingerprint). A score from another benchmark is another test.
- A contestant without confidences has an AP made of one precision / recall point. Compare it with scored
  entries on precision, recall and the self-labeling axis. Studio and Desktop show its mAP interval for
  reference and exclude it from mAP winner badges, deltas and interval verdicts.
- With a few dozen images the intervals are wide. That is what they are for.

## Who can run
- **A FOLO model**: any model of the server, run as validation runs it (so its mAP on the unchanged images is the
  one `folo val` reports on them). Its classes are matched to the benchmark's by name (without case); a
  benchmark class the model does not know scores 0 and is listed on the entry.
- **A coding agent**: Claude Code, Codex or Antigravity, asked for boxes with a calibrated confidence (`0.0` to `1.0`)
  per box (same CLIs, batching and failure policy as agent labeling, [LABELING.md](LABELING.md)). When the agent
  reports valid confidences on its detections, the entry gets a confidence-thresholded self-labeling curve and a
  calibration axis (provided at least one unchanged-image detection reaches the 0.1 calibration floor); if an agent
  omits confidences on any box, the entry falls back to unscored grading (no calibration axis, marked partial) rather
  than scoring fallback constants. By default an agent runs the first 48 images, unchanged only: every condition is
  another call per image.
- **Anything else**: fetch the images, run your model, send the predictions.

```sh
api=http://127.0.0.1:7878/api/bench/benchmarks/$bench
curl -s "$api/images?limit=1000"                       # ids, sizes (and the truth, which your model must not see)
curl -s "$api/images/$image" -o clean.jpg              # the unchanged image
curl -s "$api/images/$image?condition=haze&severity=3" -o haze3.jpg
entry=$(curl -s "$api/entries" -H 'Content-Type: application/json' \
  -d '{ "name": "my-detector", "contestant": { "kind": "external", "open": true } }' | jq -r .id)
curl -s "$api/entries/$entry/predictions" -H 'Content-Type: application/json' -d '{ "predictions": [
  { "image": "1", "boxes": [ { "class": 0, "score": 0.91, "x1": 12, "y1": 40, "x2": 208, "y2": 331 } ] } ] }'
curl -s "$api/entries/$entry/predictions" -H 'Content-Type: application/json' -d '{ "predictions": [
  { "image": "1", "condition": "haze", "severity": 3, "boxes": [] } ] }'
curl -s -X POST "$api/entries/$entry/finish"           # checks that it is whole, scores it: done
```

Boxes are in pixels of the image as it was served, at most 1000 per image. Every unchanged image must be
answered for; a condition is either answered for every image at every planned severity or left out. An entry is
sent in as many parts as it takes (up to 64 MiB each, in any order); send it pass by pass (the unchanged images,
then each condition and severity), because the server grades a condition's severity as soon as all its images are
in and keeps only the unchanged images' boxes until the end. A part with a wrong record is refused whole and can
be sent again, and a part sent again as it was (after a lost answer) is simply taken again, nothing added;
`finish` says what is missing, and the entry stays open until it is whole. An open entry that gets no part for
30 minutes expires (`failed`), and one holds at most 20 million boxes at once (sending pass by pass never comes
near). A small entry can also be sent in one request (without `open`). [`bench_external.py`](https://github.com/himent12/folo-examples/blob/main/bench_external.py) in `folo-examples` does all of this for a model behind one
Python function.

## Designing a plan with an agent
The default plan runs every condition at severities 1, 3 and 5 with equal weight. A benchmark for a camera in a
pond should weigh haze and a green cast, not JPEG artifacts. **Design with an agent** sends the benchmark's
description, its classes and a few of its images to Claude Code, Codex or Antigravity (the connection agent labeling uses),
and gets back a plan drawn from the catalog: which conditions, how severe, how much each counts, and why. It is
a proposal: you see it next to the current plan, change what you disagree with, and save it. One model request,
no tools (a second one only when the first answer cannot be read).

## Self-improvement loops
The self-labeling axis says how good a model's own labels are. A loop tests what they are worth:

1. The benchmark grades the teacher (generation 0).
2. The teacher labels a **pool** of images by itself: it keeps its detections from a confidence threshold up (by
   default the threshold `t*` its own benchmark entry found: the first teacher's for generation 1, the first
   student's for generation 2, and so on). A teacher without a `t*` (it never reaches 90% precision on ten labels)
   ends the loop there, before labeling, unless you set the confidence yourself: a loop never guesses one. The pool is a dataset split or a labeling job's images;
   the pool's own labels, if it has any, are never read, and pool images that are also in the benchmark are left
   out. So are images the teacher kept nothing on: its silence is not a label, and a student shown those images
   as empty would learn to see nothing in them.
3. A student trains on those labels alone: the labeled pool images are split into train and val, both with the
   teacher's labels, so no true label enters training or the choice of the best checkpoint. The student can be
   a larger architecture than the teacher. A teacher that keeps boxes on fewer than 10 images ends the loop
   there: its confident labels are too few (its entry's self-labeling chart shows what a lower threshold would
   cost in precision).
4. The benchmark grades the student, which becomes the teacher of the next generation.

The verdict compares the last generation with the first teacher on mAP@0.5:0.95 of the unchanged images:
**improved** when it is above the teacher's 95% interval, **regressed** when below, **held** otherwise (its
bounds included). A loop
that improves over several generations is a model that makes its own training data for a better model: recursive
self-improvement, at the size of your pool and your benchmark. One that holds or regresses says the labels were
not good enough, or the pool not new enough, and the charts say which.

What it does not show: a loop is as honest as its benchmark is held out. If the teacher trained on the benchmark's
images, every generation inherits that.

## Two measured runs
What the numbers look like, from `folo serve` on the reference machine (an RTX 4080 SUPER and an i7-14700KF), November 2026.

**COCO photos, a plan designed by an agent.** A benchmark of 300 val2017 images (2,163 boxes, 80 classes),
described as "phone and security-camera photos of streets, kitchens and living rooms ... often cluttered and
partly hidden, indoors in poor light and outdoors at a distance". Claude Code (Haiku) designed its plan in one
4.5 s request for $0.0014: eight conditions at 19 severities, weighted toward low light, occlusion (×3) and
distance (×2.5).

These entries predate the current detector downloads. The clean-image accuracy intervals
overlap for all three complete entries. [Make this chart from your results](#export-a-leaderboard-chart).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="img/charts/leaderboard-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="img/charts/leaderboard-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="img/charts/leaderboard-dark.svg">
    <img src="img/charts/leaderboard-light.svg" alt="The same folo-n-coco-long checkpoint scored 52.9 in FOLO and 52.8 through ONNX Runtime on 300 COCO photos. The earlier folo-n-coco scored 52.2. Haiku scored a partial 30.0 on 24 photos." width="800">
  </picture>
</p>

| Entry | Score | mAP@0.5:0.95 (95% interval) | Robustness | Self-labeling | Calibration | Localization |
|---|---:|---:|---:|---:|---:|---:|
| folo-n-coco-long (COCO AP 0.317), run by FOLO | 52.9 | 0.354 (0.324–0.390) | 0.74 | 0.29 | 0.95 | 0.68 |
| the same weights as ONNX in onnxruntime, sent as an external entry | 52.8 | 0.356 (0.325–0.394) | 0.73 | 0.29 | 0.95 | 0.68 |
| folo-n-coco (COCO AP 0.314), run by FOLO | 52.2 | 0.359 (0.330–0.392) | 0.71 | 0.30 | 0.93 | 0.68 |
| Claude Code, Haiku, 24 images, unchanged only (partial) | 30.0 | 0.372 (0.269–0.473) | not run | 0 | none | 0.65 |

A model entry runs 6,000 images (300 under 20 passes): about 17 s with the machine to itself and about a
minute while other builds had its CPU, because making the 5,700 changed images (decode, condition, JPEG, decode)
is CPU work. The two checkpoints' intervals overlap:
on these 300 images they are not clearly different, as their COCO AP says too. The external entry is the first
row's model through another runtime, another resize and another NMS: it lands within 0.1 of its score, which is
what "the same bytes for every contestant" is for. Occlusion at severity 4 left the first model a third of its
accuracy; overexposure cost it almost nothing. Claude Code's six calls cost $0.012; 65% of its 123 boxes were right (69% in an earlier run of the same 24 images),
under the 90% the self-labeling axis asks for, so that axis is 0.

**A self-improvement loop.** Synthetic shapes (four classes, 320 px). A folo-n teacher trained on 480 labeled
images; the benchmark is 300 held-out images under the default plan; the pool is 1,920 further images whose
labels were never read. The students are folo-s, 40 epochs each.

| Generation | Trained on | mAP@0.5:0.95 (95% interval) | Score |
|---|---|---:|---:|
| Teacher (folo-n) | 480 images with true labels | 0.857 (0.848–0.866) | 85.8 |
| 1 (folo-s) | the teacher's 8,306 boxes on 1,810 pool images, kept from confidence 0.32 | 0.912 (0.904–0.921) | 89.4 |
| 2 (folo-s) | generation 1's 8,699 boxes on 1,814 pool images, kept from confidence 0.20 | 0.911 (0.904–0.918) | 89.9 |

Verdict: **improved**. The first generation is clearly above the teacher's interval; the second holds it. The
teacher's own entry had said it would label 94% of all objects at 90% precision (`ready`). A weaker teacher,
trained on 128 images (mAP 0.198), never reaches 90% precision on ten or more labels: its entry is `not_ready`
with no threshold, and its loop ends right after that entry, before anything is labeled or trained ("never
reaches 90% precision on at least 10 labels on this benchmark, so there is no confidence to label the pool
from"). It can still be run with a confidence set by hand; the entry's label chart shows what that would cost.

## In Studio
**Benchmarks** in the sidebar (on a phone: under Models).

1. **New benchmark.** Name it, say what the camera sees and what makes its job hard, and pick the images: a
   split of a dataset, or the labeled images of a labeling job. It starts with the default plan. From a job, it says
   how many of the labeled images nobody has reviewed: their boxes become the benchmark's truth as the agent drew them.
2. **Conditions.** Switch conditions on and off, pick their severities and weights, and look at any image of the
   benchmark under any condition next to the unchanged one. **Design with an agent** proposes a plan from the
   description. The plan is yours to change until the first entry.
3. **Add entry.** A model of the server, an agent, or a file of predictions from anywhere else (Studio parses and
   validates external prediction files off the UI thread in a Web Worker, transferring bounded upload parts on demand
   so large files stay responsive, falling back to UI-thread parsing when a worker is unavailable or its transport
   fails). A queued entry is waiting to start. For a model, the speed result shows which device ran it.
   The **leaderboard** ranks entries by total score out of 100. When names repeat, Studio shows the
   entry ID with each matching row and uses it in selection controls and stop or delete confirmations.
   Both apps show each of the five axes on
   a scale of 0 to 1. The interval belongs to mAP50–95. On phones, Studio shows mAP50–95 and its 95% interval
   below each scored entry when available. Desktop puts them together in a column. Focus the information
   button by **Leaderboard** to read the axis names. An overlap warns you to take small accuracy differences
   with care. Desktop's comparison shows accuracy (mAP50–95) and its difference from the baseline to three
   decimal places. Changing the baseline keeps each entry's colour.
   The Benchmarks list, leaderboard, and Compare views each export to
   CSV and JSON (with RFC-4180 quoting and spreadsheet formula neutralization).
4. **Open an entry** for the whole result: where the score comes from, accuracy per class and object size, the
   accuracy kept under each condition and severity (and what that condition looks like), the reliability of its
   confidence, what its own labels would be worth, how tight its boxes are, and the images it gets most wrong
   with every missed and wrong box drawn. In Studio, **Export loaded errors** shows how many images you’ve
   loaded. CSV and JSON include only the errors matching your filter in those images. Load more images
   before exporting if you want to include them.
5. **Compare** two to four entries side by side: who wins under which condition and on which class, and whether
   the difference is larger than the intervals (`B` cycles the baseline, `1`–`4` pin or unpin an entry, and `Escape`
   unpins). In the comparison dot plots, tap a row or move the pointer over it to read exact values. With a
   keyboard, focus the plot and use the up and down arrows to read each row. On larger screens, the
   entry names and values stay above the plot as you scroll. On a phone, choose **Select**
   on the leaderboard. **Compare** stays in reach as you scroll. The values in a comparison dot plot appear
   immediately below the selected row. When entries cover different numbers of boxes, the per-class row
   summarizes the range. Tap it to see each entry’s score and how many boxes it was graded on.
   **Charts** on a phone jumps from the entry list to the confidence intervals.
   The side-by-side table highlights a leader only when at least two current entries have values
   and the best value is unique at the precision shown. For accuracy, the leader’s 95% interval
   must also lie above every other eligible interval at the three decimals shown. Missing intervals
   prevent that highlight.
   Desktop repeats entry names beside the bars for each condition and class. If entries cover different
   samples, look for **Partial** beside a per-class AP. The count shows how many objects were graded
   out of the total for that class. Only the graded objects contribute to that
   entry’s score. A shorter calibration error bar means the reported confidence is closer to the measured
   accuracy. Try `--scenario bench-compare+partial+bottom` to see a partial entry beside full entries.
   From the command line or CI, `folo bench compare BENCH BASELINE CANDIDATE [--format table|markdown|csv] [--out PATH] [--fail-on-regression [--min-delta POINTS]]`
   (and MCP `compare_bench_entries`) computes head-to-head overall score, per-axis, clean accuracy (with 95% CI
   overlap), calibration, localization, speed, and per-condition deltas across both local stores and `--server`.
6. **Loops → New loop** runs a self-improvement loop from a model of the server and shows each generation
   against the first teacher's interval.

### Export a leaderboard chart

In Studio, open **More benchmark actions → Export leaderboard chart (SVG)** or find
the same command in the palette. The file uses the current Studio colors, including
high-contrast and custom themes, and a narrower layout on phones. Embed it in a
report or README like any other image.

The chart shows up to 12 scored entries from the current benchmark version. It
places complete scores first, then partial scores. Each partial result shows its
image count when recorded. It may lack a metric even when it ran every image and
condition. Older CLI exports may lack per-entry counts.

The bars show total score out of
100. Each dot shows clean-image mAP50–95 on a 0–1 scale. Its line spans the 95%
bootstrap interval when available. Long labels keep both ends of the name. If two
labels still match, the chart adds letters to distinguish them. Hover over a row in
the standalone SVG for its full label. The file includes the benchmark name, fingerprint and displayed entry
names, so check those before sharing.

For the default light or dark colors and a choice of layout, start with **Export leaderboard JSON** or
[`folo bench show --json`](CLI.md#vision-benchmarks). See the [chart exporter](../tools/charts/README.md#export-your-own-leaderboard).

## World model benchmarks (`folo_bench::world`)
For interactive action-conditioned world models, `crates/folo-bench` also provides a pure in-memory, IEEE-exact
(zero-`libm`, zero file IO) 4-axis benchmark suite over FOLO's deterministic synthetic environments (`arena`,
`breakout`, `drive` from `folo-data::world`). Any contestant implements `WorldEntry` (`reset`, `step`, and an
optional `fork` for cheap counterfactual branching) and is graded by `evaluate_world_entry` or
`evaluate_world_suite`:

| Axis | Report type | What it measures |
|---|---|---|
| 1. Horizon decay & motion fidelity | `HorizonMetrics` / `HorizonStepMetrics` | Per rollout step `h = 1..=H`: PSNR (capped at `MAX_PSNR_DB = 100.0` dB so exact/static frames never emit `NaN`/`Inf`), 7×7 SSIM, L1, MSE, predicted temporal delta `motion_delta_l1`, `motion_delta_error`, `copy_last_psnr`, and `copy_last_delta_psnr`, with summary anchors at `h = 1, 4, 8, 16, 32`. |
| 2. Counterfactual action sensitivity | `CounterfactualMetrics` | Paired contrasting actions `(a_1, a_2)` rolled out from exact `Environment::clone_box()` branch points (`WorldEntry::fork()` when supported, else reset from recorded context): `eligible_pairs` (pairs whose ground-truth branches diverged, `gt_div > 0.0`), `acs_accuracy` (strict `L1(pred_1, gt_1) + L1(pred_2, gt_2) < L1(pred_1, gt_2) + L1(pred_2, gt_1)` over eligible pairs; omitted when `eligible_pairs == 0`), `acs_divergence`, `gt_divergence`, and `divergence_ratio`. |
| 3. Entity tracking & object permanence | `EntityTrackingMetrics` | Colour-signature tracking (`folo_data::world::track_entities_by_color`) using canonical per-environment entity colours (cropping out Arena's top HUD header strip so HUD pixels never enter playfield probes at any tolerance): `mean_centroid_err_px` (omitted when `matched_samples == 0`), presence precision/recall/F1 (`presence_accuracy` catching vanished and hallucinated entities), and `tracked_samples`. |
| 4. Reward & done calibration | `RewardDoneMetrics` (optional) | Populated when an entry consistently emits rewards and/or `DoneFlag`s on every rollout step across every evaluated environment (selective per-step or per-environment omission is rejected): `reward_mae`, `reward_rmse`, `nonzero_reward_sign_acc`, and natural terminal (`DoneFlag::Terminated`) `done_precision`, `done_recall`, and `done_f1` scored up through the first natural termination transition (excluding frozen post-terminal tails and omitted when no natural terminations occur or are predicted; harness time-limit `DoneFlag::Truncated` is never triggered inside the rollout window). |

Built-in reference entries anchor the scale: `OracleEnvEntry` (exact ground-truth simulator: SSIM `1.0`, L1 `0.0`,
`acs_accuracy = Some(1.0)` on eligible pairs, centroid error `Some(0.0)`, `reward_mae = Some(0.0)`, `done_f1 = Some(1.0)`
when natural terminations occur), `CopyLastEntry` (repeats the last context frame with zero reward and `Running`:
`copy_last_delta_psnr = 0.0`, `acs_divergence = 0.0`, `acs_accuracy = Some(0.0)`), `ConstantActionEntry` (sharp
physics that ignores actions), and `NoisyOracleEntry` (deterministic seeded RGB perturbation). `WorldBenchReport`
carries its own `WORLD_BENCH_ENGINE_VERSION` (independent from detection `ENGINE_VERSION`), enforces finite-float
JSON safety (including `config.policy`), and computes a bit-exact 128-bit `fingerprint()` pinned across Linux, Windows,
and rayon thread counts in `crates/folo-bench/tests/world_bench.rs`.

### Long-horizon occlusion memory benchmark (`folo_bench::omni::long_memory`)
For multi-second object permanence (1, 5, 10, and 30 seconds at 30 FPS: default horizons `[30, 150, 300, 900]` frames),
`folo_bench::omni::evaluate_long_memory` grades any stateful [`LongMemoryEntry`](../crates/folo-bench/src/omni/long_memory/mod.rs)
(or any `OmniEntry` wrapped with `OmniEntryLongMemoryAdapter`) across paired-layout episodes under target-independent
static occluders (`FixedCurtain` covering `[W/4, 3W/4)` or `FullBlackout` covering `[0, W)`) and two continuous regimes
(`StationaryHidden` and `MovingBehindOccluder`, both using shared-class `class_id = 0` instances and a post-occlusion
distractor so single-frame class or rank-order shortcuts cannot game re-ID):

- **`in_occlusion_recall_iou50`** (denominator: `occluded_target_samples` — fully-occluded target-frame observations
  100% inside `occluder_rect`): requires matching each hidden target at IoU >= 0.50 **with its exact pre-occlusion
  native `track_id`**, capping predictions to `MAX_LONG_MEMORY_PREDS_PER_FRAME = 100` and rejecting zero-score boxes.
- **`in_occlusion_map50`**: `folo_vision::Evaluator` `mAP@0.50` across all occluded frames, penalizing false-positive
  box spam during invisibility.
- **`reappearance_reid_rate`** (denominator: `reappear_target_samples` — persistent pre-occlusion targets across
  reappearance frames): fraction retaining their exact pre-occlusion native `track_id` upon reappearance.
- **`reappearance_map50`**: `mAP@0.50` across all visible targets on reappearance frames (including newly appearing
  distractors).
- **`mean_occlusion_center_err_norm`**: conditional normalized centroid drift over identity-matched occluded detections
  (`None` when no occluded targets match).
- **`half_life_frames`**: linearly interpolated duration where `reappearance_reid_rate` first falls below `0.50`
  starting from `>= 0.50` at the shortest horizon (`None` when always `>= 0.50` or already `< 0.50`).

Three reference baselines anchor the curve (`StatelessMemoryBaseline`, `ShortBufferMemoryBaseline` with default
`max_age = 30`, and `PersistentSlotOracleBaseline`). Because `generate_long_memory_episode` is exported for reproducible
public-seed testing, held-out evaluations against external models should supply evaluator-owned `LongMemoryConfig::seed`
values.

### Unified Vision-World suites (`folo_bench::omni`)
Beyond long-horizon occlusion memory, `folo_bench::omni` provides pure in-memory, zero-`libm`, 128-bit fingerprinted
suites for evaluating unified Vision-World models (`OmniEntry`) across every dimension needed before deployment:

- **6-axis core & stress suite (`eval/`, `stress.rs`)**: `evaluate_omni_entry` grades clean detection, live-frame
  temporal stress and occlusion recovery (`occlusion`, `sustained_occlusion`, `noise`, `low_light`, `motion_blur`),
  anticipatory future detection, world fidelity / pixel & object-level ACS / entity tracking / reward & done, latency,
  and closed-loop MPC return; `eval/autonomous.rs` adds unprivileged action-free autonomous rollouts (`reset_passive` /
  `step_rollout_autonomous`) and measures the oracle action gap.
- **Calibration & scene-cut OOD (`eval/calibration.rs`)**: `evaluate_omni_calibration` computes equal-width binned ECE
  and Brier score (`compute_ece_brier`), selective-prediction AURC (`compute_aurc`), exact Mann-Whitney U AUROC
  (`compute_auroc`), and a swapped-episode prior-mismatch / scene-cut OOD probe (`ood_auroc` and
  `prior_mismatch_delta_map50`).
- **Zero-shot unseen-venue generalization (`generalization/`)**: `evaluate_omni_generalization` scores detection,
  1-step forecast, world fidelity, and class-matched box-IoU entity tracking across an in-domain procedural room and
  unseen venues with novel palettes, layouts, lighting shifts, and camera shifts (`ZoomCrop`, `Aspect16x9`).
- **Stochastic ambiguity & multimodal forecasting (`multimodal/`)**: `evaluate_omni_multimodal` tests multi-future
  branching across three ambiguous scenarios (`IntersectionFork`, `OccludedEmergence`, `StochasticOpponent`) using
  Best-of-K trajectory errors (`min_ade_k`, `min_fde_k`, `oracle_k_map50`), mode coverage, mode Brier score, strictly
  proper empirical CRPS (`crps_centroid`), and `spread_skill_ratio`.
- **8-capability real-world readiness (`readiness/`)**: `evaluate_omni_readiness` (exposed via `folo omni readiness`)
  produces an `OmniRealWorldScorecard` across clean detection, unseen lighting/palette shifts, sustained full-frame
  blackouts, passive observation/forecasting, scene-cut recovery, resolution scaling, and head-to-head occlusion
  comparison against `DetectorKalmanTrackerEntry`.
- **Detector + ByteTracker comparison (`tracker_entry/`)**: `evaluate_tracker_comparison` pairs any `OmniEntry` against
  a first-class `DetectorTrackerOmniEntry` (`Detector + ByteTracker`, or `OracleDetectorTrackerEntry`) with matched
  identity metrics and nonlinear-event forecast splits.

## Limits
- Detection benchmarks in Studio / Desktop / `/api/bench` cover boxes only: no masks, keypoints or classification benchmarks yet (world-model rollouts are graded via `folo_bench::world`).
- Up to 5000 images and 80 classes per benchmark.
- `folo serve --mock` has no benchmarks. Studio's own demo mode (`?mock=1`) simulates them for a look around.
- From the command line, `folo bench` ([CLI.md](CLI.md#vision-benchmarks)), and from an agent the MCP benchmark
  tools ([MCP.md](MCP.md#benchmarks)), make benchmarks, run models and files of predictions on them and read their
  scores; agent contestants, agent-designed plans and loops are Studio's, FOLO
  Desktop's and the HTTP API's. FOLO Desktop has the searchable/filterable/sortable benchmarks list,
  the sortable leaderboard with baseline pinning and expandable error details with error copy (models and agents), the
  plan with severity preview chips and agent design, loops, and every entry's result with an entry image inspector.
  Both apps can import external predictions and compare two to four entries. Each entry keeps its color when
  you change the baseline. See [Desktop benchmarks](../apps/desktop/README.md#benchmarks).
