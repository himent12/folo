# RF100-VL: how FOLO does outside COCO

[RF100-VL](https://arxiv.org/abs/2505.20612) is 100 detection datasets from seven domains: aerial, documents, plants
and animals, industry, lab imaging, sport and a mixed rest. This harness fine-tunes **FOLO variants** on them, tests
each on the held-out images and shows which kinds of errors cost accuracy in which domain. It compares FOLO with
FOLO: sizes, backbones, recipes, LoRA, box limits and presets.

| file | what it does |
|---|---|
| `manifest.json` | the 100 datasets at one fixed revision: domain, hashes, counts, and the 12 in `probe12` |
| `suite.py` | lists, downloads and checks datasets |
| `variants.json`, `variants.py` | what each variant trains and how it is tested |
| `runners.py` | train, test and score every variant on every dataset; continues after an interruption |
| `scoring.py` | pycocotools AP with 500 and 100 boxes, for one dataset |
| `errors.py` | how much AP50 each kind of error costs |
| `report.py` | Markdown, JSON and CSV comparison, and the regression check |
| `box_fit.py` | how tightly boxes fit, and how much of the error two variants share |
| `cloud_run.py` | split a sweep over rented GPUs and merge the results |
| `test_*.py`, `fake_folo.py` | tests with a stand-in for `folo`: `python -m unittest discover -s bench/rf100vl` |

It needs Python 3.10.12, 3.11.4 or 3.12 and later, `pip install numpy pycocotools`, and `folo` on the `PATH` (or
`--folo PATH`).

## Run it

```sh
# See what is in the small subset, then download it (4.8 GB; all 100 are 43 GB)
python bench/rf100vl/suite.py list --datasets probe12
python bench/rf100vl/suite.py fetch --data datasets/rf100-vl --datasets probe12

# Fine-tune and test two variants. Run the same line again after an interruption.
python bench/rf100vl/runners.py --data datasets/rf100-vl --variants s,s-transfer --datasets probe12 --sweep

# Compare them
python bench/rf100vl/report.py --baseline s --datasets probe12 --out runs-bench/rf100vl/report
```

`--datasets` takes `probe12`, `full100`, `domain:Aerial`, dataset names, or a comma list of those. `!` leaves a part
out, as in `full100,!probe12`. `--dry-run` prints the training commands without running them.

**This is hours of GPU work.** The runner therefore refuses to train more than one model without `--sweep`. An RTX
4080 SUPER trained Nano at about 600 and Small at about 250 images per second in earlier runs (median over datasets,
batch 16, `--amp`, `--cache ram`, validation images counted as a third). At those speeds `probe12` takes Nano about half an hour and Small 1.3 hours. `full100` takes about 6
and 14 hours.

## Which datasets

`probe12` is for trying ideas and `full100` is for decisions. The 12 were chosen by what they test, such as small
objects, crowds, few training images, and thermal, MRI and microscope pictures. Each domain has at least one, and no test
image has a near-copy in train.

A subset is a rough guide. In public results of 14 other detectors, the AP change between two versions of the same
model on `probe12` differed from the change on all 100 datasets by 1.6 AP (root mean square, 9 pairs). Choosing the 12
to fit those results did not help: on models left out of the choice, it was no better on average than random picks. So
treat a `probe12` change under about 2 AP as undecided and run `full100`. If you tried many variants on `probe12`,
confirm the winner on `full100,!probe12`: those 88 datasets played no part in the choice.

In 14 of the 100 datasets, more than half of the test images show the same photo or video as a training image,
[according to an audit of the file names](https://github.com/dchristopoulos/detection-benchmark-audit). Such a dataset
rewards memory. The report has a column without them.

The files come from [a copy of the datasets on Hugging Face](https://huggingface.co/datasets/LibreYOLO/rf100-vl) at a
fixed revision. It needs no account and lists every dataset as MIT-licensed. If it goes away, `suite.py check` tells
whether a copy from elsewhere has the same test labels and the same number of images and boxes.

## Protocol

- Fine-tune on `train`, choose the checkpoint on `valid`, and use `test` once, for the score.
- 100 epochs at 640 px, batch 16 (8 for `l`), seed 0. A variant changes only what `variants.json` says.
- Test with confidence 0.001 and at most 500 boxes per image. AP is pycocotools' mean over IoU 0.50 to 0.95. The final
  number is the plain mean over datasets.
- `folo val` reports the settings it used. The runner compares image size, preset, `rect`, `multi_label`, box limit and
  confidence with what the variant asks for, and fails the job if one differs. Without options of its own, a variant is
  tested with the `balanced` preset on a square canvas, and an anchor can give boxes of several classes. What a preset
  sets, such as the NMS IoU, depends on the build and the checkpoint. It is not compared, but `result.json` records it
  under `test.effective`. Finished results are not checked again.
- COCO's own limit is 100 boxes per class and image. The runner also computes that AP and stops if `folo val --coco`
  reports a different one.

The scorer gave the same AP, AP50, AP75 and recall as a separately written one on 70 saved FOLO results, at both limits.

## Variants

| variant | compares | needs |
|---|---|---|
| `n`, `s`, `l` | model size | `folo2-l.folo` for `l` |
| `n-transfer`, `s-transfer` | default recipe with a slower backbone and an optimizer step after every batch | |
| `s-multiscale` | fixed with varying training size | |
| `s-lora16` | full fine-tuning with LoRA | a build with [LoRA](../../docs/MODEL.md#810-low-rank-fine-tuning-lora-opt-in) and `folo train --recipe convnext` |
| `s-scratch` | what pretrained weights add | |
| `s-frontier`, `s-vit`, `s-convnext` | backbones, each with its own recipe | their weights; for `s-vit` and `s-convnext` also a build with `folo train --recipe convnext` |
| `s-vit-rich` | with `s-vit`: what Rich-STA adds ([MODEL.md](../../docs/MODEL.md) §11.7) | the weights of `s-vit`, and the same build |
| `s-max100`, `s-fast`, `s-accurate`, `s-flip`, `s-800` | box limit, preset, mirrored view and test size | the checkpoints of `s`, so no training |

Weights that are not [published](../../docs/CLI.md#weights) go into one folder, passed as `--weights-dir`. Before any
training starts, the runner asks `folo describe` whether the build knows every option and its value. `describe` does not
list the keys of `--set`. For `lora_rank` and `v2_sta_rich`, the runner requires `--recipe convnext` instead: every build
with that recipe has both. Any other wrong key stops only the training that uses it. To add a variant, add a line to
`variants.json` or pass your own file with `--variants-file`.

For `s-vit`, `s-vit-rich` and `s-convnext`, [`convert_backbone.py`](../../scripts/README.md#convert_backbonepy) makes
files from pretrained backbones:

```sh
python scripts/convert_backbone.py --backbone convnext_t --scale s --output weights/folo2-s-convnext.folo
python scripts/convert_backbone.py --backbone dinov2_s_reg4 --scale s --output weights/folo2-s-vit.folo
```

Such a file holds only the backbone, so the neck and the head start fresh. `s` starts from a whole detector that was
trained on COCO, so compare these three with each other and not with `s`.

- `s-convnext` against `s-vit` shows more than the architecture. ConvNeXt was pretrained on ImageNet with labels and
  DINOv2 on a larger set without labels. The ViT also has a detail branch, which starts fresh.
- For a comparison with `s`, first train each of the three on COCO with its own settings. Then pass a `--variants-file`
  in which each has its own checkpoint. `s-vit` and `s-vit-rich` must not share one: `s-vit` would drop trained Rich-STA
  layers, or `s-vit-rich` would start them fresh.

## What the report explains

- **Accuracy:** AP, AP50, AP75, AP90 and AP by object size, the share of objects found at all, and the mean with
  equal weight per domain.
- **Change:** AP against the baseline on the same datasets, with an interval from resampling the datasets. It does not
  cover the training seed. For that, copy a variant with another `seed`.
- **What costs AP50:** how much AP50 would rise if one kind of error did not exist, following
  [TIDE](https://arxiv.org/abs/2008.08115).

  | error | the box |
  |---|---|
  | `class` | fits an object (IoU 0.5 or more) of another class |
  | `loose` | touches an object of its class, IoU 0.1 to 0.5 |
  | `both` | touches only objects of other classes, IoU 0.1 to 0.5 |
  | `duplicate` | fits an object of its class that a better box already found |
  | `background` | touches nothing, IoU under 0.1 |
  | `missed` | no box: an object without a hit and without a `class` or `loose` box |

  A box that fits several rows counts as the first of `duplicate`, `class`, `loose` and `both`. TIDE's own program tests
  `loose` first, so its numbers differ a little.

- **Object size at the network input:** COCO calls an object small by its size in the original photo. In a 4000 px
  photo, a 100 px object is only 16 px at 640. This table uses the size the network sees.
- **Crowded images:** AP with 500 boxes, with 100 per class, and with the 100 best boxes of an image.
- **Datasets:** the weakest first, with the most costly error and the two classes most often confused above
  confidence 0.25.

`report.csv` adds the counts of `folo val --diagnostics`.

The report starts with **Check before use** if something does not fit together. Besides missing datasets and mixed runs,
that is:

- variants that were trained or tested with different `folo` builds. Builds are told apart only by the text of
  `folo --version`: version, commit and build date;
- results that were not made as `variants.json` says, for example with 50 epochs instead of 100, from scratch instead of
  from pretrained weights, or with own checkpoints instead of those of `s`. If you made them with your own file, pass it
  as `--variants-file` here too. A difference that the file asks for, such as batch 8 for `l`, is not listed;
- pretrained weights that have one name in `variants.json` but were not the same file for every variant, for example
  `folo-s` for `s` and `s-transfer`.

These lines do not fail the check below. Three things you must compare yourself in `result.json`: whether the pretrained
weights are the ones you meant (`identity.train.weights_sha256`; the report only sees that two variants differ), the NMS
IoU of the test (`test.effective`) and the epochs that were really trained (`training.epochs_completed`).

`--fail-on-regression 0.5` exits with 1 if a variant's mean AP is more than 0.5 below the baseline, if a result is
missing, or if results do not belong together: made from different data, or from a checkpoint that has been trained again
since. A variant that only tests also needs the result of the one that trains. The option needs `--variants` and
`--datasets`, because a run that left no result can only be missed by name.
`--fail-on-domain-regression 2` also checks each domain.

## How tightly boxes fit

`errors.py` explains AP50. `box_fit.py` explains the rest, from the saved boxes of finished runs and without a GPU:

```sh
python bench/rf100vl/box_fit.py --data datasets/rf100-vl --variants n,s --datasets probe12
```

It splits what is missing to 100 AP into three losses that add up:

| loss | the object |
|---|---|
| `missed` | has no matching box of its class at IoU 0.5 |
| `confidence` | is found, but false alarms have a higher score |
| `fit` | is found at IoU 0.5, but not at the stricter thresholds |

- **`centre` and `size`** share out `fit` between boxes in the wrong place and boxes of the wrong size. The two depend on
  each other, so each gets the mean of the AP from repairing it first and from repairing it last. About equal values are
  what four edges give that are off independently of each other, so they do not point to a problem with either.
- **`opposite edges`** is near 0 for edges that err independently and to both sides alike, positive if whole boxes are too
  large or too small, and negative if they are shifted.
- **`order`** is a diagnostic that uses the labels, so no model can count on this gain. Within each class it hands out the
  existing scores of the IoU 0.5 matches again, from the tightest box to the loosest, and gives the change in AP. If all
  scores are equal, nothing changes. With mixed scores, two boxes that were tied can get different scores, and that is part
  of the number.

A variant that finds more objects also has more to lose to `fit`. To compare variants, look at `fit` divided by AP50 too.

With two variants or more it also compares each pair on the objects that both found at IoU 0.5. An object that only one
of them found is left out, so a variant that is far off on some objects does not show that here.

- **`shared`** is the cosine of their edge errors, as shares of the object's sides: near 1 if both are wrong at the same
  edges in the same direction, near 0 if their errors are unrelated. A few very loose boxes can dominate it. `same
  direction` is the share of edges that err to the same side and does not have that weakness. It is about 0.5 for unrelated
  errors that go to both sides alike.
- **`ratio`** is how large the errors of the second variant are against the first. `shared` does not see that: a variant
  with half the error in the same places also gets 1. A few very loose boxes can dominate this number too.
- **`shuffled`** is `shared` with every object paired with another one, in one random order. A value near `shared` over
  many objects points to an offset that all objects have in common. With few objects it can be high by chance.
- **`boxes`, `confidence` and `both`** are the AP from averaging these between the two variants, as the mean of both
  directions. This shows roughly what their differences are worth. One direction alone would also reward the better
  partner; the mean removes most of that, but not always all, and it can be negative if one variant is much worse. A box
  without a partner keeps half its score. It is not a way to run FOLO.

A high `shared` with a `ratio` near 1 means that these two variants have most of their box error in common. It does not
say why: inexact labels and a flaw that both have look the same. Nor does it say that no other model or training would
do better.

These numbers come from the test images. Use them to understand a result, and test an idea that comes from them on other
datasets.

## Results on disk

Each pair has a folder `<out>/<variant>/<dataset>/` with `result.json`, the boxes in `predictions.json.gz`, the logs
and `train/run/weights/best.folo`. A finished job is skipped the next time. If the settings, weights, labels or
`best.folo` changed since, the runner refuses to mix the results; use another `--out`, or `--redo` to replace them.
`--redo` deletes the old result before it starts. `--rescore` computes the scores again from the saved boxes without a
GPU.

`--evict` deletes a dataset once its jobs are done, but only a copy that `--fetch` made in that place and that has no
new or changed files. Do not use it when another runner reads the same datasets. A runner that was killed can leave
`evict-*` or `unpack-*` folders in `.downloads/`; delete them when no runner is active.

A new `folo` build does not make old results invalid, but the report warns when one variant mixes builds
or when two variants used different ones.

## Rented GPUs

```sh
python bench/rf100vl/cloud_run.py plan --variants s,s-transfer --datasets full100 --shards 8 --images-per-second 250
python bench/rf100vl/cloud_run.py script --variants s,s-transfer --datasets full100 --shards 8 --shard 0 --max-hours 10 > shard0.sh
```

Copy the script to the machine and run `bash shard0.sh`. It installs `folo`, downloads one dataset at a time, deletes
it when its jobs are done and packs the results into `rf100vl-0-of-8.tgz`. Nothing here rents or stops a machine:
**stop it yourself**, or give `--on-exit` a command that does.

- **RunPod:** put a network volume at `/workspace` and set `NVIDIA_DRIVER_CAPABILITIES=all`. If the pod is lost, run
  the same script in a new one on that volume. A stop command is `--on-exit 'runpodctl stop pod "$RUNPOD_POD_ID"'`.
- **Colab:** mount Google Drive, upload the script and run `!WORK=/content/drive/MyDrive/rf100vl bash shard0.sh`.
- `WORK` must be a new folder, or one that this script made. Only a `weights/` folder may be there before: put the files
  for `--weights-dir` in it.
- The folder keeps the first `folo` build and harness it installed. Pick them with `--folo-version` and `--ref`. The
  release must contain the `folo` program, and that build must know every option of your variants.

Merge the archives and compare:

```sh
python bench/rf100vl/cloud_run.py merge --into runs-bench/rf100vl rf100vl-*.tgz
python bench/rf100vl/report.py --baseline s --datasets full100 --out runs-bench/rf100vl/report
```

`merge` stops if two archives hold different scores or boxes for one job.

[Up: bench/](../README.md)
