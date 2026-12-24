# distill: what a folo-s teacher can give folo-n

Two CPU-only measurements that motivated the dense distillation of hill-climb 4
([docs/notes/hill/r4-distill.md](../../docs/notes/hill/r4-distill.md)). Both read hill-climb 3's candidate dumps of
val2017 (`cargo run -p folo-vision --example candidate_dump`, see [`../fusion/`](../fusion/)): the landed folo-n
(`D:/folo-data/runs-hill3/fusion/dumps/land-val`, = folo-n-coco-v3) and folo-s-coco
(`D:/folo-data/runs-hill3/fusion/dumps/s-val`), both at 640 px. The paths are constants at the top of each script;
they import `coco.py`, `dump.py` and `post.py` from `../fusion/`. Packages: numpy, pycocotools.

| script | what it measures | output |
|---|---|---|
| [`swap.py`](swap.py) | At anchors that are candidates (class-max score > 0.001) in both dumps: the student's scores with the teacher's boxes, halfway boxes, the teacher's scores with the student's boxes; AP of each after the default post-processing (hard NMS 0.7, 300 detections); per-side DFL statistics | stdout, one `AP ...` line per configuration |
| [`nvs.py`](nvs.py) | Per non-crowd truth, each model's top-scoring same-class detection at IoU >= 0.5 ("primary"): recall, edge error and IoU by object size; AP with the other model's primary boxes or scores swapped in on the truths both find | stdout; `nvs_rows.npy` in the working directory |
| [`pseudo_label.py`](pseudo_label.py) | Runs batched high-AP `folo predict --json` (`--batch`, `--pyramid-sizes`, `--refine-pyramid`, `--refine-edges`, `--iou-alpha`, `--iou-rank-blend`) over an unlabeled image folder (e.g. COCO `unlabeled2017`) | streaming JSONL predictions + optional merged dataset |
| [`make_pseudo_dataset.py`](make_pseudo_dataset.py) | Converts `folo predict --json` JSONL or COCO results JSON + real `train2017` into a merged YOLO or COCO training split with `--min-conf`, `--per-class-conf`, `--class-topk`, optional `--soft-scores`, and fail-closed zero `val2017` leakage guard | YOLO (`data.yaml`, `images/train`, `labels/train`) or COCO (`annotations/instances_train.json`) + `pseudo_summary.json` |

Run tests with `python -m unittest discover -s bench/distill -p "test_*.py"`.

Run from the repository root, e.g. `python bench/distill/swap.py > swap.log` with numpy and pycocotools importable.
The logs behind the notebook's numbers are `D:/folo-build/hill4/counsel-a-swap.log` and
`D:/folo-build/hill4/counsel-b/nvs.log` (the counsel reports of hill-climb 4, run with the scripts' original paths,
which pointed at the same `fusion/` modules in the counsels' worktrees of origin/main 1436ad68).
