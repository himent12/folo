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
| [`wbf_ensemble.py`](wbf_ensemble.py) | Multi-model Weighted Boxes Fusion (Solovyev et al.) over COCO results JSON files with per-model weights, `--iou-thr`, `--skip-box-thr`, `--conf-type` (`avg`/`max`/`box_and_model_avg`), `--min-models` consensus filter, and optional fail-closed `val2017` leakage guard | atomically written fused COCO results JSON + JSON summary stats on stdout |
| [`make_pseudo_dataset.py`](make_pseudo_dataset.py) | Converts `folo predict --json` JSONL or COCO results JSON + real `train2017` into a merged YOLO or COCO training split with `--min-conf`, `--per-class-conf`, `--class-topk`, optional `--soft-scores`, and fail-closed zero `val2017` leakage guard | YOLO (`data.yaml`, `images/train`, `labels/train`) or COCO (`annotations/instances_train.json`) + `pseudo_summary.json` |

## Multi-model WBF pseudo-labeling

To generate high-precision pseudo-labels for COCO `unlabeled2017` from multiple teacher checkpoints (for example `folo2-x`, `folo2-l`, and `folo2-s`) with zero `val2017` leakage:

```bash
# 1. Run 4-view pyramid TTA per teacher and save COCO results JSON
folo val --model folo2-x.folo --data coco_unlabeled.yaml --split unlabeled \
  --pyramid-sizes 576,640,832,1152 --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_x.json

folo val --model folo2-l.folo --data coco_unlabeled.yaml --split unlabeled \
  --pyramid-sizes 576,640,832,1152 --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_l.json

folo val --model folo2-s.folo --data coco_unlabeled.yaml --split unlabeled \
  --pyramid-sizes 576,640,832,1152 --refine-pyramid --conf 0.05 \
  --save-json runs/pseudo/folo2_s.json

# 2. Fuse teacher predictions with Weighted Boxes Fusion (dropping single-model hallucinations)
python bench/distill/wbf_ensemble.py \
  --inputs runs/pseudo/folo2_x.json runs/pseudo/folo2_l.json runs/pseudo/folo2_s.json \
  --weights 1.5,1.2,1.0 \
  --iou-thr 0.55 \
  --skip-box-thr 0.05 \
  --conf-type avg \
  --min-models 2 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --output runs/pseudo/unlabeled2017_wbf.json

# 3. Build the merged train2017 + unlabeled2017 pseudo-label training split
python bench/distill/make_pseudo_dataset.py \
  --predictions runs/pseudo/unlabeled2017_wbf.json \
  --unlabeled-info datasets/coco/annotations/image_info_unlabeled2017.json \
  --unlabeled-dir datasets/coco/unlabeled2017 \
  --train-annotations datasets/coco/annotations/instances_train2017.json \
  --train-images-dir datasets/coco/train2017 \
  --val-annotations datasets/coco/annotations/instances_val2017.json \
  --min-conf 0.45 \
  --soft-scores \
  --output datasets/coco_pseudo_wbf
```

`wbf_ensemble.py` uses pure Python with an automatic NumPy fast path when NumPy is installed, rejects non-finite or degenerate boxes (`w <= 0` / `h <= 0` or out-of-range scores), and writes `--output` atomically.

Run tests with `python -m unittest discover -s bench/distill -p "test_*.py" -v`.

Run from the repository root, e.g. `python bench/distill/swap.py > swap.log` with numpy and pycocotools importable.
The logs behind the notebook's numbers are `D:/folo-build/hill4/counsel-a-swap.log` and
`D:/folo-build/hill4/counsel-b/nvs.log` (the counsel reports of hill-climb 4, run with the scripts' original paths,
which pointed at the same `fusion/` modules in the counsels' worktrees of origin/main 1436ad68).
