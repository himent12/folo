# Box edges from one detector pass

`--refine-edges` is an optional host step for `predict` and `val`. It adjusts
the four coordinates of a detection using nearby RGB pixels. The detector
runs once. The adjuster keeps the classes, scores, order and number of
detections. It adds CPU work and learned coefficients. Both are separate
from the detector graph exported to ONNX.

```sh
folo predict --model folo-n sample.jpg --imgsz 640 --fusion sebf --iou 0.78 --score dfl-rank --refine-edges
folo val --model folo-n --data "$COCO" --imgsz 640 --coco --fusion sebf --iou 0.78 --score dfl-rank --refine-edges
```

The default is off. The commands above use the fitting resolution and
score rule. The adjustment accepts other sizes and score rules too.
Measure on your own data before enabling it. In particular, if the visual
boundary belongs to another overlapping object, contrast can pull the box
toward the wrong edge.

## How it works

1. Run the ordinary detector and postprocessing. Consider the first 32
   detections with their original ranks. Skip scores below 0.02, invalid
   boxes and boxes narrower or shorter than two network pixels after
   clipping to the resized image. The sampler never reads padding.
2. For each side, take 16 evenly spaced positions along it. At each
   position, sample 21 points across the boundary by bilinear interpolation.
   With `w` the box extent normal to the side, let `s = clamp(w, 32, 200)`.
   The outward distance for integer `k` from −10 to 10 is
   `s × k × (0.008 + 0.00095 × |k|)`. The measurement grid is finer
   near the proposed edge.
3. Summarize RGB contrast and luminance change across each of the 20
   intervals. Six statistics per interval plus 16 geometry, score, rank
   and strip statistics give 136 numbers per side. Standardize them and
   clamp to [−4, 4].
4. A shared 48-unit SiLU layer encodes each side. A 24-unit SiLU layer
   takes the current side, its opposite and the average of its two
   neighbors. Predict one signed displacement. Each side reads the same
   original box, so the calculation is independent of the update order.
5. Multiply the displacement clipped to [−2, 2] by `0.75 × s / 20`.
   Cap movement at 15% of the original clipped extent. Clip the result to
   the image and keep the original box if the adjusted box collapses.

The two large matrices use signed bytes and one F32 scale per output unit.
There are 10,425 stored values in 11,748 bytes, including normalization,
biases, scales and the readout. The matrices and readout use 40,032
multiply-adds per eligible box. These parameters ship in the runtime.
Include them in whole-system comparisons. Prediction reuses the original
RGB buffer if the image already has the detector's resize dimensions.
Otherwise it repeats the host resize for this step, without padding.
Validation reuses the loader's U8 pixels. This keeps one RGB buffer per
in-flight batch alive through postprocessing.

## Fitting

The experiment used a frozen compact Nano detector, COCO train2017 and
24 images per batch. It excluded the seeded 5,000-image development set,
the DFL-Rank fitting set and all five four-view fitting and audit lists.
The remaining population supplied 16,384 images selected by seed 2316208.
These are training images for the detector. The development scores measure
the effect of the adjustment, with no guarantee of generalization.

Take the best same-class non-crowd target with IoU at least 0.45. If crowd
overlap covers at least half the box, also require a unique non-crowd
match at IoU 0.50. Capture the original network coordinates before clipping
for the training features. Deployment starts at the visible box so the
prediction and validation paths can use the same rule. The fit produced
134,496 groups of four rows. The main loss penalizes displacement errors
on each side and errors in width and center. Three auxiliary outputs
provide localization-quality targets during training and are dropped
at export. The frozen weights come from update 3,600 of a schedule with
5,500 updates and seed 2316. No COCO val2017 labels enter the fit.

### Reproduce

Use NumPy for split generation and export, and CuPy for the reference fit.
Use the native Rust exporter on a GPU with F16 support. Set `COCO` to
the directory containing `train2017` and `annotations`. A new empty output
directory prevents mixing rows from different models.

```sh
export FOLO_EDGE_DIR="$PWD/edge-fit"
export FOLO_EDGE_IMAGES="$COCO/train2017"
export FOLO_EDGE_MODEL=/path/to/fused-nano.folo
export FOLO_GPU_TENSOR_CORES=1
python bench/fusion/train_edges.py split "$COCO" "$FOLO_EDGE_DIR"
cargo test --release -p folo-vision --lib export_rgb_edge_rows -- --ignored
python bench/fusion/train_edges.py fit "$FOLO_EDGE_DIR"
python bench/fusion/train_edges.py export "$FOLO_EDGE_DIR"
git diff --no-index crates/folo-vision/src/edges/weights.rs "$FOLO_EDGE_DIR/weights.rs"
```

The exporter uses a 640-square F16 forward with explicit division by 255
and DFL-Rank after SEBF with IoU 0.78 and a cap of 300. A CPU refit is
available with `fit --cpu`. Different detector weights, array libraries
and devices can change the rows and coefficients. The original fitting
checkpoint was the fused F16 export of the [compact head warm start](compact-nano.md).
The distributed checkpoint can be used for a new fit. SHA-256 identifiers
for the original experiment follow.

| Artifact | SHA-256 |
|---|---|
| Fused F16 Nano used for training | `ec195d8b42328486e815155578f354428f2e71cf4552545ddea2436d3a4c5514` |
| Sorted image list, LF | `944f144a5ea7540d55d38f13ecd4c60b42b61ba2a6f2784c69f8cd97ad25b634` |
| Training rows, little-endian F32 | `ac077737467bf64ffd74deba78e775638e173f5fbd82b085b7836728d22fa540` |
| Exported Rust weights, LF | `a275adaa783c4ff742e7ead41eb91cf73c62fad7400d5e0c7f978838999d3348` |
