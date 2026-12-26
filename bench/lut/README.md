# Packing fused detector weights

This is an offline, lossy conversion of a fused F16 COCO detector. It reduces
download size. Every convolution still sees the original number of channels
and the model uses ordinary F16 or F32 arithmetic after loading. Shared
safetensors I/O and LUT1 bit-stream packing/unpacking live in [packing.py](packing.py).
For the byte layout and loader checks see [FORMAT.md](../../docs/FORMAT.md#packed-detector-weights).

## Run on a Colab GPU

Start at the repository root with the 2017 COCO training images in
`$COCO/train2017`. Provide a fused F16 one-to-many detector as `$MODEL`.
The reference run used the archived `folo2-s-plus-coco-f16.folo`
identified by its digest below. Current [published models](../../docs/CLI.md#weights)
already contain packed weights.
The example also accepts any fused F16 `folo` or `folo2` detector (`n/s/m/l/x`),
including FOLO v2 Frontier models (`wide_p5`, `spatial_pe`, `area_attn`,
`aifi_layers`, `fdr_loops`, `fdr_cls_ctx`, `mhc_neck`, `iou_head`). Use a new
directory and output path. Use a fresh patch dump for each checkpoint.

The reference run used a Colab T4, Vulkan, NumPy 2.4.6, SciPy 1.16.3 and
CuPy 14.0.1 for CUDA 13. Only the offline fitter needs CuPy. The capture
writes about 1.8 GiB of scratch data for the reference model.
After all patches have been flushed, the capture writes the SHA-256 of
the exact input bytes to `source.sha256` in the dump directory. The fitter
checks this digest before fitting any weights. If the file is missing or
the digest differs, repeat the capture in a fresh directory.

```sh
export FOLO_GPU_TENSOR_CORES=1
cargo run --locked --profile fast -p folo-vision --example lut_calibration -- \
  "$MODEL" "$COCO/train2017" bench/lut/images.txt "$OUT/patches" 8 160
python bench/lut/fit.py "$MODEL" "$OUT/patches" "$OUT/packed.folo"
cargo run --locked --profile fast -p folo-cli -- val \
  --model "$OUT/packed.folo" --data "$COCO" --device gpu:0 --batch 16 \
  --imgsz 640 --conf 0.001 --max-det 300 --fusion sebf --score dfl-rank \
  --iou 0.78 --coco --json
```

For a smaller file, append `--lean` to the Python command and give it a new
output path. The fitter checks the layout before calibration. Both profiles
use identical runtime math.

| Detector | Allocation with `--lean` | Use for the public download |
|---|---|---|
| Compact FOLO-n | [24 five-bit, 24 six-bit and 22 eight-bit matrices](nano.json) | Use `--lean` |
| FOLO2-s Plus | [20 three-bit, 9 four-bit, 18 five-bit, 13 six-bit and 3 eight-bit matrices](lean.json) | Use the default |

For Nano the smaller allocation keeps the default precision of the head,
the first two backbone stages and matrices below 32,768 elements. It limits
the remaining packed matrices to five bits. The [compact head](../../docs/notes/compact-nano.md)
is required for this allocation. For either model, use the
[initializer](#one-file-for-inference-and-transfer) to finish the download.

The capture reads 128 filenames from [images.txt](images.txt) in sorted
order and samples up to 160 sites per convolution per image. A fixed
pseudorandom offset selects one site from each stratum of the flattened
output grid. Each sample stores the corresponding input patch in the
filter's channel and tap order, including padding. The fit uses neither
labels nor validation images. The base detector trained on COCO.

## Fit

Write one output row of a convolution as `w`. Let `X` contain its input
patches, `μ` their column means and `H` the covariance of `X` with
`0.013 × mean(diag(H)) + 10⁻⁷` added to its diagonal. The aim is to
minimize `(w − q) H (w − q)ᵀ` for the **decoded** row `q`.

* Use the largest group size up to 128 that divides the row width.
  Initialize the scale from the root mean square in each group. In the
  low-bit layers, keep the largest 0.8% of standardized magnitudes above
  the quantile as literal F16 weights. Ties can reduce the count.
* Alternate scalar clustering and group least squares ten times. Share
  the sorted table across all rows of a layer. Round the table and scales
  to F16 at every iteration. Linear projections use this weight-only fit.
* For convolutions, make six sweeps, alternating descending and ascending
  diagonal order. With `r=(w−q)H`, the best continuous coordinate is
  `q[j]+r[j]/H[j,j]`. Find a nearby table entry by binary search and
  accept it only if the actual decoded value is closer. Each change `d`
  updates every residual coordinate by subtracting `d H[j,:]`. One CUDA
  block owns the row. Literal weights stay fixed.
* Between sweeps, propose a damped step for each group's scale using its
  own covariance block. Apply the proposed changes to a row together
  only when the full covariance gives a smaller quadratic error after
  rounding. Finally add `(w−q) μ` to its bias where available.
* Keep small matrices (`< 4096` elements), 1-D tensors (biases, LayerNorm,
  LayerScale `gamma1`/`gamma2`), depthwise convolutions (`[C, 1, kH, kW]`,
  including `backbone.hyper.pe` and `backbone.area_attn.pe`), and iterative FDR
  head weights (`head.fdr.*`, including `head.fdr.cls_proj`) in F16. Dense 4-D
  `AreaAttentionBlock` projections (`backbone.area_attn.{qkv,proj,ffn1,ffn2}`)
  and 2-D `AifiBlock` linear projections (`backbone.aifi*.{qkv,proj,ffn1,ffn2}`)
  are captured by `lut_calibration` for Hessian-calibrated fitting (with
  weight-only fallback for 2-D projections whose `.x` dump is absent). The size
  thresholds in `nbits` reserve more bits for small layers and output towers by
  default. The fitter checks an independent unpack against the complete fitted
  state before writing. Run the pure-NumPy unit tests with
  `python -m unittest discover -s bench/lut -p "test_*.py"`.

The reconstruction objective follows
[Optimal Brain Compression](https://arxiv.org/abs/2208.11580). The scale
and index updates also draw on
[JointQ](https://arxiv.org/abs/2611.20384). This implementation uses a
nonuniform table, optional exact literals, direct coordinate updates and
a row-level acceptance test for group scales.

## How the smaller profile was selected

The checked-in list fixes the bit count for each matrix. Fitting new
weights with this profile only runs the calibration above. The original
allocation experiment compared changes in **detector outputs** from
many layers together. It used the first 64 entries of
`numpy.random.default_rng(2316).permutation(128)` applied to the sorted
calibration list, with no validation images or labels.

For each image keep the 96 anchors with highest peak class logit in the
uncompressed model. Compare at these same anchors after changing one
matrix and its bias at a time, starting from the default packed model.
Use F16 inference. If `p` is a reference class probability and `a` its
logit change, record `sqrt(p (1−p)) a`. For each of four edge
distributions, let `q` be the reference bin probabilities, `r` the
changes in bin logits and `m` the largest class probability at this
anchor floored at 0.001. Append

- `0.18 sqrt(m qᵢ) (rᵢ − E_q[r])` for each bin
- `0.35 sqrt(m) Cov_q(bin, r) / sqrt(0.8 + Var_q(bin))` for the edge.

Approximate the combined vector as the default error plus the sum of
each selected change relative to that default. Use its Gram matrix to
price switches, keeping cross terms between layers. Starting from the
smallest allocation, vary the cost assigned to a byte, then search
single and paired switches under 3,840,000 bytes with room for header
changes. This surrogate guides the search. The reported accuracy comes
from running the resulting model.

## Reference files

| File | SHA-256 |
|---|---|
| Input FOLO2-s Plus | `0667e378c8c4df28cbe1d84e78a640220569ae90381d3d2d3ccaf04ec2e5cf85` |
| Training filenames with LF line endings | `032395de6a91654327826e29e2948342db91cb02efc21055250bcf56f6ed19e1` |
| Packed FOLO2-s Plus | `ce386dd3b7a52006ae84e43ea3a012156041efb59015b4ed80f6d0f79c269e53` |
| Packed FOLO2-s Plus, lean | `bc0e35f33651875a014f7387081ee138098edbe3ae03341b7e7630a698e63d16` |

Both profiles pack 63 of 134 tensors. The model still has 8,113,552
fused parameters. Repeating each fit on the same patch dump reproduced
the exact bytes. Hardware, driver
or library changes can affect rounding and assignment decisions.

## Single-pass accuracy

The table uses all 5,000 COCO val2017 images on one Colab T4, one square
640-pixel input per image, batch 16, F32 execution, confidence 0.001,
SEBF, DFL-Rank, IoU 0.78 and 300 detections per image. AP is the COCO
metric in points. File size includes all metadata and tables.

| FOLO2-s Plus | Bytes | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| Uncompressed F16 | 16,241,768 | 43.87 | 61.26 | 47.75 |
| Default LUT1 | 4,728,794 | 43.56 | 60.96 | 47.45 |
| Lean LUT1 | 3,836,302 | 43.17 | 60.48 | 47.05 |

The smaller profile saves 76.4% of file bytes and loses 0.71 AP, computed
from the unrounded scores. Loading the model expands its weights to the
ordinary inference layout.

## One file for inference and transfer

Run [initialize.py](initialize.py) on the packed file and the original
unfused F32 weights used to create it. Both inputs must describe the same
classes and architecture. The comparison applies FOLO's model defaults
when older files omit fields such as BatchNorm epsilon or momentum.
The output works with both `predict --model`
and `train --weights`. It starts a new run with fresh optimizer state.

```sh
python bench/lut/initialize.py "$OUT/packed.folo" "$SOURCE" "$OUT/start.folo"
folo export --model "$OUT/start.folo" --format folo-f16 --output "$OUT/check.folo"
```

The algorithm preserves each decoded convolution's weight `W` and bias
`b`. For WS-QARep the entire kernel goes on the 3×3 branch. Initialize
the three smaller branches and any identity scale to zero. The
[storage format](../../docs/FORMAT.md#training-initializers) lets each
of those smaller branches take zero payload bytes.

For BatchNorm the folded gain is `γ / sqrt(v + ε)` and the shift is
`β − μ × gain`. Set the file's `ε` to `2^-10`. Search the positive
finite F16 variances for ones whose square root after adding `ε` is
exactly representable in F16. Pick the root nearest the original
absolute gain parameter. This gives unit gain when folded in F32.
Choose a half-precision mean near the original offset minus `b` and
retain it only if `β = μ + b` survives the cast and `β − μ = b`.
The fallback `μ = 0` always works for finite F16 biases.

The original decomposition into branches and the training statistics
cannot be recovered from a fused kernel. This initialization preserves
the represented inference function. A new training run uses the target
architecture's normalization settings and updates the statistics from
its batches. Validate on the intended data after fine-tuning.
