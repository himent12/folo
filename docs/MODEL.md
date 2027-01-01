# FOLO detector: model and training specification

This is the normative spec for the FOLO detectors, their loss, their training recipe and their inference path.
Sections 2 to 6 define the V1 architecture and section 11 defines V2. folo-nn implements the blocks, folo-vision
implements the model, head, assigner, loss, trainer and predictor. If code and this file disagree, one of them is a bug:
fix the code, or change this file in the same PR.

Conventions used throughout:
- Tensors are `NCHW`, `f32`. Images enter the model as RGB in `[0, 1]` (`u8 / 255`), no mean/std normalisation.
- `Conv(c1→c2, k, s)` always means the composite block of §2.1 (conv + BatchNorm + SiLU). A bare 2-D convolution with
  a bias and no BN is written `Conv2d`.
- Padding is `k / 2` (integer division) zeros on every side, so `H_out = floor((H + 2·(k/2) − k) / s) + 1`. With odd
  `k` and the stride-aligned inputs below, `H_out = H / s`.
- `split(x, [a, b])` splits along channels, the first `a` channels first. `cat(a, b, …)` concatenates along channels in
  the order written.
- `round(x)` is round-half-away-from-zero (Rust `f64::round`). `ln` is the natural log.
- Input height and width must be multiples of 32 (the largest stride). Training and validation use square inputs;
  prediction may use rectangular ones (§9.2).

## Model names and architectures

The public model names are `folo-n` (Nano), `folo-s` (Small), `folo-m` (Medium), `folo-l` (Large) and `folo-x`
(Extra large). `folo-n` and `folo-s` have [pretrained downloads](CLI.md#weights).

FOLO has two detector architectures. **V1** is the earlier, legacy architecture. **V2** is the new one, called
FOLO v2-Iso in §11. Training from scratch chooses between them by name, and `folo2-*` is the technical name of V2:

| In a command | What it uses |
|---|---|
| `folo predict --model folo-n`, `folo train --weights folo-n` | the cached download of that name, or a local file if one has exactly that path. The architecture is the one stored in the file |
| `folo train --model folo-n` to `folo-x` | a new V1 model |
| `folo train --model folo2-n` to `folo2-x` | a new V2 model (`--recipe frontier`, `vit` and `convnext` work only with V2) |

A file name does not settle the architecture. The current `folo-n.folo` is a V1 model with the
[compact box head](#compact-nano-box-head), and the current `folo-s.folo` is a V2 model. Every detector file
records its own in [`folo.config`](FORMAT.md): `"family": "folo"` is V1 and `"family": "folo2"` is V2. The `v2` in the
release tag `models-v2` and in older weights such as `folo-n-coco-v2` counts releases or training runs, not
architectures.

## 0. Summary of decisions

| topic | V1 choice |
|---|---|
| topology | YOLO11-class: Conv stem, C3k2 stages, SPPF, C2PSA (attention at P5 only), PAN-FPN neck, 3 levels (P3/P4/P5, strides 8/16/32) |
| scales | `n s m l x` = YOLO11 depth/width/max-channel multipliers; parameter shapes identical to YOLO11 (verified, §4) |
| head | anchor-free, decoupled box/class branches, DFL box regression with `reg_max = 16`, one-to-many + NMS by default; `head = "o2o"` adds the NMS-free one-to-one branch (dual assignment, predicts without NMS, §6.6) |
| assigner | task-aligned (TAL): `top_k = 10`, `alpha = 0.5`, `beta = 6.0`, CIoU overlaps, small-target box enlargement to 16 px, deterministic ties |
| loss | `7.5 · CIoU + 0.5 · BCE + 1.5 · DFL`, each normalised by the target-score sum, times the batch size |
| optimizer | `auto`: MuSGD (SGD + Nesterov plus a Muon step on conv weights) for every run since rule 4; the first version picked AdamW for short runs, SGD for long ones (§8.2) |
| schedule | linear LR decay to `lrf = 0.01`, 3 warmup epochs (bias LR 0.1 → lr0, momentum 0.8 → 0.937), nominal batch 64 via gradient accumulation |
| EMA | `d = 0.9999 · (1 − exp(−updates / 2000))`, over parameters and BN running stats |
| precision | f32 training by default, opt-in f16 AMP with dynamic loss scaling (§8.8); f32, f16, or CPU int8 (§9.6) inference after Conv+BN fusion |
| distillation | opt-in (`distill`, §8.9): frozen single-teacher or multi-teacher ensemble logit KD, BCKD, GT-verified DFL KD, CWD neck feature KD, and CrossKD head-tail KD (with training-only `1×1` adapters); off by default, training-only |

### 0.1 Recipe & inference extensions (summary)

| extension | switch / default | what it changes | spec |
|---|---|---|---|
| **Polar-FOLO / Polar3-CS9** | `musgd.ortho = polar4` (default for new MuSGD runs; `polar5`, `polar3_cs9`, legacy `ns5`) | 4-step minimax Remez orthogonalisation + step-0 Schatten-4 rescaling (12 GEMMs vs 15 for `ns5`); opt-in `polar3_cs9` runs 3-step Completed-Square degree-9 + step-0 Schatten-8 (6 wide `r×c` GEMMs, total degree 729) | §8.2 |
| **Conv-GeoMuon** | `musgd.geo = geo` (default in `for_arch`; legacy default `legacy`) | flattened 2-D conv aspect scaling `sqrt(max(1, c_out / (c_in · k_h · k_w)))` + zero-GEMM per-channel Polar LMO on depthwise convs | §8.2, §11.5 |
| **NorMuon / Cautious MuSGD** | `musgd.normuon_beta2` (`none`), `musgd.cautious` (`false`) | neuron-wise per-row F32 second-moment normalisation after Muon orthogonalisation (preserving `‖O‖_F`) and sign-aligned cautious update masking (`u · g > 0` with mean-preserving rescale) on every MuSGD group | §8.2 |
| **R-PIoU** | `loss.box_loss = rpiou` (default in `for_arch` at `box_gain = 5.5`; legacy `ciou`) | purely algebraic Rational-Focal Edge-Decoupled IoU (`rpiou_beta = 0.5`, `rpiou_kappa = 2.0`, `rpiou_delta = 0.5`) | §7.2, §11.5 |
| **S-AEIoU** | `loss.box_loss = saeiou` (opt-in) | Scale-Normalized Algebraic Edge IoU: scale-normalized focal-IoU `(1 − u)(1 + β·u)` + shape-weighted per-edge inverse-sqrt penalty (`rpiou_beta = 0.5`, `rpiou_kappa = 2.0`, `rpiou_delta = 0.5`; zero `atan`/`exp`, sharing R-PIoU's exponent-split DFL Jacobian on GPU backward) | §7.2 |
| **Inner-CIoU / WIoU v3** | `loss.box_loss = inner_ciou \| wiou_v3` (opt-in) | auxiliary-box Inner-CIoU (`inner_ratio = 0.7`) or dynamic non-monotonic Wise-IoU v3 (`wiou_alpha = 1.9`, `wiou_delta = 3.0`, `wiou_momentum = 0.01`, EMAs in `folo.wiou_iou_mean` and `folo.wiou_iou_mean_o2o`) | §7.2 |
| **VFL / QFL** | `loss.cls_loss = vfl \| qfl` (opt-in; default `bce`) | Varifocal Loss (`vfl_alpha = 0.75`, `vfl_gamma = 2.0`) or Quality Focal Loss (`qfl_beta = 2.0`); fused on CPU and GPU | §7.4 |
| **Backbone LR / freeze** | `backbone_lr_scale` and `backbone_layer_decay` (both `1.0`), `freeze_backbone_epochs` (`0`) | differential LR multiplier on `<group>.backbone` groups and initial backbone weight/BN freezing for transfer fine-tuning | §8.1 |
| **OT-DFL** | `loss.dfl_ot_weight = 0.25` (default in `for_arch`; legacy `0.0`) | exact `O(R)` log-space 1-D optimal-transport cumulative tail barrier added to DFL (active when `reg_max > 2`) | §7.4, §11.5 |
| **CRPS-DFL** | `loss.dfl_crps_weight > 0` (opt-in; default `0.0`) | closed-form `O(R)` 1-D excess CRPS / squared Energy Distance over dual-ended CDF masses `F_k` and `S_k` (`reg_max >= 2`, tails never cancel) | §7.4 |
| **Distillation (CWD / CrossKD / VFM / multi-teacher)** | `distill.teacher` (single or comma-separated), `teacher_weights`, `cwd_gain`, `cross_kd_gain`, `bckd_gamma`, `background_cls_scale`, `gt_verify`, `vfm_dir`, `vfm_gain`, `vfm_p4_gain`, `vfm_p3_gain`, `vfm_rel_gain`, `iou_gain` | frozen single-teacher or equal/weighted multi-teacher F32 logit KD, Channel-Wise neck feature KD (`cwd_gain`), Box + Cls CrossKD (`cross_kd_gain`), teacher IoU-head KD (`iou_gain`), and P3/P4/P5 VFM cosine KD with training-only projections and raw P5 patch affinity KD | §8.9 |
| **PC-PEMA** | `ema_mode = power` (opt-in; default `legacy`) | Prior-Shifted LR-Phase-Coupled Power-Law EMA (`γ₀ = 6.94`, `ρ = 0.25`, `lf_min = 0.01`, prior shift `t₀`) | §8.5 |
| **SEBF / W2 / DFL-CGR / DFL-Rank** | `--fusion sebf\|w2`, `--score dfl-cgr\|dfl-cgr-diou\|dfl-loop\|dfl-rank`, `--iou-alpha` (`0.5`), `--iou-rank-blend` | Student-t (`ν = 3`) IRLS exclusive-ownership fusion (`sebf`) or exact closed-form 2-Wasserstein Gaussian box barycenter (`w2`); confidence-gated repulsion (`dfl-cgr`/`dfl-cgr-diou`), 4-round neighbor message passing (`dfl-loop`), 12-unit learned readout (`dfl-rank`), and IoU quality score fusion (`iou_alpha` / `iou_rank_blend`) | §9.4, §11.4 |
| **DIoU-NMS / Soft-NMS** | `NmsConfig.nms_kind` (`{"kind": "diou" \| "soft_linear" \| "soft_gaussian"}`; default `standard`) | center-distance-aware DIoU-NMS (`IoU − ρ²/c² > iou`) or score-decaying Linear / Gaussian Soft-NMS (`sigma = 0.5`) | §9.3 |
| **int8 CPU** | `folo quantize`, `--precision int8` (opt-in; default `f32`) | post-training CPU int8 backbone/neck for both `folo-*` and `folo2-*` (`version: 2` per-channel C4 grids, per-part concat decoupling, direct `u8` stem `q8::stem_u8` / `SPD(2×2)` `stem_spd12_u8`, sensitivity-selected `f32_convs`; head stays `f32`) | §9.6 |
| **FOLO v2-Iso & frontier** | `FoloV2Model` / `FoloV2Config` (`folo2-n/s/m/l/x`, opt-in `wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_loops`, `fdr_cls_ctx`, `fdr_edge_sample`, `mhc_neck`, `vit_backbone`, `sta_rich`, `convnext_backbone`) | clean-sheet `ceil16`-aligned detector family (`StemV2`, `WsQARepConv3x3`, `FoloBlock`, `HyperContext`, `FullPadGate`, `LazyAlignHead`, `PeakSuppress`) plus opt-in wide-P5 scaling, `HyperContext` DW `5×5` spatial PE, P4 `AreaAttentionBlock`, P5 `AifiBlock` stack (`1..=4`), `BirkhoffNeckMix`, `LoopedFdrHead` (`fdr_loops`, `fdr_cls_ctx`, `fdr_edge_sample`), and hybrid Windowed+Global ViT + Spatial Tuning Adapter backbones (`VitStaBackbone`: `dinov2_s`, `dinov2_s_reg4`, `vit_t`; `sta_rich` refines its detail stream) or a hierarchical ConvNeXt backbone (`ConvNeXtBackbone`: `convnext_t`, `convnext_s`, `convnext_b`) | §11 |

## 1. Design rationale

**Topology: adopt YOLO11's, deliberately.** FOLO's risk is the from-scratch framework, not the architecture. YOLO11
is the best published accuracy-per-FLOP point among NMS-based YOLOs (YOLO11n: 39.5 COCO mAP50-95 at 6.5 GFLOPs,
against YOLOv8n's 37.3 at 8.7), and reproducing its parameter shapes exactly buys us an oracle: per-layer parameter
counts and shapes are checked against the reference (done for this spec, §4), and an optional local forward-parity
test can compare FOLO against reference weights (§10.5). Every deviation below is in the recipe, where we gain
determinism or simplicity.

**C3k2 over C2f.** C3k2 is built from the same primitives as C2f (1×1/3×3 Conv, channel split, concat, residual add):
no extra kernels, so no extra implementation cost. Its bottlenecks halve their hidden width (`e = 0.5`) and the
larger scales nest a C3k (two more 3×3s), which is where YOLO11's FLOP saving over YOLOv8 comes from.

**C2PSA (attention) at P5 only.** One attention stage at 20×20 tokens (640 px input) gives the backbone a global
receptive field. The whole C2PSA layer costs 4% of the FLOPs at n/s and 1.5% at l/x, and its two attention matmuls
only 0.06 to 0.37 GFLOPs. It needs batched matmul and a row softmax,
which folo-core and folo-gpu need anyway (GEMM, and the DFL softmax). We do not adopt YOLO26's extra attention in
the neck: more cost and more surface for little measured gain.

**DFL (`reg_max = 16`) over YOLO26-style direct regression.** Direct regression (`reg_max = 1`) shrinks the box output
from 64 to 4 channels per anchor and removes one softmax. But the raw distance it regresses is unbounded and can go
negative early in training, and YOLO26 pairs it with a new loss schedule (ProgLoss) and MuSGD to train well. DFL gives
bounded, non-negative distances (`0..15` strides), a well-conditioned cross-entropy signal and a proven recipe. Its
cost is a 1×1 conv to 64 instead of 4 channels plus a 16-way softmax per side, about 1% of folo-n's FLOPs. `reg_max` stays a config
field so direct regression can be added later without a format break.

**One-to-many head + NMS by default; NMS-free head opt-in.** Dual assignment (YOLOv10/YOLO26) doubles head compute
in training and converges more slowly on small data, and our M2 gate is fast convergence on the synthetic shapes
set. NMS costs well under 1 ms on CPU at `conf = 0.25`. So `head = "o2m"` stays the default and `head = "o2o"`
(§6.6, `folo train --head o2o`) adds the one-to-one branch under names reserved from the start, so v1 files are
unchanged and still load.

**Assigner tweaks.** The TAL values (`top_k 10, alpha 0.5, beta 6.0`) are the reference ones. Two changes: (1) ground
truths smaller than 16 px on a side are enlarged to 16 px *for candidate selection only*, so a tiny object always
contains anchor centres (this is YOLO26's small-target-aware assignment, and it matters for the shapes set). (2) Ties
are broken by index and conflicts are resolved only among the ground truths that actually selected the anchor. The
reference leaves ties to the GPU top-k, and resolves conflicts across all ground truths. Ours is deterministic and
easier to test.

**Optimizer: SGD and AdamW at first, MuSGD since.** The first version left out MuSGD (YOLO26: a batched Newton–Schulz
orthogonalisation for every conv weight, a lot of new kernel surface for a gain reported mainly on long COCO runs)
and had `auto` pick SGD with Nesterov momentum for long runs and AdamW with the reference's class-count-fitted LR for
short runs and small datasets. MuSGD has since been implemented (§8.2) and measured: it beats both on every run
length tried, fine-tunes included, so `auto` rule 4 picks it everywhere (docs/notes/hill/learn.md, docs/notes/hill/r2-learn.md).

**Tricks that pay for themselves:** mosaic (the biggest single gain on small datasets), closing mosaic for the last
epochs (it removes the train/test distribution gap), EMA (smoother, better validation weights for one extra copy of the weights), LR and
momentum warmup with a high bias LR (stability in the first epoch), gradient-norm clipping at 10 (insurance against
spikes), the nominal batch of 64 with gradient accumulation (the recipe works at any batch size that fits in memory),
and the prior-probability bias init (a sane initial classification loss). **Left out of the first version:** mixup, copy-paste,
multi-scale training, rectangular training batches, AMP, label smoothing and test-time augmentation. They are
either small or negative for n/s models, or they add pipeline complexity before we can measure them.

## 2. Building blocks

All blocks are deterministic functions of their inputs and parameters. "Residual" means elementwise addition of the
block input to the block output (same shape).

### 2.1 Conv (conv + BN + activation)
```
Conv(c1→c2, k, s, g=1, act=SiLU):
  y = act(BN(conv2d(x, W, stride=s, padding=k/2, groups=g, bias=none)))
  W: [c2, c1/g, k, k]
```
- **BatchNorm2d**: `eps = 1e-3`, `momentum = 0.03` (PyTorch convention:
  `running = (1 − 0.03) · running + 0.03 · batch_stat`). Training normalises with the batch mean and the *biased*
  batch variance over `N·H·W`. The running variance is updated with the *unbiased* variance (`· n / (n − 1)`).
  Evaluation uses the running statistics. Learnable `weight` (γ) and `bias` (β) per channel. Training rejects any
  batch where some BN layer would see `N·H·W < 2` (impossible with the `imgsz ≥ 64` rule of §8.1).
- **SiLU**: `x · sigmoid(x)`. `act=none` means identity (BN output returned).
- **DWConv(c→c, k)**: `Conv(c→c, k, 1, g=c)`, depthwise, with BN and SiLU.

### 2.2 Bottleneck
```
Bottleneck(c1→c2, k=(3,3), e, shortcut=true):
  h = int(c2 · e)
  y = Conv(h→c2, k[1], 1)(Conv(c1→h, k[0], 1)(x))
  out = x + y   if shortcut and c1 == c2,  else y
```
FOLO only instantiates bottlenecks with `c1 == c2` and `shortcut = true`, so every bottleneck is residual.

### 2.3 C3k
```
C3k(c1→c2, n=2, e=0.5):
  h = int(c2 · e)
  a = Bottleneck(h→h, k=(3,3), e=1.0) applied n times in sequence to Conv(c1→h, 1, 1)(x)    # cv1, block{j}
  b = Conv(c1→h, 1, 1)(x)                                                                  # cv2
  out = Conv(2h→c2, 1, 1)(cat(a, b))                                                       # cv3
```

### 2.4 C3k2
```
C3k2(c1→c2, n, c3k, e):
  c = int(c2 · e)
  y0, y1 = split(Conv(c1→2c, 1, 1)(x), [c, c])                                             # cv1
  for i in 0..n:  y_{i+2} = block_i(y_{i+1})                                               # block{i}
  out = Conv((2+n)·c → c2, 1, 1)(cat(y0, y1, y2, …, y_{n+1}))                              # cv2
  block_i = C3k(c→c, n=2, e=0.5)              if c3k
            Bottleneck(c→c, k=(3,3), e=0.5)   otherwise
```
`c3k` is forced to `true` for every C3k2 in scales `m`, `l` and `x` (see the tables).

### 2.5 SPPF
```
SPPF(c1→c2, k=5):
  h = c1 / 2
  y0 = Conv(c1→h, 1, 1)(x)                                                                 # cv1 (with SiLU)
  y1 = maxpool(y0);  y2 = maxpool(y1);  y3 = maxpool(y2)      # maxpool: kernel 5, stride 1, padding 2
  out = Conv(4h→c2, 1, 1)(cat(y0, y1, y2, y3))                                             # cv2
```
Max-pool padding never wins: padded positions count as −∞ (output size equals input size).

### 2.6 Attention (multi-head self-attention over spatial positions)
```
Attention(C, heads):
  hd = C / heads;  kd = hd / 2;  scale = kd^-0.5;  N = H·W
  qkv = Conv(C → C + 2·kd·heads, 1, 1, act=none)(x)                                        # qkv
  view qkv as [B, heads, 2·kd + hd, N]  (channel index = head·(2·kd + hd) + j)
  q = qkv[:, :, 0:kd, :];  k = qkv[:, :, kd:2kd, :];  v = qkv[:, :, 2kd:2kd+hd, :]
  A[b,h,i,j] = softmax_j( scale · Σ_d q[b,h,d,i] · k[b,h,d,j] )                            # [B, heads, N, N]
  o[b,h,d,i] = Σ_j v[b,h,d,j] · A[b,h,i,j]                                                 # [B, heads, hd, N]
  o, v viewed as [B, C, H, W]  (channel index = head·hd + d)
  out = Conv(C→C, 1, 1, act=none)(o + Conv(C→C, 3, 1, g=C, act=none)(v))                   # proj, pe
```
`heads = max(C / 64, 1)` wherever Attention is used. Softmax subtracts the row maximum before `exp`.

### 2.7 PSABlock and C2PSA
```
PSABlock(c):
  x = x + Attention(c, heads = max(c / 64, 1))(x)                                          # attn
  x = x + Conv(2c→c, 1, 1, act=none)(Conv(c→2c, 1, 1)(x))                                  # ffn1, ffn2
C2PSA(c1→c1, n):
  c = c1 / 2
  a, b = split(Conv(c1→2c, 1, 1)(x), [c, c])                                               # cv1
  b = PSABlock(c) applied n times in sequence to b                                         # block{i}
  out = Conv(2c→c1, 1, 1)(cat(a, b))                                                       # cv2
```

### 2.8 Glue
- **Upsample**: nearest neighbour ×2: `out[y][x] = in[y / 2][x / 2]`.
- **Concat**: along channels, operands in the order of the table's `from` column.
- **DFL decode** (no parameters): for each anchor and side, `p = softmax(logits[0..16])`, distance `Σ_i i · p_i`.
  The projection `[0, 1, …, 15]` is a constant, not a stored tensor.

### 2.9 Initialisation
All tensors are initialised in canonical order (the order the name list of §5 enumerates them, which is module
construction order), each drawing from the model's seeded `folo_core::rng` stream in turn, so the same seed gives the
same model on every backend.
- Every conv weight (including depthwise convs and the head's `Conv2d`s): `U(−b, b)` with `b = 1 / sqrt(fan_in)`,
  `fan_in = (c_in / groups) · k · k`. This is PyTorch's default, `kaiming_uniform(a = √5)`.
- `Conv2d` biases (head outputs only) are overwritten by the priors below. Before that they draw from `U(−b, b)` like
  the weights, so the RNG stream stays aligned.
- BatchNorm: `weight = 1`, `bias = 0`, `running_mean = 0`, `running_var = 1`.
- **Head priors** (§6.5) overwrite the output biases after the draws.

## 3. Scaling and model config

Each layer in §4 is written for a base model. A scale `(depth d, width w, max_channels M)` maps the base arguments to
concrete ones:
- channels: `ch(c) = ceil(min(c, M) · w / 8) · 8`
- repeats: `rep(n) = max(round(n · d), 1)` if `n > 1`, else `n`
- C3k2 `c3k` flag: the base flag, forced to `true` for `m`, `l`, `x`

| scale | depth | width | max_channels | C2PSA heads | P3 / P4 / P5 channels | `c_box` | `c_cls` (nc = 80) |
|---|---:|---:|---:|---:|---|---:|---:|
| n | 0.50 | 0.25 | 1024 | 2 | 64 / 128 / 256 | 64 | 80 |
| s | 0.50 | 0.50 | 1024 | 4 | 128 / 256 / 512 | 64 | 128 |
| m | 0.50 | 1.00 | 512 | 4 | 256 / 512 / 512 | 64 | 256 |
| l | 1.00 | 1.00 | 512 | 4 | 256 / 512 / 512 | 64 | 256 |
| x | 1.00 | 1.50 | 512 | 6 | 384 / 768 / 768 | 96 | 384 |

**Model config** (`folo.config` in `.folo` files, see docs/FORMAT.md). v1 readers require `depth`, `width` and
`max_channels` to equal the row for `scale`, `strides = [8, 16, 32]`, `reg_max = 16`, `head` one of `"o2m"` and
`"o2o"` (§6.6), and `in_channels = 3`:
```json
{ "family": "folo", "spec": 1, "scale": "n", "depth": 0.5, "width": 0.25, "max_channels": 1024,
  "num_classes": 80, "in_channels": 3, "strides": [8, 16, 32], "reg_max": 16, "head": "o2m",
  "bn_eps": 0.001, "bn_momentum": 0.03 }
```

## 4. Layer tables

Base layers (index, `from`, block, base arguments). `-1` means the previous layer:
```
 0 -1      Conv  (64, k3, s2)                 P1/2        12 [11,6]  Concat
 1 -1      Conv  (128, k3, s2)                P2/4        13 -1      C3k2 (512, n2, c3k=no, e=0.5)
 2 -1      C3k2  (256, n2, c3k=no, e=0.25)                14 -1      Upsample ×2
 3 -1      Conv  (256, k3, s2)                P3/8        15 [14,4]  Concat
 4 -1      C3k2  (512, n2, c3k=no, e=0.25)                16 -1      C3k2 (256, n2, c3k=no, e=0.5)    → P3 out
 5 -1      Conv  (512, k3, s2)                P4/16       17 -1      Conv (256, k3, s2)
 6 -1      C3k2  (512, n2, c3k=yes, e=0.5)                18 [17,13] Concat
 7 -1      Conv  (1024, k3, s2)               P5/32       19 -1      C3k2 (512, n2, c3k=no, e=0.5)    → P4 out
 8 -1      C3k2  (1024, n2, c3k=yes, e=0.5)               20 -1      Conv (512, k3, s2)
 9 -1      SPPF  (1024, k5)                               21 [20,10] Concat
10 -1      C2PSA (1024, n2)                               22 -1      C3k2 (1024, n2, c3k=yes, e=0.5)  → P5 out
11 -1      Upsample ×2                                    23 [16,19,22] Detect
```

The tables below are computed (not hand-written) for `num_classes = 80` and a 640×640 input. `params` counts
learnable tensors only (conv weights, BN γ/β, head biases); BN running statistics are buffers and not counted. GFLOPs
are `2 ×` the multiply–accumulates of all convolutions plus the two attention matmuls; biases, BN, activations,
pooling, upsampling and adds are excluded. Ultralytics' tool counts slightly more, so it reports 6.6 / 21.7 / 68.5 /
87.6 / 196.0. The per-layer parameter counts and output shapes match Ultralytics' YOLO11 models exactly for every
scale, and the totals equal YOLO11's trainable ("gradients") counts.

| scale | params (nc = 80) | params (nc = 4) | params (nc = 1) | GFLOPs @640 | GFLOPs @320 | named tensors (params + buffers) |
|---|---:|---:|---:|---:|---:|---|
| folo-n | 2,624,064 | 2,590,604 | 2,590,019 | 6.54 | 1.62 | 255 + 162 |
| folo-s | 9,458,736 | 9,429,324 | 9,428,163 | 21.59 | 5.37 | 255 + 162 |
| folo-m | 20,114,672 | 20,056,076 | 20,053,763 | 68.10 | 17.00 | 330 + 212 |
| folo-l | 25,372,144 | 25,313,548 | 25,311,235 | 87.15 | 21.74 | 513 + 334 |
| folo-x | 56,966,160 | 56,878,380 | 56,874,915 | 195.27 | 48.75 | 513 + 334 |

The head's class width `c_cls = max(C_P3, min(nc, 100))` depends on `nc`, so the class count changes more than the
output layer. Only row 23 (head) differs between class counts. Output shapes are `C × H × W`. At 320 px every `H` and
`W` halves.

#### folo-n

| # | name | from | block | arguments | output at 640 | params | GFLOPs |
|---:|---|---|---|---|---|---:|---:|
| 0 | `backbone.stem` | -1 | Conv | 3→16, k3 s2 | 16 × 320 × 320 | 464 | 0.088 |
| 1 | `backbone.down2` | -1 | Conv | 16→32, k3 s2 | 32 × 160 × 160 | 4,672 | 0.236 |
| 2 | `backbone.stage2` | -1 | C3k2 | 32→64, n=1, c3k=no, e=0.25 | 64 × 160 × 160 | 6,640 | 0.328 |
| 3 | `backbone.down3` | -1 | Conv | 64→64, k3 s2 | 64 × 80 × 80 | 36,992 | 0.472 |
| 4 | `backbone.stage3` | -1 | C3k2 | 64→128, n=1, c3k=no, e=0.25 | 128 × 80 × 80 | 26,080 | 0.328 |
| 5 | `backbone.down4` | -1 | Conv | 128→128, k3 s2 | 128 × 40 × 40 | 147,712 | 0.472 |
| 6 | `backbone.stage4` | -1 | C3k2 | 128→128, n=1, c3k=yes, e=0.5 | 128 × 40 × 40 | 87,040 | 0.275 |
| 7 | `backbone.down5` | -1 | Conv | 128→256, k3 s2 | 256 × 20 × 20 | 295,424 | 0.236 |
| 8 | `backbone.stage5` | -1 | C3k2 | 256→256, n=1, c3k=yes, e=0.5 | 256 × 20 × 20 | 346,112 | 0.275 |
| 9 | `backbone.sppf` | -1 | SPPF | 256→256, k5 | 256 × 20 × 20 | 164,608 | 0.131 |
| 10 | `backbone.psa` | -1 | C2PSA | 256→256, n=1, heads=2 | 256 × 20 × 20 | 249,728 | 0.259 |
| 11 | — | 10 | Upsample | ×2 nearest | 256 × 40 × 40 | 0 | 0 |
| 12 | — | 11, 6 | Concat | channels | 384 × 40 × 40 | 0 | 0 |
| 13 | `neck.td4` | -1 | C3k2 | 384→128, n=1, c3k=no, e=0.5 | 128 × 40 × 40 | 111,296 | 0.354 |
| 14 | — | 13 | Upsample | ×2 nearest | 128 × 80 × 80 | 0 | 0 |
| 15 | — | 14, 4 | Concat | channels | 256 × 80 × 80 | 0 | 0 |
| 16 | `neck.out3` | -1 | C3k2 | 256→64, n=1, c3k=no, e=0.5 | 64 × 80 × 80 | 32,096 | 0.406 |
| 17 | `neck.down3` | -1 | Conv | 64→64, k3 s2 | 64 × 40 × 40 | 36,992 | 0.118 |
| 18 | — | 17, 13 | Concat | channels | 192 × 40 × 40 | 0 | 0 |
| 19 | `neck.out4` | -1 | C3k2 | 192→128, n=1, c3k=no, e=0.5 | 128 × 40 × 40 | 86,720 | 0.275 |
| 20 | `neck.down4` | -1 | Conv | 128→128, k3 s2 | 128 × 20 × 20 | 147,712 | 0.118 |
| 21 | — | 20, 10 | Concat | channels | 384 × 20 × 20 | 0 | 0 |
| 22 | `neck.out5` | -1 | C3k2 | 384→256, n=1, c3k=yes, e=0.5 | 256 × 20 × 20 | 378,880 | 0.301 |
| 23 | `head` | 16, 19, 22 | Detect | in 64/128/256, c_box=64, c_cls=80 | 144 × 8400 | 464,896 | 1.869 |
| | **total** | | | | | **2,624,064** | **6.54** |

**Sharing stride-two products.** In layers 1, 3 and 5, a 2×2 output patch spans a 5×5
input patch. The [CPU stride-two kernel](CORE.md#stride-two-inference-on-folo-n)
uses 25 channel dot products for that patch instead of 36. At 640×640,
using it at all three stages saves
`11 × (80² × 16 × 32 + 40² × 64 × 64 + 20² × 128 × 128) = 180,224,000`
multiply-accumulates before transform overhead. Traced and ordinary inference use
the same downsampling rules. Summation order changes slightly. The benchmark
below checks these layers with a numerical tolerance and the top-down paths bitwise.

**Reusing coarse projections at inference.** At layers 13 and 16 the first 1×1 convolution sees an
upsampled coarse map `L` and a skip map `H`. Split its weights by input channel into `A` and `B`.
The pointwise map commutes with nearest-neighbor expansion, so the entry layer can compute
`SiLU(up(A L) + B H + bias)`. This saves `3 × (20² × 256 × 128 + 40² × 128 × 64) = 78,643,200`
multiply-accumulates at 640×640. The table counts the original graph. Weights and exports are unchanged.

Fused FOLO-n uses this [CPU inference path](CORE.md#concatenated-inputs-and-fused-convs) for eligible
batch-one F32 inputs with gradient recording disabled. A small map on a large worker pool may use the
original convolution to avoid an extra synchronization. Layer tracing materializes the full graph.
Run `RAYON_NUM_THREADS=8 cargo bench -p folo-vision --bench pyramid` for paired timings and a
bitwise comparison with the explicit resize and concatenated-input convolution. Set `FOLO_BENCH_WEIGHTS`
to a FOLO-n file and `FOLO_BENCH_IMAGES` to an image folder to check both raw heads against a
traced forward at 640×640 and 640×384. `FOLO_BENCH_IMAGES_N` limits the images (default 16).

#### folo-s

| # | name | from | block | arguments | output at 640 | params | GFLOPs |
|---:|---|---|---|---|---|---:|---:|
| 0 | `backbone.stem` | -1 | Conv | 3→32, k3 s2 | 32 × 320 × 320 | 928 | 0.177 |
| 1 | `backbone.down2` | -1 | Conv | 32→64, k3 s2 | 64 × 160 × 160 | 18,560 | 0.944 |
| 2 | `backbone.stage2` | -1 | C3k2 | 64→128, n=1, c3k=no, e=0.25 | 128 × 160 × 160 | 26,080 | 1.311 |
| 3 | `backbone.down3` | -1 | Conv | 128→128, k3 s2 | 128 × 80 × 80 | 147,712 | 1.887 |
| 4 | `backbone.stage3` | -1 | C3k2 | 128→256, n=1, c3k=no, e=0.25 | 256 × 80 × 80 | 103,360 | 1.311 |
| 5 | `backbone.down4` | -1 | Conv | 256→256, k3 s2 | 256 × 40 × 40 | 590,336 | 1.887 |
| 6 | `backbone.stage4` | -1 | C3k2 | 256→256, n=1, c3k=yes, e=0.5 | 256 × 40 × 40 | 346,112 | 1.101 |
| 7 | `backbone.down5` | -1 | Conv | 256→512, k3 s2 | 512 × 20 × 20 | 1,180,672 | 0.944 |
| 8 | `backbone.stage5` | -1 | C3k2 | 512→512, n=1, c3k=yes, e=0.5 | 512 × 20 × 20 | 1,380,352 | 1.101 |
| 9 | `backbone.sppf` | -1 | SPPF | 512→512, k5 | 512 × 20 × 20 | 656,896 | 0.524 |
| 10 | `backbone.psa` | -1 | C2PSA | 512→512, n=1, heads=4 | 512 × 20 × 20 | 990,976 | 0.911 |
| 11 | — | 10 | Upsample | ×2 nearest | 512 × 40 × 40 | 0 | 0 |
| 12 | — | 11, 6 | Concat | channels | 768 × 40 × 40 | 0 | 0 |
| 13 | `neck.td4` | -1 | C3k2 | 768→256, n=1, c3k=no, e=0.5 | 256 × 40 × 40 | 443,776 | 1.416 |
| 14 | — | 13 | Upsample | ×2 nearest | 256 × 80 × 80 | 0 | 0 |
| 15 | — | 14, 4 | Concat | channels | 512 × 80 × 80 | 0 | 0 |
| 16 | `neck.out3` | -1 | C3k2 | 512→128, n=1, c3k=no, e=0.5 | 128 × 80 × 80 | 127,680 | 1.625 |
| 17 | `neck.down3` | -1 | Conv | 128→128, k3 s2 | 128 × 40 × 40 | 147,712 | 0.472 |
| 18 | — | 17, 13 | Concat | channels | 384 × 40 × 40 | 0 | 0 |
| 19 | `neck.out4` | -1 | C3k2 | 384→256, n=1, c3k=no, e=0.5 | 256 × 40 × 40 | 345,472 | 1.101 |
| 20 | `neck.down4` | -1 | Conv | 256→256, k3 s2 | 256 × 20 × 20 | 590,336 | 0.472 |
| 21 | — | 20, 10 | Concat | channels | 768 × 20 × 20 | 0 | 0 |
| 22 | `neck.out5` | -1 | C3k2 | 768→512, n=1, c3k=yes, e=0.5 | 512 × 20 × 20 | 1,511,424 | 1.206 |
| 23 | `head` | 16, 19, 22 | Detect | in 128/256/512, c_box=64, c_cls=128 | 144 × 8400 | 850,352 | 3.199 |
| | **total** | | | | | **9,458,736** | **21.59** |

#### folo-m

| # | name | from | block | arguments | output at 640 | params | GFLOPs |
|---:|---|---|---|---|---|---:|---:|
| 0 | `backbone.stem` | -1 | Conv | 3→64, k3 s2 | 64 × 320 × 320 | 1,856 | 0.354 |
| 1 | `backbone.down2` | -1 | Conv | 64→128, k3 s2 | 128 × 160 × 160 | 73,984 | 3.775 |
| 2 | `backbone.stage2` | -1 | C3k2 | 128→256, n=1, c3k=yes, e=0.25 | 256 × 160 × 160 | 111,872 | 5.662 |
| 3 | `backbone.down3` | -1 | Conv | 256→256, k3 s2 | 256 × 80 × 80 | 590,336 | 7.550 |
| 4 | `backbone.stage3` | -1 | C3k2 | 256→512, n=1, c3k=yes, e=0.25 | 512 × 80 × 80 | 444,928 | 5.662 |
| 5 | `backbone.down4` | -1 | Conv | 512→512, k3 s2 | 512 × 40 × 40 | 2,360,320 | 7.550 |
| 6 | `backbone.stage4` | -1 | C3k2 | 512→512, n=1, c3k=yes, e=0.5 | 512 × 40 × 40 | 1,380,352 | 4.404 |
| 7 | `backbone.down5` | -1 | Conv | 512→512, k3 s2 | 512 × 20 × 20 | 2,360,320 | 1.887 |
| 8 | `backbone.stage5` | -1 | C3k2 | 512→512, n=1, c3k=yes, e=0.5 | 512 × 20 × 20 | 1,380,352 | 1.101 |
| 9 | `backbone.sppf` | -1 | SPPF | 512→512, k5 | 512 × 20 × 20 | 656,896 | 0.524 |
| 10 | `backbone.psa` | -1 | C2PSA | 512→512, n=1, heads=4 | 512 × 20 × 20 | 990,976 | 0.911 |
| 11 | — | 10 | Upsample | ×2 nearest | 512 × 40 × 40 | 0 | 0 |
| 12 | — | 11, 6 | Concat | channels | 1024 × 40 × 40 | 0 | 0 |
| 13 | `neck.td4` | -1 | C3k2 | 1024→512, n=1, c3k=yes, e=0.5 | 512 × 40 × 40 | 1,642,496 | 5.243 |
| 14 | — | 13 | Upsample | ×2 nearest | 512 × 80 × 80 | 0 | 0 |
| 15 | — | 14, 4 | Concat | channels | 1024 × 80 × 80 | 0 | 0 |
| 16 | `neck.out3` | -1 | C3k2 | 1024→256, n=1, c3k=yes, e=0.5 | 256 × 80 × 80 | 542,720 | 6.921 |
| 17 | `neck.down3` | -1 | Conv | 256→256, k3 s2 | 256 × 40 × 40 | 590,336 | 1.887 |
| 18 | — | 17, 13 | Concat | channels | 768 × 40 × 40 | 0 | 0 |
| 19 | `neck.out4` | -1 | C3k2 | 768→512, n=1, c3k=yes, e=0.5 | 512 × 40 × 40 | 1,511,424 | 4.823 |
| 20 | `neck.down4` | -1 | Conv | 512→512, k3 s2 | 512 × 20 × 20 | 2,360,320 | 1.887 |
| 21 | — | 20, 10 | Concat | channels | 1024 × 20 × 20 | 0 | 0 |
| 22 | `neck.out5` | -1 | C3k2 | 1024→512, n=1, c3k=yes, e=0.5 | 512 × 20 × 20 | 1,642,496 | 1.311 |
| 23 | `head` | 16, 19, 22 | Detect | in 256/512/512, c_box=64, c_cls=256 | 144 × 8400 | 1,472,688 | 6.650 |
| | **total** | | | | | **20,114,672** | **68.10** |

#### folo-l

| # | name | from | block | arguments | output at 640 | params | GFLOPs |
|---:|---|---|---|---|---|---:|---:|
| 0 | `backbone.stem` | -1 | Conv | 3→64, k3 s2 | 64 × 320 × 320 | 1,856 | 0.354 |
| 1 | `backbone.down2` | -1 | Conv | 64→128, k3 s2 | 128 × 160 × 160 | 73,984 | 3.775 |
| 2 | `backbone.stage2` | -1 | C3k2 | 128→256, n=2, c3k=yes, e=0.25 | 256 × 160 × 160 | 173,824 | 8.808 |
| 3 | `backbone.down3` | -1 | Conv | 256→256, k3 s2 | 256 × 80 × 80 | 590,336 | 7.550 |
| 4 | `backbone.stage3` | -1 | C3k2 | 256→512, n=2, c3k=yes, e=0.25 | 512 × 80 × 80 | 691,712 | 8.808 |
| 5 | `backbone.down4` | -1 | Conv | 512→512, k3 s2 | 512 × 40 × 40 | 2,360,320 | 7.550 |
| 6 | `backbone.stage4` | -1 | C3k2 | 512→512, n=2, c3k=yes, e=0.5 | 512 × 40 × 40 | 2,234,368 | 7.130 |
| 7 | `backbone.down5` | -1 | Conv | 512→512, k3 s2 | 512 × 20 × 20 | 2,360,320 | 1.887 |
| 8 | `backbone.stage5` | -1 | C3k2 | 512→512, n=2, c3k=yes, e=0.5 | 512 × 20 × 20 | 2,234,368 | 1.783 |
| 9 | `backbone.sppf` | -1 | SPPF | 512→512, k5 | 512 × 20 × 20 | 656,896 | 0.524 |
| 10 | `backbone.psa` | -1 | C2PSA | 512→512, n=2, heads=4 | 512 × 20 × 20 | 1,455,616 | 1.403 |
| 11 | — | 10 | Upsample | ×2 nearest | 512 × 40 × 40 | 0 | 0 |
| 12 | — | 11, 6 | Concat | channels | 1024 × 40 × 40 | 0 | 0 |
| 13 | `neck.td4` | -1 | C3k2 | 1024→512, n=2, c3k=yes, e=0.5 | 512 × 40 × 40 | 2,496,512 | 7.969 |
| 14 | — | 13 | Upsample | ×2 nearest | 512 × 80 × 80 | 0 | 0 |
| 15 | — | 14, 4 | Concat | channels | 1024 × 80 × 80 | 0 | 0 |
| 16 | `neck.out3` | -1 | C3k2 | 1024→256, n=2, c3k=yes, e=0.5 | 256 × 80 × 80 | 756,736 | 9.647 |
| 17 | `neck.down3` | -1 | Conv | 256→256, k3 s2 | 256 × 40 × 40 | 590,336 | 1.887 |
| 18 | — | 17, 13 | Concat | channels | 768 × 40 × 40 | 0 | 0 |
| 19 | `neck.out4` | -1 | C3k2 | 768→512, n=2, c3k=yes, e=0.5 | 512 × 40 × 40 | 2,365,440 | 7.550 |
| 20 | `neck.down4` | -1 | Conv | 512→512, k3 s2 | 512 × 20 × 20 | 2,360,320 | 1.887 |
| 21 | — | 20, 10 | Concat | channels | 1024 × 20 × 20 | 0 | 0 |
| 22 | `neck.out5` | -1 | C3k2 | 1024→512, n=2, c3k=yes, e=0.5 | 512 × 20 × 20 | 2,496,512 | 1.992 |
| 23 | `head` | 16, 19, 22 | Detect | in 256/512/512, c_box=64, c_cls=256 | 144 × 8400 | 1,472,688 | 6.650 |
| | **total** | | | | | **25,372,144** | **87.15** |

#### folo-x

| # | name | from | block | arguments | output at 640 | params | GFLOPs |
|---:|---|---|---|---|---|---:|---:|
| 0 | `backbone.stem` | -1 | Conv | 3→96, k3 s2 | 96 × 320 × 320 | 2,784 | 0.531 |
| 1 | `backbone.down2` | -1 | Conv | 96→192, k3 s2 | 192 × 160 × 160 | 166,272 | 8.493 |
| 2 | `backbone.stage2` | -1 | C3k2 | 192→384, n=2, c3k=yes, e=0.25 | 384 × 160 × 160 | 389,760 | 19.818 |
| 3 | `backbone.down3` | -1 | Conv | 384→384, k3 s2 | 384 × 80 × 80 | 1,327,872 | 16.987 |
| 4 | `backbone.stage3` | -1 | C3k2 | 384→768, n=2, c3k=yes, e=0.25 | 768 × 80 × 80 | 1,553,664 | 19.818 |
| 5 | `backbone.down4` | -1 | Conv | 768→768, k3 s2 | 768 × 40 × 40 | 5,309,952 | 16.987 |
| 6 | `backbone.stage4` | -1 | C3k2 | 768→768, n=2, c3k=yes, e=0.5 | 768 × 40 × 40 | 5,022,720 | 16.043 |
| 7 | `backbone.down5` | -1 | Conv | 768→768, k3 s2 | 768 × 20 × 20 | 5,309,952 | 4.247 |
| 8 | `backbone.stage5` | -1 | C3k2 | 768→768, n=2, c3k=yes, e=0.5 | 768 × 20 × 20 | 5,022,720 | 4.011 |
| 9 | `backbone.sppf` | -1 | SPPF | 768→768, k5 | 768 × 20 × 20 | 1,476,864 | 1.180 |
| 10 | `backbone.psa` | -1 | C2PSA | 768→768, n=2, heads=6 | 768 × 20 × 20 | 3,264,768 | 2.969 |
| 11 | — | 10 | Upsample | ×2 nearest | 768 × 40 × 40 | 0 | 0 |
| 12 | — | 11, 6 | Concat | channels | 1536 × 40 × 40 | 0 | 0 |
| 13 | `neck.td4` | -1 | C3k2 | 1536→768, n=2, c3k=yes, e=0.5 | 768 × 40 × 40 | 5,612,544 | 17.931 |
| 14 | — | 13 | Upsample | ×2 nearest | 768 × 80 × 80 | 0 | 0 |
| 15 | — | 14, 4 | Concat | channels | 1536 × 80 × 80 | 0 | 0 |
| 16 | `neck.out3` | -1 | C3k2 | 1536→384, n=2, c3k=yes, e=0.5 | 384 × 80 × 80 | 1,700,352 | 21.706 |
| 17 | `neck.down3` | -1 | Conv | 384→384, k3 s2 | 384 × 40 × 40 | 1,327,872 | 4.247 |
| 18 | — | 17, 13 | Concat | channels | 1152 × 40 × 40 | 0 | 0 |
| 19 | `neck.out4` | -1 | C3k2 | 1152→768, n=2, c3k=yes, e=0.5 | 768 × 40 × 40 | 5,317,632 | 16.987 |
| 20 | `neck.down4` | -1 | Conv | 768→768, k3 s2 | 768 × 20 × 20 | 5,309,952 | 4.247 |
| 21 | — | 20, 10 | Concat | channels | 1536 × 20 × 20 | 0 | 0 |
| 22 | `neck.out5` | -1 | C3k2 | 1536→768, n=2, c3k=yes, e=0.5 | 768 × 20 × 20 | 5,612,544 | 4.483 |
| 23 | `head` | 16, 19, 22 | Detect | in 384/768/768, c_box=96, c_cls=384 | 144 × 8400 | 3,237,936 | 14.588 |
| | **total** | | | | | **56,966,160** | **195.27** |

## 5. Parameter names (`.folo`)

Names are dotted paths: `<layer prefix>.<sub-block path>.<tensor>`. Layer prefixes are the `name` column of §4 plus
the head names below. Sub-block names come from the block definitions in §2 (the `# name` comments).

| module | tensors |
|---|---|
| Conv | `<p>.conv.weight`, `<p>.bn.weight`, `<p>.bn.bias`, `<p>.bn.running_mean`, `<p>.bn.running_var` (the last two are buffers; `num_batches_tracked` is not stored) |
| Conv2d (head outputs) | `<p>.weight`, `<p>.bias` |
| Bottleneck | `<p>.cv1.*`, `<p>.cv2.*` |
| C3k | `<p>.cv1.*`, `<p>.cv2.*`, `<p>.cv3.*`, `<p>.block{j}.*` (j = 0, 1) |
| C3k2 | `<p>.cv1.*`, `<p>.cv2.*`, `<p>.block{i}.*` (i = 0 .. n−1) |
| SPPF | `<p>.cv1.*`, `<p>.cv2.*` |
| C2PSA | `<p>.cv1.*`, `<p>.cv2.*`, `<p>.block{i}.attn.qkv.*`, `.attn.proj.*`, `.attn.pe.*`, `.ffn1.*`, `.ffn2.*` |
| Detect, per level `L ∈ {p3, p4, p5}` | box: `head.box.L.conv0.*`, `head.box.L.conv1.*` (Conv), `head.box.L.out.*` (Conv2d). Class: `head.cls.L.dw0.*`, `head.cls.L.pw0.*`, `head.cls.L.dw1.*`, `head.cls.L.pw1.*` (Conv), `head.cls.L.out.*` (Conv2d) |
| One-to-one branch (`head = "o2o"`, §6.6), per level `L` | the same tensors under `head.o2o.`: `head.o2o.box.L.{conv0,conv1,out}.*`, `head.o2o.cls.L.{dw0,pw0,dw1,pw1,out}.*` |

Examples: `backbone.stem.conv.weight [16, 3, 3, 3]`, `backbone.stage2.block0.cv1.conv.weight [8, 16, 3, 3]` (folo-n),
`backbone.stage4.block0.block1.cv2.bn.running_var [32]` (folo-n, C3k inside C3k2),
`backbone.psa.block0.attn.pe.conv.weight [128, 1, 3, 3]` (folo-n), `head.cls.p5.out.bias [80]`.

Canonical order (initialisation, `named_parameters()` iteration, golden-file tests) is the table order, and within a
block the order its sub-blocks appear in §2: `cv1, cv2, block0, …` for C3k2 and C2PSA; `cv1, cv2, cv3, block0,
block1` for C3k; `attn.qkv, attn.proj, attn.pe, ffn1, ffn2` for PSABlock; for each head level `p3, p4, p5` in turn,
`box.conv0, box.conv1, box.out, cls.dw0, cls.pw0, cls.dw1, cls.pw1, cls.out`, then (with `head = "o2o"`) the same
for `o2o.box.*` / `o2o.cls.*`, level by level; so the first tensors of an `o2o` model are drawn exactly as those of
the `o2m` model with the same seed. Within a Conv: `conv.weight,
bn.weight, bn.bias, bn.running_mean, bn.running_var`. Within a Conv2d: `weight, bias`. Weight files sort tensors by
the safetensors layout rule of FORMAT.md, which is unrelated to this order.

**Class-dependent tensors.** `head.cls.{p3,p4,p5}.out.{weight,bias}` (and `head.o2o.cls.*.out.*`) are the classification output layers referred to
by FORMAT.md's partial-loading rule. When `nc` changes `c_cls`, `head.cls.*.pw0/dw1/pw1/out` change shape too, and
the shape check of partial loading skips them.

**Fused files** (`folo.fused = "true"`): every Conv becomes `<p>.conv.weight` and `<p>.conv.bias` and has no `bn.*`
tensors. Head `Conv2d`s are unchanged.

Implementation: `folo_vision::model` (`FoloModel`, the blocks in `model::blocks`, the head in `model::head`).
`crates/folo-vision/tests/model/v1.rs` checks §4's per-layer parameter counts and output shapes for every scale and the
§10.1 / §10.2 cases; `tests/golden/folo-n-names.txt` is the reviewed `(name, shape)` list of folo-n (`nc = 80`),
regenerated with `FOLO_BLESS=1` when a rename is intended.

## 6. Head

### 6.1 Branches
For each level `L` with input channels `C_L` (P3, P4, P5 outputs of rows 16, 19, 22), with
`c_box = max(16, C_P3 / 4, 4 · reg_max)` and `c_cls = max(C_P3, min(nc, 100))` (both use `C_P3` at every level):
```
box_L = Conv2d(c_box → 4·reg_max, 1×1, bias)( Conv(c_box→c_box, 3, 1)( Conv(C_L→c_box, 3, 1)(x_L) ) )
cls_L = Conv2d(c_cls → nc, 1×1, bias)( Conv(c_cls→c_cls, 1, 1)( DWConv(c_cls, 3)(
          Conv(C_L→c_cls, 1, 1)( DWConv(C_L, 3)(x_L) ) ) ) )
```

#### Compact Nano box head

On `folo-n`, `compact_box = true` replaces only the two interior widths of each box
branch. At every level the first 3×3 convolution produces 24 channels and the second
produces 32. A 1×1 projection still produces 64 logits. This separates the cost of
spatial filtering from the resolution of the output distribution. The classification
branch, 16 bins per edge, anchor grid, loss and decode stay the same. The option
applies to both branches of a dual head. It defaults to false.

For a level with `C` input channels, `A` anchors and intermediate widths `u, v`,
the box branch uses `A (9 C u + 9 u v + 64 v)` multiply-adds. Across P3, P4 and P5,
changing `(64,64)` to `(24,32)` saves 526,848,000 multiply-adds at 640×640.

| FOLO-n, 80 classes, one-to-many | Trainable parameters | Fused parameters | GFLOPs at 640 |
|---|---:|---:|---:|
| Standard | 2,624,064 | 2,616,232 | 6.5414 |
| Compact | 2,366,352 | 2,358,736 | 5.4877 |

These counts cover a dense detector forward. Optional score calibration runs after
the detector. Candidate-first prediction can skip box sites, so the saving in dense
operations does not predict the latency gain at any particular confidence threshold.

Select the head with `folo train --model folo-n --set compact_box=true`. When
fine-tuning compact weights, `folo train --weights` inherits the head unless
overridden. Training with a different width uses partial transfer. The
[warm start](notes/compact-nano.md) fits the replacement branches on the original
detector's features before full training. Inference and export read the
[checkpoint field](FORMAT.md) automatically.

#### Class branch width when fine-tuning

On the V1 `folo-n`, where `C_P3` is 64, `c_cls` follows the class count: 64 for up to 64 classes, then the class count,
and at most 100. The larger V1 models always use `C_P3`, and V2 does not use the class count. So a fine-tune of Nano can
get another class branch than its weights file has. Layers of another shape cannot be loaded and start fresh. From the
80 classes of COCO to a dataset with 10 classes, for example:

| `folo train --weights folo-n` | `c_cls` | Tensors loaded | What starts fresh |
|---|---:|---:|---|
| default | 64 | 366 of 417 | the 6 class outputs, and 45 tensors of `pw0`, `dw1` and `pw1` in the class branch |
| `--set cls_channels=80` | 80 | 411 of 417 | the 6 class outputs |

`cls_channels` sets `c_cls` for V1 models, here to the width of the file. With 10 classes this adds 15,136 fused
parameters (0.65%). The option is stored in the new file, and a fine-tune from that file inherits it. Use it in pretraining
too if the class count will change: 100 or more classes would get a width of 100, and `--set cls_channels=80` makes
every hidden layer fit a model for the 80 classes of COCO.

Measured with the published `folo-n` on 26 RF100-VL datasets, 100 epochs, one run each, best AP on the validation
images: `--set cls_channels=80` made no clear difference, +0.07 AP (95% interval over the datasets -0.36 to +0.45).
During the first half of a 100-epoch run, the model with `cls_channels=80` was ahead on average.

`transfer_match_classes` copies the outputs of classes with the same name. This needs the same width too. A class is a
row of the output weight and of its bias, so where the weight does not fit or is not in the file, the bias stays fresh
as well. The training log reports the loaded tensors, a class branch of another width, and how many class outputs were
copied.

### 6.2 Anchors
Level `l` with stride `s_l ∈ {8, 16, 32}` has a grid `H_l × W_l = (H / s_l) × (W / s_l)`. Anchor points are cell centres
in grid units, `(x + 0.5, y + 0.5)`. Anchors are numbered level-major (P3, then P4, then P5), row-major within a level:
`a = offset_l + y · W_l + x`, `offset_0 = 0`, `offset_{l+1} = offset_l + H_l · W_l`. In pixels an anchor is
`((x + 0.5) · s_l, (y + 0.5) · s_l)`. At 640×640 there are `6400 + 1600 + 400 = 8400` anchors; at 320×320, 2100.
Anchors depend only on the input size and are recomputed whenever it changes.

### 6.3 Raw output layout (training)
- `box_raw: [B, 4·reg_max, A]`: the per-level `box_L` maps flattened (`[B, 64, H_l·W_l]`) and concatenated along the
  anchor axis. Channel `side · 16 + bin`, side order `(left, top, right, bottom)`.
- `cls_raw: [B, nc, A]`: class logits, concatenated the same way.

These two tensors (plus the level shapes) are the model's training output and the loss's input.

### 6.4 Decode (inference)
For anchor `a` at grid point `(a_x, a_y)` with stride `s`:
```
d_side = Σ_{i=0..15} i · softmax(box_raw[side·16 .. side·16+16, a])_i          side ∈ {l, t, r, b}
x1 = (a_x − d_l) · s     y1 = (a_y − d_t) · s     x2 = (a_x + d_r) · s     y2 = (a_y + d_b) · s
score[c] = sigmoid(cls_raw[c, a])
```
The decoded output is `[B, A, 4 + nc]`, anchor-major (`x1, y1, x2, y2, score_0 … score_{nc−1}`) in input-image
pixels. Anchor-major keeps the NMS scan contiguous; a GPU decode kernel writes this layout directly.

**Signed distances for tiny boxes.** A standard DFL side distance is nonnegative, so a box must
cover its anchor. At stride 8, a 3 px object can sit between all the anchors. On FOLO and FOLO2,
`folo train --set dfl_margin=4` lets each edge cross the anchor by up to four input pixels, half the
finest stride. This covers the offset to the nearest anchor along each axis.

The trainer expands each augmented box by `m = dfl_margin` pixels per edge before assignment
and loss, even at the canvas boundary. It leaves the image and validation labels alone.
The logits then encode side distances in the range `[−m, 15s − m]` pixels. After the usual
decode above, inset each axis independently, before NMS or top-k. For endpoints `lo, hi` use

```text
inset = clamp((hi − lo − 0.5) / 2, 0, m)
lo' = lo + inset
hi' = hi − inset
```

This keeps short predictions centred and avoids inverting the corners. Decoded ONNX outputs
already include the correction. For raw heads, read `dfl_margin` from `folo.config` and apply it
once. The margin stays in input pixels at every level and image size. It reduces the maximum
reach of each edge by the same amount. Start with zero for large objects. A compatible transfer
inherits the source margin unless overridden. A resume keeps the checkpoint's geometry.
The optional bias prior below uses the original labels.

### 6.5 Bias priors
After random init (§2.9):
- `head.box.L.out.bias = 2.0` for every element. Any constant gives uniform bins, so the initial distance is 7.5
  strides on every side.
- `head.cls.L.out.bias = ln(5 / nc / (640 / s_L)²)`, which encodes a prior of about 5 objects per 640×640 image spread
  over the level's cells. For `nc = 80`: −11.5366 (P3), −10.1503 (P4), −8.7641 (P5). For `nc = 4`: −8.5409,
  −7.1546, −5.7683. The 640 is a constant, independent of the training image size.

**Small objects at low resolution.** For a new run from scratch on FOLO or FOLO2, try
`--set tiny_box_prior=true` if most objects occupy about one grid cell or less. A uniform
16-bin distribution starts with a 120 px box on the stride-8 grid, even for a 64 px image.
This can make the first matches with a 4 px target very weak.

The trainer estimates the mean area `A` of the training boxes, measured in cells
of the finest grid after letterboxing to `imgsz`. It uses the original labels before
augmentation, assumes square images when dimensions are unavailable, and reads no validation
labels. If `A > 1` or there are no usable boxes, it keeps the uniform box logits.
Otherwise the initial distance in stride units is

```text
μ = sqrt(A / 4 + 1 / 12)
p(k) = q^k / Σ_j q^j,    Σ_k k p(k) = μ
bias[k] = 2 + k ln(q)
```

For square targets of mean area `A`, the half-side contributes `A / 4` to the mean squared edge
distance. An independent center offset uniform over half a cell in either direction adds
`1 / 12`. The geometric distribution maximizes entropy at that mean. The trainer solves
for `q` over the actual bins and uses the same distance in grid units at each level, so
coarser levels start with larger boxes. It initializes both sets of v1 box projections
when using the one-to-one head, or the shared v2 projections, before copying the EMA.
Existing weights, resumed runs, class biases and decoding are unchanged.

### 6.6 One-to-one (NMS-free) branch, `head = "o2o"`
As in YOLOv10 / YOLO26's end-to-end mode. `head = "o2o"` models (`folo train --head o2o`, `TrainConfig.head`) have
both branches and are trained with dual assignment; `head = "o2m"` files (every v1 file) are unchanged.
- A second copy of both branches, `head.o2o.box.L.*` and `head.o2o.cls.L.*`, with the same structure and priors
  (drawn after the o2m branch, §5). Its input features are detached (stop-gradient) during training, so only the
  o2m branch trains the backbone and neck. Opt-in: `TrainConfig.o2o_attached_epochs = N` leaves them attached for
  the first `N` epochs, so the one-to-one loss trains the backbone and neck too (YOLO26's published run carries a
  `detach_epoch = 10` that Ultralytics 8.4.198 does not have; default 0, always detached). Fine-tuning an `o2o` model
  from `o2m` weights copies the o2m head into the o2o branch (as YOLOv10 initialises it).
- Loss: `L = w_m · L_o2m + w_o · L_o2o`. `L_o2o` is §7 with `top_k = 7` and a second filter `top_k2 = 1` after
  conflict resolution: each ground truth keeps only its highest-metric positive (ties: smaller anchor); the anchors
  it drops become background, and its soft target (§7.3 step 5, over that single positive) is about its IoU. The
  run's `loss.tal.alpha`, `beta`, `eps` and `min_box_size` apply to both branches; `loss.tal.topk` and `topk2` are the
  one-to-many branch's. (`TrainConfig.o2o_keeps_tal`, on by default; configs written before the key mean off, the §7.3
  values in this branch, so such a run resumes bit-exactly.)
  Weights after `e` completed epochs: `w_m = max(1 − e / max(E − 1, 1), 0) · (0.8 − 0.1) + 0.1`, `w_o = 1 − w_m`
  (starting at `w_m = 0.8`, ending at 0.1). The reported loss items (§7.4) are the same weighted sums of the two
  branches' items. With `amp` (§8.8) both branches run under autocast and both losses in f32, read from their
  f16 outputs like the o2m loss (`tests/gpu/train_amp.rs` trains a dual head under amp against the f32 run).
- Inference uses o2o only, with no NMS, and computes only that branch: take the `k = min(max_det, A)` anchors with
  the highest max-class score (ties: smaller anchor), then the top `k` (anchor, class) pairs among them (ties: the
  anchor's rank, then the class), then apply `conf` (validation: `conf = 0.001`, §9.3). Single-label prediction
  (`predict`, §9.3's `multi-label: no`) keeps each of the `k` anchors once, with its best class (first maximum),
  then applies `conf`: the same detections, minus the second class of an anchor, exactly as o2m prediction is
  single-label. `iou` is unused. Anchors whose best score is not `> conf` are dropped before ranking, which changes
  nothing (they contribute no pair above `conf`).
  A class filter (`classes`) also acts before the cut, so boxes of other classes never take one of the `max_det` places.
  Single-label prediction then ranks only the anchors whose best class is wanted. Multi-label prediction ranks each
  anchor by its best wanted class and builds pairs of wanted classes only. Per-class confidence thresholds still act
  after the cut.
- The branch is a switch on the model (`FoloModel::set_head_mode`, `folo predict/val --head o2m`), so the same
  `o2o` model can also predict with its o2m branch and NMS (to compare them). An `o2m` model has no o2o branch.
- Export: `.folo` exports keep both branches. ONNX exports the predicting branch only; `--decode` of an o2o model
  writes end-to-end `detections: [B, k, 6]` (`x1, y1, x2, y2, score, class`, the multi-label selection above
  without `conf`), docs/CLI.md.
- Implementation: `folo_vision::model::head` (`Detect::forward_o2o`, `HeadMode`), `assign::TalConfig::o2o` /
  `topk2`, `loss::dual_loss` / `o2m_weight`, `nms::topk_detections`; on a GPU the second filter is a step of the
  device assigner (`tal_targets.wgsl`, `K2`). Tests: `crates/folo-vision/tests/model/o2o.rs`.

## 7. Loss

Inputs: `box_raw`, `cls_raw`, the anchors, and the ground truth of each image `i`: `G_i` boxes, each a class id and
an `xyxy` box in input pixels (converted from the loader's normalised `cx, cy, w, h` by multiplying by the input
width/height). folo-data drops degenerate boxes, so every box has `w, h > 0`. Images may have no boxes.

### 7.1 Predictions used by the assigner and the loss
- `pd_box[a]`: the §6.4 decode in **grid units** (no `· s`), from `box_raw` with gradient.
- For the assigner only: `pd_score = sigmoid(cls_raw)` and `pd_box · s` (pixels), both **detached**.

### 7.2 CIoU
For boxes `b1, b2` in `xyxy`, with `eps = 1e-7`:
```
w1 = x2₁ − x1₁,  h1 = y2₁ − y1₁ + eps,  w2 = x2₂ − x1₂,  h2 = y2₂ − y1₂ + eps
inter = max(min(x2₁, x2₂) − max(x1₁, x1₂), 0) · max(min(y2₁, y2₂) − max(y1₁, y1₂), 0)
union = w1·h1 + w2·h2 − inter + eps;  iou = inter / union
cw = max(x2₁, x2₂) − min(x1₁, x1₂);  ch = max(y2₁, y2₂) − min(y1₁, y1₂);  c2 = cw² + ch² + eps
rho2 = ((x1₂ + x2₂ − x1₁ − x2₁)² + (y1₂ + y2₂ − y1₁ − y2₁)²) / 4
v = (4 / π²) · (atan(w2 / h2) − atan(w1 / h1))²
α = v / (1 − iou + v + eps)                 # treated as a constant: no gradient flows through α
CIoU = iou − (rho2 / c2 + v · α)
```
folo-vision provides exactly this form, including the `eps` placements, as `boxes::ciou_eps`; the assigner uses it.
`boxes::iou(.., IouKind::Ciou)` is a different, eps-free variant (identical boxes give exactly 1) for general use, not
for the assigner or the loss. The loss also needs a differentiable version of `ciou_eps` for `pd_box`.

**R-PIoU (opt-in box loss, `loss.box_loss = rpiou`).** Rational-Focal Edge-Decoupled IoU replaces CIoU's enclosing-box
diagonal (which can inflate predicted boxes before shrinking them) and `atan` aspect term with a purely algebraic
edge-decoupled rational penalty (bounded in `[0, 1)` and $C^\infty$-smooth in the uncapped regime `κ · E² < 1e16`) and
a high-IoU focal slope (both in grid units, `loss::rpiou_loss` on CPU and fused inside `det_box.wgsl` on GPU):
```
E²    = 0.25 · ( ((x1 − x1_gt)² + (x2 − x2_gt)²) / (w_gt² + δ₀²)
               + ((y1 − y1_gt)² + (y2 − y2_gt)²) / (h_gt² + δ₀²) )    (δ₀ = loss.rpiou_delta, default 0.5)
L_rpi = (1 − iou) · (1 + β · iou) + κ · E² / (1 + κ · E²)             (β = 0.5, κ = 2.0)
```
The uncapped rational edge penalty is bounded and smooth everywhere; the full loss inherits IoU's standard piecewise
corners where boxes touch or edges coincide, requires no `atan` host round-trip on the fused GPU path (`det_box.wgsl`,
while the CPU / `reg_max > 32` fallback evaluates R-PIoU in host `f64`), and couples with `loss.nwd_weight`
identically to CIoU.

**S-AEIoU (opt-in box loss, `loss.box_loss = saeiou`).** Scale-Normalized Algebraic Edge IoU (`loss::saeiou_loss` /
`saeiou_from_logits` on CPU in `f64`, fused inside `det_box.wgsl` as `box_loss_kind = 2` on GPU) keeps R-PIoU's
high-IoU focal slope and reuses its hyperparameters (`loss.rpiou_beta = 0.5`, `loss.rpiou_kappa = 2.0`,
`loss.rpiou_delta = 0.5`), while normalizing box areas when `m_dim = max(w1, h1, w2, h2) > 1e6` (`inv_s = 1 / m_dim`,
else `1`) and replacing the coupled `E²` rational term with a shape-weighted per-edge algebraic inverse-sqrt penalty:
```
deficit = max(area1 − inter, 0) + max(area2 − inter, 0) + 1e-7,  u = inter / uni
s_x     = w_gt + δ₀,   s_y = h_gt + δ₀,   w_x = 2·s_x / (s_x + s_y),   w_y = 2·s_y / (s_x + s_y)
q(t)    = (1 + t²)^(-1/2),   r(t) = t · q(t),   φ(t) = r(t)² / (1 + q(t)) = 1 − (1 + t²)^(-1/2)
L_sae   = (deficit / uni) · (1 + β · u)
        + 0.25 · ( w_x · (φ(√κ·(x1−x1_gt)/s_x) + φ(√κ·(x2−x2_gt)/s_x))
                 + w_y · (φ(√κ·(y1−y1_gt)/s_y) + φ(√κ·(y2−y2_gt)/s_y)) )
```
On valid boxes `deficit / uni` equals `1 − u` without catastrophic cancellation near `u → 1`, and `φ(t)` is
$C^\infty$-smooth and bounded in `[0, 1)` with shared edge gradient prefactor `C = √κ / (2 · (s_x + s_y))` and
per-edge derivative `C · r(t_e) · q(t_e)²` (overflow-guarded in `inv_sqrt_1p_sq` for large `|t|`). Because the box
loss uses only algebraic arithmetic and `sqrt`, S-AEIoU eliminates `atan` and `exp` on the fused GPU path (while
sharing R-PIoU's dominant-bin-centered exponent-split DFL Jacobian in GPU backward to prevent cancellation on sharp
distributions) and couples with `loss.nwd_weight` identically to CIoU and R-PIoU.

**Inner-CIoU (`loss.box_loss = inner_ciou`) and Wise-IoU v3 (`loss.box_loss = wiou_v3`, opt-in).**
- *Inner-CIoU* (Zhang et al. 2023; `loss::inner_ciou_loss`, `loss.inner_ratio` in `[0.5, 1.5]`, default `0.7`): keeps
  CIoU's full-box center-distance (`ρ²/c²`) and aspect-ratio (`α·v`) penalties while replacing `1 − IoU` with
  `1 − IoU_inner(ratio)` computed on auxiliary boxes scaled about their centres by `ratio` (at `ratio = 1.0`, reduces
  to `1 − CIoU` on non-inverted boxes).
- *Wise-IoU v3* (Tong et al. 2023; `loss::wiou_v3_loss`, `loss.wiou_alpha > 1` default `1.9`, `loss.wiou_delta > 0`
  default `3.0`, `loss.wiou_momentum ∈ [0, 1]` default `0.01`): computes
  `L_WIoU_v3 = r · exp(clamp(ρ² / (c²* + ε), 0, 10)) · L_IoU` with `L_IoU = 1 − IoU`, outlier degree
  `β = L_IoU* / max(L̄_IoU, 1e-4)`, and non-monotonic focusing gain `r = β / (δ · exp(clamp((β − δ) · ln(α), −80, 80)))`
  where both `c²*` and `r` are detached under `no_grad()`. The trainer updates the running EMA `L̄_IoU` (initialised to
  `1.0`, floored at `1e-4`) on each finite batch that has foreground boxes (leaving `L̄_IoU` unchanged on
  background-only batches) and persists it in checkpoints as `folo.wiou_iou_mean` (and, when `head = "o2o"`, tracks an
  independent running EMA for the one-to-one branch persisted as `folo.wiou_iou_mean_o2o`). Both `inner_ciou` and
  `wiou_v3` run
  through `loss_with_assignment` (device-generic tensor composites, with host assignment and foreground `atan` host
  readbacks for `inner_ciou`).

### 7.3 Task-aligned assigner
Per image, for ground truths `g` and anchors `a` (anchor points in pixels), with `top_k = 10`, `alpha = 0.5`,
`beta = 6.0`, `eps = 1e-9`:
1. **Candidates.** Copy the gt box; if its width or height is below `16` px (the stride of P4), set that side to 16 px
   about the box centre. This enlarged box is used for this step only. `a` is a candidate of `g` iff the anchor point
   is strictly inside it by more than `eps` on all four sides: `ax − x1 > 1e-9`, `ay − y1 > 1e-9`, `x2 − ax > 1e-9`,
   `y2 − ay > 1e-9`.
2. **Metric** (candidates only): `u(g,a) = max(CIoU(gt_g, pd_box_px[a]), 0)` and
   `m(g,a) = pd_score[a, class_g]^0.5 · u(g,a)^6`. Non-candidates have `u = m = 0`.
3. **Top-k.** Each `g` selects the `min(top_k, #candidates)` candidates with the largest `m`, ties broken by smaller
   anchor index. Zero-metric candidates are eligible.
4. **Conflicts.** An anchor selected by several gts is kept only for the one with the largest `u(g,a)` among those
   gts, ties broken by smaller gt index. Now every anchor has at most one gt: `fg[a]`, `gt[a]`.
5. **Soft targets.** For each `g` with final positive set `P_g`: `m_max = max_{a∈P_g} m(g,a)`,
   `u_max = max_{a∈P_g} u(g,a)`. For `a ∈ P_g`: `t[a] = m(g,a) · u_max / (m_max + 1e-9)`. The class target is
   `T[a, c] = t[a]` if `c = class_g`, else 0. Background anchors have `T[a, ·] = 0`.
6. **Box targets.** `tb[a] = gt_g` (original, not enlarged), converted to grid units by dividing by the anchor's
   stride.

An image with no gt has every anchor background. The assigner runs without autograd (`no_grad`).

Implementation: `folo_vision::assign` (`assign`, `TalConfig` with these defaults and `min_box_size = 16`,
`candidate_box`, `dfl_targets`, `dfl_bins`), one image at a time on plain slices, everything in input pixels.
`crates/folo-vision/tests/train/assign_loss.rs` has a hand-checked test for each step above.

**STAL (Small-Target-Aware Label Assignment, opt-in `loss.tal.stal_min_px > 0`, default `0.0`).** Ground-truth objects
with geometric scale `s_g = sqrt(w · h) < stal_min_px` (e.g. `16.0` px) can fall strictly between anchor centres or have
zero CIoU overlap with initial predictions, receiving zero positive gradients under standard TAL. When `stal_min_px > 0`,
such tiny targets (requiring finite positive-area boxes) use a scale-aware NWD similarity
`u(g, a) = max(u_base(g, a), NWD_C(g, pd_a))` (with `C = max(0.8 · stal_min_px, 4.0)`), backfill up to
`k_min = min(topk, topk2.unwrap_or(2).min(2))` (`2` for `o2m`, `1` for `o2o`) nearest anchors by center distance when
fewer than `k_min` anchors lie inside the candidate box, and run a post-conflict rescue pass that fills any deficit up
to `k_min` from unassigned anchors or donors above their minimum match count (widening across all anchors if needed,
breaking ties by nearest anchor, and flooring `t[a] >= 0.1` on rescued anchors). Both CPU (`assign_batch`) and GPU
(`folo_gpu::detect::assign`, via `HAS_STAL`-specialized `tal_topk.wgsl` + `tal_stal_rescue.wgsl`) execute this exact
STAL rule natively on-device so `detection_loss`, `iou_quality_loss`, `go_lsd_loss`, `aux_head`, `o2o`, and
distillation remain 100% on-device with `stal_min_px > 0`.

**Soft-weighted pseudo-label training (opt-in `loss.pseudo_weight_gamma > 0`, default `0.0`, validated in `[0, 10]`).**
When a dataset carries per-box confidence scores (COCO `ann["score"]` or YOLO `soft_scores.jsonl`, `docs/DATA.md`) and
`loss.pseudo_weight_gamma > 0`, each ground-truth box `g` gets supervision weight `w_g = clamp(score_g, 0, 1)^γ`
(`pseudo_gt_weight`; real ground-truth boxes with score `1.0` stay at exact `1.0^γ = 1.0`). Candidate selection, top-k
ranking, and multi-GT conflict resolution stay geometrically identical to unweighted TAL; after step 5 normalises `t[a]`,
each positive anchor's soft target is scaled by its matched GT's weight (`t[a] *= w_{gt[a]}` on both CPU and GPU, and on
both `o2m` and `o2o` branches in dual-head runs). Because `t[a]` drives classification targets, `tss = max(Σ t, 1)`, box
regression, DFL/OT-DFL/CRPS-DFL, `v2_iou_head` quality loss, and `GO-LSD`, every positive supervision term scales cleanly
with `w_g`. When `loss.pseudo_weight_gamma == 0.0` or no box in the batch carries soft weights, both CPU and GPU execute
the unchanged bit-identical unweighted path with zero extra buffer upload or kernel overhead.

With positive `loss.pseudo_weight_gamma`, startup and resume report how many training boxes receive less than
unit weight and warn if none do. This check reads only `Dataset::weights` and box counts, so it cannot see
scores a custom dataset supplies only in `get()`.

**Uncertain pseudo-label ignore regions (opt-in `loss.pseudo_ignore_below > 0`, default `0.0`, validated in `[0, 1)`).**
When a dataset carries per-box confidence scores and `loss.pseudo_ignore_below = τ > 0`, boxes with `score_g < τ`
are removed from active TAL positive assignment and treated as uncertain ignore regions instead of background
negatives. Any non-positive anchor falling inside a widened ignore box (`candidate_box(b, tal.min_box_size)` with
margin `tal.eps`) is excluded from classification loss and gradient (`0` loss, `0` gradient) for that box's class
(or for all classes when two or more distinct ignore classes cover the same anchor); active TAL positives always
take precedence and receive normal supervision. This applies identically across BCE, MAL, VFL, and QFL on both
CPU and GPU (using the existing `DENSE` target buffer with negative sentinel values on GPU),
and combines cleanly with `loss.pseudo_weight_gamma` for boxes with `score_g >= τ` (and with
`augment.copy_paste_min_weight`, which prevents `augment.copy_paste` from pasting uncertain low-confidence donor
crops onto clean images). Startup and resume report how
many training boxes fall below `loss.pseudo_ignore_below` and warn if none do. When `loss.pseudo_ignore_below == 0.0`,
both CPU and GPU execute the unchanged zero-overhead fast path.

On GPU the trainer uploads one range per image and five words per uncertain box. One thread per
anchor initializes the mask before TAL overwrites positive locations, including batches with no
active boxes. This adds no host readback. BCE with MAL, VFL and QFL can all use pipelined backward
with these masks, soft weights, auxiliary supervision and GO-LSD. MAL is exclusive to BCE. The usual
device limits on the box loss, TAL top-k and DFL bin count still apply, and a teacher that produces
host targets still needs the standard step. Multi-scale batches use the actual NCHW height and width
for target conversion. The 16-entry GPU anchor cache holds all 11 grids from 480 to 800 pixels for
`imgsz=640`, `multi_scale=0.25`. Changing canvas size still changes the amount of convolution work.

For new runs with `--set repeat_factor_t=0.01 --set loss.pseudo_ignore_below=0.30`, for example, a box scored
`0.20` still masks classification gradients but contributes to neither the class frequency nor the image's
repeat factor. A score of `0.30` counts even if `loss.pseudo_weight_gamma` later reduces its loss weight.
[Repeat-Factor Sampling](DATA.md) uses the resulting sample count for the training schedule. Resuming an
[older checkpoint](FORMAT.md#scheduler-contract-folosched) keeps its original all-box sampling rule.

### 7.4 Terms
Over the whole batch (all images, all anchors, all classes):
```
tss    = max(Σ_{i,a,c} T, 1)                                     # target score sum, floored at 1
L_cls  = Σ_{i,a,c} BCE(cls_raw, T) / tss                         # BCE(x, t) = max(x, 0) − x·t + ln(1 + exp(−|x|))
L_box  = Σ_{fg} t[a] · (1 − CIoU(pd_box[a], tb[a])) / tss        # grid units
L_dfl  = Σ_{fg} t[a] · DFL(a) / tss
DFL(a) = (1/4) Σ_{side} −( w_l · log_softmax(box_raw[side, ·, a])[j] + w_r · log_softmax(...)[j + 1] )
         target distance δ = clamp(ltrb_side, 0, reg_max − 1 − 0.01) = clamp(…, 0, 14.99)
         ltrb = (a_x − x1, a_y − y1, x2 − a_x, y2 − a_y) of tb[a] in grid units
         j = floor(δ),  w_l = j + 1 − δ,  w_r = 1 − w_l
L      = B · (7.5 · L_box + 0.5 · L_cls + 1.5 · L_dfl)           # B = images in this batch
```
- `t[a]` is a constant (no gradient). Gradients flow into `cls_raw` (BCE) and `box_raw` (CIoU through the DFL
  expectation, and DFL).
- With no foreground in the batch, `L_box = L_dfl = 0` and `L_cls` sums the active classification loss's negative term
  over all logits (`Σ BCE(x, 0)` for plain BCE, or the corresponding negative focal weighting for MAL/VFL/QFL).
- Reported loss items (CLI, API `Step.loss`): `box = 7.5·L_box`, `cls = 0.5·L_cls`, `dfl = 1.5·L_dfl`,
  `total = box + cls + dfl`. These are not multiplied by `B`. Epoch values are running means over the epoch's batches.

Implementation: `folo_vision::loss` (`detection_loss`, `LossConfig` with these weights and `reg_max = 16`).
- `targets_from_normalized` turns the loader's `[batch_idx, class, cx, cy, w, h]` rows into per-image `xyxy` pixel
  boxes (`ImageTargets`).
- `assign_batch` is §7.1 and §7.3: it reads `box_raw` / `cls_raw` once on the host (borrowed on the CPU, downloaded
  from a device: the loss's only full-size device-to-host transfer; CIoU's `atan` also round-trips `N_fg` values and
  the items read back four scalars), decodes boxes to pixels, takes the sigmoid of the score columns of the classes
  present, and runs `assign::assign` per image, images in parallel. The result (`BatchAssignment`) lists the
  foreground anchors in image-then-anchor order with `t[a]`, class and gt box.
- `loss_with_assignment` is §7.4 for that fixed assignment. `Σ BCE(cls_raw, T)` is computed as
  `Σ_bg softplus(x) + Σ_fg (softplus(x) − x · t)` (`T` is zero off the foreground), each foreground term formed
  before summing so confident positives do not cancel against the dense sum. `LossOutput::is_finite` also checks
  the batch-scaled total, which can overflow when the items do not. The foreground box logits are gathered
  once by flat index into `[N_fg, 4, reg_max]`; `pd_box` is the softmax expectation in grid units, `loss::ciou` is
  `boxes::ciou_eps` in tensor ops (α under `no_grad`), and DFL gathers `log_softmax` at bins `j, j + 1` with weights
  `t[a] · w / 4`. On the CPU the BCE sum and the gather are fused custom ops with hand-written backwards; other
  devices use the equivalent tensor-op composite. Large sums are fixed trees of row sums, so results are bitwise
  reproducible.
- If any head output is NaN or infinite, `detection_loss` skips the assigner and returns a non-finite loss
  (`LossOutput::is_finite() == false`, `total` a detached NaN), which the trainer skips (§8.3).
- **On a GPU** (head outputs on a folo-gpu device, `cls_loss ∈ {bce, vfl, qfl}`, `box_loss ∈ {ciou, rpiou, saeiou}`, `topk ∈ 1..=64`,
  `topk2 != Some(0)`, `reg_max ∈ 2..=32`) `detection_loss` runs all of the above as kernels
  (`folo_gpu::detect`, docs/GPU.md) and downloads nothing but the reported items: the decode, §7.3 step by step (each
  gt's candidates scored and ranked in one workgroup, conflicts by atomics, then the soft targets and a dense
  per-anchor target map), the classification loss (`det_bce_fwd.wgsl` / `det_bce_bwd.wgsl`: BCE/MAL, VFL, or QFL over
  every logit, each element formed whole), CIoU / R-PIoU / S-AEIoU + DFL / OT-DFL / CRPS-DFL per positive with the
  backward written out by hand (α constant, min / max ties split as folo-core's autograd does), and a fixed-order
  reduction. `detection_loss_host` keeps the host assigner on any device (on this GPU fallback path, `inner_ciou` reads
  foreground aspect ratios back for `atan`, `rpiou` and `saeiou` read foreground boxes back for host `f64` evaluation,
  `wiou_v3` reads back the foreground mean IoU loss scalar, and `dfl_ot_weight > 0` (`reg_max > 2`) or
  `dfl_crps_weight > 0` with foreground anchors reads gathered foreground logits back for host `f64` evaluation).
  `crates/folo-vision/tests/gpu/` (`loss.rs`, `loss_math.rs`)
  checks the device assignment against the host one (the same positives, gts and labels; `t` to 1e-5) on several
  sizes, class counts and settings, and the items and both gradients against the host loss. The positives are
  listed per gt slot rather than per anchor and the sums run in another (fixed) order, so values agree to float
  rounding, not bit for bit.
- **VFL and QFL (opt-in classification losses, `loss.cls_loss = vfl | qfl`; require `loss.mal_gamma == 0`).**
  - `vfl` (Varifocal Loss, Zhang et al. 2021): positives (`t > 0`) use quality-weighted `t · BCE(x, t)` and negatives
    (`t = 0`) use `α · p^γ · softplus(x)` (`loss.vfl_alpha > 0` default `0.75`, `loss.vfl_gamma >= 0` default `2.0`).
  - `qfl` (Quality Focal Loss, Li et al. 2020): `|t − p|^β · BCE(x, t)` across both positives and negatives
    (`loss.qfl_beta` `0` or `>= 1`, default `2.0`).
  Both run fused on GPU (`det_bce_fwd.wgsl` / `det_bce_bwd.wgsl` when `device_loss_supported` holds) and as fused CPU
  custom ops through `loss_with_assignment` (device-generic tensor composites on other fallback devices).
- **Class weights (opt-in, `cls_weights` or `auto_cls_weights`).** A weight `w[c] >= 0` per class multiplies every term of
  class `c` in `Σ_{i,a,c}` of `L_cls`, for objects and for background, with BCE, MAL, VFL and QFL. `tss`, the assigner and
  the box terms do not change. All detection losses of a step take the weights: the one-to-many and one-to-one
  branches, the auxiliary head and the refiner's intermediate layers. Distillation and denoising (CDN) do not.
  `cls_weights` is used as given, one value per trained class. `auto_cls_weights = p` counts the training boxes `n[c]`
  (without pseudo-boxes below `loss.pseudo_ignore_below`) and uses `n[c]^−p`, scaled to a mean of 1 over the classes that have boxes. Classes without a box get 1. `p = 1` is the
  inverse frequency; on a long-tailed dataset it makes the frequent classes count very little, and a smaller `p` is
  milder. The first log lines name the lowest and the highest weight. On a GPU the kernels `det_bce_fwd_cw` and
  `det_bce_bwd_cw` have the weights as one more buffer; without weights the kernels are the ones from before.
- **OT-DFL (opt-in DFL tail barrier, `loss.dfl_ot_weight > 0`).** Standard DFL applies cross-entropy only to the two
  adjacent target bins `j` and `j + 1`, giving identical gradient to misplaced mass 1 bin away or 10 bins away. When
  `λ_ot = loss.dfl_ot_weight > 0` (recommended `0.25`) and `reg_max > 2`, each foreground side adds an exact $O(R)$
  log-space 1-D optimal-transport cumulative tail barrier over the CDF $F_k = \sum_{i=0}^{k} p_i$:
  ```
  DFL_ot(a) = DFL(a) + λ_ot · (1/4) Σ_{side} [ Σ_{0 <= k < j} (−ln(1 − F_k)) + Σ_{j < k < R − 1} (−ln(F_k)) ]
  ```
  evaluated stably from shifted `(max, sum_exp)` prefix/suffix masses via `softplus(log Z_excl(k) − log Z_ret(k))`
  (`f64` on CPU, exponent-split in `det_box.wgsl` / `det_combine.wgsl` on GPU to preserve tiny excluded tails without
  cancellation), with exact analytical backward verified by finite differences (`reg_max = 16` and `reg_max = 2`) and
  GPU-CPU parity.
- **CRPS-DFL (opt-in DFL loss, `loss.dfl_crps_weight > 0`).** When `λ_crps = loss.dfl_crps_weight > 0` (works for any
  `reg_max >= 2`, default `0.0`), each foreground side adds the closed-form 1-D excess Continuous Ranked Probability
  Score (squared Energy Distance) between `p = softmax(z)` and the two-bin target `(j, w_l, w_r = 1 − w_l)`:
  ```
  F_k = Σ_{i=0..k} p_i  (k ≤ j),     S_k = Σ_{i=k+1..R−1} p_i  (k ≥ j)
  e_k = F_k  (k < j),   −S_k  (k > j),   select(F_j − w_l, w_r − S_j, w_l > 0.5)  (k = j)
  DFL_crps(a) = DFL(a) + λ_crps · (1/4) Σ_{side} Σ_{k=0..R−2} e_k²
  ```
  Computing cumulative masses from both ends (`F_k` left-to-right, `S_k` right-to-left) ensures small tails never
  cancel against `1 − F_k`, runs in exact $O(R)$ time without logs or exponent-split arithmetic (`crps_dfl` in `f64` on
  CPU and fused in `det_box.wgsl` on GPU), and can be used standalone or alongside `dfl_ot_weight`.
- **GO-LSD (Global Optimal Localization Self-Distillation, opt-in `loss.golsd_weight > 0`, `loss.golsd_temp = 2.0`).**
  When `FoloV2Model` runs with `fdr_loops >= 1` in training mode (§11.4), it emits the earlier loop box logits in
  `aux_box_raw`. For each earlier step `L^(k)` and detached final logits `L^(K)` on foreground anchors with assignment
  weights `t[a]`, `go_lsd_loss` (`loss/terms/golsd.rs`) computes the temperature-scaled KL divergence from the sharp
  final distribution `P^(K)_T = softmax(L^(K) / T)` back into `P^(k)_T = softmax(L^(k) / T)`:
  ```
  L_golsd = T² · Σ_{fg} t[a] · (1/4) Σ_{side} KL(sg(P^(K)_T) ‖ P^(k)_T) / max(Σ_{fg} t[a], 1)
  ```
  averaged over all `aux_box_raw` iterations and scaled by `B · golsd_weight` in `Trainer`. No gradient flows into the
  final teacher logits `L^(K)`.
- `crates/folo-vision/tests/train/assign_loss.rs` checks the terms against an `f64` reference, the loss cases of §10.3, a
  finite-difference gradient check of the whole loss, CIoU against `ciou_eps`, and determinism.

## 8. Training recipe

### 8.1 Defaults
| key | default | notes |
|---|---|---|
| `epochs` | 100 | |
| `batch` | 16 | images per forward/backward |
| `imgsz` | 640 | square, multiple of 32, at least 64 for training (so P5 is at least 2×2 and every BN channel sees several values) |
| `nbs` | 64 | nominal batch: gradients accumulate over `accumulate = max(round(nbs / batch), 1)` batches |
| `optimizer` | `auto` | `sgd`, `adamw`, `musgd` or `auto` (§8.2) |
| `lr0` | 0.01 | base LR (ignored by `auto`) |
| `lrf` | 0.01 | final LR = `lr0 · lrf` |
| `momentum` | 0.937 | SGD momentum / AdamW β1 |
| `weight_decay` | 0.0005 | scaled with the batch (§8.2) |
| `warmup_epochs` | 3.0 | |
| `warmup_floor` | 0 | warmup floor in iterations (§8.4); 100 in configs written before the key |
| `warmup_momentum` | 0.8 | |
| `warmup_bias_lr` | 0.1 | 0.1 under `auto` rule 4; 0.0 when an older `auto` rule chooses |
| `cos_lr` | false | legacy cosine switch (honoured when `lr_schedule = linear`; superseded by `lr_schedule`) |
| `lr_schedule` | `linear` | learning-rate schedule (§8.4): `linear`, `cosine`, `wsd` (Warmup–Stable–Decay with `wsd_decay_fraction` default `0.2` and `wsd_tail = cosine\|linear\|sqrt`), `one_cycle` (forces `warmup_iters = 0`), or `cosine_restarts` (`restarts_cycles` default `2`) |
| `multi_scale` | 0.0 | multi-scale training fraction in `0.0..=0.5` (samples square multiples of 32 in `[imgsz·(1−f), imgsz·(1+f)]`, docs/DATA.md) |
| `multi_scale_interval` | 1 | consecutive batches to hold each sampled multi-scale resolution (`>= 1`; e.g. `16` amortises shape switches and teacher plans) |
| `close_mosaic` | 10 | epochs at the end with mosaic off, at most half of the run (§8.6) |
| `augment.scale_min` / `augment.scale_max` | unset | optional large-scale jitter bounds for the affine transform (§8.6) |
| `augment.decay_epochs` | 0 | epochs of linear decay for mixing probabilities and scale jitter before mosaic closes (§8.6) |
| `ema` | true | `false`: no EMA (§8.5) |
| `ema_mode` | `legacy` | EMA decay schedule (§8.5): `legacy` exponential ramp (default) or opt-in `power` (`PC-PEMA`, Prior-Shifted LR-Phase-Coupled Power-Law EMA); missing in older configs reads as `legacy` |
| `ema_run_fraction` | 0.25 | a fine-tune's EMA window as a fraction of its optimizer steps, at most 10,000 (§8.5); `0`: the default window for every run, as in configs written before the key |
| `clip_grad_norm` | 10.0 | max global gradient L2 norm; `0` disables clipping |
| `o2o_keeps_tal` | true | `head = "o2o"`: its one-to-one assigner takes `loss.tal`'s `alpha`, `beta`, `eps`, `min_box_size` (§6.6); `false` in a config without the key (written before it, or a partial JSON decoded straight into `TrainConfig`) |
| `patience` | 100 | early stop after this many epochs without a fitness gain |
| `seed` | 0 | |
| `distill` | none | distillation from a frozen teacher (§8.9); absent: none |
| `loss.mal_gamma` | 0.0 | opt-in Matchability-Aligned Loss (MAL) negative focal exponent `γ ∈ [0, 5]`; `0` keeps standard BCE. When `> 0`, fresh class-head output biases initialize to `-4.59512` (`ln(0.01/0.99)`) and transfer runs linearly ramp `γ` over warmup epochs |
| `loss.nwd_weight` | 0.0 | opt-in scale-adaptive Normalized Wasserstein Distance weight `∈ [0, 1]` blended with CIoU on small boxes (`λ(box) = w · exp(−area / 24²)`); `0` keeps pure CIoU |
| `loss.tal.nwd_weight` | 0.0 | opt-in scale-adaptive NWD weight `∈ [0, 1]` inside the task-aligned assigner metric (CPU and GPU); `0` keeps pure CIoU |
| `loss.tal.eps_free` | false | opt-in epsilon-free TAL target normalization (`t = m · iou_max / m_max` when `m_max > 0`, removing `+ eps` small-target shrinkage) |
| `loss.tal.stal_min_px` | 0.0 | opt-in Small-Target-Aware Label Assignment threshold in pixels (`>= 0`, §7.3; e.g. `16.0` rescues tiny objects with `sqrt(w · h) < stal_min_px` via NWD + nearest-center fallback) |
| `decoupled_wd` | false | opt-in decoupled weight decay for SGD and MuSGD (`p *= 1 − lr · wd` outside Nesterov momentum; AdamW already decouples decay) |
| `cautious_wd` | false | opt-in cautious decoupled weight decay (`u · p > 0` mask) for SGD and MuSGD; refused with AdamW |
| `wd_eff` | none | optional explicit effective weight decay overriding `weight_decay · batch · accumulate / nbs` (applied to the optimizer and recorded in `resolved.weight_decay`) |
| `gauge_norm` | false | opt-in exact function-preserving Floor Conv+BN Gauge Normalization applied on `--weights` transfer load across both unfused bias-free `ConvBnAct` layers and FOLO v2 `WsQARepConv3x3` multi-branch blocks (computes each channel's equivalent folded `3×3` filter norm including `w3x3`/`w1x3`/`w3x1`/`w1x1` and optional `gamma_id`, raises small-norm channels to the `√2` floor capped at `4×`, and rescales BN `running_mean` by `α` and `running_var + ε` by `α²`, leaving BN `γ`/`β` fixed) |
| `bn_freeze_close_mosaic` | false | opt-in eval-mode BatchNorm (frozen running stats) during closed-mosaic annealing epochs (intended for mature Stage-2 runs); automatically skips `ema_bn_recalibrate_batches` on closed-mosaic epochs so EMA running stats stay aligned with the frozen affine transforms |
| `cls_lr_close_scale` | 1.0 | opt-in multiplier applied to MuSGD `.cls` parameter groups' LR during closed-mosaic epochs (`> 0`, e.g. `0.3333` decays `3× → 1×`); refused for non-MuSGD optimizers |
| `musgd.ortho` | `polar4` | Muon orthogonalisation schedule (§8.2): `polar4` (4-step Polar-FOLO minimax Remez + step-0 Schatten-4 spectral rescaling, 12 GEMMs), `polar5` (5-step Polar-FOLO, 15 GEMMs), `polar3_cs9` (3-step Completed-Square degree-9 + step-0 Schatten-8, 6 wide `r×c` GEMMs, total degree 729), or legacy `ns5` (fixed 5-step Newton–Schulz, 15 GEMMs); missing in older configs reads as `ns5` |
| `musgd.geo` | `legacy` | opt-in Conv-GeoMuon geometric conditioning (§8.2): `geo` fixes flattened 2-D conv aspect scaling (`sqrt(max(1, c_out / (c_in·k_h·k_w)))`) and uses exact zero-GEMM per-channel Polar LMO on depthwise convs; `legacy` keeps `sqrt(max(1, d_{-2} / d_{-1}))` |
| `musgd.normuon_beta2` | none | opt-in NorMuon neuron-wise second-moment EMA decay `beta2 ∈ [0, 1)` (with `(beta2 as f32) < 1`, e.g. `0.95`; §8.2); `None` keeps standard Muon orthogonalisation and omits the key on serialization |
| `musgd.cautious` | false | opt-in Cautious update masking (`u · g > 0` element-wise mask with mean-preserving rescale; §8.2) applied to every MuSGD parameter group; `false` omits the key on serialization |
| `loss.box_loss` | `ciou` | box regression geometry loss (§7.2): `ciou` (default), `rpiou` (Rational-Focal Edge-Decoupled IoU; `loss.rpiou_beta = 0.5`, `loss.rpiou_kappa = 2.0`, `loss.rpiou_delta = 0.5`), `saeiou` (Scale-Normalized Algebraic Edge IoU, reusing `rpiou_beta` / `rpiou_kappa` / `rpiou_delta`), `inner_ciou` (`loss.inner_ratio = 0.7`, in `[0.5, 1.5]`), or `wiou_v3` (`loss.wiou_alpha = 1.9`, `loss.wiou_delta = 3.0`, `loss.wiou_momentum = 0.01`) |
| `loss.cls_loss` | `bce` | classification loss family (§7.4): `bce` (default, or MAL when `loss.mal_gamma > 0`), `vfl` (`loss.vfl_alpha = 0.75`, `loss.vfl_gamma = 2.0`), or `qfl` (`loss.qfl_beta = 2.0`, `0` or `>= 1`); `vfl`/`qfl` require `loss.mal_gamma == 0` |
| `loss.dfl_ot_weight` | 0.25 (`for_arch`) / 0.0 (`default`) | weight `λ_ot >= 0` of the 1-D optimal-transport cumulative tail-barrier term added to DFL (§7.4; `0.25` by default in `TrainConfig::for_arch`, `0.0` in legacy deserialization) |
| `loss.dfl_crps_weight` | 0.0 | opt-in weight `λ_crps >= 0` of the closed-form 1-D excess CRPS / squared Energy Distance term added to DFL (§7.4; any `reg_max >= 2`) |
| `loss.golsd_weight` | 0.0 | opt-in weight `>= 0` of Global Optimal Localization Self-Distillation (GO-LSD, §7.4) on `FoloV2Model` `aux_box_raw` when `v2_fdr_loops >= 1` |
| `loss.golsd_temp` | 2.0 | softmax distillation temperature `T > 0` for GO-LSD (§7.4) |
| `loss.pseudo_weight_gamma` | 0.0 | opt-in exponent `γ ∈ [0, 10]` for soft-weighted pseudo-label training (`w_g = score_g^γ` scaling TAL `target_scores` on CPU and GPU, §7.3; `0` disables with zero overhead and is omitted on serialization) |
| `loss.pseudo_ignore_below` | 0.0 | opt-in confidence threshold `τ ∈ [0, 1)` below which soft-scored pseudo-boxes (`score < τ`) mask covered non-positive anchors out of classification loss and gradient instead of acting as positives or background negatives (§7.3; `0` disables with zero overhead and is omitted on serialization) |
| `backbone_lr_scale` | 1.0 | opt-in differential LR multiplier (`> 0`) on `backbone.*` parameters (splits any optimizer group containing `backbone.*` parameters into `<group>.backbone` — leaving head-only `.cls` groups intact — and scales `bias.backbone`'s warmup start; default `1.0` keeps standard groups unchanged) |
| `backbone_layer_decay` | 1.0 | multiplier per stage toward the input, in `(0, 1]`. The default preserves existing groups and is omitted from JSON. |
| `freeze_backbone_epochs` | 0 | opt-in count of initial epochs (`0..freeze_backbone_epochs`) during which `backbone.*` parameters have `requires_grad = false` and backbone BatchNorms stay in eval mode (EMA BatchNorm recalibration also keeps `backbone.*` frozen in eval mode during these epochs) |
| `v2_plus`, `v2_iou_head`, `v2_spd_stem`, `v2_fullpad`, `v2_mhc_neck`, `v2_wide_p5`, `v2_spatial_pe`, `v2_area_attn`, `v2_fdr_cls_ctx`, `v2_fdr_edge_sample` | none | `folo2-*` only: optional `bool` overrides on `FoloV2Config` (§11.1; rejected on `folo-*`; `v2_fdr_edge_sample = true` requires `fdr_loops > 0`) |
| `v2_fdr_loops` | none | `folo2-*` only: optional `usize` (`0..=8`) override for `FoloV2Config.fdr_loops` (§11.1, §11.4; rejected on `folo-*`) |
| `v2_aifi_layers` | none | `folo2-*` only: optional `usize` (`0..=4`) override for `FoloV2Config.aifi_layers` (§11.1; rejected on `folo-*`) |
| `v2_vit_backbone` | none | `folo2-*` only: optional `"dinov2_s"`, `"dinov2_s_reg4"`, `"dinov2_b"`, `"dinov2_b_reg4"`, `"dinov2_l_reg4"`, or `"vit_t"` override for `FoloV2Config.vit_backbone` (§11.7; rejected on `folo-*` and incompatible with `spec < 3` or CNN-backbone-only `v2_wide_p5` / `v2_spatial_pe` / `v2_area_attn` / `v2_aifi_layers`) |
| `v2_sta_rich` | none | `folo2-*` only: optional `bool` override for `FoloV2Config.sta_rich`, the Rich-STA refinement of the ViT detail stream (§11.7; `true` requires a ViT backbone) |
| `v2_convnext_backbone` | none | `folo2-*` only: optional `"convnext_t"`, `"convnext_s"` or `"convnext_b"` override for `FoloV2Config.convnext_backbone` (§11.8; rejected on `folo-*`, incompatible with `spec < 3`, `v2_vit_backbone`, `v2_sta_rich` and the CNN-backbone-only options) |
| `v2_sparse_refine_k` | none | `folo2-*` only: optional `usize` (`0` or `16..=512`, e.g. `300`) override for `FoloV2Config.sparse_refine_k` (§11.1, §11.4; rejected on `folo-*`) |
| `v2_sparse_refine_layers` | none | `folo2-*` only: optional `usize` (`0..=4`, e.g. `2`) override for `FoloV2Config.sparse_refine_layers` (§11.1, §11.4; rejected on `folo-*`) |
| `v2_sparse_refine_iter` | none | `folo2-*` only: optional `bool` override for `FoloV2Config.sparse_refine_iter` enabling iterative per-layer 9-point box re-sampling in `SparseQueryRefiner` (§11.1, §11.4; requires `sparse_refine_k ∈ 16..=512` and `sparse_refine_layers ∈ 2..=4`) |
| `sparse_aux_gain` | 0.0 | `folo2-*` only: training-only intermediate-layer auxiliary deep supervision gain (`0.0..=10.0`, omitted when `0.0`) supervising `SparseQueryRefiner` intermediate layer outputs `x_1..x_{L-1}` through the shared `out_norm` + `delta_*` heads when `sparse_refine_layers >= 2` (§11.4; requires `sparse_refine_k ∈ 16..=512`, zero extra inference params or latency) |
| `sparse_cdn_gain` | 0.0 | `folo2-*` only: training-only Contrastive Denoising Training (CDN) loss gain (`0.0..=10.0`, omitted when `0.0`) supervising paired positive + hard-negative noisy GT queries through `SparseQueryRefiner` with strict block-diagonal isolation (§11.4; requires `sparse_refine_k ∈ 16..=512`, zero extra inference params or latency) |
| `sparse_cdn_groups` | 5 | `folo2-*` only: paired positive + hard-negative CDN groups per image (`1..=10`, omitted when `5`, dynamically capped so total DN queries per image stay `<= 100`; §11.4) |
| `iou_loss_gain` | 1.0 | loss gain for `folo2-*` opt-in `iou_head` quality branch (§11.4) |
| `transfer_load_ema` | false | when starting from `--weights`, load `ema.*` weights (if present) instead of live weights (continuation-safe warm-start) |
| `transfer_match_classes` | false | when starting from `--weights`, partially copy classification output rows whose class names match between the source checkpoint and target dataset (keeping fresh init on unmatched classes) |
| `tiny_box_prior` | false | initialize box distances from the training labels when their mean area is at most one finest-grid cell on a run from scratch (§6.5) |
| `dfl_margin` | 0 or inherited | allow negative side distances by up to 0–4 whole input pixels (§6.4) |
| `transfer_bias_lr_cap` | none | optional upper clamp on `warmup_bias_lr` during `--weights` transfer runs |
| `ema_bn_recalibrate_batches` | 0 | opt-in number of clean (non-mosaic) batches used to recalibrate EMA BatchNorm running stats at the close-mosaic transition and final epoch; automatically skipped on closed-mosaic epochs when `bn_freeze_close_mosaic = true`, and keeps `backbone.*` BatchNorms frozen while `epoch < freeze_backbone_epochs` |
| `save_every_steps` | 0 | opt-in mid-epoch snapshot & progress log cadence in global optimizer steps (`0` disables, omitted from serialized config); when `> 0`, emits a `log` progress line and atomically writes `weights/step.folo` (live + optional `ema.*` weights, `folo.kind = "weights"`, `folo.epoch`, `folo.step`) at multiples of `save_every_steps` before the last batch of an epoch (§8.3) |
| `keep_last_epochs` | 0 | opt-in rolling retention count in `0..=100` (`0` disables, omitted from serialized config); when `> 0`, writes unfused `weights/epoch_NNN.folo` snapshots (`folo.kind = "weights"`, `folo.fused = "false"`, 1-based `folo.epoch`, epoch `folo.metrics`, live + optional `ema.*` weights, excluding `ema.__*` / `optim.*` / `sched.*` / `distill_adapter.*` / `aux_head.*`) off the training thread from the already-downloaded host checkpoint tensors and prunes older `epoch_<digits>.folo` snapshots for SWA model soups (§8.7) |
| `repeat_factor_t` | 0.0 | opt-in class-balanced Repeat-Factor Sampling threshold `t ∈ [0.0, 1.0]` (Gupta et al. 2019; `0` disables with zero overhead and is omitted from serialized config); oversamples images containing rare classes (`r_c = max(1, sqrt(t / f_c))`, `r_i = max_{c ∈ i} r_c`) inside the training `DataLoader` with a constant per-epoch sample count so `batches_per_epoch`, LR schedules, and `--resume` stay exact (docs/DATA.md) |
| `grad_checkpoint` | false | opt-in per-block activation (gradient) checkpointing for `VitStaBackbone` and `ConvNeXtBackbone` during training (§11.7, §11.8; omitted from serialized config when `false`, no-op on CNN / v1 models, never saved in inference `ModelConfig`); saves only block inputs and rematerializes each `VitBlock` or `ConvNeXtBlock` during backward (~60% peak live VRAM reduction at ~+25% step time measured on ViT, reflected in `--batch auto` footprint estimation) |
| `lora_rank` | 0 | rank of the adapters of a LoRA fine-tuning run (§8.10), `0..=1024`; `0` trains the whole model |
| `lora_alpha` | 16.0 | strength of the adapters: their product is scaled by `lora_alpha / lora_rank` |
| `lora_target` | `"backbone_and_neck"` | which layers get adapters: `"backbone_and_neck"`, `"attention_qkv_proj"`, `"all_linear"`, `"all_conv1x1"` or `{"custom_patterns": ["neck", "backbone.*.cv1.conv"]}` |
| `lora_train_bn` | false | also train the BatchNorm layers of the backbone and neck in a LoRA run |
| `lora_save_adapter` | true | write `weights/best.lora.folo` beside `best.folo` in a LoRA run |
| `max_time_secs` | none | stop after this many seconds of training (§8.7) |
| `classes` | none | train on these classes of the dataset only, by name or id (§8.6) |
| `single_cls` | false | train with all (kept) classes as one, `object` (§8.6) |
| `fraction` | 1.0 | share of the training images to use, in `(0, 1]` (§8.6) |
| `rect_train` | false | rectangular training batches (§8.6) |
| `cls_weights` | none | weight of each class in the classification loss, one value `>= 0` per trained class (§7.4) |
| `auto_cls_weights` | 0.0 | weights from the number of training boxes to the power of minus this, in `0..=1` (§7.4); `0` is off |
| `plots` | false | draw the plots of the run into its folder (VISION.md, "Diagnostic plots") |
| `trackers` | all off | records for other tools: `{ "csv": false, "tensorboard": false, "jsonl": false, "webhook": null }` (VISION.md, "Experiment trackers") |
| `start_record` | false | write down which files the run reads and what it starts from, and stop if they change ([FORMAT.md](FORMAT.md#start-record-of-a-run)) |

The `lora_*` keys and those from `max_time_secs` to `start_record` are left out of the serialized config at their defaults.

**Layer-wise learning rates.** For example, `--set backbone_lr_scale=0.5 --set backbone_layer_decay=0.8`
trains the final backbone stage at half the base LR and the stem at `0.5 · 0.8⁴ = 0.2048` times that LR.
For a parameter at depth `d` and final depth `D`, the multiplier is
`backbone_lr_scale · backbone_layer_decay^(D − d)`. It also scales the bias warmup start.

| Depth | FOLO v1 and v2 backbone modules |
|---|---|
| 0 | `stem`, `down2`, `stage2` |
| 1 | `down3`, `stage3` |
| 2 | `down4`, `stage4`, `area_attn` |
| 3 | `down5`, `stage5`, `sppf` |
| 4 | `psa`, `hyper`, `aifi*` |

For ViT parameter names under `backbone.` or `backbone.vit.`, patch and position embeddings and register/class
tokens have depth 0. Top-level `block<N>` (FOLO's `ModuleList` naming) and `blocks.<N>` both have depth
`N + 1`. The final `norm` and `sta_*` have depth `B + 1`, where `B` is one plus the largest top-level
block index across all groups. For 12 blocks the decay exponents are 13 for embeddings and tokens,
12 for `block0`, 1 for `block11` and 0 for the final norm and adapters. Nested CNN names such as
`backbone.psa.block0` retain their stage depth. Unrecognized backbone parameters keep the flat multiplier.

ConvNeXt parameters (`cnx_*`) follow the layer groups of the official ConvNeXt fine-tuning code, where three
consecutive stage-2 blocks share a depth. With `n` stage-2 blocks, so that `D = 4 + n / 3`:

| Depth | `convnext_backbone` modules |
|---|---|
| 0 | `cnx_stem` |
| 1 | `cnx_stage0` |
| 2 | `cnx_down1`, `cnx_stage1` |
| 3 | `cnx_down2` |
| `3 + ⌊j / 3⌋` | `cnx_stage2.block<j>` |
| `3 + n / 3` | `cnx_down3`, `cnx_stage3` |
| `4 + n / 3` | `cnx_norm`, `cnx_p2` to `cnx_p5` |

When `--weights` matches the target detector's family and scale, the trainer inherits the source BatchNorm
epsilon (`bn_eps`), even if the class count changes. This keeps the same denominator `√(running_var + ε)`
when folding transferred layers for evaluation. BatchNorm momentum keeps its training default of `0.03`.

### 8.2 Optimizer and parameter groups
SGD, AdamW and MuSGD first assign three base groups by tensor name. A flat `backbone_lr_scale != 1.0`
splits out `<group>.backbone`. With `backbone_layer_decay < 1.0`, the trainer instead splits out
`<group>.backbone.<D − d>` in increasing exponent order. Each group keeps its decay and depthwise rules.
Head-only groups, including MuSGD's class boost, stay intact. Checkpoints store the group rates in `folo.optim`
and the recipe in `folo.train` so resume can restore the same grouping and schedule.

- `decay`: every conv weight (`*.conv.weight` and the head `Conv2d` `*.out.weight`), weight decay `wd`.
- `bn`: BatchNorm weights (`*.bn.weight`), weight decay 0.
- `bias`: BatchNorm biases (`*.bn.bias`) and head `Conv2d` biases (`*.out.bias`), weight decay 0.

Effective weight decay: `wd = weight_decay · batch · accumulate / nbs`.

`auto` (rule 7):
- For FOLO v2 ViT+STA and ConvNeXt runs (`v2_vit_backbone` or `v2_convnext_backbone`, set directly or inherited from
  `--weights`): **AdamW** with `lr0 = 5e-4`
  (`folo_nn::optim::AUTO_VIT_LR0`), `β1 = 0.9` (`AUTO_VIT_MOMENTUM`), `warmup_bias_lr = 0.0` (`AUTO_VIT_WARMUP_BIAS_LR`),
  `weight_decay = 0.05` (`AUTO_VIT_WEIGHT_DECAY`, clearing SGD `decoupled_wd`/`cautious_wd` flags automatically), and
  default differential backbone LR `backbone_lr_scale = 0.5` (`AUTO_VIT_BACKBONE_LR_SCALE`) with layer-wise decay
  `backbone_layer_decay = 0.85` (`AUTO_VIT_BACKBONE_LAYER_DECAY`) whenever both are left at `1.0` (explicit overrides on
  `weight_decay`, `wd_eff`, `backbone_lr_scale`, or `backbone_layer_decay` are respected).
- For all runs with the native CNN backbone: identical to rule 6 — MuSGD (below) with `lr0 = 0.012`
  (`folo_nn::optim::AUTO_V2_SCRATCH_LR0`) for FOLO v2 (`folo2-*`) runs trained from scratch and `lr0 = 0.01` for all
  other runs (v1 `folo-*` runs and any transfer fine-tune), with `momentum = 0.937` and `warmup_bias_lr = 0.1` for every
  run, short or long; from scratch with the step weights `muon = sgd = 0.5` (`folo_nn::optim::AUTO_MUSGD_SCRATCH_WEIGHTS`,
  the defaults of Ultralytics' `MuSGD` class), from pretrained weights with `musgd.muon` / `musgd.sgd` (default 0.2 / 1.0,
  the reference trainer's). Whether a run starts from weights is `TrainConfig.transfer`, which the trainer sets from
  `--weights` and stores with the run, so a resume resolves the same. An explicit `sgd`/`adamw`/`musgd` uses `lr0`,
  `momentum`, `warmup_bias_lr` and `musgd.*` as given. If a new detector run names `musgd`
  and keeps 0.2 / 1.0 where `auto` would take MuSGD with 0.5 / 0.5, its log says at the start that 0.5 / 0.5 did better
  in short tests. A resumed run does not repeat it. Rule 6 is rule 7 without the ViT and ConvNeXt AdamW branch; rule 5 is rule 6
  with `lr0 = 0.01` for every run; rule 4 is rule 5 with `musgd.*` for every run.

Why the step weights (docs/notes/hill/r2-learn.md): from scratch 0.5 / 0.5 trains folo-n on the COCO proxy to AP 0.1234
against 0.1135 with 0.2 / 1.0 (three seeds each, every seed above every other; Ultralytics 8.4.198's own MuSGD on
the same images, one run in round 1: 0.1133), and the shapes gate to mAP50-95 0.934 against 0.926 (one seed); fine-tuning
`folo-n-coco-v2` on BCCD it does worse (test AP 0.616 against 0.625, three seeds), so fine-tunes keep 0.2 / 1.0.

Why (docs/notes/hill/r2-learn.md; three seeds per side unless marked "one seed"): the reference trainer (Ultralytics
8.4.198, and FOLO's rule 3) zeroes the bias warmup LR whenever `auto` chooses, which suits AdamW at `lr0 ≈ 0.001` but
costs MuSGD about 10% on the COCO proxy (MuSGD at momentum 0.9: AP 0.1021 with `warmup_bias_lr = 0`, 0.1118 with
0.1); and below 10,000 iterations it picks AdamW, which MuSGD beats in every short case measured: the COCO proxy
(6,260 iterations from scratch, AP 0.0747 for AdamW, one seed, from docs/notes/hill/learn.md, against 0.112), the shapes
gate (§10.6, mAP50-95 0.892 against 0.926, one seed) and fine-tuning `folo-n-coco-v2` on BCCD (test AP 0.607
against 0.625). On the other fine-tuning sets of docs/BENCHMARKS.md it is level: medical-pills 0.807 against
0.804, signature 0.9885 against 0.9892 (a saturated set); brain-tumor: see docs/notes/hill/r2-learn.md.

Rule 3: `iterations = ceil(N_train / max(batch, nbs)) · epochs`. If `iterations > 10000`: MuSGD with `lr0 = 0.01`,
`momentum = 0.9`, as the reference trainer picks since Ultralytics 8.4. Otherwise: AdamW with
`lr0 = max(round(0.002 · 5 / (4 + nc), 6), 0.001)` and `β1 = 0.9` (e.g. 0.00125 for `nc = 4`, 0.001 from `nc = 6`
on, so 0.001 for `nc = 80`). In both cases `warmup_bias_lr = 0.0`.

`TrainConfig.auto_rule` (current: 7) versions this rule: rule 7 adds automatic AdamW + LLRD resolution when
`v2_vit_backbone` or `v2_convnext_backbone` is active; rule 6 is rule 5 with `lr0 = 0.012` (`AUTO_V2_SCRATCH_LR0`)
for FOLO v2 (`folo2-*`) runs trained from scratch (`transfer = false`, see §11.5; v1 `folo-*` runs and `folo2-*`
transfer runs keep `lr0 = 0.01`); rules 5, 4 and 3 are the above; rule 2 picks SGD (`lr0 = 0.01`,
`momentum = 0.9`) instead of MuSGD for long runs; rule 1 is rule 2 without the AdamW floor. On the COCO proxy of
docs/notes/hill/learn.md (20 epochs, SGD regime forced) MuSGD reaches 1.38x the AP of SGD (0.1143 vs 0.0830), as the
reference's own MuSGD does. That was measured with `--optimizer musgd` at momentum 0.937 and warmup_bias_lr 0.1;
rule 3 ships momentum 0.9 and warmup_bias_lr 0 (the proxy's 6,260 iterations and the shapes gate resolve AdamW). The
shipped rule-3 recipe has run once at full scale: folo-s on COCO (examples/coco, folo-s; 56 epochs, 103,544
optimizer steps, AMP) resolved `auto` to MuSGD at lr0 0.01, momentum 0.9, warmup_bias_lr 0, trained without a
non-finite batch and reached val2017 AP 0.416. That shows the recipe works at scale; with no SGD twin at that scale
it does not measure MuSGD's gain over SGD on full COCO. The 0.001 floor is FOLO's (rule 2 on). The reference trainer's fit alone (rule 1)
gives 80 classes 0.000119, and a from-scratch run on a 20k-image COCO subset (20 epochs, 6,260 iterations) then
reaches about a fifth of the AP of SGD on the same budget, in Ultralytics as in FOLO (docs/notes/hill/learn.md). Rule 2
changes nothing below 6 classes. Settings saved before the key existed (a checkpoint's `folo.train`, a run's
`config.json`) mean rule 1, so a run resumes with the rule it started with; `--set auto_rule=1` (or `2` to `5`;
CLI) selects an older rule for a new run.

**SGD** (PyTorch semantics, Nesterov, no dampening), per parameter `p` with gradient `g`:
```
g = g + wd · p                     (decay group only)
buf = g  on the first step,  else  buf = μ · buf + g
p = p − lr · (g + μ · buf)
```
**AdamW** (decoupled decay), `β2 = 0.999`, `eps = 1e-8`, step counter `t` starting at 1:
```
p = p · (1 − lr · wd)              (decay group only)
m = β1·m + (1 − β1)·g;   v = β2·v + (1 − β2)·g²
p = p − lr · (m / (1 − β1^t)) / (sqrt(v / (1 − β2^t)) + eps)
```
**MuSGD** (`optimizer = musgd`; Ultralytics 8.4's `MuSGD` with its trainer's groups, `folo_nn::optim::MuSgd`). Six
groups: the three above, each split into the head's class branches (`head.cls.*`, `head.o2o.cls.*`: groups
`decay.cls`, `bn.cls`, `bias.cls`) at `3 · lr0` and the rest at `lr0`; the schedule (§8.4) treats `bias.cls` as a
bias group. Every group takes the SGD update above (Nesterov, `momentum_buffer`). Before it, every parameter of
rank 2 or 4 in a `decay` group (every conv weight) also takes a Muon step with the group's current `lr` and `μ`:
```
m = μ · m + (1 − μ) · g                      (muon_buffer, starts at zero)
u = μ · m + (1 − μ) · g                      (Nesterov)
X = u as [d0, d1·d2·d3] / (‖u‖_F + 1e-7), transposed if it has more rows than columns
k = 0 .. S-1:  A = X·Xᵀ;  X = a_k·X + (b_k·A + c_k·A·A)·X      (then transposed back)
p = p − 0.2 · lr · sqrt(max(1, d₋₂ / d₋₁)) · X        (the factor is 1 for square kernels)
```
By default (`musgd.ortho = polar4`, **Polar-FOLO**), `S = 4` (12 GEMMs, 20% fewer than legacy 5-step Newton–Schulz)
using per-step minimax Remez odd-quintic coefficients `(a_k, b_k, c_k)` derived with a `1.005` f32 safety cushion
(`folo_nn::optim::POLAR4_COEFFS`), paired with zero-extra-GEMM step-0 Schatten-4 spectral rescaling: after `A₀ = X₀·X₀ᵀ`,
`α = ‖A₀‖_F^(1/2) + 1e-7 / (‖u‖_F + 1e-7)` satisfies `σ₁(X₀ / α) < 1` while compressing high-rank spectra up to `r^(1/4)`,
and `1 / α` is folded directly into step 0's `(a₀, b₀, c₀)` (`a₀/α`, `b₀/α²`, `c₀/α⁴`, plus `1/α` on `Bm·X₀`) with no
extra GEMM. `musgd.ortho = polar5` runs the 5-step Polar-FOLO schedule (`POLAR5_COEFFS`, 15 GEMMs) for tighter
high-condition-number orthogonalisation; `musgd.ortho = ns5` keeps the legacy fixed 5-step Newton–Schulz coefficients
`(3.4445, -4.7750, 2.0315)` (configs and checkpoints written before `musgd.ortho` default to `ns5` so they resume
with legacy 5-step Newton–Schulz — bit-exact on CPU within one FOLO version, up to `f32` rounding across versions; see
FORMAT.md). In 3-seed equal-budget AMP training A/Bs on `folo-n`, `polar4` beats `ns5` on synthetic shapes from
scratch (best mAP50-95 `0.9416` vs `0.9376`, `+0.0040`; final `0.9416` vs `0.9375`, `+0.0041`) and improves final
mAP50-95 on BCCD fine-tuning (`0.6254` vs `0.6216`, `+0.0038`, matching best `0.6312` vs `0.6313`) with zero non-finite
batches and 20% fewer orthogonalisation GEMMs.

**Polar3-CS9 + Step-0 Schatten-8 (`musgd.ortho = polar3_cs9`, opt-in).** Replaces the 4-step odd-quintic schedule with
a 3-step Completed-Square Paterson–Stockmeyer degree-9 odd polynomial (`folo_nn::optim::POLAR3_CS9_COEFFS`,
`l₀ = 4e-3`, `1.005` f32 safety cushion, total polynomial degree `9³ = 729 > 625 = 5⁴`). Each step takes
`(γ, δ, η, ξ, c₄)` and computes `A = X·Xᵀ`, `S = δ·I + γ·A + A²`, `q₄(A) = ξ·I + η·A + c₄·S²`, `X' = q₄(A)·X`,
cutting the wider `r × c` GEMMs from 8 (`polar4`) to 6 while keeping 12 total GEMMs. On step 0, after `A₀ = X₀·X₀ᵀ`
and `A₂ = A₀²`, zero-extra-GEMM Schatten-8 spectral rescaling computes `α₈ = ‖A₂‖_F^(1/4) + eps / (‖u‖_F + eps)`
(`muon_s8` on GPU) and folds `inv_a = 1 / α₈` directly into `S₀ = δ₀·I + (γ₀·inv_a²)·A₀ + inv_a⁴·A₂`,
`B₀ = (η₀·inv_a²)·A₀ + c₄₀·S₀²`, and `X₁ = (ξ₀·inv_a)·X₀ + inv_a·(B₀·X₀)`. Serialized as `"muon_ortho": "polar3_cs9"`
in `folo.optim`.

**Conv-GeoMuon (`musgd.geo = geo`, default in `TrainConfig::for_arch`, §11.5).** Legacy `muon_scale` reads the last two dimensions `d₋₂ / d₋₁` of a 4-D
conv weight `[c_out, c_in, k_h, k_w]`, which evaluates to `k_h / k_w = 1` for every square kernel — even on tall `1×1`
expansions (`[256, 32, 1, 1]`) whose flattened matrix is `[256, 32]` — and passes depthwise convs (`[c, 1, k, k]`,
block-diagonal across channels) through dense matrix orthogonalisation that couples independent channels. Setting
`musgd.geo = geo` (`MuonGeoMode::Geo`, stored as `"muon_geo": "geo"` in `folo.optim` with zero extra state tensors)
fixes both: (1) every dense conv uses the true 2-D flattened aspect factor `sqrt(max(1, c_out / (c_in · k_h · k_w)))`
(`muon_scale_geo`), and (2) depthwise convs (`groups > 1 && groups == in_channels == out_channels`) run an exact
zero-GEMM per-channel Polar LMO `u_c / (‖u_c‖_2 + ε)` (`muon_dw_lmo` on GPU, `2^-80` overflow-safe), skipping matrix
orthogonalisation GEMMs completely. In 3-seed BCCD fine-tuning (`folo-n-coco-v5`, 100 ep, AMP), `musgd.geo = geo`
improves mean test best AP by `+0.0080` (`0.6344` vs `0.6264`, 3/3 seeds) while running 14% faster (`65.9 s` vs
`76.3 s`), and combines with `loss.box_loss = rpiou` for `+0.0129` mean test best AP (`0.6393`, 3/3 seeds) and
`+0.0078` mean test last AP (`0.6336`, 3/3 seeds, `70.5 s`).

**NorMuon (`musgd.normuon_beta2`, opt-in).** Setting `musgd.normuon_beta2` to a finite `beta2 ∈ [0, 1)` (with
`(beta2 as f32) < 1`, e.g. `0.95`; Li et al. 2025, arXiv:2510.05491) enables neuron-wise second-moment normalisation
after Muon orthogonalisation. Each 2-D/4-D Muon parameter tracks a compact per-row F32 EMA `v[c_out]` of row mean
squared orthogonalised update values, normalises each row by `1 / sqrt(v[i] + 1e-10)`, and rescales the matrix back to
`‖O‖_F` to preserve Muon's spectral trust region. State buffers are stored as `optim.<name>.normuon_v` and
`folo.optim.muon_norm` in checkpoints (FORMAT.md) for bit-exact resume; leaving `musgd.normuon_beta2 = None` omits both
keys and keeps existing checkpoints byte-identical.

**Cautious MuSGD (`musgd.cautious`, opt-in).** Setting `musgd.cautious = true` (Liang et al. 2024) enables
sign-aligned update masking (`m = 1[u · g > 0]`, scaled by `N / max(sum(m), 1)`) on every MuSGD parameter group (both
the orthogonalised Muon update and the companion SGD update). Saved per group as `"cautious": true` in `folo.optim`;
leaving `musgd.cautious = false` omits the key; `AdamW`/`Sgd` runs ignore `musgd.cautious` regardless.

*Empirical 3-seed tradeoff:* across 3-seed evaluations, `polar4 + geo + rpiou` remains the highest peak AP recipe on
Shapes (`0.9534`), BCCD `test_best` (`0.6369`), and Brain-Tumor (`0.4266`). The opt-in additions (`polar3_cs9`,
`saeiou`, `dfl_crps_weight`, `ema_mode = power`) trade peak AP on small validation splits (`Brain-Tumor` `0.4014` vs
`0.4190` `T0_main` / `0.4266` `T1_strong`) in exchange for faster optimization/loss kernels, faster early from-scratch
convergence (`PC-PEMA`, §8.5), and higher `BCCD test_last` (`0.6319` vs `0.6291` / `0.6265`). All existing `.folo`
checkpoint and config defaults remain unchanged (`musgd.ortho = "polar4"`, `musgd.geo = "legacy"`,
`loss.box_loss = "ciou"`, `loss.dfl_crps_weight = 0.0`, `ema_mode = "legacy"`).

Then the SGD step reads the updated `p` (weight decay included), as the reference's in-place updates do. The two
weights, class-branch factor and schedule are `TrainConfig.musgd` (`muon = 0.2`, `sgd = 1.0`: the SGD half of a Muon
parameter runs at `sgd · lr`; `cls_lr = 3.0`; `ortho = polar4`), with `auto` rule 5 using 0.5 / 0.5 for a run from
scratch (above); non-default step weights and non-`ns5` orthogonalisation schedules are saved in the
checkpoint's `folo.optim` (FORMAT.md), so a resume continues with them; YOLO26's published COCO run used 0.528 /
0.674 / 2.737 (the `muon_w`, `sgd_w`, `cls_w` of `yolo26n.pt`'s `train_args`), which fine-tuned BCCD worse here
(docs/notes/hill/r2-learn.md). Same
`lr0` / `momentum` / `warmup_bias_lr` handling as `sgd`. FOLO runs the orthogonalisation in `f32` (the
reference: `bfloat16`); on the CPU each matrix is orthogonalised at its own size, the largest first. (Earlier
versions padded CPU matrices with zero rows, which summed the products in another order, so a CPU MuSGD run resumed
from one of them continues within `f32` rounding, not bit for bit.) On a GPU the momentum and both parameter updates are
folo-gpu's multi-tensor optimizer kernels, and the rest of the Muon step fuses `decay` and `decay.cls` under
Polar-FOLO (when they share `(μ, nesterov)` and folded scales stay finite; legacy `ns5` keeps per-group calls for
per-group rounding and aliasing semantics) into one call for all
matrices (`Tensor::muon_step_many_`, `kernels::muon`: the Nesterov mix, `2^-80` overflow-safe normalisation under Polar-FOLO / Polar3-CS9 and unscaled normalisation for legacy `ns5`, optional `muon_s4` or `muon_s8`, each
polynomial step as grouped symmetric/rectangular `vec4` GEMMs over every matrix at once, and `p −= lr · scale · O`);
only the summation order of the products and of the norm differs from the tensor ops. Tests: `crates/folo-nn/tests/optim/`
(two steps against an `f64` reference for `Polar4`, `Ns5`, `Polar5`, and `Polar3Cs9`, orthogonality and `f64` checks), `tests/gpu/`
(GPU against CPU; the fused kernels against the tensor ops on wide, tall, multi-tile, `r > 256` and single-row
matrices, zero, near-zero, huge-norm and empty ones), `tests/folo_io/` (bit-exact CPU resume across all schedules).

### 8.3 Batches, accumulation and the step loop
**Batches.** At the start of epoch `e` (0-based), the training indices `0 .. N_train` are shuffled with a permutation
drawn from an RNG seeded by `(seed, e)`, so resuming at an epoch boundary reproduces the order. Batches are
consecutive chunks of `batch` indices; the last one may be smaller and is kept (its `B` is its actual size).
`nb = ceil(N_train / batch)`. Augmentation randomness for a sample comes from an RNG seeded by
`(seed, e, sample index)`, so results do not depend on the number of loader threads.

**Accumulation.** `accumulate` is fixed for the whole run. An accumulation window is `accumulate` consecutive
batches of one epoch; the epoch's last window may be shorter. Gradients never cross an epoch boundary, so the
checkpoints FORMAT.md writes at epoch boundaries hold the complete training state. A short window steps with the
gradients it has (no rescaling). Optimizer steps per epoch: `spe = ceil(nb / accumulate)`.

```
t = 0                                       # completed optimizer iterations (= sched.__step)
for e in 0 .. epochs:
  for k, batch in enumerate(batches(e)):
    loss = L(batch)                         # §7.4
    if loss is finite: backward, adding into the gradient buffers
    else: reject batch, emit a warning      # the batch still occupies its slot in the window
    if (k + 1) % accumulate == 0 or k == nb − 1:          # end of a window
      if the window had at least one finite batch:
        set every group's lr and momentum for iteration t (§8.4)
        if clip_grad_norm > 0:
          n = sqrt(Σ over all parameters of Σ g²)          # one global norm
          if n > clip_grad_norm: scale every gradient by clip_grad_norm / (n + 1e-6)
        optimizer step; EMA update (§8.5); t += 1         # optim.__step = sched.__step = t
      zero gradients
```
`t` advances only with an optimizer step, as FORMAT.md requires. Only gradients from accepted finite batches enter
the accumulator; on a GPU the standard path may speculatively encode backward while deferred loss and BatchNorm
finiteness probes are in flight, discarding those gradients and restoring BatchNorm statistics if the batch is
rejected. A window made only of non-finite batches is skipped without a step, so the run can end with `t < T`
(the remaining iterations are not made up). Backward consumes the batch's graph (`Tensor::backward_consuming`,
docs/CORE.md): the head outputs are dropped first and each activation is freed as soon as its gradient exists, so later
gradients reuse its memory. The gradients are the same bits as with a graph kept to the end.

**Non-finite batches.** The train-mode forward updates BN running statistics before the loss is known, so at epoch
entry the trainer validates any frozen eval-mode BN buffers (`RunningStats::all_finite_eval`) and allocates one
reusable `RunningStats` snapshot of active train-mode BN buffers (`RunningStats::capture_training`, refreshed in place
with `recapture()` only when marked dirty after a finite batch — reusing the existing snapshot after a rollback — and
checked via `all_finite_live()`, well under 100k floats even for folo-x).
If the loss is not finite, or any active running statistic became non-finite, it restores the snapshot, so the next EMA
update never sees poisoned buffers. Ten consecutive non-finite batches, or an epoch without a single finite batch,
abort the run with an error (`status: failed`).

**Epoch boundaries.** The loader of epoch `e + 1` starts as soon as epoch `e` has taken its last batch, so it works
while validation and the checkpoints run and the next epoch's first step does not wait for it (not after the last
epoch or once a stop is requested; if it cannot start, a warning is logged and the epoch starts its loader itself).
Its batches are the same whenever it starts (everything is seeded by the epoch and the sample position). When the
run ends (finished, stopped, stopped early or failed) a loader started for an epoch that will not train is dropped,
joining its workers and the feeder. The epoch's checkpoint is snapshotted on the training thread (every tensor
downloaded to the host) and its files (`weights/last.folo`, `best.folo` when it improved, the samples) are written by a
writer thread, each to a temporary name, synced and renamed, while the next epoch trains. That thread also computes
the checkpoint's two [checksums](FORMAT.md#checksum-of-a-checkpoint), and a resume compares the one of the whole file.
The `epoch` event and every event after it wait until the files are on disk (docs/API.md), and the next epoch's end, a
stop, a failure and the end of the run wait for the write (one at a time; a wait at the next epoch's end counts in
that epoch's `duration_s`). A write that fails fails the run without that epoch's event. A trainer dropped with a
write in flight (a panic) waits for it without delivering any event.

**On a GPU** (`--device gpu:0`, or `auto` with an adapter) the same loop runs with everything on the device: the model,
the EMA, the optimizer state and the accumulation buffers live there; the loader delivers `u8` pixels and a feeder
thread stages the next batch in a mapped buffer while the current step runs, so a step starts with one buffer copy and
a `u8 → f32 / 255` conversion on the device (the same thread stages the VFM feature targets of the scales the epoch
distills, §8.9, one batch ahead; one that would take a batch above 128 MiB of staging, without the 256 unused bytes of
a buffer up to 16 MiB, uploads with the step instead);
the loss is folo-gpu's (§7.4); global-norm clipping computes the norm
and the factor on the device. A step waits for the GPU twice, both after the loss: the reported items and the
finiteness check of the running statistics (one readback for all of them). Validation uploads `u8` batches too and
runs the predictor's forward + decode on the device (NMS on the host); with the one-to-many head, multi-label NMS (the default) and a positive normal `conf` (zero or a subnormal threshold uses the full decode, since a GPU may flush subnormal scores to zero) a device kernel (`folo_gpu::detect::multi_label_candidates`) also picks out the `(anchor, class, score)` pairs above `conf`, so a batch downloads those pairs and the boxes instead of every anchor's scores (an image with more pairs than the buffer holds downloads its whole decode; the buffer makes room for a quarter more than the most pairs an image had so far, and is never larger than half the decode: a batch whose pairs would not fit in that, e.g. many classes at a low `conf`, downloads its whole decode instead), with exactly the detections of the full decode; the download, NMS and scoring of a batch run on a second thread while the next batches' forward passes run, with the same result as one after the other. The numbers are the same as on the CPU up to
float rounding (sums in other orders), so a run is reproducible on one device (a GPU resume is bit-exact) but not
bit-identical across devices. If the GPU is lost mid-run (a driver reset / TDR), the run fails with `status: failed`
and a message naming the lost device and the `--resume` command (the run's log line keeps it whole, cutting only the
driver's report; a status message too short for it says the command is in the log): checkpoints are written only at epoch boundaries, so
`weights/last.folo` still holds the last finished epoch.

**Mid-epoch step snapshots (`save_every_steps`, default `0`).** When `save_every_steps > 0`, after any non-final batch of an epoch (`k + 1 < nb`) that executes an optimizer step whose global counter `t = sched.step()` is a positive multiple of `save_every_steps`, the trainer atomically writes `<run_dir>/weights/step.folo` (on the leader when `run_dir` is set) and emits an info-level `log` event reporting epoch, batch `(k + 1)/nb`, optimizer step `t`, running mean `(box, cls, dfl)` loss so far in the epoch, current `lr`, and throughput (`img/s`). `weights/step.folo` is a standard unfused `.folo` weights file (`folo.kind = "weights"`, carrying live model weights, optional `ema.*` weights, `folo.classes`, `folo.config`, 1-based `folo.epoch`, and `folo.step`), so it works directly with `folo val`, `folo predict`, and `--weights weights/step.folo --set transfer_load_ema=true`, while leaving `weights/last.folo`, `--resume` epoch-boundary semantics, RNG, EMA, and optimizer state completely untouched (bit-identical to `save_every_steps = 0`).

**Progress reporting (API `Run` / `Step`).** `Run.step` and `Step.step` count training **batches** completed in the
run (`e · nb + k + 1`), and `Run.steps_per_epoch = nb`. The optimizer iteration `t` is internal (checkpoints only).
`Step.lr` is the current LR of the `decay` group. `Step.loss` holds the batch's reported items (§7.4), and
`Epoch.train_loss` their mean over the epoch's finite batches. A non-finite batch emits no `step` event, only a
`log` warning (`level: warn`). The counters still advance, so every emitted number is finite JSON.

### 8.4 LR schedule and warmup
The schedule is a function of the iteration `t` (optimizer steps, FORMAT.md's `unit: "iteration"`), with
`T = epochs · spe` iterations in total and normalised progress `x = min(t / max(T − 1, 1), 1)`:
```
warmup_iters W = 0                                                     if warmup_epochs <= 0 (or type == one_cycle)
               = min(max(round(warmup_epochs · spe), F), max(epochs − 1, 0) · spe)     otherwise
             F = min(warmup_floor, floor(0.3 · T))                     the warmup floor (`warmup_floor`, default 0)
lf(t) = (1 − x) · (1 − lrf) + lrf                                      linear (default)
lf(t) = lrf + (1 − lrf) · (1 + cos(π · x)) / 2                         cosine (`cos_lr`)
lf(t) = 1.0                                                            wsd, for t_c <= decay_start
      = keep(u) + (1 − keep(u)) · lrf                                  wsd, u = clamp((t_c − decay_start) / (last − decay_start), 0, 1)
        decay_start = max(W, last · (1 − df)), df ∈ (0, 1] (default 0.2), last = T − 1, t_c = min(t, last)
        keep(u) = 1 − u (linear, default) | (1 + cos(π · u)) / 2 (cosine) | 1 − sqrt(u) (sqrt)
lf(t) = 1.0                                                            cosine_restarts (SGDR), for t_c < W
      = lrf + (1 − lrf) · (1 + cos(π · u)) / 2                         cosine_restarts, u = rem / max(len − 1, 1) within cycle
        cycle 0 has length T_0 (`restart_period`, default ceil(max(T − W, 1) / 3)), cycle k has length T_0 · T_mult^k (`restart_mult`, default 1)
lf(t) = lrf + (1 − lrf) · (1 − x)^p                                    polynomial (`poly_power` p > 0, default 1.0)
lf(t) = rise(x / pct) + (1 − rise(x / pct)) / div                      one_cycle, x <= pct (pct = `one_cycle_pct_start` ∈ (0, 1), default 0.3;
      = cos_decay((x − pct) / (1 − pct)) · (1 − lrf) + lrf             one_cycle, x > pct   div = `one_cycle_div_factor` >= 1, default 25.0)
        where rise(u) = (1 − cos(π · u)) / 2,  cos_decay(u) = (1 + cos(π · u)) / 2
target_g = lr0 · lf(t)                                                 every group
t <  W:  lr_g = interp(t, [0, W], [start_g, target_g]),   start_g = warmup_bias_lr for `bias`, 0 otherwise
         momentum = interp(t, [0, W], [warmup_momentum, momentum])     (SGD μ, or AdamW β1)
t >= W:  lr_g = target_g,  momentum = momentum
```
For `one_cycle` (Smith & Topin 2019), `W` must be `0` because the cosine rise from `lr0 / div` to `lr0` over the first
`pct` of the run acts as its own warmup (`lrf ∈ [0, 1]`), and momentum cycles inversely by cosine from `base_momentum`
down to `warmup_momentum` on `x <= pct` and back to `base_momentum` on `x > pct`.

`warmup_floor` defaults to 0: the warmup is `warmup_epochs` of optimizer steps, as Ultralytics 8.4 counts it (it
dropped the older 100-iteration floor). Runs made before the key existed had a floor of 100 (their configs and
checkpoints keep it, and a resume uses the stored `warmup_iters` anyway); with it a 205-image fine-tune (4 steps per
epoch, 400 in all) spent 25 of its 100 epochs in warmup instead of 3, and fine-tuned BCCD about 0.013 AP worse
(docs/notes/hill/r2-learn.md). A floor is never more than 30% of the run, and `warmup_epochs · spe` is never cut below
what it asks for (only by `(epochs − 1) · spe`). The trainer warns when the run is short anyway: a run from scratch with `T < 200`, or
`W > T / 2` (`folo_vision::train::schedule_warnings`; `warn` log lines after the first one, and `warnings` in the
run's `config.json`).

`interp` is linear interpolation. When `T ≥ 2`, the first iteration's target is `lr0` (or `lr0 / div` for `one_cycle`)
and the last one's is `lr0 · lrf` (except `cosine_restarts`, which ends at its final cycle phase). A run with `T = 1`
takes its single step at `lr0` (and `W = 0`, since `epochs − 1 = 0`). This fills FORMAT.md's `folo.sched` as `type`
(`"linear" | "cosine" | "wsd" | "cosine_restarts" | "polynomial" | "one_cycle"`), `epochs`, `steps_per_epoch = spe`,
`lrf`, `warmup_iters = W`, `warmup_bias_lr`, `warmup_momentum`, `step = t`, plus optional type-specific fields
(`decay_fraction`, `wsd_tail`, `restart_period`, `restart_mult`, `poly_power`, `one_cycle_pct_start`,
`one_cycle_div_factor`). Compared with the reference trainer (per-batch warmup with an accumulation ramp, per-epoch
decay), this is one clock instead of three, and the run is otherwise equivalent.

### 8.5 EMA
With `ema = true`: an f32 copy of every parameter and BN running statistic, initialised from the model at the start
of training. After every optimizer step: `updates += 1`, `d = 0.9999 · (1 − exp(−updates / 2000))`, then for every
tracked tensor `ema = d · ema + (1 − d) · model`. The EMA is always in eval mode. Validation, the `best`/`last`
weights and export use it (FORMAT.md: `ema.*`, `ema.__updates`, `folo.ema = {"decay": 0.9999, "tau": 2000}`).
With `ema = false`, those uses take the live model in eval mode, and checkpoints carry no `ema.` tensors.

**A fine-tune's window** (`ema_run_fraction`, default 0.25). The decay and tau above make a nominal window of
`1 / (1 − 0.9999) = 10,000` updates, which a COCO run (tens of thousands of optimizer steps) fills but a fine-tune
of a few hundred never ramps up to: at the end of a 400-step run `d` is 0.18 and the "EMA" is 82% the last step.
So a run from pretrained weights (`TrainConfig.transfer`, §8.2) of `T` optimizer steps (§8.4) takes the window
`w = max(ema_run_fraction · T, 1)` with `decay = 1 − 1 / w` and `tau = max(w / 5, 1)` (the default's ratio, 2000 /
10000), `folo_nn::ema_for_run`; when `ema_run_fraction · T` reaches 10,000 (every fine-tune of 40,000 steps or
more) it is the default `0.9999` / `2000` exactly. A run from scratch always takes the default, so no from-scratch
run changes (COCO pretraining, the 320 px COCO proxy of docs/notes/hill/, the shapes gate of §10.6, the tests).
Examples at 100 epochs, batch 16 (4 batches a step): BCCD (205 images, `T = 400`): window 100, decay 0.99, tau 20;
brain-tumor (893 images, `T = 1,400`): window 350, decay 0.99714, tau 70. The pair is stored as `folo.ema`, so a
resume continues the same average; it is in `Run.resolved` (`ema_decay`, `ema_tau`) and ends the run's configuration
log line (`EMA window N steps`). `ema_run_fraction = 0` gives every run the default window, as configs written before the key
mean (`GET /api/runs/{id}/cli` of such a fine-tune ends with `--set ema_run_fraction=0` when its command starts from
weights; a command without `--weights` trains from scratch and cannot repeat a fine-tune's scaled EMA, docs/API.md).

Why (docs/notes/hill/r6-finetune.md; folo-n from legacy checkpoint `folo-n-coco-v5`, the four sets of
docs/BENCHMARKS.md "Fine-tuning on small datasets", three seeds per side, paired by seed): trained on each train split
minus a seeded 20% hold-out, `best.folo` chosen on that hold-out and scored on the reported split, which neither side
saw, the window raises AP by 0.0052 over the four sets (BCCD +0.0096, brain-tumor −0.0044, signature +0.0098,
medical-pills +0.0057; 11 of the 12 seed pairs up), and `last.folo` by 0.0064 (every set up). Under the benchmark's
own protocol, which picks `best.folo` on the split it then scores for three of the four sets, the same window was
0.005 lower (brain-tumor −0.033). A likely reason, not isolated: the default's per-epoch curve on brain-tumor's
scored split swings about 18 times as much from epoch to epoch, so its maximum there is higher; but the hold-out runs
also train on 80% of the images and fewer steps, so the two results differ in more than the selection.
Not tried: other windows than `h = 0.25` with the selection-free protocol (0.1 and 0.5 lost to it on the hold-outs).

**PC-PEMA (opt-in power-law EMA, `ema_mode = power`).** Prior-Shifted LR-Phase-Coupled Power-Law EMA
(`folo_nn::EmaMode::Power`, `EmaPowerConfig`) replaces the exponential ramp with a power-law decay whose effective
exponent couples to the current effective LR schedule factor `lf_u = sched.effective_lf(t)` (including warmup):
```
denom     = u + t₀                                       (u = 1, 2, … after increment)
β_u       = 0                                            if denom ≤ 1
          = (1 − 1 / denom)^(γ_eff + 1)
          = exp((γ_eff + 1) · ln(1 − 1 / denom))         otherwise
γ_eff     = γ₀ · clamp(lf_u, lf_min, 1.0)^(−ρ)
```
with constants `γ₀ = 6.94` (`PEMA_GAMMA_0`, relative width `σ_rel = [(γ₀ + 1)(γ₀ + 3)]^(−1/2) ≈ 0.113`), `ρ = 0.25`
(`PEMA_RHO`), and `lf_min = 0.01` (`PEMA_LF_MIN`). When `ema_mode = power`, the trainer sets the prior shift to
`t₀ = 0.0` for from-scratch runs and `t₀ = warmup_iters` (or `max(round(0.03 · T), 1)` when `warmup_iters == 0`) for
transfer runs (`--weights`), so step 1 does not overwrite pretrained shadow weights. The `EmaPowerConfig` is stored in
`folo.ema.power` (FORMAT.md; omitted in legacy mode so legacy `folo.ema` entries stay byte-identical), and the trainer logs
`EMA PC-PEMA (γ₀ …, ρ …, t₀ …)` on its configuration line. `PC-PEMA` is opt-in and best suited for from-scratch
training (on 30-epoch synthetic Shapes, early convergence improves by `+0.0335` mAP at epoch 10 and `+0.0264` at
epoch 15 vs an identical run with legacy EMA); short fine-tunes should keep `ema_mode = legacy` or use a tuned `t₀`.

### 8.6 Data and augmentation (folo-data implements; the trainer configures)
`s = imgsz`. Gray means 114 in every channel. Boxes are `xyxy` pixels throughout, and every geometric step below
applies the same map to the boxes as to the pixels.
- **Resize** (bilinear): an `h0 × w0` image with `r = s / max(h0, w0)` becomes `h1 × w1` with
  `w1 = clamp(round(w0 · r), 1, s)` and `h1 = clamp(round(h0 · r), 1, s)` (skipped when `r = 1`). Boxes scale by the
  actual per-axis ratios: `x · w1 / w0` and `y · h1 / h0`.
- **Pad** to `S_w × S_h`: `left = floor((S_w − w1) / 2)`, `top = floor((S_h − h1) / 2)`, gray. Boxes shift by
  `(left, top)`.

Training pipeline per sample, in order:

1. **Mosaic** (probability `mosaic = 1.0`). Take this image and 3 others drawn uniformly with replacement from the
   training set, all resized as above. Canvas `2s × 2s`, gray. Centre `xc, yc = floor(U[s/2, 3s/2))`, drawn
   independently. Image `i` of size `h × w` goes to the canvas region `a` and is cut from the source region `b`:
   ```
   i=0 top-left:     a = (max(xc−w,0), max(yc−h,0), xc, yc)            b = (w−(a.x2−a.x1), h−(a.y2−a.y1), w, h)
   i=1 top-right:    a = (xc, max(yc−h,0), min(xc+w,2s), yc)           b = (0, h−(a.y2−a.y1), min(w, a.x2−a.x1), h)
   i=2 bottom-left:  a = (max(xc−w,0), yc, xc, min(2s,yc+h))           b = (w−(a.x2−a.x1), 0, w, min(a.y2−a.y1, h))
   i=3 bottom-right: a = (xc, yc, min(xc+w,2s), min(2s,yc+h))          b = (0, 0, min(w, a.x2−a.x1), min(a.y2−a.y1, h))
   ```
   Boxes (already resized) shift by `(a.x1 − b.x1, a.y1 − b.y1)` and are clipped to the canvas. Without mosaic
   (closed, or not drawn): resize, then pad to `s × s`, both as above.
2. **Random affine.** Input canvas `w_c × h_c` (`2s` for a mosaic, `s` otherwise), output `s × s`. Draw
   `a ~ U(−degrees, degrees)`, `g ~ U(1 − scale, 1 + scale)`, `sh_x, sh_y ~ U(−shear, shear)`,
   `t_x, t_y ~ U(0.5 − translate, 0.5 + translate)`, and form `M = T · Sh · R · C` (3×3):
   `C` translates by `(−w_c/2, −h_c/2)`; `R` rotates by `a` degrees and scales by `g` about the origin;
   `Sh = [[1, tan(sh_x°), 0], [tan(sh_y°), 1, 0], [0, 0, 1]]`; `T` translates by `(t_x · s, t_y · s)`. Warp the canvas
   by `M` (bilinear, gray fill). Each box is mapped by transforming its 4 corners and taking their min/max, then
   clipped to `[0, s]²`. A box is kept iff `w' > 2`, `h' > 2`, `w'·h' / (w·g · h·g + 1e-16) > 0.1` and
   `max(w'/(h'+1e-16), h'/(w'+1e-16)) < 100`, where `w, h` are its size before the warp. Defaults: `degrees = 0`,
   `translate = 0.1`, `scale = 0.5`, `shear = 0`, `perspective = 0`.
   With `perspective = p > 0`, draw `p_x, p_y ~ U(−p, p)` after the others and use `M = T · Sh · R · P · C`,
   `P = [[1, 0, 0], [0, 1, 0], [p_x, p_y, 1]]`. Corners are divided by their third coordinate, the box spans what is
   visible of the projected outline, and the area ratio becomes the share of the source box that is in view.
   For **large-scale jitter**, set both `augment.scale_min` and `augment.scale_max` with finite values satisfying
   `0.05 ≤ scale_min ≤ scale_max ≤ 4`. The same draw then uses `g ~ U(scale_min, scale_max)`. Equal endpoints
   give a fixed scale. Leaving both unset preserves the original random stream and scale range.
3. **Copy-paste, mixup and CutMix** all default to `0.0` and run in this order. See
   [Augmentation](DATA.md#augmentation) for donor selection.
4. **HSV jitter** (gains `h = 0.015`, `s = 0.7`, `v = 0.4`): draw `d_k = U(−1, 1) · gain_k` for `k ∈ {h, s, v}`.
   In 8-bit HSV (`H ∈ [0, 180)`, `S, V ∈ [0, 255]`, OpenCV's convention):
   `H' = trunc((H + d_h · 180) mod 180)` (`mod` with a non-negative result), `S' = trunc(clamp(S · (1 + d_s), 0, 255))`,
   `V' = trunc(clamp(V · (1 + d_v), 0, 255))`, then back to RGB. The hue shift is additive, as in the reference
   (Ultralytics ≥ 8.3.79). Any standard RGB↔HSV conversion with these ranges is acceptable.
5. **Flips**: vertical with `flipud = 0.0`, horizontal with `fliplr = 0.5` (`x1' = s − x2`, `x2' = s − x1`).

Finally boxes are converted to the loader's normalised `cx, cy, w, h`. For the last `c = min(close_mosaic,
floor(epochs / 2))` epochs (`e >= epochs − c`; `close_mosaic = 10`), mosaic, copy-paste, mixup and CutMix are 0 and
steps 2, 4 and 5 stay on. The cap keeps mosaic on for at least half of a short run (with `close_mosaic >= epochs` a
run would never see a mosaic); runs of at least `2 · close_mosaic` epochs are unaffected. To train without mosaic, set
`mosaic = 0`. Checkpoints record the closing epochs in `folo.train` (`close_mosaic_epochs`), and a resume keeps
them; a checkpoint without the key predates the cap and resumes with `min(close_mosaic, epochs)`. Validation uses no
augmentation: resize as above and pad to a square `s × s` (§9.2) only.

**Optional linear decay.** With `augment.decay_epochs > 0`, let `C = epochs − c` and
`D = min(decay_epochs, C)`. At zero-based epoch `e`, use `f = clamp((C − e) / D, 0, 1)` (or zero if
`C = 0`). Multiply the original mosaic, copy-paste, mixup and CutMix probabilities and symmetric `scale` by `f`.
For explicit bounds replace each endpoint `b` with `1 + (b − 1) · f`. This reaches unit scale at closure.
With `close_mosaic = 0`, the taper ends at the run boundary and the last training epoch retains `1/D`
strength. Unknown run length disables decay. Each epoch uses the original checkpoint recipe, so resuming
midway gives the same schedule. BatchNorm, learning rate and distillation still switch at the usual closure.

**A part of the dataset.** `classes`, `single_cls` and `fraction` train on a view of the dataset. No file is copied or
changed. The run gives the same weights as a run on a dataset that was cut by hand.
- `classes` keeps the boxes of these classes in training and validation and numbers the classes from 0 in the order of
  the dataset, not of the list. Images without such a box stay as background. An entry is a name in any case or an id;
  `name:7` and `id:7` say which one is meant when both exist.
- `single_cls` then makes all kept classes one class, `object`. A single class kept by `classes` keeps its name.
- `fraction` keeps `max(1, round(fraction · N))` training images, chosen by `seed`. Validation keeps all its images.

The model has the classes of the view. `folo val` compares it with a dataset that has the same classes, which
`folo dataset filter --include-class` writes.

**Rectangular batches.** With `rect_train`, images of a similar shape share a batch. The batch has the long side
`imgsz` (or the size `multi_scale` picks) and is only as large as its images need, in multiples of 32. Images keep the
size they have in a square, so only padding is saved: a 16:9 image at 640 needs 640 × 384 pixels, 60% of the square.
Square images gain nothing. Augmentation runs on the batch's shape. Mosaic, mixup, cutmix and copy-paste take their
other images from those of the same shape, or of the neighbouring shapes if fewer than 16 images have it. So these
images keep their size, too. Validation stays square. [DATA.md](DATA.md#dataloader-and-determinism) describes how the
batches are made.

On a GPU, the first run with `rect_train` starts slowly: FOLO compiles programs for each batch size it meets, and keeps
them on disk for later runs. A run also needs more memory than with squares, because buffers of the last sizes stay
allocated, up to half of the most that was in use at once.
Measured on an RTX 4080 SUPER with 1920 COCO images, batch 16 and 640 pixels: a `folo-n` epoch takes 4.3 s in place of
5.6 s (median of 12 each, runs alternated). The peak memory of the process is 8.7 GiB in place of 6.3 GiB, and about
13 GiB in place of 9.7 GiB for `folo-s`. The first epoch of the very first run took 86 s in place of 21 s, on a busy machine.

### 8.7 Validation schedule and checkpoints
- Validate after every epoch and always after the last, on a pre-folded eval clone (`FoloModel::fused_eval_clone()`,
  with GPU `ForwardPlans` enabled) of the EMA weights (or the live model if `ema = false`),
  at the training `imgsz`, with batch `val_batch` when non-zero (else `2 · batch`), `conf = 0.001`, `iou = 0.7`,
  `max_det = 300`, and multi-label NMS (§9.3; for `head = "o2o"`, the one-to-one head's top-k selection of §6.6
  without NMS).
- Metrics: precision, recall, mAP@0.5 and mAP@0.5:0.95 exactly as docs/METRICS.md defines them (pycocotools mAP,
  101-point, at most 100 detections per class per image out of the 300 NMS keeps; precision and recall at the
  confidence that maximises the class-mean F1), computed in the network input space: ground-truth boxes go through
  the same resize and pad as the image, so predictions need no inverse map; they are clipped to the letterboxed
  image (not to the padded input), as the COCO path clips them to the original image. Fitness is mAP@0.5:0.95.
- Best and early stopping: `best_fitness` starts at −∞ and `best_epoch` at −1. After validating epoch `e`, if
  `fitness > best_fitness`, set both and promote `last.folo` to `best.folo` (on non-Windows, via an O(1)
  same-filesystem hardlink to a sibling temp path + atomic rename with atomic-copy fallback; on Windows, via an
  independent atomic copy so readers holding `best.folo` open cannot block future `last.folo` writes). Write `last`
  every epoch (on a GPU its tensors come back in one download per dtype and 128 MiB chunk, concatenated on the device,
  not one wait per tensor). Stop after epoch `e` when
  `e − best_epoch >= patience`. Checkpoints persist `{ "epoch": best_epoch, "fitness": best_fitness }` as
  `folo.best` (FORMAT.md; `fitness` is `null` while it is −∞), so a resume continues the same patience count.
- Rolling epoch weight snapshots (`keep_last_epochs`, default `0`, valid `0..=100`): when `keep_last_epochs > 0` on
  the leader with a run directory, the background checkpoint writer also atomically writes an unfused `weights`
  snapshot `weights/epoch_{:03}.folo` (1-based epoch, e.g. `epoch_001.folo`..`epoch_999.folo`, `epoch_1000.folo`)
  filtered directly from the already-downloaded host checkpoint tensors (model namespace + optional complete `ema.*`,
  excluding `ema.__*`, `optim.*`, `sched.*`, `distill_adapter.*`, `aux_head.*`, `lora.*`, with zero extra GPU downloads) and
  prunes older `epoch_<digits>.folo` files to retain the `keep_last_epochs` most recent snapshots (continuing
  seamlessly across `--resume`). Each snapshot passes `FoloFile::open`, `folo weights soup --recalibrate-data`, and
  validation-guided Greedy Model Soup (`folo weights soup --greedy-data`, Wortsman et al. ICML 2022) directly.
  Add `--top-k K` to `--greedy-data DIR` to average the K highest-scoring snapshots with equal weights.
  This ranks the supplied snapshots on the same split, independently of the training optimizer groups.
- Time limit (`max_time_secs`, `folo train --max-hours`): the time from the start of training, checked before each
  epoch and after each batch. When it is over inside an epoch, or the next epoch would not fit, the run ends with the
  state after the last whole epoch: `last.folo` and `best.folo` are those of that epoch. Whether an epoch fits is judged
  by the epochs before it, without the first one if there are others, because that one also compiles GPU programs. The
  status of the run is `stopped` with the reason `time_limit`. The first epoch after a start or a resume always ends, so
  there is always a checkpoint and each resume gets further. A resume gets the whole time again. Without a run folder
  (Rust API), the time is checked between epochs only, where `save_checkpoint` works. The learning rate follows `epochs`,
  not the time, so a run that stops early never reached its low final rate: choose `epochs` so that they fit. A local
  swarm checks before each epoch only, on the clock of its first worker.
- The trainer reports training losses only (API `Epoch.train_loss`). Validation loss is not computed.

### 8.8 Mixed precision (`amp`)
Opt-in (`amp = true`, `folo train --amp`; default `false`), as `torch.autocast` + `torch.cuda.amp.GradScaler`:
- **Forward** under folo-core's `autocast`: every conv and matrix product runs in f16 on the GPU's tensor cores
  (f16 operands, f32 accumulation) with f16 copies of the weights, so activations are f16; softmax runs in f32.
  BatchNorm takes the f16 activations with f32 γ, β and running statistics; its batch statistics and every sum are
  f32 (§2.1 unchanged otherwise). The loss (§7, assigner included) is f32: folo-gpu's kernels load
  the f16 head outputs directly and round each output's gradient to f16 once, as a cast to f32 and back does. Tests find
  the same bits on Vulkan; WGSL ("Floating Point Conversion") leaves the choice between two neighbouring f16 values to the driver.
  A host loss, or outputs that distillation (§8.9) also differentiates, still use f32 copies.
- **Backward** of `L · S`, where `S` is the loss scale (a power of two): the input gradients of the convs are f16
  (tensor cores), their weight gradients are written straight to f32, so the **master weights, the optimizer state
  (§8.2), the gradient accumulation (§8.3) and the EMA (§8.5) stay f32**.
- **At the end of a window**, before clipping: the gradients are unscaled (`· 1 / S`; with clipping on, the factor is
  folded into the clip factor) and checked: if any is not finite, the window takes **no optimizer step** (as a window
  of non-finite batches, §8.3: `t`, `optim.__step`, `sched.__step` and `ema.__updates` unchanged) and the step is
  counted and logged. The check is done on the GPU; the step waits for one flag.
- **Dynamic loss scaling**: `S = 2^16` at the start; a skipped step multiplies it by 0.5, and 2000 finite steps in a
  row multiply it by 2 (PyTorch's defaults). `S` stays in `[2^-126, 2^126]`, where it and `1 / S` are normal f32
  values (the loss is scaled and the gradients unscaled in f32): a growth or backoff past the range leaves it. The
  scaler state (`S`, the growth count, the skipped steps and the current run of them) is the checkpoint's
  `folo.amp` (FORMAT.md), so a resume is bit-exact. 50 skipped steps in a row (the scale has backed off by `2^50`)
  fail the run (`training_failed`), counted across resumes. A non-finite *loss* (an f16 forward overflow) is a non-finite batch (§8.3), not an
  overflow: the scale does not change the forward.
- **Hardware**: tensor cores (folo-gpu's cooperative matrices: `shader-f16`, 16×16×16 f16 → f32, 32-wide subgroups;
  the RTX 4080 SUPER on Vulkan) are required, and `folo train --amp` requests them. Anything else (the CPU, a GPU
  without them, a `folo serve` or `folo mcp` whose tensor cores are off) is `not_supported` before training
  starts (the server refuses the run when it is submitted):
  f16 without tensor cores computes no faster than f32 on current GPUs, so AMP does not silently fall back.
- **Accuracy**: on the §10.6 shapes run, AMP reaches the same mAP as f32 (docs/BENCHMARKS.md has the curves). The
  first steps of a run usually overflow at `2^16` and are skipped while the scale backs off (2–5 steps).

### 8.9 Distillation (`distill`, opt-in)
Dense distillation from a frozen detector teacher (or multi-teacher ensemble) and/or precomputed Vision Foundation Model
(VFM) banks. Use `folo train --teacher <file, published name, or comma-separated list>` for a detector teacher,
`--vfm-dir <dir[,dir2]>` for a VFM bank, or both. Set individual gains with `--set distill.<key>=<value>`.
Any positive VFM gain enables standalone training with the bank. With distillation disabled (the default),
training follows §8.3 and the configuration omits `distill`. The teacher and the training-only projection adapters
have no effect on the inference architecture, exported weights format or HTTP API.

| key | default | notes |
|---|---|---|
| `teacher` | `""` | a `.folo` file, a published name (`folo weights pull`), or a comma-separated list (`path1.folo,path2.folo`) for multi-teacher F32 logit ensembling (a raw string that names an existing file is treated as a single path even if it contains a comma); every teacher needs the student's `nc`, `reg_max`, `dfl_margin` and strides; optional when any VFM gain is positive |
| `teacher_weights` | none | opt-in per-teacher weights (non-empty JSON array of finite, strictly positive floats, e.g. `[0.5, 0.35, 0.15]`) matching the resolved teacher count in `teacher` (omitted from serde JSON when `None` = equal `1/K` weights); normalized in `f64` (failing fast if any weight underflows or length mismatches) before weighted `F32` averaging of `box_raw`, `cls_raw`, and subset-renormalized `iou_prob` |
| `cls_gain` | 0.5 | `λc`, 0 to 1e6 |
| `dfl_gain` | 1.5 | `λd`, 0 to 1e6 |
| `temperature` | 4.0 | `T`, 0.05 to 100 (DFL term only; 4 beat 1 on the proxy, docs/notes/hill/r4-distill.md) |
| `bckd_gamma` | 0.0 | opt-in conflict-free Binary Classification KD exponent `γ ∈ [0, 5]` (`\|p_S − p_T\|^γ` focal weighting with positive teacher target clamping `max(p_T, t_GT)`); `0` keeps standard Bernoulli KL |
| `background_cls_scale` | 1.0 | fraction of classification KD retained at TAL-unassigned anchors, finite from 0 to 1 inclusive. A nondefault value requires a detector teacher. The default is omitted from JSON. |
| `gt_verify` | false | opt-in positive-only GT-verified DFL KD: distills box DFL only at supervised positive anchors where `IoU(teacher, GT) > IoU(student, GT) + 0.02` and `IoU(teacher, GT) > 0.50` |
| `cross_kd_gain` | 0.0 | opt-in Box + Cls CrossKD loss weight for any `folo2-*` teacher with a `folo-*` (v1) or `folo2-*` (v2) student (`0` to `1e6`); uses the zero-adapter fast path when intermediate head widths `(c_box, c_cls)` match (e.g. `folo2-s → folo2-n`), and automatically attaches training-only `1×1` Conv2d adapters (`distill_adapter.cross_{box,cls}.{p3,p4,p5}`) across mismatched widths or families (e.g. `folo2-x → folo-n` compact or `folo2-l → folo2-n`) before running the frozen teacher head tail |
| `cwd_gain` | 0.0 | opt-in Channel-Wise Knowledge Distillation (CWD, Shu et al. ICCV 2021) gain (`0` to `1e6`) on `[P3, P4, P5]` pre-head neck features via training-only `1×1` Conv2d adapters (`distill_adapter.cwd.{p3,p4,p5}`) |
| `cwd_temperature` | 4.0 | spatial softmax temperature `T_cwd ∈ [0.05, 100]` for `cwd_loss` (omitted from serde JSON at the default `4.0`) |
| `close_scale` | 1.0 | final fraction of the distillation loss to retain, from 0 to 1 inclusive |
| `anneal` | `none` | `none`, `linear` or `cosine`. The default step schedule is omitted from JSON. |
| `vfm_dir` | none | optional `.fvfm` v1 precomputed VFM feature-bank directory, or comma-separated list of directories with identical `(grid_h, grid_w, channels)` (docs/DATA.md, `VfmStore`; required when any VFM gain is positive) |
| `vfm_gain` | 0.0 | opt-in P5 (`stride 32`) dense VFM cosine distillation gain (`0` to `1e6`; `folo train --vfm-dir` defaults it to `1.0` unless overridden by `--set distill.vfm_gain=...`) |
| `vfm_p4_gain` | 0.0 | opt-in P4 (`stride 16`) dense VFM cosine distillation gain (`0` to `1e6`, omitted from serde JSON at `0.0`); supervises student P4 (`[B, C_P4, H/16, W/16]`) from the exact same `.fvfm` bank alongside `vfm_gain` or standalone (`vfm_gain = 0`) |
| `vfm_p3_gain` | 0.0 | P3 (stride 8) masked cosine gain, 0 to 1e6. A positive value enables the P3 warp and its training-only projection. Omitted from JSON at zero. |
| `vfm_rel_gain` | 0.0 | P5 patch affinity gain, 0 to 1e6. Compares raw student patches without an adapter, even if P5 cosine is enabled. Omitted from JSON at zero. |
| `iou_gain` | 0.0 | opt-in teacher localization-quality IoU-head distillation gain (`0` to `1e6`, omitted from serde JSON at `0.0`); requires a `folo2-*` student with `v2_iou_head = true` and at least one teacher with `iou_head = true` (zero extra inference parameters or latency) |

**Distillation schedule.** Set `distill.close_scale` to reduce the pull of the teacher during the last
epochs. For example, `0.25` retains one quarter of the configured classification, DFL, CWD, IoU, VFM cosine and patch affinity
gains. CrossKD already multiplies the classification and DFL gains, so it receives the scale once. The supervised
detection loss, auxiliary head, teacher mixture and temperatures stay unchanged.

Let `E` be the number of epochs, `e` the zero-based epoch, `s = distill.close_scale` and `c` the effective
closing window from §8.6 (zero when mosaic is disabled). With `anneal = "none"`, the multiplier is 1 until
`e = E − c`, then `s` for the remaining epochs. Without a closing window it stays at 1.

For smooth schedules set `T = E − c` if `c > 0`, otherwise `T = E − 1` (the last epoch). For
`t = min(e / T, 1)`, the multiplier is `s + (1 − s) · (1 − t)` for `linear` and
`s + (1 − s) · (1 + cos(πt)) / 2` for `cosine`. Both start at full strength and hold `s` from the first
closed epoch onward. A single epoch with no closure keeps full strength. A legacy checkpoint with every
epoch closed uses `s` from epoch zero.

At zero scale the trainer skips the teacher and distillation adapter forwards and VFM target upload.
The loader can still prepare VFM data. Checkpoints store the original gains and schedule, so a resumed run
derives the gains from its current epoch. The teacher files and feature banks must remain available.

**Teacher (and multi-teacher ensembles).** Loaded once when the trainer is built (a new run and a resume alike; a missing
file fails the run with an error naming `distill.teacher`; a resume may also turn distillation on or change it,
`ResumeOverrides::distill`, `folo train --resume --teacher`, from the resumed epoch on, recorded in the run's config: the
teacher holds no optimizer state, and `ResumeOverrides::distill` cleanly adds, replaces, or drops training-only
`DistillAdapters` while preserving live model weights, EMA, and model optimizer state; a teacher file whose content
has changed fails the resume unless the teacher is named again, docs/FORMAT.md), fused (§9.1), eval mode, on the
trainer's device, in f16 on a GPU when `amp` is on and in f32 otherwise; each teacher's one-to-many branch is used whatever
its `head`. Any teacher with another `nc`, `reg_max`, `dfl_margin` or strides is refused (both heads must have the same
anchors, §6.2, and channels, §6.3, so the raw outputs align element by element). Class names that differ are only warned
about: classes match by index. Any teacher that is the run's own `weights/last.folo` or `best.folo` (after resolving links
and `..`) is refused, also as a resume override: every epoch overwrites them, so the next resume would load another
teacher; a copy outside `weights/` is accepted. When `teacher` lists multiple comma-separated teachers, `Teacher::batch`
runs every frozen teacher under `no_grad` and combines their raw `box_raw` and `cls_raw` logits in `F32` (zero extra
student parameters): when `teacher_weights` is `None` (default), logits are averaged with equal weight `1/K`; when
`teacher_weights` is `Some(ws)`, the strictly positive weights are validated against the resolved teacher count before
loading checkpoints, normalized in `f64` to sum to `1.0` (logged per teacher at startup as `w=...`), and combined as
`Σ w_k · logits_k` in `F32` (a single teacher keeps the zero-extra-op fast path even when `teacher_weights` is `Some`).
When `cwd_gain > 0` or `cross_kd_gain > 0` is combined with an ensemble, CWD neck features and the CrossKD head tail
target primary teacher 0 (logged at startup).

**Channel-Wise Knowledge Distillation (`cwd_gain > 0`) and Cross-Scale `DistillAdapters`.**
When `cwd_gain > 0`, both the student and primary teacher 0 return their three pre-head neck feature maps `[P3, P4, P5]`
(`[B, C_l, H_l, W_l]`) via `forward_with_pyramid`. Training-only `1×1` Conv2d linear projection adapters
(`distill_adapter.cwd.{p3,p4,p5}`, mapping `C_s[l] → C_t[l]`; identity-initialized when `C_s[l] == C_t[l]`, Kaiming-uniform
with zero bias otherwise) align the student's neck features to the teacher's channel basis before computing `cwd_loss` in
`F32`:
```
log P_t = log_softmax(F_t / T_cwd, dim=HW),    P_t = exp(log P_t),    log P_s = log_softmax(F_s / T_cwd, dim=HW)
KL_l = mean_{b,c} [ Σ_{hw} P_t · (log P_t − log P_s) ] · T_cwd²
L_cwd = B · cwd_gain · (1/3) · Σ_{l ∈ {P3,P4,P5}} KL_l
```
On GPU devices, `cwd_loss` automatically dispatches to fused WGSL forward/backward kernels (`folo_gpu::distill::cwd_loss`,
computing in `F32` registers directly over native `F16`/`F32` feature maps with zero `[B, C, H, W]` intermediates saved on
the autograd tape and zero host readbacks).
Similarly, when `cross_kd_gain > 0`, primary teacher 0 is a `FoloV2Model`, and the student (`FoloModel` or `FoloV2Model`) has differing intermediate head widths `(c_box, c_cls)` (using `box.conv0` / `cls.pw0` on v1 and `box.conv0` / `cls.align` on v2),
`DistillAdapters` attaches training-only `1×1` Conv2d projections `distill_adapter.cross_box.{p3,p4,p5}` (`c_box_s → c_box_t`)
and `distill_adapter.cross_cls.{p3,p4,p5}` (`c_cls_s → c_cls_t`) before feeding `CrossKdFeatures` into the frozen teacher's
`forward_cross_tail` (when `(c_box, c_cls)` already match, the zero-adapter fast path runs unchanged). All adapter weights
join the optimizer's `decay` group and biases join `bias`. They receive gradients while distillation is active
and are saved under `distill_adapter.*` in
checkpoints (`FORMAT.md`) so `--resume` is bit-exact — while **never** entering `ModelEma`, `ema.*`, or exported `.folo` /
ONNX inference weights.

**Precomputed VFM feature distillation.** One `.fvfm` v1 bank supplies every level. The default DINOv2-Large
extractor stores a compact `20×20×384` grid. Existing banks work unchanged. For a new bank, setting
`--grid-h 37 --grid-w 37` retains the native spatial resolution of ViT-L/14 at 518 pixels and uses about
3.42 times as much feature storage. Increasing the stored grid beyond the teacher's patch grid only interpolates
existing tokens.

`folo-data` maps each cell center through the current batch's augmentation geometry and samples the donor grid
bilinearly, reusing the record across levels. Letterbox padding, out-of-bounds points and missing donors have
zero validity. For a batch of size `H×W`, a stride `s` produces a target `[B, C_vfm, H/s, W/s]` and a mask
`[B, 1, H/s, W/s]`. At `imgsz=640` and `multi_scale=0.25`, a 480-pixel batch gives P3/P4/P5 sides of
60/30/15 and a 768-pixel batch gives 96/48/24. See [DATA.md](DATA.md) for the format and transforms.

The trainer taps the pre-head neck pyramid once. Each enabled cosine term has its own training-only
`1×1` projection from the corresponding student width to `C_vfm`. Checkpoints keep the F32 weights, biases and
optimizer state for `distill_adapter.{vfm_p3,vfm_p4,vfm_p5}`. EMA and inference exports exclude
these adapters. For each level the loss uses F32 channel normalization and a detached target and mask.

```
u = pred / sqrt(Σ_c pred² + 1e-12),     v = target / sqrt(Σ_c target² + 1e-12)
cos = Σ_c (u · v),                      L_vfm(s) = B · gain_s · Σ_{b,h,w} ((1 − cos) · mask) / max(Σ mask, 1)
```
When `Σ mask == 0` or `gain_s == 0`, `vfm_cosine_loss` returns a graph-connected zero scalar with exact zero gradients.
On GPU devices, `vfm_cosine_loss` automatically dispatches to fused WGSL forward/backward kernels
(`folo_gpu::distill::vfm_cosine_loss`, computing in `F32` registers directly over native `F16`/`F32` tensors with zero
`[B, C, H, W]` tape intermediates and zero host readbacks).

**Spatial relations on P5.** With `vfm_rel_gain > 0`, the trainer also compares pairwise patch cosine similarities
on the **unprojected** P5 neck features. The P5 cosine and relation losses share one target and mask upload.
For each image, normalize student and teacher along channels as above and flatten to `S` and `T` of shape
`[C, N]`, where `N = (H/32) · (W/32)`. The two channel counts can differ. Batched F32 matrix products give
one `N×N` Gram matrix per image on CPU or GPU, including under AMP.

```
Gs = Sᵀ S,    Gt = Tᵀ T,    M[b,i,j] = mask[b,i] · mask[b,j]
L_rel = B · vfm_rel_gain · Σ_{b,i,j} M[b,i,j] · (Gs[b,i,j] − Gt[b,i,j])² / max(Σ M, 1)
```

Every ordered pair within one image counts, including the diagonal. Empty masks and zero gains give zero loss
and zero student gradients. The relation term adds no parameters. Its working memory grows with `B · N²`
(400 patches per image at 640 pixels). Automatic batch sizing accounts for the largest sampled canvas.
P3 also increases training memory because its target has four times as many cells as P4.

For example, to enable all four terms on an existing bank, add these options to `folo train` (illustrative gains).

```sh
--vfm-dir ./vfm_real_verified --set multi_scale=0.25 --set distill.vfm_p4_gain=0.5 --set distill.vfm_p3_gain=0.25 --set distill.vfm_rel_gain=0.5
```

Set `--set distill.vfm_gain=0` to disable the default P5 projection. Each VFM term can run alone, with the others
or alongside detector distillation on either detector family.

**Targets (constants, no autograd).** Each training batch `x` (`[B, 3, H, W]`, the augmented batch the student sees)
goes through the teacher before the student's forward, under `no_grad`; its outputs are cast to f32 and:
- `p~ = sigmoid(cls_raw_T)`, `[B, nc, A]`; `s~ = softmax(box_raw_T / T)` over the `reg_max` bins of each side,
  `[B, 4, reg_max, A]` (§6.3 layout, side order `l t r b`).
- `q_a = max_c p~[b, c, a]`, the teacher's confidence that anchor `a` matters.
- Logarithms of the targets are taken at `max(v, f32::MIN_POSITIVE)`, so a probability of 0 or 1 contributes 0.

**Loss.** With the student's one-to-many raw outputs `x = cls_raw`, `z = box_raw` (the f32 copies §7 uses) and
`N = max(tss, 1)`, `tss` the unfloored target-score sum of the same batch's supervised one-to-many loss (§7.4; its
normaliser):
```
L_kc = (1 / N) · Σ_{b,c,a} [ softplus(x) − x · p~ − H(p~) ],   H(p) = −p ln p − (1 − p) ln(1 − p)
L_kd = (T² / N) · Σ_{b,a} q_a · (1/4) Σ_side Σ_i s~_i · (ln s~_i − log_softmax(z / T)_i)
L    = B · (7.5 L_box + 0.5 L_cls + 1.5 L_dfl + λc · L_kc + λd · L_kd)
```
`L_kc` is the Bernoulli KL from `p~` to `sigmoid(x)`: the BCE against `p~` minus the teacher's entropy, a constant,
so its gradient is the BCE's and it is 0 when the student equals the teacher. The gradients are
`dL/dx = B · λc · (sigmoid(x) − p~) / N` and `dL/dz = B · λd · T · q_a · (softmax(z / T) − s~) / (4 N)`. Because the
class term shares the supervised normaliser, supervised BCE at class gain `g` plus `λc · L_kc` is exactly BCE against
the blended target `(g · T + λc · p~) / (g + λc)` at gain `g + λc` (background pairs where both models say about 0
give no gradient); the fair control of a distillation run is the same total class gain without a teacher.

**Background classification ablation.** To vary the contribution of unassigned anchors, set
`distill.background_cls_scale` and keep the other gains fixed. Each class term in `L_kc` and its logit
gradient get the same multiplier for a given image and anchor. The multiplier is 1 when the student's
one-to-many TAL assignment includes the anchor, even at zero target score and for competing classes.
Every other anchor gets `background_cls_scale`, including cells marked for pseudo-label ignore.
At 0 only assigned anchors contribute classification KD.

This multiplier applies to both ordinary KD and CrossKD, including ensembles. With `bckd_gamma = 0`,
the teacher probabilities stay unchanged. With positive gamma, the multiplier combines with the existing
detached BCKD weight and keeps its positive target clamp. It leaves the supervised loss, `N`, DFL KD
(including `gt_verify`) and all other distillation terms unchanged. The trainer reuses the supervised
assignment. Direct loss calls with a nondefault scale must supply it through the context-taking API.

Every element (`softplus(x) − x · p~ − H(p~)`, and `q_a · s~_i · (ln s~_i − log_softmax(z / T)_i)`) is formed before
it is summed; the class elements are summed over `a` per `(b, c)` and the DFL elements over `a` per `(b, side, bin)`,
then those row sums in the fixed-order tree of §7 (rows of 4096), so the term is bit-reproducible on the CPU.
`T = 1` divides by nothing. For a `head = "o2o"` student the term is computed on the one-to-many outputs and is part
of the one-to-many loss: `L = w_m · (L_o2m + B · (λc · L_kc + λd · L_kd)) + (1 − w_m) · L_o2o` (§6.6, `B` and the gains
inside `L_o2m` as above), so the teacher never outweighs the schedule that moves the emphasis to the one-to-one
branch. For an `o2m` student `L` is the line above.

**IoU-head localization-quality distillation (`iou_gain > 0`).**
When `iou_gain > 0`, `Trainer::new` (and `Trainer::resume`) validates that the student is a FOLO v2 detector with
`v2_iou_head = true` and that at least one frozen teacher in `distill.teacher` has `iou_head = true` (failing closed
otherwise). On each batch under `no_grad`, `Teacher::batch` computes `p_iou~ = sigmoid(iou_raw_T)` in `F32` (for
multi-teacher ensembles, averaged across all teachers that emit `iou_raw` — equally when `teacher_weights` is `None`, or
weighted by `w_k / Σ_{j ∈ I} w_j` over the IoU-head subset `I` when `teacher_weights` is `Some`, using `p_k` directly
without rounding when `|I| = 1`) and anchor weights
`w_a = max_c p~[b, c, a]` (`[B, 1, A]`), focusing distillation on object anchors. `iou_distill_loss` then adds the
anchor-weighted Bernoulli KL in `F32` (matching `L_kc`'s exact KL convention, zero at `sigmoid(iou_raw_S) == p_iou~`):
```
L_kiou = (1 / N) · Σ_{b,a} w_a · [ softplus(iou_raw_S) − iou_raw_S · p_iou~ − H(p_iou~) ]
total  += B · iou_gain · L_kiou,   N = max(tss, 1)
```
with gradient `B · iou_gain · w_a · (sigmoid(iou_raw_S) − p_iou~) / N` and zero overhead when `iou_gain == 0`.

**Reported.** `λc · L_kc`, `λd · L_kd`, `L_cwd / B` (when `cwd_gain > 0`), `L_vfm(P5) / B` (when `vfm_gain > 0`),
`L_vfm(P4) / B`, `L_vfm(P3) / B`, `L_rel / B` (for active VFM terms), and `iou_gain · L_kiou` (when `iou_gain > 0`, without `B`, like §7.4's items)
are read back in a single GPU download per batch with active distillation. Each such epoch logs one line (`epoch E: distillation cls … dfl … [cwd … ][vfm … ][vfm_p4 … ][vfm_p3 … ][vfm_rel … ][iou … ]over n batches …`
with a detector teacher, or `epoch E: distillation [vfm … ][vfm_p4 … ][vfm_p3 … ][vfm_rel … ]over n batches …` for standalone VFM),
the means over its finite batches and over their first and last quarter; for an `o2o` student `cls`/`dfl` are not weighted by `w_m`. `LossItems`, the `step` and `epoch` events and the API's
loss object do not change. A batch whose distillation terms are not finite is a non-finite batch (§8.3).

**Mixed precision.** The teacher runs in f16 (its own fused f16 weights, f16 input; no autocast needed) and its
outputs are read as f32 (exactly) before the sigmoid and softmax; the term is f32, computed outside autocast on the
f32 copies of the student's head (§8.8).

**On a GPU** the class and DFL terms are one fused folo-gpu op (`folo_gpu::distill`, `loss/distill/fused.rs`): two
kernels read the student's and the teacher's raw heads (the class kernel the class heads; the DFL kernel the box
heads and, for `q`, the teacher's class head), form the elements above and reduce them in a fixed order, a third
combines the partial sums, and the backward is two kernels writing the closed-form gradients; no teacher
probability tensor is formed.
`H(p~)` and `ln s~` come from the teacher's logits (`p~ · softplus(−y) + (1 − p~) · softplus(y)`, log-sum-exp
with the bins' maximum subtracted before dividing by `T`, or after it where that subtraction overflows), not from logarithms of rounded probabilities, so a GPU
run agrees with the tensor path to float rounding, not bit for bit (`tests/gpu/distill.rs` checks values and
gradients to 1e-5 relative; the measured differences are under 1e-6). For teacher box logits near 2^24 with
`T` ≠ 1 the tensor path's own rounding of `z / T` dominates and the fused value is the closer one (the test compares
with the same logits without the offset). The term is non-finite (NaN, so the trainer skips the batch) for the same
inputs as the tensor path's: a student logit, or a student box logit over `T`, that is not finite, a student side
whose box logits over `T` span more than f32's range, a NaN teacher
logit, a teacher box logit over `T` of +inf, or a side whose teacher box logits over `T` are all −inf; a teacher
class logit of ±inf or a box logit over `T` of −inf gives the limit (`p~` 0 or 1, `s~` 0). The student's
log-softmax subtracts its maximum after dividing by `T`, as the tensor path, so it overflows where the tensor path
does; a term whose value itself comes near f32's largest value can still overflow in one path's sums and not the
other's. f16 teacher outputs are decoded bit by bit (infinities included on every backend). Shapes the kernels do
not take (`reg_max` outside 2-32, more than about 10^9 elements) run the tensor path. The CPU runs the tensor path above.

A class-wise rank distillation term (the student's class ranking against the teacher's) was tried in hill-climb 5
and lost: +0.0002 COCO AP, inside its kill bar (docs/notes/hill/r5-accuracy.md).

### 8.10 Low-rank fine-tuning (LoRA, opt-in)
`lora_rank > 0` fine-tunes a pretrained model through low-rank adapters ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)).
It needs `--weights` of the same model:

```sh
folo train --data my-dataset --weights folo-n --set lora_rank=8 --epochs 30
```

An adapted layer with the pretrained weight `W₀` computes with `W = W₀ + s · B·A`, where `s = lora_alpha / lora_rank`.
For a linear layer `A` is `[r, in]` and `B` is `[out, r]`. For a convolution with kernel `k`, `A` is `[r, in, k, k]` and
`B` is `[out, r, 1, 1]`. `A` starts Kaiming uniform with `a = √5` and `B` starts at zero, so the first forward is
that of the pretrained model bit for bit.

- **What trains:** `A` and `B` of the layers `lora_target` covers, and the whole detection head, because a new dataset
  has new classes. All other parameters and all BatchNorm statistics of the backbone and neck keep their
  pretrained values. `lora_train_bn = true` trains those BatchNorm layers too.
- **What has no adapter:** depthwise and grouped convolutions, and the raw branch kernels of FOLO v2's
  re-parameterised `3×3` blocks. They stay frozen. The start of the log names the counts.
- **Step.** The model's weights always hold the merged `W`, so a step costs one normal forward and backward
  plus small products. With the gradient `G` of `W`, the factors get `∂B = s · G·Aᵀ` and `∂A = s · Bᵀ·G`. The optimizer
  updates the factors and the head, then `W` is computed again from `W₀`. Memory for activations is the same as in a full
  run, and optimizer state is smaller.
- **Optimizer groups.** The factors are in the `decay` group. `backbone_lr_scale` and `backbone_layer_decay` do not
  scale them, because these keys go by names under `backbone.`.
- **EMA** averages `A` and `B` and not their product. The averaged model is therefore exactly `W₀` plus one low-rank
  update, which the adapter file can hold.
- **Files.** `last.folo` and `best.folo` hold merged weights and open like those of any run. Checkpoints also have the
  factors and `W₀` (`lora.*`, FORMAT.md), so a resume is bit-exact and does not need the pretrained file.
  `best.lora.folo` has only the averaged factors, the head and BatchNorm layers that trained.
  `Detector::open_with_lora(base, adapter)` makes the tensors of `best.folo` out of it and the pretrained file, bit for bit.

A LoRA run does not work with `gauge_norm`, which rescales the pretrained weights, or on several devices. It fails if the
weights file leaves a part of the frozen model unfilled.

## 9. Inference

### 9.1 Fusion
Fuse each Conv's BN into its conv, in f32: `k = γ / sqrt(running_var + eps)`, `W' = W · k` (per output channel) and
`b' = β − running_mean · k`. The head `Conv2d`s are unchanged. Then optionally cast to f16 (FORMAT.md export).
Fused inference must match unfused eval-mode inference to `1e-4` relative on the decoded output (f32).

Half precision (`Predictor::new_f16`, `folo predict --half`): the fused model is converted to f16 and runs with f16
weights and activations on a GPU with `shader-f16`; every GEMM, convolution, reduction and softmax accumulates in
f32, the letterbox writes the f16 input, and the head decode (DFL softmax, sigmoid, boxes) runs in f32 on the f16
outputs. Its mAP must be within 0.002 of the f32 model's (docs/BENCHMARKS.md), with and without tensor cores
(`--tensor-cores`, docs/GPU.md).

Inside a `Predictor` (or after `FoloModel::set_forward_plans(true)`), a fused eval-mode GPU forward under
`no_grad`, and the device side of candidate-first prediction (§9.5; keyed also by `conf` and DFL fusion), is
recorded at the second call of an input shape (and head mode) and replayed from the third, with the same bits
(forward plans, docs/GPU.md); any change to the model's tensors retires the plan. A plan does not see the
layers' settings (activation, stride, `residual`, SPPF `k`), so a model on its own has plans off; turn them off
before changing one. `FOLO_GPU_NO_PLAN=1` turns them off for the process.

### 9.2 Letterbox
For an `h0 × w0` image and target `S` (default `imgsz = 640`): `r = min(S / h0, S / w0)` (upscaling allowed),
`nw = clamp(round(w0 · r), 1, S)`, `nh = clamp(round(h0 · r), 1, S)`, bilinear resize, then pad with gray `114` to:
- **square** (validation; batches of mixed canvases; prediction with `rect` off): `S × S`;
- **rect** (prediction, the default): the smallest size `≥ (nh, nw)` whose sides are multiples of 32
  (`dw = (S − nw) mod 32`, `dh = (S − nh) mod 32`). A batch (`Predictor::predict_batch`) whose images all get the
  same such canvas runs on it, so every image gets the input single-image prediction gives it (the same boxes on
  the CPU; on a GPU a kernel may sum in another order at another batch size, last bits). Until 2026-11-13 such
  batches were padded square, which moved scores and boxes slightly, in the third digit. A batch of mixed canvases
  is padded square (one pass per canvas measured slower on the CPU).

Padding is split `left = floor(dw / 2)`, `right = dw − left` (same for top/bottom). This is the same resize and
pad as §8.6. Predicted boxes map back with the per-axis ratios, `x = (x' − left) · w0 / nw` and
`y = (y' − top) · h0 / nh`, then are clipped to `[0, w0] × [0, h0]`.

The resize (`folo_data::resize`, used by training, `val`, `predict`, the server and the browser) aligns pixel
centres (`src = (dst + 0.5) · scale − 0.5`) with 11-bit fixed-point weights, and when an axis shrinks by 2× or more
it first averages `fx × fy` blocks, `fx = max(1, floor(w0 / nw))` and `fy = max(1, floor(h0 / nh))` (an integer box
filter), then resamples bilinearly. So a 1920×1080 frame at 640 is an exact 3×3 block average. The average of a block is
rounded to a whole number, halves up, before the bilinear step. Incomplete blocks at the right and bottom edge average
only the pixels they have. The scale still comes from the original size: `w0 / (fx · nw)` across and `h0 / (fy · nh)`
down, not from the number of blocks. A `src` position outside the image, which enlarging needs, takes the nearest edge
pixel. The weights are rounded to the nearest 1/2048. The bilinear result is rounded once at the end, halves up, not
after each direction.

Another runtime fed by an ONNX export should resize the same way: PIL's antialiased `BILINEAR` gives the same boxes on
1080p frames but scores up to 0.15 apart, and OpenCV's `INTER_LINEAR` (no prefilter) aliases on large reductions.

### 9.3 Post-processing (NMS)
| | predict | val |
|---|---|---|
| `conf` | 0.25 | 0.001 |
| `iou` | 0.7 | 0.7 |
| `max_det` | 300 | 300 |
| multi-label | no: one class per anchor, its argmax | yes: every (anchor, class) pair with score > conf |
| class-agnostic | no | no |

From the `[A, 4 + nc]` decode, keep the candidates whose score is `> conf`, sort by score (descending, ties by anchor
index then class), keep at most 30000, run greedy class-aware NMS (a candidate is suppressed when a kept box of the
same class has plain IoU `> iou`; opt-in `NmsConfig.nms_kind`, serialized in JSON as
`"nms_kind": {"kind": "diou" | "soft_linear" | "soft_gaussian", ...}`, also supports `diou` DIoU-NMS
`IoU − ρ²/c² > iou`, `soft_linear` Linear Soft-NMS `score *= 1 − IoU` when `IoU > iou`, and `soft_gaussian` Gaussian
Soft-NMS `score *= exp(−IoU² / sigma)` when `IoU > 0`, default `sigma = 0.5`, requiring finite `sigma > 0`, dropping
once `score <= conf`; Soft-NMS skips score-rescoring rules, gives `sebf` only the survivor's own box, and `validate`
rejects combining Soft-NMS with score rules or `sebf` box fusion while still allowing `vote` and `dfl` fusion), keep
the first `max_det`, then map boxes back (§9.2). Output per image:
`[x1, y1, x2, y2, score, class]`, sorted by score.

### 9.4 Box fusion (opt-in)
Off by default (`NmsConfig::fusion = none`; every published number is without it). `folo val` / `folo predict`
`--fusion vote|dfl|sebf|w2 [--fusion-iou 0.75]` refine each box NMS keeps from the candidates it suppressed
(`crates/folo-vision/src/fusion/mod.rs`). Scores, classes, which candidates are kept and their order stay NMS's; only the
four edges move.

**Cluster.** For a kept candidate `k`, `C(k)` is every candidate `j` that entered NMS (score `> conf`, class filter,
the 30000 cap) with `class_j = class_k` (any class with `agnostic`) and `IoU(b_k, b_j) >= fusion_iou`, computed in
f32 as NMS computes it; `k ∈ C(k)`.

For large clusters the CPU implementation uses ordered bit masks to skip candidates whose projections
cannot overlap enough on either axis. It checks the remaining pairs with the same f32 IoU in original candidate
order. Exclusive fusion groups candidates by NMS owner once. Greedy repulsion caches the best remaining box in
each group of 64, with ties resolved in the same order as a full scan.

**Fused edge.** For each side `e ∈ {x1, y1, x2, y2}`, with member weights `w_{j,e}`:

    x̂_{k,e} = Σ_{j ∈ C(k), w_{j,e} > 0} w_{j,e} · x_{j,e}  /  Σ_{j ∈ C(k), w_{j,e} > 0} w_{j,e}

summed in f64 in candidate order (anchor, then class), rounded to f32; a side with no positive weight keeps `x_{k,e}`.

- `vote` (score-weighted box voting): `w_{j,e} = score_j`.
- `dfl` (DFL evidence fusion): `w_{j,e} = score_j · π_{j,e}`, the member's precision on that side, read from its DFL
  distribution (§6.4, `reg_max = R = 16` bins of `stride` pixels). With `p_i = softmax(logits_{j,e})_i`,
  `μ = Σ_i p_i · i`, `σ² = Σ_i p_i · i² − μ²` (bins²) and `f = μ − ⌊μ⌋`:

      π_{j,e} = 1 / ( s_j² · ( max(σ² − f·(1 − f), 0) + ε ) ),   ε = 0.1 bins²,  s_j = the anchor's stride

  `f·(1 − f)` is the variance DFL's own two-bin target has for a distance `f` of the way between two bins (§7.4), so
  a perfectly certain side between bins has excess variance 0, like one on a bin; `s_j²` converts bins² to pixels², so
  across pyramid levels a stride-8 member is trusted 16 times a stride-32 member with the same distribution. An
  anchor near an object's left edge typically knows that edge sharply and the far edge vaguely, so its left edge
  counts for more than its right. There is no censoring guard: a side piled on bin `R − 1` (or 0) has `σ² ≈ 0` and
  the highest precision `1 / (s² · ε)`, like any certain side (a guard was measured and changed nothing; such
  sides are rare, docs/notes/hill/r3-fusion.md).

**Ties and edge cases.** Membership is `>=` on the f32 IoU (a member at exactly `fusion_iou` is in). A member side whose
weight is not `> 0` (a zero score, a NaN, a zero precision) or whose edge is not finite is left out of that side's
sums. Sums run in candidate
order, so the result does not depend on threads or on other classes' candidates, and identical inputs give
identical boxes.

**Where the moments come from.** On the CPU, from the logits, in f32, with the same accumulation as the decode's
expectation (the mean is the decoded distance bit for bit). On a GPU, the device computes `Σ p_i · i` and
`Σ p_i · i²` per anchor and side (`HeadOutput::moments_on_device`, `[B, 8, A]`, an eighth of the logits) and the host
takes `σ² = max(m₂ − μ², 0)`; the full decode, the CPU candidate path and the device candidate path give the same
detections up to that float rounding. Callers with boxes but no logits (`nms_detections`, `Predictor::finish` as
folo-wasm uses it) weigh every side alike, which is `vote`. The NMS-free `o2o` selection has no clusters and ignores
`fusion`. ONNX export does not include it.

**Chosen how.** Hill-climb 3's lane `fusion` (docs/notes/hill/r3-fusion.md) compared hard-NMS settings, Soft-NMS,
Matrix NMS, per-level score offsets, DFL temperature and windowed expectations, box voting variants, lattice pooling
of the distributions and this fusion on 5000 seeded train2017 images (`folo-n-coco`, `folo-n-coco-v2`
and `folo-s-coco`), then read val2017
once. The best combination for COCO AP is `--fusion dfl --iou 0.65 --max-det 1000` (`fusion_iou` 0.75). On
val2017 it adds +0.0043 (folo-n-coco), +0.0034 (folo-n-coco-v2) and +0.0025 (folo-s-coco) AP over §9.3, of which
voting alone gives most; the DFL weights add +0.0003 to +0.0010 over voting (paired bootstrap intervals in the note).
Cost per image at batch 1: ~0.01–0.15 ms on the CPU (conf 0.25 / 0.001), ~0.3 ms on a GPU (the moments readback).

**Consensus score (opt-in).** Off by default (`NmsConfig::score = none`; every published number is without it).
`folo val` / `folo predict` `--score consensus` build a cluster of their own for the score: the one-to-many head
trains several anchors per object, so a real object tends to light up several candidates that agree, and NMS throws
that agreement away. For each kept candidate `k`, with `C(k)` the candidates of `k`'s **own class** (also under
`agnostic`) at IoU at least a **fixed** `τ = 0.75` (it does not follow `fusion_iou`, so this need not be the fusion's
cluster), on the boxes as NMS saw them (before any fusion):

    M_k  = Σ_{j ∈ C(k)} s_j
    s'_k = s_k · min(M_k / s_k, R)^a / R^a,      a = 0.5, R = 10

summed in f64 in candidate order, rounded to f32. `k` is always in its own cluster; a member whose score is not `> 0`
or whose box is not finite adds nothing, and a kept box that is not finite has no other member. The detections are
then sorted by `s'` (stable: ties stay in NMS's order). Boxes and classes do not change. `conf` and NMS act on the class
score, before this step. `max_det` cuts the sorted list after it. It works with and without `--fusion`.

**The score scale changes.** `s' ∈ [s / √10, s]`: a box whose cluster carries ten times its score keeps it, and a box
that fired alone is divided by 3.16. `conf` still filters the class score, so a box of score 0.50 passes `conf` 0.25
and can come back at 0.158. A threshold on the **returned** score means something else with this on, and that
includes `folo val`'s precision, recall, best-F1 confidence and confusion matrix. The cluster holds only the candidates above
`conf`, so the same box gets a different `s'` at `predict`'s `conf` 0.25 than at validation's 0.001; the gain below
was measured at validation's settings only. The NMS-free `o2o` selection has no clusters and ignores it. ONNX export,
the server, Studio and the wasm build do not offer it. It runs on the host in the one step every NMS path ends in, so
the CPU and GPU paths give the same output for the same candidates.

Measured on val2017 with the published weights (paired bootstrap over images, docs/notes/hill/r6-consensus.md):
folo-n v5 +0.0021 AP over §9.3 and +0.0019 on top of the fusion, folo-s +0.0012 and +0.0011. τ, a and R were fixed
before those runs, but τ 0.75 had itself been read on val2017, on folo-n v3 and on this same folo-s (where the τ 0.70
fixed in advance gave +0.0007, not significant). So the folo-s numbers are optimistic, and only the folo-n v5 ones are
on weights that played no part in the choice, on the same images.

**Exclusive Logit-Space Consensus (`--score elc`) and DFL-Precision Consensus (`--score dfl-consensus`, opt-in).**
Two scale-preserving successors to `--score consensus` that fix two flaws of the probability-space rule: (1) surviving
duplicate boxes can steal cluster mass from a higher-scoring kept box's suppressed candidates, and (2) multiplying a
high-confidence probability `s ≈ 0.90` by `√(M/s / 10)` amplifies its log-odds penalty by `1 / (1 − s) ≈ 10×`, which
caused `folo-s`'s `AP_L` to fall by 0.0035. Both rules restrict each kept box `k`'s cluster `C_excl(k)` to candidates
`j` of `k`'s own class with `IoU(b_k, b_j) >= 0.75` that were **exclusively owned** by `k` (the first kept box of `j`'s
class to suppress `j` in NMS, or `j = k` itself; under `agnostic` NMS, ownership is still computed class-locally) and
update log-odds in `f64` with a branch-safe sigmoid:

    M_excl,k     = Σ_{j ∈ C_excl(k)} s_j
    σ̄_bin,k      = (1/4) Σ_{e=0..4} ( (Σ_{j ∈ C_excl(k)} s_j · (max(σ²_{j,e} − f(1 − f), 0) + 0.1)^{-1}) / M_excl,k )^{-1/2}
    logit(s'_k)  = logit(clamp(s_k, 1e-6, 1 − 1e-6))
                   + 0.65 · ln(min(M_excl,k / s_k, 10) / 4.0)                          (`elc`)
                   − 0.60 · ln(max(σ̄_bin,k, 0.1) / 0.50)                               (added by `dfl-consensus`)

`dfl-consensus` reuses the exact DFL moments already computed for `--fusion dfl` (zero extra GPU readback) and falls
back cleanly to `elc` when callers provide boxes without DFL moments (`nms_detections`, `folo-wasm`). Because both
rules preserve the `[0, 1]` score scale, single-label prediction with `conf > 0.10` lowers pre-NMS candidate extraction
to `0.10` so nearby supporting anchors enter the cluster before filtering final calibrated scores by `score > conf`;
validation (`multi_label`, `conf = 0.001`) extracts at `conf` and re-ranks all kept boxes without post-filtering.
Every score rule sees at least 300 kept boxes, and the list is cut to `max_det` after it. So for one view, a smaller
`max_det` gives the first boxes of the default result. Augmented views are each cut this way before they are merged, so
there a small `max_det` can still give other or fewer boxes. Tiles give at least 300 boxes each to the merge
([docs/VISION.md](VISION.md#tiled-inference-sahi)).
With exclusive ownership demoting duplicates, keeping `--iou 0.70` (instead of `B*`'s `0.65`) recovers high-IoU boxes:
on a locked 50/50 val2017 dev/test split (1,000 paired bootstrap resamples), `--fusion dfl --iou 0.7 --max-det 1000`
with `--score elc` / `--score dfl-consensus` reaches **0.3758 / 0.3759** on `folo-n v5` (`+0.0058` over B0, `+0.0010`
over `B* + consensus`, `P(≤0) = 0.000`; held-out test `+0.0010 / +0.0008`, `P = 0.004 / 0.011`) and **0.4209 / 0.4214**
on `folo-s` (`+0.0048 / +0.0052` over B0, `+0.0012 / +0.0016` over `B* + consensus`, `P = 0.000 / 0.003`; held-out test
`+0.0011 / +0.0013`, `P = 0.000 / 0.020`), lifting `folo-s` `AP_L` to `0.5882` (`+0.0043` over `B* + consensus`) and
cutting `predict` (`conf = 0.25`) 10-bin ECE from `0.209 / 0.171` (B0) to `0.145 / 0.110` while raising `F1@50` and
`F1@75`. (`elc` requires no DFL moments and improves every size bucket S/M/L; `dfl-consensus` trades ~0.002 `AP_S` for
higher `AP_L`, F1 and calibration.)

**DFL Entropy Consensus with Greedy Log-Survival Soft Repulsion (`--score dfl-repulse`, opt-in).**
A scale-preserving successor to `--score dfl-consensus` developed strictly on 5,000 `train2017` images (`train-dev`,
both `folo-n-coco-v5` and `folo-s-coco`) and frozen before a single locked `val2017` run. It upgrades three parts of
the calibrated scoring formula while keeping the exact same `[0, 1]` probability scale, class-local exclusive NMS
ownership `C_excl(k)`, and `CALIBRATED_PRE_CONF = 0.10` single-label extraction:

    M_{q,k}  = Σ_{j ∈ C_excl(k)} s_j^{1.5}                                          (q = 1.5, j = k included)
    H̄_k      = (Σ_{j ∈ C_excl(k)} s_j · H_j) / (Σ s_j),  H_j = (1/4) Σ_{e=0..4} H(p_{j,e})
    f_cross  = (Σ_{j ∈ C_excl(k), stride_j ≠ stride_k} s_j) / (Σ s_j)
    z_k^(0)  = logit(clamp(s_k, 1e-6, 1 − 1e-6))
               + 0.70 · ln(min(M_{q,k} / s_k^{1.5}, 10) / 3.0)
               − 0.55 · (H̄_k − 1.5)
               + 0.30 · f_cross

1. **Power-weighted exclusive support (`q = 1.5`)** sharpens the contrast between crisp high-confidence clusters and
   diffuse low-confidence tails.
2. **DFL Shannon entropy (`H̄_k`, in nats)** replaces excess-variance `bin_precision` with the 4-side mean entropy of the
   DFL bin softmax (a single pass on CPU and a single extra channel packed with the moments on GPU, `[B, 9, A]`),
   measuring localization sharpness without the small-box variance skew.
3. **Cross-stride agreement (`f_cross`)** rewards clusters whose supporting anchors span more than one FPN pyramid
   level (P3/P4/P5) — a strong indicator of a true object rather than single-scale background clutter.
4. **Greedy sequential log-survival soft repulsion on output boxes (`b̂_k`):** within each class `c` (also class-local
   under `agnostic` NMS), repeatedly freeze the active box `m` with the highest current logit `z_m` (ties to earlier
   NMS position) and dampen every remaining active box `u` of class `c` with `o = IoU(b̂_m, b̂_u) > 0` by
   `z_u += 2.5 · ln(max(1 − o^4, 1e-4))`, then return `sigmoid(z)` sorted descending. Because repulsion runs on the
   **fused** boxes in **greedy sequential** order, a dampened duplicate's logit drops below nearby true crowd objects
   before it can falsely repel them — allowing a higher NMS threshold (`--iou 0.75` instead of `0.70`) to recover
   crowded true positives while cleanly demoting near-duplicates.

Callers without DFL logits or anchor strides (`nms_detections`, `folo-wasm`) gracefully omit the entropy and/or stride
terms. `o2o` ignores `--score`. On a locked 5,000-image held-out COCO `val2017` evaluation (pycocotools-exact, 1,000
paired image bootstrap resamples, seed 0), `--fusion dfl --score dfl-repulse --iou 0.75 --max-det 1000` achieves:

- **Legacy `folo-n-coco-v5`**: **0.37678 AP** (`AP50 0.53487`, `AP_S 0.18726`, `AP_M 0.41123`, `AP_L 0.54690`, `AR100 0.59950`):
  **+0.00671 AP** over `B0` (`0.37008`, 95% CI `[+0.00559, +0.00774]`, `P(≤0) = 0.0000`) and **+0.00087 AP** over
  `B70 + dfl + dfl-consensus` (`0.37591`, 95% CI `[+0.00034, +0.00141]`, `P(≤0) = 0.0010`), lifting every size bucket
  S/M/L (matching the `train-dev` gain of `+0.00086` AP within `0.00001`).
- **Legacy `folo-s-coco`**: **0.42202 AP** (`AP50 0.58759`, `AP_S 0.23517`, `AP_M 0.46475`, `AP_L 0.58841`, `AR100 0.63365`):
  **+0.00586 AP** over `B0` (`0.41616`, 95% CI `[+0.00499, +0.00676]`, `P(≤0) = 0.0000`) and **+0.00067 AP** over
  `B70 + dfl + dfl-consensus` (`0.42135`, 95% CI `[+0.00033, +0.00121]`, `P(≤0) = 0.0000`), beating or matching SOTA
  on every size bucket S/M/L.

**Student-t Exclusive Box Fusion (`--fusion sebf`) and Confidence-Gated Repulsion (`--score dfl-cgr`, opt-in).**
Developed strictly on the 5,000-image `train2017` `train-dev` split (both `folo-n-coco-v5` and `folo-s-coco`, zero
`val2017` peeking) and frozen before one locked `val2017` evaluation, requiring zero extra GPU readbacks beyond
`--fusion dfl --score dfl-repulse`:

- **`--fusion sebf` (Student-t Exclusive Box Fusion):** restricts each kept box `k`'s fusion cluster to candidates
  `j` of `k`'s class (any class with `agnostic`, matching `vote` and `dfl`) with `IoU(b_k, b_j) >= fusion_iou` that
  are **exclusively owned** by `k` in NMS (preventing crowded neighbors from contaminating `k`'s edges), weights each
  member edge by
  `w_{j,e}^(0) = s_j · IoU(b_k, b_j)^4 · π_{j,e}` (`IoU^4` down-weights borderline overlaps smoothly), computes the
  initial weighted mean `b̂_k^(1)`, and executes one Student-t (`ν = 3`) IRLS outlier-rejection pass per side with
  re-evaluated affinity `o_j^(1) = IoU(b̂_k^(1), b_j)` (`max(o_k^(1), 1)` for `j = k`):
  ```
  τ_e       = c_rel · max(side_len(b̂_k^(1)), 1.0)    (c_rel = 0.03; width for x1/x2, height for y1/y2)
  ṽ_{j,e}   = max(1 / π_{j,e}, τ_e²)                 (τ_e² when no per-side precisions are supplied)
  w_{j,e}^(1) = s_j · (o_j^(1))^4 · π_{j,e} · (ν + 1) / (ν + (x_{j,e} − b̂_{k,e}^(1))² / ṽ_{j,e})
  b̂_{k,e}^(2) = Σ w_{j,e}^(1) · x_{j,e} / Σ w_{j,e}^(1)
  ```
  summed in `f64` in candidate order (falling back to `b̂_k^(1)` if an edge inverts; bit-exact across CPU and GPU
  candidate-first paths).
- **`--fusion w2` (`BoxFusion::W2`, Wasserstein-2 Gaussian Box Barycenter, `fusion/wasserstein.rs`):** models each
  candidate detection in `k`'s NMS-owned cluster as an axis-aligned 2-D Gaussian
  `N((cx, cy), diag(w²/12, h²/12))` with `σ_x = w / √12`, `σ_y = h / √12`, and computes the exact closed-form
  2-Wasserstein Fréchet barycenter minimizing `Σ_i α_i · W₂²(G*, G_i)`:
  ```
  cx* = Σ α_{x,i} · cx_i,    σ_x* = Σ α_{x,i} · σ_{x,i},    w* = √12 · σ_x*
  cy* = Σ α_{y,i} · cy_i,    σ_y* = Σ α_{y,i} · σ_{y,i},    h* = √12 · σ_y*
  ```
  weighted per axis by `s_i · exp(−W₂(b_k, b_i) / max(√area(b_k), 1.0))` times the harmonic mean of the axis's two DFL
  edge precisions `2·π_lo·π_hi / (π_lo + π_hi)` when DFL side precisions are available. Standalone helpers (`GaussianBox`,
  `w2_squared_distance`, `w2_distance`, `w2_barycenter`, `w2_barycenter_precision`, `fuse_boxes_w2`) are also exposed
  under `folo_vision::fusion::wasserstein`.
- **`--score dfl-cgr` / `--score dfl-cgr-diou` (Confidence-Gated Repulsion):** keeps `dfl-repulse`'s calibrated initial logit `z_k^(0)` and
  greedy sequential order on output boxes `b̂_k`, but gates each suppressor `m`'s overlap survival factor by its
  current confidence `p_m = sigmoid(z_m)` raised to `ψ = 0.25` with `γ = 3.0`:
  ```
  z_u += 3.0 · ln(max(1 − p_m^{0.25} · overlap(b̂_m, b̂_u)^4, 1e-4))
  ```
  where `overlap` is `IoU(b̂_m, b̂_u)` for `dfl-cgr` and `max(0, DIoU(b̂_m, b̂_u))` for `dfl-cgr-diou` (preserving distinct
  nearby box centers in dense scenes). Uncertain boxes (`p_m` small) no longer falsely repel nearby true detections in
  crowds, allowing `--iou 0.78` to recover additional crowded true positives while crisp confident boxes strongly
  suppress near-duplicates.
- **`--score dfl-loop`** starts from the same calibrated logits. Each kept box exchanges support and duplicate
  penalties with up to eight same-class neighbors on the final geometry. Four synchronous rounds update the logits,
  with the original evidence reintroduced every round. This changes scores and their order, leaving box coordinates
  to the selected fusion rule. See the [equations, depth comparison and COCO measurements](notes/loop-decoder.md).
- **`--score dfl-rank`** adds a 12-unit SiLU readout and a linear skip to the frozen loop scores.
  It uses DFL uncertainty, proposal scatter, same-class shape agreement and ambiguity between
  overlapping labels. Up to 24 senders contribute. Missing DFL entropy or stride data leaves the
  loop scores unchanged. The built-in weights were fit on COCO train2017 with FOLO-n v6. Use
  `--fusion sebf --iou 0.78 --max-det 1000` to reproduce 0.39383 COCO val2017 AP at 640.
  Custom 25-feature base or 27-feature IoU-aware readout tables trained with
  `bench/fusion/train_rank.py` (`--json` / `.json`) can be loaded at runtime via
  `LoadedRankTable::from_file` / `--rank-table FILE` (`NmsConfig::rank_table`). A 27-feature
  IoU-aware table appends `(kept_iou_logit, cluster_mean_iou_logit)` from the detector's
  `iou_head` and requires `--iou-alpha 0.0` so pre-NMS scores are not double-fused.
  See the [training, equations and validation breakdown](notes/rank-decoder.md) and
  measure the effect on your own data before selecting a threshold.

On the single locked 5,000-image COCO `val2017` evaluation (pycocotools-exact, 1,000 paired image bootstrap resamples,
seed 0), `--fusion sebf --score dfl-cgr --iou 0.78 --max-det 1000` achieves:

- **Legacy `folo-n-coco-v5`**: **0.37764 AP** (`AP50 0.53234`, `AP75 0.40854`, `AP_S 0.1889`, `AP_M 0.4128`, `AP_L 0.5477`,
  `AR100 0.60472`): **+0.00756 AP** over `B0` (`0.37008`, 95% CI `[+0.00649, +0.00850]`, `P(≤0) = 0.0000`) and
  **+0.00086 AP** over `dfl + dfl-repulse` (`0.37678`, 95% CI `[+0.00057, +0.00120]`, `P(≤0) = 0.0000`), lifting
  `AP75` by `+0.00267` and every size bucket S/M/L.
- **Legacy `folo-s-coco`**: **0.42263 AP** (`AP50 0.58569`, `AP75 0.46014`, `AP_S 0.2367`, `AP_M 0.4657`, `AP_L 0.5882`,
  `AR100 0.63883`): **+0.00647 AP** over `B0` (`0.41616`, 95% CI `[+0.00565, +0.00736]`, `P(≤0) = 0.0000`) and
  **+0.00061 AP** over `dfl + dfl-repulse` (`0.42202`, 95% CI `[+0.00032, +0.00092]`, `P(≤0) = 0.0000`), lifting
  `AP75` by `+0.00166` and `AR100` by `+0.00518`.

**Paired views.** With `--paired-imgsz`, post-process each view independently
and match the top 128 detections per view in original-image coordinates. The
two endpoints must select each other in the same class. Geometry is interpolated
independently by axis, with the larger view favored for short dimensions. The
[paired-view equations](notes/paired-views.md) define the confidence vote, how
single-view detections are retained and how the final cutoff is applied.

**One view with RGB adjustment.** [`--refine-edges`](notes/box-edges.md)
uses a shared predictor over strips sampled along the four sides of each
retained box. It changes coordinates after NMS while preserving the ranking.
It runs on the host and is disabled by default. Optional scale gating via
`edge_max_area_frac` (`--edge-max-area-frac FRAC` in `(0, 1]`) leaves any box
whose clamped area exceeds `FRAC` of the active image area untouched so large
objects are preserved while small and medium boxes receive edge refinement.
Custom per-model Box-Edges v1 JSON tables exported by `bench/fusion/train_edges.py --json`
can be loaded at runtime via `LoadedEdgeTable::from_json_file` / `--edge-table FILE`
(`PredictConfig::edge_table`, `ValConfig::edge_table`; requires `--refine-edges`).

**Four views.** With `--pyramid-sizes`, match all six pairs across
four square passes. Merge the strongest reciprocal links first, skipping
any join that would put two detections from the same pass in one group.
The expected size on each canvas controls the confidence contribution
and the two coordinate weights. Two more rounds downweight boxes that
agree poorly with the current estimate. The [four-view equations](notes/pyramid-views.md)
give the complete rule, including what happens to unmatched detections.

The optional [four-view refinement](notes/pyramid-readout.md) reads the
top 128 merged candidates before the final confidence filter. A small
network adjusts confidence using group agreement and nearby proposals.
A second network shared by the four sides moves each edge by at most
one sixteenth of the corresponding box dimension. Both read the same
frozen set of boxes.

With [`--adaptive-pyramid`](notes/pyramid-readout.md#selective-fourth-view), the detector uses the first two views
to decide whether to run the largest pass. The first three always run. On an
early exit the missing view has zero weight in the consensus. The same
learned score and edge corrections apply in both cases.

[`--adaptive-pair`](notes/pyramid-readout.md#choosing-the-second-view)
uses two views. The smallest image determines which of three larger
scales to run. Only the two observed scales count toward agreement,
including when one of them yields no matching box. Refinement keeps
the original scale indices and treats the two skipped inputs as absent.

### 9.5 Candidate-first evaluation
Single-label prediction needs a box only for the anchors whose best class scores `> conf` (tens per image at
`conf = 0.25`; `o2o`: at most `max_det` of them, the best by score then anchor, at any `conf`), and §6.1's box and
class branches are independent functions of the same level feature. So an implementation may run the class
branches densely, take the candidates straight from each level's class map (§9.3's extraction), and evaluate the
box branch (`conv0`, `conv1`, `out`, then §6.4's decode) only at the candidates: `out` and `conv1` at the
candidate's pixel, `conv0` on that pixel's 3×3 receptive field (zero padding at the map border is `conv1`'s, as in
the dense branch). The detections are the dense path's when every conv gives each evaluated output the value the
dense conv gives it. FOLO's CPU path (fused f32 models in eval mode, single-label: `Predictor`,
`FoloModel::predict_detections`) does so bit for bit: its 3×3 box convs run Winograd F(2×2, 3×3) over the list of
2×2 output tiles that hold a needed site, where each output reads only its own 3×3 window, and the 1×1 `out` runs
the dense GEMM over the sites' columns. FOLO's GPU path (fused models in eval mode, f32 or f16, single-label)
does so bit for bit too: a class pass lists each image's candidates and the pixels of their 3×3 windows into
fixed-capacity lists on the device, the 3×3 box convs run the dense implicit GEMM (regular or tensor-core) with
one column per listed pixel and the dense conv's split-K chunks, `out` runs the dense GEMM over the candidates'
columns, and one decode appends the boxes to one record list per image, read back once; an image with more
candidates on a level than the list holds (1024, 512, 512 for P3, P4, P5) takes the dense head instead (where
`candidates_on_device` gathers only the surviving candidate columns when `total_cands <= B · A / 4` before computing
DFL stats, avoiding full `[B, 8|9, A]` downloads). The dense
raw outputs (§6.3, `HeadOutput`) are not made on these paths; training, validation (multi-label at
`conf = 0.001`, where GPU DFL stats readback is deferred to the post-processing thread so forward passes do not stall),
export and every other consumer of them use the dense forward. Box fusion and DFL scoring (§9.4) are served as on
the dense path: `vote` needs only the boxes and scores, and `dfl` / `sebf` / `dfl-consensus` / `dfl-repulse` / `dfl-cgr` take each
candidate's side moments and/or Shannon entropy from its own box logits, which are the dense logits bit for bit, with
the dense path's functions: on the CPU in a single softmax pass per candidate; on a GPU via inline stats packing inside
the single-pass site decode (`folo_gpu::detect_decode_sites_with_stats` / `folo_gpu::detect_decode_sites_with_iou_stats`,
appending the requested DFL side moments and/or entropy words directly to each candidate record in **one** readback buffer,
eliminating separate `cat` / `dfl_stats` dispatches). A separate `dfl_stats` pass (`pack_site_records`, reading `out`,
the per-level site lists, and storage-bounded per-level stats tensors) is used only as a fallback when the wider inline
record buffer exceeds the adapter's storage-buffer binding limit or inline stats are unavailable (such as the `fdr_loops == 1`
IoU-head path). With forward plans on (§9.1), the GPU path from the input to the packed candidate record buffer is one
recorded plan; the single readback follows the replay.

For the optional FOLO v2 IoU head, the GPU first screens class probabilities with a
conservative lower bound derived from the final confidence floor. The default geometric
mean uses a bound just below the square of that floor. The site decoder then fuses the
class and quality scores, applies the strict extraction floor and decodes only surviving
boxes. It selects the first maximum of the computed scores, including when adjacent
logits change order after rounding. Dense GPU prediction
and the WebGPU detector share the same score and box arithmetic. Without DFL statistics
the result uses seven 32-bit words per slot and two header words per image. A level that
overflows its slots or a device without the six storage bindings uses the dense path.
Quality heads use the reference score calculation for inclusive cutoffs (which may
equal exact validation scores), non-default exponents, multi-label output, soft or
matrix suppression on one-to-many heads, and cutoffs at or below the square root of
the smallest positive normal float. One-to-many output filters the compact records
by class and per-class threshold before returning candidates, including their parallel
DFL evidence. For one-to-one heads, top-k selection applies the class filter before its cut
and the per-class thresholds after it (§6.6).

Run `cargo bench -p folo-vision --bench candidates -- --iou-replay` to time a 256×256
four-class predictor with seeded weights on a GPU.

### 9.6 int8 inference (opt-in, CPU)
Post-training quantisation of the backbone and neck for both FOLO v1 (`folo-*`, layers 0–22) and FOLO v2 (`folo2-*`,
`model/quant/walk/v2.rs`, `model/quant/exec/v2.rs`, including direct `u8` `SPD(2×2)` stem packing and zero-copy C4
`space_to_depth_2x2` on `P2 → P3`, keeping `FullPadGate` / `BirkhoffNeckMix` and the head in `f32`); the head (§6,
§11.4) always stays `f32`. Opt-in: `folo quantize` calibrates a fused `f32` model and stores the ranges with the
weights (`folo.quant`, docs/FORMAT.md), and `folo val` / `folo predict --precision int8` (or `FoloModel::set_int8` /
`FoloV2Model::set_int8`) run it on the CPU. GPU forwards, training, export and the `f32` default are unchanged.

- **Schema versions (`version: 1` and `version: 2`).** `folo quantize` writes `version: 2` (`VERSION_V2`): per-channel
  C4 activation grids (`channel_ranges`), per-part concat scale decoupling, direct `u8` stem (`u8_stem: true`), and
  sensitivity-selected `f32_convs` (`Calibration::with_sensitivity_f32` / `SensitivityPolicy::default()`). Readers accept `1..=2` (missing `version` defaults to `1`; any
  version outside `1..=2` is rejected). In either version, `channel_ranges` is used whenever present for a boundary
  (missing entries fall back to per-tensor `ranges`) and `u8_stem` (default `false` when absent) controls the direct
  `u8` stem; only per-part concat scale decoupling is gated on `version >= 2`.
- **Boundaries.** An activation is quantised where a layer writes it: each conv's output after its activation (and
  after the residual add of a bottleneck, PSA `proj` and `ffn2`, which the conv's epilogue does), the stem's output,
  and the input of each attention `proj` (`o + pe(v)`). Each boundary has affine u8 grids
  `x ≈ scale · (q − zero)`, `q ∈ [0, 255]`, per channel when `channel_ranges` has an entry for that boundary (else
  uniform across channels from its required per-tensor `ranges` entry), from each calibrated range `[lo, hi]` widened
  to hold 0: `scale = max((hi − lo) / 255, 1e-8)`, `zero = round(−lo / scale)` clamped to `[0, 255]`. Concatenation,
  split (channel slices on 4-channel C4 groups), max pooling and nearest upsampling keep their input's grids (exact on
  codes). The attention's `qkv` conv writes `f32`; the attention products, softmax and the depthwise `pe` run in `f32`.
  P3, P4 and P5 are dequantised for the head.
- **Direct `u8` stem (`q8::stem_u8`).** When `u8_stem` is `true`, `backbone.stem` is not in `f32_convs`, and its
  geometry and inputs are eligible (`stem_int8_able`: non-empty batch, fused, dense, undilated 3-channel conv with
  SiLU or identity, weights shaped `[out_channels, 3, k, k]` and optional bias `[out_channels]`, `out_channels` a
  positive multiple of 4, `1 ≤ k ≤ 15`, `1 ≤ stride ≤ 64`, `padding ≤ 4096`, and a kernel fitting the padded input
  with valid output dimensions), the stem runs directly on packed `[R, G, B, 0]` `u32` pixels (`scale = 1/255`,
  `zero = 0`, with `1/255` folded into the per-output-channel s8 weight scales) in L1-resident row strips
  (`folo_core::cpu::q8::stem_u8`) straight into C4 `u8` codes. `Predictor` pairs this with `Letterbox::apply_rgb0_u8`
  and `features_rgb0_u8` to avoid materialising an `f32` image; direct `f32` tensor forwards pack into `[R, G, B, 0]`
  via `q8::pack_f32_to_rgb0_u8`. When `u8_stem` is `false` or the stem is ineligible / listed in `f32_convs`, the stem
  runs in `f32` and quantises its output.
- **Weights.** Per output channel, symmetric s8: the input grids' scales are folded into the weight columns
  first (`w'[o, c, ·] = w[o, c, ·] · scale(c)`), then `s_o = max|w'[o]| / 127` (or `1.0` for an all-zero row) and
  `q = round(w' / s_o)` (ties away from zero), clamped to `±127`. In `version: 2`, a conv over concatenated parts
  whose per-part max activation scales differ by more than `1.5×` (`q8::should_decouple_parts`) quantises and
  accumulates each part's `K`-slice independently (preserving 7-bit weight precision across mismatched branches) before
  summing the parts in `f32`; otherwise all parts share one weight scale per output channel. Each part's input zero
  points become one constant per output channel, `corr[o] = Σ q[o, c, ky, kx] · zero(c)`, and zero padding uses each
  channel's zero point, so it is exact.
- **Conv.** `acc[o] = Σ q · u` in i32 (u8 × s8; exact: no product or partial sum saturates), then
  `y = fma(acc − corr, s_o, bias)` (or per-part FMA accumulation into `0.0` followed by `+ bias` when decoupled),
  bit-exact minimax SiLU (`q8::silu_q8`, docs/CORE.md) when the conv uses SiLU (else identity), the residual via FMA
  (`fma(u_r − zero_r(o), scale_r(o), y)`) if any, and the per-channel output code
  `clamp(round_half_even(clamp(y / scale_out(o), −512, 512)) + zero_out(o), 0, 255)` (multiplying by the `f32`
  reciprocal of `scale_out(o)`). Every step is `f32` arithmetic in a fixed order, so within each arithmetic model
  (native FMA on x86-64/AArch64; non-FMA mul+add on Wasm) the result does not depend on the SIMD width, kernel, or
  thread count.
- **Calibration.** The `f32` model runs on sample images (default: 512 training images, letterboxed as for
  validation) twice: the first pass records each boundary's per-tensor and per-channel minimum and maximum, the second
  a 2048-bin per-tensor histogram and 256-bin per-channel histograms between them. Each range is then the `p`, `1 − p`
  quantiles (default, `p = 10⁻⁴`), the minimum and maximum, or the histogram-edge range of least expected squared error
  (rounding `Δ²/12` inside, clipping outside).
- **Mixed precision.** A conv named in `f32_convs` (`folo quantize` / `calibrate_sample` selects these via
  `Calibration::with_sensitivity_f32` and `SensitivityPolicy::default()` — ranking eligible convs by folded-weight
  SQNR within a 5% MAC budget, keeping the head-facing `neck.out5.cv2` and atomically pairing residual bottleneck
  convs to avoid internal `u8 ↔ f32` round-trips; `calibrate` / `Calibrator::finish` leave it empty, and
  `with_p5_tail_f32` / `default_sensitivity_f32_convs` remain available for explicit P5-tail selection), or one the
  int8 kernel does not take (grouped, dilated, channels not a multiple of 4, a weight shaped other than its config
  says, a reduction `c · k²` over 2¹⁵, stride over 64, padding over 4096, a kernel larger than its padded input,
  buffer sizes that overflow, or a residual not on the output's shape, which `f32` broadcasts), runs in `f32` while
  keeping its output in deferred `f32` until an int8 consumer reads it. Conversely, an int8 conv whose downstream
  consumers all run in `f32` (such as `neck.out5.cv2` or a producer feeding an `f32` consumer) writes `QOut::F32`
  directly without a `u8` round-trip. The fake-quant reference mirrors the same `f32` weights and boundaries.
- **CPU.** `folo-core/src/cpu/q8/` dispatches at run time across:
  1. **512-bit ZMM AVX-512 VNNI** (`q8/vnni512/`, `avx512f + avx512bw + avx512vl + avx512vnni`, paired `8 × 48` / `4 × 48` / `4 × 24` microkernels + 16-lane SiLU; disabled by `FOLO_Q8_NO_AVX512`),
  2. **256-bit AVX-VNNI** (`vpdpbusd` + AVX2 + FMA),
  3. **256-bit AVX-512 VNNI VL** (`avx512vnni + avx512vl` + AVX2),
  4. **Exact AVX2** (`vpmaddwd` on sign-extended even/odd 16-bit pairs, no VNNI required),
  5. **Wasm SIMD128** (`q8/wasm_simd.rs`, `i32x4_dot_i16x8`), and
  6. **Portable scalar** fallback (also selectable via `FOLO_Q8_SCALAR`; `FOLO_Q8_NO_VNNI` disables VNNI paths).
  All paths produce the exact same `i32` accumulators and `f32` epilogue bits. On CPUs without hardware VNNI
  (`!q8::uses_vnni()`), `folo val` / `folo predict --precision int8` print a `note:` on stderr.

FOLO's implementation: folo-core's `cpu::q8` kernels (docs/CORE.md, int8 convs) under folo-vision's
`model::quant` (the graph walk — `walk/mod.rs` for v1 and `walk/v2.rs` for v2 — is shared by calibration, the int8
executor `exec/{mod,v2}.rs`, and a fake-quant reference that runs the same grids in `f32`). Historical `version: 1`
COCO val2017 measurement (per-tensor grids, `f32` stem, empty `f32_convs`, against the same weights in `f32` on the
CPU; paired bootstrap, 95% intervals): legacy `folo-n-coco-v4` loses 0.0019 AP (0.3559 → 0.3541, −0.0028 to −0.0010)
and legacy `folo-s-coco` 0.0025 (0.4162 → 0.4137, −0.0039 to −0.0014): docs/notes/hill/r5-cpuq8.md.

## 10. Verification plan

### 10.1 Block unit tests (folo-nn / folo-vision)
For each block, build it with the stated configuration, check the parameter count, run a forward on a zero input and
check the output shape:

| block | configuration | params |
|---|---|---:|
| Conv | 3→16, k3 s2, input 640×640 → output 16×320×320 | 464 |
| Bottleneck | 16→16, e=0.5 | 2,352 |
| Bottleneck | 32→32, e=1.0 | 18,560 |
| C3k | 64→64, n=2 | 45,568 |
| C3k2 | 32→64, n=1, c3k=no, e=0.25 | 6,640 |
| C3k2 | 64→64, n=2, c3k=no, e=0.5 | 31,168 |
| C3k2 | 128→128, n=1, c3k=yes, e=0.5 | 87,040 |
| SPPF | 256→256, k5 | 164,608 |
| Attention | C=128, heads=2 | 51,328 |
| C2PSA | 256, n=1 | 249,728 |
| C2PSA | 256, n=2 | 367,360 |

Every differentiable block also gets a finite-difference gradient check at a tiny size (for example 8 channels, 6×6,
batch 2, in train mode so BN uses batch statistics).

### 10.2 Whole-model tests
- For each scale and `nc ∈ {80, 4, 1}`: the total parameter count equals §4, and the per-layer counts equal the
  `params` column (a test helper sums `named_parameters()` by layer prefix).
- Named-tensor counts equal §4's table, and the first and last names in canonical order are
  `backbone.stem.conv.weight` and `head.cls.p5.out.bias`.
- Forward at 640×640 (folo-n, batch 1, eval) yields P3/P4/P5 features of shapes `64×80×80`, `128×40×40`,
  `256×20×20`, and raw outputs `box_raw [1, 64, 8400]`, `cls_raw [1, 80, 8400]`. At 320: 2100 anchors.
  Rectangular 384×640 (H × W) input: 5,040 anchors (48·80 + 24·40 + 12·20).
- A golden file of `(name, shape)` for folo-n (`nc = 80`), generated once from the implementation and reviewed
  against §5, guards against accidental renames.
- Priors: with the head output weights zeroed (a test helper), `cls_raw` equals the prior bias of §6.5 at every
  anchor and every decoded box is exactly 15 strides wide and tall (7.5 strides per side).

### 10.3 Assigner and loss tests (hand-built cases)
- One 100×100 px gt centred on a P3 cell: the candidates are exactly the anchor centres strictly inside it (all
  levels), at most 10 positives, `max t = u_max`.
- A 6×6 px gt: the enlargement to 16×16 gives it P3 candidates. Without enlargement it might have none.
- Two overlapping gts competing for an anchor: the larger-IoU gt wins; equal IoU, the lower index wins.
- DFL target `δ = 3.3`: weights 0.7 on bin 3 and 0.3 on bin 4; `δ = 15.2` is clamped to 14.99.
- CIoU of identical boxes ≈ 1 (exactly `1 −` the eps effects); disjoint boxes give a negative CIoU (assigner `u = 0`).
- An empty batch: `L_box = L_dfl = 0`, `L_cls = Σ softplus(cls_raw)` (with `tss = 1`).
- Loss scaling: for a batch whose unfloored target-score sum `Σ T` is at least 1, duplicating it (B → 2B, the same
  images) keeps the three reported items and doubles `L`. Below the floor `tss = 1` stays fixed: an all-background
  batch duplicated doubles the reported `cls` and quadruples `L`.

### 10.4 Training-loop tests
- Batching and schedule: for `N_train = 800`, `batch = 16`, `E = 30`: `nb = 50`, `accumulate = 4`,
  `spe = 13` (the last window of each epoch has 2 batches), `T = 390`, `W = 39` (`round(3 · 13)`; no floor by
  default). With `warmup_floor = 100` (configs written before the key) the floor applies and `W = 100`; on that
  schedule check the LR and momentum of every group at `t ∈ {0, 50, 99, 100, 389}`, that `lf(0) = 1` and
  `lf(389) = lrf`, and that `warmup_epochs = 0` gives `W = 0`.
- Short runs: the same data for `E = 10` (`T = 130`) gives `W = 39` and a short-run warning (with the 100 floor
  too: it is cut to `floor(0.3 · 130) = 39`). With the 100 floor, `E = 12` of `spe = 3` (`T = 36`) gives `W = 10`
  (no floor: 9), `T = 333` has floor 99 and `T = 334` the full 100. `close_mosaic = 10` closes mosaic for 10 epochs
  of 20 or 30, 6 of 12, 4 of 8 and none of 1.
- Accumulation never crosses an epoch boundary: after each epoch the gradient buffers are zero.
- A forward that produces NaN in a BN layer (inject it), followed by a valid batch: the BN running statistics,
  the EMA and eval-mode outputs stay finite, and no `step` event carries a non-finite value.
- A window whose batches are all non-finite (inject NaN) takes no optimizer step and leaves `t`, `optim.__step`,
  `sched.__step` and `ema.__updates` unchanged. A checkpoint written after it resumes to the same state as an
  uninterrupted run.
- Early stopping: with `patience = 2` and fitness `[0.1, 0.3, 0.2, 0.2]`, training stops after epoch 3
  (`best_epoch = 1`). A resume from the epoch-2 checkpoint stops at the same epoch.
- `auto` (rules 4 and 5) picks MuSGD at `lr0 = 0.01`, momentum 0.937 and `warmup_bias_lr = 0.1` for the run above,
  with step weights 0.5 / 0.5 under rule 5 (a run from scratch); `auto_rule = 3` picks AdamW at `lr0 = 0.00125` for
  `nc = 4`, 2000 images and 30 epochs.
- EMA: after one update `d = 0.9999 · (1 − e^{−1/2000}) ≈ 4.99825e-4`.
- **Overfit** (`#[ignore]`, about 1–2 min on CPU): folo-n at 320 px, 8 synthetic images, augmentation off, AdamW
  `lr0 = 0.002`, 300 steps, batch 8, no accumulation. The total loss must fall below 25% of its first value, and
  mAP@0.5 on the same 8 images must exceed 0.95.

### 10.5 Optional reference parity (local only)
Because FOLO's shapes equal YOLO11's (with the SPPF `cv1` SiLU of the original YOLO11 release), a developer may
convert locally obtained YOLO11 weights to `.folo` and compare eval-mode raw outputs on a fixed input (tolerance
`1e-4` relative). Name map: `model.{0,1,2,…,22}` → the layer prefixes of §4; `m.{i}` → `block{i}`; C2PSA
`m.{i}.ffn.0/1` → `ffn1/ffn2`; Detect `cv2.{l}.{0,1,2}` → `head.box.L.{conv0,conv1,out}`,
`cv3.{l}.0.0/0.1/1.0/1.1/2` → `head.cls.L.{dw0,pw0,dw1,pw1,out}`; drop `dfl.conv.weight`. The reference weights are
AGPL-3.0: never commit them, any derived file, or the conversion script; gate the test on an environment variable
(`FOLO_PARITY_WEIGHTS`) and keep it `#[ignore]`.

### 10.6 Convergence smoke test (M2 gate)
- Dataset: folo-data's synthetic shapes, 4 classes (circle, square, triangle, star), 2000 train and 200 val images
  at 320×320, 1 to 8 objects per image, object size 6 to 35% of the image side, textured backgrounds, seed 0.
- Run: `folo train --arch folo-n --imgsz 320 --epochs 30 --batch 16 --close-mosaic 5 --seed 0`, other settings at
  default (so `auto` rule 5 chooses MuSGD at `lr0 = 0.01`, momentum 0.937, `warmup_bias_lr = 0.1` and step weights
  0.5 / 0.5; `nb = 125`, accumulate 4, `spe = 32`, warmup `W = 96` iterations: 3 epochs, no floor).
- **Pass:** EMA-model validation mAP@0.5 ≥ 0.90 and mAP@0.5:0.95 ≥ 0.75 by epoch 30, with no non-finite loss.
- Measured (seed 0, RTX 4080 SUPER, docs/notes/hill/r2-learn.md): rule 5's settings give final mAP@0.5 0.988 and
  mAP@0.5:0.95 0.934, the bar first met at epoch 8. Rule 4 (step weights 0.2 / 1.0) measured 0.985 / 0.926, first
  met at epoch 8; the `auto` of rule 3 (AdamW at `lr0 = 0.00125`, `warmup_bias_lr = 0`, `W = 100` with the old floor)
  0.980 / 0.892, first met at epoch 9.
- Calibration (historical: made when `auto` chose AdamW here): the reference implementation (Ultralytics 8.4
  YOLO11n: the same topology, trained with AdamW, its `auto` at 0.00125, from scratch with this run configuration on
  a generator matching this description; its warmup is 375 batches ≈ 94 optimizer steps instead of the 100 FOLO had
  then, with an accumulation ramp) reached
  mAP@0.5 0.854 / 0.904 / 0.933 / 0.948 at epochs 6 / 11 / 16 / 30, and mAP@0.5:0.95 0.752 at epoch 9 and 0.873 at
  epoch 30. Its losses dropped visibly when mosaic closed at epoch 26. The pass bar leaves margin for generator and
  implementation differences. A FOLO run far below it points to a bug, not to tuning.
- Cost: folo-n at 320 px is 1.62 GFLOPs forward, so 30 epochs of 2000 images are roughly 0.3 PFLOP of training
  compute. That is minutes on the GPU backend and about an hour on a desktop CPU at 100 GFLOP/s effective, so the
  CPU variant of this test is `#[ignore]` and run on demand.

## 11. FOLO v2-Iso (`folo2-n/s/m/l/x`)

FOLO v2-Iso (`crates/folo-vision/src/model/v2/`) is a clean-sheet, hardware-co-designed detector family built on
standard CPU/GPU autograd primitives and ONNX opset-17-expressible ops. `FoloV2Model::forward` returns
`HeadOutputV2 { box_raw, cls_raw, iou_raw, aux_box_raw, mode, o2o, anchors, reg_max, num_classes }`, which converts into v1's
`HeadOutput` via `HeadOutputV2::into_head_output()`. `folo2-*` models are first-class across `Trainer`, `Predictor`,
`folo val`, CPU int8 (`model::quant`), ONNX opset-17 export (`export::onnx::export_v2`, covering dense/FDR configs
without sparse query refinement), and `folo-wasm`. Newly
built models write `family: "folo2", spec: 3` (pre-compaction `spec: 2` files remain loadable and resumable).

### 11.1 Scaling and `FoloV2Config`

Stage widths returned by `ch(base)` and the head hidden widths `c_box`/`c_cls` are `ceil16`-aligned for 16×16×16
tensor cores (internal `FoloBlock` `c_mid = ch(...) / 2` widths remain multiples of 8 when `ch(...)` is an odd multiple
of 16):

```
ch(base) = max(1, ceil(min(base, max_channels) · width / 16)) · 16
```

`FoloV2Config::new(scale, num_classes)` defaults to `in_channels = 3`, `reg_max = 16` (`≥ 2`), `strides = [8, 16, 32]`,
`head = O2m`, `iou_head = false`, `spd_stem = true`, `plus = false`, `fullpad = true`, `mal_bias_prior = false`,
`fdr_loops = 0` (`0..=8`, omitted on serde when `0`), `mhc_neck = false` (omitted on serde when `false`),
`wide_p5 = false`, `spatial_pe = false`, `area_attn = false`, `aifi_layers = 0` (`0..=4`), `fdr_cls_ctx = false`,
`fdr_edge_sample = false` (requires `fdr_loops > 0` when `true`), `vit_backbone = None`, `sta_rich = false` (requires `vit_backbone`), `convnext_backbone = None` (excludes `vit_backbone`), `sparse_refine_k = 0` (`0` or `16..=512`), `sparse_refine_layers = 0` (`0..=4`), `sparse_refine_iter = false` (requires `sparse_refine_k > 0` and `sparse_refine_layers >= 2`)
(all frontier extensions opt-in and omitted on serde when default so existing `spec: 2` and `spec: 3` `.folo`
files stay bit-identical), `bn_eps = 1e-3`, and `bn_momentum = 0.03`. Setting `plus = true` (`v2-Plus`) adds `+1`
`WsQARepConv3x3` layer to `bb_m` (`stage3`/`stage4`), `stage5_m` (`stage5`), `out3_m` (`neck.out3`), and `out5_m`
(`neck.out5`).

| scale | `width` | `max_ch` | `ch(64,128,256,512,1024)` | `stage2_m` | `bb_m` (`+plus`) | `stage5_m` (`+plus`) | `neck_m` | `out3_m` (`+plus`) | `out5_m` (`+plus`) | `hyper_edges` `M` | `c_box` | `c_cls` | fused params (nc=80) | GFLOPs @640 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n` | 0.25 | 768 | 16, 32, 64, 128, 192 | 1 | 2 (3) | 3 (4) | 1 | 1 (2) | 1 (2) | 16 | 32 | 64 | 1,980,992 | 5.43 |
| `s` | 0.50 | 768 | 32, 64, 128, 256, 384 | 1 | 2 (3) | 3 (4) | 1 | 1 (2) | 1 (2) | 32 | 32 | 64 | 7,179,024 | 18.20 |
| `m` | 0.75 | 768 | 48, 96, 192, 384, 576 | 2 | 3 (4) | 3 (4) | 2 | 2 (3) | 2 (3) | 32 | 48 | 96 | 18,159,872 | 48.46 |
| `l` | 1.00 | 512 | 64, 128, 256, 512, 512 | 2 | 4 (5) | 4 (5) | 2 | 2 (3) | 2 (3) | 48 | 64 | 128 | 25,059,616 | 83.32 |
| `x` | 1.25 | 640 | 80, 160, 320, 640, 800 | 2 | 4 (5) | 4 (5) | 2 | 2 (3) | 3 (4) | 64 | 64 | 160 | 47,235,760 | 135.57 |

`c_box = 32` and `c_cls = 64` are locked across `folo2-n` and `folo2-s` for zero-adapter Box + Cls CrossKD (while
mismatched `folo2-*` teacher/student pairs such as `folo2-l → folo2-n` automatically attach training-only `1×1` Conv2d
adapters in `DistillAdapters`, §8.9). Every
`folo2-*` scale is smaller and lower-FLOP than v1 `folo-*`, and `folo2-n/s/m/x` are smaller and lower-FLOP than
`yolo26n/s/m/x` (e.g. `folo2-n` 1.98M fused params / 5.43 GFLOPs, 4.84 lazy GFLOPs vs fused `yolo26n` 2.41M /
5.48 GFLOPs; `folo2-l` is 25.06M / 83.32 GFLOPs vs `folo-l` 25.37M / 87.15 GFLOPs and `yolo26l` 24.8M).

**Opt-in `wide_p5 = true` (spec 3 channel-width reallocation):** trades P5 `stage5_m` depth for wider P5 channels
(`max_channels` / `stage5_m`: `n: 1024 / 1 → P5=256`, `s: 1024 / 1 → P5=512`, `m: 896 / 2 → P5=672`,
`l: 512 / 3 → P5=512`, `x: 768 / 3 → P5=960`), keeping flagship frontier budgets strictly competitive:

| Frontier configuration (`nc = 80`) | `P5` ch | fused params | GFLOPs @640 | Reference ceiling |
|---|---:|---:|---:|---|
| `folo2-n` (`wide_p5`) | 256 | 2,304,000 | 5.69 | `< 2.41M` `yolo26n` |
| `folo2-n` (`wide_p5 + spatial_pe + fdr=1 + fdr_cls_ctx + mhc`) | 256 | 2,330,665 | 5.83 | `< 2.41M` `yolo26n` |
| `folo2-n` (`wide_p5 + spatial_pe + area_attn + fdr=1 + fdr_cls_ctx + mhc`) | 256 | 2,469,289 | 6.60 | Nano + P4 `A2` |
| `folo2-s` (`wide_p5`) | 512 | 8,425,104 | 19.21 | `< 9.50M` `yolo26s` |
| `folo2-s` (`wide_p5 + spatial_pe + area_attn + fdr=1 + fdr_cls_ctx + mhc`) | 512 | 9,037,993 | 21.73 | `< 9.50M` `yolo26s` |
| `folo2-l` (`wide_p5 + spatial_pe + area_attn + aifi=1 + fdr=1 + fdr_cls_ctx + mhc`) | 512 | 28,854,665 | 93.34 | `≤ 29.0M` frontier Large |
| `folo2-l` (`wide_p5 + spatial_pe + area_attn + aifi=2 + fdr=1 + fdr_cls_ctx + mhc`) | 512 | 30,958,473 | 95.34 | Large + 2-layer AIFI |

### 11.2 Building blocks (`model/v2/blocks.rs`)

- **`StemV2`:** when `spd_stem = true` (default), applies lossless `space_to_depth_2x2` (concatenating sub-pixel phases
  `(0,0), (0,1), (1,0), (1,1)` along channels: `[B, C, H, W] → [B, 4·C, H/2, W/2]` for even `H, W`) followed by
  `Conv(4·in_channels → c0, 1×1, s=1)`. When `spd_stem = false`, uses a standard `Conv(in_channels → c0, 3×3, s=2)`.
- **`WsQARepConv3x3(c_in → c_out)`:** weight-space quantization-aware reparameterized `3×3` conv (`s=1, p=1`, SiLU by
  default). During training, its linear branches sum in weight space before a single post-sum `BatchNorm2d` + activation:
  ```
  W_eff = w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) [+ diag_3x3(gamma_id)  if c_in == c_out]
  y = act(BN_post(conv3x3(x, W_eff)))
  ```
  Each of the four conv branches is Kaiming-uniform initialised at half the standard bound (`0.5 / sqrt(fan_in_branch)`,
  variance scaled by `1/4`), and `gamma_id` starts at `1.0`. Forward outputs and gradients match explicit activation-space
  branch summation at 1× activation compute/VRAM; `fuse()` folds `W_eff` and `BN_post` into a single dense `Conv2d(3×3)`
  with bias and activation (zero residual adds).
- **`FoloBlock(c1 → c2, m, c_mid)` (`m ≥ 1`):** `cv1: Conv(c1 → 2·c_mid, 1×1)` → second half `y[:, c_mid..2·c_mid]`
  runs through `m` sequential `WsQARepConv3x3(c_mid → c_mid)` layers (`rep0..rep{m-1}`) → `cv2: Conv((2 + taps)·c_mid →
  c2, 1×1)`. For `m ≤ 2`, `taps = 1` and `cv2` reads `[cv1_out, y_last]`; for `m ≥ 3`, `taps = 2` and `cv2` reads
  `[cv1_out, y_mid, y_last]` where `mid_idx = m / 2 - 1`. Both `cv1` and `cv2` use `forward_cat` over at most 3 parts,
  eliding concatenation on fused paths.
- **`HyperContext(c_p5, M)` (`HyperACE-Lite` at P5, replacing `C2PSA`):** linear `O(N·M)` hypergraph global context
  with `c_g = c_p5 / 2`. `av_proj: Conv(c_p5 → M + c_g, 1×1, act=none)` produces `A_logits [B, M, N]` and
  `V [B, c_g, N]` (`N = H·W`), both promoted to `F32`; `A_gather = softmax(A_logits, dim=-1)` (in `F32`) gathers tokens
  into `E = V · A_gather^T` (`[B, c_g, M]`); two `Linear(c_g → c_g)` layers (`ffn1`, `ffn2`, running in the active
  autocast or weight dtype) with `F32` `SiLU` and `F32` residual addition refine `E' = E^T + ffn2(SiLU(ffn1(E^T)))`;
  `g_scene = mean(E', dim=1)` (`[B, c_g]` in `F32`); `A_bcast = softmax(A_logits, dim=1)` (`F32`, `H·W`-invariant
  convex combination over hyperedges) broadcasts `Y_ctx = E'^T · A_bcast` reshaped to `[B, c_g, H, W]`;
  `out_proj: Conv(c_g → c_p5, 1×1, act=none)` runs in the active dtype and its output is cast back to `x.dtype()`
  before adding to `x` (`(x + out_proj(Y_ctx), g_scene)`). When `spatial_pe = true`, a fused-friendly depthwise `5×5`
  positional encoding `pe: Conv(c_g → c_g, 5×5, g=c_g, act=none)` is applied to spatial `V` (`[B, c_g, H, W]`) and
  added to `Y_ctx` in `F32` (`Y_ctx + pe(V)`) before `out_proj`.
- **Opt-in `AreaAttentionBlock(c, heads, areas)` (`backbone.area_attn.*`, when `area_attn = true`,
  `model/v2/area_attn/`):** YOLO12-style P4 Area Self-Attention (`A2`) applied right after `backbone.stage4`
  (`40×40` at 640 px, `areas = 4` → 4 horizontal strips of 400 tokens, falling back to the largest divisor of `H·W`
  `≤ areas` for arbitrary spatial sizes; `heads` targets `head_dim = 32` with `head_dim % 16 == 0`). Computes
  `qkv: Conv(c → 3·c, 1×1, none)` → single-permute multi-head FlashAttention (`O(N)` memory; runs in `F16` Tensor
  Cores under AMP or `F16` inference with online `F32` softmax/LSE, or a direct NCHW CPU `F32` `no_grad`
  online-softmax and fused LayerScale fast path documented in [VISION.md](VISION.md#folo-v2-iso-modelv2), `F32`
  `flash_attn` otherwise) → residual
  `pe: DWConv7×7(c, none)` on spatial `V` → `proj: Conv(c → c, 1×1, none)` → zero-initialized 1-D LayerScale `gamma1`
  in `F32` (`x + gamma1 · attn`), followed by `ffn: Conv(c → 2·c, 1×1, SiLU) → Conv(2·c → c, 1×1, none)` with
  zero-initialized 1-D LayerScale `gamma2` in `F32`. Both `gamma1` and `gamma2` are excluded from weight decay and
  Muon (`StandardGroups::bn`), making step 0 exact identity.
- **Opt-in `AifiBlock(c, heads)` (`backbone.aifi0..aifi{k-1}.*`, when `aifi_layers ∈ 1..=4`, `model/v2/aifi.rs`):**
  RT-DETR / D-FINE style 2-D sinusoidal-PE Transformer Encoder stack applied to P5 (`20×20 = 400` tokens) right after
  `backbone.hyper`. Uses deterministic analytical 2-D sinusoidal positional encoding (temperature `10000`, zero extra
  parameters, cached per `(Device, DType, H, W)` and emitted dynamically in ONNX opset 17, added to `Q` and `K`),
  Pre-Norm `LayerNorm` in `F32`, multi-head FlashAttention (`heads` targeting `head_dim = 64` with `head_dim % 16 == 0`;
  runs in `F16` Tensor Cores under AMP or `F16` inference with online `F32` softmax/LSE, `F32` otherwise),
  `2×` SiLU MLP FFN (`Linear(c → 2·c) → SiLU → Linear(2·c → c)`), and zero-initialized 1-D LayerScale `gamma1`/`gamma2`
  in `F32` (step-0 exact identity, excluded from weight decay and Muon).
- **`FullPadGate(c_g → c_tgt)`:** residual FiLM gate `feat * (1 + tanh(proj(g_scene)))` with `proj: Linear(c_g → c_tgt)`
  zero-initialised (weight and bias `0.0`), making step 0 exact identity. Computes the `tanh` gate and multiplication in
  `F32` before casting back to `feat.dtype()` so small gate updates are not rounded away under `F16` AMP or half-precision
  inference.

### 11.3 Backbone and SPD-PAN neck (`model/v2/mod.rs`)

With `(c0, c1, c3, c4) = ch(64, 128, 256, 512)`, `(c5, c6, c7, c8) = ch(512, 512, 1024, 1024)`, `c9 = c8`, and
`(c13, c16, c19, c22) = ch(512, 256, 512, 1024)`:

- **Backbone (`backbone.*`):** `stem` (`P1/2, c0`) → `down2` (`Conv c0→c1, 3×3 s2`) → `stage2` (`FoloBlock c1→c1, stage2_m, c_mid = c1/2`,
  `P2` tap) → `down3` (`Conv c1→c3, 3×3 s2`) → `stage3` (`FoloBlock c3→c4, bb_m, c_mid = c3/2`, `P3` tap) → `down4`
  (`Conv c4→c5, 3×3 s2`) → `stage4` (`FoloBlock c5→c6, bb_m, c_mid = c6/2`, `P4` tap) → `down5` (`Conv c6→c7, 3×3 s2`) →
  `stage5` (`FoloBlock c7→c8, stage5_m, c_mid = c8/2`) → `sppf` (`Sppf c8→c9, k=5`) → `hyper` (`HyperContext(c9, M)` →
  `(P5, g_scene)`).
- **SPD-PAN neck (`neck.*`):**
  1. `td4 = FoloBlock(cat[up2(P5), P4] → c13, neck_m, c13/2)`
  2. `p2_spd = p2_proj(space_to_depth_2x2(P2))` (`Conv(4·c1 → c1, 1×1)`)
  3. `out3_raw = FoloBlock(cat[up2(td4), P3, p2_spd] → c16, out3_m, c16/2)` (keeps 8,400 anchors at 640×640)
  4. `nd3 = down3(out3_raw)` (`Conv(c16 → c16, 3×3 s2)`), `out4_raw = FoloBlock(cat[nd3, td4] → c19, neck_m, c19/2)`
  5. `nd4 = down4(out4_raw)` (`Conv(c19 → c19, 3×3 s2)`), `out5 = FoloBlock(cat[nd4, P5] → c22, out5_m, c22/2)`
  6. When `fullpad = true`, relocated `pad_p3(out3_raw, g_scene)` and `pad_p4(out4_raw, g_scene)` modulate only the
     `P3_head` and `P4_head` inputs *after* `down3`/`down4` have read `out3_raw`/`out4_raw`, keeping the bottom-up neck
     free of float barriers by design.
  7. **Opt-in `BirkhoffNeckMix` (`neck.mhc_mix.*`, when `mhc_neck = true`, `model/v2/mhc.rs`):** globally averages
     `{P3_head, P4_head, out5}` and projects each into a shared `d_ctx = clamp(c_p3 / 4, 16, 48)` space (`16` on
     `folo2-n`), mixes the `3 × d_ctx` descriptor stack by a differentiable 4-step Sinkhorn-Knopp `3×3` doubly-stochastic
     matrix `H = sinkhorn_knopp_3x3(mix_logits)` (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`, `‖H‖₂ ≤ 1`, initialized near `I_3`
     at `4·I_3`), and modulates each level by a zero-initialized residual FiLM gate `feat_l * (1 + tanh(out_l(z_mix_l)))`
     in `F32` (exact step-0 identity; `+12,729` params on `folo2-n`).

### 11.4 `LazyAlignHead` and `PeakSuppress` (`model/v2/head/`)

Decoupled three-level head on `[P3_head, P4_head, out5]` (`[c16, c19, c22]`, strides `[8, 16, 32]`):

- **`BoxBranchV2` (`head.box.{p3,p4,p5}.*`):** `conv0: WsQARepConv3x3(C_L → c_box)` → `conv1: WsQARepConv3x3(c_box →
  c_box)` → `out: Conv2d(c_box → 4·reg_max, 1×1)` (bias `2.0`; `64` channels at default `reg_max = 16`), plus opt-in
  separate `iou_out: Conv2d(c_box → 1, 1×1)` (bias `0.0`, when `iou_head = true`), keeping `box.out` at `4·reg_max`
  channels without appending an extra IoU channel. `model::v2::iou` provides standalone helpers `iou_quality_loss`
  (BCE-with-logits on foreground `iou_raw` against detached predicted-vs-GT plain IoU, weighted by `asg.score` and
  normalised by `max(sum_fg t_k, 1.0)`, added explicitly by callers) and `fuse_cls_iou_scores`
  (`p_cls^(1 − α) · p_iou^α`, called by `HeadOutputV2::detections` / `decode_images` with an explicit `alpha`, e.g.
  `DEFAULT_IOU_FUSION_ALPHA = 0.5`; CLI `--iou-alpha 0.0` disables pre-NMS fusion so `DFL-Rank` sees unshifted
  class scores), plus `blend_rank_iou_score` (`sigmoid(logit(p_rank) + β · (logit(p_iou) − logit(p_cls)))`, opt-in
  via `--iou-rank-blend` in `[0, 1]`, which requires `--iou-alpha 0.0` to avoid double-applying `p_iou`;
  `HeadOutputV2::into_head_output()` drops `iou_raw`).
- **`ClsBranchV2` (`head.cls.{p3,p4,p5}.*`):** depthwise-free dense branch: optional `align: Conv(C_L → c_cls, 1×1)`
  (omitted when `C_L == c_cls`, e.g. P3 on `folo2-n`) → `conv0: WsQARepConv3x3(c_cls → c_cls)` → `out: Conv2d(c_cls →
  nc, 1×1)`. Output bias is initialised to `MAL_CLS_BIAS_PRIOR = -4.59512` (`ln(0.01 / 0.99)`) when
  `mal_bias_prior = true`, else v1's per-level `cls_bias_prior` (§6.5).
- **`PeakSuppress` and `o2o` (`head.o2o.{p3,p4,p5}.{cls,suppress}.*`, when `head = O2o`):** each level runs an
  `O2oClsLevel` (`ClsBranchV2` followed by `PeakSuppress`) and shares `BoxBranchV2` with `o2m`:
  ```
  g = sigmoid(Conv2d(feat_cls, c_cls → 1, 1×1))
  Z_o2o = Z − softplus(alpha_raw) · g · (MaxPool3×3_s1_p1(Z) − Z)
  ```
  `alpha_raw` (`[nc]`) starts at `ln(e − 1) ≈ 0.54132485` so `softplus(alpha_raw) = 1.0`. Local `3×3` maxima satisfy
  `MaxPool3×3(Z) − Z = 0`, preserving true peaks identically while suppressing non-peak duplicates (`Z_o2o ≤ Z`). In
  training mode when both `o2o_detach = true` (default) and autograd is enabled (`is_grad_enabled()`), feature inputs
  are detached before `o2o`, whose box logits still come from the shared `box_branch`. On the GPU
  `LazyAlignHead::forward_train` runs `box_branch` forward once for both branches (`v2/head/shared_box.rs`): each
  branch keeps its own output and input gradient, and the weight gradients are computed once from the sum of the two,
  halved while it is `F16` so that it cannot overflow. On the CPU, and for layers the single pass does not take (such
  as fused convolutions), `box_branch` replays `forward_box_only` (skipping `iou_out`). BN running stats update only
  once per batch either way. When `o2o_detach = false`, under `no_grad()`, or in eval mode, both branches read the same
  box logits (except when `fdr_cls_ctx = true`, where `o2o` runs FDR with its own `o2o` class features on a second set
  of `box_branch` outputs, again from one forward when training on the GPU).
- **Opt-in `LoopedFdrHead` (`head.fdr.*`, when `fdr_loops >= 1`, `model/v2/fdr/`):** inspired by D-FINE FDR and
  weight-shared looped depth, iteratively refines the step-0 coarse box logits `L^(0)`, class logits `C^(0)`, and
  optional IoU logits across `fdr_loops` residual loops in one single backbone pass. At each step `k = 1..=fdr_loops`,
  `fdr_summary` extracts an 8-channel scale-invariant localization summary `[B, 8, H, W]` from `P^(k-1) = softmax(L^(k-1))`
  in `F32` (4 normalized expected edge distances in `[0, 1]` + 4 normalized Shannon entropies in `[0, 1]`), concatenates
  it with the level's box feature map `feat_box [B, c_box, H, W]`, and passes it through a weight-shared residual adapter
  `SiLU(Conv1×1(c_box + 8 → c_box) [+ cls_proj(feat_cls)] [+ edge_proj(fdr_edge_sample(edge_in(feat_box), d))]) → DWConv3×3(c_box) → FiLM_k(1 + step_gamma_k, bias_k) → SiLU`
  followed by zero-initialized `1×1` delta heads `box_delta`, `cls_delta` (excluded by `is_class_output` on cross-class
  transfer), and optional `iou_delta`. When `fdr_cls_ctx = true`, a zero-initialized bias-free
  `cls_proj: Conv2d(c_cls → c_box, 1×1)` (`+2,048` params on `n`/`s`, `+8,192` on `l`) injects `ClsBranchV2`'s
  post-`conv0` classification feature `feat_cls` (precomputed once per level) into every step while preserving exact
  step-0 identity. When `fdr_edge_sample = true` (requiring `fdr_loops > 0`), a bias-free bottleneck
  `edge_in: Conv2d(c_box → c_edge, 1×1)` (`c_edge = max(c_box / 4, 8)`: `8` on `n`/`s`, `12` on `m`, `16` on `l`/`x`)
  compresses `feat_box` once per level before the FDR loop; inside each step `k`, differentiable 4-edge bilinear
  sampling (`fdr_edge_sample`, CPU + fused WGSL GPU forward/backward in `F32` interpolation arithmetic) samples
  `edge_feat` at the 4 predicted boundary midpoints `(clamp(x − d_l, 0, W−1), y)`, `(x, clamp(y − d_t, 0, H−1))`,
  `(clamp(x + d_r, 0, W−1), y)`, and `(x, clamp(y + d_b, 0, H−1))` using the raw pre-margin DFL distance
  `d = summary[:, 0..4] · (reg_max − 1)` kept in `F32` across CPU, GPU, and ONNX (differentiable w.r.t. both
  `edge_feat` and `d`), and a zero-initialized bias-free `edge_proj: Conv2d(4·c_edge → c_box, 1×1)` adds the projected
  `[B, 4·c_edge, H, W]` boundary features into `in_proj` before `SiLU`, adding `+1,280` params on `n`/`s` (`+2,880` on
  `m`, `+5,120` on `l`/`x`, `< 0.03` GFLOPs @640 on `n`/`s`) while preserving exact step-0 identity in `F32` (and
  within `F16` rounding when `fdr_cls_ctx = false` because `in_proj` splits pre-activation `SiLU` fusion to add
  `edge_proj`) and full candidate-first lazy (`fdr_loops == 1`) and ONNX opset-17 export support:
  ```
  L^(k) = L^(k-1) + box_delta(h_k),    C^(k) = C^(k-1) + cls_delta(h_k)
  ```
  Because all weights are shared across pyramid levels and loop steps and all delta heads are zero-initialized, step 0
  matches standard v2 identically (`aux_box_raw` stores `[L^(0), ..., L^(K-1)]` during training for GO-LSD, §7.4). On
  `folo2-n` (`nc = 80`), `fdr_loops = 1` adds `+6,448` fused parameters (`1,987,440` total), and combining
  `fdr_loops = 1` + `mhc_neck = true` yields **`2,000,169` fused parameters** — strictly under `2,380,000` and `408,763`
  fewer than YOLO26n (`2,408,932`). Candidate-first lazy prediction (`v2/lazy.rs` on CPU and `v2/lazy_gpu.rs` on GPU)
  supports `fdr_loops <= 1`: when `fdr_loops == 1`, `box_delta`, `iou_out`, and `iou_delta` are evaluated strictly at
  surviving candidate sites (via sparse site evaluation on CPU — where `o2o` also skips `box_branch` + `fdr.step_hidden(0)`
  on levels with no surviving candidates — and via `folo_gpu::try_conv1x1_sites_add` on GPU). Only `fdr_loops >= 2`
  falls back to dense evaluation. For `reg_max = 16` on x86-64 CPUs with AVX2 and FMA, the first surviving site
  at a level triggers a temporary transpose of the `box_delta` weights. The CPU computes the 64 outputs in parallel
  across channels, preserving the input order of each dot product and the sum `(base + bias) + dot`. The transpose
  is discarded when the level releases its weight borrow. The scalar projection handles other bin counts and CPUs
  and recomputes any site with a NaN result.
- **Opt-in `SparseQueryRefiner` (`head.sparse.*`, when `sparse_refine_k ∈ 16..=512`, `model/v2/sparse_refine/`):**
  runs after the dense `LazyAlignHead` (and optional `LoopedFdrHead`) strictly on the top-`K` (`k_eff = min(K, A)`)
  candidate proposals per image selected by `max_c cls_raw` (detached non-blocking indices on CPU and GPU). Scales the
  query hidden width `d_q` proportionally (`64` on `n`, `96` on `s`, `128` on `m`, `192` on `l`/`x`; `heads = max(2,
  d_q / 32)` so `head_dim = 32`, `d_s = d_q / 4`). Compresses `[P3, P4, P5]` via `1×1` convolutions (`proj_p3/p4/p5:
  C_l → d_s`), differentiably DFL-decodes the top-`K` boxes `(x1, y1, x2, y2)`, bilinearly samples all 3 compressed
  levels at **9 canonical box points** (4 corners, 4 edge midpoints, center), concatenates the `27·d_s` multi-scale
  edge features with a 7-D box geometry embedding `[cx/W, cy/H, w/W, h/H, log(w/h), max_cls_logit, iou_logit]`,
  and projects to `[B, K, d_q]`. Applies `sparse_refine_layers` (`0..=4`, e.g. `2`) `SparseRefineLayer` decoder blocks
  with Pre-LN, multi-head self-attention with an explicit 2-layer MLP additive pairwise geometric bias over
  `[log(|cx_i - cx_j|/w_i + eps), log(|cy_i - cy_j|/h_i + eps), log(w_j/w_i), log(h_j/h_i), IoU(b_i, b_j)]`,
  `2×` SiLU FFN, and zero-initialized 1-D LayerScale `gamma1`/`gamma2`. Final `out_norm` feeds zero-initialized
  residual output heads (`delta_box`, `delta_cls`, optional `delta_iou`) scattered back into `(box_raw, cls_raw,
  iou_raw)` via `scatter_add`, guaranteeing exact step-0 identity, seamless reuse of the entire loss/decoder/SEBF/
  DFL-Rank pipeline, and an automatic pre-refinement `aux_box_raw` entry during training for GO-LSD self-distillation
  (disabling candidate-first lazy head evaluation while active; `folo export --format onnx` / `export_v2` currently
  returns `Error::Unsupported` when `sparse_refine_k > 0`; `+111K` extra params on `folo2-n`, `+246K` on `s`,
  `+935K` on `l` at `nc = 80, L = 2`).
  - **Opt-in Iterative Per-Layer Multi-Scale Box Re-Sampling (`sparse_refine_iter = true`, requiring
    `sparse_refine_k ∈ 16..=512` and `sparse_refine_layers ∈ 2..=4`; omitted from JSON when `false`):** keeps the
    compressed `[P3, P4, P5]` pyramid alive across the decoder loop and adds only `(L − 1) · d_q` parameters
    (`iter_gamma0..iter_gamma{L-2}`, zero-initialized 1-D LayerScale vectors routed to `StandardGroups::bn`, e.g.
    `+192` params on `folo2-l, L = 2`). After each intermediate layer `l < L − 1`, predicts `d_box_mid` through the
    shared `out_norm` + `delta_box` heads, updates the running box logits `cur_box_k = topk_box_raw + d_box_mid`,
    differentiably re-decodes `cur_boxes`, re-samples 9-point `[P3, P4, P5]` features via `sample_9pt_level` (fused
    WGSL `bilinear_pts` on GPU), recomputes box geometry + pairwise `geo_rel`, and injects
    `q = q + iter_gamma[l] * query_proj([s_p3, s_p4, s_p5, geom])` before layer `l + 1` (exact step-0 identity when
    `delta_box = 0, iter_gamma = 0`; mirrors the exact same iterative re-sampling inside `run_cdn_branch` when CDN
    is active, and reuses `q_mid`/`d_box_mid` for `sparse_aux_gain` without redundant projections).
  Two opt-in **training-only** mechanisms (`TrainConfig`: `sparse_aux_gain`,
  `sparse_cdn_gain`, `sparse_cdn_groups`; omitted from JSON when default; zero inference parameters, `.folo` format
  changes, or eval overhead) accelerate convergence when `is_training() && is_grad_enabled()`:
  - **Intermediate-Layer Auxiliary Deep Supervision (`sparse_aux_gain > 0`, `sparse_refine_layers >= 2`):** projects
    every intermediate decoder state `x_1 .. x_{L-1}` through the shared `out_norm` + `delta_box`/`delta_cls`(/`delta_iou`)
    heads, scatters residuals into dense logits, and supervises each layer with `detection_loss` (and `iou_quality_loss`
    when `iou_head` is enabled) weighted by `sparse_aux_gain / (L - 1)` on both CPU and zero-sync pipelined GPU steps.
  - **Contrastive Denoising Training (`sparse_cdn_gain > 0`, `sparse_cdn_groups ∈ 1..=10`, `sparse_refine/cdn/{mod,loss,staging}.rs`):**
    deterministically seeds (from `(seed, epoch, batch, rank)` for bit-exact `--resume`) `G_eff` groups of paired
    positive (jittered within `[0, λ_box/2]`, residual class prior `dn_cls_base` flipped with `p = 0.25` when
    `num_classes > 1` before `delta_cls` is added) and hard-negative (jittered in `[λ_box/2, λ_box]`, background
    target) GT queries per image (capped at `<= 100` total DN queries per image, skipping pseudo-ignored and
    zero-weight boxes, selecting noise-aware DFL pyramid strides without leaking GT size, and masking padded slots
    cleanly). DN queries reuse the exact same compressed `[P3, P4, P5]`
    9-point sampler, `query_proj`, `SparseRefineLayer` stack, `out_norm`, and `delta_*` heads under strict
    block-diagonal attention isolation (zero GT leakage into matching queries or across DN groups; zero extra matching
    compute via mathematically equivalent factored per-group execution `[B·G, S, d_q]`), and supervise all DN decoder
    layers directly with device-native smooth CIoU + normalized Charbonnier L1 box loss, matching `ClsLossKind`
    (BCE / MAL / VFL / QFL) classification loss, and optional IoU quality BCE loss scaled by `sparse_cdn_gain`.

### 11.5 Unified FOLO Training Recipe (`TrainConfig::for_arch`)

New `folo-*` and `folo2-*` runs built via `TrainConfig::for_arch` / `TrainConfig::for_arch_and_optimizer`, `folo train`,
or `TrainConfig::from_api` / `from_api_with_arch` default to a zero-inference-cost unified training recipe (existing
checkpoints keep their stored config via `TrainConfig::default()`, and every key stays overridable via `--set`):

1. **`musgd.geo = geo` (`Conv-GeoMuon`, §8.2):** legacy `muon_scale` reads the last two spatial dimensions
   `sqrt(max(1, k_h / k_w))`, giving `WsQARepConv3x3`'s vertical `w3x1` (`[C, C, 3, 1]`) a `sqrt(3) ≈ 1.732×` larger
   Muon step than its horizontal `w1x3` (`[C, C, 1, 3]`), which produces a 45–63% vertical-vs-horizontal RMS distortion
   across backbone and head layers. `geo` uses the true 2-D flattened aspect factor `sqrt(max(1, m / n))`, restoring
   exact H/V symmetry and proper tall-matrix scaling on convs, `head.cls.out`, `head.box.out`, `stem.conv`, and
   `hyper.out_proj`.
2. **`loss.tal.eps_free = true` (§7.3):** uses exact `t = m · u_max / m_max` (`m_max > 0`) instead of dividing by
   `m_max + 1e-9`, eliminating early-epoch soft-target attenuation when `s^0.5 · u^6 << 1e-9`.
3. **`loss.box_loss = rpiou` with scale-matched `loss.box_gain = 5.5` (`FOLO2_RPIOU_BOX_GAIN`):** `R-PIoU`'s rational
   focal IoU plus decoupled per-edge penalty has ~1.45× larger raw loss magnitude than `CIoU` (`2.40` vs `1.66` at
   `box_gain = 7.5`); scaling `box_gain` to `5.5` restores the intended loss balance against `cls_gain = 0.5` and
   `dfl_gain = 1.5`, sharply lowering both `cls` and `dfl` losses.
4. **`loss.dfl_ot_weight = 0.25` (`DEFAULT_DFL_OT_WEIGHT`, §7.4):** adds the exact `O(R)` 1-D optimal-transport
   cumulative tail barrier to DFL, tightening localization tails across both COCO and small-dataset fine-tuning.
5. **`decoupled_wd = true`, `cautious_wd = true`, `weight_decay = 0.004` (`FOLO2_CAUTIOUS_WEIGHT_DECAY`):** applied to
   SGD/MuSGD runs (`Auto`, `Sgd`, `Musgd`; omitted automatically when `optimizer = adamw`, which keeps `0.0005`
   standard AdamW decay). Because `weight_decay` is set directly (`wd_eff = None`), standard §8.2 batch scaling and
   `--set weight_decay=...` overrides continue to work normally.
6. **`auto_rule = 7` (`AUTO_V2_SCRATCH_LR0 = 0.012` on CNN, `AUTO_VIT_LR0 = 5e-4` AdamW + LLRD on ViT and ConvNeXt):** under
   `optimizer = auto`, `folo2-*` runs with a ViT or ConvNeXt backbone resolve to AdamW (`lr0 = 5e-4`, `β1 = 0.9`, `wd = 0.05`,
   `backbone_lr_scale = 0.5`, `backbone_layer_decay = 0.85`), CNN `folo2-*` runs trained from scratch (`transfer = false`)
   resolve to MuSGD `lr0 = 0.012` (step weights `0.5 / 0.5`), transfer fine-tuning (`transfer = true`) and v1 (`folo-*`)
   runs keep MuSGD `lr0 = 0.01`, and `auto_rule <= 6` checkpoints keep their historical rule bit-exactly.

**First-class zero-teacher recipes (`TrainRecipe` / `folo train --recipe`):**
`TrainConfig::for_recipe(arch, recipe)` exposes four pure zero-teacher presets (no external teacher weights or VFM banks):
- `Standard` (default): exact `TrainConfig::for_arch(arch)` defaults on both `folo-*` and `folo2-*`.
- `Frontier` (`folo2-*` only): enables `v2_fdr_loops = 2`, `v2_fdr_cls_ctx = true`, `v2_fdr_edge_sample = true`,
  `v2_mhc_neck = true`, `v2_iou_head = true`, `v2_fullpad = true`, `v2_sparse_refine_k = 300`,
  `v2_sparse_refine_layers = 2`, `sparse_cdn_gain = 1.0`, `sparse_aux_gain = 0.5`, `loss.mal_gamma = 1.5`,
  `loss.dfl_ot_weight = 0.25`, `loss.golsd_weight = 0.5`, `loss.tal.eps_free = true`, `loss.tal.stal_min_px = 16.0`,
  `augment.scale_min = 0.1`, `augment.scale_max = 2.0`, `augment.decay_epochs = 6`, `multi_scale = 0.25`,
  `multi_scale_interval = 16`, `keep_last_epochs = 5`, `ema_mode = Power`, and cosine LR (`cos_lr = true`,
  `lr_schedule = Cosine`).
- `Vit` (`folo2-*` only): everything in `Frontier` plus scale-matched `v2_vit_backbone` (`vit_t` for `n`/`s`,
  `dinov2_s_reg4` for `m`/`l`/`x`), `v2_sta_rich = true`, `grad_checkpoint = true`, and `optimizer = Auto`
  (auto-resolving AdamW + LLRD under `auto_rule = 7`). Larger backbones that suit a scale
  (`TrainRecipe::vit_backbones_for_scale`): `dinov2_s_reg4` on `n`/`s`, `dinov2_b_reg4` on `l`, `dinov2_b_reg4` and
  `dinov2_l_reg4` on `x`. Choose one with `--set v2_vit_backbone=dinov2_b_reg4`, or start from `--weights` that have it.
- `ConvNeXt` (`folo2-*` only, `--recipe convnext`): everything in `Frontier` plus a scale-matched
  `v2_convnext_backbone` (`convnext_t` for `n`/`s`/`m`, `convnext_s` for `l`, `convnext_b` for `x`),
  `grad_checkpoint = true`, and the same `optimizer = Auto` AdamW + LLRD as `Vit`. The optimizer settings are carried
  over from the ViT recipe and are not tuned for ConvNeXt yet.

Explicit CLI flags and `--set` overrides always apply after the recipe.

*Empirical validation (RTX 4080 SUPER, AMP, pycocotools-exact COCOeval; zero extra inference parameters or FLOPs):*

| Suite | Baseline (`main`) AP | New v2 Recipe AP | Δ AP | AP50 (base → new) | AP75 (base → new) |
|---|---:|---:|---:|---:|---:|
| `folo2-n` COCO `mini320` (3-seed mean, 20 ep) | 0.12041 (`[0.11794, 0.12067, 0.12264]`) | **0.12826** (`[0.12887, 0.12847, 0.12744]`) | **+0.00785** (3/3 seeds) | 0.20172 → **0.21368** | 0.12558 → **0.13323** |
| `folo2-s` COCO `mini320` (seed 0, 20 ep) | 0.16022 | **0.16827** | **+0.00805** | 0.26011 → **0.27222** | 0.16357 → **0.17522** |
| `folo2-n --head o2o` COCO `mini320` (seed 0, 20 ep) | 0.10016 | **0.10340** | **+0.00324** | 0.16906 → **0.17693** | 0.10358 → **0.10463** |
| `folo2-n` BCCD fine-tune (640 px, 100 ep, transfer `lr0 = 0.01`, test best / last) | 0.61738 / 0.61644 | **0.62036 / 0.62036** | **+0.00298 / +0.00392** | 0.89645 → **0.89873** | 0.72026 → 0.68638 |

### 11.6 Training-Only Auxiliary Backbone Deep Supervision (`aux_head_gain`)

Opt-in (`TrainConfig::aux_head_gain`, default `0.0` = disabled, valid `0.0..=10.0`; supported on both FOLO v1 `folo-*`
and FOLO v2 `folo2-*`). Inspired by YOLOv9 PGI and RT-DETRv3, setting `aux_head_gain > 0` (e.g. `0.25`–`0.3`) attaches a
training-only [`AuxBackboneHead`](../crates/folo-vision/src/train/aux_head.rs) directly to the backbone's `[P3, P4, P5]`
feature taps (`stage3`, `stage4` [+ optional `area_attn`], and `psa` on v1 or `stage5` + `sppf` + `hyper` + optional
`aifi` on v2) via `Detector::forward_training_taps`:

- **Architecture:** at each level `l ∈ {p3, p4, p5}` (input channels `[ch(512), ch(512), ch(1024)]`), a lightweight
  decoupled 2-conv box branch (`Conv3×3+BN+SiLU(C_l → c_box) → Conv1×1(c_box → 4·reg_max)`, bias `BOX_BIAS_PRIOR = 2.0`)
  and classification branch (`Conv3×3+BN+SiLU(C_l → c_cls) → Conv1×1(c_cls → nc)`, bias `MAL_CLS_BIAS_PRIOR` when using
  focal classification losses else per-level `cls_bias_prior`) produce `(aux_box_raw, aux_cls_raw)` over the exact same
  anchor grid as the main head.
- **Loss & optimization:** scored with the exact same `detection_loss` (`loss_cfg`, independent TAL assignment; runs on
  the pipelined GPU `encode_detection_loss_device` fast path when supported) and added to the training total loss as
  `aux_head_gain · L_aux` (reported `box`/`cls`/`dfl` metrics continue to track the main head). Parameters join the
  trainer's standard optimizer groups (with `aux_head.cls.*` receiving MuSGD's `.cls` LR boost) and `GradAccumulator`;
  BatchNorm running stats participate in non-finite batch rollback (`RunningStats`) and `bn_freeze_close_mosaic`.
- **Zero inference cost:** `AuxBackboneHead` lives strictly inside `Trainer` (never inside `FoloModel`, `FoloV2Model`, `ModelEma`,
  `fuse()`, ONNX export, or LUT1). Its tensors are stored in checkpoints under the `aux_head.*` namespace (docs/FORMAT.md)
  for bit-exact `--resume` and are forbidden in `weights` files, guaranteeing **zero extra inference parameters, zero
  extra FLOPs, zero extra latency, and zero extra LUT1 bytes**. Leaving `aux_head_gain = 0.0` (omitted from serialized
  configs) keeps the forward pass and training outputs bit-identical to baseline runs.

### 11.7 Windowed+Global ViT + Spatial Tuning Adapter (`vit_backbone`, `model/v2/vit_backbone.rs`)

Opt-in (`FoloV2Config::vit_backbone`, `ModelConfig::vit_backbone`, `TrainConfig::v2_vit_backbone` / `--set v2_vit_backbone=...`,
default `None`, omitted from JSON when unset so CNN `folo2-*` models remain bit-identical). Inspired by DEIMv2 and
RF-DETR, setting `vit_backbone` swaps `BackboneV2` for a pure-Rust/WGSL hybrid [`VitStaBackbone`](../crates/folo-vision/src/model/v2/vit_backbone.rs)
that pairs a 12- or 24-block windowed+global Vision Transformer with a lightweight 3-stage convolutional Spatial Tuning Adapter
(STA) detail stream, emitting the exact `[P2, P3, P4, P5]` pyramid and `g_scene` descriptor expected by `NeckV2`,
`LazyAlignHead`, `LoopedFdrHead`, `AuxBackboneHead`, `DistillAdapters`, `Trainer`, `Predictor`, `Val`, and `.folo`
checkpoints.

**Built-in backbone specifications (`VitBackboneSpec`, [`vit_backbone/spec.rs`](../crates/folo-vision/src/model/v2/vit_backbone/spec.rs)):**

| `vit_backbone` | `dim` | `depth` | `heads` | `mlp_ratio` | `patch` | `window` | global blocks | `register_tokens` | taps (`P3, P4, P5`) | STA channels (`s4, s8, s16`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `"vit_t"` | 192 | 12 | 3 | 4 | 16 | 10 | `{2, 5, 8, 11}` | 0 | `{5, 8, 11}` | `[32, 64, 128]` |
| `"dinov2_s"` | 384 | 12 | 6 | 4 | 16 | 10 | `{2, 5, 8, 11}` | 0 | `{5, 8, 11}` | `[48, 96, 192]` |
| `"dinov2_s_reg4"` | 384 | 12 | 6 | 4 | 16 | 10 | `{2, 5, 8, 11}` | 4 | `{5, 8, 11}` | `[48, 96, 192]` |
| `"dinov2_b"` | 768 | 12 | 12 | 4 | 16 | 10 | `{2, 5, 8, 11}` | 0 | `{5, 8, 11}` | `[64, 128, 256]` |
| `"dinov2_b_reg4"` | 768 | 12 | 12 | 4 | 16 | 10 | `{2, 5, 8, 11}` | 4 | `{5, 8, 11}` | `[64, 128, 256]` |
| `"dinov2_l_reg4"` | 1024 | 24 | 16 | 4 | 16 | 10 | `{5, 11, 17, 23}` | 4 | `{11, 17, 23}` | `[64, 128, 256]` |

**ViT-aware neck scaling and parameter counts (`nc = 80`, `o2m`, `spec: 3`):**
Because the ViT encoder provides deep multi-layer global context, `ScalingV2::of` trims the `NeckV2` widths/depths on
medium-to-extra-large ViT hybrids (`m: max_channels = 512`, `l/x: max_channels = 384`, `neck_m = out3_m = out5_m = 1`)
while keeping `n`/`s` identical to CNN `folo2-n/s` (preserving zero-adapter Box + Cls CrossKD):

| Configuration (`nc = 80`) | backbone taps (`P2, P3, P4, P5`) | neck outs (`P3, P4, P5`) | unfused params | fused params | Notes |
|---|---|---|---:|---:|---|
| `folo2-s` + `vit_t` | 64, 256, 256, 384 | 128, 256, 384 | 9,877,680 | **9,076,240** | `< 9.50M` `yolo26s` budget |
| `folo2-l` + `dinov2_s` | 128, 384, 384, 384 | 256, 384, 384 | 31,192,000 | **29,405,568** | `~29.4M` DEIMv2-L / RF-DETR-Base class |
| `folo2-l` + `dinov2_s_reg4` | 128, 384, 384, 384 | 256, 384, 384 | 31,193,536 | **29,407,104** | `+1,536` params (4 register tokens) |
| `folo2-l` + `dinov2_s_reg4` + `sta_rich` | 128, 384, 384, 384 | 256, 384, 384 | 31,426,528 | **29,638,224** | `+232,992` unfused params (Rich-STA) |
| `folo2-l` + `dinov2_b` | 128, 384, 384, 384 | 256, 384, 384 | 96,536,176 | **94,749,232** | `~86M` Apache-2.0 DINOv2-Base backbone |
| `folo2-l` + `dinov2_b_reg4` | 128, 384, 384, 384 | 256, 384, 384 | 96,539,248 | **94,752,304** | `+3,072` params (4 register tokens) |
| `folo2-x` + `dinov2_l_reg4` | 160, 480, 480, 480 | 320, 480, 480 | 319,208,576 | **316,611,328** | `~304M` 24-block Apache-2.0 DINOv2-Large backbone |

**Architecture details:**
- **Patch embedding and dynamic 2-D positional encoding:** `backbone.patch_embed` (`Conv2d(in_channels → dim, 16×16, s=16, bias=true)`)
  embeds input images (`H, W` multiples of 32) onto a `(H/16) × (W/16)` token grid. Learned `backbone.pos_embed`
  (`[1, 40×40, dim]`, `base_grid = 40` matching 640 px) is added directly at 640×640 and bilinearly interpolated on the
  fly (`align_corners = false`, separable 1-D `F32` bilinear matrices with exact CPU/GPU autograd, cached per
  `(Device, src_len, dst_len)` for GPU `ForwardPlans`) for any other square or rectangular resolution (`480×480`,
  `384×640`, etc.).
- **Windowed + Global Pre-LN Transformer blocks (`backbone.block0..{depth-1}.*`):** each block applies `F32` Pre-LN
  (`norm1`, `LayerNorm(eps = 1e-6)`), fused `qkv: Linear(dim → 3·dim)` + multi-head self-attention in
  `active_attn_dtype` (`F16` Tensor Cores under AMP or `F16` inference with `F32` softmax, `F32` otherwise) +
  `proj: Linear(dim → dim)` + `F32` LayerScale (`ls1`, init `1e-2`), followed by `norm2` → `fc1: Linear(dim → 4·dim)` →
  `GELU` → `fc2: Linear(4·dim → dim)` + `F32` LayerScale (`ls2`), with a final `backbone.norm` (`LayerNorm(dim, eps = 1e-6)`).
  Global blocks (`{2, 5, 8, 11}` for depth 12, `{5, 11, 17, 23}` for depth 24) attend across all spatial tokens (plus
  optional `backbone.register_tokens` `[1, 4, dim]`) using `Tensor::flash_attn_with`.
  Non-global blocks use `resolve_window_grid(gh, gw, window_size)` (`vit_backbone/window.rs`):
  - When `window_size == 0` or `gh <= ws && gw <= ws`, attention runs globally via `Tensor::flash_attn_with` with zero padding.
  - When `gh % wh == 0 && gw % ww == 0` (e.g. `480×480`, `640×640`, `800×800` at `ws = 10`), non-global blocks take the
    exact zero-padding, zero-mask `Tensor::flash_attn_with` fast path.
  - On all non-divisible square and rectangular grids (e.g. `512..768` multi-scale training sizes, `384×640`, `416×640`),
    non-global blocks run **ViTDet padded windowed attention** with constant `(ws.min(gh), ws.min(gw))` windows: post-`qkv`
    spatial tokens are right/bottom zero-padded to `(ph, pw)`, partitioned into `(ph/wh) × (pw/ww)` windows, attended on
    GPU via key-padding masked FlashAttention-2 (`folo_gpu::try_vit_qkv_flash_attn_key_mask` /
    `folo_gpu::try_flash_attn_key_mask` across Tensor-Core `coop_f16` and portable `F32`/`F16` paths within `<= 8`
    storage buffers, reusing the bounded-LRU-cached `[1, num_win, 1, seq]` `F32` mask buffer zero-copy via
    `mask.reshape([num_win, seq])` broadcast as `win_idx = (bh / H) % num_win` with cache capacity `64` registered in
    `extra_plan_tensors` for GPU `ForwardPlans` replay — zero `[B*num_win, H, seq, seq]` score/probability materialization),
    with CPU and `< 8`-slot GPU fallback retained on explicit scaled dot-product attention (`matmul_scaled_as(..., F32)` +
    additive key-padding mask with `0.0` on valid register/spatial keys and `-1e9` on padded spatial keys — guaranteed
    `>= 1` valid spatial token per window so `F32` softmax never sees an all-masked row), and unpartitioned/sliced back to
    `(gh, gw)` before `proj` so padded positions contribute zero output and zero gradient. `auto_batch` (`footprint.rs` /
    `auto_batch/mod.rs`) accounts for the padded window tokens
    and per-window attention buffers on non-divisible resolutions — including checking the largest padded resolution below a
    window-divisible `multi_scale` upper bound. When `register_tokens > 0`, register tokens are prepended to every window
    and their attended outputs averaged across windows before the next block.
- **Spatial Tuning Adapter (STA, `backbone.sta_*`):** a compact 3-stage Conv+BN+SiLU stem (`sta_stem` s2 → `sta_s4` P2 →
  `sta_s8` P3 → `sta_s16` P4) extracts crisp local edge/small-object features. `sta_p2_proj` (`1×1` Conv+BN+SiLU) projects
  `sta_s4` to `P2`. ViT taps from `tap_layers` (`{5, 8, 11}` for depth 12, `{11, 17, 23}` for depth 24; the final block
  passes through `backbone.norm`) are reshaped to NCHW
  (stripping register tokens) and fused via `1×1` Conv+BN+SiLU: `sta_p3_proj` fuses `[up2(tap0), sta_s8]` into `P3`
  (backbone tap width `ch(512)` before `NeckV2`'s `out3` produces `ch(256)`), `sta_p4_proj` fuses `[tap1, sta_s16]` into
  `P4`, and `sta_p5_down` (depthwise `3×3` stride-2 Conv+BN with `Identity` activation, no SiLU) followed by
  `sta_p5_proj` (`1×1` Conv+BN+SiLU) produces `P5`. Spatial global average pooling of `P5` pairwise-averaged along
  channels produces `g_scene` (`[B, c9 / 2]` in `F32`) for `FullPadGate`.
- **Rich-STA (`sta_rich`, `backbone.sta_rich.*`, [`vit_backbone/rich_sta.rs`](../crates/folo-vision/src/model/v2/vit_backbone/rich_sta.rs)):**
  opt-in (`TrainConfig::v2_sta_rich`, on in `--recipe vit`, default `false` and omitted from JSON). The plain STA has one
  strided convolution per level. Rich-STA refines its three detail maps and adds a gated path from stride 4 to stride 8:

  ```text
  Refine(x)        = x + γ ⊙ Conv1×1(2c → c)(SiLU(Conv1×1(c → 2c)(DWConv5×5(x))))         each Conv with BatchNorm
  Inject(x4, x8)   = x8 + γ ⊙ sigmoid(Conv2d1×1(x8)) ⊙ Conv1×1(4·c4 → c8)(SPD(x4))
  s4 = Refine(sta_s4);  s8 = Refine(Inject(s4, sta_s8(s4)));  s16 = Refine(sta_s16(s8))
  ```

  `SPD` is the lossless `2×2` space-to-depth, so the injection sees every stride-4 pixel. Each `γ` is a 1-D LayerScale
  that starts at zero: turning `sta_rich` on for an existing ViT checkpoint changes no output until training moves `γ`,
  and the seeded initialisation of every other tensor stays the same. `fuse()` folds the BatchNorms and `γ` into the
  convolutions, so a fused model has no `γ` tensor. On `folo2-l` + `dinov2_s_reg4` it adds 231,120 fused parameters
  (29,638,224 in total, +0.8%); §11.8 has its latency. Its accuracy on COCO and RF100-VL has not been measured yet.
- **Per-block gradient checkpointing (`grad_checkpoint`):** opt-in training-only flag (`TrainConfig::grad_checkpoint` /
  `--set grad_checkpoint=true`, `VitStaBackbone::set_grad_checkpoint`, `FoloV2Model::set_grad_checkpoint`,
  `Detector::set_grad_checkpoint`; default `false`, omitted from serialized `TrainConfig` when `false`, never persisted
  in `.folo` inference `ModelConfig`, no-op on CNN / v1 models). When `grad_checkpoint && is_grad_enabled()`, each
  `VitBlock::forward_tokens` call runs under `folo_nn::checkpoint_module` (`folo_core::checkpoint`), saving only the
  block's `F32` input tokens and rematerializing QKV/FlashAttn/MLP intermediates on backward with identical weights,
  math, and gradients across CPU `F32`, GPU `F32`, GPU `F16` AMP, and frozen-backbone epochs (`freeze_backbone_epochs`).
  Runs under `no_grad` (including eval/inference and GPU `ForwardPlans`, where `!is_grad_enabled()`) bypass
  checkpointing with zero overhead (calling `.eval()` alone without `no_grad` still respects `is_grad_enabled()`).
  `auto_batch` (`footprint.rs`) reflects the per-block activation reduction so `--batch auto` scales micro-batch size up cleanly.
  Measured on RTX 4080 SUPER (`folo2-l + dinov2_s_reg4`, AMP + Tensor Cores): `640×640 B=8` drops from `6,425 → 2,571 MiB`
  peak live VRAM (`−60.0%`, `782 → 300 MiB/img`, `116.9 → 146.6 ms/step` `+25.4%`); `640×640 B=16` drops from
  `12,609 → 4,837 MiB` peak live (`−61.6%`, `13,903 → 6,283 MiB` pool held, avoiding WDDM paging); `800×800 B=8` drops
  from `9,955 → 3,828 MiB` peak live (`−61.5%`, `1,220 → 454 MiB/img`, `218.1 → 273.2 ms/step` `+25.3%`).
- **Optimizer grouping and transfer:** `StandardGroups` routes `pos_embed`, `register_tokens`, `ls1`, `ls2`, and
  `norm*.weight` to the no-weight-decay / no-Muon `bn` group (and all `.bias` tensors to `bias`). `Detector::backbone_parameters()`
  covers every ViT and STA parameter, so `backbone_lr_scale`, `backbone_layer_decay` (dynamically scaling across all 12
  or 24 transformer blocks), and `freeze_backbone_epochs` apply uniformly. Under `optimizer = auto` (`auto_rule >= 7`),
  any ViT run (configured via `--recipe vit`, `--set v2_vit_backbone=...`, or inherited via `--weights`) automatically
  selects `AdamW` (`lr0 = 5e-4`, `wd = 0.05`) with `backbone_lr_scale = 0.5` and `backbone_layer_decay = 0.85` unless
  overridden.
- **Apache-2.0 DINOv2 weight converter:** [`bench/distill/convert_dinov2_backbone.py`](../bench/distill/convert_dinov2_backbone.py)
  converts official Apache-2.0 `facebook/dinov2-small`, `facebook/dinov2-with-registers-small`,
  `facebook/dinov2-base`, `facebook/dinov2-with-registers-base`, and `facebook/dinov2-with-registers-large` checkpoints
  (via HuggingFace Hub, `transformers`, `timm`, or local `.safetensors`/`.pth`) into `.folo` weights files using
  FlexiViT bicubic pseudo-inverse `14×14 → 16×16` patch resampling, `align_corners = false` bilinear `pos_embed`
  interpolation (`37×37 → 40×40`), and per-model RGB `(x − mean) / std` folding into `patch_embed` for FOLO's `[0, 1]`
  RGB inputs (ImageNet stats for `dinov2_*`, `(0.5, 0.5, 0.5)` for `vit_t`, auto-reading `preprocessor_config.json` /
  `timm` data config when present, or explicit `--norm-mean` / `--norm-std`).
  Load directly with `folo train --weights dinov2_b_reg4_folo2l.folo --set v2_vit_backbone=dinov2_b_reg4 --set backbone_lr_scale=0.1`
  (partial transfer loads all 173/174 ViT tensors for depth-12 models or 342 ViT tensors for `dinov2_l_reg4` while
  keeping STA, `NeckV2`, and `LazyAlignHead` freshly initialized).
- **Constraints:** `vit_backbone` requires `family = "folo2"`, `spec >= 3`, and rejects CNN-backbone-only extensions
  (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers > 0`). CPU `int8` quantization (`folo quantize` / `set_int8`) and
  ONNX export currently target the CNN `BackboneV2` and return a clear unsupported error when `vit_backbone` is set.

### 11.8 Hierarchical ConvNeXt backbone (`convnext_backbone`, `model/v2/convnext_backbone/`)

Opt-in (`FoloV2Config::convnext_backbone`, `ModelConfig::convnext_backbone`, `TrainConfig::v2_convnext_backbone` /
`--set v2_convnext_backbone=...`, `--recipe convnext`; default `None`, omitted from JSON). A plain ViT has one stride-16
token grid, so its P2 and P3 lean on a small convolutional adapter. [`ConvNeXtBackbone`](../crates/folo-vision/src/model/v2/convnext_backbone/mod.rs)
has pretrained stages at the native strides 4, 8, 16 and 32 and emits the same `[P2, P3, P4, P5]` pyramid and
`g_scene` vector as the other backbones.

| `convnext_backbone` | stage widths | stage depths | parameters | default source of [`scripts/convert_backbone.py`](../scripts/convert_backbone.py) (Apache-2.0) |
|---|---|---|---:|---|
| `"convnext_t"` | 96, 192, 384, 768 | 3, 3, 9, 3 | 27,820,128 | `timm/convnext_tiny.fb_in22k_ft_in1k_384` |
| `"convnext_s"` | 96, 192, 384, 768 | 3, 3, 27, 3 | 49,454,688 | `timm/convnext_small.fb_in22k_ft_in1k_384` |
| `"convnext_b"` | 128, 256, 512, 1024 | 3, 3, 27, 3 | 87,566,464 | `timm/convnext_base.fb_in22k_ft_in1k_384` |

The parameters column counts the pretrained tensors, without the laterals. Neck widths and depths follow the ViT rule of
§11.7. Whole detectors (`nc = 80`, `o2m`, `spec: 3`):

| Configuration | unfused params | fused params |
|---|---:|---:|
| `folo2-s` + `convnext_t` | 32,020,016 | 31,219,024 |
| `folo2-l` + `convnext_s` | 58,168,336 | 56,382,672 |
| `folo2-x` + `convnext_b` | 100,776,512 | 98,180,800 |

Forward latency of the fused models at `640×640`, batch 1, median of 8 (CPU) and 12 (GPU) interleaved rounds. The
machine was an i7-1360P laptop with an Iris Xe GPU that ran other builds at the same time, so read the numbers as
ratios:

| Configuration | CPU `F32` | GPU `F16`, `ForwardPlans` |
|---|---:|---:|
| `folo2-s` (CNN) | 146 ms | 98 ms |
| `folo2-s` + `convnext_t` | 991 ms | 547 ms |
| `folo2-l` (CNN) | 474 ms | 489 ms |
| `folo2-l` + `convnext_s` | 1,858 ms | 1,021 ms |
| `folo2-l` + `dinov2_s_reg4` | 1,101 ms | 828 ms |
| `folo2-l` + `dinov2_s_reg4` + `sta_rich` | 1,165 ms | 848 ms |

**Architecture:**

```text
Block(x)  = x + γ ⊙ Linear(4d → d)(GELU(Linear(d → 4d)(LN(DWConv7×7(x)))))
stem      = LN(Conv2d(3 → d0, 4×4, s = 4))
stage k   = Block repeated depth[k] times;   down k = Conv2d(d(k−1) → dk, 2×2, s = 2)(LN(x))
P2..P4    = Conv1×1(LN(stage k)), with the LN of the next downsampler;   P5 = Conv1×1(cnx_norm(stage 3))
```

- Tokens stay channels-last `F32` between the operations. LayerNorm (`eps = 1e-6`), the residual sum and the LayerScale
  `γ` (1-D, initialised at `1e-6`) run in `F32`. The convolutions and the two linear layers run in `F16` under autocast
  and in `F16` inference.
- GELU is the tanh approximation, like everywhere in FOLO. The published weights were trained with the exact `erf` form.
  With `facebook/convnext-tiny-224` on one synthetic `224×224` image, FOLO's features differ from HuggingFace
  `transformers` with tanh GELU by at most `2.3e-6` (relative L2), and from the original with exact GELU by `0.06%` at
  P2 and `0.9%` at P5.
- The laterals `cnx_p2` to `cnx_p5` (`1×1` Conv+BN+SiLU) map the stages to the neck widths. Each reads the features
  behind the LayerNorm that the pretrained network applies to them anyway, so no level needs an extra norm.
- Tensor names under `backbone.`: `cnx_stem.{conv,norm}`, `cnx_down<1..3>.{norm,conv}`,
  `cnx_stage<k>.block<j>.{dwconv,norm,pwconv1,pwconv2,gamma}`, `cnx_norm`, `cnx_p<2..5>`. The no-weight-decay `bn` group
  takes the norms and every 1-D `gamma`. Learning-rate depths: §8.1.
- There is no stochastic depth.

**Training from pretrained weights:**

```sh
python scripts/convert_backbone.py --backbone convnext_s --scale l --output convnext_s.folo
folo train --data coco.yaml --recipe convnext --weights convnext_s.folo      # trains folo2-l
```

`--weights` takes the scale from the file, so pass `--scale` to the converter and leave `--model` out.

The converter accepts the HuggingFace `transformers` and the `timm` tensor names, folds the ImageNet normalisation into
the stem, and stops when a source tensor is missing, unexpected or has another shape. `--weights` then loads all backbone
tensors; the laterals, neck and head start fresh. `optimizer = auto` resolves as for ViT runs (§8.2). With `--amp`, expect
the loss scale to drop and the first few updates to be skipped (§8.8): in flat image areas the gradients of the
pretrained stem and first stage are too large for `F16` at the initial scale. In one run it fell from 65,536 to 1,024.

**Constraints:** requires `spec >= 3` and excludes `vit_backbone`, `sta_rich`, `wide_p5`, `spatial_pe`, `area_attn` and
`aifi_layers`. ONNX export works in `F32` and `F16`. CPU `int8` quantization is not supported. Detection accuracy on
COCO and RF100-VL has not been measured yet.

`--recipe convnext` turns on the sparse query refiner, like `frontier` and `vit`, and ONNX export refuses models that
have it (§11.4). For a model to export, train with `--set v2_sparse_refine_k=0 --set v2_sparse_refine_layers=0
--set sparse_aux_gain=0 --set sparse_cdn_gain=0`.
