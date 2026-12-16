# Compact FOLO-n

The [Nano head](../MODEL.md#compact-nano-box-head) has two separate jobs. Its
spatial filters combine evidence from nearby features. Its last projection
describes four probability distributions. The original design uses 64 channels
for both jobs. Narrowing only the hidden layers keeps all 16 choices for each
edge. It also keeps the anchors, bin locations and output ordering identical,
so the original detector can supervise the new head directly.

## Fit the replacement head

Start with an unfused one-to-many FOLO-n checkpoint. For the COCO run the
source was `folo-n-coco-v6.folo` with SHA-256
`3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`.
The input dataset supplies training images. No validation labels or images
enter this fit. Use a GPU with F16 support and a new output filename.

```sh
FOLO_GPU_TENSOR_CORES=1 cargo run --profile fast -p folo-vision --example compact_box -- \
  folo-n-coco-v6.folo /data/coco warm.folo 16 7350
```

Each step has one frozen backbone and neck evaluation. The fused F16 teacher
returns the three pyramid inputs and the original logits. Only the replacement
box towers run with gradients, using the same three inputs widened to F32.
Matching backbone, neck and class weights transfer unchanged. The optimizer
updates only `head.box.*`, and only those layers update their BatchNorm buffers.
The output is an unfused F32 detector, suitable for further training.

The loss uses the [dense distillation](../MODEL.md#89-distillation-distill-opt-in)
implementation with class gain zero, DFL gain one, temperature 1.5 and
normalizer `20 × batch`. AdamW uses a cosine schedule from 0.003 toward
0.00005. The last two arguments set batch size and maximum updates. With no
limit the fit consumes one shuffled epoch of complete batches. This run used
117,600 training images at 640×640. The model initializer and data order
are seeded. Exact bytes can depend on the GPU and execution backend.

## Check the warm start

```sh
folo val --model warm.folo --data /data/coco --device gpu:0 --batch 16 \
  --imgsz 640 --conf 0.001 --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --coco --json
folo export --model warm.folo --format folo-f16 --output warm-f16.folo
```

These measurements cover one square input per COCO val2017 image, all
5,000 images, F32 inference and the same [scoring rule](rank-decoder.md).
The initial replacement loses 0.76 AP before joint fine-tuning.

| Model | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|
| Original Nano v6 | 39.38 | 55.69 | 42.49 | 19.83 | 42.28 | 56.61 |
| Compact after box fit | 38.63 | 55.31 | 41.76 | 18.93 | 41.64 | 56.29 |

The warm checkpoint has 2,366,352 trainable parameters. Its fused F16
export occupies 4,736,112 bytes including the header. Optional DFL-Rank
coefficients live in the runtime. The frozen teacher is absent from the
export and inference needs no second view.
