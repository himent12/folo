# folo-data

folo-data reads datasets and turns them into training batches: YOLO, COCO and Pascal VOC readers, image decoding,
letterbox and resize, box-aware augmentation, deterministic multi-label stratified splitting, duplicate and
cross-split leakage auditing, a deterministic multi-threaded data loader and procedural synthetic datasets. It
depends on no other workspace crate (not even folo-core): it hands out plain buffers (`Vec<f32>` images in `NCHW`
and `[batch_idx, class, cx, cy, w, h]` target rows) that the trainer wraps in tensors, and it carries its own seeded
RNG (`src/rng.rs`). folo-vision, folo-bench, folo-server, folo-mcp, folo-cli, folo-wasm and FOLO Desktop
(`apps/desktop`) depend on it. [DATA.md](../../docs/DATA.md) describes the formats, the augmentation parameters and
the determinism rules.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate docs with an example, and the re-exports |
| `src/dataset/` | `mod.rs` (the `Dataset` trait, `Split`, `Format`, `open` / `open_with`, format detection, `LoadReport`), `yolo.rs` and `labels.rs` (YOLO), `soft_scores.rs` (optional `<root>/soft_scores.jsonl` per-box pseudo-label score sidecar), `coco/` (`mod.rs`, `parse.rs`: single-pass streaming COCO instances JSON reader with optional `ann["score"]`), `voc/` (`mod.rs`, `resolve.rs`, `xml.rs`: zero-dependency Pascal VOC XML reader), `cache/` (the on-disk scan cache: `mod.rs`, `probe.rs`, `coco.rs`, `tests.rs`) |
| `src/image.rs` | `Image`, decoding with EXIF orientation, encoding, `Sample` |
| `src/bbox.rs` | `BBox`, normalised centre format |
| `src/letterbox.rs` | Letterbox resize (`apply`, `apply_planar_f32`, `apply_rgb0_u8`, row-selective `apply_selected_rows`) with thread-aware row banding and exact box mapping both ways |
| `src/simd/box_inference.rs` | AVX2 box averaging directly into planar floats or packed RGB0 for exact 2× and 3× inference reductions |
| `src/resize.rs`, `src/warp/` | Bilinear resize (including viewport-cropped `resize_region`) and affine warp of 8-bit RGB images (`warp/mod.rs`, `warp/tests.rs`: reads a `Plane` of inline tiles with gap-only border fill, so a mosaic needs no canvas; also fuses warp, HSV, flips and planar conversion in one pass for scales down to `1/32`) |
| `src/simd/` | Bit-exact AVX2/FMA SIMD kernels and scalar fallbacks (`mod.rs`, `tests.rs`): `planar.rs` (32-wide RGB → planar `u8`/`f32` and packed `RGB0` `u32`, row flip, mixup blend, `RGBA`/`L8` → `RGB`), `bilinear/` (`mod.rs`, `hinterp.rs`, `warp.rs`: vertical blend and horizontal fixed-point interpolation for resize and warp), `box_filter.rs` (vertical row sum and horizontal box-downsample reduction), `hsv/` (`mod.rs`, `fused.rs`: gather-free AVX2/FMA division-free hexcone HSV and 16-pixel unrolled L1-fused warp/RGB → HSV → flip → planar passes) |
| `src/augment/` | `mod.rs` (`AugmentConfig`), `copy_paste.rs` (box-level copy-paste with IoA guard and AVX2 bilinear crop blit), `geometry.rs` (affine, flips), `hsv.rs`, `mosaic.rs` (mosaic, mixup, pixel-independent `MosaicPlan`, `warp_viewport`), `photometric.rs` (3×3 box blur, luminance grayscale, mild random erasing), `source.rs` (`Fetched`, `FetchedSample`, `LetterboxTile`, `ProducedMeta`), `pipeline.rs` (`TrainTransform`, the training transform with viewport-cropped tile resizing and optional VFM P5/P4/P3 alignment), `pipeline_tests.rs` (planar parity tests) |
| `src/vfm/` | `mod.rs` (`.fvfm` v1 precomputed Vision Foundation Model dense feature bank: `VfmStore`, multi-dir lookup, thread-safe positional reads), `warp.rs` (shared exact augmentation-aligned P5/P4/P3 bilinear warping, copy-paste/mixup/flip alignment, and pyramid batch collation reusing each donor record read), `tests.rs` (store validation, deep suffix lookup, collision disambiguation, concurrent read, and shared donor read tests) |
| `src/loader/` | `mod.rs` (`DataLoader::epoch_len`, `DataLoader::epoch_shard` for balanced views of a shared shuffle, `DataLoader::new_val_canvases` for per-image validation sizes, `DataLoader::new_rect` for fixed canvases and square multi-scale batching with deterministic samples across worker counts and optional `VfmStore` P5/P4/P3 collation), `workers.rs` (persistent worker + collator thread pool reused across epochs with warm `buffers::pooled` TLS pools), `gate.rs` (lock-free atomic claim cursor, zero-lock watermark advance, and sharded power-of-two batch-allocation ring), `rfs.rs` (opt-in class-balanced Repeat-Factor Sampling, Gupta et al. 2019, with constant epoch length and `O(N)` systematic fractional sampling), `config.rs` (`LoaderConfig` including `repeat_factor_t` and `vfm`/`vfm_p4`/`vfm_p3`, `Batch`, `ImageMeta`, `Throughput`, and multi-scale helpers), `canvas.rs` (`DataLoader::new_val_by_image` and validation canvas checks), `pool.rs` (`BatchBufPool`, `BatchRecycler`, `BatchAlloc`, disjoint planar `Slot`s), `tests.rs` (multi-scale, persistent-pool, LSJ, and RFS loader unit tests) |
| `src/ram_cache.rs` | Shared `RamCache` (`Arc<RamCache>` via `DataLoader::new_with_shared_ram`) for decoded images with square, rectangular or full-resolution storage |
| `src/synthetic/` | `mod.rs` (the shapes generator, `write_yolo`, `SyntheticDataset`), `raster.rs` (rasteriser, backgrounds), `math.rs` (IEEE-exact sine, cosine, powers of two, and natural logarithm from basic operations), `tests.rs` (golden digests) |
| `src/world/` | World-model episode pipeline: `types.rs` (`ActionSpace`, `Action`, `DoneFlag`, `EntityState`, `event`, `StepInfo`, `StepOut`, `WindowMeta`), `manifest.rs` (`world.yaml`), `shard.rs` (`.fep` v1 binary shards with FNV-1a digest & owned `Arc<[u8]>` random-access reader), `dataset.rs` (`WorldDataset`, `LoadedWorldDataset`, `open_world`, loose `frames` + `steps.jsonl`), `multi.rs` (`MultiWorldDataset`, `DomainBalanceMode::{Concat, EqualPerDomain}`, `merge_box_sidecars` with namespaced episode IDs), `ram_cache.rs` (`WorldRamCache` sharing the 80% RAM budget), `augment.rs` (temporally consistent HSV, brightness/contrast, white-balance colour temperature, BT.601 grayscale, 3×3 box blur, Irwin-Hall sensor noise, pre-resize crop/zoom & replicate-edge translation with `FrameBox` remapping, and action-mapped flip), `boxes/` (`mod.rs`, `export.rs`: entity bounding-box bridge: `env_entity_classes` for all 10 worlds, `FrameBox`, `entities_to_frame_boxes`, zero-`libm` `render_object_mask`, additive `<split>_boxes.json` `WorldBoxSidecar` storage, and atomic staged `export_world_split_to_yolo`), `loader/` (`mod.rs`, `index.rs`, `window.rs`, `collate.rs`: deterministic multi-threaded `SequenceLoader` with opt-in `load_boxes`), `check.rs` (`check_world`, opt-in scene-cut warnings), `scene_cut.rs` (deterministic zero-`libm` RGB L1 + 3×16 histogram shot-boundary detection: `SceneCutConfig`, `SceneCutDetector`, `detect_scene_cuts`, `split_into_shots`, `detect_dataset_scene_cuts`), `stats.rs` (`WorldDatasetStats`), `split.rs` (episode-level splitter preserving box sidecars), `pack.rs` (loose -> `.fep` & deterministic ustar tar `pack_world` preserving box sidecars), `metrics.rs` (IEEE-exact `mse`, `l1`, `psnr`, 7×7 `ssim`, `motion_delta_l1`, `track_entities_by_color`), `import/` (`mod.rs`, `align.rs`, `episodes.rs`, `flip.rs`, `log/` [`mod.rs`, `csv.rs`, `jsonl.rs`, `values.rs`], `writer.rs`, `video.rs`: custom world dataset importers `import_frames_with_log`, `import_frames_passive`, `import_video_with_log` and `import_video_passive` via `ffmpeg` with chunking, `import_episodes_jsonl` for RL/robotics exports, and `infer_flip_action_map` including passive `"noop"`/`"passive"`/`"none"` symmetry), `env/` (`arena`, `breakout`, `drive` core worlds; `pong`, `snake`, `shooter`, `pacman` 2D arcade worlds; `fps3d/` [`mod.rs`, `render.rs`], `flight3d/` [`mod.rs`, `render.rs`], `racer3d/` [`mod.rs`, `render.rs`] 3D game worlds, with screen-space `render_boxes`; `procedural/` [`mod.rs`, `spec.rs`, `domain_rand.rs`, `validate.rs`, `sim.rs`, `physics.rs`, `render.rs`, `tests.rs`]: data-driven JSON `ProceduralEnvSpec` + `ProceduralEnv` with deterministic per-reset `ProceduralDomainRandConfig`), `policy/` (`mod.rs`, `core.rs`, `arcade.rs`, `game3d.rs`: `PolicyKind::{Random, Paired, Expert, Mixed}`), `synth.rs` (`write_world_synth`, optional `include_boxes`) |
| `src/audit.rs` | `LoadedDataset::audit()` / `audit_dataset` / `audit_dataset_with`: streaming 128-bit content-hash duplicate and cross-split (`train`↔`val`/`test`) leakage audit plus optional 64-bit `dHash` perceptual near-duplicate detection (`dhash_image`, `dhash_bytes`, `dhash_file`, `hamming_distance`, `AuditReport::near_duplicate_image_count`) |
| `src/check.rs` | `folo dataset check`: one `CheckIssue` per problem (including cross-split leakage and VOC diagnostics) |
| `src/convert/` | `mod.rs` (`convert::convert`: writes an opened dataset as YOLO, COCO, or Pascal VOC, plus shared atomic-write and link helpers), `coco.rs` (`export_coco`, `CocoExportOptions`, `CocoImageMode::{Copy, Link, Reference}`: spec-compliant streaming atomic COCO instances JSON exporter), and `voc.rs` (`export_voc`, `VocExportOptions`, `VocImageMode::{Copy, Link, None}`: configurable Pascal VOC XML exporter with 1-based/0-based coords and atomic writes) |
| `src/curate/` | `mod.rs` (`remap_classes`, `filter_dataset`, `write_filtered`), `merge.rs` (`merge_datasets`, `write_merged`, `merge_paths`: multi-dataset merging YOLO / COCO / VOC -> YOLO with class unification/remapping and collision-safe exclusive writes), and `dedup.rs` (`deduplicate_dataset`, `write_deduplicated`, `deduplicate_path`: exact & perceptual `dHash` near-duplicate deduplication reusing `audit.rs` with `dry_run` preview, `DedupKeepPolicy`, `CrossSplitPolicy`, and safe YOLO materialisation) |
| `src/split.rs` | `split_dataset`, `split_indices`, `write_split`: seeded multi-label stratified `train`/`val`/`test` splitting |
| `src/unfinished.rs` | The `.folo-unfinished` marker: `claim`, every writer's first step, makes it in an empty folder; readers refuse it |
| `src/pack.rs` | A dataset as one tar stream in the canonical YOLO layout, for another FOLO server |
| `src/stats.rs` | `DatasetStats`, the `stats` object of docs/API.md |
| `src/guard.rs` | An optional process-wide read guard (`folo mcp --confine` installs one) |
| `src/par.rs` | Row parallelism that the loader's worker threads switch off |
| `src/buffers.rs` | Reuse of image-sized buffers, row scratch, bounded TLS `box_downsample` scratch, and per-thread file-read buffers (`read_file_bytes`) on loader and inference threads (no page faults per sample) |
| `src/paths.rs` | Path helpers shared by `folo dataset check --json` and the server |
| `src/rng.rs` | xoshiro256++ seeded through SplitMix64 |
| `src/error.rs` | `DataError` and `Result` |
| `src/test_util.rs` | Unit-test fixtures for seeded RGB data, VFM feature banks and bitwise comparisons |
| `tests/common/` | Shared integration fixtures for files and images, batch loading (`loader.rs`), episodes and sidecars (`world.rs`), sequences and world datasets |
| `tests/` | `formats.rs` (YOLO / COCO parsing, detection, EXIF), `soft_scores.rs` (COCO `ann["score"]` and YOLO `soft_scores.jsonl` loading, validation, cache invalidation, curation/export/pack preservation, and exact lockstep weight propagation through every augmentation and loader mode), `voc_split_audit.rs` (Pascal VOC XML, stratified splitting, duplicate & leakage audit), `curate.rs` (multi-dataset merge, class remap, subset filter, perceptual `dHash` near-duplicate leakage, and exact / `dHash` deduplication with `dry_run`, keep/cross-split policies, safe YOLO materialisation, and unreadable handling), `export.rs` (spec-compliant COCO export across `Copy`/`Link`/`Reference` modes and configurable Pascal VOC XML export across `Copy`/`Link`/`None` and 1-based/0-based modes, plus `dHash` brightness/EXIF/VOC round-trip auditing), `augment.rs` (boxes stay on their pixels, fused planar parity), `vfm/` (`main.rs`, `dual_scale.rs`: `.fvfm` multi-dir `VfmStore`, exact letterbox/flips/random-affine/mosaic4/mixup/copy-paste/multi-scale P3/P4/P5 bilinear alignment, zero RNG perturbation, and missing-image masking), `loader.rs` (determinism, shutdown, rectangular geometry and cache parity), `golden.rs` (digests of the loader's batches, bit for bit), `pack.rs`, `synthetic.rs`, `tools.rs` (check and convert), `unfinished.rs` (`.folo-unfinished` marker claim and refusal), `guard.rs` (its own binary: a guard stays installed for the process), `world_format.rs` (`.fep` codecs, loose frames, tar stream, unfinished refusal), `world_loader.rs` (multi-worker bit-exact determinism, start padding, episode boundary non-crossing, RAM cache parity, early drop), `world_envs.rs` (all 10 core/2D arcade/3D environments: golden digests, determinism, `clone_box` divergence, policies, IEEE metrics, action sanitization, mechanics, and termination), `world_check_stats.rs` (world integrity checker, corruption/leakage/degeneracy detection, stats & re-splitting), `scene_cut.rs` (deterministic RGB L1 + histogram shot-boundary detection, streaming `SceneCutDetector`, `split_into_shots`, `detect_dataset_scene_cuts`, and opt-in `check_world` scene-cut warnings), `world_import.rs` (CSV/JSONL frame-log import, multi-episode & `episodes.jsonl` import, `ffmpeg` video import & chunking, and automatic `infer_flip_action_map`), `world_boxes/` (all 10 environment entity class maps & screen-space `render_boxes`, `FrameBox` conversion, `render_object_mask`, `<split>_boxes.json` sidecar round-trip & preservation across `pack`/`split`, `SequenceLoader` `load_boxes` + per-frame resize + `WorldRamCache` + `StartPadding` + `flip_lr` parity, and staged atomic `export_world_split_to_yolo` validation), `world_domain_generalization.rs` (window-consistent photometric/sensor/crop/translate augmentation + `FrameBox` remapping & worker determinism, per-reset `ProceduralEnv` domain randomization + `render_boxes` alignment, and `MultiWorldDataset` `EqualPerDomain` + unified `WorldBoxSidecar` + `SequenceLoader`), `fixtures/jpeg/` (JPEG decoder parity fixtures embedded by `src/image.rs` unit tests), `common/` (shared fixtures, including `sequence.rs` for epoch and batch parity checks and `world_dataset.rs` for counting frame reads and overriding box sidecars) |
| `benches/pipeline.rs` | Stage timings and `DataLoader` images/s |
| `benches/letterbox.rs` | Host inference preprocessing time and images/s for decoded RGB frames |
| `benches/loader_throughput.rs` | Paired multi-epoch CPU concurrency, LSJ `[0.1, 2.0]`, Copy-Paste, and multi-scale `[480..800]` throughput benchmark |
| `examples/` | `shapes.rs` (the MODEL.md §10.6 shapes dataset), `synth_sheet.rs` (a contact sheet of synthetic images), `aug_stats.rs` (statistics of the training transform's output), `open_time.rs` (times opening a dataset), `loader_profile.rs` (time and allocations of each stage of a training sample) |

## Start here

1. `open` and `LoadedDataset` in `src/dataset/mod.rs`: how a folder becomes a dataset, and what the load report
   records.
2. The `Dataset` trait in the same file: labels in memory, images decoded on `get`.
3. `DataLoader` in `src/loader/mod.rs`: how samples are ordered, seeded, multi-scale sized and batched.
4. `TrainTransform::train` in `src/augment/pipeline.rs` applies the epoch schedule from `AugmentConfig`
   before sampling. The affine step in `geometry.rs` supports symmetric and large-scale jitter.
5. `Letterbox` and `letterbox` in `src/letterbox.rs`: the letterbox geometry that validation and folo-vision's
   predictor use.

## Common changes

| To do this | Touch these files |
|---|---|
| Add an augmentation | The function in `src/augment/` (a new file gets `mod` and `pub use` in `augment/mod.rs`); its parameter in `AugmentConfig` (`augment/mod.rs`); the step in `TrainTransform` (`augment/pipeline.rs`); a box / pixel check in `tests/augment.rs`; DATA.md (Augmentation) and MODEL.md §8.6. To expose it over the API: `Augment` in `crates/folo-api/src/runs.rs`, `TrainConfig::from_api` in `crates/folo-vision/src/train/config/mod.rs`, and API.md |
| Change how YOLO or COCO is read | `src/dataset/yolo.rs`, `labels.rs` or `coco/`; `tests/formats.rs`; DATA.md (Formats). When a probe or a label parse returns something else, bump `FORMAT` in `src/dataset/cache/mod.rs` |
| Add a dataset check | `src/check.rs`; `tests/tools.rs`; DATA.md (Validation, auditing, splitting and conversion) |
| Add a synthetic shape | `SHAPES` and `shape_prims` in `src/synthetic/mod.rs` (primitives in `raster.rs`); `tests/synthetic.rs`; DATA.md (Synthetic shapes) |

## Tests and benchmarks

```sh
cargo test -p folo-data
RAYON_NUM_THREADS=1 cargo bench -p folo-data --bench letterbox
cargo bench -p folo-data --bench pipeline [-- --data PATH --workers 1,8 --cache ram ...]
cargo run --release -p folo-data --example synth_sheet -- out.png [seed] [--boxes] [--augment] [--all]
```

Nothing here needs a GPU, and no test is `#[ignore]`d. Fixtures are written by the tests themselves, into
`folo_test_support::TestDir` folders.

## Further reading

- [ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [DATA.md](../../docs/DATA.md): formats, scan cache, augmentation, the loader and its determinism.
- [MODEL.md](../../docs/MODEL.md) §8.6 (data and augmentation in the recipe) and §9.2 (letterbox).
- Neighbours: [folo-vision](../folo-vision/README.md) (the trainer that drives the loader),
  [folo-bench](../folo-bench/README.md) (decodes images through `folo_data`).
