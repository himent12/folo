# `src/lib/video/` — Video active-learning engine

Pure, deterministic TypeScript modules powering video frame scanning, triage, anti-leakage splitting, labeling/training handoff, and matched before/after evaluation comparisons in FOLO Studio.

| Module | What it holds |
|---|---|
| `dhash.ts` | Bit-exact 64-bit perceptual `dHash` (`dhashRgba`, `dhashRgb`) matching Rust `crates/folo-data/src/audit.rs::dhash_image`, `64x36` local mean-luminance grid signatures (`lumaGrid64x36Rgba`, `lumaGrid64x36Rgb`, `lumaGridsNearDuplicate`), hex formatting/parsing, exact popcount `hammingDistance`, and thresholds. |
| `sampling.ts` | Bounded long-video temporal burst sampling and independent representative holdout planning (`planVideoSampling`): whole-clip splitting for multi-clip inputs, guard-gapped contiguous time blocks for single clips, and burst-boundary reset flags (`isBurstStart`). |
| `signals.ts` | Frame-level active-learning signal scorers: `boxIoU`, `scoreUncertainty` (borderline confidences and overlapping multi-class conflicts), `DisappearanceDetector` (interior track drops, bridged flicker detection, sudden empty-frame drops, explicit `track_id` + greedy IoU fallback, burst `reset()`), and `scoreModelDisagreement` (two-model greedy IoU comparison). |
| `effective.ts` | Pure execution-settings compatibility helpers (`describeEffectiveMismatch`, `effectiveSettingsMatch`) comparing every execution-affecting field of `POST /api/val` `EffectiveInference` payloads while ignoring metadata-only fields (`checkpoint_profile`, `notes`, `overrides`, `preset`). |
| `ranking.ts` | Deterministic top-K diverse review selection (`selectReviewFrames`, `framesAreNearDuplicates`, `computePriorityScore`) with two-stage `contentKey` + `dHash` + `64x36` local luma deduplication, `val` quota reservation, cross-split guard-gap enforcement, and honest matched-settings evaluation comparison (`compareBeforeAfter`). |
| `scanner.ts` | Decoupled video scan loop (`scanVideoClips`, `VideoFrameSource`, `createHtmlVideoFrameSource`, `FrameDetector`, `createServerFrameDetector`, `createWasmFrameDetector`, `encodeFrameToJpeg`, `encodeRgbaToBmp24`) with abortable seeking, ByteTrack burst resets, and bounded JPEG blob memory. |
| `handoff.ts` | End-to-end labeling/training/evaluation handoff (`toUploadMeta`, `uploadVideoSelectionToJob`, `buildVideoDatasetRequest`, `exportReviewedVideoDataset`, `buildFineTuneTrainConfig`, `startConfirmedFineTune`, `waitForTrainingRun`, `evaluateBeforeAfterModels`). |
| `fixtures.ts` | Deterministic headless `800x450` fixed-camera court synthetic video sources (`renderCourtFrameRgba`, `createSyntheticVideoSource`, `createLoopedStressSource`) for Vitest orchestration and 30-minute loop stress tests. |
| `video.test.ts` | Deterministic unit suite for `dhash.ts`, `sampling.ts`, `signals.ts`, and `ranking.ts`. |
| `orchestration.test.ts` | End-to-end Vitest orchestration suite covering `scanVideoClips`, 30-minute looped stress & cancellation, `handoff.ts` against `MockApi`, and PR #1236 API client/mock parity. |
