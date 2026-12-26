# `src/routes/video/` — Active learning from video screen

Modular UI and reactive controller backing `#/datasets/label/video` ([`VideoActiveLearning.tsx`](../VideoActiveLearning.tsx)), built on [`src/lib/video/`](../../lib/video/README.md).

| File | Responsibility |
|---|---|
| `handoffStore.ts` | Connection-scoped one-shot stash (`setPendingVideoHandoff` / `consumePendingVideoHandoff`) transferring a loaded video `File` and `modelId` from Playground without serializing blobs into URLs. |
| `helpers.ts` | Pure step/filter types, positive capability check (`videoFeatureState`), timestamp/delta formatters, badge metadata, and synthetic demo fixture builders (`createDemoThreeClips`, `createDemoLoopedStressClip`). |
| `classMap.ts` | Pure class-name validation and remapping (`resolveUploadClassMapping`) ensuring proposed box class indices map unambiguously onto the target Labeling job before job creation or upload. |
| `reviewGateState.ts` | Step 3 and Step 4 reactive controller (`createReviewAndEvalState`): job-scoped review gate & reserved-test inspection, debounced split preview, Random holdout-retirement guard, confirmed fine-tuning with immutable `LaunchedRunContext`, live run watch, and pinned `/api/val` evaluation with `EvalResultContext`. |
| `state.ts` | Root workflow controller (`createVideoActiveLearningState`): `hub.epoch` and workflow-generation isolation, positive `label_provenance` / `label_video_splits` capability gating, cancellable multi-clip loading & bounded scans, preview object-URL cleanup, class-validated upload, and composition of `reviewGateState.ts`. |
| `Controls.tsx` | Step action gates and status banners, responsive field groups, numeric inputs and checkpoint selectors. |
| `FootagePanel.tsx` | Step 1 UI: multi-clip dropzone/picker, per-clip role selector, synthetic demo loaders (mock mode), model/runtime/sampling settings, and live cancellable scan progress. |
| `ReviewQueuePanel.tsx` | Step 2 UI: KPI summary, reason & split filters, protected untouched representative test holdout section, ranked hard-frame cards (including `0 boxes (empty)` badges), class-mapping validation/remap notices, and Labeling job upload with `ReservedTestUploadConflictError` handling. |
| `FineTunePanel.tsx` | Step 3 UI: `?job=<id>` / job attachment, unreviewed reserved test holdout gate (`UnreviewedTestHoldoutError` prevention), Random holdout-retirement confirmation, live split preview, job-scoped dataset export, explicit confirmation `Dialog` before fine-tuning, and live run progress tracker. |
| `BeforeAfterPanel.tsx` | Step 4 UI: matched-settings `/api/val` runner (`EvalComparisonReport`), explicit evaluated dataset & model identities, `checkpoint_val` disclosure, `unmatched` evaluation layout with directional deltas and class verdicts suppressed, and per-class regression table. |
| `testHelpers.ts` | Shared Vitest/happy-dom fixture and DOM helpers (`makeBmpFile`, `addFrame`, `trainingJob`, `openJob`, `makeSelectedFrame`, `makeValReport`, `makeEffective`, `stubHtmlVideoMetadata`, `openUploadQueue`) reused across the video UI test suites. |
| `videoWorkflow.test.tsx` | Vitest + happy-dom end-to-end UI suite covering routing, Playground handoff, scanning/cancellation, upload conflicts, review gate, fine-tune confirmation, and honest before/after evaluation states. |
| `lifecycle.test.tsx` | Vitest + happy-dom regression suite covering class-name remapping/mismatch refusal, job-switch isolation, immutable launch context, Reset/`hub.epoch` async cancellation, legacy server positive capability checks, cancellable clip loading, and debounced split preview. |
| `beforeAfterEffective.test.tsx` | Vitest + happy-dom unit and DOM suite verifying held-out `/api/val` `EffectiveInference` compatibility checks, legacy raw matching across published COCO baselines vs custom checkpoints, delta suppression on execution mismatches, and older-server fallback. |
