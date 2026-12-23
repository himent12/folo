# `src/routes/video/` — Active learning from video screen

Modular UI and reactive controller backing `#/datasets/label/video` ([`VideoActiveLearning.tsx`](../VideoActiveLearning.tsx)), built on [`src/lib/video/`](../../lib/video/README.md).

| File | Responsibility |
|---|---|
| `handoffStore.ts` | Connection-scoped one-shot stash (`setPendingVideoHandoff` / `consumePendingVideoHandoff`) transferring a loaded video `File` and `modelId` from Playground without serializing blobs into URLs. |
| `helpers.ts` | Pure step/filter types, timestamp/delta formatters, badge metadata, and synthetic demo fixture builders (`createDemoThreeClips`, `createDemoLoopedStressClip`). |
| `state.ts` | Reactive `fw` controller (`createVideoActiveLearningState`) coordinating multi-clip ingestion, bounded scans with abort/disposal hygiene, preview object-URL cleanup, Labeling upload, review-gate checks, split preview/export, confirmed fine-tune launch, and pinned `/api/val` evaluation. |
| `FootagePanel.tsx` | Step 1 UI: multi-clip dropzone/picker, per-clip role selector, synthetic demo loaders (mock mode), model/runtime/sampling settings, and live cancellable scan progress. |
| `ReviewQueuePanel.tsx` | Step 2 UI: KPI summary, reason & split filters, protected untouched representative test holdout section, ranked hard-frame cards (including `0 boxes (empty)` badges), and Labeling job upload with `ReservedTestUploadConflictError` handling. |
| `FineTunePanel.tsx` | Step 3 UI: `?job=<id>` / job attachment, unreviewed reserved test holdout gate (`UnreviewedTestHoldoutError` prevention), live leakage-safe split preview, dataset export, explicit confirmation `Dialog` before fine-tuning, and live run progress tracker. |
| `BeforeAfterPanel.tsx` | Step 4 UI: matched-settings `/api/val` runner (`EvalComparisonReport`), `checkpoint_val` disclosure, `unmatched` setting-difference alerts, aggregate deltas, and per-class regression table. |
| `videoWorkflow.test.tsx` | Vitest + happy-dom end-to-end UI suite covering routing, Playground handoff, scanning/cancellation, upload conflicts, review gate, fine-tune confirmation, and honest before/after evaluation states. |
