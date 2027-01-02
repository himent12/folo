# `routes/video/` — Active Learning from Video UI

Modules backing `#/datasets/label/video` (`../VideoActiveLearning.tsx`).

| File | Responsibility |
| --- | --- |
| `helpers.ts` | Connection-scoped handoff stash (`setPendingVideoHandoff` / `consumePendingVideoHandoff`), class-name mapping & comparison alignment, formatting, capability checks, badge metadata, and synthetic demo clip fixtures. |
| `Controls.tsx` | Shared gated action row, field grids, pickers, and status/alert banners used across all four steps. |
| `state.ts` | Reactive `fw` controller owning all 4 steps (clip loading, scan, queue/upload, review gate, split preview, export, fine-tune, before/after eval) with strict generation/abort/epoch isolation. |
| `FootagePanel.tsx` | Step 1 UI: multi-clip dropzone, clip table with split role selector, synthetic demo loaders, model/runtime/sampling controls, and live cancellable scan progress. |
| `ReviewQueuePanel.tsx` | Step 2 UI: KPI summary, protected untouched test holdout section, filterable ranked hard-frame cards, and Labeling upload form with conflict & partial-upload recovery banners. |
| `FineTunePanel.tsx` | Step 3 UI: Labeling review gate, live leakage-safe split preview, reviewed export, explicit fine-tune confirmation dialog, and live run tracker. |
| `BeforeAfterPanel.tsx` | Step 4 UI: matched-settings `/api/val` runner, untouched-test vs `checkpoint_val` disclosure, unmatched-settings suppression, and per-class regression table. |
| `testHelpers.ts` | Shared fixtures, BMP/video stubs, and route mount helpers for `video/*.test.tsx`. |
| `videoWorkflow.test.tsx` | End-to-end UI tests for routing, Playground handoff, scanning/cancellation, filtering, upload conflicts, review gate, fine-tune confirmation, and matched/effective before/after eval. |
| `lifecycle.test.tsx` | Regression tests for class remapping, job isolation, TOCTOU holdout guard, refresh hydration races, Reset/epoch guards, legacy server checks, and partial upload recovery. |
