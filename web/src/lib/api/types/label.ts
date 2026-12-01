// Agent labeling: agents, jobs, images, and SSE events (docs/API.md; feature `agent_labeling`).
import type { Box } from './datasets';
import type { LogLine } from './runs';
import type { Time } from './time';

/** Supported coding-agent CLI identifier. */
export type LabelAgentId = 'claude' | 'codex' | 'antigravity';
/** Suggested model entry for a `LabelAgent`. */
export interface LabelModel { id: string; label: string; fast?: boolean; }
/** Reasoning effort level for agent calls. */
export type LabelEffort = 'low' | 'medium' | 'high';
/** Terminal outcome of a labeling run. */
export type LabelOutcome = 'completed' | 'stopped' | 'failed';
/** Labeling job lifecycle status. */
export type LabelJobStatus = 'idle' | 'running' | 'stopping';
/** Image labeling status. */
export type LabelImageStatus = 'pending' | 'labeling' | 'labeled' | 'failed';
/** Origin of an image's current boxes. */
export type LabelSource = 'agent' | 'manual';
/** Which images `StartLabeling` targets when `image_ids` is absent. */
export type LabelScope = 'unlabeled' | 'all';

/** Registered labeling agent CLI and availability (`GET /api/label/agents`). */
export interface LabelAgent {
  id: LabelAgentId; name: string; available: boolean; version: string | null;
  models: LabelModel[]; default_model: string | null; default_effort: LabelEffort; fast?: boolean; hint: string | null;
}

/** Image and box counts for a `LabelJob` (`pending + labeled + failed == images`). */
export interface LabelCounts { images: number; pending: number; labeled: number; failed: number; boxes: number; }
/** Cumulative token and cost accounting from agent CLI calls. */
export interface LabelUsage { calls: number; input_tokens: number; cached_input_tokens: number; output_tokens: number; cost_usd: number | null; }

/** Active or most recent agent run of a `LabelJob`. */
export interface LabelRun {
  id?: string; agent: LabelAgentId; model: string | null; effort: LabelEffort; fast?: boolean;
  started: Time; finished: Time | null; total: number; done: number; failed: number;
  outcome: LabelOutcome | null; error: string | null; hint?: string | null; usage: LabelUsage;
}

/** Agent labeling job state. */
export interface LabelJob {
  id: string; name: string; classes: string[]; instructions: string; created: Time;
  status: LabelJobStatus; counts: LabelCounts; run: LabelRun | null; usage: LabelUsage; dataset_id: string | null;
}

/** Single image in a `LabelJob` with its current pixel xyxy boxes. */
export interface LabelImage {
  id: string; file: string; width: number; height: number; status: LabelImageStatus;
  boxes: Box[]; source: LabelSource | null; error: string | null; reviewed?: boolean;
}

/** `POST /api/label/jobs` body. */
export interface CreateLabelJob { name: string; classes: string[]; instructions?: string; path?: string; }
/** `PUT /api/label/jobs/{id}` body. */
export interface UpdateLabelJob { name?: string; classes?: string[]; instructions?: string; }
/** File skipped during image upload/import. */
export interface SkippedImage { file: string; reason: string; }
/** Response from `POST /api/label/jobs/{id}/images`. */
export interface LabelImagesAdded { added: LabelImage[]; skipped: SkippedImage[]; job: LabelJob; }
/** Query params for `GET /api/label/jobs/{id}/images`. */
export interface LabelImagesQuery { status?: LabelImageStatus; offset?: number; limit?: number; ids?: readonly string[]; }
/** Paginated image list response. */
export interface LabelImagePage { total: number; images: LabelImage[]; }
/** `POST /api/label/jobs/{id}/start` body. */
export interface StartLabeling {
  agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null; fast?: boolean;
  scope?: LabelScope; image_ids?: string[] | null; note?: string; batch?: number | null; parallel?: number | null;
}
/** `POST /api/label/jobs/{id}/dataset` body. */
export interface LabelDatasetRequest { name?: string | null; val_fraction?: number; seed?: number; }
/** SSE events on `GET /api/label/jobs/{id}/events`. */
export interface LabelEventMap { job: LabelJob; image: LabelImage; removed: { id: string }; reload: Record<string, never>; log: LogLine; }
