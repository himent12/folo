// Cloud compute: providers, connections, offers, instances, and cloud runs (docs/API.md; feature `cloud`).
import type { Time } from './time';

/** Connection form field descriptor (`CloudProvider.fields`). */
export interface CloudField { key: string; label: string; secret: boolean; required: boolean; placeholder: string | null; help: string | null; }
/** Compute provider metadata (`GET /api/cloud/providers`). */
export interface CloudProvider { id: string; name: string; about: string; docs_url: string | null; fields: CloudField[]; provisions: boolean; self_terminates: boolean; }
/** `POST /api/cloud/connections` body (`values` holds credentials; never log or persist in Studio). */
export interface ConnectCloud { provider: string; name?: string; values: Record<string, string>; }
/** Connection check status. */
export type CloudConnectionStatus = 'ok' | 'error';

/** Saved cloud connection (`GET /api/cloud/connections`; secrets returned only as masked hints). */
export interface CloudConnection {
  id: string; provider: string; name: string; created: Time; status: CloudConnectionStatus;
  account: string | null; balance_usd: number | null; error: string | null; note: string | null; checked: Time | null; values: Record<string, string>;
}

/** Provider stock availability hint for an offer. */
export type CloudAvailability = 'high' | 'medium' | 'low' | 'none' | 'unknown';
/** GPU compute offer (`GET /api/cloud/connections/{id}/offers`). */
export interface CloudOffer {
  id: string; gpu: string; gpu_count: number; vram_bytes: number;
  price_per_hour: number | null; region: string | null; detail: string | null; availability: CloudAvailability;
}
/** Cached offer list response. */
export interface CloudOfferList { offers: CloudOffer[]; fetched: Time; }
/** Provisioned cloud instance lifecycle status. */
export type CloudInstanceStatus = 'launching' | 'starting' | 'running' | 'terminating' | 'terminated' | 'lost';

/** Cloud instance record (`GET /api/cloud/instances`). */
export interface CloudInstance {
  id: string; connection_id: string; provider: string; provider_ref: string | null; name: string; run_id: string | null;
  offer: CloudOffer; status: CloudInstanceStatus; created: Time; ended: Time | null; deadline: Time | null; cost_usd: number | null; error: string | null;
}

/** Cloud execution target attached to `TrainConfig.compute`. */
export interface Compute { connection_id: string; offer_id: string; max_hours?: number; disk_gb?: number; }
/** Known cloud run lifecycle phases. */
export type CloudPhase = 'provisioning' | 'booting' | 'syncing' | 'training' | 'collecting' | 'releasing' | 'released';
/** Byte transfer progress for syncing/collecting phases. */
export interface TransferProgress { done_bytes: number; total_bytes: number; }

/** Cloud execution state on `Run.cloud` and SSE `cloud` events. */
export interface RunCloud {
  connection_id: string; provider: string; offer: CloudOffer; instance_id: string | null;
  phase: CloudPhase | (string & {}); progress: TransferProgress | null; max_hours: number;
  deadline: Time | null; cost_usd: number | null; synced: Time | null;
  ended_in?: CloudPhase | (string & {}) | null; unanswered_since?: Time | null;
}

/** Estimated cloud cost attached to `RunEstimate.cost`. */
export interface CostEstimate { price_per_hour: number; est_usd: number; est_usd_low: number; est_usd_high: number; max_usd: number; }
/** Spot preemption auto-resume status (`GET /api/runs/{id}`, feature `cloud_spot_resume`). */
export interface CloudPreemptionStatus { retries: number; max_retries: number; recovering: boolean; preempted_instances?: string[]; }
