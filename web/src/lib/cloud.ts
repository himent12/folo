// Cloud compute wording and rules (docs/CLOUD.md) shared across Settings, New run, and the Run page.

import type { CloudAvailability, CloudInstanceStatus, CloudOffer, CloudPhase, CloudProvider, Run, RunCloud, SystemInfo, TransferProgress } from './api/types';
import { bytes, deviceName, hoursText, pct, pricePerHour, usd } from './format';

const COLLECT_FAILURES: readonly string[] = ['cloud_sync_failed', 'cloud_instance_lost'];

/** Whether the server advertises cloud compute (`/api/system`'s `cloud` feature). */
export const hasCloud = (sys: SystemInfo | null | undefined): boolean => !!sys?.features?.includes('cloud');

/** Feature flag advertised when `POST /api/runs` honours `max_preempt_retries` and `GET /api/runs/{id}` returns `cloud_preemption`. */
export const CLOUD_SPOT_RESUME_FEATURE = 'cloud_spot_resume';
/** Default maximum automatic spot preemption recovery attempts per cloud run. */
export const DEFAULT_MAX_PREEMPT_RETRIES = 3;
/** Upper bound on per-run `max_preempt_retries` (`0..=20`, where `0` disables automatic preemption recovery). */
export const MAX_PREEMPT_RETRIES = 20;

/** Whether the server supports per-run `max_preempt_retries` and structured `cloud_preemption` status. */
export const hasCloudSpotResume = (sys: SystemInfo | null | undefined): boolean => !!sys?.features?.includes(CLOUD_SPOT_RESUME_FEATURE);

/** Valid `max_preempt_retries` integer in `0..=20`. */
export const validPreemptRetries = (n: number | null | undefined): n is number =>
  typeof n === 'number' && Number.isInteger(n) && n >= 0 && n <= MAX_PREEMPT_RETRIES;

/** Every phase of a cloud run, in order (`CloudPhase`). */
export const PHASES: readonly CloudPhase[] = ['provisioning', 'booting', 'syncing', 'training', 'collecting', 'releasing', 'released'];

/** What a phase is called on screen. */
export const PHASE_LABEL: Record<CloudPhase, string> = {
  provisioning: 'Provisioning',
  booting: 'Booting',
  syncing: 'Uploading data',
  training: 'Training',
  collecting: 'Collecting weights',
  releasing: 'Releasing',
  released: 'Released',
};

const known = (phase: string): phase is CloudPhase => (PHASES as readonly string[]).includes(phase);

/** A phase's display label; unknown phases from newer servers pass through verbatim. */
export const phaseLabel = (phase: string): string => (known(phase) ? PHASE_LABEL[phase] : phase);

/** A phase's index in `PHASES`, or -1 for an unknown phase. */
export const phaseIndex = (phase: string): number => (known(phase) ? PHASES.indexOf(phase) : -1);

/** Before `training`: the run is in hand-over, not waiting in the training queue. */
export const beforeTraining = (phase: string): boolean => {
  const i = phaseIndex(phase);
  return i >= 0 && i < PHASES.indexOf('training');
};

/** Whether a queued cloud run is still in hand-over (shown by phase instead of "Queued"). */
export const inHandover = <R extends Pick<Run, 'status' | 'cloud'>>(run: R): run is R & { cloud: RunCloud } =>
  run.status === 'queued' && !!run.cloud && beforeTraining(run.cloud.phase);

/** The share of a transfer done (0..1), or null when its total size is unknown. */
export const transferShare = (p: TransferProgress | null | undefined): number | null =>
  p && p.total_bytes > 0 ? Math.min(1, p.done_bytes / p.total_bytes) : null;

/** "118.0 of 460.0 MiB" (unit once when shared), or "118.0 MiB" while total is unknown. */
export function transferText(p: TransferProgress, units: 'binary' | 'metric' = 'binary'): string {
  const done = bytes(p.done_bytes, units);
  if (p.total_bytes <= 0) return done;
  const total = bytes(p.total_bytes, units);
  const split = done.lastIndexOf(' ');
  return done.slice(split + 1) === total.slice(total.lastIndexOf(' ') + 1) ? `${done.slice(0, split)} of ${total}` : `${done} of ${total}`;
}

/** "a" or "an" before a GPU name as spoken: "an RTX 4090", "an A100", "a GeForce". */
export const article = (name: string): 'a' | 'an' =>
  (/^[A-Z][A-Z0-9]/.test(name) ? /^[AEFHILMNORSX]/ : /^[aeiou]/i).test(name) ? 'an' : 'a';

const KNOWN_PROVIDERS: Record<string, string> = { runpod: 'RunPod', remote: 'Remote FOLO server' };

/** A provider's display name from its id: server list name, known fallback, or raw id. */
export const providerName = (id: string, providers: readonly CloudProvider[] | undefined): string =>
  providers?.find((p) => p.id === id)?.name ?? KNOWN_PROVIDERS[id] ?? id;

/** GPU display name for a cloud run header (worker device once reported, else the offer's GPU). */
export function cloudGpu(run: Pick<Run, 'device'> & { cloud: RunCloud }): string {
  const d = run.device;
  return deviceName(!d || d.startsWith(`${run.cloud.offer.gpu} at `) ? run.cloud.offer.gpu : d);
}

/** How far a phase of a finished or running cloud run got, as the Cloud panel marks it. */
export type PhaseState = 'done' | 'now' | 'next' | 'failed' | 'skipped';

/** What a cloud run's phases need of the run: how it ended. */
export type PhaseRun = Pick<Run, 'status' | 'error_code'>;

/** Per-phase status list for the Cloud panel (live, released, failed/stopped with `ended_in`, or unconfirmed termination). */
export function phaseStates(cloud: RunCloud, run: PhaseRun | undefined, provisions: boolean, unconfirmed = false): { phase: CloudPhase; state: PhaseState }[] {
  const shown = provisions ? PHASES : PHASES.filter((p) => p !== 'provisioning' && p !== 'releasing');
  const at = phaseIndex(cloud.phase);
  if (cloud.phase !== 'released') return shown.map((p) => ({ phase: p, state: PHASES.indexOf(p) < at ? 'done' : PHASES.indexOf(p) === at ? 'now' : 'next' }));
  const collected = cloud.ended_in === 'collecting' && run?.status === 'failed' && !COLLECT_FAILURES.includes(run.error_code ?? '');
  const ended = collected ? PHASES.indexOf('training') : cloud.ended_in ? phaseIndex(cloud.ended_in) : -1;
  const releasing = PHASES.indexOf('releasing');
  const endState: PhaseState = run?.status === 'failed' ? 'failed' : run?.status === 'stopped' && ended < PHASES.indexOf('training') ? 'skipped' : 'done';
  return shown.map((p) => {
    const i = PHASES.indexOf(p);
    if (unconfirmed && p === 'releasing') return { phase: p, state: 'now' };
    if (unconfirmed && p === 'released') return { phase: p, state: 'next' };
    if (i >= releasing || ended < 0 || i < ended || (collected && p === 'collecting')) return { phase: p, state: 'done' };
    return { phase: p, state: i === ended ? endState : 'skipped' };
  });
}

/** Phase label in the Cloud panel (remote servers label `booting` as "Connecting" and `released` as "Done"). */
export const panelPhaseLabel = (phase: CloudPhase, provisions: boolean): string =>
  provisions ? PHASE_LABEL[phase] : phase === 'booting' ? 'Connecting' : phase === 'released' ? 'Done' : PHASE_LABEL[phase];

/** `Compute.max_hours` within its limits: what New run can price and send. */
export const validHours = (h: number | null): h is number => h !== null && h >= MIN_HOURS && h <= MAX_HOURS;

/** Waiting-state title while a cloud run is queued/handing over. */
export function phaseTitle(cloud: RunCloud, provider: string): string {
  switch (cloud.phase) {
    case 'provisioning': return `Provisioning ${article(cloud.offer.gpu)} ${cloud.offer.gpu} at ${provider}`;
    case 'booting': return cloud.instance_id ? 'Booting the instance' : `Connecting to ${provider}`;
    case 'syncing': {
      const share = transferShare(cloud.progress);
      return share === null ? PHASE_LABEL.syncing : `${PHASE_LABEL.syncing} · ${pct(Math.floor(share * 100) / 100, 0)}`;
    }
    case 'training': return `Starting on ${cloud.instance_id ? 'the instance' : provider}`;
    default: return phaseLabel(cloud.phase);
  }
}

/** One-sentence description under the waiting-state title (`phaseTitle`). */
export function phaseWhat(cloud: RunCloud, provider: string, units: 'binary' | 'metric' = 'binary'): string {
  const gpu = cloud.offer.gpu;
  switch (cloud.phase) {
    case 'provisioning':
      return `${provider} is asked for ${article(gpu)} ${gpu}${cloud.offer.price_per_hour === null ? '' : ` at ${pricePerHour(cloud.offer.price_per_hour)}`}. Once it has booted, the dataset is uploaded and training starts.`;
    case 'booting':
      return cloud.instance_id ? 'The instance is starting. FOLO waits for its worker to answer, then checks it.' : `FOLO waits for ${provider} to answer, then checks it.`;
    case 'syncing':
      return cloud.progress ? `${transferText(cloud.progress, units)} sent. Training starts once the dataset is there.` : 'Training starts once the dataset is there.';
    case 'training':
      return 'The worker has the run and starts it as soon as its GPU is free.';
    default:
      return '';
  }
}

/** Offer availability wording ("low stock", "none available now", or null). */
export const availabilityNote = (a: CloudAvailability): string | null =>
  a === 'low' ? 'low stock' : a === 'none' ? 'none available now' : null;

/** Offer parts for meta lines (`ui/Meta`) so wrapped lines never end on a separator. */
export const offerParts = (o: CloudOffer, units: 'binary' | 'metric' = 'binary'): string[] =>
  [o.gpu_count > 1 ? `${o.gpu_count} × ${o.gpu}` : o.gpu, o.vram_bytes > 0 ? bytes(o.vram_bytes, units) : null, o.detail].filter((p): p is string => !!p);

/** Offer summary line without price ("RTX 4090 · 24.0 GiB · Secure Cloud"). */
export const offerLine = (o: CloudOffer, units: 'binary' | 'metric' = 'binary'): string => offerParts(o, units).join(' · ');

/** Orders available offers before out-of-stock offers, preserving server ordering within each group. */
export const menuOrder = (offers: readonly CloudOffer[]): CloudOffer[] => [
  ...offers.filter((o) => o.availability !== 'none'),
  ...offers.filter((o) => o.availability === 'none'),
];

/** Preselects the cheapest available offer meeting `needBytes` (or largest VRAM cheapest if none fits; null if none available). */
export function pickOffer(offers: readonly CloudOffer[], needBytes: number | null): string | null {
  const open = offers.filter((o) => o.availability !== 'none');
  if (!open.length) return null;
  const cheapest = (list: CloudOffer[]) => list.reduce((a, b) => ((b.price_per_hour ?? 0) < (a.price_per_hour ?? 0) ? b : a));
  if (needBytes === null) return cheapest(open).id;
  const fit = open.filter((o) => o.vram_bytes >= needBytes);
  if (fit.length) return cheapest(fit).id;
  const most = Math.max(...open.map((o) => o.vram_bytes));
  return cheapest(open.filter((o) => o.vram_bytes === most)).id;
}

/** `Compute.max_hours` limits and default (`folo_api::cloud`). */
export const MIN_HOURS = 0.25;
export const MAX_HOURS = 720;
export const DEFAULT_HOURS = 12;

/** Default "Stop after" limit: `ceil((highSeconds * 1.5) / 3600 + 0.5)` clamped to `1..=MAX_HOURS` (12 if unknown). */
export function defaultMaxHours(highSeconds: number | null | undefined): number {
  if (highSeconds === null || highSeconds === undefined || !Number.isFinite(highSeconds)) return DEFAULT_HOURS;
  return Math.min(MAX_HOURS, Math.max(1, Math.ceil((highSeconds * 1.5) / 3600 + 0.5)));
}

/** Maximum cost within `hours`, or null without a price. */
export const maxCost = (price: number | null, hours: number): number | null => (price === null ? null : price * hours);

/** "$8.28 at 12 h", or just the hours text when unbilled. */
export const limitText = (price: number | null, hours: number): string => {
  const most = maxCost(price, hours);
  return most === null ? hoursText(hours) : `${usd(most)} at ${hoursText(hours)}`;
};

/** An instance's state in one word. */
export const INSTANCE_LABEL: Record<CloudInstanceStatus, string> = {
  launching: 'Launching',
  starting: 'Starting',
  running: 'Running',
  terminating: 'Terminating',
  terminated: 'Terminated',
  lost: 'Lost',
};

/** True until `terminated` or `lost` (may still cost money). */
export const isAlive = (s: CloudInstanceStatus): boolean => s !== 'terminated' && s !== 'lost';
