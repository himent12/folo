// Cloud compute wording and rules (docs/CLOUD.md) shared across Settings, New run, and the Run page.
import type { CloudAvailability, CloudConnection, CloudInstanceStatus, CloudOffer, CloudPhase, CloudProvider, Run, RunCloud, SystemInfo, TransferProgress } from './api/types';
import { bytes, deviceName, hoursText, pct, pricePerHour, usd } from './format';

export const COLAB_SWARM_FEATURE = 'colab_swarm', MAX_SWARM_SIZE = 8;
export const validSwarmSize = (n: number | null | undefined): n is number => n != null && Number.isInteger(n) && n >= 1 && n <= MAX_SWARM_SIZE;
export const CLOUD_SPOT_RESUME_FEATURE = 'cloud_spot_resume', DEFAULT_MAX_PREEMPT_RETRIES = 3, MAX_PREEMPT_RETRIES = 20;
export const MIN_HOURS = 0.25, MAX_HOURS = 720, DEFAULT_HOURS = 12;
export const PHASES: readonly CloudPhase[] = ['provisioning', 'booting', 'syncing', 'training', 'collecting', 'releasing', 'released'];
export const PHASE_LABEL: Record<CloudPhase, string> = {
  provisioning: 'Provisioning', booting: 'Booting', syncing: 'Uploading data',
  training: 'Training', collecting: 'Collecting weights', releasing: 'Releasing', released: 'Released',
};
export const INSTANCE_LABEL: Record<CloudInstanceStatus, string> = {
  launching: 'Launching', starting: 'Starting', running: 'Running', terminating: 'Terminating', terminated: 'Terminated', lost: 'Lost',
};
export type PhaseState = 'done' | 'now' | 'next' | 'failed' | 'skipped';
export type PhaseRun = Pick<Run, 'status' | 'error_code'>;

const COLLECT_FAILURES: readonly string[] = ['cloud_sync_failed', 'cloud_instance_lost'];
const KNOWN_PROVIDERS: Record<string, string> = { runpod: 'RunPod', colab: 'Google Colab', gcp: 'Google Cloud', remote: 'Remote FOLO server' };
const known = (phase: string): phase is CloudPhase => (PHASES as readonly string[]).includes(phase);

export const hasCloud = (sys: SystemInfo | null | undefined): boolean => !!sys?.features?.includes('cloud');
export const hasCloudSpotResume = (sys: SystemInfo | null | undefined): boolean => !!sys?.features?.includes(CLOUD_SPOT_RESUME_FEATURE);
export const validPreemptRetries = (n: number | null | undefined): n is number => typeof n === 'number' && Number.isInteger(n) && n >= 0 && n <= MAX_PREEMPT_RETRIES;
export const phaseLabel = (phase: string): string => (known(phase) ? PHASE_LABEL[phase] : phase);
export const phaseIndex = (phase: string): number => (known(phase) ? PHASES.indexOf(phase) : -1);
export const beforeTraining = (phase: string): boolean => { const i = phaseIndex(phase); return i >= 0 && i < PHASES.indexOf('training'); };
export const inHandover = <R extends { status: Run['status']; cloud?: RunCloud | null }>(run: R): run is R & { cloud: RunCloud } =>
  run.status === 'queued' && !!run.cloud && beforeTraining(run.cloud.phase);
export const transferShare = (p: TransferProgress | null | undefined): number | null => (p && p.total_bytes > 0 ? Math.min(1, p.done_bytes / p.total_bytes) : null);

export function transferText(p: TransferProgress, units: 'binary' | 'metric' = 'binary'): string {
  const done = bytes(p.done_bytes, units);
  if (p.total_bytes <= 0) return done;
  const total = bytes(p.total_bytes, units), split = done.lastIndexOf(' ');
  return `${done.slice(split + 1) === total.slice(total.lastIndexOf(' ') + 1) ? done.slice(0, split) : done} of ${total}`;
}

export const article = (name: string): 'a' | 'an' => ((/^[A-Z][A-Z0-9]/.test(name) ? /^[AEFHILMNORSX]/ : /^[aeiou]/i).test(name) ? 'an' : 'a');
export const providerName = (id: string, providers: readonly CloudProvider[] | undefined): string => providers?.find((p) => p.id === id)?.name ?? KNOWN_PROVIDERS[id] ?? id;
export function cloudGpu(run: Pick<Run, 'device'> & { cloud: RunCloud; config?: Pick<Run['config'], 'compute'> }): string {
  const width = run.config?.compute?.swarm_size ?? 1;
  if (width > 1) return `${width} × ${deviceName(run.cloud.offer.gpu)}`;
  return deviceName(!run.device || run.device.startsWith(`${run.cloud.offer.gpu} at `) ? run.cloud.offer.gpu : run.device);
}

export function phaseStates(cloud: RunCloud, run: PhaseRun | undefined, provisions: boolean, unconfirmed = false): { phase: CloudPhase; state: PhaseState }[] {
  const shown = provisions ? PHASES : PHASES.filter((p) => p !== 'provisioning' && p !== 'releasing'), at = phaseIndex(cloud.phase);
  if (cloud.phase !== 'released') return shown.map((p) => ({ phase: p, state: PHASES.indexOf(p) < at ? 'done' : PHASES.indexOf(p) === at ? 'now' : 'next' }));
  const collected = cloud.ended_in === 'collecting' && run?.status === 'failed' && !COLLECT_FAILURES.includes(run.error_code ?? '');
  const ended = collected ? PHASES.indexOf('training') : cloud.ended_in ? phaseIndex(cloud.ended_in) : -1, releasing = PHASES.indexOf('releasing');
  const endState: PhaseState = run?.status === 'failed' ? 'failed' : run?.status === 'stopped' && ended < PHASES.indexOf('training') ? 'skipped' : 'done';
  return shown.map((p) => {
    const i = PHASES.indexOf(p);
    const state: PhaseState = unconfirmed && p === 'releasing' ? 'now'
      : unconfirmed && p === 'released' ? 'next'
      : i >= releasing || ended < 0 || i < ended || (collected && p === 'collecting') ? 'done'
      : i === ended ? endState : 'skipped';
    return { phase: p, state };
  });
}

export const panelPhaseLabel = (phase: CloudPhase, provisions: boolean): string =>
  provisions ? PHASE_LABEL[phase] : phase === 'booting' ? 'Connecting' : phase === 'released' ? 'Done' : PHASE_LABEL[phase];
export const validHours = (h: number | null): h is number => h !== null && h >= MIN_HOURS && h <= MAX_HOURS;

export function phaseTitle(cloud: RunCloud, provider: string, width = 1): string {
  if (width > 1) return `${phaseLabel(cloud.phase)} · ${width} × ${cloud.offer.gpu}`;
  switch (cloud.phase) {
    case 'provisioning': return `Provisioning ${article(cloud.offer.gpu)} ${cloud.offer.gpu} at ${provider}`;
    case 'booting': return cloud.instance_id ? 'Booting the instance' : `Connecting to ${provider}`;
    case 'syncing': { const share = transferShare(cloud.progress); return share === null ? PHASE_LABEL.syncing : `${PHASE_LABEL.syncing} · ${pct(Math.floor(share * 100) / 100, 0)}`; }
    case 'training': return `Starting on ${cloud.instance_id ? 'the instance' : provider}`;
    default: return phaseLabel(cloud.phase);
  }
}

export function phaseWhat(cloud: RunCloud, provider: string, width = 1): string {
  if (width > 1) return cloud.phase === 'syncing'
    ? 'Each GPU gets the full dataset. Progress shows the lead worker. Training starts when all workers are ready.'
    : `Waiting for ${width} GPUs at ${provider}. Each runtime consumes compute units during setup and training.`;
  const gpu = cloud.offer.gpu;
  switch (cloud.phase) {
    case 'provisioning': return `${provider} is asked for ${article(gpu)} ${gpu}${cloud.offer.price_per_hour === null ? '' : ` at ${pricePerHour(cloud.offer.price_per_hour)}`}. Once it has booted, the dataset is uploaded and training starts.`;
    case 'booting': return cloud.instance_id ? 'The instance is starting. FOLO waits for its worker to answer, then checks it.' : `FOLO waits for ${provider} to answer, then checks it.`;
    case 'syncing': return 'Training starts after upload. Loss and throughput appear after the first step, accuracy after validation.';
    case 'training': return 'The worker has the run and starts it as soon as its GPU is free.';
    default: return '';
  }
}

export const availabilityNote = (a: CloudAvailability): string | null => (a === 'low' ? 'low stock' : a === 'none' ? 'none available now' : null);
export const offerParts = (o: CloudOffer, units: 'binary' | 'metric' = 'binary'): string[] =>
  [o.gpu_count > 1 ? `${o.gpu_count} × ${o.gpu}` : o.gpu, o.vram_bytes > 0 ? bytes(o.vram_bytes, units) : null, o.detail].filter((p): p is string => !!p);
export const offerLine = (o: CloudOffer, units: 'binary' | 'metric' = 'binary'): string => offerParts(o, units).join(' · ');
export const menuOrder = (offers: readonly CloudOffer[]): CloudOffer[] => [...offers.filter((o) => o.availability !== 'none'), ...offers.filter((o) => o.availability === 'none')];

export function pickOffer(offers: readonly CloudOffer[], needBytes: number | null): string | null {
  const open = offers.filter((o) => o.availability !== 'none');
  if (!open.length) return null;
  const cheapest = (list: CloudOffer[]) => list.reduce((a, b) => ((b.price_per_hour ?? 0) < (a.price_per_hour ?? 0) ? b : a));
  if (needBytes === null) return cheapest(open).id;
  const fit = open.filter((o) => o.vram_bytes >= needBytes);
  if (fit.length) return cheapest(fit).id;
  const most = open.reduce((m, o) => Math.max(m, o.vram_bytes), 0);
  return cheapest(open.filter((o) => o.vram_bytes === most)).id;
}

export const defaultMaxHours = (highSeconds: number | null | undefined): number =>
  highSeconds == null || !Number.isFinite(highSeconds) ? DEFAULT_HOURS : Math.min(MAX_HOURS, Math.max(1, Math.ceil((highSeconds * 1.5) / 3600 + 0.5)));
export const maxCost = (price: number | null, hours: number): number | null => (price === null ? null : price * hours);
export const stopAfterHint = (provisions: boolean, estimate: number | null): string =>
  !provisions ? 'FOLO requests a stop at this time. You manage the remote server.'
    : `At this limit, FOLO requests shutdown and release${estimate === null ? '' : ` (estimated cost ${usd(estimate)})`}. Billing can continue until release is confirmed.`;
export const limitText = (price: number | null, hours: number): string => { const most = maxCost(price, hours); return most === null ? hoursText(hours) : `${usd(most)} at ${hoursText(hours)}`; };
export const isAlive = (s: CloudInstanceStatus): boolean => s !== 'terminated' && s !== 'lost';
/** Builds select options for choosing local vs connected cloud compute targets. */
export const runOnOptions = (connections: readonly CloudConnection[] | null | undefined, local = 'local') => [
  { value: local, label: 'This machine' },
  ...(connections ?? []).map((c) => ({
    value: c.id, short: c.name, disabled: c.status === 'error', title: c.error ?? undefined,
    label: c.status === 'error' ? `${c.name} · ${c.error ?? 'check failed'}` : c.account ? `${c.name} · ${c.account}` : c.name,
  })),
];
/** Builds select options for cloud GPU offers with pricing and availability notes. */
export const offerOptions = (offers: readonly CloudOffer[] | null | undefined, currentId: string | null, units: 'binary' | 'metric' = 'binary') =>
  offers
    ? menuOrder(offers).map((o) => ({
        value: o.id, short: offerLine({ ...o, detail: null }, units), disabled: o.availability === 'none',
        label: [offerLine(o, units), pricePerHour(o.price_per_hour), availabilityNote(o.availability)].filter(Boolean).join(' · '),
      }))
    : [{ value: currentId ?? '', label: 'Loading offers…' }];
