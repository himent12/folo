// Mock cloud compute providers, offers, seeded connection, URL validation, and pure timeline/log functions.
import { bytes } from '../../format';
import { ApiError } from '../client';
import type { CloudConnection, CloudInstance, CloudInstanceStatus, CloudOffer, CloudPhase, CloudProvider, LogLevel, LogLine, RunCloud } from '../types';
import { clamp, DAY, HOUR, iso, isoOrNull, MIN, r2 } from './util';

const GiB = 2 ** 30;
export const PROVIDERS: CloudProvider[] = [
  {
    id: 'runpod', name: 'RunPod',
    about: 'Rents an on-demand GPU pod on RunPod for each run and terminates it when the run ends.',
    docs_url: 'https://www.runpod.io/console/user/settings',
    fields: [
      { key: 'api_key', label: 'API key', secret: true, required: true, placeholder: 'rpa_…', help: 'RunPod console → Settings → API Keys; the key needs read and write access to pods.' },
      { key: 'worker_base_url', label: 'Worker download URL', secret: false, required: false, placeholder: 'https://example.com/folo', help: 'Where instances download FOLO from (install.sh and the release archive) when not the public release of this version: a mirror, or your own build.' },
    ],
    provisions: true, self_terminates: true,
  },
  {
    id: 'colab', name: 'Google Colab',
    about: 'Provisions a GPU runtime through the Google Colab API using your Colab Pro / Pro+ / Google AI Ultra compute units and deletes it when the run ends.',
    docs_url: 'https://colab.research.google.com/',
    fields: [
      { key: 'credentials_key', label: 'Google OAuth ADC JSON', secret: true, required: true, placeholder: '{"type":"authorized_user",…}', help: 'Contents of application_default_credentials.json created with a Desktop OAuth client (`gcloud auth application-default login --client-id-file=client_secret.json --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`) after enabling colaboratory.googleapis.com (refreshable user credentials are required so FOLO can always delete the runtime when a run ends).' },
      { key: 'quota_project', label: 'Quota project ID', secret: false, required: false, placeholder: 'my-gcp-project', help: 'Optional Google Cloud project ID with colaboratory.googleapis.com enabled for the `x-goog-user-project` header (auto-detected from application_default_credentials.json when omitted).' },
      { key: 'worker_base_url', label: 'Worker download URL', secret: false, required: false, placeholder: 'https://example.com/folo', help: 'Where runtimes download FOLO from (install.sh and the release archive) when not the public release of this version: a mirror, or your own build.' },
    ],
    provisions: true, self_terminates: false,
  },
  {
    id: 'gcp', name: 'Google Cloud',
    about: 'Launches an on-demand or Spot GPU VM on Google Compute Engine (uses your GCP project and credits) with native HTTPS and terminates it when the run ends.',
    docs_url: 'https://console.cloud.google.com/compute/instances',
    fields: [
      { key: 'project', label: 'Project ID', secret: false, required: true, placeholder: 'my-folo-project', help: 'Google Cloud project ID with Compute Engine API enabled and GPU quota.' },
      { key: 'zone', label: 'Zone', secret: false, required: false, placeholder: 'us-central1-a', help: 'Compute Engine zone where GPU VMs launch (defaults to us-central1-a).' },
      { key: 'credentials_key', label: 'Credentials JSON or token', secret: true, required: true, placeholder: '{"type":"authorized_user",…}', help: 'Contents of application_default_credentials.json (`gcloud auth application-default login`), a Service Account JSON key, or an OAuth2 access token.' },
      { key: 'worker_base_url', label: 'Worker download URL', secret: false, required: false, placeholder: 'https://example.com/folo', help: 'Where instances download FOLO from (install.sh and the release archive) when not the public release of this version: a mirror, or your own build.' },
    ],
    provisions: true, self_terminates: true,
  },
  {
    id: 'remote', name: 'Remote FOLO server',
    about: 'A FOLO server you run yourself (`folo serve --host 0.0.0.0 --token …`), on a workstation or a VM at any cloud.',
    docs_url: null,
    fields: [
      { key: 'url', label: 'Server URL', secret: false, required: true, placeholder: 'https://gpu-box.example.com:7878', help: 'The address of its `folo serve`; use https:// (a TLS proxy or a tunnel) across networks you do not control.' },
      { key: 'token', label: 'Token', secret: true, required: false, placeholder: null, help: 'Its `--token` (or FOLO_TOKEN); empty when it runs without one.' },
    ],
    provisions: false, self_terminates: false,
  },
];

const offer = (id: string, gpu: string, vram: number, price: number | null, detail: string | null, availability: CloudOffer['availability']): CloudOffer =>
  ({ id, gpu, gpu_count: 1, vram_bytes: vram * GiB, price_per_hour: price, region: null, detail, availability });

export const RUNPOD_OFFERS: CloudOffer[] = [
  offer('NVIDIA RTX A4000@community', 'RTX A4000', 16, 0.17, 'Community Cloud', 'high'),
  offer('NVIDIA GeForce RTX 3090@community', 'RTX 3090', 24, 0.22, 'Community Cloud', 'medium'),
  offer('NVIDIA GeForce RTX 4090@community', 'RTX 4090', 24, 0.34, 'Community Cloud', 'low'),
  offer('NVIDIA GeForce RTX 4090@secure', 'RTX 4090', 24, 0.69, 'Secure Cloud', 'high'),
  offer('NVIDIA L40S@secure', 'L40S', 48, 0.86, 'Secure Cloud', 'medium'),
  offer('NVIDIA A100 80GB PCIe@secure', 'A100 PCIe', 80, 1.64, 'Secure Cloud', 'none'),
  offer('NVIDIA H100 80GB HBM3@secure', 'H100 SXM', 80, 2.99, 'Secure Cloud', 'high'),
];

export const COLAB_OFFERS: CloudOffer[] = [
  offer('T4@SHAPE_STANDARD', 'Tesla T4', 16, null, 'Colab Compute Units · Standard RAM', 'high'),
  offer('L4@SHAPE_STANDARD', 'L4', 24, null, 'Colab Compute Units · Standard RAM', 'high'),
  offer('A100@SHAPE_HIGHMEM', 'A100', 40, null, 'Colab Compute Units · High-RAM', 'high'),
  offer('H100@SHAPE_HIGHMEM', 'H100', 80, null, 'Colab Compute Units · High-RAM', 'high'),
];

export const GCP_OFFERS: CloudOffer[] = [
  { ...offer('nvidia-tesla-t4@spot', 'Tesla T4', 16, 0.16, 'Spot (preemptible) · n1-standard-4', 'high'), region: 'us-central1-a' },
  { ...offer('nvidia-l4@spot', 'L4', 24, 0.28, 'Spot (preemptible) · g2-standard-4', 'high'), region: 'us-central1-a' },
  { ...offer('nvidia-tesla-t4@standard', 'Tesla T4', 16, 0.54, 'Standard · n1-standard-4', 'high'), region: 'us-central1-a' },
  { ...offer('nvidia-l4@standard', 'L4', 24, 0.71, 'Standard · g2-standard-4', 'high'), region: 'us-central1-a' },
  { ...offer('nvidia-a100-80gb@spot', 'A100 80GB', 80, 1.51, 'Spot (preemptible) · a2-ultragpu-1g', 'high'), region: 'us-central1-a' },
  { ...offer('nvidia-h100-80gb@spot', 'H100 80GB', 80, 3.32, 'Spot (preemptible) · a3-highgpu-1g', 'high'), region: 'us-central1-a' },
];

export const REMOTE_OFFER: CloudOffer = offer('gpu:0', 'RTX 3090', 24, null, null, 'unknown');
export const RTX_4090 = RUNPOD_OFFERS[3]!;
export const secretHint = (v: string) => `••••${v.slice(-4)}`;

export const seedConnection = (t0: number, error: boolean): CloudConnection => ({
  id: 'cc_4d2a', provider: 'runpod', name: 'RunPod', created: iso(t0 - 12 * DAY), status: error ? 'error' : 'ok',
  account: 'you@example.com', balance_usd: error ? null : 42.17, error: error ? 'RunPod rejected this API key' : null,
  note: null, checked: iso(t0 - 3 * MIN), values: { api_key: '••••a1b2' },
});

export interface CloudTimeline {
  connectionId: string; provider: string; offer: CloudOffer; maxHours: number; instanceId: string | null;
  instanceName: string; providerRef: string; launchedAt: number; provisionMs: number; bootMs: number; syncMs: number;
  uploadBytes: number; weightsBytes: number; endAt?: number; lost?: boolean; stuck?: string;
}

export const COLLECT_MS = 2000;
export const RELEASE_MS = 2000;
const CONFIRM_MS = 1500;
const KEEP_MS = 7 * DAY;

export const trainAt = (c: CloudTimeline) => c.launchedAt + c.provisionMs + c.bootMs + c.syncMs;
const stopAt = (c: CloudTimeline, trainEnd: number) => Math.min(trainEnd, c.endAt ?? Infinity);
export const releasedAt = (c: CloudTimeline, trainEnd: number): number => {
  const end = stopAt(c, trainEnd);
  return c.lost ? end : end + (end > trainAt(c) ? COLLECT_MS : 0) + RELEASE_MS;
};

function phaseAt(c: CloudTimeline, trainEnd: number, now: number): { phase: CloudPhase; progress: RunCloud['progress'] } {
  const end = stopAt(c, trainEnd);
  const progress = (from: number, ms: number, total: number) => ({ done_bytes: Math.round(total * clamp((now - from) / ms)), total_bytes: total });
  if (now < end) {
    const booted = c.launchedAt + c.provisionMs;
    const synced = booted + c.bootMs;
    if (now < booted) return { phase: 'provisioning', progress: null };
    if (now < synced) return { phase: 'booting', progress: null };
    if (now < synced + c.syncMs) return { phase: 'syncing', progress: progress(synced, c.syncMs, c.uploadBytes) };
    return { phase: 'training', progress: null };
  }
  const released = releasedAt(c, trainEnd);
  if (now >= released) return { phase: 'released', progress: null };
  if (now < released - RELEASE_MS) return { phase: 'collecting', progress: progress(end, COLLECT_MS, c.weightsBytes) };
  return { phase: 'releasing', progress: null };
}

function syncedAt(c: CloudTimeline, trainEnd: number, epochMs: number, now: number): number | null {
  const [start, end] = [trainAt(c), stopAt(c, trainEnd)];
  if (!c.lost && now >= releasedAt(c, trainEnd) - RELEASE_MS && end > start) return releasedAt(c, trainEnd) - RELEASE_MS;
  let last: number | null = null;
  for (let t = start + epochMs; t <= Math.min(now, end); t += epochMs) if (last === null || t - last >= 10 * MIN) last = t;
  return last;
}

const instanceEnd = (c: CloudTimeline, trainEnd: number) => (c.stuck ? null : releasedAt(c, trainEnd) + (c.lost ? CONFIRM_MS : 0));
function costAt(c: CloudTimeline, trainEnd: number, now: number): number | null {
  if (c.offer.price_per_hour === null) return null;
  const end = instanceEnd(c, trainEnd);
  return r2(c.offer.price_per_hour * (Math.max(0, (end === null ? now : Math.min(now, end)) - c.launchedAt) / HOUR));
}
const endedIn = (c: CloudTimeline, trainEnd: number): CloudPhase => {
  const end = stopAt(c, trainEnd);
  return !c.lost && end > trainAt(c) ? 'collecting' : phaseAt(c, trainEnd, end - 1).phase;
};

export function runCloudAt(c: CloudTimeline, trainEnd: number, epochMs: number, now: number): RunCloud {
  const { phase, progress } = phaseAt(c, trainEnd, now);
  const exists = now >= c.launchedAt + c.provisionMs;
  return {
    connection_id: c.connectionId, provider: c.provider, offer: c.offer,
    instance_id: c.instanceId && exists ? c.instanceId : null, phase, progress, max_hours: c.maxHours,
    deadline: exists ? iso(c.launchedAt + c.maxHours * HOUR) : null, cost_usd: costAt(c, trainEnd, now),
    synced: isoOrNull(syncedAt(c, trainEnd, epochMs, now)),
    ended_in: phase === 'releasing' || phase === 'released' ? endedIn(c, trainEnd) : null,
  };
}

export function instanceAt(c: CloudTimeline, runId: string, trainEnd: number, now: number): CloudInstance | null {
  if (!c.instanceId) return null;
  const end = instanceEnd(c, trainEnd);
  if (end !== null && now - end > KEEP_MS) return null;
  const { phase } = phaseAt(c, trainEnd, now);
  const status: CloudInstanceStatus = c.stuck ? (phase === 'released' ? 'terminating' : 'running')
    : end !== null && now >= end ? 'terminated'
    : c.lost || phase === 'releasing' || phase === 'released' ? 'terminating'
    : phase === 'provisioning' ? 'launching' : phase === 'booting' ? 'starting' : 'running';
  return {
    id: c.instanceId, connection_id: c.connectionId, provider: c.provider,
    provider_ref: status === 'launching' ? null : c.providerRef, name: c.instanceName,
    run_id: runId, offer: c.offer, status, created: iso(c.launchedAt),
    ended: status === 'terminated' && end !== null ? iso(end) : null,
    deadline: status === 'launching' ? null : iso(c.launchedAt + c.maxHours * HOUR),
    cost_usd: costAt(c, trainEnd, now), error: c.stuck && status === 'terminating' ? c.stuck : null,
  };
}

export function cloudLog(c: CloudTimeline, trainEnd: number, now: number, dataset: string): LogLine[] {
  const [booted, start, end, released] = [c.launchedAt + c.provisionMs, trainAt(c), stopAt(c, trainEnd), releasedAt(c, trainEnd)];
  const price = c.provider === 'colab' ? 'Colab compute units' : c.offer.price_per_hour === null ? 'not billed' : `$${c.offer.price_per_hour.toFixed(2)}/h`;
  const lines: [number, LogLevel, string][] = [];
  if (c.instanceId) {
    lines.push([c.launchedAt, 'info', `launching ${c.instanceName}: ${c.offer.gpu}, ${c.offer.detail ?? c.offer.id}, ${price}; stop requested after ${c.maxHours} h`]);
    lines.push([booted, 'info', `instance ${c.providerRef} is up; waiting for its worker`]);
  }
  lines.push([booted + c.bootMs, 'info', `worker checked: folo 0.1.0 on ${c.offer.gpu} (vulkan); uploading ${dataset} (${bytes(c.uploadBytes)})`]);
  if (end > start) lines.push([start, 'info', 'upload done; the worker trains']);
  if (c.lost) {
    const collecting = end > start && (c.endAt ?? end) - trainEnd >= 1;
    if (collecting) lines.push([end + 1, 'info', 'the run ended on the worker; copying its weights']);
    lines.push([collecting ? end + 1 : end, 'error', `instance ${c.instanceName} was terminated before the run ended`]);
    if (c.instanceId) lines.push([end + 1, 'info', 'terminating the instance']);
  } else {
    if (end > start) {
      lines.push([end + 1, 'info', 'the run ended on the worker; copying its weights']);
      lines.push([end + COLLECT_MS, 'info', `copied best.folo and last.folo (${bytes(c.weightsBytes)})`]);
    }
    if (c.instanceId) {
      lines.push([released - RELEASE_MS, 'info', 'terminating the instance']);
      lines.push([released, c.stuck ? 'warn' : 'info', c.stuck ? `could not confirm that ${c.instanceName} is terminated: ${c.stuck}; retrying every 30 s` : `terminated ${c.instanceName}`]);
    }
  }
  return lines.filter(([t]) => t <= now).map(([t, level, message]) => ({ t: iso(t), level, message }));
}

const isLocalIpv4 = (a: number, b: number, c: number, d: number) =>
  a <= 255 && b <= 255 && c <= 255 && d <= 255 && (a === 127 || a === 10 || (a === 192 && b === 168) || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31));

export function parseRemoteUrl(raw: string): { host: string; local: boolean; https: boolean } {
  const invalid = (why: string) => new ApiError(400, 'invalid_body', `\`url\` ${why}`);
  if (!/^[\x21-\x7e]+$/.test(raw)) throw invalid('must not contain spaces or control characters');
  if (!/^https?:\/\//i.test(raw)) throw invalid('must start with https:// or http://');
  if (raw.includes('?') || raw.includes('#')) throw invalid('must not have a query or a fragment');
  if (raw.includes('\\')) throw invalid('is not a valid URL');
  const authority = raw.slice(raw.indexOf('://') + 3).split('/')[0] ?? '';
  if (!authority) throw invalid('has no host');
  if (authority.includes('@')) throw invalid('must not contain a user name or password');
  if (authority.endsWith(':') || authority.includes('%')) throw invalid('is not a valid URL');
  let parsed: URL;
  try { parsed = new URL(raw); } catch { throw invalid('is not a valid URL'); }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.hostname || parsed.port === '0') throw invalid('is not a valid URL');
  if (parsed.username || parsed.password) throw invalid('must not contain a user name or password');
  const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  const mapped6 = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
  const local =
    host === 'localhost' || host === '::1' ||
    (ipv4 !== null && isLocalIpv4(+ipv4[1]!, +ipv4[2]!, +ipv4[3]!, +ipv4[4]!)) ||
    (mapped6 !== null && isLocalIpv4(parseInt(mapped6[1]!, 16) >> 8, parseInt(mapped6[1]!, 16) & 0xff, parseInt(mapped6[2]!, 16) >> 8, parseInt(mapped6[2]!, 16) & 0xff)) ||
    /^f[cd][0-9a-f]{2}:|^fe[89ab][0-9a-f]:/.test(host);
  return { host: parsed.host, local, https: parsed.protocol === 'https:' };
}
