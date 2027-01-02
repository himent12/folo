// Shared API/hub test helpers and fixtures built on `framework/testing.ts`.
import { flush } from 'fw';
import { vi } from 'vitest';
import { prefs } from '$lib/prefs';
import { toast } from '$lib/ui/toast';
import { advance, createTestScope, deferred } from '../../../framework/testing';
import type { Api, RunEventHandlers } from './client';
import { hub } from './index';
import { LiveRun } from './live';
import { MockApi, type Scenario } from './mock';
import type { Dataset, Epoch, Model, Run, RunLogs, RunMetrics, Step, TrainConfig } from './types';

export { deferred, advance as tick };

const scope = createTestScope({
  restoreMocks: true,
  afterMocks: () => { prefs.serverUrl = ''; for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); },
});
export const onTeardown = scope.defer;
export const onStateTeardown = scope.deferState;
export const teardownApi = scope.reset;
export const root = (fn: () => void): (() => void) => scope.root(() => fn());
export const mountShell = (code: () => JSX.Element) => {
  const el = document.createElement('div'), m = scope.mount(code, el);
  return { el, view: m.view, unmount: m.unmount };
};

const HUB_KEYS = ['api', 'mode', 'reason', 'version', 'features', 'serverMock', 'demoError', 'demoSlow', 'epoch'] as const;
export function saveHub(defer: (fn: () => void) => void = onStateTeardown, disconnect = true) {
  const prev = Object.fromEntries(HUB_KEYS.map((k) => [k, hub[k]])) as Pick<typeof hub, (typeof HUB_KEYS)[number]>;
  defer(() => { if (disconnect) hub.disconnect(); Object.assign(hub, prev); });
}
export function stubHubMock(scenario: Scenario = 'normal', defer?: (fn: () => void) => void): MockApi {
  saveHub(defer, !defer);
  const api = new MockApi(scenario, 0);
  hub.api = api; hub.mode = 'mock';
  return api;
}

export const HEALTH = { status: 'ok', version: '0.1.0', api: 'v1', mock: false } as const;
export const jsonRes = (v: unknown, status = 200, headers?: HeadersInit) => Response.json(v, { status, headers });
export const healthy = (extra?: Record<string, unknown>) => Response.json(extra ? { ...HEALTH, ...extra } : HEALTH);
export const unauthorizedRes = () => jsonRes({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, 401);

export function stubFakeTimeout() {
  return vi.spyOn(AbortSignal, 'timeout').mockImplementation((ms: number) => {
    const c = new AbortController();
    setTimeout(() => c.abort(new DOMException('The operation timed out.', 'TimeoutError')), ms);
    return c.signal;
  });
}

export function stubFetchCalls(answer: (url: string, init?: RequestInit) => Response | Promise<Response>) {
  const calls: { url: string; init: RequestInit }[] = [];
  vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => (calls.push({ url, init }), answer(url, init)));
  return calls;
}

export const makeStep = (n: number, epoch = 0, total = 3): Step =>
  ({ epoch, step: n, lr: 0.01, loss: { box: 1, cls: 1, dfl: 1, total }, imgs_per_s: 100, eta_s: 10 });
export const makeEpoch = (epoch: number): Epoch =>
  ({ epoch, train_loss: { box: 1, cls: 1, dfl: 1, total: 3 }, val: { map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5, per_class: [] }, lr: 0.01, seconds: 1 }) as unknown as Epoch;
/** Build a `TrainConfig` fixture with optional overrides. */
export const makeConfig = (over: Partial<TrainConfig> = {}): TrainConfig =>
  ({ name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640, device: 'gpu:0', optimizer: 'auto', lr0: 0.01, weights: null, augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 }, seed: 0, ...over });
/** Build a `Run` fixture with optional run and nested `TrainConfig` overrides. */
export const makeRun = ({ config, ...rest }: Partial<Omit<Run, 'config'>> & { config?: Partial<TrainConfig> } = {}): Run =>
  ({ id: 'run_1', name: 'shapes-folo-s', status: 'completed', device: 'cpu', epoch: 1, epochs: 1, step: 1, steps_per_epoch: 1, eta_s: 0, model_id: null, created: '2026-11-27T00:00:00Z', started: '2026-11-27T00:00:01Z', finished: '2026-11-27T00:00:02Z', error: null, best: null, ...rest, config: makeConfig({ name: rest.name ?? 'shapes-folo-s', dataset_id: 'ds_shapes', device: 'auto', ...config }) });
/** Build a `Model` fixture with optional overrides. */
export const makeModel = (over: Partial<Model> = {}): Model =>
  ({ id: 'm_1', name: 'shapes-folo-s-best', arch: 'folo-s', imgsz: 640, classes: ['circle'], params: 7_179_024, flops_g: 18.2, bytes: 14_400_000, created: '2026-11-27T00:00:00Z', run_id: null, metrics: null, ...over });
/** Build a `Dataset` fixture with optional overrides. */
export const makeDataset = (over: Partial<Dataset> = {}): Dataset =>
  ({ id: 'ds_test', name: 'test-ds', path: '/data/test-ds', format: 'yolo', classes: ['bolt', 'nut', 'washer'], created: '2026-11-01T00:00:00Z', splits: { train: 800, val: 150, test: 50 }, ...over });
export const logTime = (i: number) => `2026-11-12T10:${String(Math.floor(i / 60)).padStart(2, '0')}:${String(i % 60).padStart(2, '0')}Z`;

export async function setupLiveRun(runId = 'run_7d1e', scenario: 'normal' | 'cloud-upload' = 'normal') {
  saveHub();
  vi.useFakeTimers();
  const snapshot = await new MockApi(scenario, 0).run(runId);
  let handlers: RunEventHandlers = {};
  const setFake = (overrides: Partial<Api> = {}) => {
    hub.api = {
      mock: false, run: () => Promise.resolve({ ...snapshot, status: 'running', step: 2 }),
      runMetrics: () => Promise.resolve<RunMetrics>({ steps: [], epochs: [] }),
      runLogs: () => Promise.resolve<RunLogs>({ lines: [] }),
      runEvents: (_id, h) => { handlers = h; return () => {}; },
      ...overrides,
    } as Api;
    hub.mode = 'live';
  };
  setFake();
  const mount = (idFn: () => string | null = () => runId, opts?: ConstructorParameters<typeof LiveRun>[1]) => {
    let live!: LiveRun;
    const stop = root(() => { live = new LiveRun(idFn, opts); });
    flush();
    return { live, stop };
  };
  return { snapshot, get handlers() { return handlers; }, setFake, mount };
}
