// @vitest-environment happy-dom
// FOLO v2 (`folo2-n..x`) end-to-end parity tests: arch helpers, ModelSection family toggle, estimation,
// OOM step-down within family, cloud guard, draft & query parsing, MockApi, HttpApi hydration, and pickWeights guards.
import { computed, flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ARCH_HYDRATE_DEADLINE_MS } from '$lib/api/archHydrate';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Resource } from '$lib/api/resource';
import type { Arch, Dataset, Model, SystemInfo, ThroughputTable } from '$lib/api/types';
import { archFamily, archFromCli, archNameSuffix, archWithFamily, FOLO2_FEATURE, isArch, isFolo2Arch, smallerArchInFamily, V2_ARCHES } from '$lib/arch';
import { oomFixes } from '$lib/oom';
import { parse, router } from '$lib/router';
import { trainCommand } from '$lib/trainCli';
import { DEFAULT_AUGMENT, isDraft, parseInitialQuery } from './draft';
import { archesForFamily, estimate } from './estimate';
import ModelSection, { type ModelSectionState } from './ModelSection';
import { runNewState } from './state';
import { cleanErrors, jsonResponse, makeDraft, makeModel, makeRun, makeTrainConfig, mountComponent, onTeardown, stubDescriptor, teardownRunNew } from './testHelpers';
import { formErrors } from './validation';

afterEach(teardownRunNew);

function stubFetch(handler: (url: string) => Response | Promise<Response>) {
  const urls: string[] = [];
  stubDescriptor(globalThis, 'fetch', {
    value: vi.fn((input: string | URL) => {
      const url = String(input);
      urls.push(url);
      return handler(url);
    }),
    writable: true,
  });
  return urls;
}

describe('FOLO v2 architecture helpers, OOM fixes, estimation, and CLI', () => {
  it('maps families, scales, run-name suffixes, and stays inside folo2 on OOM step-down', () => {
    for (const a of V2_ARCHES) {
      expect([isArch(a), isFolo2Arch(a), archFamily(a), archNameSuffix(a)]).toEqual([true, true, 'folo2', a]);
    }
    expect(archNameSuffix('folo-s')).toBe('s');
    expect(archWithFamily('folo-s', 'folo2')).toBe('folo2-s');
    expect(archWithFamily('folo2-l', 'folo')).toBe('folo-l');
    expect(smallerArchInFamily('folo2-m')).toBe('folo2-s');
    expect(smallerArchInFamily('folo2-n')).toBeUndefined();
    expect(oomFixes({ arch: 'folo2-n', batch: 4, imgsz: 320, device: 'gpu:0' }).some((f) => f.kind === 'arch')).toBe(false);
    expect(oomFixes({ arch: 'folo2-m', batch: 16, imgsz: 640, device: 'gpu:0' }).find((f) => f.kind === 'arch')?.query.arch).toBe('folo2-s');
  });

  it('estimates training time/VRAM and formats CLI commands for all folo2-* scales', () => {
    for (const a of V2_ARCHES) {
      const e = estimate(a, 1000, 10, 16, 640, false, false);
      expect(e.imgsPerS).toBeGreaterThan(0);
      expect(e.totalSeconds).toBeGreaterThan(0);
      expect(e.vramBytes).toBeGreaterThan(0);
    }
    expect(trainCommand(makeTrainConfig({ name: 'shapes-folo2-s', arch: 'folo2-s', epochs: 20 }), 'D:/data/shapes').line).toContain('--model folo2-s');
    expect(archesForFamily('folo2')).toHaveLength(5);
  });

  it('parses ?arch=folo2-* queries, persists folo2 in drafts, and blocks cloud runs for folo2', () => {
    expect(parseInitialQuery(new URLSearchParams('arch=folo2-m&dataset=ds_shapes'), null, null).arch).toBe('folo2-m');
    expect(isDraft(makeDraft({ server: '', datasetId: 'ds_shapes', arch: 'folo2-l', epochs: 50, name: 'shapes-folo2-l' }))).toBe(true);
    const errs = formErrors({
      name: 'shapes-folo2-s', epochs: 50, lr0: 0.01, seed: '0', augment: DEFAULT_AUGMENT,
      dataset: { id: 'ds_shapes', name: 'shapes', splits: { train: 100, val: 20, test: 0 }, classes: ['circle'] } as never,
      gone: null, weights: 'none', picked: undefined, arch: 'folo2-s', deviceErr: null, onCloud: true, device: 'auto',
      ampErr: null, ampOn: false, cloudOn: true, cloudErrors: { runon: null, offer: null, hours: null, preempt: null },
    });
    expect(errs.runon).toContain('FOLO v2 trains locally only');
  });
});

describe('ModelSection FOLO v1 / FOLO v2 family selector', () => {
  it('switches cleanly between FOLO v1 and FOLO v2 while preserving scale and disables v2 when unsupported', () => {
    const arch = signal<Arch>('folo-s');
    const weights = signal('none');
    const folo2Supported = signal(true);
    const s: ModelSectionState = {
      arch, weights, folo2Supported: computed(() => folo2Supported.get()),
      tp: { data: null, loading: false, error: undefined } as unknown as Resource<ThroughputTable | null>,
      oomRun: computed(() => null), was: () => undefined, pickedPublished: computed(() => null),
      startHint: computed(() => 'Fine-tuning from a trained model converges much faster.'),
      pickedAbout: computed(() => null), errors: computed(cleanErrors), weightChoices: computed(() => []),
      otherChoices: computed(() => []), publishedOptions: computed(() => []),
      scoreCtx: computed(() => () => ({ split: null, dataset: null }) as never), pickWeights: () => {},
    };
    const { target } = mountComponent(() => <ModelSection s={s} />);
    const familyRadios = () => [...target.querySelectorAll<HTMLButtonElement>('#arch-family [role="radio"]')];
    expect(familyRadios().map((b) => b.textContent?.trim())).toEqual(['FOLO v1', 'FOLO v2']);
    expect(target.querySelector<HTMLInputElement>('input[name="arch"]:checked')?.value).toBe('folo-s');

    familyRadios()[1]!.click();
    flush();
    expect(arch.get()).toBe('folo2-s');
    expect([...target.querySelectorAll<HTMLInputElement>('input[name="arch"]')].map((i) => i.value)).toEqual([...V2_ARCHES]);

    arch.set('folo2-m');
    flush();
    familyRadios()[0]!.click();
    flush();
    expect(arch.get()).toBe('folo-m');

    folo2Supported.set(false);
    flush();
    expect(familyRadios()[1]!.disabled).toBe(true);
    expect(target.querySelector('#arch-family-note')?.textContent).toContain('folo2_arch');
  });
});

describe('MockApi & HttpApi folo2 contracts', () => {
  it('MockApi advertises folo2_arch, creates/estimates local folo2 runs, and refuses cloud folo2 runs', async () => {
    const api = new MockApi('normal', 0);
    expect((await api.system()).features).toContain(FOLO2_FEATURE);
    const cfg = makeTrainConfig({ name: 'shapes-folo2-n', arch: 'folo2-n', epochs: 10 });
    expect((await api.estimateRun(cfg)).cli).toContain('--model folo2-n');
    const run = await api.createRun(cfg);
    expect(run.config.arch).toBe('folo2-n');
    expect((await api.runCli(run.id)).cli).toContain('--model folo2-n');
    const conns = await api.cloudConnections();
    const offers = await api.cloudOffers(conns[0]!.id);
    await expect(api.createRun({ ...cfg, compute: { connection_id: conns[0]!.id, offer_id: offers.offers[0]!.id, max_hours: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_config' });
  });

  it('HttpApi.model() promotes wire folo-* arch to canonical folo2-* from x-folo-arch header', async () => {
    stubFetch(() => jsonResponse(makeModel({ id: 'm_v2', name: 'shapes-folo2-s-best' }), 200, { 'x-folo-arch': 'folo2-s' }));
    expect((await new HttpApi('http://127.0.0.1:7878').model('m_v2')).arch).toBe('folo2-s');
  });

  it('archFromCli extracts folo2-* from argv and HttpApi preserves canonical folo2-* across runs(), run(), models(), and runCli()', async () => {
    expect(archFromCli({ argv: ['folo', 'train', '--model', 'folo2-m'] })).toBe('folo2-m');
    expect(archFromCli({ argv: ['folo', 'train', '--model=folo2-l'] })).toBe('folo2-l');
    expect(archFromCli({ argv: ['folo', 'train', '--model', 'folo-s'] })).toBe('folo-s');

    const wireRun = makeRun({ id: 'run_v2', name: 'shapes-folo2-m', status: 'running' }, { arch: 'folo-m', epochs: 20 });
    const wireModel = makeModel({ id: 'm_v2_run', name: 'shapes-folo2-m-best', arch: 'folo-m', run_id: 'run_v2' });
    stubFetch((url) =>
      url.endsWith('/api/runs/run_v2/cli')
        ? jsonResponse({ argv: ['folo', 'train', '--model', 'folo2-m'], cli: 'folo train --model folo2-m' })
        : url.endsWith('/api/runs')
          ? jsonResponse({ runs: [wireRun] })
          : url.endsWith('/api/models')
            ? jsonResponse({ models: [wireModel] })
            : jsonResponse(wireRun),
    );
    const api = new HttpApi('http://127.0.0.1:7878');
    await api.runCli('run_v2');
    expect((await api.run('run_v2')).config.arch).toBe('folo2-m');
    expect((await api.runs())[0]!.config.arch).toBe('folo2-m');
    expect((await api.models())[0]!.arch).toBe('folo2-m');
  });

  it('HttpApi cold-load runs() and models() hydrate canonical folo2-* once per id and skip probes when folo2_arch is absent', async () => {
    const wireRun = makeRun({ id: 'run_cold', name: 'shapes-folo2-n', model_id: 'm_cold' }, { arch: 'folo-n', epochs: 1, batch: 4, imgsz: 128, device: 'cpu' });
    const wireModel = makeModel({ id: 'm_cold', name: 'shapes-folo2-n-best', arch: 'folo-n', imgsz: 128, run_id: 'run_cold' });
    const urls = stubFetch((url) =>
      url.endsWith('/api/system')
        ? jsonResponse({ features: [] })
        : url.endsWith('/api/runs')
          ? jsonResponse({ runs: [wireRun] })
          : url.endsWith('/api/models')
            ? jsonResponse({ models: [wireModel] })
            : url.endsWith('/api/models/m_cold')
              ? jsonResponse(wireModel, 200, { 'x-folo-arch': 'folo2-n' })
              : jsonResponse({ argv: ['folo', 'train', '--model', 'folo2-n'], cli: 'folo train --model folo2-n' }),
    );
    const api = new HttpApi('http://127.0.0.1:7895');
    expect((await api.runs())[0]!.config.arch).toBe('folo2-n');
    expect((await api.models())[0]!.arch).toBe('folo2-n');
    const probes = () => urls.filter((u) => u.includes('/models/m_cold') || u.includes('/cli')).length;
    expect(probes()).toBe(1);
    await api.runs();
    await api.models();
    expect(probes()).toBe(1);

    const oldUrls = stubFetch((url) =>
      url.endsWith('/api/health')
        ? jsonResponse({ status: 'ok', version: '0.1.0', api: 'v1', mock: false, features: [] })
        : url.endsWith('/api/runs')
          ? jsonResponse({ runs: [wireRun] })
          : jsonResponse({ models: [wireModel] }),
    );
    const oldApi = new HttpApi('http://127.0.0.1:7895');
    await oldApi.health();
    expect((await oldApi.runs())[0]!.config.arch).toBe('folo-n');
    expect((await oldApi.models())[0]!.arch).toBe('folo-n');
    expect(oldUrls.filter((u) => u.includes('/models/m_cold') || u.includes('/cli'))).toEqual([]);
  });

  it('HttpApi hydration handles concurrent CLI fallback, terminal 404/501 caching, abort isolation, and stalled probe deadlines', async () => {
    const wireModel = makeModel({ id: 'm_cli', name: 'shapes-folo2-s-best', arch: 'folo-s', run_id: 'run_cli' });
    const wireRun = makeRun({ id: 'run_cli', name: 'shapes-folo2-s' }, { arch: 'folo-s', epochs: 1, batch: 4, device: 'cpu' });

    let resolveCli!: () => void;
    const cliReady = new Promise<void>((r) => (resolveCli = r));
    stubFetch(async (url) => {
      if (url.endsWith('/api/models')) return jsonResponse({ models: [wireModel] });
      if (url.endsWith('/api/models/m_cli')) return jsonResponse(wireModel);
      if (url.endsWith('/api/runs/run_cli/cli')) {
        await cliReady;
        return jsonResponse({ argv: ['folo', 'train', '--model', 'folo2-s'], cli: 'folo train --model folo2-s' });
      }
      return jsonResponse(wireRun);
    });
    const api = new HttpApi('http://127.0.0.1:7895');
    const ctrlA = new AbortController();
    const pA = api.models(ctrlA.signal);
    const pB = api.models();
    await new Promise((r) => setTimeout(r, 5));
    ctrlA.abort();
    await expect(pA).rejects.toMatchObject({ name: 'AbortError' });
    resolveCli();
    expect((await pB)[0]!.arch).toBe('folo2-s');

    const probeUrls = stubFetch((url) =>
      url.endsWith('/api/runs') ? jsonResponse({ runs: [wireRun] }) : jsonResponse({ error: { code: 'not_implemented', message: 'no cli' } }, 501),
    );
    const api501 = new HttpApi('http://127.0.0.1:7895');
    await api501.runs();
    await api501.runs();
    expect(probeUrls.filter((u) => u.endsWith('/cli'))).toHaveLength(1);

    vi.useFakeTimers();
    stubFetch((url) => (url.endsWith('/api/runs') ? jsonResponse({ runs: [wireRun] }) : new Promise<Response>(() => {})));
    const runsPromise = new HttpApi('http://127.0.0.1:7895').runs();
    await vi.advanceTimersByTimeAsync(ARCH_HYDRATE_DEADLINE_MS + 20);
    expect((await runsPromise)[0]!.id).toBe('run_cli');
  });
});

describe('runNewState pickWeights canonical resolution & race guards', () => {
  it('avoids v1 arch/error flash while resolving a wire folo-n v2 checkpoint and honors newer explicit arch changes', async () => {
    const prevApi = hub.api;
    const prevMode = hub.mode;
    onTeardown(() => {
      hub.api = prevApi;
      hub.mode = prevMode;
    });
    const wireV2 = makeModel({ id: 'm_v2_pick', name: 'shapes-folo2-n-best', arch: 'folo-n' });
    const wireV1 = makeModel({ id: 'm_v1_pick', name: 'shapes-v1-n-best', arch: 'folo-n' });
    const ds: Dataset = { id: 'ds_shapes', name: 'playtest-shapes', path: '/tmp/shapes', format: 'yolo', classes: ['circle'], splits: { train: 12, val: 4, test: 0 }, created: '2026-11-27T00:00:00Z' };
    const sys: SystemInfo = { cpu: { name: 'test-cpu', threads: 8, util: 0 }, memory: { total_bytes: 16e9, used_bytes: 4e9 }, gpus: [], features: [FOLO2_FEATURE] };

    let resolveV2!: (m: Model) => void;
    let resolveV1!: (m: Model) => void;
    hub.api = Object.assign(new MockApi('normal', 0), {
      mock: false as const, datasets: async () => [ds], dataset: async () => ds, runs: async () => [],
      models: async () => [wireV2, wireV1], system: async () => sys,
      model: (id: string) => new Promise<Model>((r) => (id === 'm_v2_pick' ? (resolveV2 = r) : (resolveV1 = r))),
    });
    hub.mode = 'live';
    router.route = parse('#/runs/new?arch=folo2-x');

    let s!: ReturnType<typeof runNewState>;
    mountComponent(() => {
      s = runNewState();
      return <div />;
    });

    await vi.waitFor(() => {
      flush();
      expect(s.otherChoices.get().length).toBeGreaterThan(0);
    });
    expect(s.arch.get()).toBe('folo2-x');

    s.weights.set('m_v2_pick');
    s.pickWeights('m_v2_pick');
    flush();
    expect([s.arch.get(), s.errors.get().weights, s.valid.get()]).toEqual(['folo2-x', null, false]);

    resolveV2({ ...wireV2, arch: 'folo2-n' });
    await vi.waitFor(() => {
      flush();
      expect(s.arch.get()).toBe('folo2-n');
    });
    expect([s.weights.get(), s.errors.get().weights]).toEqual(['m_v2_pick', null]);

    s.weights.set('m_v1_pick');
    s.pickWeights('m_v1_pick');
    flush();
    s.arch.set('folo2-m');
    flush();
    expect(s.weights.get()).toBe('none');
    resolveV1(wireV1);
    await new Promise((r) => setTimeout(r, 10));
    flush();
    expect([s.arch.get(), s.weights.get()]).toEqual(['folo2-m', 'none']);
  });
});
