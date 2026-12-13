// @vitest-environment happy-dom
// Bench dialogs & async guards: AddEntry (model/agent/external + Worker offloading), NewBenchDialog/EditBenchDialog/NewLoopDialog busy/retry guards, and BenchEntry/BenchLoop stale actions.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Bench, BenchImagePage, BenchLoop, BenchResult, Model } from '$lib/api/types';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from '$lib/bench/externalWorker';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import BenchEntryPage from '../BenchEntry';
import BenchLoopPage from '../BenchLoop';
import NewBenchDialog, { EditBenchDialog } from './NewBenchDialog';
import NewLoopDialog from './NewLoopDialog';
import {
  button, click, clickBtn, deferred, dlg, findTeacherFixture, mountAddEntry, pickOption,
  q, qa, selectFile, settle, submitBtn, submitForm, text, typeInput, until, useBenchDom, waitUntil, why,
} from './testHelpers';

const env = useBenchDom();
const jsonFile = (body: string, name: string) => new File([body], name, { type: 'application/json' });
const pause = (ms = 10) => new Promise((r) => setTimeout(r, ms));

describe('Add entry (model, agent, external)', () => {
  const INVALID_JSON = '{"predictions": [{"image": "1", "boxes": [{"class": 9, "x1": 0, "y1": 0, "x2": 4, "y2": 4}]}]}';
  const dialog = (kind: 'model' | 'agent' | 'external', benchId = 'bn_3c90', onlyModels?: (m: Model) => boolean) => mountAddEntry(env, { kind, benchId, onlyModels });
  const nameInput = () => q<HTMLInputElement>('input[id$="-name"]');
  const pickFile = async (body: string, name: string) => (selectFile(jsonFile(body, name)), until(() => q('.f-state.ok, .f-state.bad'), 'the file checked'));

  async function pickLarge() {
    const [b, { images }] = await Promise.all([hub.api.bench('bn_9f03'), hub.api.benchImages('bn_9f03', { limit: 1000 })]);
    const passes = [{ c: null as string | null, s: null as number | null }, ...b.plan.conditions.flatMap((c) => c.severities.map((s) => ({ c: c.condition as string | null, s: s as number | null })))];
    const box = { class: 0, score: 0.5, x1: 1, y1: 2, x2: 30, y2: 40 };
    const records = passes.flatMap((p) => images.map((i) => ({ image: i.id, ...(p.c ? { condition: p.c, severity: p.s } : {}), boxes: Array.from({ length: 12 }, () => box) })));
    expect((await pickFile(JSON.stringify(records), 'big.json')).className).toContain('ok');
    return { records, passes: passes.length };
  }

  function deferredFile(name: string) {
    const d = deferred<string>(), file = jsonFile('{}', name);
    let reading = false;
    vi.spyOn(file, 'text').mockImplementation(() => ((reading = true), d.promise));
    return { file, ...d, isReading: () => reading };
  }

  it('validates model class coverage, missing-class help, image range, and agent defaults', async () => {
    await dialog('model');
    const sel = q<HTMLSelectElement>('select[id$="-model"]');
    pickOption(sel, 'm_mini_n');
    expect([qa('.chip.miss').map((x) => x.textContent?.replace(/,.*$/, '').trim()), q<HTMLOptionElement>('option[value="m_coco_s"]', sel)?.disabled]).toEqual([['washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'], true]);

    const imgInput = q<HTMLInputElement>('input[id$="-mimages"]');
    typeInput(imgInput, '99999');
    expect([q('.field.invalid [role="alert"]')?.textContent, why(submitBtn())]).toEqual([expect.stringMatching(/A whole number from 1 to/), 'Fix the fields first']);
    typeInput(imgInput, ''); expect(q('.field.invalid')).toBeNull();

    await dialog('model', 'bn_3c90', (m) => m.id === 'm_coco_s');
    const help = q('.no-model');
    expect([q('.nm-title', help)?.textContent, q<HTMLAnchorElement>('a', help)?.getAttribute('href'), submitBtn().disabled, why(submitBtn())]).toEqual([
      expect.stringMatching(/^No model here knows bolt, nut, washer, screw or \d+ more$/), expect.stringMatching(/^#\/runs\/new\?dataset=|^#\/datasets\/label\//), true, 'No model knows these classes',
    ]);
    clickBtn('Use an agent', help); expect(q('.no-model')).toBeNull();

    const { onstarted } = await dialog('agent');
    expect([q<HTMLInputElement>('input[id$="-aimages"]').value, q('.lead-note')?.textContent]).toEqual(['48', expect.stringMatching(/draws boxes with confidences.*calibration is measured/)]);
    submitForm(); await settle();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ images: 48, conditions: false, scored: false }));
  });

  it('validates external files, auto-suggests vs preserves manual names, and sends multi-part uploads', async () => {
    const { onstarted, validJson } = await dialog('external', 'bn_9f03');
    const bad = await pickFile(INVALID_JSON, 'det-predictions.json');
    expect([bad.className.includes('bad'), /^Record 1: box 1/.test(bad.textContent ?? ''), Boolean(why(submitBtn())), onstarted.mock.calls.length]).toEqual([true, true, true, 0]);

    expect((await pickFile(validJson, 'baseline-predictions.json')).className).toContain('ok'); expect(nameInput().value).toBe('baseline');
    await pickFile(validJson, 'candidate-predictions.json'); expect(nameInput().value).toBe('candidate');
    typeInput(nameInput(), 'my-custom-detector'); await pickFile(validJson, 'other-predictions.json'); expect(nameInput().value).toBe('my-custom-detector');
    typeInput(nameInput(), ''); await pickFile(validJson, 'det-predictions.json'); expect(nameInput().value).toBe('det');
    submitForm(); await settle();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'det' }));

    const large = await dialog('external', 'bn_9f03'), { records, passes } = await pickLarge(), parts = vi.spyOn(hub.api, 'sendBenchPredictions');
    submitForm(); await until(() => large.onstarted.mock.calls.length > 0, 'the entry started');
    expect([parts.mock.calls.length, parts.mock.calls.reduce((n, c) => n + c[2].length, 0)]).toEqual([passes, records.length]);
    expect(large.onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'big', conditions: true }));
  });

  it('handles multi-part upload errors, cancellation, and stale file reads', async () => {
    const failed = await dialog('external', 'bn_9f03'); await pickLarge();
    let n = 0; const real = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation(async (...a) => {
      if (++n === 3) throw new ApiError(400, 'invalid_body', 'Record 7: box 1: "class" must be a class index from 0 to 5.');
      return real(...a);
    });
    const stop = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm(); await until(() => /Record 7: box 1/.test(text()), 'the server’s message'); await settle();
    expect([failed.onstarted.mock.calls.length, stop.mock.calls.length, (await hub.api.benchEntries('bn_9f03')).length, (await hub.api.bench('bn_9f03')).active]).toEqual([0, 1, 0, false]);

    env.resetSubcase(); await dialog('external', 'bn_9f03'); await pickLarge();
    let m = 0; const real2 = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation((...a) => (++m === 2 ? new Promise(() => {}) : real2(...a)));
    const stop2 = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm(); await until(() => q('dialog[open] .f-send'), 'the send');
    clickBtn('Cancel', dlg()); expect(stop2).not.toHaveBeenCalled();
    clickBtn('Stop and discard'); await settle();
    expect([stop2.mock.calls.length, (await hub.api.benchEntries('bn_9f03')).length]).toEqual([1, 0]);

    env.resetSubcase();
    const { isOpen, validJson: valid2 } = await dialog('external', 'bn_9f03');
    const slowA = deferredFile('baseline-predictions.json');
    selectFile(slowA.file); await until(() => slowA.isReading() && q('.f-state.busy'), 'reading slow file A');
    const bad2 = await pickFile(INVALID_JSON, 'broken-predictions.json');
    expect([bad2.className.includes('bad'), q('.f-name')?.textContent?.includes('broken-predictions.json')]).toEqual([true, true]);
    slowA.resolve(valid2); await settle();
    expect([/^Record 1: box 1/.test(q('.f-state.bad')?.textContent ?? ''), q('.f-state.ok'), nameInput().value]).toEqual([true, null, '']);

    const [slowC, slowD] = [deferredFile('old-predictions.json'), deferredFile('candidate-predictions.json')];
    selectFile(slowC.file); await until(() => slowC.isReading() && q('.f-state.busy'), 'reading slow file C');
    selectFile(slowD.file); await until(() => slowD.isReading(), 'reading slow file D');
    slowC.reject(new Error('read aborted')); await settle();
    expect([Boolean(q('.f-state.busy')), q('.f-state.bad'), why(submitBtn())]).toEqual([true, null, 'Reading the file']);
    slowD.resolve(valid2);
    expect((await until(() => q('.f-state.ok'), 'file D validated')).className).toContain('ok'); expect(nameInput().value).toBe('candidate');

    const stale = deferredFile('stale-predictions.json');
    selectFile(stale.file); await until(() => stale.isReading() && q('.f-state.busy'), 'reading stale file');
    isOpen.set(false); flushSync(); isOpen.set(true); flushSync(); expect(q('.f-state.busy')).toBeNull();
    stale.resolve(valid2); await settle(); expect([q('.f-state.ok'), nameInput().value]).toEqual([null, '']);
  });
});

describe('AddEntryDialog worker offloading', () => {
  interface RecordedWorker {
    posted: ExternalWorkerRequest[]; terminated: boolean;
    deliver: (res: ExternalWorkerResponse) => void; runAndDeliver: () => Promise<void>; enableAutoAnswer: () => void;
  }

  function installStubWorker() {
    const spawned: RecordedWorker[] = [];
    class StubWorker {
      readonly listeners = new Map<string, Set<(ev: unknown) => void>>();
      readonly handler = createExternalWorkerHandler();
      readonly rec: RecordedWorker;
      autoAnswer = false;
      constructor() {
        const rec: RecordedWorker = {
          posted: [], terminated: false,
          deliver: (res) => { for (const fn of [...(this.listeners.get('message') ?? [])]) fn({ data: res }); },
          runAndDeliver: async () => { const req = rec.posted.at(-1); if (req) await dispatchExternalWorkerMessage({ postMessage: (res) => rec.deliver(res) }, this.handler, req); },
          enableAutoAnswer: () => { this.autoAnswer = true; },
        };
        spawned.push((this.rec = rec));
      }
      postMessage(req: ExternalWorkerRequest) {
        this.rec.posted.push(req);
        if (this.autoAnswer) void dispatchExternalWorkerMessage({ postMessage: (res) => this.rec.deliver(res) }, this.handler, req);
      }
      terminate() { this.rec.terminated = true; }
      addEventListener(type: string, fn: (ev: unknown) => void) { (this.listeners.get(type) ?? this.listeners.set(type, new Set()).get(type)!).add(fn); }
      removeEventListener(type: string, fn: (ev: unknown) => void) { this.listeners.get(type)?.delete(fn); }
    }
    vi.stubGlobal('Worker', StubWorker);
    return spawned;
  }

  const mountDialog = (interceptBenchImages?: (id: string) => Promise<BenchImagePage>) =>
    mountAddEntry(env, { kind: 'external', benchId: 'bn_9f03', interceptBenchImages, settleAfter: false });

  async function validateFile(spawned: RecordedWorker[], json: string, name: string) {
    const prev = spawned.length;
    selectFile(jsonFile(json, name));
    const worker = await until(() => spawned[prev], 'worker spawned');
    await worker.runAndDeliver(); await until(() => q('.f-state.ok'), 'validated state');
    return worker;
  }

  it('parses, submits, replaces, and terminates workers cleanly', async () => {
    const spawned = installStubWorker();
    const { validJson, onstarted } = await mountDialog();
    selectFile(jsonFile(validJson, 'worker-model-predictions.json'));
    const worker = await until(() => spawned[0], 'first worker spawned');
    expect([worker.terminated, Boolean(q('.f-state.busy'))]).toEqual([false, true]);
    await worker.runAndDeliver(); await until(() => q('.f-state.ok'), 'validation summary shown');
    expect([q<HTMLInputElement>('input[id$="-name"]').value, worker.terminated]).toEqual(['worker-model', false]);
    worker.enableAutoAnswer(); submitForm();
    await until(() => onstarted.mock.calls.length > 0, 'entry submitted');
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'worker-model' }));
    expect(worker.terminated).toBe(true);

    spawned.length = 0;
    const { isOpen } = await mountDialog();
    selectFile(jsonFile(validJson, 'first-predictions.json')); const w1 = await until(() => spawned[0], 'worker #1');
    selectFile(jsonFile(JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 99, x1: 0, y1: 0, x2: 4, y2: 4 }] }] }), 'second-predictions.json'));
    const w2 = await until(() => spawned[1], 'worker #2');
    expect([w1.terminated, w2.terminated]).toEqual([true, false]);
    w1.deliver({ type: 'parsed', id: 1, ok: true, summary: { images: 2, conditions: [], missing: [], boxes: 1, scores: true }, totalRecords: 2, partsCount: 0 });
    flushSync(); expect([q('.f-state.ok'), Boolean(q('.f-state.busy'))]).toEqual([null, true]);
    isOpen.set(false); flushSync(); expect(w2.terminated).toBe(true);

    spawned.length = 0; await mountDialog();
    const w3 = await validateFile(spawned, validJson, 'unmount.json');
    expect(w3.terminated).toBe(false); env.unmount(); expect(w3.terminated).toBe(true);
  });

  it('coordinates benchImages loading and guards in-flight upload navigation', async () => {
    let spawned = installStubWorker();
    const gate = deferred<BenchImagePage>(), { imagesPage } = await mountDialog(() => gate.promise);
    selectFile(jsonFile(JSON.stringify([{ image: 'unknown-img-id', boxes: [] }]), 'early.json'));
    await until(() => q('.f-state.busy'), 'reading state'); expect(spawned).toHaveLength(0);
    gate.resolve(imagesPage);
    const wImg = await until(() => spawned[0], 'worker after benchImages');
    expect(wImg.posted[0]?.type === 'parse' && wImg.posted[0].ctx.imageIds).toEqual(imagesPage.images.map((i) => i.id));
    await wImg.runAndDeliver();
    expect((await until(() => q('.f-state.bad'), 'unknown image rejected')).textContent).toMatch(/has no image "unknown-img-id"/);

    env.resetSubcase(); spawned = installStubWorker();
    const { validJson: vPartial } = await mountDialog(() => Promise.reject(new Error('offline')));
    selectFile(jsonFile(vPartial, 'partial.json'));
    const wPartial = await until(() => spawned[0], 'worker with null imageIds');
    expect(wPartial.posted[0]?.type === 'parse' && wPartial.posted[0].ctx.imageIds).toBeNull();
    await wPartial.runAndDeliver(); await until(() => q('.f-state.ok'), 'partial validation succeeded');

    env.resetSubcase(); spawned = installStubWorker();
    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d1 = await mountDialog(), wg1 = await validateFile(spawned, d1.validJson, 'guarded.json');
    submitForm(); router.go('/benchmarks/bn_9f03/entries/be_1'); flushSync();
    expect([router.route.path, d1.isOpen.get(), dlg()?.textContent?.includes('Stop sending?')]).toEqual(['/benchmarks/bn_9f03', true, true]);
    clickBtn('Stop and discard', dlg());
    await until(() => !d1.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_1', 'held navigation proceeded');
    expect(wg1.terminated).toBe(true);

    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d2 = await mountDialog(), wg2 = await validateFile(spawned, d2.validJson, 'inflight-start.json');
    const realStart = hub.api.startBenchEntry.bind(hub.api), startGate = deferred(), delSpy = vi.spyOn(hub.api, 'deleteBenchEntry');
    let startCalled = false;
    vi.spyOn(hub.api, 'startBenchEntry').mockImplementationOnce(async (id, req) => ((startCalled = true), await startGate.promise, realStart(id, req)));
    wg2.enableAutoAnswer(); submitForm(); await until(() => startCalled, 'startBenchEntry in flight');
    router.go('/benchmarks/bn_9f03/entries/be_2'); flushSync();
    expect([router.route.path, dlg()?.textContent?.includes('Stop sending?')]).toEqual(['/benchmarks/bn_9f03', true]);
    clickBtn('Stop and discard', dlg()); startGate.resolve();
    await until(() => !d2.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_2', 'deleted entry and resumed navigation');
    expect([delSpy.mock.calls.length, d2.onstarted.mock.calls.length]).toEqual([1, 0]);

    router.go('/benchmarks/bn_9f03?tab=conditions&add=external', { replace: true });
    const d3 = await mountDialog();
    d3.onstarted.mockImplementation(() => router.go('/benchmarks/bn_9f03', { replace: true }));
    const wg3 = await validateFile(spawned, d3.validJson, 'conditions-tab.json');
    wg3.enableAutoAnswer(); submitForm();
    await until(() => !d3.isOpen.get() && d3.onstarted.mock.calls.length === 1, 'upload completed'); flushSync();
    expect([router.route.path, router.route.query.get('tab'), dlg()]).toEqual(['/benchmarks/bn_9f03', null, null]);
  });
});

describe('Bench dialogs async/busy guards & stale page actions', () => {
  const dlgBtn = (name: string | RegExp) => button(name, q('dialog', env.target) ?? env.target);
  const startBtn = () => dlgBtn(/^Start/)!;

  async function submitNewBench(name: string) {
    const gate = deferred<Bench>(), createSpy = vi.spyOn(hub.api, 'createBench').mockImplementation(() => gate.promise);
    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {}), open = signal(true);
    env.mount(() => <NewBenchDialog bind:open={open} />);
    await waitUntil(() => q('dialog select option', env.target), 'datasets');
    typeInput(q<HTMLInputElement>('dialog input', env.target), name);
    submitForm(q('dialog', env.target)); expect(createSpy).toHaveBeenCalledTimes(1);
    return { gate, goSpy, open };
  }

  function assertBusyCancelBlocked() {
    expect(dlgBtn('Cancel')!.disabled).toBe(true);
    const cancelEv = new Event('cancel', { cancelable: true });
    q('dialog', env.target).dispatchEvent(cancelEv);
    expect(cancelEv.defaultPrevented).toBe(true);
  }

  it('NewBenchDialog & EditBenchDialog block Cancel/Escape while busy and ignore stale settlements', async () => {
    const a = await submitNewBench('Road signs'); assertBusyCancelBlocked(); env.unmount();
    a.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_new', name: 'Road signs', images: 10 });
    await pause(); expect(a.goSpy).not.toHaveBeenCalled();

    env.resetSubcase();
    const b = await submitNewBench('Draft one');
    b.open.set(false); flushSync(); b.open.set(true); flushSync();
    b.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_old', name: 'Draft one', images: 10 });
    await pause(); flushSync(); expect([b.open.get(), b.goSpy.mock.calls.length]).toEqual([true, 0]);

    const bench = (await hub.api.benches())[0]!, editGate = deferred<void>(), editOpen = signal(true), onsave = vi.fn(() => editGate.promise);
    env.mount(() => <EditBenchDialog bind:open={editOpen} bench={bench} onsave={onsave} />);
    typeInput(q<HTMLInputElement>('dialog input', env.target), `${bench.name} v2`);
    submitForm(q('dialog', env.target)); expect(onsave).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked(); env.unmount(); editGate.reject(new Error('late error'));
    await pause(); expect(editOpen.get()).toBe(true);
  });

  it('NewLoopDialog fetches lazily, holds Start until threshold resolves, guards dismissal, and handles Retry focus', async () => {
    const f = await findTeacherFixture(true), resultSpy = vi.spyOn(hub.api, 'benchResult'), open = signal(false);
    const mountLoop = (fx = f, op = open, onstarted = vi.fn()) =>
      env.mount(() => <NewLoopDialog bind:open={op} bench={fx.bench} models={fx.models} datasets={fx.datasets} jobs={fx.jobs} entries={fx.entries} teacher={fx.teacher} onstarted={onstarted} />);
    mountLoop(); await pause(20); expect(resultSpy).not.toHaveBeenCalled();
    open.set(true); flushSync(); await vi.waitFor(() => expect(resultSpy).toHaveBeenCalledTimes(1));

    const resGate = deferred<BenchResult>(), startGate = deferred<BenchLoop>(), onstarted = vi.fn();
    vi.spyOn(hub.api, 'benchResult').mockImplementation(() => resGate.promise);
    const startSpy = vi.spyOn(hub.api, 'startBenchLoop').mockImplementation(() => startGate.promise);
    open.set(true); mountLoop(f, open, onstarted);
    expect([startBtn().disabled, q('dialog [data-gate-why]')?.textContent?.includes('Reading')]).toEqual([true, true]);
    resGate.resolve({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: null } });
    const confInput = await waitUntil(() => q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), 'conf input');
    expect(startBtn().disabled).toBe(true);
    typeInput(confInput, '0.35'); expect(startBtn().disabled).toBe(false);
    submitForm(q('dialog', env.target)); expect(startSpy).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked(); env.unmount(); startGate.resolve({} as BenchLoop);
    await pause(); expect(onstarted).not.toHaveBeenCalled();

    env.resetSubcase();
    const f2 = await findTeacherFixture(true), open2 = signal(true);
    const resSpy = vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ ...f2.realRes, self_labeling: { ...f2.realRes.self_labeling, threshold: 0.4 } });
    mountLoop(f2, open2); await waitUntil(() => dlgBtn('Retry'), 'Retry button');
    expect([q('dialog')?.textContent?.includes('reading its entry…'), startBtn().disabled, q('dialog [data-gate-why]')?.textContent?.includes('Could not read')]).toEqual([false, true, true]);

    const sw = q<HTMLInputElement>('dialog .conf input[type="checkbox"]');
    click(sw); typeInput(q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), '0.35'); expect(startBtn().disabled).toBe(false);
    click(sw); expect(startBtn().disabled).toBe(true);
    click(dlgBtn('Retry')!); await waitUntil(() => !startBtn().disabled, 'Start enabled after retry');
    expect(resSpy).toHaveBeenCalledTimes(2);

    const retryGate = deferred<BenchResult>();
    vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockImplementationOnce(() => retryGate.promise);
    mountLoop(f2, open2);
    const retry = await waitUntil(() => dlgBtn('Retry'), 'Retry');
    retry.focus(); click(retry);
    await vi.waitFor(() => { flushSync(); const cb = q('dialog .conf input[type="checkbox"]'); expect([Boolean(cb), document.activeElement]).toEqual([true, cb]); });
    retryGate.resolve({ ...f2.realRes, self_labeling: { ...f2.realRes.self_labeling, threshold: null } });
    const focusedInput = await waitUntil(() => { const el = q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'); return el && document.activeElement === el ? el : null; }, 'focus on confidence input');
    expect([document.activeElement, q<HTMLInputElement>('dialog .conf input[type="checkbox"]').disabled]).toEqual([focusedInput, true]);
  });

  const TARGETS = [
    { kind: 'entry' as const, label: 'Delete entry', method: 'deleteBenchEntry' as const, comp: BenchEntryPage },
    { kind: 'loop' as const, label: 'Delete loop', method: 'deleteBenchLoop' as const, comp: BenchLoopPage },
  ];

  async function openDeleteDialog(t: (typeof TARGETS)[number]) {
    let path = '';
    for (const b of await hub.api.benches()) {
      const items = t.kind === 'entry' ? await hub.api.benchEntries(b.id) : await hub.api.benchLoops(b.id);
      const found = items.find((x) => x.status === 'done' || x.status === 'stopped' || x.status === 'failed');
      if (found) { path = `/benchmarks/${b.id}/${t.kind === 'entry' ? 'entries' : 'loops'}/${found.id}`; break; }
    }
    if (!path) throw new Error(`no terminated ${t.kind} found`);
    env.route(t.comp, path);
    click(await waitUntil(() => env.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]'), 'overflow menu'));
    click(await waitUntil(() => [...env.target.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')].find((b) => b.textContent?.includes(t.label)), t.label));
    return { path, confirmBtn: await waitUntil(() => button(t.label, document.querySelector('dialog[open]') ?? undefined), `confirm ${t.label}`) };
  }

  it.each(TARGETS)('ignores stale $method after hub.epoch change and refuses it during lazy navigation', async (t) => {
    const gate = deferred<void>(), delSpy = vi.spyOn(hub.api, t.method).mockImplementation(() => gate.promise);
    const { confirmBtn } = await openDeleteDialog(t);
    click(confirmBtn); expect(delSpy).toHaveBeenCalledTimes(1);
    hub.epoch++; flushSync(); expect(document.querySelector('dialog[open]')).toBeNull();
    gate.resolve(); await pause(); flushSync();
    expect([toast.items, document.querySelector('dialog[open]')]).toEqual([[], null]);

    env.resetSubcase();
    const delSpy2 = vi.spyOn(hub.api, t.method).mockResolvedValue(undefined);
    const { path, confirmBtn: confirmBtn2 } = await openDeleteDialog(t);
    env.onCleanup(router.holdWhile((to) => to.name === 'runs'));
    router.go('/runs'); expect([router.location.path, router.route.path]).toEqual(['/runs', path]);
    confirmBtn2.click(); await pause(); flushSync();
    expect([delSpy2.mock.calls.length, router.location.path]).toEqual([0, '/runs']);
  });
});
