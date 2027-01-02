// @vitest-environment happy-dom
// Benchmark screens, dialogs & async guards against MockApi: NewBench/EditBench/AddEntry/NewLoop dialogs, generated-scene sources, plan editing/locking, Worker offloading, Compare selection, stale actions, and list states.
import { effect, flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type BenchEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { RESYNC_MS } from '$lib/api/liveBench';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchDesign, BenchImagePage, BenchLoop, BenchResult, Model } from '$lib/api/types';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from '$lib/bench/externalWorker';
import { BENCH_FEATURE, BENCH_GENERATED_FEATURE, isGeneratedBenchSource, resolveGeneratedShapes } from '$lib/bench/rules';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import BenchEntryPage from '../BenchEntry';
import BenchLoopPage from '../BenchLoop';
import BenchmarkPage from '../Benchmark';
import Benchmarks from '../Benchmarks';
import { useAddQuery, useBenchLive } from './dialogForm';
import NewBenchDialog, { EditBenchDialog } from './NewBenchDialog';
import NewLoopDialog from './NewLoopDialog';
import {
  button, click, clickBtn, clickMenuItem, clickRadio, deferred, dlg, findTeacherFixture, goRoute, holdNextUpdateBench,
  hoverTooltip, mountAddEntry, pickOption, pressKey, q, qa, radio, remoteUpdateWeight, selectFile, settle, stubRouterGo, submitBtn,
  submitForm, text, typeInput, until, useBenchDom, waitUntil, why,
} from './testHelpers';
import { FROZEN } from './words';

const env = useBenchDom();
const spyBenchEvents = () => {
  let h: BenchEventHandlers = {};
  const real = hub.api.benchEvents.bind(hub.api);
  vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, fn) => ((h = fn), real(id, fn)));
  return () => h;
};

describe('New benchmark & generated-scene source', () => {
  const genRadio = () => radio('Generated scenes', q('[role="radiogroup"][aria-label="Images from"]'))!;
  const nameIn = () => q<HTMLInputElement>('input[id$="-name"]');
  const openNewBench = async () => (env.open(NewBenchDialog, { open: true }), settle());

  it('validates controls, warns on training splits & unreviewed labeling jobs, and creates with default plan', async () => {
    await openNewBench();
    expect([undescribedFields(document), submitBtn().disabled, Boolean(why(submitBtn()))]).toEqual([[], true, true]);
    typeInput(nameIn(), 'Pond fish'); expect(submitBtn().disabled).toBe(false);
    click(qa<HTMLElement>('[role="radiogroup"][aria-label="Split"] [role="radio"]').at(-1)!); expect(q('.note.warn')).not.toBeNull();
    typeInput(q<HTMLInputElement>('input[id$="-max"]'), '-5'); expect(q('[role="alert"]')?.textContent).toMatch(/5,000/);

    env.resetSubcase();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await openNewBench(); typeInput(nameIn(), 'Fasteners again'); submitForm(); await settle();
    expect(go).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));
    expect((await hub.api.benches())[0]!.plan.conditions.length).toBe((await hub.api.benchCatalog()).default_plan.conditions.length);

    env.resetSubcase();
    const [job] = (await hub.api.labelJobs()).filter((j) => j.counts.labeled > 0);
    const labeled = (await hub.api.labelImages(job!.id, { status: 'labeled', limit: 1000 })).images.map((im, i) => ({ ...im, reviewed: i > 0 }));
    hub.api.labelImages = async () => ({ total: labeled.length, images: labeled });
    await openNewBench(); clickRadio('A labeling job'); await settle();
    pickOption(await until(() => q<HTMLSelectElement>('dialog[open] select:not([id$="-ds"])'), 'job picker'), job!.id); await settle();
    expect((await until(() => q('.note.warn[data-unreviewed]'), 'unreviewed note')).textContent).toContain(`1 of its ${labeled.length} labeled images has not been reviewed`);
  });

  it('creates generated-scene benchmarks, enforces capability/8-class/API parity, and filters the list', async () => {
    hub.features = [BENCH_FEATURE]; await openNewBench(); expect(genRadio().disabled).toBe(true);
    hub.features = [BENCH_FEATURE, BENCH_GENERATED_FEATURE]; flushSync(); expect(genRadio().disabled).toBe(false);

    const createSpy = vi.spyOn(hub.api, 'createBench'), goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(genRadio()); typeInput(nameIn(), 'Synthetic shapes stress'); typeInput(q<HTMLInputElement>('input[id$="-gimg"]'), '32');
    typeInput(q<HTMLInputElement>('input[id$="-gseed"]'), '42'); clickRadio(/^480$/, q('[role="radiogroup"][aria-label="Image size"]'));
    click(q<HTMLInputElement>('label.aspect-toggle input[type="checkbox"]')); submitForm(); await settle();
    expect(createSpy.mock.calls[0]![0]).toEqual({ name: 'Synthetic shapes stress', description: '', source: { kind: 'generated', images: 32, classes: ['circle', 'square', 'triangle'], imgsz: 480, seed: 42, vary_aspect: true } });
    expect(goSpy).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));
    expect(isGeneratedBenchSource((await hub.api.benches()).find((b) => b.name === 'Synthetic shapes stress')!.source)).toBe(true);

    createSpy.mockClear(); await openNewBench(); click(genRadio()); typeInput(nameIn(), 'Too many classes');
    const clsInput = q<HTMLInputElement>('input[id$="-gcls"]'); typeInput(clsInput, 'star, ring, cross, hexagon, heart, extra');
    submitForm(); await settle(); expect([createSpy.mock.calls.length, q('.chips')?.classList.contains('invalid')]).toEqual([0, true]);
    pressKey(clsInput, 'Enter'); submitForm(); await settle(); expect(createSpy).toHaveBeenCalledTimes(1);

    env.resetSubcase();
    const smoke = await hub.api.createBench({ name: 'Gen Smoke Bench', source: { kind: 'generated', images: 12, classes: ['circle', 'star'], imgsz: 320, seed: 7, vary_aspect: false } });
    await env.page(BenchmarkPage, `/benchmarks/${smoke.id}`, 16); expect(text()).toContain('generated (12×320px, seed 7)');
    await env.page(Benchmarks, '/benchmarks', 16); clickRadio('Generated');
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((a) => a.textContent?.trim())).toEqual(['Gen Smoke Bench']);
    await expect(hub.api.createBench({ name: 'Shape collision', source: { kind: 'generated', images: 4, classes: ['Circle', 'circle'], imgsz: 64, seed: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect(resolveGeneratedShapes(['ring', 'heart'])).toEqual(['ring', 'heart']);
  });
});

describe('the benchmark page, plan editing & list', () => {
  const page = (path: string, rounds = 14) => env.page(BenchmarkPage, path, rounds);
  const openPlan = () => page('/benchmarks/bn_9f03?tab=conditions', 10);
  const weight = (name = 'Haze') => q<HTMLInputElement>(`input[aria-label="Weight of ${name}"]`);
  const planBtn = (label: string, root: ParentNode = q('.plan')) => button(label, root);

  it('shows frozen vs editable plans and guards empty weights', async () => {
    await page('/benchmarks/bn_7a41?tab=conditions');
    expect([text().includes(FROZEN), qa('button.sev', document.getElementById('bn-tab-panel')!).length]).toEqual([true, 0]);

    await openPlan();
    typeInput(weight(), ''); expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled, button('Add entry')!.disabled]).toEqual(['true', true, true]);
    router.go('/benchmarks'); flushSync(); expect(button('Save plan', dlg())!.disabled).toBe(true);
    clickBtn('Discard changes', dlg()); await settle();
  });

  it('detects remote plan conflicts and preserves mid-save edits', async () => {
    await openPlan(); typeInput(weight(), '3');
    await remoteUpdateWeight('bn_9f03', (c) => c !== 'haze', 4); await settle();
    expect([/Changed elsewhere while you edited/.test(text()), weight().value]).toEqual([true, '3']);
    clickBtn('Discard'); expect([/Changed elsewhere/.test(text()), weight().value]).toEqual([false, '1']);

    env.resetSubcase(); await openPlan();
    const hold = holdNextUpdateBench(), i1 = vi.spyOn(toast, 'info'), s1 = vi.spyOn(toast, 'success');
    typeInput(weight('Low light'), '2'); click(planBtn('Save plan')!); typeInput(weight('Overexposure'), '3');
    hold.release(); await settle();
    expect([weight('Low light').value, weight('Overexposure').value, i1.mock.calls.length, s1.mock.calls.length]).toEqual(['2', '3', 1, 0]);
    click(planBtn('Save plan')!); await settle(); expect([s1.mock.calls.length > 0, planBtn('Save plan')]).toEqual([true, undefined]);
  });

  it('applies agent proposals and syncs ?add=/SSE resync', async () => {
    await page('/benchmarks/bn_9f03?tab=conditions', 16);
    const b2 = await hub.api.bench('bn_9f03');
    const plan = { ...b2.plan, conditions: b2.plan.conditions.map((c) => ({ ...c, weight: c.condition === 'haze' ? 2 : c.weight })), rationale: 'Haze matters.', designed_by: { agent: 'claude' as const, model: null } };
    vi.spyOn(hub.api, 'designBench').mockResolvedValue({ plan, usage: {} } as BenchDesign);
    click(await until(() => button(/^Design with an agent/), 'Design with an agent')); await settle();
    click(await until(() => qa<HTMLButtonElement>('dialog[open] button').find((x) => /^Ask /.test(x.textContent?.trim() ?? '') && !x.disabled), 'Ask')); await settle();
    click(await until(() => button('Use this plan', dlg()), 'Use this plan')); await settle();
    expect(weight().value).toBe('2');

    env.resetSubcase(); const sse = spyBenchEvents();
    await page('/benchmarks/bn_9f03?add=model', 12); expect(submitBtn().disabled).toBe(false);
    const realEntries = hub.api.benchEntries.bind(hub.api);
    const entriesSpy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(new ApiError(0, 'network', 'offline'));
    sse().connection?.('reconnecting'); await new Promise((r) => setTimeout(r, RESYNC_MS + 40)); await settle(4);
    expect(submitBtn().disabled).toBe(true);
    entriesSpy.mockImplementation(realEntries); sse().connection?.('open'); sse().reconnect?.(); await settle(6);
    expect(submitBtn().disabled).toBe(false);
  });

  it('disambiguates duplicate names, caps Compare selection, and redirects 404 delete', async () => {
    goRoute('/benchmarks/bn_9f03?add=external'); let allowClose = false, state!: ReturnType<typeof useAddQuery>;
    env.mount(() => ((state = useAddQuery(() => router.go('/benchmarks/bn_9f03', { replace: true }), () => allowClose)), <div />));
    goRoute('/benchmarks/bn_9f03'); expect(state.addOpen.get()).toBe(true);
    goRoute('/benchmarks/bn_9f03?add=external'); allowClose = true; goRoute('/benchmarks/bn_9f03'); expect(state.addOpen.get()).toBe(false);
  });

  it('disambiguates duplicate names, caps Compare selection, and redirects 404 delete', async () => {
    const remove = vi.spyOn(hub.api, 'deleteBenchEntry');
    await page('/benchmarks/bn_3c90');
    expect(q('table.board tr[data-id="be_f100"]').getAttribute('aria-label')).toBe('fasteners-s-v1 · be_f100');
    await clickMenuItem(env.target, 'Actions for fasteners-s-v1 · be_f100', 'Delete entry');
    clickBtn('Delete entry', dlg()); await settle();
    expect([remove.mock.calls[0], q('table.board tr[data-id="be_f101"]').getAttribute('aria-label')]).toEqual([['bn_3c90', 'be_f100'], 'fasteners-s-v1']);

    const boxes = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]');
    for (const b of boxes.slice(0, 5)) click(b);
    expect([boxes.filter((b) => b.checked).length, boxes[4]!.disabled, hoverTooltip(boxes[4]!.closest<HTMLLabelElement>('label.hit')!, true)]).toEqual([4, true, 'Compare up to 4 entries']);
    click(q<HTMLButtonElement>('header button[aria-label="Clear selection"]')); expect(boxes.filter((b) => b.checked).length).toBe(0);

    env.resetSubcase(); const sse2 = spyBenchEvents(); await page('/benchmarks/bn_9f03', 12);
    const delGate = deferred<void>(), goSpy = vi.spyOn(router, 'go');
    vi.spyOn(hub.api, 'deleteBench').mockImplementation(() => delGate.promise);
    await clickMenuItem(env.target, 'More benchmark actions', 'Delete benchmark'); clickBtn('Delete benchmark', dlg());
    vi.spyOn(hub.api, 'bench').mockRejectedValue(new ApiError(404, 'not_found', 'gone'));
    sse2().reconnect?.(); await settle(6); expect(text()).toContain('Benchmark not found');
    delGate.resolve(); await settle(6); expect([goSpy.mock.calls.at(-1), text().includes('Benchmark not found')]).toEqual([['/benchmarks', { replace: true }], false]);
  });

  it('lists benchmarks, handles ?new=1/no-bench without polling, and keeps repeated entryLabel stable on SSE progress', async () => {
    await env.page(Benchmarks, '/benchmarks', 16);
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((x) => x.textContent?.trim())).toEqual(['Sorting tray, night shift', 'Fasteners val', 'Pond fish', 'Shapes val']);
    const go = stubRouterGo(); goRoute('/benchmarks?new=1');
    expect([qa<HTMLDialogElement>('dialog').some((d) => d.open), go.mock.calls.at(-1)]).toEqual([true, ['/benchmarks', { replace: true }]]);
    hub.features = ['queue_control']; flushSync(); expect(qa<HTMLDialogElement>('dialog').some((d) => d.open)).toBe(false);

    env.resetSubcase({ scenario: 'no-bench' }); const benchesSpy = vi.spyOn(hub.api, 'benches');
    hub.features = ['queue_control']; env.route(Benchmarks, '/benchmarks'); await Promise.resolve(); flushSync();
    expect([text().includes('This server has no vision benchmarks'), benchesSpy.mock.calls.length]).toEqual([true, 0]);

    env.resetSubcase(); const liveSse = spyBenchEvents(); let benchLive!: ReturnType<typeof useBenchLive>, labelRuns = 0;
    env.mount(() => { benchLive = useBenchLive(() => 'bn_3c90'); const sample = { id: 'be_f101', name: 'fasteners-s-v1' } as never; effect(() => { void benchLive.entryLabel(sample); labelRuns++; }); return <div />; });
    await settle(16); const runsAfterLoad = labelRuns, running = benchLive.live.entries.find((e) => e.id === 'be_f108')!;
    liveSse().entry?.({ ...running, progress: { ...running.progress, done: running.progress.done + 1 } }); flushSync();
    expect([labelRuns, benchLive.entryLabel({ ...running, id: 'be_blank', name: '   ' })]).toEqual([runsAfterLoad, 'be_blank']);
  });
});

describe('AddEntry, Worker offloading, dialog busy guards & stale page actions', () => {
  const jsonFile = (body: string, name: string) => new File([body], name, { type: 'application/json' });
  const pause = (ms = 10) => new Promise((r) => setTimeout(r, ms));
  const INVALID_JSON = '{"predictions": [{"image": "1", "boxes": [{"class": 9, "x1": 0, "y1": 0, "x2": 4, "y2": 4}]}]}';
  const dialog = (kind: 'model' | 'agent' | 'external', benchId = 'bn_3c90', onlyModels?: (m: Model) => boolean) => mountAddEntry(env, { kind, benchId, onlyModels });
  const nameInput = () => q<HTMLInputElement>('input[id$="-name"]');
  const pickFile = async (body: string, name: string) => (selectFile(jsonFile(body, name)), until(() => q('.f-state.ok, .f-state.bad'), 'file checked'));

  class RecordedWorker extends EventTarget {
    readonly posted: ExternalWorkerRequest[] = []; readonly handler = createExternalWorkerHandler();
    terminated = false; autoAnswer = false;
    deliver(data: ExternalWorkerResponse) { this.dispatchEvent(new MessageEvent('message', { data })); }
    async runAndDeliver() { const req = this.posted.at(-1); if (req) await dispatchExternalWorkerMessage({ postMessage: (res) => this.deliver(res) }, this.handler, req); }
    postMessage(req: ExternalWorkerRequest) { this.posted.push(req); if (this.autoAnswer) void this.runAndDeliver(); }
    terminate() { this.terminated = true; }
  }
  const installStubWorker = () => { const spawned: RecordedWorker[] = []; vi.stubGlobal('Worker', class extends RecordedWorker { constructor() { super(); spawned.push(this); } }); return spawned; };

  it('validates model/agent/external AddEntry flows, multi-part uploads, and stale file reads', async () => {
    await dialog('model'); pickOption(q<HTMLSelectElement>('select[id$="-model"]'), 'm_mini_n');
    expect(qa('.chip.miss').length).toBeGreaterThan(0);
    await dialog('model', 'bn_3c90', (m) => m.id === 'm_coco_s'); expect([Boolean(q('.no-model')), submitBtn().disabled]).toEqual([true, true]);

    const { onstarted: onAgent } = await dialog('agent');
    submitForm(); await settle(); expect(onAgent).toHaveBeenCalledWith(expect.objectContaining({ images: 48, conditions: false, scored: false }));

    const { onstarted, validJson } = await dialog('external', 'bn_9f03');
    expect((await pickFile(INVALID_JSON, 'det-predictions.json')).className).toContain('bad');
    expect((await pickFile(validJson, 'baseline-predictions.json')).className).toContain('ok'); expect(nameInput().value).toBe('baseline');
    submitForm(); await settle(); expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'baseline' }));

    env.resetSubcase(); const { validJson: v2 } = await dialog('external', 'bn_9f03');
    const gate = deferred<string>(), f = jsonFile('{}', 'slow.json'); vi.spyOn(f, 'text').mockReturnValue(gate.promise); selectFile(f);
    await until(() => q('.f-state.busy'), 'busy');
    await pickFile(INVALID_JSON, 'broken.json'); gate.resolve(v2); await settle();
    expect([Boolean(q('.f-state.bad')), q('.f-state.ok')]).toEqual([true, null]);
  });

  it('offloads external JSON parsing to Worker, coordinates benchImages, and guards in-flight navigation', async () => {
    const spawned = installStubWorker();
    const mountExt = (interceptBenchImages?: (id: string) => Promise<BenchImagePage>) => mountAddEntry(env, { kind: 'external', benchId: 'bn_9f03', interceptBenchImages, settleAfter: false });
    const { validJson, onstarted } = await mountExt();
    selectFile(jsonFile(validJson, 'worker-model-predictions.json'));
    const w = await until(() => spawned[0], 'worker'); await w.runAndDeliver(); await until(() => q('.f-state.ok'), 'ok');
    w.autoAnswer = true; submitForm(); await until(() => onstarted.mock.calls.length > 0, 'submitted');
    expect([onstarted.mock.calls[0]![0].name, w.terminated]).toEqual(['worker-model', true]);

    spawned.length = 0; const gate = deferred<BenchImagePage>(), { imagesPage } = await mountExt(() => gate.promise);
    selectFile(jsonFile(JSON.stringify([{ image: 'unknown-img-id', boxes: [] }]), 'early.json'));
    await until(() => q('.f-state.busy'), 'busy'); expect(spawned).toHaveLength(0);
    gate.resolve(imagesPage); const wImg = await until(() => spawned[0], 'worker after ids');
    await wImg.runAndDeliver(); expect((await until(() => q('.f-state.bad'), 'bad')).textContent).toMatch(/has no image "unknown-img-id"/);

    spawned.length = 0; router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d1 = await mountExt(); selectFile(jsonFile(d1.validJson, 'guarded.json'));
    const wg = await until(() => spawned[0], 'w'); await wg.runAndDeliver(); await until(() => q('.f-state.ok'), 'ok');
    submitForm(); router.go('/benchmarks/bn_9f03/entries/be_1'); flushSync();
    expect([router.route.path, dlg()?.textContent?.includes('Stop sending?')]).toEqual(['/benchmarks/bn_9f03', true]);
    clickBtn('Stop and discard', dlg()); await until(() => !d1.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_1', 'nav resumed');
    expect(wg.terminated).toBe(true);
  });

  it('guards NewBenchDialog/EditBenchDialog/NewLoopDialog busy dismissal, retry focus, and stale delete after epoch/holdWhile', async () => {
    const gate = deferred<Bench>(), goSpy = vi.spyOn(router, 'go').mockImplementation(() => {}), open = signal(true);
    vi.spyOn(hub.api, 'createBench').mockImplementation(() => gate.promise);
    env.mount(() => <NewBenchDialog bind:open={open} />); await waitUntil(() => q('dialog select option', env.target), 'datasets');
    typeInput(q<HTMLInputElement>('dialog input', env.target), 'Road signs'); submitForm(q('dialog', env.target));
    expect(button('Cancel', q('dialog', env.target))!.disabled).toBe(true);
    env.unmount(); gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_new', name: 'Road signs', images: 10 }); await pause();
    expect(goSpy).not.toHaveBeenCalled();

    const bench = (await hub.api.benches())[0]!, editGate = deferred<void>(), editOpen = signal(true);
    env.mount(() => <EditBenchDialog bind:open={editOpen} bench={bench} onsave={() => editGate.promise} />);
    typeInput(q<HTMLInputElement>('dialog input', env.target), `${bench.name} v2`); submitForm(q('dialog', env.target));
    expect(button('Cancel', q('dialog', env.target))!.disabled).toBe(true);
    env.unmount(); editGate.reject(new Error('late')); await pause(); expect(editOpen.get()).toBe(true);

    env.resetSubcase(); const f = await findTeacherFixture(true), loopOpen = signal(true), retryGate = deferred<BenchResult>();
    vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockImplementationOnce(() => retryGate.promise);
    env.mount(() => <NewLoopDialog bind:open={loopOpen} bench={f.bench} models={f.models} datasets={f.datasets} jobs={f.jobs} entries={f.entries} teacher={f.teacher} onstarted={vi.fn()} />);
    const retry = await waitUntil(() => button('Retry', q('dialog', env.target)), 'Retry'); retry.focus(); click(retry);
    retryGate.resolve({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: null } });
    const confInput = await waitUntil(() => { const el = q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'); return el && document.activeElement === el ? el : null; }, 'conf focused');
    expect([document.activeElement === confInput, q<HTMLInputElement>('dialog .conf input[type="checkbox"]').disabled]).toEqual([true, true]);
  });

  it('guards stale entry and loop deletes after connection epoch change', async () => {
    for (const t of [{ kind: 'entry' as const, label: 'Delete entry', method: 'deleteBenchEntry' as const, comp: BenchEntryPage }, { kind: 'loop' as const, label: 'Delete loop', method: 'deleteBenchLoop' as const, comp: BenchLoopPage }]) {
      env.resetSubcase();
      let path = '';
      for (const b of await hub.api.benches()) {
        const found = (t.kind === 'entry' ? await hub.api.benchEntries(b.id) : await hub.api.benchLoops(b.id)).find((x) => x.status === 'done' || x.status === 'stopped' || x.status === 'failed');
        if (found) { path = `/benchmarks/${b.id}/${t.kind === 'entry' ? 'entries' : 'loops'}/${found.id}`; break; }
      }
      const delGate = deferred<void>(), delSpy = vi.spyOn(hub.api, t.method).mockImplementation(() => delGate.promise);
      env.route(t.comp, path);
      click(await waitUntil(() => q<HTMLButtonElement>('button[aria-haspopup="menu"]', env.target), 'menu'));
      click(await waitUntil(() => qa<HTMLButtonElement>('[role="menuitem"]', env.target).find((x) => x.textContent?.includes(t.label)), t.label));
      click(await waitUntil(() => button(t.label, document.querySelector('dialog[open]') ?? undefined), 'confirm'));
      expect(delSpy).toHaveBeenCalledTimes(1); hub.epoch++; flushSync(); expect(document.querySelector('dialog[open]')).toBeNull();
      delGate.resolve(); await pause(); expect(toast.items).toEqual([]);
    }
  });
});
