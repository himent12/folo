// @vitest-environment happy-dom
// Benchmark screens, dialogs & async guards against MockApi: NewBench/EditBench/AddEntry/NewLoop dialogs, generated-scene sources, plan editing/locking, Worker offloading, Compare selection, stale actions, and list states.
import { effect, flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type BenchEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { RESYNC_MS } from '$lib/api/liveBench';
import { MockApi } from '$lib/api/mock';
import { renderImage } from '$lib/api/mock/render';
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
  mountAddEntry, pickOption, pressKey, q, qa, radio, remoteUpdateWeight, selectFile, settle, stubRouterGo, submitBtn,
  submitForm, text, typeInput, until, useBenchDom, waitUntil, why,
} from './testHelpers';
import { FROZEN } from './words';

const env = useBenchDom();

describe('New benchmark & generated-scene source', () => {
  const genRadio = () => radio('Generated scenes', q('[role="radiogroup"][aria-label="Images from"]'))!;
  const nameIn = () => q<HTMLInputElement>('input[id$="-name"]');

  async function openNewBench() {
    env.open(NewBenchDialog, { open: true });
    await settle();
  }

  async function pickLabelJobSource(jobId: string) {
    await openNewBench();
    clickRadio('A labeling job'); await settle();
    const sel = await until(() => q<HTMLSelectElement>('dialog[open] select:not([id$="-ds"])'), 'the job picker');
    pickOption(sel, jobId);
    return sel;
  }

  it('validates controls, gates Create, warns on training splits, and creates with default plan', async () => {
    await openNewBench();
    expect([undescribedFields(document), submitBtn().disabled, Boolean(why(submitBtn()))]).toEqual([[], true, true]);
    typeInput(nameIn(), 'Pond fish'); expect(submitBtn().disabled).toBe(false);

    const splits = qa<HTMLElement>('[role="radiogroup"][aria-label="Split"] [role="radio"]');
    expect([splits[0]!.getAttribute('aria-checked'), q('.note.warn')]).toEqual(['true', null]);
    click(splits.at(-1)!); expect(q('.note.warn')).not.toBeNull();

    typeInput(q<HTMLInputElement>('input[id$="-max"]'), '-5');
    expect([q('[role="alert"]')?.textContent, /It takes all/.test(text()), Boolean(why(submitBtn()))]).toEqual([expect.stringMatching(/5,000/), false, true]);
    submitForm(); expect(q('[role="alert"]')?.textContent).toMatch(/5,000/);

    env.resetSubcase();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await openNewBench();
    typeInput(nameIn(), 'Fasteners again'); submitForm(); await settle();
    expect(go).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));
    const made = (await hub.api.benches())[0]!;
    expect([made.name, made.plan.conditions.length]).toEqual(['Fasteners again', (await hub.api.benchCatalog()).default_plan.conditions.length]);
  });

  it('warns on unreviewed labeling-job images and pages safely across job switches', async () => {
    const [job] = (await hub.api.labelJobs()).filter((j) => j.counts.labeled > 0);
    const labeled = (await hub.api.labelImages(job!.id, { status: 'labeled', limit: 1000 })).images.map((im, i) => ({ ...im, reviewed: i > 0 }));
    hub.api.labelImages = async () => ({ total: labeled.length, images: labeled });
    await pickLabelJobSource(job!.id); await settle();
    expect((await until(() => q('.note.warn[data-unreviewed]'), 'the unreviewed note')).textContent).toContain(`1 of its ${labeled.length} labeled images has not been reviewed`);
    expect(text()).not.toContain('as reviewed');

    labeled.forEach((im) => (im.reviewed = true));
    clickRadio('A dataset split'); await settle();
    clickRadio('A labeling job'); await settle();
    expect([q('.note.warn'), text().includes('a model trained on a dataset made from this job has seen them')]).toEqual([null, true]);

    env.resetSubcase();
    const jobs = (await hub.api.labelJobs()).filter((j) => j.counts.labeled > 0);
    const [a, b] = [jobs[0]!, { ...jobs[0]!, id: 'lb_other', name: 'other job' }];
    hub.api.labelJobs = async () => [a, b];
    const img = (await hub.api.labelImages(a.id, { status: 'labeled', limit: 1 })).images[0]!;
    const mkPage = (total: number, count: number, reviewed: boolean) => ({ total, images: Array.from({ length: count }, (_, i) => ({ ...img, id: `${i}`, reviewed })) });
    let aReads = 0; const gateB = deferred<ReturnType<typeof mkPage>>();
    hub.api.labelImages = async (id, query) => id === b.id ? gateB.promise : (++aReads, !query?.offset ? mkPage(1001, 1000, true) : aReads === 2 ? mkPage(1000, 0, true) : mkPage(1001, 1, false));
    const sel = await pickLabelJobSource(a.id);
    expect((await until(() => q('.note.warn[data-unreviewed]'), 'the unreviewed note')).textContent).toMatch(/^1 of its 1,001 labeled images/);
    expect(aReads).toBe(4);
    pickOption(sel, b.id); await settle(); expect(q('.note.warn')).toBeNull();
    gateB.resolve(mkPage(3, 3, true)); await settle(); expect(q('.note.warn')).toBeNull();
  });

  it('creates generated-scene benchmarks, enforces capability/8-class/API parity, filters the list, and renders ring/heart shapes', async () => {
    hub.features = [BENCH_FEATURE];
    await openNewBench();
    expect(genRadio().disabled).toBe(true);
    hub.features = [BENCH_FEATURE, BENCH_GENERATED_FEATURE]; flushSync();
    expect(genRadio().disabled).toBe(false);

    const createSpy = vi.spyOn(hub.api, 'createBench'), goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(genRadio()); expect(undescribedFields(document)).toEqual([]);
    typeInput(nameIn(), 'Synthetic shapes stress');
    typeInput(q<HTMLInputElement>('input[id$="-gimg"]'), '32');
    typeInput(q<HTMLInputElement>('input[id$="-gseed"]'), '42');
    clickRadio(/^480$/, q('[role="radiogroup"][aria-label="Image size"]'));
    click(q<HTMLInputElement>('label.aspect-toggle input[type="checkbox"]'));
    submitForm(); await settle();

    expect(createSpy).toHaveBeenCalledTimes(1);
    const body = createSpy.mock.calls[0]![0];
    expect(body).toEqual({ name: 'Synthetic shapes stress', description: '', source: { kind: 'generated', images: 32, classes: ['circle', 'square', 'triangle'], imgsz: 480, seed: 42, vary_aspect: true } });
    expect('max_images' in body).toBe(false);
    expect(goSpy).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));

    const created = (await hub.api.benches()).find((b) => b.name === 'Synthetic shapes stress')!;
    expect(isGeneratedBenchSource(created.source)).toBe(true);
    expect(created).toMatchObject({ source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'generated (32×480px, varied aspect, seed 42)', images: 32 });

    createSpy.mockClear();
    await openNewBench();
    click(genRadio()); typeInput(nameIn(), 'Too many classes');
    const clsInput = q<HTMLInputElement>('input[id$="-gcls"]');
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, extra');
    expect([q('[role="alert"]')?.textContent?.includes('extra'), q('.chips')?.classList.contains('invalid')]).toEqual([true, true]);
    submitForm(); await settle(); expect(createSpy).not.toHaveBeenCalled();

    pressKey(clsInput, 'Enter');
    expect([text().includes('extra left out'), q('[role="alert"]')?.textContent?.trim(), q('.chips')?.classList.contains('invalid'), submitBtn().disabled]).toEqual([true, '', false, false]);
    submitForm(); await settle(); expect(createSpy).toHaveBeenCalledTimes(1);
    const sent = createSpy.mock.calls[0]![0];
    expect(sent.source.kind === 'generated' ? sent.source.classes : []).toHaveLength(8);

    env.resetSubcase();
    const smoke = await hub.api.createBench({ name: 'Gen Smoke Bench', source: { kind: 'generated', images: 12, classes: ['circle', 'star'], imgsz: 320, seed: 7, vary_aspect: false } });
    await env.page(BenchmarkPage, `/benchmarks/${smoke.id}`, 20);
    expect(['Generated', 'generated (12×320px, seed 7)', 'generated scenes'].every((s) => text().includes(s))).toBe(true);
    expect(text()).not.toContain('deleted since');

    await env.page(Benchmarks, '/benchmarks', 20);
    const totalFixed = qa<HTMLTableCellElement>('table.benches thead th').map((th) => Number.parseInt(th.style.width, 10)).filter(Number.isFinite).reduce((a, b) => a + b, 0);
    const srcRow = q('table.benches tbody tr[data-row] td.src .src-row');
    expect([totalFixed <= 780, srcRow?.getAttribute('title')?.includes('generated scenes'), Boolean(q('.src-name.truncate', srcRow))]).toEqual([true, true, true]);
    clickRadio('Generated');
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((a) => a.textContent?.trim())).toEqual(['Gen Smoke Bench']);

    const custom = await hub.api.createBench({ name: 'Custom case bench', source: { kind: 'generated', images: 4, classes: ['Bolt', 'bolt'], imgsz: 64, seed: 1 } });
    expect(custom.classes).toEqual(['Bolt', 'bolt']);
    await expect(hub.api.createBench({ name: 'Shape collision', source: { kind: 'generated', images: 4, classes: ['Circle', 'circle'], imgsz: 64, seed: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(hub.api.createBench({ name: 'Unknown field', source: { kind: 'generated', images: 4, extra_field: true } as never })).rejects.toMatchObject({ status: 422, code: 'invalid_body' });

    expect([resolveGeneratedShapes(['ring', 'heart']), resolveGeneratedShapes(['Circle', 'Bolt', 'bolt'])]).toEqual([['ring', 'heart'], ['circle', 'square', 'triangle']]);
    const calls = { ellipse: [] as unknown[][], bezierCurveTo: [] as unknown[][], fill: [] as unknown[][] };
    const noop = vi.fn(), grad = () => ({ addColorStop: noop });
    const ctxStub = new Proxy({ createLinearGradient: grad, createRadialGradient: grad, ellipse: (...a: unknown[]) => calls.ellipse.push(a), bezierCurveTo: (...a: unknown[]) => calls.bezierCurveTo.push(a), fill: (...a: unknown[]) => calls.fill.push(a) } as Record<string, unknown>, { get: (t, k: string) => t[k] ?? noop }) as unknown as CanvasRenderingContext2D;
    vi.stubGlobal('OffscreenCanvas', undefined);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctxStub);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(new Blob(['ok'], { type: 'image/jpeg' })));
    await renderImage(
      { id: 'gen_ring_heart', name: 'gen', path: 'generated', format: 'yolo', classes: ['ring', 'heart'], classWeights: [1, 1], classShape: ['round', 'square'], renderShapes: resolveGeneratedShapes(['ring', 'heart']), splits: { train: 0, val: 1, test: 0 }, width: 128, height: 128, meanBoxes: 2, emptyRate: 0, sizeRange: [0.2, 0.3], brokenLabels: 0, createdAgoS: 0, style: 'shapes', seed: 1 },
      { id: '1', file: '000000.jpg', split: 'val', width: 128, height: 128, boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }, { class: 1, x1: 60, y1: 60, x2: 100, y2: 100 }] },
      0,
    );
    expect([calls.ellipse.length >= 2, calls.fill.some((c) => c[0] === 'evenodd'), calls.bezierCurveTo.length >= 2]).toEqual([true, true, true]);
  });
});

describe('the benchmark page & plan editing', () => {
  const page = (path: string, rounds = 14) => env.page(BenchmarkPage, path, rounds);
  const openPlan = () => page('/benchmarks/bn_9f03?tab=conditions', 10);
  const weight = (name = 'Haze') => q<HTMLInputElement>(`input[aria-label="Weight of ${name}"]`);
  const planBtn = (label: string, root: ParentNode = q('.plan')) => button(label, root);

  function expectLeaveBlocked(condName: string) {
    router.go('/runs'); flushSync();
    expect([Boolean(dlg()), new RegExp(`${condName}: the weight is empty`).test(dlg().textContent ?? ''), planBtn('Save plan', dlg())!.disabled]).toEqual([true, true, true]);
  }

  it('keeps "made … ago" current and shows frozen vs editable plans', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'Date'] });
    try {
      const made = (await hub.api.benches()).find((b) => b.id === 'bn_3c90')!.created;
      vi.setSystemTime(Date.parse(made) + 10_000);
      await page('/benchmarks/bn_3c90'); expect(text()).toContain('made just now');
      vi.setSystemTime(Date.parse(made) + 5 * 60_000); vi.advanceTimersByTime(30_000); flushSync();
      expect(text()).toContain('made 6m ago');
    } finally { vi.useRealTimers(); }

    env.resetSubcase();
    await page('/benchmarks/bn_7a41?tab=conditions');
    const tab = document.getElementById('bn-tab-panel')!;
    expect([text().includes(FROZEN), qa('input[role="switch"]', tab).length, qa('button.sev', tab).length, button(/^Design with an agent/), qa('.sev.static.has', tab).length > 0]).toEqual([true, 0, 0, undefined, true]);

    await openPlan();
    click(qa<HTMLButtonElement>('button.sev').find((b) => b.getAttribute('aria-pressed') === 'false')!);
    const add = button(/Add entry/, q('header'))!;
    expect([add.disabled, Boolean(why(add))]).toEqual([true, true]);
    const go = vi.spyOn(history, 'pushState');
    router.go('/benchmarks'); flushSync();
    expect([Boolean(dlg()), go.mock.calls.length]).toEqual([true, 0]);

    clickBtn('Discard changes', dlg()); await settle(); await openPlan();
    expect(weight().value).toBe('1');
    typeInput(weight(), '3'); expect(text()).toMatch(/Unsaved changes/);
    clickBtn('Discard'); expect([/Unsaved changes/.test(text()), weight().value]).toEqual([false, '1']);
  });

  it('enforces empty-weight leave guards and recovery', async () => {
    await openPlan();
    const other = () => qa<HTMLInputElement>('input[aria-label^="Weight of "]').find((w) => w.getAttribute('aria-label') !== 'Weight of Haze')!;
    typeInput(weight(), '3'); expect(button('Save plan')!.disabled).toBe(false);
    typeInput(weight(), '');
    expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled, /Haze: the weight is empty/.test(text())]).toEqual(['true', true, true]);

    typeInput(other(), '2');
    expect([weight().value, weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual(['', 'true', true]);
    router.go('/benchmarks/bn_9f03', { replace: true }); await settle();
    router.go('/benchmarks/bn_9f03?tab=conditions', { replace: true }); await settle();
    expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['', 'true']);

    const put = vi.spyOn(hub.api, 'updateBench');
    router.go('/benchmarks'); flushSync();
    const save = button('Save plan', dlg())!;
    expect([/Haze: the weight is empty/.test(dlg().textContent ?? ''), save.disabled]).toEqual([true, true]);
    click(save); await settle(); expect(put).not.toHaveBeenCalled();

    clickBtn('Discard changes', dlg()); await settle(); await openPlan();
    typeInput(weight(), '3'); typeInput(weight(), ''); typeInput(weight(), '2');
    expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual([null, false]);
    clickBtn('Discard'); expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['1', null]);
  });

  it('detects remote plan conflicts and preserves concurrent edits while saving', async () => {
    await openPlan();
    typeInput(weight(), '3'); expect(text()).not.toMatch(/Changed elsewhere/);
    await remoteUpdateWeight('bn_9f03', (c) => c !== 'haze', 4); await settle();
    expect([/Changed elsewhere while you edited/.test(text()), weight().value]).toEqual([true, '3']);
    clickBtn('Discard'); expect([/Changed elsewhere/.test(text()), weight().value]).toEqual([false, '1']);

    typeInput(weight(), '3');
    router.go('/benchmarks/bn_9f03', { replace: true }); await settle();
    await remoteUpdateWeight('bn_9f03', (c) => c !== 'haze', 5); await settle();
    router.go('/benchmarks'); flushSync();
    expect(dlg().textContent).toMatch(/also saved from another tab or window while you edited/);

    env.resetSubcase(); await openPlan();
    typeInput(weight(), '3');
    const { release, real } = holdNextUpdateBench(true), success = vi.spyOn(toast, 'success');
    clickBtn('Save plan'); await settle();
    const b = await hub.api.bench('bn_9f03');
    await real('bn_9f03', { plan: { ...b.plan, conditions: b.plan.conditions.map((c) => (c.condition !== 'haze' ? { ...c, weight: 4 } : { ...c, weight: 1 })) } });
    await settle(); release(); await settle();
    expect([/Changed elsewhere while you edited/.test(text()), weight().value, success.mock.calls.length]).toEqual([true, '3', 0]);

    env.resetSubcase(); await openPlan();
    const hold1 = holdNextUpdateBench(), [s1, i1] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info')];
    typeInput(weight('Low light'), '2'); click(planBtn('Save plan')!); expect(planBtn('Discard')!.disabled).toBe(true);
    typeInput(weight('Overexposure'), '3'); hold1.release(); await settle();
    expect([weight('Low light').value, weight('Overexposure').value, Boolean(planBtn('Save plan')), planBtn('Discard')!.disabled, text().includes('Unsaved changes'), text().includes('Changed elsewhere'), s1.mock.calls.length]).toEqual(['2', '3', true, false, true, false, 0]);
    expect(i1).toHaveBeenCalledWith('Earlier plan saved', expect.stringMatching(/still unsaved/));

    click(planBtn('Save plan')!); await settle();
    expect([s1.mock.calls.length > 0, planBtn('Save plan')]).toEqual([true, undefined]);
    const saved = await hub.api.bench('bn_9f03');
    expect([saved.plan.conditions.find((x) => x.condition === 'low_light')?.weight, saved.plan.conditions.find((x) => x.condition === 'overexposure')?.weight]).toEqual([2, 3]);
  });

  it('handles mid-save empty weights and f32 rounding', async () => {
    await openPlan();
    const hold2 = holdNextUpdateBench();
    typeInput(weight('Low light'), '4'); click(planBtn('Save plan')!); typeInput(weight('Overexposure'), '');
    hold2.release(); await settle();
    expect([weight('Overexposure').value, weight('Overexposure').getAttribute('aria-invalid')]).toEqual(['', 'true']);
    expectLeaveBlocked('Overexposure'); clickBtn('Discard changes', dlg()); await settle();

    await openPlan();
    typeInput(weight('Low light'), '5');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4); await settle();
    expect(text()).toContain('Changed elsewhere while you edited');
    const hold3 = holdNextUpdateBench();
    click(planBtn('Save plan')!); typeInput(weight('Overexposure'), '6');
    hold3.release(); await settle();
    expect([weight('Overexposure').value, text().includes('Unsaved changes'), text().includes('Changed elsewhere')]).toEqual(['6', true, false]);

    env.resetSubcase(); await openPlan();
    typeInput(weight(), '2.00000001');
    const realPut = hub.api.updateBench.bind(hub.api);
    vi.spyOn(hub.api, 'updateBench').mockImplementation((id, req) =>
      realPut(id, req.plan ? { ...req, plan: { ...req.plan, conditions: req.plan.conditions.map((c) => ({ ...c, weight: Math.fround(c.weight) })) } } : req),
    );
    const [okToast, infoToast, go] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info'), vi.spyOn(history, 'pushState')];
    router.go('/benchmarks'); flushSync(); expect(dlg().textContent).not.toMatch(/another tab/);
    clickBtn('Save plan', dlg()); await settle();
    expect([infoToast.mock.calls.length, okToast.mock.calls.length > 0, go.mock.calls.length > 0, (await hub.api.bench('bn_9f03')).plan.conditions.find((c) => c.condition === 'haze')!.weight]).toEqual([0, true, true, 2]);
  });

  it('applies agent proposals and keeps preview stable on unrelated bench updates', async () => {
    await openPlan();
    typeInput(weight(), ''); expect(weight().getAttribute('aria-invalid')).toBe('true');
    const b2 = await hub.api.bench('bn_9f03');
    const plan = { ...b2.plan, conditions: b2.plan.conditions.map((c) => ({ ...c, weight: c.condition === 'haze' ? 2 : c.weight })), rationale: 'Haze matters.', designed_by: { agent: 'claude' as const, model: null } };
    vi.spyOn(hub.api, 'designBench').mockResolvedValue({ plan, usage: {} } as BenchDesign);
    clickBtn(/^Design with an agent/); await settle();
    click(await until(() => qa<HTMLButtonElement>('dialog[open] button').find((x) => /^Ask /.test(x.textContent?.trim() ?? '') && !x.disabled), 'Ask')); await settle();
    click(await until(() => button('Use this plan', dlg()), 'Use this plan')); await settle();
    expect([weight().value, weight().getAttribute('aria-invalid'), /Haze: the weight is empty/.test(text())]).toEqual(['2', null, false]);

    const url = vi.spyOn(hub.api, 'benchImageUrl').mockImplementation(async (_b, im, o) => `blob:${im}/${o?.condition ?? ''}`);
    await openPlan(); click(q<HTMLButtonElement>('button[aria-label="Next image"]')); await settle();
    expect(q('.stage .side.changed')).not.toBeNull();
    const list = vi.spyOn(hub.api, 'benchImages'); url.mockClear();
    await hub.api.updateBench('bn_9f03', { name: 'Renamed elsewhere' }); flushSync();
    expect(q('.stage .side.changed')).not.toBeNull(); await settle();
    expect([list.mock.calls.length, url.mock.calls.length, q('.pv .file')?.textContent]).toEqual([0, 0, (await hub.api.benchImages('bn_9f03', { offset: 1, limit: 1 })).images[0]!.file]);
  });

  it('guards empty-only edits and gates Add entry on unreadable weights', async () => {
    await openPlan();
    typeInput(weight('Low light'), '');
    expect([weight('Low light').getAttribute('aria-invalid'), Boolean(planBtn('Discard')), planBtn('Save plan'), Boolean(planBtn('Design with an agent'))]).toEqual(['true', true, undefined, true]);
    click(planBtn('Discard')!);
    expect([weight('Low light').value, weight('Low light').getAttribute('aria-invalid'), planBtn('Discard')]).toEqual(['1', null, undefined]);

    typeInput(weight('Low light'), ''); expectLeaveBlocked('Low light'); expect(router.route.path).toBe('/benchmarks/bn_9f03');
    clickBtn('Discard changes', dlg()); await settle(); expect([dlg(), router.route.path]).toEqual([null, '/runs']);

    await openPlan(); await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4); await settle();
    expect([weight('Haze').value, planBtn('Save plan'), text().includes('Changed elsewhere')]).toEqual(['4', undefined, false]);

    typeInput(weight('Low light'), '2'); typeInput(weight('Overexposure'), '');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'low_light', 2); await settle();
    expect([weight('Overexposure').value, Boolean(planBtn('Discard')), button('Add entry')!.disabled, text().includes('Changed elsewhere')]).toEqual(['', true, true, false]);

    const startSpy = vi.spyOn(hub.api, 'startBenchEntry');
    click(qa<HTMLButtonElement>('[role="tab"]').find((b) => b.textContent?.includes('Leaderboard'))!); await settle();
    const addButtons = qa<HTMLButtonElement>('button').filter((b) => !b.closest('dialog') && b.textContent?.trim() === 'Add entry');
    expect(addButtons).toHaveLength(2);
    for (const b of addButtons) { expect(b.disabled).toBe(true); click(b); }
    expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=model'); await settle();
    expect([dlg().textContent?.includes('Save or discard the plan'), submitBtn().disabled]).toEqual([true, true]);
    submitForm(dlg()); await settle(); expect(startSpy).not.toHaveBeenCalled();
  });

  it('announces a queued model without guessing the device that will run it', async () => {
    const success = vi.spyOn(toast, 'success');
    const start = hub.api.startBenchEntry.bind(hub.api);
    vi.spyOn(hub.api, 'startBenchEntry').mockImplementationOnce(async (id, req) => ({
      ...await start(id, req), name: 'Orchard', status: 'queued' as const, speed: null,
    }));
    await page('/benchmarks/bn_9f03?add=model');
    submitForm(dlg());
    await until(() => success.mock.calls.length > 0, 'entry added');
    expect(success).toHaveBeenCalledWith('Entry added', 'Orchard · queued');
  });

  it('syncs ?add= & Back and gates Add entry on SSE resync outage', async () => {
    await page('/benchmarks/bn_9f03', 12); expect(dlg()).toBeNull();
    router.go('/benchmarks/bn_9f03?add=agent', { replace: true }); await settle();
    expect(radio(/^Agent$/, dlg())?.getAttribute('aria-checked')).toBe('true');
    clickBtn('Cancel', dlg()); await settle(); expect([dlg(), router.route.query.get('add')]).toEqual([null, null]);

    router.go('/benchmarks/bn_9f03?add=model', { replace: true }); await settle(); expect(dlg()).not.toBeNull();
    router.go('/benchmarks/bn_9f03', { replace: true }); await settle(); expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=external');
    let [allowClose, closeCalls] = [false, 0], state!: ReturnType<typeof useAddQuery>;
    env.mount(() => ((state = useAddQuery(() => router.go('/benchmarks/bn_9f03', { replace: true }), () => (closeCalls++, allowClose))), <div />));
    expect(state.addOpen.get()).toBe(true);
    goRoute('/benchmarks/bn_9f03'); expect([closeCalls, state.addOpen.get()]).toEqual([1, true]);
    goRoute('/benchmarks/bn_9f03?add=external'); allowClose = true; goRoute('/benchmarks/bn_9f03');
    expect(state.addOpen.get()).toBe(false);

    env.resetSubcase();
    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    await page('/benchmarks/bn_9f03?add=model', 12); expect(submitBtn().disabled).toBe(false);

    const realEntries = hub.api.benchEntries.bind(hub.api);
    const entriesSpy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(new ApiError(0, 'network', 'Failed to fetch'));
    sseHandlers.connection?.('reconnecting');
    await new Promise((r) => setTimeout(r, RESYNC_MS + 40)); await settle(4);
    expect(submitBtn().disabled).toBe(true);
    for (const b of qa<HTMLButtonElement>('button').filter((x) => !x.closest('dialog') && x.textContent?.trim() === 'Add entry')) expect(b.disabled).toBe(true);

    entriesSpy.mockImplementation(realEntries); sseHandlers.connection?.('open'); sseHandlers.reconnect?.(); await settle(6);
    expect(submitBtn().disabled).toBe(false);
  });

  it('distinguishes repeated names when selecting or deleting an entry', async () => {
    const remove = vi.spyOn(hub.api, 'deleteBenchEntry');
    const success = vi.spyOn(toast, 'success');
    await page('/benchmarks/bn_3c90');
    const row = (id: string) => q<HTMLElement>(`table.board tr[data-id="${id}"]`);
    expect(q('.m-partial').parentElement!.textContent).toMatch(/partial\s+\d/);
    clickBtn('Select', q('.phone-pick'));
    for (const id of ['be_f100', 'be_f101']) {
      const label = `fasteners-s-v1 · ${id}`;
      const phone = q<HTMLAnchorElement>(`ul.rows a[href$="/entries/${id}"]`);
      expect(row(id).getAttribute('aria-label')).toBe(label);
      expect(q('a.name', row(id)).getAttribute('aria-label')).toBe(label);
      expect(qa('.ident.mono', q('td.lead', row(id))).map((el) => el.textContent)).toContain(id);
      expect(qa('.ident.mono', phone).map((el) => el.textContent)).toContain(id);
      for (const parent of [row(id), phone.closest('li')!]) {
        expect(q('input[type="checkbox"]', parent).getAttribute('aria-label')).toBe(`Select ${label} for comparison`);
      }
    }
    await clickMenuItem(env.target, 'Actions for fasteners-s-v1 · be_f100', 'Delete entry');
    expect(dlg().textContent).toContain('Delete fasteners-s-v1 · be_f100?');
    clickBtn('Delete entry', dlg());
    await settle();
    expect(remove).toHaveBeenCalledWith('bn_3c90', 'be_f100');
    expect(success).toHaveBeenCalledWith('Deleted fasteners-s-v1 · be_f100', expect.any(String));
    expect(row('be_f101').getAttribute('aria-label')).toBe('fasteners-s-v1');
    expect(q('td.lead', row('be_f101')).textContent).not.toContain('be_f101');
    expect(q('ul.rows a[href$="/entries/be_f101"]').textContent).not.toContain('be_f101');

    // Live SSE removal drops the <Ident>, overlap tooltip uses leader's entryLabel, and SSE progress ticks keep repeated stable.
    env.resetSubcase();
    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    const realEntries = hub.api.benchEntries.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) => {
      const list = await realEntries(id, s);
      const leader = list.find((e) => e.id === 'be_f101')!;
      return list.map((e) => (e.id === 'be_f102' ? { ...e, name: ' fasteners-s-v1 ', ci95: leader.ci95 } : e));
    });
    await page('/benchmarks/bn_3c90');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const plot = q<HTMLElement>('.plot', row('be_f102'));
      plot.dispatchEvent(new Event('pointerenter')); vi.advanceTimersByTime(500);
      expect(document.getElementById('folo-tooltip')?.textContent).toContain('overlaps fasteners-s-v1 · be_f101’s');
      plot.dispatchEvent(new Event('pointerleave')); vi.advanceTimersByTime(200);
    } finally { vi.useRealTimers(); }

    sseHandlers.removed?.({ id: 'be_f100' });
    sseHandlers.removed?.({ id: 'be_f102' });
    flushSync();
    expect(row('be_f101').getAttribute('aria-label')).toBe('fasteners-s-v1');
    expect(q('td.lead', row('be_f101')).textContent).not.toContain('be_f101');
    expect(q('ul.rows a[href$="/entries/be_f101"]').textContent).not.toContain('be_f101');

    // Structural equality on repeated Set + trimmed/blank name normalization
    env.resetSubcase();
    let liveSse: BenchEventHandlers = {};
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((liveSse = h), realEvents(id, h)));
    let benchLive!: ReturnType<typeof useBenchLive>, labelRuns = 0;
    env.mount(() => {
      benchLive = useBenchLive(() => 'bn_3c90');
      const sample = { id: 'be_f101', name: 'fasteners-s-v1' } as never;
      effect(() => { void benchLive.entryLabel(sample); labelRuns++; });
      return <div />;
    });
    await settle(16);
    const runsAfterLoad = labelRuns;
    const running = benchLive.live.entries.find((e) => e.id === 'be_f108')!;
    liveSse.entry?.({ ...running, progress: { ...running.progress, done: running.progress.done + 1 } });
    flushSync();
    expect(labelRuns).toBe(runsAfterLoad);
    expect(benchLive.entryLabel({ ...running, id: 'be_blank', name: '   ' })).toBe('be_blank');
    expect(benchLive.entryLabel({ ...running, id: 'be_trim', name: ' fasteners-s-v1 ' })).toBe('fasteners-s-v1 · be_trim');
  });

  it('names the exact result when deleting from an entry page with a repeated name', async () => {
    const success = vi.spyOn(toast, 'success');
    await env.page(BenchEntryPage, '/benchmarks/bn_3c90/entries/be_f101', 16);
    expect(document.title).toBe('fasteners-s-v1 · be_f101 · FOLO Studio');
    expect(q('nav.jump').getAttribute('aria-label')).toBe("Sections of fasteners-s-v1 · be_f101's result");
    expect(q('.sub.phone-only .ident.mono')?.textContent).toBe('be_f101');
    expect(q('.sub.phone-only')?.textContent).toMatch(/^be_f101 · Done/);
    await clickMenuItem(env.target, 'More entry actions', 'Delete entry');
    expect(dlg().textContent).toContain('Delete fasteners-s-v1 · be_f101?');
    clickBtn('Delete entry', dlg());
    await settle();
    expect(success).toHaveBeenCalledWith('Deleted fasteners-s-v1 · be_f101', expect.any(String));

    await env.page(BenchEntryPage, '/benchmarks/bn_3c90/entries/be_f102', 16);
    expect(q('.sub.phone-only .ident.mono')).toBeNull();
    expect(q('.sub.phone-only')?.textContent).toMatch(/^Done/);
  });

  it('waits for entries before rendering empty state, labels Complete accurately, and orders/caps Compare selection', async () => {
    vi.useFakeTimers();
    try {
      hub.api = new MockApi('normal', 140);
      env.route(BenchmarkPage, '/benchmarks/bn_3c90');
      await vi.advanceTimersByTimeAsync(60); flushSync(); expect(text()).not.toMatch(/No entries yet/);
      await vi.advanceTimersByTimeAsync(400); flushSync(); expect(qa('table.board tbody tr[data-id]').length).toBeGreaterThan(0);
    } finally { vi.useRealTimers(); }

    env.resetSubcase(); await page('/benchmarks/bn_3c90');
    const ran = (status: string) => qa('table.board tbody tr[data-id]').filter((r) => r.textContent!.includes(status)).map((r) => q('td.ran', r).textContent!.trim());
    expect(qa('table.board tbody td.ran').map((td) => td.textContent!.trim())).toContain('Complete');
    expect([ran('Failed').length, ran('Failed')[0]?.includes('Complete'), ran('Running')[0]?.includes('Complete')]).toEqual([1, false, false]);
    expect([q('ul.rows .m-map b').textContent, /95% interval [\d.]+–[\d.]+/.test(q('ul.rows .m-map').textContent ?? ''), q('table.board th.axes-col .sr-only').textContent?.includes('Accuracy')]).toEqual([q('table.board tbody .map-v').textContent, true, true]);

    const box = (id: string) => q<HTMLInputElement>(`table.board tbody tr[data-id="${id}"] input[type="checkbox"]`);
    click(box('be_f100')); click(box('be_f101'));
    expect(qa('table.board tbody tr[data-id]').map((r) => r.dataset.id).filter((x) => x === 'be_f100' || x === 'be_f101')).toEqual(['be_f101', 'be_f100']);
    const compare = () => qa<HTMLElement>('header a, header button').find((b) => /^Compare/.test(b.textContent?.trim() ?? ''))!;
    expect(compare().getAttribute('href')).toBe('#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100');
    click(q<HTMLButtonElement>('header button[aria-label="Clear selection"]'));

    const boxes = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]');
    expect([boxes.length, q('table.board')?.classList.contains('pickable'), compare().getAttribute('aria-disabled') === 'true' || (compare() as HTMLButtonElement).disabled]).toEqual([7, true, true]);
    for (const b of boxes.slice(0, 5)) click(b);
    expect([boxes.filter((b) => b.checked).length, boxes[4]!.disabled]).toEqual([4, true]);

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const cappedLabel = boxes[4]!.closest<HTMLLabelElement>('label.hit')!;
      cappedLabel.dispatchEvent(new Event('pointerenter')); vi.advanceTimersByTime(500);
      expect(document.getElementById('folo-tooltip')?.textContent).toBe('Compare up to 4 entries');
      cappedLabel.dispatchEvent(new Event('pointerleave')); vi.advanceTimersByTime(200);
    } finally { vi.useRealTimers(); }

    const first4 = qa('table.board tbody tr[data-id]').slice(0, 4).map((r) => r.dataset.id);
    expect(compare().getAttribute('href')).toBe(`#/benchmarks/bn_3c90/compare?entries=${first4.join(',')}`);
    const clear = q<HTMLButtonElement>('header button[aria-label="Clear selection"]'), lbTab = document.getElementById('bn-tab-leaderboard');
    expect(lbTab).not.toBeNull(); clear.focus(); click(clear);
    expect([boxes.filter((b) => b.checked).length, boxes[4]!.disabled, q('header button[aria-label="Clear selection"]'), document.activeElement]).toEqual([0, false, null, lbTab]);
  });

  it('redirects away from "Benchmark not found" if a 404 resync clears the benchmark before DELETE resolves', async () => {
    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    await page('/benchmarks/bn_9f03', 12);

    const delGate = deferred<void>(), delSpy = vi.spyOn(hub.api, 'deleteBench').mockImplementation(() => delGate.promise), goSpy = vi.spyOn(router, 'go');
    await clickMenuItem(env.target, 'More benchmark actions', 'Delete benchmark');
    clickBtn('Delete benchmark', dlg()); expect(delSpy).toHaveBeenCalledWith('bn_9f03');

    vi.spyOn(hub.api, 'bench').mockRejectedValue(new ApiError(404, 'not_found', 'benchmark not found'));
    sseHandlers.reconnect?.(); await settle(6);
    expect([text().includes('Benchmark not found'), goSpy.mock.calls.length]).toEqual([true, 0]);

    delGate.resolve(); await settle(6);
    expect([goSpy.mock.calls.at(-1), router.location.path, text().includes('Benchmark not found')]).toEqual([['/benchmarks', { replace: true }], '/benchmarks', false]);
  });
});

describe('the list', () => {
  const formOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New benchmark'));

  it('lists benchmarks, empty state, unsupported server state, and reactive ?new=1 without polling when unsupported (#309)', async () => {
    await env.page(Benchmarks, '/benchmarks', 20);
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((x) => x.textContent?.trim())).toEqual(['Sorting tray, night shift', 'Fasteners val', 'Pond fish', 'Shapes val']);
    env.resetSubcase({ scenario: 'empty' }); await env.page(Benchmarks, '/benchmarks', 20);
    expect([qa('table.benches tbody tr[data-row]').length, Boolean(q('.empty'))]).toEqual([0, true]);

    env.resetSubcase({ scenario: 'no-bench' }); await env.page(Benchmarks, '/benchmarks', 20);
    expect([q('table.benches'), Boolean(q('a[href="#/models"]'))]).toEqual([null, true]);

    env.resetSubcase();
    const go = stubRouterGo(); await env.page(Benchmarks, '/benchmarks', 10); expect(formOpen()).toBe(false);
    goRoute('/benchmarks?new=1');
    expect([formOpen(), go.mock.calls.at(-1), router.route.query.get('new')]).toEqual([true, ['/benchmarks', { replace: true }], null]);
    hub.features = ['queue_control']; flushSync(); expect(formOpen()).toBe(false);

    env.resetSubcase({ scenario: 'no-bench' });
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    try {
      const benchesSpy = vi.spyOn(hub.api, 'benches');
      hub.features = ['queue_control']; env.route(Benchmarks, '/benchmarks');
      await Promise.resolve(); flushSync();
      expect([text().includes('This server has no vision benchmarks'), benchesSpy.mock.calls.length]).toEqual([true, 0]);
      vi.advanceTimersByTime(30_000); await Promise.resolve();
      expect(benchesSpy).not.toHaveBeenCalled();
    } finally { vi.useRealTimers(); }
  });

  it.each([
    ['lists benchmarks', [BENCH_FEATURE], true],
    ['lists features without benchmarks', ['queue_control'], false],
    ['lists no features (an older server, the demo)', null, true],
  ] as const)('?new=1 on a server whose health %s', async (_what, features, opens) => {
    if (!opens) hub.api = new MockApi('no-bench', 0);
    hub.features = features;
    env.route(Benchmarks, '/benchmarks?new=1');
    expect(formOpen()).toBe(opens);
    if (!opens) { await until(() => text().includes('This server has no vision benchmarks'), 'the explanation'); expect(formOpen()).toBe(false); }
  });
});

describe('AddEntry, Worker offloading, dialog busy guards & stale page actions', () => {
  const jsonFile = (body: string, name: string) => new File([body], name, { type: 'application/json' });
  const pause = (ms = 10) => new Promise((r) => setTimeout(r, ms));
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
  async function readPending(name: string, what: string, waitForBusy = true) {
    const gate = deferred<string>(), file = jsonFile('{}', name);
    const read = vi.spyOn(file, 'text').mockReturnValue(gate.promise);
    selectFile(file);
    await until(() => read.mock.calls.length > 0 && (!waitForBusy || q('.f-state.busy')), what);
    return gate;
  }

  it('validates model/agent/external AddEntry flows, multi-part uploads, cancellation, and stale file reads', async () => {
    await dialog('model');
    const sel = q<HTMLSelectElement>('select[id$="-model"]'); pickOption(sel, 'm_mini_n');
    expect([qa('.chip.miss').map((x) => x.textContent?.replace(/,.*$/, '').trim()), q<HTMLOptionElement>('option[value="m_coco_s"]', sel)?.disabled]).toEqual([['washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'], true]);
    const imgInput = q<HTMLInputElement>('input[id$="-mimages"]'); typeInput(imgInput, '99999');
    expect([q('.field.invalid [role="alert"]')?.textContent, why(submitBtn())]).toEqual([expect.stringMatching(/A whole number from 1 to/), 'Fix the fields first']);
    typeInput(imgInput, ''); expect(q('.field.invalid')).toBeNull();

    await dialog('model', 'bn_3c90', (m) => m.id === 'm_coco_s');
    const help = q('.no-model');
    expect([q('.nm-title', help)?.textContent, q<HTMLAnchorElement>('a', help)?.getAttribute('href'), submitBtn().disabled, why(submitBtn())]).toEqual([expect.stringMatching(/^No model here knows bolt, nut, washer, screw or \d+ more$/), expect.stringMatching(/^#\/runs\/new\?dataset=|^#\/datasets\/label\//), true, 'No model knows these classes']);
    clickBtn('Use an agent', help); expect(q('.no-model')).toBeNull();

    const { onstarted: onAgent } = await dialog('agent');
    expect([q<HTMLInputElement>('input[id$="-aimages"]').value, q('.lead-note')?.textContent]).toEqual(['48', expect.stringMatching(/draws boxes with confidences.*calibration is measured/)]);
    submitForm(); await settle(); expect(onAgent).toHaveBeenCalledWith(expect.objectContaining({ images: 48, conditions: false, scored: false }));

    const { onstarted, validJson } = await dialog('external', 'bn_9f03');
    const bad = await pickFile(INVALID_JSON, 'det-predictions.json');
    expect([bad.className.includes('bad'), /^Record 1: box 1/.test(bad.textContent ?? ''), Boolean(why(submitBtn())), onstarted.mock.calls.length]).toEqual([true, true, true, 0]);
    expect((await pickFile(validJson, 'baseline-predictions.json')).className).toContain('ok'); expect(nameInput().value).toBe('baseline');
    await pickFile(validJson, 'candidate-predictions.json'); expect(nameInput().value).toBe('candidate');
    typeInput(nameInput(), 'my-custom-detector'); await pickFile(validJson, 'other-predictions.json'); expect(nameInput().value).toBe('my-custom-detector');
    typeInput(nameInput(), ''); await pickFile(validJson, 'det-predictions.json'); expect(nameInput().value).toBe('det');
    submitForm(); await settle(); expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'det' }));

    const large = await dialog('external', 'bn_9f03'), { records, passes } = await pickLarge(), parts = vi.spyOn(hub.api, 'sendBenchPredictions');
    submitForm(); await until(() => large.onstarted.mock.calls.length > 0, 'the entry started');
    expect([parts.mock.calls.length, parts.mock.calls.reduce((n, c) => n + c[2].length, 0)]).toEqual([passes, records.length]);
    expect(large.onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'big', conditions: true }));

    env.resetSubcase();
    const failed = await dialog('external', 'bn_9f03'); await pickLarge();
    let n = 0; const real = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation(async (...a) => { if (++n === 3) throw new ApiError(400, 'invalid_body', 'Record 7: box 1: "class" must be a class index from 0 to 5.'); return real(...a); });
    const stop = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm(); await until(() => /Record 7: box 1/.test(text()), 'the server’s message'); await settle();
    expect([failed.onstarted.mock.calls.length, stop.mock.calls.length, (await hub.api.benchEntries('bn_9f03')).length, (await hub.api.bench('bn_9f03')).active]).toEqual([0, 1, 0, false]);

    env.resetSubcase(); await dialog('external', 'bn_9f03'); await pickLarge();
    let m = 0; const real2 = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation((...a) => (++m === 2 ? new Promise(() => {}) : real2(...a)));
    const stop2 = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm(); await until(() => q('dialog[open] .f-send'), 'the send');
    clickBtn('Cancel', dlg()); expect(stop2).not.toHaveBeenCalled();
    clickBtn('Stop and discard'); await settle(); expect([stop2.mock.calls.length, (await hub.api.benchEntries('bn_9f03')).length]).toEqual([1, 0]);

    env.resetSubcase();
    const { isOpen, validJson: valid2 } = await dialog('external', 'bn_9f03');
    const slowA = await readPending('baseline-predictions.json', 'reading slow file A');
    const bad2 = await pickFile(INVALID_JSON, 'broken-predictions.json');
    expect([bad2.className.includes('bad'), q('.f-name')?.textContent?.includes('broken-predictions.json')]).toEqual([true, true]);
    slowA.resolve(valid2); await settle(); expect([/^Record 1: box 1/.test(q('.f-state.bad')?.textContent ?? ''), q('.f-state.ok'), nameInput().value]).toEqual([true, null, '']);

    const slowC = await readPending('old-predictions.json', 'reading slow file C');
    const slowD = await readPending('candidate-predictions.json', 'reading slow file D', false);
    slowC.reject(new Error('read aborted')); await settle(); expect([Boolean(q('.f-state.busy')), q('.f-state.bad'), why(submitBtn())]).toEqual([true, null, 'Reading the file']);
    slowD.resolve(valid2); expect((await until(() => q('.f-state.ok'), 'file D validated')).className).toContain('ok'); expect(nameInput().value).toBe('candidate');

    const stale = await readPending('stale-predictions.json', 'reading stale file');
    isOpen.set(false); flushSync(); isOpen.set(true); flushSync(); expect(q('.f-state.busy')).toBeNull();
    stale.resolve(valid2); await settle(); expect([q('.f-state.ok'), nameInput().value]).toEqual([null, '']);
  });

  class RecordedWorker extends EventTarget {
    readonly posted: ExternalWorkerRequest[] = [];
    readonly handler = createExternalWorkerHandler();
    terminated = false;
    autoAnswer = false;
    deliver(data: ExternalWorkerResponse) { this.dispatchEvent(new MessageEvent('message', { data })); }
    async runAndDeliver() {
      const req = this.posted.at(-1);
      if (req) await dispatchExternalWorkerMessage({ postMessage: (res) => this.deliver(res) }, this.handler, req);
    }
    postMessage(req: ExternalWorkerRequest) { this.posted.push(req); if (this.autoAnswer) void this.runAndDeliver(); }
    terminate() { this.terminated = true; }
  }
  function installStubWorker() {
    const spawned: RecordedWorker[] = [];
    vi.stubGlobal('Worker', class extends RecordedWorker {
      constructor() { super(); spawned.push(this); }
    });
    return spawned;
  }
  const mountExt = (interceptBenchImages?: (id: string) => Promise<BenchImagePage>) => mountAddEntry(env, { kind: 'external', benchId: 'bn_9f03', interceptBenchImages, settleAfter: false });
  async function validateWithWorker(spawned: RecordedWorker[], json: string, name: string) {
    const prev = spawned.length; selectFile(jsonFile(json, name));
    const worker = await until(() => spawned[prev], 'worker spawned'); await worker.runAndDeliver(); await until(() => q('.f-state.ok'), 'validated state');
    return worker;
  }

  it('offloads external JSON parsing to Worker, coordinates benchImages, and guards in-flight upload navigation', async () => {
    let spawned = installStubWorker();
    const { validJson, onstarted } = await mountExt();
    selectFile(jsonFile(validJson, 'worker-model-predictions.json'));
    const worker = await until(() => spawned[0], 'first worker spawned');
    expect([worker.terminated, Boolean(q('.f-state.busy'))]).toEqual([false, true]);
    await worker.runAndDeliver(); await until(() => q('.f-state.ok'), 'validation summary shown');
    expect([nameInput().value, worker.terminated]).toEqual(['worker-model', false]);
    worker.autoAnswer = true; submitForm(); await until(() => onstarted.mock.calls.length > 0, 'entry submitted');
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'worker-model' })); expect(worker.terminated).toBe(true);

    spawned.length = 0; const { isOpen } = await mountExt();
    selectFile(jsonFile(validJson, 'first-predictions.json')); const w1 = await until(() => spawned[0], 'worker #1');
    selectFile(jsonFile(JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 99, x1: 0, y1: 0, x2: 4, y2: 4 }] }] }), 'second-predictions.json'));
    const w2 = await until(() => spawned[1], 'worker #2'); expect([w1.terminated, w2.terminated]).toEqual([true, false]);
    w1.deliver({ type: 'parsed', id: 1, ok: true, summary: { images: 2, conditions: [], missing: [], boxes: 1, scores: true }, totalRecords: 2, partsCount: 0 });
    flushSync(); expect([q('.f-state.ok'), Boolean(q('.f-state.busy'))]).toEqual([null, true]);
    isOpen.set(false); flushSync(); expect(w2.terminated).toBe(true);

    spawned.length = 0; await mountExt(); const w3 = await validateWithWorker(spawned, validJson, 'unmount.json');
    expect(w3.terminated).toBe(false); env.unmount(); expect(w3.terminated).toBe(true);

    env.resetSubcase(); spawned = installStubWorker();
    const gate = deferred<BenchImagePage>(), { imagesPage } = await mountExt(() => gate.promise);
    selectFile(jsonFile(JSON.stringify([{ image: 'unknown-img-id', boxes: [] }]), 'early.json'));
    await until(() => q('.f-state.busy'), 'reading state'); expect(spawned).toHaveLength(0);
    gate.resolve(imagesPage); const wImg = await until(() => spawned[0], 'worker after benchImages');
    expect(wImg.posted[0]?.type === 'parse' && wImg.posted[0].ctx.imageIds).toEqual(imagesPage.images.map((i) => i.id));
    await wImg.runAndDeliver(); expect((await until(() => q('.f-state.bad'), 'unknown image rejected')).textContent).toMatch(/has no image "unknown-img-id"/);

    env.resetSubcase(); spawned = installStubWorker();
    const { validJson: vPartial } = await mountExt(() => Promise.reject(new Error('offline')));
    selectFile(jsonFile(vPartial, 'partial.json')); const wPartial = await until(() => spawned[0], 'worker with null imageIds');
    expect(wPartial.posted[0]?.type === 'parse' && wPartial.posted[0].ctx.imageIds).toBeNull();
    await wPartial.runAndDeliver(); await until(() => q('.f-state.ok'), 'partial validation succeeded');

    env.resetSubcase(); spawned = installStubWorker();
    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d1 = await mountExt(), wg1 = await validateWithWorker(spawned, d1.validJson, 'guarded.json');
    submitForm(); router.go('/benchmarks/bn_9f03/entries/be_1'); flushSync();
    expect([router.route.path, d1.isOpen.get(), dlg()?.textContent?.includes('Stop sending?')]).toEqual(['/benchmarks/bn_9f03', true, true]);
    clickBtn('Stop and discard', dlg()); await until(() => !d1.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_1', 'held navigation proceeded');
    expect(wg1.terminated).toBe(true);

    router.go('/benchmarks/bn_9f03?add=external', { replace: true });
    const d2 = await mountExt(), wg2 = await validateWithWorker(spawned, d2.validJson, 'inflight-start.json');
    const realStart = hub.api.startBenchEntry.bind(hub.api), startGate = deferred(), delSpy = vi.spyOn(hub.api, 'deleteBenchEntry');
    let startCalled = false; vi.spyOn(hub.api, 'startBenchEntry').mockImplementationOnce(async (id, req) => ((startCalled = true), await startGate.promise, realStart(id, req)));
    wg2.autoAnswer = true; submitForm(); await until(() => startCalled, 'startBenchEntry in flight');
    router.go('/benchmarks/bn_9f03/entries/be_2'); flushSync(); expect([router.route.path, dlg()?.textContent?.includes('Stop sending?')]).toEqual(['/benchmarks/bn_9f03', true]);
    clickBtn('Stop and discard', dlg()); startGate.resolve();
    await until(() => !d2.isOpen.get() && router.route.path === '/benchmarks/bn_9f03/entries/be_2', 'deleted entry and resumed navigation');
    expect([delSpy.mock.calls.length, d2.onstarted.mock.calls.length]).toEqual([1, 0]);

    router.go('/benchmarks/bn_9f03?tab=conditions&add=external', { replace: true });
    const d3 = await mountExt(); d3.onstarted.mockImplementation(() => router.go('/benchmarks/bn_9f03', { replace: true }));
    const wg3 = await validateWithWorker(spawned, d3.validJson, 'conditions-tab.json'); wg3.autoAnswer = true; submitForm();
    await until(() => !d3.isOpen.get() && d3.onstarted.mock.calls.length === 1, 'upload completed'); flushSync();
    expect([router.route.path, router.route.query.get('tab'), dlg()]).toEqual(['/benchmarks/bn_9f03', null, null]);
  });

  const dlgBtn = (name: string | RegExp) => button(name, q('dialog', env.target) ?? env.target);
  const startBtn = () => dlgBtn(/^Start/)!;
  async function submitNewBench(name: string) {
    const gate = deferred<Bench>(), createSpy = vi.spyOn(hub.api, 'createBench').mockImplementation(() => gate.promise);
    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {}), open = signal(true);
    env.mount(() => <NewBenchDialog bind:open={open} />);
    await waitUntil(() => q('dialog select option', env.target), 'datasets');
    typeInput(q<HTMLInputElement>('dialog input', env.target), name); submitForm(q('dialog', env.target)); expect(createSpy).toHaveBeenCalledTimes(1);
    return { gate, goSpy, open };
  }
  function assertBusyCancelBlocked() {
    expect(dlgBtn('Cancel')!.disabled).toBe(true);
    const ev = new Event('cancel', { cancelable: true }); q('dialog', env.target).dispatchEvent(ev); expect(ev.defaultPrevented).toBe(true);
  }

  it('guards NewBenchDialog, EditBenchDialog, and NewLoopDialog against busy dismissal, stale settlements, and Retry focus loss', async () => {
    const a = await submitNewBench('Road signs'); assertBusyCancelBlocked(); env.unmount();
    a.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_new', name: 'Road signs', images: 10 }); await pause(); expect(a.goSpy).not.toHaveBeenCalled();

    env.resetSubcase(); const b = await submitNewBench('Draft one'); b.open.set(false); flushSync(); b.open.set(true); flushSync();
    b.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_old', name: 'Draft one', images: 10 }); await pause(); flushSync(); expect([b.open.get(), b.goSpy.mock.calls.length]).toEqual([true, 0]);

    const bench = (await hub.api.benches())[0]!, editGate = deferred<void>(), editOpen = signal(true), onsave = vi.fn(() => editGate.promise);
    env.mount(() => <EditBenchDialog bind:open={editOpen} bench={bench} onsave={onsave} />);
    typeInput(q<HTMLInputElement>('dialog input', env.target), `${bench.name} v2`); submitForm(q('dialog', env.target)); expect(onsave).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked(); env.unmount(); editGate.reject(new Error('late error')); await pause(); expect(editOpen.get()).toBe(true);

    const f = await findTeacherFixture(true), resultSpy = vi.spyOn(hub.api, 'benchResult'), open = signal(false);
    const mountLoop = (fx = f, op = open, onstarted = vi.fn()) => env.mount(() => <NewLoopDialog bind:open={op} bench={fx.bench} models={fx.models} datasets={fx.datasets} jobs={fx.jobs} entries={fx.entries} teacher={fx.teacher} onstarted={onstarted} />);
    mountLoop(); await pause(20); expect(resultSpy).not.toHaveBeenCalled();
    open.set(true); flushSync(); await vi.waitFor(() => expect(resultSpy).toHaveBeenCalledTimes(1));

    const resGate = deferred<BenchResult>(), startGate = deferred<BenchLoop>(), onstarted = vi.fn();
    vi.spyOn(hub.api, 'benchResult').mockImplementation(() => resGate.promise);
    const startSpy = vi.spyOn(hub.api, 'startBenchLoop').mockImplementation(() => startGate.promise);
    open.set(true); mountLoop(f, open, onstarted); expect([startBtn().disabled, q('dialog [data-gate-why]')?.textContent?.includes('Reading')]).toEqual([true, true]);
    resGate.resolve({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: null } });
    const confInput = await waitUntil(() => q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), 'conf input');
    expect(startBtn().disabled).toBe(true); typeInput(confInput, '0.35'); expect(startBtn().disabled).toBe(false);
    submitForm(q('dialog', env.target)); expect(startSpy).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked(); env.unmount(); startGate.resolve({} as BenchLoop); await pause(); expect(onstarted).not.toHaveBeenCalled();

    env.resetSubcase(); const f2 = await findTeacherFixture(true), open2 = signal(true);
    const resSpy = vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ ...f2.realRes, self_labeling: { ...f2.realRes.self_labeling, threshold: 0.4 } });
    mountLoop(f2, open2); await waitUntil(() => dlgBtn('Retry'), 'Retry button');
    expect([q('dialog')?.textContent?.includes('reading its entry…'), startBtn().disabled, q('dialog [data-gate-why]')?.textContent?.includes('Could not read')]).toEqual([false, true, true]);
    const sw = q<HTMLInputElement>('dialog .conf input[type="checkbox"]');
    click(sw); typeInput(q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), '0.35'); expect(startBtn().disabled).toBe(false);
    click(sw); expect(startBtn().disabled).toBe(true);
    click(dlgBtn('Retry')!); await waitUntil(() => !startBtn().disabled, 'Start enabled after retry'); expect(resSpy).toHaveBeenCalledTimes(2);

    const retryGate = deferred<BenchResult>();
    vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockImplementationOnce(() => retryGate.promise);
    mountLoop(f2, open2); const retry = await waitUntil(() => dlgBtn('Retry'), 'Retry'); retry.focus(); click(retry);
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
      const found = (t.kind === 'entry' ? await hub.api.benchEntries(b.id) : await hub.api.benchLoops(b.id)).find((x) => x.status === 'done' || x.status === 'stopped' || x.status === 'failed');
      if (found) { path = `/benchmarks/${b.id}/${t.kind === 'entry' ? 'entries' : 'loops'}/${found.id}`; break; }
    }
    if (!path) throw new Error(`no terminated ${t.kind} found`);
    env.route(t.comp, path);
    click(await waitUntil(() => q<HTMLButtonElement>('button[aria-haspopup="menu"]', env.target), 'overflow menu'));
    click(await waitUntil(() => qa<HTMLButtonElement>('[role="menuitem"]', env.target).find((b) => b.textContent?.includes(t.label)), t.label));
    return { path, confirmBtn: await waitUntil(() => button(t.label, document.querySelector('dialog[open]') ?? undefined), `confirm ${t.label}`) };
  }
  it.each(TARGETS)('ignores stale $method after hub.epoch change and refuses it during lazy navigation', async (t) => {
    const gate = deferred<void>(), delSpy = vi.spyOn(hub.api, t.method).mockImplementation(() => gate.promise);
    const { confirmBtn } = await openDeleteDialog(t); click(confirmBtn); expect(delSpy).toHaveBeenCalledTimes(1);
    hub.epoch++; flushSync(); expect(document.querySelector('dialog[open]')).toBeNull();
    gate.resolve(); await pause(); flushSync(); expect([toast.items, document.querySelector('dialog[open]')]).toEqual([[], null]);

    env.resetSubcase(); const delSpy2 = vi.spyOn(hub.api, t.method).mockResolvedValue(undefined);
    const { path, confirmBtn: confirmBtn2 } = await openDeleteDialog(t);
    env.onCleanup(router.holdWhile((to) => to.name === 'runs'));
    router.go('/runs'); expect([router.location.path, router.route.path]).toEqual(['/runs', path]);
    confirmBtn2.click(); await pause(); flushSync(); expect([delSpy2.mock.calls.length, router.location.path]).toEqual([0, '/runs']);
  });
});
