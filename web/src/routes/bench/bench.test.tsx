// @vitest-environment happy-dom
// Benchmark screens against MockApi: New benchmark, generated-scene sources, benchmark page, plan editing/locking, preview stability, Compare selection, and list states.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type BenchEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { RESYNC_MS } from '$lib/api/liveBench';
import { MockApi } from '$lib/api/mock';
import { renderImage } from '$lib/api/mock/render';
import type { BenchDesign } from '$lib/api/types';
import { BENCH_FEATURE, BENCH_GENERATED_FEATURE, isGeneratedBenchSource, resolveGeneratedShapes } from '$lib/bench/rules';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import BenchmarkPage from '../Benchmark';
import Benchmarks from '../Benchmarks';
import { useAddQuery } from './dialogForm';
import NewBenchDialog from './NewBenchDialog';
import {
  button, click, clickBtn, clickMenuItem, clickRadio, deferred, dlg, goRoute, holdNextUpdateBench, pickOption, pressKey,
  q, qa, radio, remoteUpdateWeight, settle, stubRouterGo, submitBtn, submitForm, text, typeInput, until, useBenchDom, why,
} from './testHelpers';
import { FROZEN } from './words';

const env = useBenchDom();

describe('New benchmark & generated-scene source', () => {
  const genRadio = () => radio('Generated scenes', q('[role="radiogroup"][aria-label="Images from"]'))!;

  async function pickLabelJobSource(jobId: string) {
    env.open(NewBenchDialog, { open: true });
    await settle();
    clickRadio('A labeling job');
    await settle();
    const sel = await until(() => q<HTMLSelectElement>('dialog[open] select:not([id$="-ds"])'), 'the job picker');
    pickOption(sel, jobId);
    return sel;
  }

  it('validates controls, gates Create, warns on training splits & unreviewed labels, pages safely, and creates with default plan', async () => {
    env.open(NewBenchDialog, { open: true });
    await settle();
    expect(undescribedFields(document)).toEqual([]);
    expect([submitBtn().disabled, Boolean(why(submitBtn()))]).toEqual([true, true]);
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Pond fish');
    expect(submitBtn().disabled).toBe(false);

    const splits = qa<HTMLElement>('[role="radiogroup"][aria-label="Split"] [role="radio"]');
    expect([splits[0]!.getAttribute('aria-checked'), q('.note.warn')]).toEqual(['true', null]);
    click(splits.at(-1)!);
    expect(q('.note.warn')).not.toBeNull();

    typeInput(q<HTMLInputElement>('input[id$="-max"]'), '-5');
    expect(q('[role="alert"]')?.textContent).toMatch(/5,000/);
    expect(text()).not.toMatch(/It takes all/);
    expect(why(submitBtn())).toBeTruthy();
    submitForm();
    expect(q('[role="alert"]')?.textContent).toMatch(/5,000/);

    env.resetSubcase();
    const [job] = (await hub.api.labelJobs()).filter((j) => j.counts.labeled > 0);
    const labeled = (await hub.api.labelImages(job!.id, { status: 'labeled', limit: 1000 })).images.map((im, i) => ({ ...im, reviewed: i > 0 }));
    hub.api.labelImages = async () => ({ total: labeled.length, images: labeled });
    await pickLabelJobSource(job!.id);
    await settle();
    const note = await until(() => q('.note.warn[data-unreviewed]'), 'the unreviewed note');
    expect(note.textContent).toContain(`1 of its ${labeled.length} labeled images has not been reviewed`);
    expect(text()).not.toContain('as reviewed');

    labeled.forEach((im) => (im.reviewed = true));
    clickRadio('A dataset split');
    await settle();
    clickRadio('A labeling job');
    await settle();
    expect(q('.note.warn')).toBeNull();
    expect(text()).toContain('a model trained on a dataset made from this job has seen them');

    env.resetSubcase();
    const jobs = (await hub.api.labelJobs()).filter((j) => j.counts.labeled > 0);
    const [a, b] = [jobs[0]!, { ...jobs[0]!, id: 'lb_other', name: 'other job' }];
    hub.api.labelJobs = async () => [a, b];
    const img = (await hub.api.labelImages(a.id, { status: 'labeled', limit: 1 })).images[0]!;
    const mkPage = (total: number, count: number, reviewed: boolean) => ({ total, images: Array.from({ length: count }, (_, i) => ({ ...img, id: `${i}`, reviewed })) });
    let aReads = 0;
    const gateB = deferred<ReturnType<typeof mkPage>>();
    hub.api.labelImages = async (id, query) => {
      if (id === b.id) return gateB.promise;
      aReads++;
      if (!query?.offset) return mkPage(1001, 1000, true);
      return aReads === 2 ? mkPage(1000, 0, true) : mkPage(1001, 1, false);
    };
    const sel = await pickLabelJobSource(a.id);
    expect((await until(() => q('.note.warn[data-unreviewed]'), 'the unreviewed note')).textContent).toMatch(/^1 of its 1,001 labeled images/);
    expect(aReads).toBe(4);
    pickOption(sel, b.id);
    await settle();
    expect(q('.note.warn')).toBeNull();
    gateB.resolve(mkPage(3, 3, true));
    await settle();
    expect(q('.note.warn')).toBeNull();

    env.resetSubcase();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(NewBenchDialog, { open: true });
    await settle();
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Fasteners again');
    submitForm();
    await settle();
    expect(go).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));
    const made = (await hub.api.benches())[0]!;
    expect(made.name).toBe('Fasteners again');
    expect(made.plan.conditions).toHaveLength((await hub.api.benchCatalog()).default_plan.conditions.length);
  });

  it('creates generated-scene benchmarks, enforces capability/8-class/API parity, filters the list, and renders ring/heart shapes', async () => {
    hub.features = [BENCH_FEATURE];
    env.open(NewBenchDialog, { open: true });
    await settle();
    expect(genRadio().disabled).toBe(true);
    hub.features = [BENCH_FEATURE, BENCH_GENERATED_FEATURE];
    flushSync();
    expect(genRadio().disabled).toBe(false);

    const createSpy = vi.spyOn(hub.api, 'createBench');
    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(genRadio());
    expect(undescribedFields(document)).toEqual([]);
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Synthetic shapes stress');
    typeInput(q<HTMLInputElement>('input[id$="-gimg"]'), '32');
    typeInput(q<HTMLInputElement>('input[id$="-gseed"]'), '42');
    clickRadio(/^480$/, q('[role="radiogroup"][aria-label="Image size"]'));
    click(q<HTMLInputElement>('label.aspect-toggle input[type="checkbox"]'));
    submitForm();
    await settle();

    expect(createSpy).toHaveBeenCalledTimes(1);
    const body = createSpy.mock.calls[0]![0];
    expect(body).toEqual({
      name: 'Synthetic shapes stress',
      description: '',
      source: { kind: 'generated', images: 32, classes: ['circle', 'square', 'triangle'], imgsz: 480, seed: 42, vary_aspect: true },
    });
    expect('max_images' in body).toBe(false);
    expect(goSpy).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));

    const created = (await hub.api.benches()).find((b) => b.name === 'Synthetic shapes stress')!;
    expect(isGeneratedBenchSource(created.source)).toBe(true);
    expect(created).toMatchObject({ source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'generated (32×480px, varied aspect, seed 42)', images: 32 });

    createSpy.mockClear();
    env.open(NewBenchDialog, { open: true });
    await settle();
    click(genRadio());
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Too many classes');
    const clsInput = q<HTMLInputElement>('input[id$="-gcls"]');
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, extra');
    expect(q('[role="alert"]')?.textContent).toContain('extra');
    expect(q('.chips')?.classList.contains('invalid')).toBe(true);
    submitForm();
    await settle();
    expect(createSpy).not.toHaveBeenCalled();

    pressKey(clsInput, 'Enter');
    expect(text()).toContain('extra left out');
    expect([q('[role="alert"]')?.textContent?.trim(), q('.chips')?.classList.contains('invalid'), submitBtn().disabled]).toEqual(['', false, false]);
    submitForm();
    await settle();
    expect(createSpy).toHaveBeenCalledTimes(1);
    const sent = createSpy.mock.calls[0]![0];
    expect(sent.source.kind === 'generated' ? sent.source.classes : []).toHaveLength(8);

    env.resetSubcase();
    const smoke = await hub.api.createBench({ name: 'Gen Smoke Bench', source: { kind: 'generated', images: 12, classes: ['circle', 'star'], imgsz: 320, seed: 7, vary_aspect: false } });
    await env.page(BenchmarkPage, `/benchmarks/${smoke.id}`, 20);
    expect(text()).toContain('Generated');
    expect(text()).toContain('generated (12×320px, seed 7)');
    expect(text()).toContain('generated scenes');
    expect(text()).not.toContain('deleted since');

    await env.page(Benchmarks, '/benchmarks', 20);
    const totalFixed = qa<HTMLTableCellElement>('table.benches thead th').map((th) => Number.parseInt(th.style.width, 10)).filter(Number.isFinite).reduce((a, b) => a + b, 0);
    expect(totalFixed).toBeLessThanOrEqual(780);
    const srcRow = q('table.benches tbody tr[data-row] td.src .src-row');
    expect(srcRow?.getAttribute('title')).toContain('generated scenes');
    expect(q('.src-name.truncate', srcRow)).not.toBeNull();
    clickRadio('Generated');
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((a) => a.textContent?.trim())).toEqual(['Gen Smoke Bench']);

    const custom = await hub.api.createBench({ name: 'Custom case bench', source: { kind: 'generated', images: 4, classes: ['Bolt', 'bolt'], imgsz: 64, seed: 1 } });
    expect(custom.classes).toEqual(['Bolt', 'bolt']);
    await expect(hub.api.createBench({ name: 'Shape collision', source: { kind: 'generated', images: 4, classes: ['Circle', 'circle'], imgsz: 64, seed: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(hub.api.createBench({ name: 'Unknown field', source: { kind: 'generated', images: 4, extra_field: true } as never })).rejects.toMatchObject({ status: 422, code: 'invalid_body' });

    expect(resolveGeneratedShapes(['ring', 'heart'])).toEqual(['ring', 'heart']);
    expect(resolveGeneratedShapes(['Circle', 'Bolt', 'bolt'])).toEqual(['circle', 'square', 'triangle']);
    const calls = { ellipse: [] as unknown[][], bezierCurveTo: [] as unknown[][], fill: [] as unknown[][] };
    const noop = vi.fn();
    const grad = () => ({ addColorStop: noop });
    const ctxStub = new Proxy(
      { createLinearGradient: grad, createRadialGradient: grad, ellipse: (...a: unknown[]) => calls.ellipse.push(a), bezierCurveTo: (...a: unknown[]) => calls.bezierCurveTo.push(a), fill: (...a: unknown[]) => calls.fill.push(a) } as Record<string, unknown>,
      { get: (t, k: string) => t[k] ?? noop },
    ) as unknown as CanvasRenderingContext2D;
    vi.stubGlobal('OffscreenCanvas', undefined);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctxStub);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(new Blob(['ok'], { type: 'image/jpeg' })));
    await renderImage(
      {
        id: 'gen_ring_heart', name: 'gen', path: 'generated', format: 'yolo', classes: ['ring', 'heart'], classWeights: [1, 1], classShape: ['round', 'square'],
        renderShapes: resolveGeneratedShapes(['ring', 'heart']), splits: { train: 0, val: 1, test: 0 }, width: 128, height: 128, meanBoxes: 2, emptyRate: 0, sizeRange: [0.2, 0.3], brokenLabels: 0, createdAgoS: 0, style: 'shapes', seed: 1,
      },
      { id: '1', file: '000000.jpg', split: 'val', width: 128, height: 128, boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }, { class: 1, x1: 60, y1: 60, x2: 100, y2: 100 }] },
      0,
    );
    expect(calls.ellipse.length).toBeGreaterThanOrEqual(2);
    expect(calls.fill.some((c) => c[0] === 'evenodd')).toBe(true);
    expect(calls.bezierCurveTo.length).toBeGreaterThanOrEqual(2);
  });
});

describe('the benchmark page & plan editing', () => {
  const page = (path: string, rounds = 20) => env.page(BenchmarkPage, path, rounds);
  const openPlan = () => page('/benchmarks/bn_9f03?tab=conditions', 12);
  const weight = (name = 'Haze') => q<HTMLInputElement>(`input[aria-label="Weight of ${name}"]`);
  const planBtn = (label: string, root: ParentNode = q('.plan')) => button(label, root);

  function expectLeaveBlocked(condName: string) {
    router.go('/runs');
    flushSync();
    expect(dlg()).not.toBeNull();
    expect(dlg().textContent).toMatch(new RegExp(`${condName}: the weight is empty`));
    expect(planBtn('Save plan', dlg())!.disabled).toBe(true);
  }

  it('keeps "made … ago" current, shows frozen vs editable plans, and enforces empty-weight leave guards', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'Date'] });
    const made = (await hub.api.benches()).find((b) => b.id === 'bn_3c90')!.created;
    vi.setSystemTime(Date.parse(made) + 10_000);
    await page('/benchmarks/bn_3c90');
    expect(text()).toContain('made just now');
    vi.setSystemTime(Date.parse(made) + 5 * 60_000);
    vi.advanceTimersByTime(30_000);
    flushSync();
    expect(text()).toContain('made 6m ago');

    env.resetSubcase();
    await page('/benchmarks/bn_7a41?tab=conditions');
    expect(text()).toContain(FROZEN);
    const tab = document.getElementById('bn-tab-panel')!;
    expect([qa('input[role="switch"]', tab).length, qa('button.sev', tab).length, button(/^Design with an agent/)]).toEqual([0, 0, undefined]);
    expect(qa('.sev.static.has', tab).length).toBeGreaterThan(0);

    await openPlan();
    click(qa<HTMLButtonElement>('button.sev').find((b) => b.getAttribute('aria-pressed') === 'false')!);
    const add = button(/Add entry/, q('header'))!;
    expect([add.disabled, Boolean(why(add))]).toEqual([true, true]);
    const go = vi.spyOn(history, 'pushState');
    router.go('/benchmarks');
    flushSync();
    expect(dlg()).not.toBeNull();
    expect(go).not.toHaveBeenCalled();

    clickBtn('Discard changes', dlg());
    await settle();
    await openPlan();
    expect(weight().value).toBe('1');
    typeInput(weight(), '3');
    expect(text()).toMatch(/Unsaved changes/);
    clickBtn('Discard');
    expect(text()).not.toMatch(/Unsaved changes/);
    expect(weight().value).toBe('1');

    env.resetSubcase();
    await openPlan();
    const other = () => qa<HTMLInputElement>('input[aria-label^="Weight of "]').find((w) => w.getAttribute('aria-label') !== 'Weight of Haze')!;
    typeInput(weight(), '3');
    expect(button('Save plan')!.disabled).toBe(false);
    typeInput(weight(), '');
    expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual(['true', true]);
    expect(text()).toMatch(/Haze: the weight is empty/);

    typeInput(other(), '2');
    expect([weight().value, weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual(['', 'true', true]);
    router.go('/benchmarks/bn_9f03', { replace: true });
    await settle();
    router.go('/benchmarks/bn_9f03?tab=conditions', { replace: true });
    await settle();
    expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['', 'true']);

    const put = vi.spyOn(hub.api, 'updateBench');
    router.go('/benchmarks');
    flushSync();
    expect(dlg().textContent).toMatch(/Haze: the weight is empty/);
    const save = button('Save plan', dlg())!;
    expect(save.disabled).toBe(true);
    click(save);
    await settle();
    expect(put).not.toHaveBeenCalled();

    clickBtn('Discard changes', dlg());
    await settle();
    await openPlan();
    typeInput(weight(), '3');
    typeInput(weight(), '');
    typeInput(weight(), '2');
    expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual([null, false]);
    clickBtn('Discard');
    expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['1', null]);
  });

  it('detects remote plan conflicts and preserves concurrent edits while saving', async () => {
    await openPlan();
    typeInput(weight(), '3');
    expect(text()).not.toMatch(/Changed elsewhere/);
    await remoteUpdateWeight('bn_9f03', (c) => c !== 'haze', 4);
    await settle();
    expect(text()).toMatch(/Changed elsewhere while you edited/);
    expect(weight().value).toBe('3');
    clickBtn('Discard');
    expect(text()).not.toMatch(/Changed elsewhere/);
    expect(weight().value).toBe('1');

    typeInput(weight(), '3');
    router.go('/benchmarks/bn_9f03', { replace: true });
    await settle();
    await remoteUpdateWeight('bn_9f03', (c) => c !== 'haze', 5);
    await settle();
    router.go('/benchmarks');
    flushSync();
    expect(dlg().textContent).toMatch(/also saved from another tab or window while you edited/);

    env.resetSubcase();
    await openPlan();
    typeInput(weight(), '3');
    const { release, real } = holdNextUpdateBench(true);
    const success = vi.spyOn(toast, 'success');
    clickBtn('Save plan');
    await settle();
    const b = await hub.api.bench('bn_9f03');
    await real('bn_9f03', { plan: { ...b.plan, conditions: b.plan.conditions.map((c) => (c.condition !== 'haze' ? { ...c, weight: 4 } : { ...c, weight: 1 })) } });
    await settle();
    release();
    await settle();
    expect(text()).toMatch(/Changed elsewhere while you edited/);
    expect(weight().value).toBe('3');
    expect(success).not.toHaveBeenCalled();

    env.resetSubcase();
    await openPlan();
    const hold1 = holdNextUpdateBench();
    const [s1, i1] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info')];
    typeInput(weight('Low light'), '2');
    click(planBtn('Save plan')!);
    expect(planBtn('Discard')!.disabled).toBe(true);
    typeInput(weight('Overexposure'), '3');
    hold1.release();
    await settle();
    expect([weight('Low light').value, weight('Overexposure').value, Boolean(planBtn('Save plan')), planBtn('Discard')!.disabled]).toEqual(['2', '3', true, false]);
    expect(text()).toContain('Unsaved changes');
    expect(text()).not.toContain('Changed elsewhere');
    expect(s1).not.toHaveBeenCalled();
    expect(i1).toHaveBeenCalledWith('Earlier plan saved', expect.stringMatching(/still unsaved/));

    click(planBtn('Save plan')!);
    await settle();
    expect([s1.mock.calls.length > 0, planBtn('Save plan')]).toEqual([true, undefined]);
    const saved = await hub.api.bench('bn_9f03');
    expect([saved.plan.conditions.find((x) => x.condition === 'low_light')?.weight, saved.plan.conditions.find((x) => x.condition === 'overexposure')?.weight]).toEqual([2, 3]);
  });

  it('handles mid-save empty weights, f32 rounding, agent proposals, and preview stability', async () => {
    await openPlan();
    const hold2 = holdNextUpdateBench();
    typeInput(weight('Low light'), '4');
    click(planBtn('Save plan')!);
    typeInput(weight('Overexposure'), '');
    hold2.release();
    await settle();
    expect([weight('Overexposure').value, weight('Overexposure').getAttribute('aria-invalid')]).toEqual(['', 'true']);
    expectLeaveBlocked('Overexposure');
    clickBtn('Discard changes', dlg());
    await settle();

    await openPlan();
    typeInput(weight('Low light'), '5');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4);
    await settle();
    expect(text()).toContain('Changed elsewhere while you edited');
    const hold3 = holdNextUpdateBench();
    click(planBtn('Save plan')!);
    typeInput(weight('Overexposure'), '6');
    hold3.release();
    await settle();
    expect(weight('Overexposure').value).toBe('6');
    expect(text()).toContain('Unsaved changes');
    expect(text()).not.toContain('Changed elsewhere');

    env.resetSubcase();
    await openPlan();
    typeInput(weight(), '2.00000001');
    const realPut = hub.api.updateBench.bind(hub.api);
    vi.spyOn(hub.api, 'updateBench').mockImplementation((id, req) =>
      realPut(id, req.plan ? { ...req, plan: { ...req.plan, conditions: req.plan.conditions.map((c) => ({ ...c, weight: Math.fround(c.weight) })) } } : req),
    );
    const [okToast, infoToast, go] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info'), vi.spyOn(history, 'pushState')];
    router.go('/benchmarks');
    flushSync();
    expect(dlg().textContent).not.toMatch(/another tab/);
    clickBtn('Save plan', dlg());
    await settle();
    expect([infoToast.mock.calls.length, okToast.mock.calls.length > 0, go.mock.calls.length > 0]).toEqual([0, true, true]);
    expect((await hub.api.bench('bn_9f03')).plan.conditions.find((c) => c.condition === 'haze')!.weight).toBe(2);

    env.resetSubcase();
    await openPlan();
    typeInput(weight(), '');
    expect(weight().getAttribute('aria-invalid')).toBe('true');
    const b2 = await hub.api.bench('bn_9f03');
    const plan = { ...b2.plan, conditions: b2.plan.conditions.map((c) => ({ ...c, weight: c.condition === 'haze' ? 2 : c.weight })), rationale: 'Haze matters.', designed_by: { agent: 'claude' as const, model: null } };
    vi.spyOn(hub.api, 'designBench').mockResolvedValue({ plan, usage: {} } as BenchDesign);
    clickBtn(/^Design with an agent/);
    await settle();
    click(await until(() => qa<HTMLButtonElement>('dialog[open] button').find((x) => /^Ask /.test(x.textContent?.trim() ?? '') && !x.disabled), 'Ask'));
    await settle();
    click(await until(() => button('Use this plan', dlg()), 'Use this plan'));
    await settle();
    expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['2', null]);
    expect(text()).not.toMatch(/Haze: the weight is empty/);

    const url = vi.spyOn(hub.api, 'benchImageUrl').mockImplementation(async (_b, im, o) => `blob:${im}/${o?.condition ?? ''}`);
    await openPlan();
    click(q<HTMLButtonElement>('button[aria-label="Next image"]'));
    await settle();
    expect(q('.stage .side.changed')).not.toBeNull();
    const list = vi.spyOn(hub.api, 'benchImages');
    url.mockClear();
    await hub.api.updateBench('bn_9f03', { name: 'Renamed elsewhere' });
    flushSync();
    expect(q('.stage .side.changed')).not.toBeNull();
    await settle();
    expect([list.mock.calls.length, url.mock.calls.length]).toEqual([0, 0]);
    expect(q('.pv .file')?.textContent).toBe((await hub.api.benchImages('bn_9f03', { offset: 1, limit: 1 })).images[0]!.file);
  });

  it('guards empty-only edits, syncs ?add= & Back, gates Add entry on unreadable weights or SSE resync outage', async () => {
    await openPlan();
    typeInput(weight('Low light'), '');
    expect([weight('Low light').getAttribute('aria-invalid'), Boolean(planBtn('Discard')), planBtn('Save plan'), Boolean(planBtn('Design with an agent'))]).toEqual(['true', true, undefined, true]);
    click(planBtn('Discard')!);
    expect([weight('Low light').value, weight('Low light').getAttribute('aria-invalid'), planBtn('Discard')]).toEqual(['1', null, undefined]);

    typeInput(weight('Low light'), '');
    expectLeaveBlocked('Low light');
    expect(router.route.path).toBe('/benchmarks/bn_9f03');
    clickBtn('Discard changes', dlg());
    await settle();
    expect([dlg(), router.route.path]).toEqual([null, '/runs']);

    await openPlan();
    await remoteUpdateWeight('bn_9f03', (c) => c === 'haze', 4);
    await settle();
    expect([weight('Haze').value, planBtn('Save plan')]).toEqual(['4', undefined]);
    expect(text()).not.toContain('Changed elsewhere');

    typeInput(weight('Low light'), '2');
    typeInput(weight('Overexposure'), '');
    await remoteUpdateWeight('bn_9f03', (c) => c === 'low_light', 2);
    await settle();
    expect([weight('Overexposure').value, Boolean(planBtn('Discard')), button('Add entry')!.disabled]).toEqual(['', true, true]);
    expect(text()).not.toContain('Changed elsewhere');

    const startSpy = vi.spyOn(hub.api, 'startBenchEntry');
    click(qa<HTMLButtonElement>('[role="tab"]').find((b) => b.textContent?.includes('Leaderboard'))!);
    await settle();
    const addButtons = qa<HTMLButtonElement>('button').filter((b) => !b.closest('dialog') && b.textContent?.trim() === 'Add entry');
    expect(addButtons).toHaveLength(2);
    for (const b of addButtons) {
      expect(b.disabled).toBe(true);
      click(b);
    }
    expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=model');
    await settle();
    expect(dlg().textContent).toContain('Save or discard the plan');
    expect(submitBtn().disabled).toBe(true);
    submitForm(dlg());
    await settle();
    expect(startSpy).not.toHaveBeenCalled();

    env.resetSubcase();
    await page('/benchmarks/bn_9f03', 12);
    expect(dlg()).toBeNull();
    router.go('/benchmarks/bn_9f03?add=agent', { replace: true });
    await settle();
    expect(radio(/^Agent$/, dlg())?.getAttribute('aria-checked')).toBe('true');
    clickBtn('Cancel', dlg());
    await settle();
    expect([dlg(), router.route.query.get('add')]).toEqual([null, null]);

    router.go('/benchmarks/bn_9f03?add=model', { replace: true });
    await settle();
    expect(dlg()).not.toBeNull();
    router.go('/benchmarks/bn_9f03', { replace: true });
    await settle();
    expect(dlg()).toBeNull();

    goRoute('/benchmarks/bn_9f03?add=external');
    let [allowClose, closeCalls] = [false, 0];
    let state!: ReturnType<typeof useAddQuery>;
    env.mount(() => ((state = useAddQuery(() => router.go('/benchmarks/bn_9f03', { replace: true }), () => (closeCalls++, allowClose))), <div />));
    expect(state.addOpen.get()).toBe(true);
    goRoute('/benchmarks/bn_9f03');
    expect([closeCalls, state.addOpen.get()]).toEqual([1, true]);
    goRoute('/benchmarks/bn_9f03?add=external');
    allowClose = true;
    goRoute('/benchmarks/bn_9f03');
    expect(state.addOpen.get()).toBe(false);

    env.resetSubcase();
    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    await page('/benchmarks/bn_9f03?add=model', 12);
    expect(submitBtn().disabled).toBe(false);

    const realEntries = hub.api.benchEntries.bind(hub.api);
    const entriesSpy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(new ApiError(0, 'network', 'Failed to fetch'));
    sseHandlers.connection?.('reconnecting');
    await new Promise((r) => setTimeout(r, RESYNC_MS + 40));
    await settle(4);
    expect(submitBtn().disabled).toBe(true);
    for (const b of qa<HTMLButtonElement>('button').filter((x) => !x.closest('dialog') && x.textContent?.trim() === 'Add entry')) expect(b.disabled).toBe(true);

    entriesSpy.mockImplementation(realEntries);
    sseHandlers.connection?.('open');
    sseHandlers.reconnect?.();
    await settle(6);
    expect(submitBtn().disabled).toBe(false);
  });

  it('waits for entries before rendering empty state, labels Complete accurately, and orders/caps Compare selection', async () => {
    vi.useFakeTimers();
    hub.api = new MockApi('normal', 140);
    env.route(BenchmarkPage, '/benchmarks/bn_3c90');
    await vi.advanceTimersByTimeAsync(60);
    flushSync();
    expect(text()).not.toMatch(/No entries yet/);
    await vi.advanceTimersByTimeAsync(400);
    flushSync();
    expect(qa('table.board tbody tr[data-id]').length).toBeGreaterThan(0);

    env.resetSubcase();
    await page('/benchmarks/bn_3c90');
    const ran = (status: string) => qa('table.board tbody tr[data-id]').filter((r) => r.textContent!.includes(status)).map((r) => q('td.ran', r).textContent!.trim());
    expect(qa('table.board tbody td.ran').map((td) => td.textContent!.trim())).toContain('Complete');
    expect(ran('Failed')).toHaveLength(1);
    expect(ran('Failed')[0]).not.toContain('Complete');
    expect(ran('Running')[0]).not.toContain('Complete');
    const map = q('table.board tbody .map-v').textContent;
    expect(q('ul.rows .m-map b').textContent).toBe(map);
    expect(q('ul.rows .m-map').textContent).toMatch(/95% interval [\d.]+–[\d.]+/);
    expect(q('table.board th.axes-col .sr-only').textContent).toContain('Accuracy');

    const box = (id: string) => q<HTMLInputElement>(`table.board tbody tr[data-id="${id}"] input[type="checkbox"]`);
    click(box('be_f100'));
    click(box('be_f101'));
    expect(qa('table.board tbody tr[data-id]').map((r) => r.dataset.id).filter((x) => x === 'be_f100' || x === 'be_f101')).toEqual(['be_f101', 'be_f100']);
    const compare = () => qa<HTMLElement>('header a, header button').find((b) => /^Compare/.test(b.textContent?.trim() ?? ''))!;
    expect(compare().getAttribute('href')).toBe('#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100');
    click(q<HTMLButtonElement>('header button[aria-label="Clear selection"]'));

    const boxes = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]');
    expect(boxes).toHaveLength(7);
    expect(q('table.board')?.classList.contains('pickable')).toBe(true);
    expect(compare().getAttribute('aria-disabled') === 'true' || (compare() as HTMLButtonElement).disabled).toBe(true);
    for (const b of boxes.slice(0, 5)) click(b);
    expect(boxes.filter((b) => b.checked)).toHaveLength(4);
    expect(boxes[4]!.disabled).toBe(true);

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const cappedLabel = boxes[4]!.closest<HTMLLabelElement>('label.hit')!;
      cappedLabel.dispatchEvent(new Event('pointerenter'));
      vi.advanceTimersByTime(500);
      expect(document.getElementById('folo-tooltip')?.textContent).toBe('Compare up to 4 entries');
      cappedLabel.dispatchEvent(new Event('pointerleave'));
      vi.advanceTimersByTime(200);
    } finally {
      vi.useRealTimers();
    }

    const first4 = qa('table.board tbody tr[data-id]').slice(0, 4).map((r) => r.dataset.id);
    expect(compare().getAttribute('href')).toBe(`#/benchmarks/bn_3c90/compare?entries=${first4.join(',')}`);
    const clear = q<HTMLButtonElement>('header button[aria-label="Clear selection"]');
    const lbTab = document.getElementById('bn-tab-leaderboard');
    expect(lbTab).not.toBeNull();
    clear.focus();
    click(clear);
    expect([boxes.filter((b) => b.checked).length, boxes[4]!.disabled, q('header button[aria-label="Clear selection"]')]).toEqual([0, false, null]);
    expect(document.activeElement).toBe(lbTab);
  });

  it('redirects away from "Benchmark not found" if a 404 resync clears the benchmark before DELETE resolves', async () => {
    let sseHandlers: BenchEventHandlers = {};
    const realEvents = hub.api.benchEvents.bind(hub.api);
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((id, h) => ((sseHandlers = h), realEvents(id, h)));
    await page('/benchmarks/bn_9f03', 12);

    const delGate = deferred<void>();
    const delSpy = vi.spyOn(hub.api, 'deleteBench').mockImplementation(() => delGate.promise);
    const goSpy = vi.spyOn(router, 'go');

    await clickMenuItem(env.target, 'More benchmark actions', 'Delete benchmark');
    clickBtn('Delete benchmark', dlg());
    expect(delSpy).toHaveBeenCalledWith('bn_9f03');

    vi.spyOn(hub.api, 'bench').mockRejectedValue(new ApiError(404, 'not_found', 'benchmark not found'));
    sseHandlers.reconnect?.();
    await settle(6);
    expect(text()).toContain('Benchmark not found');
    expect(goSpy).not.toHaveBeenCalled();

    delGate.resolve();
    await settle(6);
    expect(goSpy).toHaveBeenCalledWith('/benchmarks', { replace: true });
    expect(router.location.path).toBe('/benchmarks');
    expect(text()).not.toContain('Benchmark not found');
  });
});

describe('the list', () => {
  const formOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New benchmark'));

  it('lists benchmarks, empty state, unsupported server state, and reactive ?new=1 without polling when unsupported (#309)', async () => {
    await env.page(Benchmarks, '/benchmarks', 20);
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((x) => x.textContent?.trim())).toEqual([
      'Sorting tray, night shift', 'Fasteners val', 'Pond fish', 'Shapes val',
    ]);
    env.resetSubcase({ scenario: 'empty' });
    await env.page(Benchmarks, '/benchmarks', 20);
    expect([qa('table.benches tbody tr[data-row]').length, Boolean(q('.empty'))]).toEqual([0, true]);

    env.resetSubcase({ scenario: 'no-bench' });
    await env.page(Benchmarks, '/benchmarks', 20);
    expect([q('table.benches'), Boolean(q('a[href="#/models"]'))]).toEqual([null, true]);

    env.resetSubcase();
    const go = stubRouterGo();
    await env.page(Benchmarks, '/benchmarks', 10);
    expect(formOpen()).toBe(false);
    goRoute('/benchmarks?new=1');
    expect(formOpen()).toBe(true);
    expect(go).toHaveBeenCalledWith('/benchmarks', { replace: true });
    expect(router.route.query.get('new')).toBeNull();
    hub.features = ['queue_control'];
    flushSync();
    expect(formOpen()).toBe(false);

    env.resetSubcase({ scenario: 'no-bench' });
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const benchesSpy = vi.spyOn(hub.api, 'benches');
    hub.features = ['queue_control'];
    env.route(Benchmarks, '/benchmarks');
    await Promise.resolve();
    flushSync();
    expect(text()).toContain('This server has no vision benchmarks');
    expect(benchesSpy).not.toHaveBeenCalled();
    vi.advanceTimersByTime(30_000);
    await Promise.resolve();
    expect(benchesSpy).not.toHaveBeenCalled();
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
    if (!opens) {
      await until(() => text().includes('This server has no vision benchmarks'), 'the explanation');
      expect(formOpen()).toBe(false);
    }
  });
});
