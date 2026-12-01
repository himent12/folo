// @vitest-environment happy-dom
// Benchmark screens against MockApi: New benchmark, Add entry, plan editing/locking, preview stability, Compare selection, and list states.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { BenchDesign, Model } from '$lib/api/types';
import { BENCH_FEATURE } from '$lib/bench/rules';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import BenchmarkPage from '../Benchmark';
import Benchmarks from '../Benchmarks';
import NewBenchDialog from './NewBenchDialog';
import {
  button, click, clickBtn, clickRadio, deferred, dlg, goRoute, holdNextUpdateBench, mountAddEntry, pickOption,
  q, qa, remoteUpdateWeight, selectFile, settle, stubRouterGo, submitBtn, submitForm, text, typeInput, until, useBenchDom, why,
} from './testHelpers';
import { FROZEN } from './words';

const env = useBenchDom();

describe('New benchmark', () => {
  async function pickLabelJobSource(jobId: string) {
    env.open(NewBenchDialog, { open: true });
    await settle();
    clickRadio('A labeling job');
    await settle();
    const sel = await until(() => q<HTMLSelectElement>('dialog[open] select:not([id$="-ds"])'), 'the job picker');
    pickOption(sel, jobId);
    return sel;
  }

  it('describes every control, gates Create until it has a name, warns of a training split and refuses a bad image limit', async () => {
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
  });

  it("says how many of a labeling job's labeled images nobody reviewed before they become the truth (sweep 3)", async () => {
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
  });

  it('shows a job’s unreviewed count only for that job, and reads again when the images move while it pages', async () => {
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
    const note = await until(() => q('.note.warn[data-unreviewed]'), 'the unreviewed note');
    expect(note.textContent).toMatch(/^1 of its 1,001 labeled images/);
    expect(aReads).toBe(4);

    pickOption(sel, b.id);
    await settle();
    expect(q('.note.warn')).toBeNull();
    gateB.resolve(mkPage(3, 3, true));
    await settle();
    expect(q('.note.warn')).toBeNull();
  });

  it('creates it with the default plan and opens its page', async () => {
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
});

describe('Add entry', () => {
  const INVALID_JSON = '{"predictions": [{"image": "1", "boxes": [{"class": 9, "x1": 0, "y1": 0, "x2": 4, "y2": 4}]}]}';
  const dialog = (kind: 'model' | 'agent' | 'external', benchId = 'bn_3c90', onlyModels?: (m: Model) => boolean) => mountAddEntry(env, { kind, benchId, onlyModels });
  const nameInput = () => q<HTMLInputElement>('input[id$="-name"]');

  async function pickFile(body: string, name: string) {
    selectFile(new File([body], name, { type: 'application/json' }));
    return until(() => q('.f-state.ok, .f-state.bad'), 'the file checked');
  }

  async function pickLarge() {
    const b = await hub.api.bench('bn_9f03');
    const images = (await hub.api.benchImages('bn_9f03', { limit: 1000 })).images;
    const passes = [{ c: null as string | null, s: null as number | null }, ...b.plan.conditions.flatMap((c) => c.severities.map((s) => ({ c: c.condition as string | null, s: s as number | null })))];
    const box = { class: 0, score: 0.5, x1: 1, y1: 2, x2: 30, y2: 40 };
    const records = passes.flatMap((p) => images.map((i) => ({ image: i.id, ...(p.c ? { condition: p.c, severity: p.s } : {}), boxes: Array.from({ length: 12 }, () => box) })));
    expect((await pickFile(JSON.stringify(records), 'big.json')).className).toContain('ok');
    return { records, passes: passes.length };
  }

  function deferredFile(name: string) {
    const d = deferred<string>();
    let reading = false;
    const file = new File(['{}'], name, { type: 'application/json' });
    vi.spyOn(file, 'text').mockImplementation(() => ((reading = true), d.promise));
    return { file, ...d, isReading: () => reading };
  }

  it('validates model class coverage, missing-class help, image range, and agent defaults', async () => {
    await dialog('model');
    const sel = q<HTMLSelectElement>('select[id$="-model"]');
    pickOption(sel, 'm_mini_n');
    expect(qa('.chip.miss').map((x) => x.textContent?.replace(/,.*$/, '').trim())).toEqual(['washer', 'screw', 'spring', 'rivet', 'pin', 'bearing']);
    expect(q<HTMLOptionElement>('option[value="m_coco_s"]', sel)?.disabled).toBe(true);

    const imgInput = q<HTMLInputElement>('input[id$="-mimages"]');
    typeInput(imgInput, '99999');
    expect(q('.field.invalid [role="alert"]')?.textContent).toMatch(/A whole number from 1 to/);
    expect(why(submitBtn())).toBe('Fix the fields first');
    typeInput(imgInput, '');
    expect(q('.field.invalid')).toBeNull();

    await dialog('model', 'bn_3c90', (m) => m.id === 'm_coco_s');
    const help = q('.no-model');
    expect(q('.nm-title', help)?.textContent).toMatch(/^No model here knows bolt, nut, washer, screw or \d+ more$/);
    expect(q<HTMLAnchorElement>('a', help)?.getAttribute('href')).toMatch(/^#\/runs\/new\?dataset=|^#\/datasets\/label\//);
    expect([submitBtn().disabled, why(submitBtn())]).toEqual([true, 'No model knows these classes']);
    clickBtn('Use an agent', help);
    expect(q('.no-model')).toBeNull();

    const { onstarted } = await dialog('agent');
    expect(q<HTMLInputElement>('input[id$="-aimages"]').value).toBe('48');
    expect(q('.lead-note')?.textContent).toMatch(/draws boxes with confidences.*calibration is measured/);
    submitForm();
    await settle();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ images: 48, conditions: false, scored: false }));
  });

  it('validates external files, auto-suggests vs preserves manual names, and sends small or large multi-part uploads', async () => {
    const { onstarted, validJson } = await dialog('external', 'bn_9f03');
    const bad = await pickFile(INVALID_JSON, 'det-predictions.json');
    expect(bad.className).toContain('bad');
    expect(bad.textContent).toMatch(/^Record 1: box 1/);
    expect(why(submitBtn())).toBeTruthy();
    expect(onstarted).not.toHaveBeenCalled();

    expect((await pickFile(validJson, 'baseline-predictions.json')).className).toContain('ok');
    expect(nameInput().value).toBe('baseline');
    await pickFile(validJson, 'candidate-predictions.json');
    expect(nameInput().value).toBe('candidate');
    typeInput(nameInput(), 'my-custom-detector');
    await pickFile(validJson, 'other-predictions.json');
    expect(nameInput().value).toBe('my-custom-detector');
    typeInput(nameInput(), '');
    await pickFile(validJson, 'det-predictions.json');
    expect(nameInput().value).toBe('det');
    submitForm();
    await settle();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'det' }));

    const large = await dialog('external', 'bn_9f03');
    const { records, passes } = await pickLarge();
    const parts = vi.spyOn(hub.api, 'sendBenchPredictions');
    submitForm();
    await until(() => large.onstarted.mock.calls.length > 0, 'the entry started');
    expect(parts).toHaveBeenCalledTimes(passes);
    expect(parts.mock.calls.reduce((n, call) => n + call[2].length, 0)).toBe(records.length);
    expect(large.onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'done', name: 'big', conditions: true }));
  });

  it('cleans up failed multi-part uploads and asks before stopping mid-send', async () => {
    const { onstarted } = await dialog('external', 'bn_9f03');
    await pickLarge();
    let n = 0;
    const real = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation(async (...a) => {
      if (++n === 3) throw new ApiError(400, 'invalid_body', 'Record 7: box 1: "class" must be a class index from 0 to 5.');
      return real(...a);
    });
    const stop = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm();
    await until(() => /Record 7: box 1/.test(text()), 'the server’s message');
    await settle();
    expect([onstarted.mock.calls.length, stop.mock.calls.length]).toEqual([0, 1]);
    expect((await hub.api.benchEntries('bn_9f03')).length).toBe(0);
    expect((await hub.api.bench('bn_9f03')).active).toBe(false);

    vi.restoreAllMocks();
    await dialog('external', 'bn_9f03');
    await pickLarge();
    let m = 0;
    const real2 = hub.api.sendBenchPredictions.bind(hub.api);
    vi.spyOn(hub.api, 'sendBenchPredictions').mockImplementation((...a) => (++m === 2 ? new Promise(() => {}) : real2(...a)));
    const stop2 = vi.spyOn(hub.api, 'stopBenchEntry');
    submitForm();
    await until(() => q('dialog[open] .f-send'), 'the send');
    clickBtn('Cancel', dlg());
    expect(stop2).not.toHaveBeenCalled();
    clickBtn('Stop and discard');
    await settle();
    expect(stop2).toHaveBeenCalledTimes(1);
    expect((await hub.api.benchEntries('bn_9f03')).length).toBe(0);
  });

  it('ignores out-of-order file reads and discards in-flight reads on close/reopen', async () => {
    const { isOpen, validJson } = await dialog('external', 'bn_9f03');
    const slowA = deferredFile('baseline-predictions.json');
    selectFile(slowA.file);
    await until(() => slowA.isReading() && q('.f-state.busy'), 'reading slow file A');

    const bad = await pickFile(INVALID_JSON, 'broken-predictions.json');
    expect(bad.className).toContain('bad');
    expect(q('.f-name')?.textContent).toContain('broken-predictions.json');
    slowA.resolve(validJson);
    await settle();
    expect(q('.f-state.bad')?.textContent).toMatch(/^Record 1: box 1/);
    expect([q('.f-state.ok'), nameInput().value]).toEqual([null, '']);

    const [slowC, slowD] = [deferredFile('old-predictions.json'), deferredFile('candidate-predictions.json')];
    selectFile(slowC.file);
    await until(() => slowC.isReading() && q('.f-state.busy'), 'reading slow file C');
    selectFile(slowD.file);
    await until(() => slowD.isReading(), 'reading slow file D');
    slowC.reject(new Error('read aborted'));
    await settle();
    expect([Boolean(q('.f-state.busy')), q('.f-state.bad'), why(submitBtn())]).toEqual([true, null, 'Reading the file']);

    slowD.resolve(validJson);
    expect((await until(() => q('.f-state.ok'), 'file D validated')).className).toContain('ok');
    expect(nameInput().value).toBe('candidate');

    const stale = deferredFile('stale-predictions.json');
    selectFile(stale.file);
    await until(() => stale.isReading() && q('.f-state.busy'), 'reading stale file');
    isOpen.set(false);
    flushSync();
    isOpen.set(true);
    flushSync();
    expect(q('.f-state.busy')).toBeNull();
    stale.resolve(validJson);
    await settle();
    expect([q('.f-state.ok'), nameInput().value]).toEqual([null, '']);
  });
});

describe('the benchmark page', () => {
  const page = (path: string) => env.page(BenchmarkPage, path, 20);
  const weight = (name = 'Haze') => q<HTMLInputElement>(`input[aria-label="Weight of ${name}"]`);

  it('keeps "made … ago" current, shows frozen vs editable plans, and handles leave-guard/discard', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'Date'] });
    try {
      const made = (await hub.api.benches()).find((b) => b.id === 'bn_3c90')!.created;
      vi.setSystemTime(Date.parse(made) + 10_000);
      await page('/benchmarks/bn_3c90');
      expect(text()).toContain('made just now');
      vi.setSystemTime(Date.parse(made) + 5 * 60_000);
      vi.advanceTimersByTime(30_000);
      flushSync();
      expect(text()).toContain('made 6m ago');
    } finally {
      env.unmount();
      vi.useRealTimers();
    }

    await page('/benchmarks/bn_7a41?tab=conditions');
    expect(text()).toContain(FROZEN);
    const tab = document.getElementById('bn-tab-panel')!;
    expect([qa('input[role="switch"]', tab).length, qa('button.sev', tab).length, button(/^Design with an agent/)]).toEqual([0, 0, undefined]);
    expect(qa('.sev.static.has', tab).length).toBeGreaterThan(0);

    await page('/benchmarks/bn_9f03?tab=conditions');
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
    await page('/benchmarks/bn_9f03?tab=conditions');
    expect(weight().value).toBe('1');
    typeInput(weight(), '3');
    expect(text()).toMatch(/Unsaved changes/);
    clickBtn('Discard');
    expect(text()).not.toMatch(/Unsaved changes/);
    expect(weight().value).toBe('1');
  });

  it('does not save a weight field left empty with the last number typed in it', async () => {
    await page('/benchmarks/bn_9f03?tab=conditions');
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
    await page('/benchmarks/bn_9f03?tab=conditions');
    typeInput(weight(), '3');
    typeInput(weight(), '');
    typeInput(weight(), '2');
    expect([weight().getAttribute('aria-invalid'), button('Save plan')!.disabled]).toEqual([null, false]);
    clickBtn('Discard');
    expect([weight().value, weight().getAttribute('aria-invalid')]).toEqual(['1', null]);
  });

  it('detects remote plan edits on the conditions tab, while on another tab, and mid-save', async () => {
    await page('/benchmarks/bn_9f03?tab=conditions');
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

    await page('/benchmarks/bn_9f03?tab=conditions');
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
  });

  it('saves f32-rounded weights cleanly from the leave dialog, adopts agent proposals over emptied weights, and keeps preview image on bench events', async () => {
    await page('/benchmarks/bn_9f03?tab=conditions');
    typeInput(weight(), '2.00000001');
    const real = hub.api.updateBench.bind(hub.api);
    vi.spyOn(hub.api, 'updateBench').mockImplementation((id, req) =>
      real(id, req.plan ? { ...req, plan: { ...req.plan, conditions: req.plan.conditions.map((c) => ({ ...c, weight: Math.fround(c.weight) })) } } : req),
    );
    const [success, info, go] = [vi.spyOn(toast, 'success'), vi.spyOn(toast, 'info'), vi.spyOn(history, 'pushState')];
    router.go('/benchmarks');
    flushSync();
    expect(dlg().textContent).not.toMatch(/another tab/);
    clickBtn('Save plan', dlg());
    await settle();
    expect([info.mock.calls.length, success.mock.calls.length > 0, go.mock.calls.length > 0]).toEqual([0, true, true]);
    expect((await hub.api.bench('bn_9f03')).plan.conditions.find((c) => c.condition === 'haze')!.weight).toBe(2);

    vi.restoreAllMocks();
    await page('/benchmarks/bn_9f03?tab=conditions');
    typeInput(weight(), '');
    expect(weight().getAttribute('aria-invalid')).toBe('true');
    const b = await hub.api.bench('bn_9f03');
    const plan = { ...b.plan, conditions: b.plan.conditions.map((c) => ({ ...c, weight: c.condition === 'haze' ? 2 : c.weight })), rationale: 'Haze matters.', designed_by: { agent: 'claude' as const, model: null } };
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
    await page('/benchmarks/bn_9f03?tab=conditions');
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

  it('waits for entries before rendering empty state, labels Complete accurately, and orders/caps Compare selection', async () => {
    vi.useFakeTimers();
    try {
      hub.api = new MockApi('normal', 140);
      env.route(BenchmarkPage, '/benchmarks/bn_3c90');
      await vi.advanceTimersByTimeAsync(60);
      flushSync();
      expect(text()).not.toMatch(/No entries yet/);
      await vi.advanceTimersByTimeAsync(400);
      flushSync();
      expect(qa('table.board tbody tr[data-id]').length).toBeGreaterThan(0);
    } finally {
      env.unmount();
      vi.useRealTimers();
    }

    hub.api = new MockApi('normal', 0);
    await page('/benchmarks/bn_3c90');
    const ran = (status: string) => qa('table.board tbody tr[data-id]').filter((r) => r.textContent!.includes(status)).map((r) => q('td.ran', r).textContent!.trim());
    expect(qa('table.board tbody td.ran').map((td) => td.textContent!.trim())).toContain('Complete');
    expect(ran('Failed')).toHaveLength(1);
    expect(ran('Failed')[0]).not.toContain('Complete');
    expect(ran('Running')[0]).not.toContain('Complete');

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
    clear.focus();
    click(clear);
    expect([boxes.filter((b) => b.checked).length, boxes[4]!.disabled, q('header button[aria-label="Clear selection"]'), document.activeElement]).toEqual([
      0,
      false,
      null,
      document.getElementById('bn-tab-leaderboard'),
    ]);
  });
});

describe('the list', () => {
  const formOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New benchmark'));

  it('lists benchmarks, empty state, and unsupported server state', async () => {
    await env.page(Benchmarks, '/benchmarks', 20);
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((x) => x.textContent?.trim())).toEqual([
      'Sorting tray, night shift',
      'Fasteners val',
      'Pond fish',
      'Shapes val',
    ]);
    hub.api = new MockApi('empty', 0);
    await env.page(Benchmarks, '/benchmarks', 20);
    expect([qa('table.benches tbody tr[data-row]').length, Boolean(q('.empty'))]).toEqual([0, true]);

    hub.api = new MockApi('no-bench', 0);
    await env.page(Benchmarks, '/benchmarks', 20);
    expect([q('table.benches'), Boolean(q('a[href="#/models"]'))]).toEqual([null, true]);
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

  it('handles reactive ?new=1 and skips polling when vision_bench feature is absent (#309)', async () => {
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

    env.unmount();
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    env.onCleanup(() => vi.useRealTimers());
    const api = new MockApi('no-bench', 0);
    const benchesSpy = vi.spyOn(api, 'benches');
    hub.api = api;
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
});
