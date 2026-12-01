import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LabelEventMap, LabelJob, StartLabeling } from '../types';
import { boxRevision } from '../../label';
import { MockApi, type Scenario } from './index';
import { BATCH_MS } from './label';

const NOW = Date.parse('2026-11-09T12:00:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const balanced = (j: LabelJob) => j.counts.pending + j.counts.labeled + j.counts.failed === j.counts.images;

beforeEach(() => vi.useFakeTimers({ now: NOW }));
afterEach(() => vi.useRealTimers());

describe('MockApi agent labeling: seeds & runs', () => {
  it('seeds four jobs in distinct states, marks manual/background images, and clears in empty/no-labeling', async () => {
    const api = mk();
    const jobs = await api.labelJobs();
    expect(jobs.map((j) => j.name)).toEqual(['warehouse-bins', 'shapes-sorting', 'fasteners-review', 'parts-bench']);
    const [fresh, live, done, failed] = jobs as [LabelJob, LabelJob, LabelJob, LabelJob];
    expect([fresh.run, fresh.counts]).toEqual([null, expect.objectContaining({ images: 40, pending: 40, labeled: 0 })]);
    expect(live.status).toBe('running');
    expect(live.run!.done).toBeGreaterThan(0);
    expect(live.run!.done).toBeLessThan(live.run!.total);
    expect([done.status, done.counts]).toEqual(['idle', expect.objectContaining({ pending: 0, failed: 0, labeled: done.counts.images })]);
    expect(done.usage.calls).toBeGreaterThan(done.run!.usage.calls);
    expect(failed.run).toMatchObject({ outcome: 'failed', done: 0, error: expect.stringMatching(/not logged in/i) });
    expect(failed.run?.hint).toBeTruthy();
    for (const j of jobs) expect(balanced(j)).toBe(true);

    const page = await api.labelImages('lb_51d0', { limit: 1000 });
    const manual = page.images.filter((i) => i.source === 'manual');
    expect(manual.length).toBeGreaterThan(2);
    expect(manual.some((i) => i.boxes.length === 0)).toBe(true);
    expect((await api.labelImages('lb_51d0', { status: 'labeled' })).total).toBe(page.total);
    expect(await mk('empty').labelJobs()).toEqual([]);

    const off = mk('no-labeling');
    expect((await off.system()).features).not.toContain('agent_labeling');
    await expect(off.labelJobs()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });
    expect((await api.system()).features).toContain('agent_labeling');
  });

  it('streams batch progress, stops cleanly, checks agent availability/limits, and resolves Antigravity effort', async () => {
    const api = mk();
    const seen: { [K in keyof LabelEventMap]?: LabelEventMap[K][] } = {};
    const push = <K extends keyof LabelEventMap>(k: K) => (d: LabelEventMap[K]) => void ((seen[k] ??= []) as LabelEventMap[K][]).push(d);
    const close = api.labelEvents('lb_7c21', { job: push('job'), image: push('image'), log: push('log') });
    expect(await api.startLabeling('lb_7c21', { agent: 'claude' })).toMatchObject({ status: 'running', run: { agent: 'claude', model: 'haiku', effort: 'low', total: 40, done: 0 } });
    expect((await api.labelImages('lb_7c21', { status: 'labeling' })).total).toBe(12);

    await vi.advanceTimersByTimeAsync(BATCH_MS + 250);
    const after = await api.labelJob('lb_7c21');
    expect([after.run!.done + after.run!.failed, after.run!.usage.calls, balanced(after)]).toEqual([4, 1, true]);
    expect(after.run!.usage.input_tokens).toBeGreaterThan(4000);
    expect(after.run!.usage.cost_usd).toBeGreaterThan(0);
    const first = seen.image!.filter((i) => i.id === '1').map((i) => i.status);
    expect(first[0]).toBe('labeling');
    expect(['labeled', 'failed']).toContain(first.at(-1));

    await vi.advanceTimersByTimeAsync(10 * BATCH_MS);
    const end = await api.labelJob('lb_7c21');
    expect(end).toMatchObject({ status: 'idle', run: { outcome: 'completed', total: 40 } });
    expect(end.run!.done + end.run!.failed).toBe(40);
    expect(end.run!.failed).toBeGreaterThan(0);
    expect(end.counts.boxes).toBeGreaterThan(40);
    expect(seen.job!.at(-1)?.status).toBe('idle');
    expect(seen.log!.length).toBeGreaterThan(1);
    close();

    const stopApi = mk();
    await stopApi.startLabeling('lb_7c21', { agent: 'claude' });
    await vi.advanceTimersByTimeAsync(BATCH_MS);
    expect((await stopApi.stopLabeling('lb_7c21')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1000);
    const stopped = await stopApi.labelJob('lb_7c21');
    expect(stopped).toMatchObject({ status: 'idle', run: { outcome: 'stopped' } });
    expect((await stopApi.labelImages('lb_7c21', { status: 'labeling' })).total).toBe(0);
    expect(stopped.counts.pending).toBe(40 - stopped.run!.done - stopped.run!.failed);
    await expect(stopApi.stopLabeling('lb_7c21')).rejects.toMatchObject({ status: 409, code: 'label_job_not_active' });

    const agents = await mk().labelAgents();
    expect(agents.map((a) => [a.id, a.available, !!a.hint, a.default_model, a.default_effort])).toEqual([
      ['claude', true, false, 'haiku', 'low'],
      ['codex', false, true, null, 'low'],
      ['antigravity', false, true, null, 'low'],
    ]);
    for (const agent of ['codex', 'antigravity'] as const)
      await expect(mk().startLabeling('lb_7c21', { agent })).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    expect((await mk('all-agents').startLabeling('lb_7c21', { agent: 'codex' })).run).toMatchObject({ agent: 'codex', model: null, effort: 'low' });
    expect((await mk('all-agents').startLabeling('lb_7c21', { agent: 'antigravity', model: 'gemini-4-neon' })).run).toMatchObject({ agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' });
    await expect(mk('all-agents').startLabeling('lb_7c21', { agent: 'antigravity', fast: true })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });

    const agyApi = mk('all-agents');
    const agyJob = await agyApi.createLabelJob({ name: 'agy-suffix', classes: ['bolt'] });
    await agyApi.importLabelImages(agyJob.id, 'D:/data/fasteners-mini');
    await expect(agyApi.startLabeling(agyJob.id, { agent: 'antigravity', model: 'gemini-4-neon-xhigh', effort: 'low' })).rejects.toMatchObject({ status: 400, code: 'invalid_body', message: expect.stringMatching(/conflicts/) });
    expect((await agyApi.startLabeling(agyJob.id, { agent: 'antigravity', model: 'gemini-4-neon-xhigh' })).run).toMatchObject({ agent: 'antigravity', model: 'gemini-4-neon-xhigh', effort: 'high' });

    const v = mk();
    await expect(v.startLabeling('lb_3f9a', { agent: 'claude' })).rejects.toMatchObject({ status: 409, code: 'label_job_active' });
    await expect(v.startLabeling('lb_51d0', { agent: 'claude' })).rejects.toMatchObject({ status: 400 });
    expect((await v.startLabeling('lb_51d0', { agent: 'claude', image_ids: ['3'], note: 'Tighter boxes.' })).run?.total).toBe(1);
    const badBodies: Partial<StartLabeling>[] = [
      { batch: 0 }, { batch: 17 }, { batch: 2.5 }, { parallel: 0 }, { parallel: 9 },
      { model: 'claude sonnet' }, { model: 'a'.repeat(101) }, { note: 'n'.repeat(2001) }, { image_ids: ['1', 'nope'] },
    ];
    for (const body of badBodies) await expect(v.startLabeling('lb_7c21', { agent: 'claude', ...body })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(v.startLabeling('lb_7c21', { agent: 'codex', batch: 0 })).rejects.toMatchObject({ status: 400 });
    expect((await v.startLabeling('lb_7c21', { agent: 'claude', model: 'claude-sonnet-4.5[1m]', batch: 16, parallel: 8, note: 'n'.repeat(2000) })).run).toMatchObject({ model: 'claude-sonnet-4.5[1m]', total: 40 });
  });
});

describe('MockApi agent labeling: edits, imports, uploads, and datasets', () => {
  it('clips hand edits, enforces expect/review rules, pulls waiting images out of runs, and edits classes', async () => {
    const api = mk();
    const img = (await api.labelImages('lb_7c21', { limit: 1 })).images[0]!;
    expect(await api.updateLabelImage('lb_7c21', img.id, [{ class: 1, x1: -20, y1: 10, x2: 50, y2: img.height + 40 }]))
      .toMatchObject({ status: 'labeled', source: 'manual', boxes: [{ class: 1, x1: 0, y1: 10, x2: 50, y2: img.height }] });
    await expect(api.updateLabelImage('lb_7c21', img.id, [{ class: 9, x1: 0, y1: 0, x2: 9, y2: 9 }])).rejects.toMatchObject({ status: 400 });
    const busy = (await api.labelImages('lb_3f9a', { status: 'labeling', limit: 1 })).images[0]!;
    await expect(api.updateLabelImage('lb_3f9a', busy.id, [])).rejects.toMatchObject({ status: 409, code: 'label_job_active' });

    const target = (await api.labelImages('lb_51d0', { limit: 23 })).images[22]!;
    const seen = boxRevision(target.boxes);
    await api.updateLabelImage('lb_51d0', target.id, [], seen);
    await expect(api.reviewLabelImage('lb_51d0', target.id, true, seen)).rejects.toMatchObject({ status: 409, code: 'label_boxes_changed' });
    await expect(api.updateLabelImage('lb_51d0', target.id, target.boxes, seen)).rejects.toMatchObject({ status: 409, code: 'label_boxes_changed' });
    expect(await api.reviewLabelImage('lb_51d0', target.id, false, boxRevision([]))).toMatchObject({ boxes: [], reviewed: false });

    const pending = (await api.labelImages('lb_7c21', { status: 'pending', limit: 1 })).images[0]!;
    const before = (await api.labelJob('lb_3f9a')).run!;
    const waiting = (await api.labelImages('lb_3f9a', { status: 'pending' })).images.at(-1)!;
    for (const [jId, iId, rev, err] of [
      ['lb_7c21', pending.id, false, { status: 400, code: 'invalid_body' }],
      ['lb_7c21', pending.id, true, { status: 400, code: 'invalid_body' }],
      ['lb_3f9a', busy.id, false, { status: 409, code: 'label_job_active' }],
      ['lb_3f9a', busy.id, true, { status: 409, code: 'label_job_active' }],
      ['lb_3f9a', waiting.id, false, { status: 400, code: 'invalid_body' }],
    ] as const) {
      await expect(api.reviewLabelImage(jId, iId, rev)).rejects.toMatchObject(err);
    }
    expect((await api.labelJob('lb_3f9a')).run!.total).toBe(before.total);
    const labeled = (await api.labelImages('lb_51d0', { status: 'labeled', limit: 1 })).images[0]!;
    expect(await api.reviewLabelImage('lb_51d0', labeled.id, false)).toMatchObject({ reviewed: false });
    expect(await api.reviewLabelImage('lb_51d0', labeled.id, true)).toMatchObject({ reviewed: true });

    await expect(api.updateLabelJob('lb_51d0', { classes: ['bolt', 'nut'] })).rejects.toMatchObject({ status: 400 });
    expect((await api.updateLabelJob('lb_51d0', { classes: ['bolt', 'nut', 'washer', 'wood screw', 'rivet'] })).classes).toHaveLength(5);
    await expect(api.updateLabelJob('lb_3f9a', { name: 'x' })).rejects.toMatchObject({ status: 409 });

    expect(await api.updateLabelImage('lb_3f9a', waiting.id, [])).toMatchObject({ status: 'labeled', source: 'manual' });
    expect((await api.labelJob('lb_3f9a')).run!.total).toBe(before.total - 1);
    vi.advanceTimersByTime(10 * 60_000);
    const finished = await api.labelJob('lb_3f9a');
    expect(finished.run).toMatchObject({ outcome: 'completed', total: before.total - 1 });
    expect(finished.run!.done + finished.run!.failed).toBe(before.total - 1);
    expect((await api.labelImages('lb_3f9a', { limit: 1000 })).images.find((i) => i.id === waiting.id)).toMatchObject({ status: 'labeled', source: 'manual', boxes: [] });
  });

  it('creates datasets with SSE announce and imports folders with bulk reload', async () => {
    const api = mk();
    const found: Promise<string>[] = [];
    const close = api.labelEvents('lb_51d0', { job: (j) => void (j.dataset_id && found.push(api.dataset(j.dataset_id).then((d) => d.id))) });
    const ds = await api.createLabelDataset('lb_51d0', { val_fraction: 0.2 });
    expect([ds.name, ds.classes, ds.splits.train + ds.splits.val, ds.splits.val]).toEqual(['fasteners-review', ['bolt', 'nut', 'washer', 'screw'], 36, 7]);
    expect((await api.datasets()).map((d) => d.id)).toContain(ds.id);
    expect((await api.labelJob('lb_51d0')).dataset_id).toBe(ds.id);
    expect(await Promise.all(found)).toEqual([ds.id]);
    close();
    expect((await api.createLabelDataset('lb_51d0', {})).name).toBe('fasteners-review-2');
    await expect(api.createLabelDataset('lb_7c21', {})).rejects.toMatchObject({ status: 400, code: 'invalid_dataset' });
    await expect(api.createLabelDataset('lb_3f9a', {})).rejects.toMatchObject({ status: 409 });

    const job = await api.createLabelJob({ name: 'mini', classes: ['bolt', 'nut'] });
    expect((await api.importLabelImages(job.id, 'D:\\data\\fasteners-mini\\')).added).toHaveLength(24);
    expect((await api.importLabelImages(job.id, 'D:/data/fasteners-mini')).skipped).toHaveLength(24);
    await expect(api.importLabelImages(job.id, 'E:/nowhere')).rejects.toMatchObject({ status: 404, code: 'path_not_found' });
    const said: string[] = [];
    const closeImp = api.labelEvents(job.id, { image: () => said.push('image'), reload: () => said.push('reload') });
    expect((await api.importLabelImages(job.id, 'D:/data/shapes')).added).toHaveLength(1000);
    expect(said).toEqual(['reload']);
    closeImp();
    await expect(api.createLabelJob({ name: 'x', classes: ['a', 'A'] })).rejects.toMatchObject({ status: 400 });
  });

  it('deduplicates uploads by bytes and disambiguates duplicate names with different bytes', async () => {
    vi.stubGlobal('createImageBitmap', async () => ({ width: 64, height: 48, close() {} }));
    try {
      const file = (name: string, bytes: string, lastModified = 1) => new File([bytes], name, { type: 'image/jpeg', lastModified });
      const api = mk();
      const job = await api.createLabelJob({ name: 'up', classes: ['a'] });
      expect((await api.addLabelImages(job.id, [file('a.jpg', 'AAAA')])).added.map((i) => i.file)).toEqual(['a.jpg']);
      const again = await api.addLabelImages(job.id, [file('copy.jpg', 'AAAA', 99), file('b.jpg', 'BBBB'), file('b-copy.jpg', 'BBBB')]);
      expect(again.added.map((i) => i.file)).toEqual(['b.jpg']);
      expect(again.skipped).toEqual([
        { file: 'copy.jpg', reason: 'the job already has this image (a.jpg)' },
        { file: 'b-copy.jpg', reason: 'the job already has this image (b.jpg)' },
      ]);
      const job2 = await api.createLabelJob({ name: 'up2', classes: ['a'] });
      const r = await api.addLabelImages(job2.id, [file('a.jpg', 'AAAA'), file('a.jpg', 'ZZZZ')]);
      expect([r.added.map((i) => i.file), r.skipped]).toEqual([['a.jpg', 'a-2.jpg'], []]);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
