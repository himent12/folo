// @vitest-environment happy-dom
// Labeling UI flow tests: AgentPanel, LabelTile, virtualized ImagesArea, Uploads, Job/AddImages/Dataset dialogs, LabelJob states, and LabelJobs list/?new=1.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { deep, flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import { MockApi } from '$lib/api/mock';
import { mockAgents } from '$lib/api/mock/label';
import type { Dataset, LabelImage, LabelImagesAdded, LabelJob, LabelUsage } from '$lib/api/types';
import { UploadIncomplete } from '$lib/api/upload';
import { LABEL_FEATURE } from '$lib/label';
import { parse, router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { gridView } from '$lib/ui/gridView';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';
import LabelJobs from '../LabelJobs';
import { tickFake } from '../routeTestHarness.testing';
import { AgentChoice } from './agentChoice';
import { AgentPanel } from './AgentFields';
import { AddImagesDialog, DatasetDialog, JobDialog, type DatasetDialogProps, type JobDialogProps } from './Dialogs';
import Editor from './Editor';
import ImagesArea, { LabelTile, type Show } from './ImagesArea';
import UploadStatus, { Uploads } from './UploadStatus';
import { button, byAria, click, deferred, makeLabelImage, openEditor, openJobPage, pressKey, q, qa, settle, submitBtn, submitForm, tick, typeInput, until, useLabelDom, why } from './testHelpers';

const env = useLabelDom(), noop = () => {};
const text = () => document.body.textContent ?? '', nameInput = () => q<HTMLInputElement>('input[id$="-name"]'), classesInput = () => q<HTMLInputElement>('input[id$="-classes"]');
const reopenDialog = (p: { open?: boolean }) => ((p.open = false), flushSync(), (p.open = true), flushSync());
const goRoute = (path: string) => { router.go(path); flushSync(); };

describe('AgentPanel, LabelTile, ImagesArea, and Uploads', () => {
  const ARN = 'arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0';
  async function mountPanel(edit: (job: LabelJob) => LabelJob) {
    const job = edit(await env.api.labelJob('lb_9e44')), agents = mockAgents(true);
    env.mount(() => (
      <AgentPanel
        job={job} agents={agents} agentsError={null} retryAgents={noop} choice={new AgentChoice(() => agents)}
        instructionsError={null} starting={false} startError={null} lost={false}
        onsaveinstructions={noop} onstart={noop} onagain={noop} onstop={noop} onedit={noop}
      />
    ));
  }

  it('shows failed-run usage with/without cost and wraps long model ids across run states (#320/#322)', async () => {
    const usage: LabelUsage = { calls: 2, input_tokens: 1_200, cached_input_tokens: 0, output_tokens: 200, cost_usd: 0.024 };
    await mountPanel((job) => ({ ...job, run: { ...job.run!, error: 'You have hit your usage limit', hint: null, usage }, usage }));
    expect(env.target.querySelector('[role="alert"]')?.textContent).toMatch(/Claude Code stopped.*usage limit/);
    expect([!!button('Try again', env.target), env.target.textContent]).toEqual([true, expect.stringMatching(/Last run[\s\S]*2 calls.*1\.2k tokens in.*200 out.*\$0\.02[\s\S]*Tokens and cost as reported by the agent/)]);

    const noCost: LabelUsage = { calls: 1, input_tokens: 900, cached_input_tokens: 0, output_tokens: 40, cost_usd: null };
    await mountPanel((job) => ({ ...job, run: { ...job.run!, usage: noCost }, usage: noCost }));
    expect(env.target.textContent).toMatch(/1 call.*900 tokens in.*40 out/);
    expect(env.target.textContent).not.toMatch(/\$/);

    for (const edit of [
      (job: LabelJob) => ({ ...job, run: { ...job.run!, model: ARN } }),
      (job: LabelJob) => ({ ...job, run: { ...job.run!, model: ARN, outcome: 'completed' as const, error: null, hint: null } }),
      (job: LabelJob) => ({ ...job, status: 'running' as const, run: { ...job.run!, model: ARN, outcome: null, finished: null, error: null, hint: null } }),
    ]) {
      await mountPanel(edit);
      const item = qa<HTMLElement>('.ui-meta > *', env.target).find((e) => e.textContent?.trim() === ARN);
      expect([item?.classList.contains('model'), item?.closest('.truncate, [title]'), item?.querySelector('.truncate, [title]')]).toEqual([true, null, null]);
    }

    const rule = (file: string, selector: string) => {
      const src = readFileSync(resolve(process.cwd(), file), 'utf8'), at = src.indexOf(`\n  ${selector} {`);
      return at < 0 ? '' : src.slice(at, src.indexOf('}', at));
    };
    expect(rule('src/routes/label/AgentFields.tsx', ':global(.ui-meta) > .model')).toContain('white-space: normal');
    expect(rule('src/routes/label/AgentFields.tsx', '.model > span')).toMatch(/min-width: 0;\s+overflow-wrap: anywhere/);
    expect(rule('src/routes/label/AgentFields.tsx', '.last')).toContain('grid-template-columns: minmax(0, 1fr)');
    expect(rule('src/routes/label/AgentFields.tsx', '.progress')).toContain('grid-template-columns: minmax(0, 1fr)');
    expect(rule('src/routes/LabelJobs.tsx', '.name-cell, .agent-cell')).toContain('max-width: 0');
  });

  it('enables wrapping on AgentFields Segmented controls so 320px phones do not overflow', async () => {
    await mountPanel((job) => ({ ...job, status: 'idle', run: null }));
    const cliGroup = q<HTMLElement>('[role="radiogroup"][aria-label="Agent CLI"]', env.target);
    const effortGroup = q<HTMLElement>('[role="radiogroup"][aria-label="Effort"]', env.target);
    expect(cliGroup.classList.contains('wrap')).toBe(true);
    expect(effortGroup.classList.contains('wrap')).toBe(true);
    expect(qa('[role="radio"]', cliGroup).map((el) => el.textContent?.trim())).toEqual(['Claude Code', 'Codex', 'Antigravity']);
  });

  it('renders LabelTile state chips and compositor-only live pulse animation', () => {
    const img = (o: Partial<LabelImage>) => makeLabelImage({ status: 'labeled', boxes: [{ class: 0, x1: 1, y1: 1, x2: 9, y2: 9 }], source: 'agent', ...o });
    hub.api = { labelImageUrl: async () => 'data:,' } as unknown as Api;
    for (const [o, marks] of [[{}, []], [{ reviewed: true }, ['Reviewed']], [{ source: 'manual', reviewed: true }, ['Edited', 'Reviewed']], [{ source: 'manual', reviewed: false }, ['Edited']]] as Array<[Partial<LabelImage>, string[]]>) {
      env.mount(() => <LabelTile img={img(o)} jobId="lb_1" classes={['bolt']} boxes density="m" />);
      expect(qa('.mark', env.target).map((m) => m.textContent?.trim())).toEqual(marks);
    }

    env.mount(() => <LabelTile img={img({ status: 'labeling' })} jobId="lb_1" classes={['bolt']} boxes density="m" />);
    expect(env.target.querySelector('.mark.live .dot')).not.toBeNull();
    const strip = (p: string) => readFileSync(resolve(import.meta.dirname, p), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    const tileCss = strip('ImagesArea.tsx');
    expect([tileCss.includes('live-pulse'), tileCss.includes('.dot::after'), tileCss.includes('@keyframes label-tile-pulse'), tileCss.includes('will-change: transform, opacity')]).toEqual([false, true, true, true]);
    expect(tileCss).toMatch(/@media \(prefers-reduced-motion: reduce\)[\s\S]*content: none/);
    expect(strip('../../lib/design/base.css')).not.toContain('@keyframes live-pulse');
  });

  /** 300 images in an 800 px wide grid, of which 28 show; `scroll(y)` moves the grid's top to `y`. */
  async function mountGrid() {
    const frame = () => new Promise((r) => requestAnimationFrame(() => r(undefined)));
    let gridTop = 0; gridView.density = 'm';
    const urls = vi.fn(async (_job: string, id: string) => `data:image/png;base64,${id}`);
    hub.api = { labelImageUrl: urls } as unknown as Api;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('grid') ? 800 : 0; });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const top = this.classList.contains('grid') ? gridTop : 0;
      return { top, bottom: top, left: 0, right: 0, width: 0, height: 0, x: 0, y: top, toJSON: () => ({}) } as DOMRect;
    });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(768);

    const images = signal(Array.from({ length: 300 }, (_, i) => makeLabelImage({ id: `im${i}`, file: `im${i}.jpg` })));
    const live = { mark: () => 0, act: async () => undefined, put: () => {} } as unknown as LiveLabelJob;
    env.mount(() => <ImagesArea jobId="lb_1" classes={['car']} images={images.get()} show="all" uploads={new Uploads(() => 'lb_1', live)} onshow={noop} onopen={noop} onbrowse={noop} onadd={noop} />);
    await frame(); flushSync();
    return { images, urls, scroll: async (y: number) => { gridTop = y; window.dispatchEvent(new Event('scroll')); await frame(); flushSync(); } };
  }

  it('virtualizes ImagesArea tiles, updates images in place, and reuses nodes across shifts', async () => {
    const { images, urls, scroll } = await mountGrid();
    const cells = () => env.target.querySelectorAll('.cell').length;
    expect(cells()).toBe(28);
    expect(urls.mock.calls.map((c) => c[1]).sort()).toEqual(Array.from({ length: 28 }, (_, i) => `im${i}`).sort());
    const made = urls.mock.calls.length, kept = env.target.querySelector('[data-i="8"] .tile');

    await scroll(-3 * 154);
    expect([cells(), urls.mock.calls.length]).toEqual([36, made + 12]);
    expect(env.target.querySelector('[data-i="8"] .tile')).toBe(kept);

    images.set(images.peek().map((im, i) => (i === 5 ? { ...im, status: 'labeling' } : im))); flushSync();
    expect([urls.mock.calls.length, env.target.querySelector('[data-i="5"] .mark.live')?.textContent]).toEqual([made + 12, 'Labeling']);
    expect(env.target.querySelector('[data-i="8"] .tile')).toBe(kept);

    images.set(images.peek().filter((_, i) => i !== 1)); flushSync(); await Promise.resolve();
    expect([urls.mock.calls.length, env.target.querySelector('[data-i="4"] .mark.live')?.textContent, env.target.querySelectorAll('.tile').length]).toEqual([made + 13, 'Labeling', 36]);
    expect(env.target.querySelector('[data-i="7"] .tile')).toBe(kept);
  });

  it('cancels the images of tiles that scroll out or go with the page, never taking src off one outside it (Chrome would keep it)', async () => {
    const strip = Element.prototype.removeAttribute, stripped: Element[] = [], shown = () => qa<HTMLImageElement>('.tile img', env.target);
    vi.spyOn(Element.prototype, 'removeAttribute').mockImplementation(function (this: Element, name) { if (name === 'src' && !this.isConnected) stripped.push(this); strip.call(this, name); });
    const { scroll } = await mountGrid(), first = await until(() => shown().length === 28 && shown(), 'the first images');
    expect(first.every((im) => im.getAttribute('src'))).toBe(true);

    await scroll(-20 * 154); await until(() => shown().length > 0 && !shown().includes(first[0]!), 'the images further down');
    const later = shown(); expect(first.map((im) => im.getAttribute('src'))).toEqual(first.map(() => ''));
    env.unmount(); expect(later.filter((im) => im.getAttribute('src'))).toEqual([]);
    expect(stripped).toEqual([]);
  });

  it('reports partial UploadIncomplete additions alongside skipped reasons and handles initial failures', async () => {
    const job = { id: 'lb_1', counts: { images: 2 } } as LabelJob;
    const sofar: LabelImagesAdded = { added: [makeLabelImage({ id: '1', file: '1.jpg' }), makeLabelImage({ id: '2', file: '2.jpg' })], skipped: [{ file: 'notes.txt', reason: 'not a readable image' }], job };
    hub.api = { addLabelImages: async () => Promise.reject(new UploadIncomplete(sofar, 50, new ApiError(413, 'payload_too_large', 'the request is too large'))) } as unknown as Api;
    const put = vi.fn();
    const uploads = new Uploads(() => 'lb_1', { mark: () => 7, act: async (call: () => Promise<LabelJob>) => call(), put } as unknown as LiveLabelJob);
    await uploads.files([new File(['x'], 'a.jpg')]);
    expect(put).toHaveBeenCalledWith(sofar.added, 7);
    expect([uploads.result, uploads.error instanceof UploadIncomplete]).toEqual([sofar, true]);

    env.open(UploadStatus, { uploads });
    expect(env.target.textContent ?? '').toMatch(/2 added[\s\S]*1 skipped[\s\S]*50 files were not sent[\s\S]*The request is too large/i);
    expect(qa('button', env.target).filter((b) => /Dismiss/.test(b.textContent ?? '') || b.getAttribute('aria-label') === 'Dismiss')).toHaveLength(1);

    hub.api = { addLabelImages: async () => Promise.reject(new ApiError(404, 'label_job_not_found', 'no job')) } as unknown as Api;
    const put2 = vi.fn();
    const uploads2 = new Uploads(() => 'lb_1', { mark: () => 0, act: async (call: () => Promise<LabelJob>) => call(), put: put2 } as unknown as LiveLabelJob);
    await uploads2.files([new File(['x'], 'a.jpg')]);
    expect([put2.mock.calls.length, uploads2.result, uploads2.error instanceof ApiError]).toEqual([0, null, true]);
  });
});

describe('Labeling dialogs (JobDialog, AddImagesDialog, DatasetDialog)', () => {
  it('validates, preserves draft on reopen, caps pasted classes, creates, and edits jobs', async () => {
    env.open(JobDialog, { open: true });
    expect([undescribedFields(document), submitBtn().disabled, why(submitBtn())]).toEqual([[], true, 'Enter a name']);
    typeInput(nameInput(), 'street'); expect(why(submitBtn())).toBe('Add at least one class');
    typeInput(classesInput(), 'car'); expect(submitBtn().disabled).toBe(false);
    typeInput(classesInput(), 'car, Car'); submitForm();
    expect([document.querySelector('[role="alert"]')?.textContent, why(submitBtn())]).toEqual([expect.stringMatching(/listed twice/), 'Fix the classes first']);

    env.resetSubcase();
    const props = deep<JobDialogProps>({ open: true });
    env.open(JobDialog, props);
    await vi.waitFor(() => expect(document.activeElement?.id).toMatch(/-name$/));
    typeInput(nameInput(), 'street'); typeInput(classesInput(), 'car, person'); typeInput(q('textarea'), 'Every car.');
    reopenDialog(props);
    expect([nameInput().value, classesInput().value, q<HTMLTextAreaElement>('textarea').value]).toEqual(['street', 'car, person', 'Every car.']);

    env.resetSubcase();
    env.open(JobDialog, { open: true });
    const input = classesInput();
    typeInput(input, Array.from({ length: 82 }, (_, i) => `c${i + 1}`).join(', '));
    pressKey('Enter', {}, input);
    expect([qa('.chip').length, why(input)]).toEqual([80, 'Only 80 classes fit: c81 and c82 were not added.']);

    env.resetSubcase();
    const go = vi.spyOn(router, 'go').mockImplementation(noop);
    env.open(JobDialog, { open: true });
    typeInput(nameInput(), 'street'); typeInput(classesInput(), 'car, person'); typeInput(q('textarea'), 'Label every car and person.');
    submitForm();
    await vi.waitFor(() => expect(go).toHaveBeenCalled());
    expect([go.mock.calls[0]![0], toast.items[0]?.detail]).toEqual([expect.stringMatching(/^\/datasets\/label\/lb_/), 'street · 2 classes']);
    expect((await hub.api.labelJobs())[0]).toMatchObject({ name: 'street', classes: ['car', 'person'], instructions: 'Label every car and person.' });

    const job = await hub.api.labelJob('lb_51d0');
    env.open(JobDialog, { open: true, job, hasBoxes: true, onsave: async () => {} });
    expect([text(), qa('dialog[open] button[aria-label^="Remove"]').length, qa('dialog[open] input[aria-label^="Class"]').length]).toEqual([expect.stringMatching(/rename a class or add one, not remove one/), 0, 4]);
  });

  it('cleans pasted folder paths, warns on empty folder results, and rejects relative paths', async () => {
    const folderTab = (answer: LabelImagesAdded | null = null) => {
      const folder = vi.fn(async (_path: string) => answer);
      env.open(AddImagesDialog, { open: true, tab: 'folder', uploads: { folder } as unknown as Uploads, onbrowse: noop });
      return { folder, input: q<HTMLInputElement>('dialog[open] input'), submit: () => click(submitBtn()) };
    };
    const first = folderTab(); typeInput(first.input, '  "D:\\photos\\unlabeled cells"  '); first.submit();
    await vi.waitFor(() => expect(first.folder).toHaveBeenCalledWith('D:\\photos\\unlabeled cells'));

    const reason = 'no JPEG, PNG, BMP or WebP images in this folder or its subfolders (it has .tif files)';
    const second = folderTab({ added: [], skipped: [{ file: 'D:/scans', reason }], job: {} as LabelJob });
    typeInput(second.input, 'D:/scans'); second.submit();
    await until(() => document.querySelector('dialog[open] .nothing')?.textContent === `Nothing was added${reason.replace('no', 'No')}.`, 'nothing banner');

    const third = folderTab(); typeInput(third.input, "'photos'"); third.submit();
    expect([third.folder.mock.calls.length, document.querySelector('dialog[open] .field.invalid')?.textContent]).toEqual([0, expect.stringMatching(/Give the full path, such as \/data\/photos/)]);
    typeInput(third.input, '/srv/photos'); expect(document.querySelector('dialog[open] .field.invalid')).toBeNull();
  });

  it('creates datasets with unique default names, respects manual edits, and guards pending/stale submits', async () => {
    const named = (...names: string[]) => names.map((name) => ({ name }) as Dataset);
    const job = await hub.api.labelJob('lb_51d0'), oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job, oncreated });
    expect([undescribedFields(document), nameInput().value, text()]).toEqual([[], 'fasteners-review', expect.stringMatching(/36 images with labels, \d+ boxes\.[\s\S]*About 29 images to train on and 7 images to check the model with|About 29 images to train on and 7 images to check the model with[\s\S]*36 images with labels, \d+ boxes\./)]);
    submitForm();
    await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(oncreated.mock.calls[0]![0]).toMatchObject({ name: 'fasteners-review', classes: ['bolt', 'nut', 'washer', 'screw'] });

    const partial = { ...(await hub.api.labelJob('lb_9e44')), name: 'parts bench!' } as LabelJob;
    env.open(DatasetDialog, { open: true, job: partial, oncreated: noop });
    expect([nameInput().value, text()]).toEqual(['parts-bench', expect.stringMatching(/8 images with labels, \d+ boxes\. 16 images without labels are left out\./)]);

    env.resetSubcase();
    vi.spyOn(hub.api, 'datasets').mockResolvedValue(named('Fasteners-review', 'fasteners-review-2', 'bccd'));
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: noop });
    await until(() => nameInput().value === 'fasteners-review-3', 'unique default');
    expect(text()).not.toMatch(/exists/);
    typeInput(nameInput(), 'bccd');
    expect(text()).toMatch(/A dataset named bccd exists\. This makes another one beside it; that one, and the runs trained on it, stay as they are\./);

    for (const [edits, expected, existing] of [[['my-set'], 'my-set', ['fasteners-review', 'my-set']], [['other', 'fasteners-review'], 'fasteners-review', ['fasteners-review']]] as const) {
      env.resetSubcase();
      const gate = deferred<Dataset[]>(); vi.spyOn(hub.api, 'datasets').mockReturnValue(gate.promise);
      env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: noop });
      for (const v of edits) typeInput(nameInput(), v);
      gate.resolve(named(...existing));
      await until(() => text().includes(`A dataset named ${expected} exists`), 'exists notice');
      expect(nameInput().value).toBe(expected);
    }

    env.resetSubcase();
    const gate = deferred<Dataset[]>(), create = vi.spyOn(hub.api, 'createLabelDataset'), created2 = vi.fn();
    vi.spyOn(hub.api, 'datasets').mockReturnValue(gate.promise);
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: created2 });
    submitForm(); await Promise.resolve(); expect(create).not.toHaveBeenCalled();
    gate.resolve(named('fasteners-review'));
    await vi.waitFor(() => expect(created2).toHaveBeenCalled());
    expect(create.mock.calls[0]![1]).toMatchObject({ name: 'fasteners-review-2' });

    env.resetSubcase();
    const answers: ((d: Dataset[]) => void)[] = [];
    vi.spyOn(hub.api, 'datasets').mockImplementation(() => new Promise((r) => answers.push(r)));
    const createStale = vi.spyOn(hub.api, 'createLabelDataset').mockReturnValue(new Promise(() => {}));
    const props = deep<DatasetDialogProps>({ open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: noop });
    env.open(DatasetDialog, props);
    submitForm(); reopenDialog(props); submitForm(); answers[1]!(named());
    await vi.waitFor(() => expect(createStale).toHaveBeenCalledTimes(1));
    answers[0]!(named()); await settle();
    expect(submitBtn().disabled || submitBtn().getAttribute('aria-busy') === 'true').toBe(true);
    reopenDialog(props); submitForm(); env.unmount(); answers[2]!(named()); await tick();
    expect(createStale).toHaveBeenCalledTimes(1);
  });

  it('preserves user edits while live job updates arrive and warns on conflicting tab edits', async () => {
    const job = await hub.api.labelJob('lb_51d0'), dProps = deep<DatasetDialogProps>({ open: true, job, oncreated: noop });
    env.open(DatasetDialog, dProps);
    typeInput(nameInput(), 'my-set');
    click(q<HTMLButtonElement>('dialog[open] [role="radio"]:not([aria-checked="true"])'));
    const share = q('dialog[open] [role="radio"][aria-checked="true"]').textContent;
    dProps.job = { ...job, counts: { ...job.counts, labeled: job.counts.labeled - 1, pending: job.counts.pending + 1 } }; flushSync();
    expect([nameInput().value, q('dialog[open] [role="radio"][aria-checked="true"]').textContent]).toEqual(['my-set', share]);
    reopenDialog(dProps); expect(nameInput().value).toBe('fasteners-review');

    const j = await hub.api.labelJob('lb_7c21'), eProps = deep<JobDialogProps>({ open: true, job: j, onsave: async () => {} });
    env.open(JobDialog, eProps);
    typeInput(nameInput(), 'bins-renamed'); typeInput(q('dialog[open] input[aria-label="Class 1"]'), 'hex bolt');
    eProps.job = { ...j, counts: { ...j.counts, images: j.counts.images + 50, pending: j.counts.pending + 50 } }; flushSync();
    expect([nameInput().value, q<HTMLInputElement>('dialog[open] input[aria-label="Class 1"]').value]).toEqual(['bins-renamed', 'hex bolt']);

    const saved: unknown[] = [], eProps2 = deep<JobDialogProps>({ open: true, job: j, onsave: async (c) => void saved.push(c) });
    env.open(JobDialog, eProps2); typeInput(nameInput(), 'bins-renamed');
    const renamed = ['hex bolt', ...j.classes.slice(1)]; eProps2.job = { ...j, classes: renamed }; flushSync();
    expect([q<HTMLInputElement>('dialog[open] input[aria-label="Class 1"]').value, document.querySelector('dialog[open] .elsewhere')]).toEqual(['hex bolt', null]);
    q<HTMLFormElement>('dialog[open] form').requestSubmit(); await settle();
    expect(saved).toEqual([{ name: 'bins-renamed', expect: { name: j.name } }]);

    const eProps3 = deep<JobDialogProps>({ open: true, job: j, onsave: async () => {} });
    env.open(JobDialog, eProps3); typeInput(nameInput(), 'bins-local');
    eProps3.job = { ...j, name: 'renamed-elsewhere' }; flushSync();
    expect([nameInput().value, document.querySelector('dialog[open] .elsewhere')?.textContent]).toEqual(['bins-local', expect.stringMatching(/Changed elsewhere while you edited/)]);
    expect(submitBtn().disabled).toBe(true);
  });
});

describe('LabelJob page states and LabelJobs list/?new=1', () => {
  const primaries = () => qa('.btn.primary').filter((b) => !b.closest('dialog:not([open])'));
  const dialogOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New labeling job'));

  it('shows competing instructions without an event and saves a reconciled draft against the new value', async () => {
    vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
    const id = 'lb_7c21';
    await openJobPage(env, '/datasets/label/' + id);
    const field = () => q<HTMLTextAreaElement>('textarea[id$="-instructions"]', env.target);
    const original = (await env.api.labelJob(id)).instructions;
    field().focus(); typeInput(field(), 'My draft');
    await env.api.updateLabelJob(id, { instructions: 'A newer value' });
    const edits = vi.spyOn(env.api, 'updateLabelJob');
    field().blur();
    await until(() => button('Edit my draft'), 'conflict choices');
    expect(edits.mock.calls[0]).toEqual([id, { instructions: 'My draft', expect: { instructions: original } }]);
    expect([field().value, q('.saved-copy', env.target).textContent]).toEqual(['My draft', 'A newer value']);
    click(button('Edit my draft')!);
    expect(document.activeElement).toBe(field());
    typeInput(field(), 'Combined instructions'); field().blur();
    await until(() => edits.mock.calls.length === 2, 'resolved save');
    expect(edits.mock.calls[1]).toEqual([id, { instructions: 'Combined instructions', expect: { instructions: 'A newer value' } }]);
    await until(() => text().includes('Saved. Sent with every image.'), 'instructions saved');
    expect((await env.api.labelJob(id)).instructions).toBe('Combined instructions');
  });

  it('steps through the intersection of class and review status and clears an empty selection', async () => {
    const job = (await env.api.labelJobs())[0]!;
    const imgs = (await env.api.labelImages(job.id, { limit: 4 })).images.slice(0, 4).map((im, i) => ({
      ...im, status: 'labeled' as const, reviewed: i === 2,
      boxes: [{ class: i === 1 ? 1 : 0, x1: 10, y1: 10, x2: 40, y2: 40 }],
    }));
    vi.spyOn(env.api, 'labelJob').mockResolvedValue({ ...job, run: null, classes: ['bolt', 'nut', 'washer'] });
    vi.spyOn(env.api, 'labelImages').mockResolvedValue({ images: imgs, total: imgs.length });
    vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
    await openEditor(env, imgs[0]!.id, job.id, '&show=review&class=0');
    click(byAria('Next image'));
    await until(() => router.route.query.get('image') === imgs[3]!.id, 'next unreviewed bolt');
    expect([router.route.query.get('class'), router.route.query.get('show')]).toEqual(['0', 'review']);
    expect(byAria('Next image').disabled).toBe(true);

    // A saved edit can leave the selected image outside the current filter.
    const outside = '/datasets/label/' + job.id + '?show=review&class=0&image=' + imgs[1]!.id;
    for (const [go, target] of [
      [() => click(byAria('Next image')), imgs[0]!.id],
      [() => pressKey('j'), imgs[0]!.id],
      [() => click(byAria('Previous image')), imgs[3]!.id],
      [() => pressKey('k'), imgs[3]!.id],
    ] as const) {
      goRoute(outside); flushSync();
      expect([byAria('Previous image').disabled, byAria('Next image').disabled]).toEqual([false, false]);
      go();
      await until(() => router.route.query.get('image') === target, 'navigate from outside the filter');
    }

    goRoute('/datasets/label/' + job.id + '?show=failed&class=0');
    await until(() => button('Show all'), 'no matches');
    expect(text()).toContain('“bolt” box');
    goRoute('/datasets/label/' + job.id + '?class=2');
    await until(() => text().includes('No images have a “washer” box.'), 'empty class with all statuses');
    click(button('Show all'));
    await until(() => !router.route.query.has('class') && !router.route.query.has('show'), 'clear both filters');
  });

  it('renders idle, running, completed, failed, unsupported, and missing job page states', async () => {
    await openJobPage(env, '/datasets/label/lb_7c21');
    expect([q('textarea').getAttribute('placeholder'), button('Label 40 images')?.className, primaries().length, button('Create dataset')?.disabled, q('.work').classList.contains('review-first')]).toEqual([
      'None: the agent goes by the class names alone.', expect.stringMatching(/primary/), 1, true, false,
    ]);
    expect(text()).toMatch(/Create dataset: label an image first/);
    click(button('Label 40 images'));
    await until(() => /^Claude Code is working on the first images · \d+s$/.test(document.querySelector('.p-wait')?.textContent ?? ''), 'wait line');

    env.resetSubcase();
    await openJobPage(env, '/datasets/label/lb_3f9a');
    expect([text(), !!button('Stop'), primaries().length]).toEqual([expect.stringMatching(/\d+ of 96 images labeled/), true, 0]);

    env.resetSubcase();
    await openJobPage(env, '/datasets/label/lb_51d0');
    expect([button('Create dataset')?.className, primaries().length, !!button('Label all again'), q('.work').classList.contains('review-first'), text()]).toEqual([
      expect.stringMatching(/primary/), 1, true, true, expect.stringMatching(/Tokens and cost as reported by the agent/),
    ]);
    await until(() => /22 of 36 reviewed/.test(text()), 'reviewed count');
    expect(qa('[role="radio"]').map((r) => r.textContent?.trim())).toEqual(expect.arrayContaining(['To review14', 'Reviewed22']));

    env.resetSubcase();
    await openJobPage(env, '/datasets/label/lb_9e44');
    expect([q('[role="alert"]').textContent, q('.note code').textContent, button('Try again')?.className, q('.work').classList.contains('review-first')]).toEqual([
      expect.stringMatching(/Claude Code stopped.*Not logged in/), 'claude', expect.stringMatching(/primary/), false,
    ]);
    expect(text()).toMatch(/Sign in to Claude Code/);

    env.resetSubcase();
    await openJobPage(env, '/datasets/label/lb_7c21', 'no-labeling');
    expect([text(), document.querySelector('.err')]).toEqual([expect.stringMatching(/This server cannot label images/), null]);

    await openJobPage(env, '/datasets/label/lb_none', 'normal');
    expect([text(), !!document.querySelector('a[href="#/datasets/label"]')]).toEqual([expect.stringMatching(/Labeling job not found/), true]);
  });

  it('recovers when images fail after stream job event and keeps filter empty-state copy truthful (R16)', async () => {
    let heard = false, fail = true;
    const events = MockApi.prototype.labelEvents, images = MockApi.prototype.labelImages;
    vi.spyOn(MockApi.prototype, 'labelEvents').mockImplementation(function (this: MockApi, id, h) { return events.call(this, id, { ...h, job: (j) => ((heard = true), h.job?.(j)) }); });
    vi.spyOn(MockApi.prototype, 'labelImages').mockImplementation(async function (this: MockApi, ...a: Parameters<MockApi['labelImages']>) {
      if (!fail) return images.apply(this, a);
      await vi.waitFor(() => expect(heard).toBe(true));
      throw new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no page of images).');
    });
    hub.api = new MockApi('normal', 0); router.route = parse('#/datasets/label/lb_7c21'); env.open(LabelJobPage);
    await until(() => /Could not load this labeling job/.test(text()), 'load error');
    expect([heard, button('Label 40 images')]).toEqual([true, undefined]);
    fail = false; click(button(/Retry|Try again/));
    await until(() => button('Label 40 images'), 'recovered');
    expect(text()).not.toMatch(/Could not load this labeling job/);

    env.resetSubcase();
    const job = (await env.api.labelJobs())[0]!;
    const imgs = (await env.api.labelImages(job.id, { limit: 10 })).images.slice(0, 4).map((im) => ({ ...im, status: 'pending' as const, boxes: [], reviewed: false, error: null }));
    let handlers: Parameters<MockApi['labelEvents']>[1] = {};
    vi.spyOn(env.api, 'labelJob').mockResolvedValue({ ...job, run: null, counts: { ...job.counts, images: imgs.length, pending: imgs.length, labeled: 0, failed: 0, boxes: 0 } });
    vi.spyOn(env.api, 'labelImages').mockResolvedValue({ images: imgs, total: imgs.length });
    vi.spyOn(env.api, 'labelEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));

    router.route = parse(`#/datasets/label/${job.id}`); env.open(LabelJobPage);
    const tab = (label: string) => qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]').find((b) => b.textContent?.startsWith(label));
    await until(() => tab('Failed')?.disabled === false, 'filter tabs ready');

    click(tab('Failed'));
    expect([q('.empty .desc').textContent, /The agent labeled every image it was given/i.test(text())]).toEqual(['No images are currently marked Failed.', false]);
    click(tab('To review'));
    expect([q('.empty .desc').textContent, /Every labeled image is reviewed/i.test(text())]).toEqual([expect.stringMatching(/No labeled images yet/), false]);
    handlers.image?.({ ...imgs[0]!, status: 'labeling' });
    await until(() => q('.empty .desc').textContent === 'No images ready to review. The agent is still labeling images.', 'reactive copy');
  });

  it('lists/filters jobs, handles singular image count, ?new=1 reopen, feature gates, and connecting guards', async () => {
    router.route = parse('#/datasets/label'); env.open(LabelJobs);
    await until(() => qa('tr[data-row]').length === 4, '4 job rows');
    expect(qa<HTMLTableRowElement>('tr[data-row]')[0]!.cells.length).toBe(qa('table.jobs thead th').length);
    expect(qa('tr[data-row]').map((r) => r.querySelector('.badge')?.textContent?.trim())).toEqual(['Idle', 'Labeling', 'Idle', 'Last run failed']);
    const failed = qa<HTMLButtonElement>('[role="radiogroup"] button, [role="radio"]').find((b) => b.textContent?.startsWith('Failed'));
    expect(failed?.textContent).toBe('Failed1'); click(failed);
    expect(qa('tr[data-row]').map((r) => r.querySelector('.badge')?.textContent?.trim())).toEqual(['Last run failed']);
    hub.api = new MockApi('empty', 0); env.open(LabelJobs);
    await until(() => /No labeling jobs yet/.test(text()), 'empty state');

    env.resetSubcase();
    const list = env.api.labelJobs.bind(env.api);
    vi.spyOn(env.api, 'labelJobs').mockImplementation(async () => { const [j] = await list(); return [{ ...j!, counts: { ...j!.counts, images: 1, labeled: 1, pending: 0, failed: 0 } }]; });
    router.route = parse('#/datasets/label'); env.open(LabelJobs);
    const foot = await until(() => document.querySelector('.list-foot'), 'footer');
    expect([foot.textContent?.includes('1 image'), foot.textContent?.includes('1 images'), q('tr[data-row] [role="progressbar"]').getAttribute('aria-label')]).toEqual([true, false, '1 of 1 image labeled']);

    env.resetSubcase();
    history.replaceState(null, '', '#/datasets/label'); router.route = parse('#/datasets/label'); env.open(LabelJobs);
    expect(dialogOpen()).toBe(false);
    goRoute('/datasets/label?new=1'); expect(dialogOpen()).toBe(true);
    click(q<HTMLButtonElement>('dialog[open] button[aria-label="Close"]')); expect(dialogOpen()).toBe(false);
    goRoute('/datasets/label?new=1'); expect(dialogOpen()).toBe(true);

    for (const [features, opens] of [[[LABEL_FEATURE], true], [['queue_control'], false], [null, true]] as const) {
      env.resetSubcase(opens ? 'normal' : 'no-labeling');
      hub.features = features;
      history.replaceState(null, '', '#/datasets/label?new=1'); router.route = parse('#/datasets/label?new=1'); env.open(LabelJobs);
      expect([dialogOpen(), location.hash]).toEqual([opens, '#/datasets/label']);
      if (!opens) { await until(() => /This server cannot label images/.test(text()), 'unsupported'); expect(dialogOpen()).toBe(false); }
    }

    env.resetSubcase();
    const createSpy = vi.spyOn(hub.api, 'createLabelJob');
    let err: ApiError | null = null; vi.spyOn(hub, 'connectError', 'get').mockImplementation(() => err);
    history.replaceState(null, '', '#/datasets/label'); router.route = parse('#/datasets/label'); env.open(LabelJobs);
    goRoute('/datasets/label?new=1'); expect(dialogOpen()).toBe(true);
    hub.mode = 'connecting'; flushSync(); expect(dialogOpen()).toBe(false);
    goRoute('/datasets/label?new=1'); expect([dialogOpen(), location.hash]).toEqual([false, '#/datasets/label?new=1']);
    hub.mode = 'mock'; flushSync(); expect([dialogOpen(), location.hash]).toEqual([true, '#/datasets/label']);
    err = new ApiError(0, 'connect_refused', 'token required'); hub.mode = 'connecting'; flushSync(); expect(dialogOpen()).toBe(false);
    goRoute('/datasets/label?new=1'); expect([dialogOpen(), location.hash]).toEqual([false, '#/datasets/label']);

    env.open(JobDialog, { open: true });
    const inputs = qa<HTMLInputElement>('dialog[open] input');
    typeInput(inputs[0]!, 'street-scenes'); typeInput(inputs[1]!, 'car');
    expect([submitBtn().disabled, why(submitBtn())]).toEqual([true, 'Connecting to server']);
    submitForm(); expect(createSpy).not.toHaveBeenCalled();
  });

  it('announces filter/nav live regions and restores focus on Clear filters across LabelJobs, ImagesArea, and Editor', async () => {
    router.route = parse('#/datasets/label'); env.open(LabelJobs);
    await until(() => qa('tbody tr[data-row]', env.target).length > 0, 'job rows');
    const status = (root = env.target) => q<HTMLElement>('[data-filter-status]', root);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);

    click(button(/^Idle/, env.target));
    expect(status().textContent).toMatch(/^Showing \d+ of \d+ labeling jobs?\.$/);
    const search = q<HTMLInputElement>('input[type="search"]', env.target);
    typeInput(search, 'no-match-xyz');
    expect(status().textContent).toMatch(/^Showing 0 of \d+ labeling jobs?\.$/);
    click(button('Clear filters', env.target));
    await Promise.resolve(); flushSync();
    expect([status().textContent, document.activeElement]).toEqual([expect.stringMatching(/^Cleared labeling job filters\. Showing all \d+ labeling jobs?\.$/), search]);

    const show = signal<Show>('all');
    const images = signal<LabelImage[]>([
      makeLabelImage({ id: 'i1', file: 'a.jpg', status: 'pending' }),
      makeLabelImage({ id: 'i2', file: 'b.jpg', status: 'labeled', source: 'agent' }),
      makeLabelImage({ id: 'i3', file: 'c.jpg', status: 'labeled', source: 'manual', reviewed: true }),
    ]);
    const uploads = { progress: null, result: null, error: null, files: async () => {}, dismiss: noop } as unknown as Uploads;
    env.mount(() => <ImagesArea jobId="lb_1" classes={['bolt']} images={images.get()} show={show.get()} uploads={uploads} onshow={(s) => show.set(s)} onopen={noop} onbrowse={noop} onadd={noop} />);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);
    show.set('review'); flushSync();
    expect(status().textContent).toBe('Showing 1 of 3 images.');
    images.set(images.peek().map((im, i) => (i === 0 ? { ...im, status: 'labeled', source: 'agent' } : im))); flushSync();
    expect(status().textContent).toBe('Showing 1 of 3 images.');
    show.set('all'); flushSync();
    expect(status().textContent).toBe('Showing all 3 images.');

    const [img1, img2, img3] = ['a', 'b', 'c'].map((f, i) => makeLabelImage({ id: `i${i + 1}`, file: `${f}.jpg`, status: 'labeled', source: 'agent' }));
    const edImages = signal<LabelImage[]>([img1!, img2!]), imageId = signal<string | null>('i1');
    const live = { get images() { return edImages.get(); }, inFlight: [], running: true, note: noop, replaceImage: noop } as unknown as LiveLabelJob;
    const job = (await env.api.labelJobs())[0]!;
    env.mount(() => <Editor live={live} job={job} images={edImages.get()} imageId={imageId.get()} choice={new AgentChoice(() => [])} onnavigate={(id) => imageId.set(id)} />);
    const pos = () => q<HTMLElement>('.pos', env.target), navStatus = () => q<HTMLElement>('[data-nav-status]', env.target);
    expect([pos().getAttribute('aria-live'), pos().textContent?.trim(), navStatus().getAttribute('aria-live'), navStatus().textContent?.trim()]).toEqual([null, '1 of 2', 'polite', '']);
    edImages.set([img1!, img2!, img3!]); flushSync();
    expect([pos().textContent?.trim(), navStatus().textContent?.trim()]).toEqual(['1 of 3', '']);
    imageId.set('i2'); flushSync();
    expect(navStatus().textContent?.trim()).toBe('b.jpg, 2 of 3');
  });
});

describe('LabelJob dataset-presence tracking (#319/#335)', () => {
  const realTimeout = globalThis.setTimeout.bind(globalThis);
  const made = () => env.target.querySelector('[data-made]');
  const madeLink = () => made()?.querySelector('a[href^="#/datasets/"]') ?? null;
  const loaded = () => !!env.target.querySelector('h1') && !env.target.querySelector('[aria-busy="true"][aria-label="Loading labeling job"]');
  async function wait(holds: () => boolean, step = 10) {
    for (let i = 0; i < 6000; i++) {
      flushSync();
      if (holds()) return;
      if (vi.isFakeTimers()) await vi.advanceTimersByTimeAsync(step);
      else await new Promise((r) => realTimeout(r, step));
    }
    throw new Error('timed out waiting for dataset-presence condition');
  }
  async function open(ready: () => boolean, job = 'lb_51d0') {
    router.route = parse(`#/datasets/label/${job}`);
    env.open(LabelJobPage);
    await wait(ready);
  }

  it('unlinks removed datasets, waits while loading, and holds state across 503 after poll removal', async () => {
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    await env.api.deleteDataset(ds.id);
    await open(() => !!made()?.textContent?.includes('removed'));
    expect([made()?.textContent, madeLink()]).toEqual(['made a dataset, since removed from FOLO', null]);
    expect(made()?.querySelector('[title]')?.getAttribute('title')).toMatch(/no longer registered in FOLO\. Its files stay/);

    const ds2 = await env.api.createLabelDataset('lb_51d0', {});
    const datasets = env.api.datasets.bind(env.api), held = deferred();
    const dsSpy = vi.spyOn(env.api, 'datasets').mockImplementation(async () => (await held.promise, datasets()));
    await open(() => !!made());
    expect([made()?.textContent, madeLink()]).toEqual(['made a dataset', null]);
    held.resolve();
    await wait(() => !!madeLink());
    expect([madeLink()?.getAttribute('href'), made()?.textContent]).toEqual([`#/datasets/${ds2.id}`, `made ${ds2.name}`]);
    dsSpy.mockRestore();

    env.unmount();
    vi.useFakeTimers();
    try {
      const real = env.api.datasets.bind(env.api);
      let good = Infinity;
      const reads = vi.spyOn(env.api, 'datasets').mockImplementation(async () => {
        if (reads.mock.calls.length > good) throw new ApiError(503, 'unavailable', 'The server is busy.');
        return real();
      });
      await open(() => !!madeLink());
      await env.api.deleteDataset(ds2.id);
      good = reads.mock.calls.length + 1;
      await tickFake(5000);
      await wait(() => !!made()?.textContent?.includes('removed'));
      expect(reads).toHaveBeenCalledTimes(good);
      await tickFake(5000);
      expect([reads.mock.calls.length > good, made()?.textContent, madeLink()]).toEqual([true, 'made a dataset, since removed from FOLO', null]);
    } finally { vi.useRealTimers(); }
  });

  it.each([
    ['a job that is not found', 'lb_gone', () => text().includes('Labeling job not found')],
    ['a job that made no dataset', 'lb_51d0', loaded],
  ])('reads datasets list at most once and never polls for %s', async (_label, job, ready) => {
    vi.useFakeTimers();
    try {
      const reads = vi.spyOn(env.api, 'datasets');
      await open(ready, job);
      const atLoad = reads.mock.calls.length;
      expect(atLoad).toBeLessThanOrEqual(1);
      await tickFake(15_000);
      expect([made(), reads.mock.calls.length]).toEqual([null, atLoad]);
    } finally { vi.useRealTimers(); }
  });

  it('re-reads datasets for a dataset created in another tab and never calls it removed when re-read fails', async () => {
    vi.useFakeTimers();
    try {
      const real = env.api.datasets.bind(env.api);
      const reads = vi.spyOn(env.api, 'datasets'), jobReads = vi.spyOn(env.api, 'labelJob');
      const rendered = Date.now();
      await open(loaded);
      await wait(() => jobReads.mock.calls.length >= 2);
      await tickFake(100);
      expect(made()).toBeNull();
      const shown: string[] = [], before = reads.mock.calls.length;
      const ds = await env.api.createLabelDataset('lb_51d0', {});
      await wait(() => (shown.push(made()?.textContent ?? ''), !!madeLink() || Date.now() - rendered >= 4900), 1);
      expect([Boolean(madeLink()), reads.mock.calls.length > before, made()?.textContent, shown.some((t) => t.includes('removed'))]).toEqual([
        true, true, `made ${ds.name}`, false,
      ]);

      env.unmount();
      let count = 0, failing = true;
      reads.mockImplementation(async () => {
        count++;
        if (count === 1) return (await real()).filter((d) => d.id !== ds.id);
        if (failing) throw new ApiError(503, 'unavailable', 'The server is busy.');
        return real();
      });
      const shown2: string[] = [], look = () => (flushSync(), shown2.push(made()?.textContent ?? ''), shown2.at(-1)!);
      await open(() => !!look() && count >= 2);
      await tickFake();
      expect([look(), madeLink()]).toEqual(['made a dataset', null]);
      await tickFake(5000);
      expect([count >= 3, look()]).toEqual([true, 'made a dataset']);
      failing = false;
      await tickFake(5000);
      await wait(() => !!look() && !!madeLink());
      expect([made()?.textContent, shown2.some((t) => t.includes('removed'))]).toEqual([`made ${ds.name}`, false]);
    } finally { vi.useRealTimers(); }
  });
});
