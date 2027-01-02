// @vitest-environment happy-dom
// Labeling UI flow tests: AgentPanel, LabelTile, virtualized ImagesArea, Uploads, Job/AddImages/Dataset dialogs, LabelJob states, and LabelJobs list/?new=1.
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
import ImagesArea, { LabelTile, Uploads, UploadStatus, type Show } from './ImagesArea';
import { button, byAria, click, deferred, makeLabelImage, openEditor, openJobPage, pressKey, q, qa, settle, submitBtn, submitForm, text, tick, typeInput, until, useLabelDom, why } from './testHelpers';

const env = useLabelDom(), noop = () => {};
const nameInput = () => q<HTMLInputElement>('input[id$="-name"]'), classesInput = () => q<HTMLInputElement>('input[id$="-classes"]');
const reopenDialog = (p: { open?: boolean }) => ((p.open = false), flushSync(), (p.open = true), flushSync());
const goRoute = (path: string) => { router.go(path); flushSync(); };

describe('AgentPanel, LabelTile, ImagesArea, and Uploads', () => {
  const ARN = 'arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0';
  async function mountPanel(edit: (job: LabelJob) => LabelJob) {
    const job = edit(await env.api.labelJob('lb_9e44')), agents = mockAgents(true);
    env.mount(() => <AgentPanel job={job} agents={agents} agentsError={null} retryAgents={noop} choice={new AgentChoice(() => agents)} instructionsError={null} starting={false} startError={null} lost={false} onsaveinstructions={noop} onstart={noop} onagain={noop} onstop={noop} onedit={noop} />);
  }

  it('shows failed-run usage, wraps long model ids, and renders LabelTile chips', async () => {
    const usage: LabelUsage = { calls: 2, input_tokens: 1_200, cached_input_tokens: 0, output_tokens: 200, cost_usd: 0.024 };
    await mountPanel((job) => ({ ...job, run: { ...job.run!, error: 'You have hit your usage limit', hint: null, usage }, usage }));
    expect([env.target.querySelector('[role="alert"]')?.textContent, !!button('Try again', env.target), env.target.textContent]).toEqual([
      expect.stringMatching(/Claude Code stopped.*usage limit/), true, expect.stringMatching(/Last run[\s\S]*2 calls.*1\.2k tokens in.*200 out.*\$0\.02/),
    ]);
    await mountPanel((job) => ({ ...job, status: 'running' as const, run: { ...job.run!, model: ARN, outcome: null, finished: null, error: null, hint: null } }));
    const item = qa<HTMLElement>('.ui-meta > *', env.target).find((e) => e.textContent?.trim() === ARN);
    expect([item?.classList.contains('model'), item?.closest('.truncate, [title]')]).toEqual([true, null]);

    const img = (o: Partial<LabelImage>) => makeLabelImage({ status: 'labeled', boxes: [{ class: 0, x1: 1, y1: 1, x2: 9, y2: 9 }], source: 'agent', ...o });
    hub.api = { labelImageUrl: async () => 'data:,' } as unknown as Api;
    for (const [o, marks] of [[{}, []], [{ reviewed: true }, ['Reviewed']], [{ source: 'manual', reviewed: true }, ['Edited', 'Reviewed']]] as Array<[Partial<LabelImage>, string[]]>) {
      env.mount(() => <LabelTile img={img(o)} jobId="lb_1" classes={['bolt']} boxes density="m" />);
      expect(qa('.mark', env.target).map((m) => m.textContent?.trim())).toEqual(marks);
    }
    env.mount(() => <LabelTile img={img({ status: 'labeling' })} jobId="lb_1" classes={['bolt']} boxes density="m" />);
    expect(env.target.querySelector('.mark.live .dot')).not.toBeNull();
  });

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

  it('virtualizes ImagesArea tiles, reuses DOM nodes across shifts, cancels offscreen img src, and reports UploadIncomplete', async () => {
    const strip = Element.prototype.removeAttribute, stripped: Element[] = [], shown = () => qa<HTMLImageElement>('.tile img', env.target);
    vi.spyOn(Element.prototype, 'removeAttribute').mockImplementation(function (this: Element, name) { if (name === 'src' && !this.isConnected) stripped.push(this); strip.call(this, name); });
    const { images, urls, scroll } = await mountGrid(), made = urls.mock.calls.length, kept = env.target.querySelector('[data-i="8"] .tile');
    const first = await until(() => shown().length === 28 && shown(), 'first 28');
    await scroll(-3 * 154);
    expect([env.target.querySelectorAll('.cell').length, urls.mock.calls.length, env.target.querySelector('[data-i="8"] .tile')]).toEqual([36, made + 12, kept]);
    images.set(images.peek().map((im, i) => (i === 5 ? { ...im, status: 'labeling' } : im))); flushSync();
    expect([env.target.querySelector('[data-i="5"] .mark.live')?.textContent, env.target.querySelector('[data-i="8"] .tile')]).toEqual(['Labeling', kept]);
    await scroll(-20 * 154); await until(() => shown().length > 0 && !shown().includes(first[0]!), 'scrolled down');
    expect([first.every((im) => im.getAttribute('src') === ''), stripped]).toEqual([true, []]);
    env.unmount();

    const sofar: LabelImagesAdded = { added: [makeLabelImage({ id: '1', file: '1.jpg' }), makeLabelImage({ id: '2', file: '2.jpg' })], skipped: [{ file: 'notes.txt', reason: 'not a readable image' }], job: { id: 'lb_1', counts: { images: 2 } } as LabelJob };
    hub.api = { addLabelImages: async () => Promise.reject(new UploadIncomplete(sofar, 50, new ApiError(413, 'payload_too_large', 'the request is too large'))) } as unknown as Api;
    const put = vi.fn(), uploads = new Uploads(() => 'lb_1', { mark: () => 7, act: async (call: () => Promise<LabelJob>) => call(), put } as unknown as LiveLabelJob);
    await uploads.files([new File(['x'], 'a.jpg')]);
    env.open(UploadStatus, { uploads });
    expect([put.mock.calls[0], uploads.error instanceof UploadIncomplete, env.target.textContent ?? '']).toEqual([[sofar.added, 7], true, expect.stringMatching(/2 added[\s\S]*1 skipped[\s\S]*50 files were not sent/i)]);
  });
});

describe('Labeling dialogs (JobDialog, AddImagesDialog, DatasetDialog)', () => {
  it('validates, preserves draft on reopen, caps pasted classes, creates/edits jobs, and cleans folder paths', async () => {
    env.open(JobDialog, { open: true });
    expect([undescribedFields(document), submitBtn().disabled, why(submitBtn())]).toEqual([[], true, 'Enter a name']);
    typeInput(nameInput(), 'street'); expect(why(submitBtn())).toBe('Add at least one class');
    typeInput(classesInput(), 'car, Car'); submitForm();
    expect([document.querySelector('[role="alert"]')?.textContent, why(submitBtn())]).toEqual([expect.stringMatching(/listed twice/), 'Fix the classes first']);

    env.resetSubcase(); const props = deep<JobDialogProps>({ open: true }); env.open(JobDialog, props);
    typeInput(nameInput(), 'street'); typeInput(classesInput(), Array.from({ length: 82 }, (_, i) => `c${i + 1}`).join(', ')); pressKey('Enter', {}, classesInput());
    expect([qa('.chip').length, why(classesInput())]).toEqual([80, 'Only 80 classes fit: c81 and c82 were not added.']);
    reopenDialog(props); expect(nameInput().value).toBe('street');

    env.resetSubcase(); const go = vi.spyOn(router, 'go').mockImplementation(noop); env.open(JobDialog, { open: true });
    typeInput(nameInput(), 'street'); typeInput(classesInput(), 'car, person'); typeInput(q('textarea'), 'Label every car.'); submitForm();
    await vi.waitFor(() => expect(go).toHaveBeenCalled());
    expect([go.mock.calls[0]![0], toast.items[0]?.detail]).toEqual([expect.stringMatching(/^\/datasets\/label\/lb_/), 'street · 2 classes']);

    const j = await hub.api.labelJob('lb_7c21'), saved: unknown[] = [];
    const eProps = deep<JobDialogProps>({ open: true, job: j, hasBoxes: true, onsave: async (c) => void saved.push(c) });
    env.open(JobDialog, eProps);
    expect(qa('dialog[open] button[aria-label^="Remove"]').length).toBe(0);
    typeInput(nameInput(), 'bins-renamed'); eProps.job = { ...j, classes: ['hex bolt', ...j.classes.slice(1)] }; flushSync();
    q<HTMLFormElement>('dialog[open] form').requestSubmit(); await settle();
    expect(saved).toEqual([{ name: 'bins-renamed', expect: { name: j.name } }]);
    const eProps2 = deep<JobDialogProps>({ open: true, job: j, onsave: async () => {} }); env.open(JobDialog, eProps2);
    typeInput(nameInput(), 'bins-local'); eProps2.job = { ...j, name: 'renamed-elsewhere' }; flushSync();
    expect([document.querySelector('dialog[open] .elsewhere')?.textContent, submitBtn().disabled]).toEqual([expect.stringMatching(/Changed elsewhere/), true]);

    const folderTab = (answer: LabelImagesAdded | null = null) => {
      const folder = vi.fn(async (_p: string) => answer);
      env.open(AddImagesDialog, { open: true, tab: 'folder', uploads: { folder } as unknown as Uploads, onbrowse: noop });
      return { folder, input: q<HTMLInputElement>('dialog[open] input'), submit: () => click(submitBtn()) };
    };
    const f1 = folderTab(); typeInput(f1.input, '  "D:\\photos\\unlabeled cells"  '); f1.submit();
    await vi.waitFor(() => expect(f1.folder).toHaveBeenCalledWith('D:\\photos\\unlabeled cells'));
    const f2 = folderTab({ added: [], skipped: [{ file: 'D:/scans', reason: 'no JPEG images' }], job: {} as LabelJob });
    typeInput(f2.input, 'D:/scans'); f2.submit();
    await until(() => document.querySelector('dialog[open] .nothing')?.textContent?.includes('Nothing was added'), 'nothing banner');
    const f3 = folderTab(); typeInput(f3.input, "'photos'"); f3.submit();
    expect([f3.folder.mock.calls.length, Boolean(document.querySelector('dialog[open] .field.invalid'))]).toEqual([0, true]);
  });

  it('creates datasets with unique default names, preserves user edits across live updates, and guards pending/stale submits', async () => {
    const named = (...names: string[]) => names.map((name) => ({ name }) as Dataset);
    const job = await hub.api.labelJob('lb_51d0'), oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job, oncreated });
    expect([undescribedFields(document), nameInput().value]).toEqual([[], 'fasteners-review']);
    submitForm(); await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());

    env.resetSubcase();
    vi.spyOn(hub.api, 'datasets').mockResolvedValue(named('Fasteners-review', 'fasteners-review-2', 'bccd'));
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: noop });
    await until(() => nameInput().value === 'fasteners-review-3', 'unique default');
    typeInput(nameInput(), 'bccd'); expect(text()).toMatch(/A dataset named bccd exists/);

    env.resetSubcase();
    const gate = deferred<Dataset[]>(), create = vi.spyOn(hub.api, 'createLabelDataset'), created2 = vi.fn();
    vi.spyOn(hub.api, 'datasets').mockReturnValue(gate.promise);
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: created2 });
    submitForm(); await Promise.resolve(); expect(create).not.toHaveBeenCalled();
    gate.resolve(named('fasteners-review')); await vi.waitFor(() => expect(created2).toHaveBeenCalled());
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
    reopenDialog(props); submitForm(); env.unmount(); answers[2]!(named()); await tick();
    expect(createStale).toHaveBeenCalledTimes(1);

    const dProps = deep<DatasetDialogProps>({ open: true, job, oncreated: noop });
    env.open(DatasetDialog, dProps); typeInput(nameInput(), 'my-set');
    dProps.job = { ...job, counts: { ...job.counts, labeled: job.counts.labeled - 1, pending: job.counts.pending + 1 } }; flushSync();
    expect(nameInput().value).toBe('my-set');
  });
});

describe('LabelJob page states, LabelJobs list/?new=1, and dataset-presence tracking', () => {
  const primaries = () => qa('.btn.primary').filter((b) => !b.closest('dialog:not([open])'));
  const dialogOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New labeling job'));

  it('reconciles competing instructions and steps through class+review filter intersections', async () => {
    vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
    await openJobPage(env, '/datasets/label/lb_7c21');
    const field = () => q<HTMLTextAreaElement>('textarea[id$="-instructions"]', env.target);
    const original = (await env.api.labelJob('lb_7c21')).instructions;
    field().focus(); typeInput(field(), 'My draft');
    await env.api.updateLabelJob('lb_7c21', { instructions: 'A newer value' });
    const edits = vi.spyOn(env.api, 'updateLabelJob'); field().blur();
    await until(() => button('Edit my draft'), 'conflict choices');
    expect([edits.mock.calls[0], q('.saved-copy', env.target).textContent]).toEqual([['lb_7c21', { instructions: 'My draft', expect: { instructions: original } }], 'A newer value']);
    click(button('Edit my draft')!); typeInput(field(), 'Combined instructions'); field().blur();
    await until(() => edits.mock.calls.length === 2, 'resolved save');
    expect((await env.api.labelJob('lb_7c21')).instructions).toBe('Combined instructions');

    env.resetSubcase();
    const job = (await env.api.labelJobs())[0]!;
    const imgs = (await env.api.labelImages(job.id, { limit: 4 })).images.slice(0, 4).map((im, i) => ({
      ...im, status: 'labeled' as const, reviewed: i === 2, boxes: [{ class: i === 1 ? 1 : 0, x1: 10, y1: 10, x2: 40, y2: 40 }],
    }));
    vi.spyOn(env.api, 'labelJob').mockResolvedValue({ ...job, run: null, classes: ['bolt', 'nut', 'washer'] });
    vi.spyOn(env.api, 'labelImages').mockResolvedValue({ images: imgs, total: imgs.length });
    vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
    await openEditor(env, imgs[0]!.id, job.id, '&show=review&class=0');
    click(byAria('Next image')); await until(() => router.route.query.get('image') === imgs[3]!.id, 'next bolt');
    expect(byAria('Next image').disabled).toBe(true);
    goRoute(`/datasets/label/${job.id}?show=review&class=0&image=${imgs[1]!.id}`);
    pressKey('j'); await until(() => router.route.query.get('image') === imgs[0]!.id, 'step from outside');
    goRoute(`/datasets/label/${job.id}?class=2`);
    await until(() => text().includes('No images have a “washer” box.'), 'empty class');
    click(button('Show all')); await until(() => !router.route.query.has('class'), 'cleared');
  });

  it('renders job states, recovers stream-before-images error, and keeps filter empty-state copy truthful', async () => {
    await openJobPage(env, '/datasets/label/lb_7c21');
    expect([primaries().length, button('Create dataset')?.disabled, q('.work').classList.contains('review-first')]).toEqual([1, true, false]);
    click(button('Label 40 images'));
    await until(() => /^Claude Code is working on the first images · \d+s$/.test(document.querySelector('.p-wait')?.textContent ?? ''), 'wait line');

    env.resetSubcase(); await openJobPage(env, '/datasets/label/lb_3f9a');
    expect([!!button('Stop'), primaries().length]).toEqual([true, 0]);
    env.resetSubcase(); await openJobPage(env, '/datasets/label/lb_51d0');
    expect([button('Create dataset')?.className, q('.work').classList.contains('review-first')]).toEqual([expect.stringMatching(/primary/), true]);
    env.resetSubcase(); await openJobPage(env, '/datasets/label/lb_9e44');
    expect(q('[role="alert"]').textContent).toMatch(/Claude Code stopped.*Not logged in/);
    env.resetSubcase(); await openJobPage(env, '/datasets/label/lb_7c21', 'no-labeling');
    expect(text()).toMatch(/This server cannot label images/);
    await openJobPage(env, '/datasets/label/lb_none', 'normal');
    expect(text()).toMatch(/Labeling job not found/);

    env.resetSubcase();
    let heard = false, fail = true;
    const api = new MockApi('normal', 0), events = api.labelEvents.bind(api), images = api.labelImages.bind(api);
    vi.spyOn(api, 'labelEvents').mockImplementation((id, h) => events(id, { ...h, job: (j) => ((heard = true), h.job?.(j)) }));
    vi.spyOn(api, 'labelImages').mockImplementation(async (...a) => {
      if (!fail) return images(...a);
      await vi.waitFor(() => expect(heard).toBe(true));
      throw new ApiError(200, 'bad_response', 'bad');
    });
    hub.api = api; router.route = parse('#/datasets/label/lb_7c21'); env.open(LabelJobPage);
    await until(() => /Could not load this labeling job/.test(text()), 'load error');
    fail = false; click(button(/Retry|Try again/)); await until(() => button('Label 40 images'), 'recovered');
  });

  it('lists/filters jobs, handles ?new=1/connecting guards, and announces filter/nav live regions', async () => {
    router.route = parse('#/datasets/label'); env.open(LabelJobs);
    await until(() => qa('tr[data-row]').length === 4, '4 job rows');
    const status = (root = env.target) => q<HTMLElement>('[data-filter-status]', root);
    const failed = qa<HTMLButtonElement>('[role="radio"]').find((b) => b.textContent?.startsWith('Failed'));
    click(failed); expect([qa('tr[data-row]').length, status().textContent]).toEqual([1, expect.stringMatching(/^Showing 1 of 4/)]);
    const search = q<HTMLInputElement>('input[type="search"]', env.target); typeInput(search, 'no-match-xyz');
    click(button('Clear filters', env.target)); await Promise.resolve(); flushSync();
    expect([status().textContent, document.activeElement]).toEqual([expect.stringMatching(/^Cleared labeling job filters/), search]);

    history.replaceState(null, '', '#/datasets/label'); router.route = parse('#/datasets/label'); env.open(LabelJobs);
    goRoute('/datasets/label?new=1'); expect(dialogOpen()).toBe(true);
    hub.mode = 'connecting'; flushSync(); expect(dialogOpen()).toBe(false);
    goRoute('/datasets/label?new=1'); expect([dialogOpen(), location.hash]).toEqual([false, '#/datasets/label?new=1']);
    hub.mode = 'mock'; flushSync(); expect([dialogOpen(), location.hash]).toEqual([true, '#/datasets/label']);

    for (const [features, opens] of [[[LABEL_FEATURE], true], [['queue_control'], false]] as const) {
      env.resetSubcase(opens ? 'normal' : 'no-labeling'); hub.features = features;
      history.replaceState(null, '', '#/datasets/label?new=1'); router.route = parse('#/datasets/label?new=1'); env.open(LabelJobs);
      expect([dialogOpen(), location.hash]).toEqual([opens, '#/datasets/label']);
    }

    const show = signal<Show>('all');
    const imgs = signal<LabelImage[]>([makeLabelImage({ id: 'i1', file: 'a.jpg', status: 'pending' }), makeLabelImage({ id: 'i2', file: 'b.jpg', status: 'labeled', source: 'agent' })]);
    const uploads = { progress: null, result: null, error: null, files: async () => {}, dismiss: noop } as unknown as Uploads;
    env.mount(() => <ImagesArea jobId="lb_1" classes={['bolt']} images={imgs.get()} show={show.get()} uploads={uploads} onshow={(s) => show.set(s)} onopen={noop} onbrowse={noop} onadd={noop} />);
    show.set('review'); flushSync(); expect(status().textContent).toBe('Showing 1 of 2 images.');

    const imageId = signal<string | null>('i1');
    const live = { get images() { return imgs.get(); }, inFlight: [], running: true, note: noop, replaceImage: noop } as unknown as LiveLabelJob;
    env.mount(() => <Editor live={live} job={(env.api as MockApi) && ({ id: 'lb_1', name: 'j', classes: ['bolt'], counts: { images: 2, pending: 1, labeled: 1, failed: 0, boxes: 0 }, status: 'idle', run: null, usage: { calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null }, created: '', instructions: '', dataset_id: null })} images={imgs.get()} imageId={imageId.get()} choice={new AgentChoice(() => [])} onnavigate={(id) => imageId.set(id)} />);
    imageId.set('i2'); flushSync(); expect(q<HTMLElement>('[data-nav-status]', env.target).textContent?.trim()).toBe('b.jpg, 2 of 2');
  });

  it('tracks dataset presence across removal, cross-tab creation, and 503 outages without polling empty jobs', async () => {
    const made = () => env.target.querySelector('[data-made]'), madeLink = () => made()?.querySelector('a[href^="#/datasets/"]') ?? null;
    const loaded = () => !!env.target.querySelector('h1') && !env.target.querySelector('[aria-busy="true"][aria-label="Loading labeling job"]');
    const wait = async (holds: () => boolean, step = 10) => {
      for (let i = 0; i < 6000; i++) { flushSync(); if (holds()) return; if (vi.isFakeTimers()) await vi.advanceTimersByTimeAsync(step); else await new Promise((r) => setTimeout(r, step)); }
      throw new Error('timed out waiting for dataset presence');
    };
    const open = async (ready: () => boolean, job = 'lb_51d0') => { router.route = parse(`#/datasets/label/${job}`); env.open(LabelJobPage); await wait(ready); };

    const ds = await env.api.createLabelDataset('lb_51d0', {}); await env.api.deleteDataset(ds.id);
    await open(() => !!made()?.textContent?.includes('removed'));
    expect([made()?.textContent, madeLink()]).toEqual(['made a dataset, since removed from FOLO', null]);

    const ds2 = await env.api.createLabelDataset('lb_51d0', {});
    env.unmount(); vi.useFakeTimers();
    try {
      const real = env.api.datasets.bind(env.api); let good = Infinity;
      const reads = vi.spyOn(env.api, 'datasets').mockImplementation(async () => { if (reads.mock.calls.length > good) throw new ApiError(503, 'unavailable', 'busy'); return real(); });
      await open(() => !!madeLink()); await env.api.deleteDataset(ds2.id); good = reads.mock.calls.length + 1;
      await tickFake(5000); await wait(() => !!made()?.textContent?.includes('removed'));
      await tickFake(5000); expect([reads.mock.calls.length > good, made()?.textContent, madeLink()]).toEqual([true, 'made a dataset, since removed from FOLO', null]);

      env.unmount(); reads.mockRestore();
      const reads2 = vi.spyOn(env.api, 'datasets');
      await open(loaded, 'lb_7c21'); const atLoad = reads2.mock.calls.length;
      await tickFake(15_000); expect([made(), reads2.mock.calls.length]).toEqual([null, atLoad]);
    } finally { vi.useRealTimers(); }
  });
});
