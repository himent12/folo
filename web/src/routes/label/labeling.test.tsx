// @vitest-environment happy-dom
// Labeling dialogs (JobDialog, AddImagesDialog, DatasetDialog), LabelJob states, and LabelJobs list/?new=1 integration tests.
import { deep, flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset, LabelImagesAdded, LabelJob } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';
import { parse, router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';
import LabelJobs from '../LabelJobs';
import AddImagesDialog from './AddImagesDialog';
import DatasetDialog, { type DatasetDialogProps } from './DatasetDialog';
import { emptyFilterDescription } from './ImagesArea';
import JobDialog, { type JobDialogProps } from './JobDialog';
import { whyNothingAdded, type Uploads } from './UploadStatus';
import { button, click, deferred, openJobPage, pressKey, q, qa, submitForm, tick, typeInput, until, useLabelDom } from './testHelpers';

const env = useLabelDom();
const submitBtn = () => q<HTMLButtonElement>('dialog[open] button[type="submit"]');
const why = (b: HTMLElement) => document.getElementById(b.getAttribute('aria-describedby') ?? '')?.textContent;
const text = () => document.body.textContent ?? '';
const nameInput = () => q<HTMLInputElement>('input[id$="-name"]');

describe('New & Edit labeling job', () => {
  it('describes every control, and keeps Create disabled, saying why, until it has a name and a class', () => {
    env.open(JobDialog, { open: true });
    expect(undescribedFields(document)).toEqual([]);
    expect(submitBtn().disabled).toBe(true);
    expect(why(submitBtn())).toBe('Enter a name');
    typeInput(nameInput(), 'street');
    expect(why(submitBtn())).toBe('Add at least one class');
    typeInput(q('input[id$="-classes"]'), 'car');
    expect(submitBtn().disabled).toBe(false);
  });

  it('says what is wrong with the classes and gates Create on it', () => {
    env.open(JobDialog, { open: true });
    typeInput(nameInput(), 'street');
    typeInput(q('input[id$="-classes"]'), 'car, Car');
    submitForm();
    expect(document.querySelector('[role="alert"]')?.textContent).toMatch(/listed twice/);
    expect(why(submitBtn())).toBe('Fix the classes first');
  });

  it('focuses Name on open, and keeps what was typed when it is closed and opened again', async () => {
    const props = deep<JobDialogProps>({ open: true });
    env.open(JobDialog, props);
    await vi.waitFor(() => expect(document.activeElement?.id).toMatch(/-name$/));
    typeInput(nameInput(), 'street');
    typeInput(q('input[id$="-classes"]'), 'car, person');
    typeInput(q('textarea'), 'Every car.');
    props.open = false;
    flushSync();
    props.open = true;
    flushSync();
    expect(nameInput().value).toBe('street');
    expect(q<HTMLInputElement>('input[id$="-classes"]').value).toBe('car, person');
    expect(q<HTMLTextAreaElement>('textarea').value).toBe('Every car.');
  });

  it('says which pasted classes did not fit under the limit', () => {
    env.open(JobDialog, { open: true });
    const input = q<HTMLInputElement>('input[id$="-classes"]');
    typeInput(input, Array.from({ length: 82 }, (_, i) => `c${i + 1}`).join(', '));
    pressKey('Enter', {}, input);
    expect(qa('.chip')).toHaveLength(80);
    expect(why(input)).toBe('Only 80 classes fit: c81 and c82 were not added.');
  });

  it('creates the job and opens its page', async () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(JobDialog, { open: true });
    typeInput(nameInput(), 'street');
    typeInput(q('input[id$="-classes"]'), 'car, person');
    typeInput(q('textarea'), 'Label every car and person.');
    submitForm();
    await vi.waitFor(() => expect(go).toHaveBeenCalled());
    expect(go.mock.calls[0]![0]).toMatch(/^\/datasets\/label\/lb_/);
    expect(toast.items[0]?.detail).toBe('street · 2 classes');
    expect((await hub.api.labelJobs())[0]).toMatchObject({ name: 'street', classes: ['car', 'person'], instructions: 'Label every car and person.' });
  });

  it('edits a job with boxes by renaming and adding classes, never removing one, and says why', async () => {
    const job = await hub.api.labelJob('lb_51d0');
    env.open(JobDialog, { open: true, job, hasBoxes: true, onsave: async () => {} });
    expect(text()).toMatch(/rename a class or add one, not remove one/);
    expect(qa('dialog[open] button[aria-label^="Remove"]')).toHaveLength(0);
    expect(qa('dialog[open] input[aria-label^="Class"]')).toHaveLength(4);
  });
});

describe('Add images › Server folder', () => {
  function folderTab(answer: LabelImagesAdded | null = null) {
    const folder = vi.fn(async (_path: string) => answer);
    env.open(AddImagesDialog, { open: true, tab: 'folder', uploads: { folder } as unknown as Uploads, onbrowse: () => {} });
    return { folder, input: q<HTMLInputElement>('dialog[open] input'), submit: () => click(submitBtn()) };
  }

  it('sends a path pasted with quotes and spaces around without them', async () => {
    const { folder, input, submit } = folderTab();
    typeInput(input, '  "D:\\photos\\unlabeled cells"  ');
    submit();
    await vi.waitFor(() => expect(folder).toHaveBeenCalledWith('D:\\photos\\unlabeled cells'));
  });

  it('stays open and says why when the folder added nothing', async () => {
    const reason = 'no JPEG, PNG, BMP or WebP images in this folder or its subfolders (it has .tif files)';
    const { input, submit } = folderTab({ added: [], skipped: [{ file: 'D:/scans', reason }], job: {} as LabelJob });
    typeInput(input, 'D:/scans');
    submit();
    await until(() => document.querySelector('dialog[open] .nothing')?.textContent === `Nothing was added${reason.replace('no', 'No')}.`, 'nothing banner');
    expect(whyNothingAdded([1, 2, 3].map((i) => ({ file: `${i}.png`, reason: i < 3 ? 'the job already has this file' : 'not a readable image' })))).toBe(
      '2 files: the job already has them; 1 file: not a readable image.',
    );
  });

  it('says a relative path is not a full one, and sends nothing', () => {
    const { folder, input, submit } = folderTab();
    typeInput(input, "'photos'");
    submit();
    expect(folder).not.toHaveBeenCalled();
    expect(document.querySelector('dialog[open] .field.invalid')?.textContent).toMatch(/Give the full path, such as D:\/photos/);
    typeInput(input, '/srv/photos');
    expect(document.querySelector('dialog[open] .field.invalid')).toBeNull();
  });
});

describe('Create dataset & duplicates (studio-label F7)', () => {
  const named = (...names: string[]) => names.map((name) => ({ name }) as Dataset);

  it('says what goes in and what is left out, and makes the dataset', async () => {
    const job = await hub.api.labelJob('lb_51d0');
    const oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job, oncreated });
    expect(undescribedFields(document)).toEqual([]);
    expect(nameInput().value).toBe('fasteners-review');
    expect(text()).toMatch(/36 images with labels, \d+ boxes\./);
    expect(text()).toMatch(/About 29 images to train on and 7 images to check the model with/);
    submitForm();
    await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(oncreated.mock.calls[0]![0]).toMatchObject({ name: 'fasteners-review', classes: ['bolt', 'nut', 'washer', 'screw'] });
  });

  it('leaves out the images without labels, says so, and offers a valid name', async () => {
    const job = { ...(await hub.api.labelJob('lb_9e44')), name: 'parts bench!' } as LabelJob;
    env.open(DatasetDialog, { open: true, job, oncreated: () => {} });
    expect(text()).toMatch(/8 images with labels, \d+ boxes\. 16 images without labels are left out\./);
    expect(nameInput().value).toBe('parts-bench');
  });

  it('defaults to a name no dataset has yet, and says so when the name typed is taken', async () => {
    vi.spyOn(hub.api, 'datasets').mockResolvedValue(named('Fasteners-review', 'fasteners-review-2', 'bccd'));
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: () => {} });
    await until(() => nameInput().value === 'fasteners-review-3', 'unique default');
    expect(text()).not.toMatch(/exists/);
    typeInput(nameInput(), 'bccd');
    expect(text()).toMatch(/A dataset named bccd exists\. This makes another one beside it; that one, and the runs trained on it, stay as they are\./);
  });

  it.each([
    ['a name typed before the datasets are known', ['my-set'], 'my-set', ['fasteners-review', 'my-set']],
    ['a name edited back to the default before the datasets are known', ['other', 'fasteners-review'], 'fasteners-review', ['fasteners-review']],
  ])('keeps %s', async (_, edits, expected, existing) => {
    const gate = deferred<Dataset[]>();
    vi.spyOn(hub.api, 'datasets').mockReturnValue(gate.promise);
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: () => {} });
    for (const v of edits) typeInput(nameInput(), v);
    gate.resolve(named(...existing));
    await until(() => text().includes(`A dataset named ${expected} exists`), 'exists notice');
    expect(nameInput().value).toBe(expected);
  });

  it('waits for the datasets before it sends a default, so a quick Create never makes the duplicate', async () => {
    const gate = deferred<Dataset[]>();
    vi.spyOn(hub.api, 'datasets').mockReturnValue(gate.promise);
    const create = vi.spyOn(hub.api, 'createLabelDataset');
    const oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job: await hub.api.labelJob('lb_51d0'), oncreated });
    submitForm();
    await Promise.resolve();
    expect(create).not.toHaveBeenCalled();
    gate.resolve(named('fasteners-review'));
    await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(create.mock.calls[0]![1]).toMatchObject({ name: 'fasteners-review-2' });
  });

  it('sends nothing for a submit still waiting when the page goes, and a stale one leaves the next opening alone', async () => {
    const answers: ((d: Dataset[]) => void)[] = [];
    vi.spyOn(hub.api, 'datasets').mockImplementation(() => new Promise((r) => answers.push(r)));
    const create = vi.spyOn(hub.api, 'createLabelDataset').mockReturnValue(new Promise(() => {}));
    const props = deep<DatasetDialogProps>({ open: true, job: await hub.api.labelJob('lb_51d0'), oncreated: () => {} });
    env.open(DatasetDialog, props);
    const reopen = () => ((props.open = false), flushSync(), (props.open = true), flushSync());
    submitForm();
    reopen();
    submitForm();
    answers[1]!(named());
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    answers[0]!(named());
    await tick();
    flushSync();
    expect(submitBtn().disabled || submitBtn().getAttribute('aria-busy') === 'true').toBe(true);
    reopen();
    submitForm();
    env.unmount();
    answers[2]!(named());
    await tick();
    expect(create).toHaveBeenCalledTimes(1);
  });
});

describe('the dialogs while the job changes', () => {
  it("Create dataset keeps what was typed when the job moves on while it is open (a run's progress)", async () => {
    const job = await hub.api.labelJob('lb_51d0');
    const props = deep<DatasetDialogProps>({ open: true, job, oncreated: () => {} });
    env.open(DatasetDialog, props);
    typeInput(nameInput(), 'my-set');
    click(q<HTMLButtonElement>('dialog[open] [role="radio"]:not([aria-checked="true"])'));
    const share = q('dialog[open] [role="radio"][aria-checked="true"]').textContent;
    props.job = { ...job, counts: { ...job.counts, labeled: job.counts.labeled - 1, pending: job.counts.pending + 1 } };
    flushSync();
    expect(nameInput().value).toBe('my-set');
    expect(q('dialog[open] [role="radio"][aria-checked="true"]').textContent).toBe(share);
    props.open = false;
    flushSync();
    props.open = true;
    flushSync();
    expect(nameInput().value).toBe('fasteners-review');
  });

  it('Edit job keeps the edits when the job changes while it is open (an upload finishing)', async () => {
    const job = await hub.api.labelJob('lb_7c21');
    const props = deep<JobDialogProps>({ open: true, job, onsave: async () => {} });
    env.open(JobDialog, props);
    typeInput(nameInput(), 'bins-renamed');
    typeInput(q('dialog[open] input[aria-label="Class 1"]'), 'hex bolt');
    props.job = { ...job, counts: { ...job.counts, images: job.counts.images + 50, pending: job.counts.pending + 50 } };
    flushSync();
    expect(nameInput().value).toBe('bins-renamed');
    expect(q<HTMLInputElement>('dialog[open] input[aria-label="Class 1"]').value).toBe('hex bolt');
  });

  it('Edit job follows untouched fields from another tab and warns on conflicting edited fields', async () => {
    const job = await hub.api.labelJob('lb_7c21');
    const saved: { name: string; classes: string[] }[] = [];
    const props = deep<JobDialogProps>({ open: true, job, onsave: async (c) => void saved.push(c) });
    env.open(JobDialog, props);
    typeInput(nameInput(), 'bins-renamed');
    const renamed = ['hex bolt', ...job.classes.slice(1)];
    props.job = { ...job, classes: renamed };
    flushSync();
    expect(q<HTMLInputElement>('dialog[open] input[aria-label="Class 1"]').value).toBe('hex bolt');
    expect(document.querySelector('dialog[open] .elsewhere')).toBeNull();
    q<HTMLFormElement>('dialog[open] form').requestSubmit();
    await tick();
    flushSync();
    expect(saved).toEqual([{ name: 'bins-renamed', classes: renamed }]);

    // Reopen fresh dialog and verify conflict notice when another tab edits the same field we changed.
    const props2 = deep<JobDialogProps>({ open: true, job, onsave: async () => {} });
    env.open(JobDialog, props2);
    typeInput(nameInput(), 'bins-local');
    props2.job = { ...job, name: 'renamed-elsewhere' };
    flushSync();
    expect(nameInput().value).toBe('bins-local');
    expect(document.querySelector('dialog[open] .elsewhere')?.textContent).toMatch(/Changed elsewhere while you edited/);
  });
});

describe('the job page', () => {
  const primaries = () => qa('.btn.primary').filter((b) => !b.closest('dialog:not([open])'));

  it('with images to label: the one primary is Label N images, and starting shows waiting line', async () => {
    await openJobPage(env, '/datasets/label/lb_7c21');
    expect(q('textarea').getAttribute('placeholder')).toBe('None: the agent goes by the class names alone.');
    expect(button('Label 40 images')?.className).toMatch(/primary/);
    expect(primaries()).toHaveLength(1);
    expect(button('Create dataset')?.disabled).toBe(true);
    expect(text()).toMatch(/Create dataset: label an image first/);
    expect(q('.work').classList.contains('review-first')).toBe(false);

    click(button('Label 40 images'));
    await until(() => /^Claude Code is working on the first images · \d+s$/.test(document.querySelector('.p-wait')?.textContent ?? ''), 'wait line');
  });

  it('while an agent labels: progress and Stop, no primary', async () => {
    await openJobPage(env, '/datasets/label/lb_3f9a');
    expect(text()).toMatch(/\d+ of 96 images labeled/);
    expect(button('Stop')).toBeTruthy();
    expect(primaries()).toHaveLength(0);
  });

  it('with every image labeled: Create dataset is the primary, Label all again asks first', async () => {
    await openJobPage(env, '/datasets/label/lb_51d0');
    expect(button('Create dataset')?.className).toMatch(/primary/);
    expect(primaries()).toHaveLength(1);
    expect(text()).toMatch(/Tokens and cost as reported by the agent/);
    expect(button('Label all again')).toBeTruthy();
    expect(q('.work').classList.contains('review-first')).toBe(true);
    await until(() => /22 of 36 reviewed/.test(text()), 'reviewed count');
    expect(qa('[role="radio"]').map((r) => r.textContent?.trim())).toEqual(expect.arrayContaining(['To review14', 'Reviewed22']));
  });

  it('after a failed run: its cause, the fix and Try again', async () => {
    await openJobPage(env, '/datasets/label/lb_9e44');
    expect(q('[role="alert"]').textContent).toMatch(/Claude Code stopped.*Not logged in/);
    expect(text()).toMatch(/Sign in to Claude Code/);
    expect(q('.note code').textContent).toBe('claude');
    expect(button('Try again')?.className).toMatch(/primary/);
    expect(q('.work').classList.contains('review-first')).toBe(false);
  });

  it('handles unsupported server and missing job cleanly', async () => {
    await openJobPage(env, '/datasets/label/lb_7c21', 'no-labeling');
    expect(text()).toMatch(/This server cannot label images/);
    expect(document.querySelector('.err')).toBeNull();

    await openJobPage(env, '/datasets/label/lb_none', 'normal');
    expect(text()).toMatch(/Labeling job not found/);
    expect(document.querySelector('a[href="#/datasets/label"]')).toBeTruthy();
  });

  it('when the images fail to load after the stream told of the job: the error and Retry, not an empty job', async () => {
    let heard = false;
    const events = MockApi.prototype.labelEvents;
    vi.spyOn(MockApi.prototype, 'labelEvents').mockImplementation(function (this: MockApi, id, h) {
      return events.call(this, id, { ...h, job: (j) => ((heard = true), h.job?.(j)) });
    });
    const images = MockApi.prototype.labelImages;
    let fail = true;
    vi.spyOn(MockApi.prototype, 'labelImages').mockImplementation(async function (this: MockApi, ...a: Parameters<MockApi['labelImages']>) {
      if (!fail) return images.apply(this, a);
      await vi.waitFor(() => expect(heard).toBe(true));
      throw new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no page of images).');
    });
    hub.api = new MockApi('normal', 0);
    router.route = parse('#/datasets/label/lb_7c21');
    env.open(LabelJobPage);
    await until(() => /Could not load this labeling job/.test(text()), 'load error');
    expect(heard).toBe(true);
    expect(button('Label 40 images')).toBeUndefined();

    fail = false;
    click(button(/Retry|Try again/));
    await until(() => button('Label 40 images'), 'recovered');
    expect(text()).not.toMatch(/Could not load this labeling job/);
  });

  it('keeps filter empty-state copy truthful on an idle unlabeled job, during active labeling, and when failed images remain (R16)', async () => {
    const job = (await env.api.labelJobs())[0]!;
    const imgs = (await env.api.labelImages(job.id, { limit: 10 })).images.slice(0, 4).map((im) => ({
      ...im, status: 'pending' as const, boxes: [], reviewed: false, error: null,
    }));
    const idleJob: LabelJob = { ...job, run: null, counts: { ...job.counts, images: imgs.length, pending: imgs.length, labeled: 0, failed: 0, boxes: 0 } };
    let handlers: Parameters<MockApi['labelEvents']>[1] = {};
    vi.spyOn(env.api, 'labelJob').mockResolvedValue(idleJob);
    vi.spyOn(env.api, 'labelImages').mockResolvedValue({ images: imgs, total: imgs.length });
    vi.spyOn(env.api, 'labelEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));

    router.route = parse(`#/datasets/label/${job.id}`);
    env.open(LabelJobPage);
    const tab = (label: string) => qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]').find((b) => b.textContent?.startsWith(label));
    await until(() => tab('Failed')?.disabled === false, 'filter tabs ready');

    click(tab('Failed'));
    expect(q('.empty .desc').textContent).toBe('No images are currently marked Failed.');
    expect(text()).not.toMatch(/The agent labeled every image it was given/i);

    click(tab('To review'));
    expect(q('.empty .desc').textContent).toMatch(/No labeled images yet/);
    expect(text()).not.toMatch(/Every labeled image is reviewed/i);

    handlers.image?.({ ...imgs[0]!, status: 'labeling' });
    await until(() => q('.empty .desc').textContent === 'No images ready to review. The agent is still labeling images.', 'reactive copy');

    const z = { pending: 0, labeling: 0, review: 0, reviewed: 0, failed: 0 };
    expect(emptyFilterDescription('all', z)).toBe('No images in this job yet.');
    expect(emptyFilterDescription('failed', { ...z, review: 2 })).toBe('No images are currently marked Failed.');
    expect(emptyFilterDescription('review', { ...z, pending: 1, labeling: 1, reviewed: 2 })).toBe('No images ready to review. The agent is still labeling images.');
    expect(emptyFilterDescription('review', { ...z, reviewed: 3 })).toBe('Every labeled image is reviewed.');
    expect(emptyFilterDescription('reviewed', { ...z, review: 2 })).toMatch(/Enter or Looks right/);
    expect(emptyFilterDescription('pending', { ...z, review: 2, failed: 1 })).toMatch(/Check Failed/);
    expect(emptyFilterDescription('pending', { ...z, review: 2, reviewed: 2 })).toBe('Every image has labels.');
  });
});

describe('the job list & ?new=1', () => {
  const dialogOpen = () => qa<HTMLDialogElement>('dialog').some((d) => d.open && d.textContent?.includes('New labeling job'));

  it('lists the jobs with their status words, filters by Failed, and shows empty state when none exist', async () => {
    router.route = parse('#/datasets/label');
    env.open(LabelJobs);
    await until(() => qa('tr[data-row]').length === 4, '4 job rows');
    expect(qa('tr[data-row]').map((r) => r.querySelector('.badge')?.textContent?.trim())).toEqual(['Idle', 'Labeling', 'Idle', 'Last run failed']);
    const failed = qa<HTMLButtonElement>('[role="radiogroup"] button, [role="radio"]').find((b) => b.textContent?.startsWith('Failed'));
    expect(failed?.textContent).toBe('Failed1');
    click(failed);
    expect(qa('tr[data-row]').map((r) => r.querySelector('.badge')?.textContent?.trim())).toEqual(['Last run failed']);

    hub.api = new MockApi('empty', 0);
    env.open(LabelJobs);
    await until(() => /No labeling jobs yet/.test(text()), 'empty state');
  });

  it('counts one image as one image, in the row and under the list', async () => {
    const list = env.api.labelJobs.bind(env.api);
    vi.spyOn(env.api, 'labelJobs').mockImplementation(async () => {
      const [j] = await list();
      return [{ ...j!, counts: { ...j!.counts, images: 1, labeled: 1, pending: 0, failed: 0 } }];
    });
    router.route = parse('#/datasets/label');
    env.open(LabelJobs);
    const foot = await until(() => document.querySelector('.list-foot'), 'footer');
    expect(foot.textContent).toContain('1 image');
    expect(foot.textContent).not.toContain('1 images');
    expect(q('tr[data-row] [role="progressbar"]').getAttribute('aria-label')).toBe('1 of 1 image labeled');
  });

  it('opens the dialog on this page too, and again after it was closed', () => {
    history.replaceState(null, '', '#/datasets/label');
    router.route = parse('#/datasets/label');
    env.open(LabelJobs);
    expect(dialogOpen()).toBe(false);
    router.go('/datasets/label?new=1');
    flushSync();
    expect(dialogOpen()).toBe(true);
    click(q<HTMLButtonElement>('dialog[open] button[aria-label="Close"]'));
    expect(dialogOpen()).toBe(false);
    router.go('/datasets/label?new=1');
    flushSync();
    expect(dialogOpen()).toBe(true);
  });

  it.each([
    ['lists labeling', [LABEL_FEATURE], true],
    ['lists features without labeling', ['queue_control'], false],
    ['lists no features (an older server, the demo)', null, true],
  ] as const)('on a server whose health %s', async (_, features, opens) => {
    if (!opens) hub.api = new MockApi('no-labeling', 0);
    hub.features = features;
    history.replaceState(null, '', '#/datasets/label?new=1');
    router.route = parse('#/datasets/label?new=1');
    env.open(LabelJobs);
    expect(dialogOpen()).toBe(opens);
    expect(location.hash).toBe('#/datasets/label');
    if (!opens) {
      await until(() => /This server cannot label images/.test(text()), 'unsupported');
      expect(dialogOpen()).toBe(false);
    }
  });

  it('suppresses ?new=1 on refused connect, waits through initial handshake, closes on connecting, and blocks JobDialog submission', () => {
    const prevMode = hub.mode;
    env.onCleanup(() => { hub.mode = prevMode; });
    const createSpy = vi.spyOn(hub.api, 'createLabelJob');
    let err: ApiError | null = null;
    vi.spyOn(hub, 'connectError', 'get').mockImplementation(() => err);

    history.replaceState(null, '', '#/datasets/label');
    router.route = parse('#/datasets/label');
    env.open(LabelJobs);
    router.go('/datasets/label?new=1');
    flushSync();
    expect(dialogOpen()).toBe(true);

    hub.mode = 'connecting';
    flushSync();
    expect(dialogOpen()).toBe(false);

    router.go('/datasets/label?new=1');
    flushSync();
    expect(dialogOpen()).toBe(false);
    expect(location.hash).toBe('#/datasets/label?new=1');

    hub.mode = 'mock';
    flushSync();
    expect(dialogOpen()).toBe(true);
    expect(location.hash).toBe('#/datasets/label');

    err = new ApiError(0, 'connect_refused', 'token required');
    hub.mode = 'connecting';
    flushSync();
    expect(dialogOpen()).toBe(false);
    router.go('/datasets/label?new=1');
    flushSync();
    expect(dialogOpen()).toBe(false);
    expect(location.hash).toBe('#/datasets/label');

    env.open(JobDialog, { open: true });
    const inputs = qa<HTMLInputElement>('dialog[open] input');
    typeInput(inputs[0]!, 'street-scenes');
    typeInput(inputs[1]!, 'car');
    expect(submitBtn().disabled).toBe(true);
    expect(why(submitBtn())).toBe('Connecting to server');
    submitForm();
    expect(createSpy).not.toHaveBeenCalled();
  });
});
