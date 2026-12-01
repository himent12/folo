// @vitest-environment happy-dom
// Live regions and Clear filters focus return on LabelJobs, label/ImagesArea, and label/Editor.
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import { MockApi } from '$lib/api/mock';
import type { LabelImage } from '$lib/api/types';
import LabelJobs from './LabelJobs';
import { AgentChoice } from './label/agentChoice';
import Editor from './label/Editor';
import ImagesArea, { type Show } from './label/ImagesArea';
import type { Uploads } from './label/UploadStatus';
import { btn, click, mountView, openRoute, q, qa, setupHub, stubDialogEnv, teardownRoute, typeIn, until } from './routeTestHarness.testing';

let api: MockApi;

beforeEach(() => {
  stubDialogEnv();
  api = setupHub('normal', { bumpEpoch: true });
});
afterEach(teardownRoute);

const makeImg = (over: Partial<LabelImage>): LabelImage =>
  ({ id: 'i1', file: 'a.jpg', width: 640, height: 480, status: 'pending', source: null, reviewed: false, boxes: [], notes: null, ...over }) as LabelImage;

describe('LabelJobs, ImagesArea, and Editor live regions', () => {
  it('announces filter counts in one live region and restores focus to search on Clear filters in LabelJobs', async () => {
    const { target } = openRoute('/datasets/label', () => <LabelJobs />);
    await until(() => qa('tbody tr[data-row]', target).length > 0, 'job rows');
    const status = () => q<HTMLElement>('[data-filter-status]', target)!;
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);

    click(btn(target, /^Idle/));
    expect(status().textContent).toMatch(/^Showing \d+ of \d+ labeling jobs?\.$/);
    const search = typeIn(q<HTMLInputElement>('input[type="search"]', target)!, 'no-match-xyz');
    expect(status().textContent).toMatch(/^Showing 0 of \d+ labeling jobs?\.$/);

    click(btn(target, 'Clear filters'));
    await Promise.resolve();
    flush();
    expect(status().textContent).toMatch(/^Cleared labeling job filters\. Showing all \d+ labeling jobs?\.$/);
    expect(document.activeElement).toBe(search);
  });

  it('announces filtered image counts in ImagesArea and stepping in Editor without firing on background SSE updates', async () => {
    const show = signal<Show>('all');
    const images = signal<LabelImage[]>([
      makeImg({ id: 'i1', file: 'a.jpg', status: 'pending' }),
      makeImg({ id: 'i2', file: 'b.jpg', status: 'labeled', source: 'agent' }),
      makeImg({ id: 'i3', file: 'c.jpg', status: 'labeled', source: 'manual', reviewed: true }),
    ]);
    const uploads = { progress: null, result: null, error: null, files: async () => {}, dismiss: () => {} } as unknown as Uploads;
    const { target, unmount } = mountView(() => (
      <ImagesArea jobId="lj_1" classes={['bolt']} images={images.get()} show={show.get()} uploads={uploads} onshow={(s) => show.set(s)} onopen={() => {}} onbrowse={() => {}} onadd={() => {}} />
    ));
    const status = () => q<HTMLElement>('[data-filter-status]', target)!;
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);
    show.set('review');
    flush();
    expect(status().textContent).toBe('Showing 1 of 3 images.');
    images.set(images.peek().map((im, i) => (i === 0 ? { ...im, status: 'labeled', source: 'agent' } : im)));
    flush();
    expect(status().textContent).toBe('Showing 1 of 3 images.');
    show.set('all');
    flush();
    expect(status().textContent).toBe('Showing all 3 images.');
    unmount();

    const [img1, img2, img3] = ['a', 'b', 'c'].map((f, i) => makeImg({ id: `i${i + 1}`, file: `${f}.jpg`, status: 'labeled', source: 'agent' }));
    const edImages = signal<LabelImage[]>([img1!, img2!]);
    const imageId = signal<string | null>('i1');
    const live = { get images() { return edImages.get(); }, inFlight: [], running: true, note: () => {}, replaceImage: () => {} } as unknown as LiveLabelJob;
    const job = (await api.labelJobs())[0]!;
    const { target: t2 } = mountView(() => (
      <Editor live={live} job={job} images={edImages.get()} imageId={imageId.get()} choice={new AgentChoice(() => [])} onnavigate={(id) => imageId.set(id)} />
    ));
    const [pos, navStatus] = [() => q<HTMLElement>('.pos', t2)!, () => q<HTMLElement>('[data-nav-status]', t2)!];
    expect([pos().getAttribute('aria-live'), pos().textContent?.trim(), navStatus().getAttribute('aria-live'), navStatus().textContent?.trim()]).toEqual([null, '1 of 2', 'polite', '']);
    edImages.set([img1!, img2!, img3!]);
    flush();
    expect([pos().textContent?.trim(), navStatus().textContent?.trim()]).toEqual(['1 of 3', '']);
    imageId.set('i2');
    flush();
    expect(navStatus().textContent?.trim()).toBe('b.jpg, 2 of 3');
  });
});
