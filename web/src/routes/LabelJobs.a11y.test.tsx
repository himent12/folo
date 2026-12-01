// @vitest-environment happy-dom
// Live regions and Clear filters focus return on LabelJobs, label/ImagesArea, and label/Editor.
import { flush, signal } from 'fw';
import { describe, expect, it } from 'vitest';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import type { LabelImage } from '$lib/api/types';
import { router } from '$lib/router';
import LabelJobs from './LabelJobs';
import { AgentChoice } from './label/agentChoice';
import Editor from './label/Editor';
import ImagesArea, { type Show } from './label/ImagesArea';
import { button, click, makeLabelImage, q, qa, typeInput, until, useLabelDom } from './label/testHelpers';
import type { Uploads } from './label/UploadStatus';

const env = useLabelDom({ bumpEpoch: true });

describe('LabelJobs, ImagesArea, and Editor live regions', () => {
  it('announces filter counts in one live region and restores focus to search on Clear filters in LabelJobs', async () => {
    router.go('/datasets/label', { replace: true });
    env.open(LabelJobs);
    await until(() => qa('tbody tr[data-row]', env.target).length > 0, 'job rows');

    const status = () => q<HTMLElement>('[data-filter-status]', env.target);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);

    click(button(/^Idle/, env.target));
    expect(status().textContent).toMatch(/^Showing \d+ of \d+ labeling jobs?\.$/);

    const search = typeInput(q<HTMLInputElement>('input[type="search"]', env.target), 'no-match-xyz');
    expect(status().textContent).toMatch(/^Showing 0 of \d+ labeling jobs?\.$/);

    click(button('Clear filters', env.target));
    await Promise.resolve();
    flush();
    expect(status().textContent).toMatch(/^Cleared labeling job filters\. Showing all \d+ labeling jobs?\.$/);
    expect(document.activeElement).toBe(search);
  });

  it('announces filtered image counts in label/ImagesArea only on filter changes, not on live SSE image updates', () => {
    const show = signal<Show>('all');
    const images = signal<LabelImage[]>([
      makeLabelImage({ id: 'i1', file: 'a.jpg', status: 'pending' }),
      makeLabelImage({ id: 'i2', file: 'b.jpg', status: 'labeled', source: 'agent' }),
      makeLabelImage({ id: 'i3', file: 'c.jpg', status: 'labeled', source: 'manual', reviewed: true }),
    ]);
    const uploads = { progress: null, result: null, error: null, files: async () => {}, dismiss: () => {} } as unknown as Uploads;
    env.mount(() => (
      <ImagesArea jobId="lj_1" classes={['bolt']} images={images.get()} show={show.get()} uploads={uploads} onshow={(s) => show.set(s)} onopen={() => {}} onbrowse={() => {}} onadd={() => {}} />
    ));

    const status = () => q<HTMLElement>('[data-filter-status]', env.target);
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
  });

  it('announces image changes in label/Editor only when stepping, not on background agent image updates', async () => {
    const [img1, img2, img3] = ['a', 'b', 'c'].map((f, i) => makeLabelImage({ id: `i${i + 1}`, file: `${f}.jpg`, status: 'labeled', source: 'agent' }));
    const images = signal<LabelImage[]>([img1!, img2!]);
    const imageId = signal<string | null>('i1');
    const live = { get images() { return images.get(); }, inFlight: [], running: true, note: () => {}, replaceImage: () => {} } as unknown as LiveLabelJob;
    const job = (await env.api.labelJobs())[0]!;
    env.mount(() => (
      <Editor live={live} job={job} images={images.get()} imageId={imageId.get()} choice={new AgentChoice(() => [])} onnavigate={(id) => imageId.set(id)} />
    ));

    const pos = () => q<HTMLElement>('.pos', env.target);
    const navStatus = () => q<HTMLElement>('[data-nav-status]', env.target);
    expect([pos().getAttribute('aria-live'), pos().textContent?.trim()]).toEqual([null, '1 of 2']);
    expect([navStatus().getAttribute('aria-live'), navStatus().textContent?.trim()]).toEqual(['polite', '']);

    images.set([img1!, img2!, img3!]);
    flush();
    expect([pos().textContent?.trim(), navStatus().textContent?.trim()]).toEqual(['1 of 3', '']);

    imageId.set('i2');
    flush();
    expect(navStatus().textContent?.trim()).toBe('b.jpg, 2 of 3');
  });
});
