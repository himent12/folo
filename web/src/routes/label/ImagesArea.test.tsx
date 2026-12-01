// @vitest-environment happy-dom
// Virtualized grid tile reuse: only newly visible rows request URLs, updates happen in place, and tiles follow shifted images.
import { flush, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import { gridView } from '$lib/ui/gridView';
import ImagesArea from './ImagesArea';
import { Uploads } from './UploadStatus';
import { makeLabelImage, useLabelDom } from './testHelpers';

const env = useLabelDom();
const frame = () => new Promise((r) => requestAnimationFrame(() => r(undefined)));

describe('the job grid', () => {
  it('makes tiles only for the rows that come into view, updates an image in place, and moves tiles with their images', async () => {
    let gridTop = 0;
    gridView.density = 'm';
    const urls = vi.fn(async (_job: string, id: string) => `data:image/png;base64,${id}`);
    hub.api = { labelImageUrl: urls } as unknown as Api;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('grid') ? 800 : 0;
    });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const top = this.classList.contains('grid') ? gridTop : 0;
      return { top, bottom: top, left: 0, right: 0, width: 0, height: 0, x: 0, y: top, toJSON: () => ({}) } as DOMRect;
    });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(768);

    const images = signal(Array.from({ length: 300 }, (_, i) => makeLabelImage({ id: `im${i}`, file: `im${i}.jpg` })));
    const live = { mark: () => 0, act: async () => undefined, put: () => {} } as unknown as LiveLabelJob;
    env.mount(() => (
      <ImagesArea jobId="lb_1" classes={['car']} images={images.get()} show="all" uploads={new Uploads(() => 'lb_1', live)} onshow={() => {}} onopen={() => {}} onbrowse={() => {}} onadd={() => {}} />
    ));
    await frame();
    flush();

    const cells = () => env.target.querySelectorAll('.cell').length;
    expect(cells()).toBe(28);
    expect(urls.mock.calls.map((c) => c[1]).sort()).toEqual(Array.from({ length: 28 }, (_, i) => `im${i}`).sort());
    const made = urls.mock.calls.length;
    const kept = env.target.querySelector('[data-i="8"] .tile');

    gridTop = -3 * 154;
    window.dispatchEvent(new Event('scroll'));
    await frame();
    flush();
    expect(cells()).toBe(36);
    expect(urls).toHaveBeenCalledTimes(made + 12);
    expect(env.target.querySelector('[data-i="8"] .tile')).toBe(kept);

    images.set(images.peek().map((im, i) => (i === 5 ? { ...im, status: 'labeling' } : im)));
    flush();
    expect(urls).toHaveBeenCalledTimes(made + 12);
    expect(env.target.querySelector('[data-i="5"] .mark.live')?.textContent).toBe('Labeling');
    expect(env.target.querySelector('[data-i="8"] .tile')).toBe(kept);

    images.set(images.peek().filter((_, i) => i !== 1));
    flush();
    await Promise.resolve();
    expect(urls).toHaveBeenCalledTimes(made + 13);
    expect(env.target.querySelector('[data-i="7"] .tile')).toBe(kept);
    expect(env.target.querySelector('[data-i="4"] .mark.live')?.textContent).toBe('Labeling');
    expect(env.target.querySelectorAll('.tile')).toHaveLength(36);
  });
});
