// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import type { LabelImagesAdded, LabelJob } from '$lib/api/types';
import { UploadIncomplete } from '$lib/api/upload';
import UploadStatus, { Uploads } from './UploadStatus';
import { makeLabelImage, qa, useLabelDom } from './testHelpers';

const env = useLabelDom();
const job = { id: 'lb_1', counts: { images: 2 } } as LabelJob;

describe('Uploads', () => {
  it('shows partial additions and skipped reasons beside an UploadIncomplete error with one Dismiss control', async () => {
    const sofar: LabelImagesAdded = {
      added: [makeLabelImage({ id: '1', file: '1.jpg' }), makeLabelImage({ id: '2', file: '2.jpg' })],
      skipped: [{ file: 'notes.txt', reason: 'not a readable image' }],
      job,
    };
    const cause = new ApiError(413, 'payload_too_large', 'the request is too large');
    hub.api = { addLabelImages: async () => Promise.reject(new UploadIncomplete(sofar, 50, cause)) } as unknown as Api;
    const put = vi.fn();
    const live = { mark: () => 7, act: async (call: () => Promise<LabelJob>) => call(), put } as unknown as LiveLabelJob;
    const uploads = new Uploads(() => 'lb_1', live);

    await uploads.files([new File(['x'], 'a.jpg')]);
    expect(put).toHaveBeenCalledWith(sofar.added, 7);
    expect(uploads.result).toBe(sofar);
    expect(uploads.error).toBeInstanceOf(UploadIncomplete);

    env.open(UploadStatus, { uploads });
    const text = env.target.textContent ?? '';
    expect(text).toMatch(/2 added/);
    expect(text).toMatch(/1 skipped/);
    expect(text).toMatch(/50 files were not sent/);
    expect(text).toMatch(/The request is too large/i);
    expect(qa('button', env.target).filter((b) => /Dismiss/.test(b.textContent ?? '') || b.getAttribute('aria-label') === 'Dismiss')).toHaveLength(1);
  });

  it('reports an initial request failure without partial results', async () => {
    hub.api = { addLabelImages: async () => Promise.reject(new ApiError(404, 'label_job_not_found', 'no job')) } as unknown as Api;
    const put = vi.fn();
    const live = { mark: () => 0, act: async (call: () => Promise<LabelJob>) => call(), put } as unknown as LiveLabelJob;
    const uploads = new Uploads(() => 'lb_1', live);
    await uploads.files([new File(['x'], 'a.jpg')]);
    expect(put).not.toHaveBeenCalled();
    expect(uploads.result).toBeNull();
    expect(uploads.error).toBeInstanceOf(ApiError);
  });
});
