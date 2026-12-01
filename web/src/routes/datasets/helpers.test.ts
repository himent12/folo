// Unit tests for Datasets list helpers: URL list state, name/path helpers, folder landing, and read problem classification.
import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import { DEFAULT_STATE, emptyFilterSummary, leftForDataset, readState, returnQuery, writeState } from '../Datasets';
import { landed, type Generation } from './changes';
import { cleanPath, isFullPath, NAME_RE, nameFromPath, suggestName, uniqueName } from './names';
import { datasetProblem, isUnlabeled } from './problem';

describe('Datasets list state in the URL', () => {
  it('round-trips, omits defaults, strips CR/LF, and preserves transient params', () => {
    const s = { format: 'yolo', sort: 'images', q: 'fasteners v2' } as const;
    const q = writeState(s);
    expect(q).toBe('format=yolo&sort=images&q=fasteners+v2');
    expect(readState(new URLSearchParams(q))).toEqual(s);
    expect(writeState(DEFAULT_STATE)).toBe('');
    expect(readState(new URLSearchParams('format=voc&sort=size'))).toEqual(DEFAULT_STATE);
    expect(readState(new URLSearchParams('q=fast%0A%0Deners')).q).toBe('fasteners');

    const existing = new URLSearchParams('add=folder&format=coco&q=old');
    expect(writeState({ format: 'yolo', sort: 'boxes', q: 'new' }, existing)).toBe('add=folder&format=yolo&sort=boxes&q=new');
    expect(writeState(DEFAULT_STATE, existing)).toBe('add=folder');
  });

  it('summarizes active filters and restores query once when returning from a dataset page', () => {
    for (const [state, want] of [
      [{ format: 'yolo', q: 'zebra' }, 'No YOLO datasets match "zebra".'],
      [{ format: 'coco', q: '   ' }, 'No COCO datasets found.'],
      [{ format: 'all', q: 'zebra' }, 'No datasets match "zebra".'],
      [{ format: 'all', q: '' }, 'Try another format or search term.'],
    ] as const) {
      expect(emptyFilterSummary(state)).toBe(want);
    }

    leftForDataset(3, 'format=yolo&q=fast');
    expect(returnQuery(4, new URLSearchParams())).toBe('format=yolo&q=fast');
    expect(returnQuery(4, new URLSearchParams())).toBeNull();
    leftForDataset(3, 'format=yolo');
    expect(returnQuery(4, new URLSearchParams('q=other'))).toBeNull();
    leftForDataset(3, '');
    expect(returnQuery(4, new URLSearchParams())).toBeNull();
  });
});

describe('dataset name and path helpers', () => {
  it('suggests valid names, derives names from paths, deduplicates, cleans quotes, and checks full paths', () => {
    for (const [raw, want] of [
      ['my dataset!', 'my-dataset'],
      ['  _photos (2024)/  ', 'photos-2024'],
      ['Fasteners v2', 'Fasteners-v2'],
      ['!!!', null],
      ['', null],
    ] as const) {
      expect(suggestName(raw)).toBe(want);
    }
    for (const raw of ['a'.repeat(80) + '!', 'x y z', '-a-', 'ok.name_1']) expect(NAME_RE.test(suggestName(raw)!)).toBe(true);

    for (const [p, want] of [
      ['D:\\folo-ux\\work-datasets\\blood cells copy (2)', 'blood-cells-copy-2'],
      ['D:/data/my set - v2/', 'my-set-v2'],
      ['D:\\folo-data\\finetune\\bccd\\annotations\\instances_test.json', 'bccd'],
      ['D:/data/coco/instances_val.json', 'instances_val'],
      ['/home/me/fasteners/data.yaml', 'fasteners'],
      ['D:/data/shapes', 'shapes'],
      ['', ''],
    ] as const) {
      expect(nameFromPath(p)).toBe(want);
    }

    const taken = new Set(['shapes-synth', 'shapes-synth-2', 'bccd']);
    expect([uniqueName('shapes-synth', taken), uniqueName('BCCD', taken), uniqueName('fasteners', taken)]).toEqual(['shapes-synth-3', 'BCCD-2', 'fasteners']);
    const long = 'a'.repeat(64);
    expect(uniqueName(long, new Set([long]))).toBe(`${'a'.repeat(62)}-2`);

    for (const [raw, want] of [
      ['"D:\\folo-data\\medical-pills"', 'D:\\folo-data\\medical-pills'],
      ["  'D:/data/my set'  ", 'D:/data/my set'],
      [' D:/data/x \n', 'D:/data/x'],
      ['"D:/data/x', '"D:/data/x'],
      ["D:/it's", "D:/it's"],
    ] as const) {
      expect(cleanPath(raw)).toBe(want);
    }

    for (const p of ['D:\\data', 'd:/data', '\\\\nas\\sets', '/home/me/data']) expect(isFullPath(p)).toBe(true);
    for (const p of ['bccd', 'data/x', './x', 'D:', 'D:data', '~/data']) expect(isFullPath(p)).toBe(false);
  });
});

describe('landed and datasetProblem', () => {
  const reading = (path: string): Generation => ({ server: 'http://127.0.0.1:7878', name: 'coco', since: 0, ids: [], path, what: 'Reading coco' });
  const listed = (path: string) => [{ id: 'ds_1', name: 'something else', path }];

  it('matches landed folder paths across separators/case rules and rejects non-matching paths', () => {
    for (const [asked, got, ok] of [
      ['D:\\data\\coco\\', 'D:/data/coco', true],
      ['d:/Data/./sets/../coco', 'D:/data/coco', true],
      ['\\\\nas\\share\\COCO', '//nas/share/coco', true],
      ['/data/./coco/', '/data/coco', true],
      ['\\\\?\\D:\\data\\coco', 'D:/data/coco', true],
      ['\\\\?\\UNC\\nas\\share\\coco', '//nas/share/coco', true],
      ['/data/COCO', '/data/coco', false],
      ['D:/data/coco', 'D:/data/coco-2', false],
      ['D:/data/coco', 'D:/coco', false],
    ] as const) {
      expect(landed(reading(asked), listed(got))).toBe(ok);
    }
  });

  it('classifies missing/unreadable folders and unlabeled image directories', () => {
    expect(datasetProblem(new ApiError(404, 'path_not_found', "the folder of dataset 'a' is gone"))).toBe('missing');
    expect(datasetProblem(new ApiError(400, 'invalid_dataset', 'data.yaml is malformed'))).toBe('unreadable');
    expect(datasetProblem(new ApiError(404, 'dataset_not_found', 'no dataset'))).toBeUndefined();
    expect(datasetProblem(new TypeError('Failed to fetch'))).toBeUndefined();
    expect(isUnlabeled(new ApiError(400, 'unknown_format', "'D:/x/images-only' has 2 images but no labels"))).toBe(true);
    expect(isUnlabeled(new ApiError(400, 'unknown_format', 'could not detect a dataset in D:/x: expected a data.yaml, …'))).toBe(false);
  });
});
