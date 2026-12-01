// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it } from 'vitest';
import { toast } from '$lib/ui/toast';
import { buildDatasetCurateCli, curateCliCopiedMessage, type CurateCliMode } from './DatasetCurateCli';
import DatasetInsights from './DatasetInsights';
import { click, makeDataset, makeStats, q, radio, stubClipboard, useDatasetDom } from './testHelpers';

const BASE_DS = makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'hex nut', '-washer'], splits: { train: 800, val: 160, test: 40 } });
const BASE_ST = makeStats({ boxes: 1450, empty_images: 140, class_counts: [900, 400, 150], box_size_hist: { edges: [0, 0.05, 1], counts: [50, 1400] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } });
const NO_EMPTY = { ...BASE_ST, empty_images: 0 };

describe('buildDatasetCurateCli', () => {
  it('generates exact docs/CLI.md commands and quotes tricky paths/class names safely', () => {
    const cases: Array<[ReturnType<typeof makeDataset>, CurateCliMode, Parameters<typeof buildDatasetCurateCli>[2], string]> = [
      [BASE_DS, 'check', {}, 'folo dataset check D:/datasets/fasteners --perceptual --fix-dry-run'],
      [BASE_DS, 'split', {}, 'folo dataset split D:/datasets/fasteners --out <out_dir>/fasteners-split --val 0.2 --seed 0'],
      [BASE_DS, 'filter', { stats: BASE_ST }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --drop-empty-images'],
      [BASE_DS, 'filter', { stats: NO_EMPTY, activeSplit: 'val' }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --split val'],
      [BASE_DS, 'merge', {}, 'folo dataset merge D:/datasets/fasteners <other_dataset> --out <out_dir>/fasteners-merged --splits stratified --val 0.2'],
      [BASE_DS, 'convert', {}, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-coco --to coco'],
      [{ ...BASE_DS, format: 'coco' }, 'convert', {}, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-yolo --to yolo'],
      [BASE_DS, 'convert', { targetFormat: 'voc' }, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-voc --to voc'],
      [{ ...BASE_DS, path: '-leading-dash' }, 'convert', { targetFormat: 'coco' }, 'folo dataset convert --to coco -- -leading-dash <out_dir>/fasteners-coco'],
      [BASE_DS, 'export', {}, 'folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images copy'],
      [BASE_DS, 'export', { activeSplit: 'val', cocoImageMode: 'reference', cocoPretty: true }, 'folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --split val --images reference --pretty'],
      [{ ...BASE_DS, path: '-leading-dash' }, 'export', { cocoImageMode: 'link' }, 'folo dataset export --out <out_dir> --format coco --images link -- -leading-dash'],
      [{ ...BASE_DS, path: "-O'Brien's data" }, 'check', {}, "folo dataset check --perceptual --fix-dry-run -- '-O''Brien''s data'"],
      [{ ...BASE_DS, path: "-O'Brien's data" }, 'filter', { stats: NO_EMPTY, activeClass: 1 }, "folo dataset filter --out <out_dir>/fasteners-filtered --include-class 'hex nut' -- '-O''Brien''s data'"],
      [BASE_DS, 'filter', { stats: NO_EMPTY, activeClass: 2 }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --include-class=-washer'],
      [{ ...BASE_DS, path: 'D:\\my datasets\\fasteners\\' }, 'export', {}, "folo dataset export 'D:\\my datasets\\fasteners' --out <out_dir> --format coco --images copy"],
      [{ ...BASE_DS, path: 'D:\\' }, 'export', {}, 'folo dataset export D:/ --out <out_dir> --format coco --images copy'],
      [{ ...BASE_DS, path: '--%' }, 'export', {}, 'folo dataset export ./--% --out <out_dir> --format coco --images copy'],
      [{ ...BASE_DS, path: 'D:\\my datasets\\fasteners\\' }, 'convert', {}, "folo dataset convert 'D:\\my datasets\\fasteners' <out_dir>/fasteners-coco --to coco"],
      [{ ...BASE_DS, path: '--%' }, 'merge', {}, 'folo dataset merge ./--% <other_dataset> --out <out_dir>/fasteners-merged --splits stratified --val 0.2'],
    ];
    for (const [ds, mode, opts, want] of cases) expect(buildDatasetCurateCli(ds, mode, opts).command).toBe(want);
  });

  it('warns on unsafe class/path characters and reports exact placeholders in copy guidance', () => {
    const edgeDs = { ...BASE_DS, classes: ['nut, washer', 'kid"s class', 'back`tick'] };
    const comma = buildDatasetCurateCli(edgeDs, 'filter', { stats: NO_EMPTY, activeClass: 0 });
    expect([comma.command.includes('--include-class'), comma.warning]).toEqual([false, expect.stringContaining('comma')]);

    const dquote = buildDatasetCurateCli(edgeDs, 'filter', { stats: NO_EMPTY, activeClass: 1 });
    expect([dquote.command.includes('--include-class'), dquote.warning]).toEqual([false, expect.stringContaining('double quote')]);

    const backtick = buildDatasetCurateCli(edgeDs, 'filter', { stats: NO_EMPTY, activeClass: 2 });
    expect([backtick.warning, backtick.command.includes("--include-class 'back`tick'"), backtick.description.includes('back`tick')]).toEqual([null, true, true]);

    const badPath = buildDatasetCurateCli({ ...BASE_DS, name: 'bad; rm -rf /', path: '/data/bad"dir' }, 'convert');
    expect([badPath.command.includes('<dataset_path>'), badPath.command.includes('rm -rf'), badPath.warning]).toEqual([true, false, expect.stringContaining('Windows PowerShell')]);

    const literalAngle = { ...BASE_DS, path: '/data/road/<archive>', classes: ['<unknown>', 'bolt'] };
    for (const [snippet, want] of [
      [buildDatasetCurateCli(BASE_DS, 'check'), 'Run this audit & dedup command from your terminal.'],
      [buildDatasetCurateCli(BASE_DS, 'export'), 'Replace <out_dir> before running this export coco command.'],
      [buildDatasetCurateCli(BASE_DS, 'filter', { stats: BASE_ST }), 'Replace <out_dir> before running this filter command.'],
      [buildDatasetCurateCli(BASE_DS, 'merge'), 'Replace <other_dataset> and <out_dir> before running this merge command.'],
      [badPath, 'Replace <dataset_path> and <out_dir> before running this convert command.'],
      [buildDatasetCurateCli({ ...BASE_DS, path: '/data/bad"dir' }, 'merge'), 'Replace <dataset_path>, <other_dataset> and <out_dir> before running this merge command.'],
      [buildDatasetCurateCli(literalAngle, 'check'), 'Run this audit & dedup command from your terminal.'],
      [buildDatasetCurateCli(literalAngle, 'filter', { stats: BASE_ST, activeClass: 0 }), 'Replace <out_dir> before running this filter command.'],
    ] as const) {
      expect(curateCliCopiedMessage(snippet)).toBe(want);
    }
  });
});

describe('DatasetInsights CLI curation integration', () => {
  const env = useDatasetDom();

  it('toggles CLI curation panel, switches modes/options, copies with guidance, and collapses on dataset switch', async () => {
    const ds = signal(BASE_DS);
    const activeClass = signal<number | undefined>(undefined);
    env.mount(() => (
      <DatasetInsights dataset={ds.get()} stats={BASE_ST} activeClass={activeClass.get()} activeSplit="all" onSelectClass={() => {}} onSelectSplit={() => {}} onOpenStats={() => {}} />
    ));

    const toggle = q<HTMLButtonElement>('[data-curate-toggle]', env.target);
    expect([toggle.getAttribute('aria-expanded'), q('[data-dataset-curate-cli]', env.target)]).toEqual(['false', null]);

    click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const cliLine = () => q('[data-dataset-curate-cli] pre.line', env.target)?.textContent;
    expect(cliLine()).toBe('folo dataset check D:/datasets/fasteners --perceptual --fix-dry-run');

    click(radio('Filter', q('[data-dataset-curate-cli]', env.target))!);
    activeClass.set(1);
    flushSync();
    const expectedFilter = "folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --include-class 'hex nut' --drop-empty-images";
    expect(cliLine()).toBe(expectedFilter);

    const write = stubClipboard(env);
    click(q<HTMLButtonElement>('[data-dataset-curate-cli] button[aria-label="Copy command"]', env.target));
    await Promise.resolve();
    expect(write).toHaveBeenCalledWith(expectedFilter);
    expect(toast.items.at(-1)?.detail).toBe('Replace <out_dir> before running this filter command.');

    click(radio('Export COCO', q('[data-dataset-curate-cli]', env.target))!);
    expect(cliLine()).toBe('folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images copy');
    const exportOpts = q('[data-coco-export-options]', env.target);
    click(radio('Reference', exportOpts)!);
    click(q<HTMLButtonElement>('[role="switch"]', exportOpts));
    expect(cliLine()).toBe('folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images reference --pretty');

    ds.set({ ...BASE_DS, id: 'ds_other', name: 'other', splits: { train: 50, val: 0, test: 0 } });
    flushSync();
    expect(q('[data-dataset-curate-cli]', env.target)).toBeNull();
  });
});
