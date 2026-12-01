/**
 * Shell-safe `folo dataset` curation & export CLI command builders and helper panel paired with
 * DatasetInsights and StatsTab (`check`, `split`, `filter`, `merge`, `convert`, `export --format coco`).
 */
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, effect, signal } from 'fw';
import type { Dataset, DatasetStats, Split } from '$lib/api/types';
import { quote, SHELL } from '$lib/trainCli';
import CommandLine from '$lib/ui/CommandLine';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';

export type CurateCliMode = 'check' | 'split' | 'filter' | 'merge' | 'convert' | 'export';
export type ConvertTargetFormat = 'yolo' | 'coco' | 'voc';
export type CocoImageMode = 'copy' | 'link' | 'reference';

export interface CurateCliCommand {
  mode: CurateCliMode;
  label: string;
  command: string;
  description: string;
  warning: string | null;
  placeholders: readonly string[];
}

export const CURATE_CLI_MODES: readonly { value: CurateCliMode; label: string }[] = [
  { value: 'check', label: 'Audit & dedup' },
  { value: 'split', label: 'Split' },
  { value: 'filter', label: 'Filter' },
  { value: 'merge', label: 'Merge' },
  { value: 'convert', label: 'Convert' },
  { value: 'export', label: 'Export COCO' },
];
export const CONVERT_TARGET_FORMATS: readonly { value: ConvertTargetFormat; label: string }[] = [
  { value: 'yolo', label: 'YOLO' },
  { value: 'coco', label: 'COCO' },
  { value: 'voc', label: 'VOC' },
];
export const COCO_IMAGE_MODES: readonly { value: CocoImageMode; label: string }[] = [
  { value: 'copy', label: 'Copy' },
  { value: 'link', label: 'Hard-link' },
  { value: 'reference', label: 'Reference' },
];

const UNSAFE_PS_NATIVE_ARG = /["\r\n]/;
const CONVERT_DESCS: Record<ConvertTargetFormat, string> = {
  yolo: 'YOLO (data.yaml + labels/*.txt)',
  coco: 'COCO (annotations/instances_<split>.json)',
  voc: 'Pascal VOC (Annotations/*.xml + ImageSets/Main/)',
};
const COCO_IMAGE_DESCS: Record<CocoImageMode, string> = {
  copy: 'copies source images into <out_dir>/images/<split>/',
  link: 'hard-links source images into <out_dir>/images/<split>/ (falls back to copy across filesystems)',
  reference: 'references source images in place via relative paths without duplicating files',
};

/** Picks the default conversion target format (YOLO for COCO datasets, else COCO). */
export const defaultConvertTarget = (format: string): ConvertTargetFormat => (format.toLowerCase() === 'coco' ? 'yolo' : 'coco');

/** Normalizes a dataset path so PowerShell 5.1 / Windows CRT passes it verbatim to native executables. */
export function normalizeCliPath(raw: string): string {
  if (raw === '--%') return './--%';
  if (/^[A-Za-z]:\\+$/.test(raw)) return `${raw.slice(0, 2)}/`;
  if (raw.length > 1 && raw.endsWith('\\')) return raw.replace(/\\+$/, '') || raw;
  return raw;
}

const flagValue = (flag: string, value: string) => (value.startsWith('-') ? quote(`${flag}=${value}`) : `${flag} ${quote(value)}`);
const suggestedOut = (dataset: Dataset, suffix: string) => {
  const slug = dataset.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'dataset';
  return `<out_dir>/${slug}-${suffix}`;
};

/** Builds a shell-safe `folo dataset` curation or export command for the loaded dataset and filter context. */
export function buildDatasetCurateCli(
  dataset: Dataset,
  mode: CurateCliMode,
  opts: {
    stats?: DatasetStats;
    activeClass?: number;
    activeSplit?: 'all' | Split;
    targetFormat?: ConvertTargetFormat;
    cocoImageMode?: CocoImageMode;
    cocoPretty?: boolean;
  } = {},
): CurateCliCommand {
  const pathUnsafe = !!dataset.path && UNSAFE_PS_NATIVE_ARG.test(dataset.path);
  const hasRealPath = !!dataset.path && !pathUnsafe;
  const norm = hasRealPath ? normalizeCliPath(dataset.path) : '<dataset_path>';
  const pathArg = hasRealPath ? quote(norm) : norm;
  const dashLead = hasRealPath && norm.startsWith('-');
  const pathWarning = pathUnsafe
    ? `Dataset "${dataset.name}" has a path with a quote or newline that Windows PowerShell cannot pass verbatim; replace <dataset_path> with your shell-quoted path.`
    : null;
  const pathPh = hasRealPath ? [] : ['<dataset_path>'];
  const buildArgs = (flags: string[], extraPos: string[] = []) =>
    dashLead ? [...flags, '--', pathArg, ...extraPos] : [pathArg, ...extraPos, ...flags];

  if (mode === 'check') {
    return {
      mode, label: 'Audit & dedup',
      command: `folo dataset check ${buildArgs(['--perceptual', '--fix-dry-run']).join(' ')}`,
      description: 'Checks broken labels, corrupt images, exact byte duplicates, and 64-bit dHash perceptual near-duplicate / cross-split leakage (dry-run fix notes; modifies nothing).',
      warning: pathWarning, placeholders: pathPh,
    };
  }
  if (mode === 'split') {
    return {
      mode, label: 'Split',
      command: `folo dataset split ${buildArgs([`--out ${suggestedOut(dataset, 'split')}`, '--val 0.2', '--seed 0']).join(' ')}`,
      description: dataset.splits.val === 0
        ? 'This dataset has no validation split yet. Builds a deterministic multi-label stratified 80/20 train/val split in a new folder.'
        : 'Re-splits into a deterministic multi-label stratified 80/20 train/val split in a new folder (adjust --val / --test ratios as needed).',
      warning: pathWarning, placeholders: [...pathPh, '<out_dir>'],
    };
  }
  if (mode === 'filter') {
    const flags = [`--out ${suggestedOut(dataset, 'filtered')}`];
    const activeName = opts.activeClass !== undefined ? dataset.classes[opts.activeClass] : undefined;
    let classWarning: string | null = null;
    let includedClass = false;
    if (activeName !== undefined) {
      if (activeName.includes(',')) {
        classWarning = `Class "${activeName}" contains a comma; folo dataset filter --include-class splits on commas, so --include-class was omitted.`;
      } else if (UNSAFE_PS_NATIVE_ARG.test(activeName)) {
        classWarning = `Class "${activeName}" contains a double quote or newline that Windows PowerShell 5.1 alters when passing native arguments, so --include-class was omitted.`;
      } else {
        flags.push(flagValue('--include-class', activeName));
        includedClass = true;
      }
    }
    const splitFilter = opts.activeSplit && opts.activeSplit !== 'all' ? opts.activeSplit : null;
    if (splitFilter) flags.push(`--split ${splitFilter}`);
    if ((opts.stats?.empty_images ?? 0) > 0 || (!includedClass && !splitFilter)) flags.push('--drop-empty-images');
    const scopeParts = [includedClass ? `boxes of class "${activeName}"` : '', splitFilter ? `the ${splitFilter} split` : ''].filter(Boolean);
    return {
      mode, label: 'Filter',
      command: `folo dataset filter ${buildArgs(flags).join(' ')}`,
      description: scopeParts.length
        ? `Exports only ${scopeParts.join(' from ')}${opts.stats?.empty_images ? ' and drops empty images' : ''} into a new dataset folder.`
        : 'Filters classes, splits, box dimensions, or empty background images into a new dataset folder (add --include-class or --exclude-class to narrow classes).',
      warning: [pathWarning, classWarning].filter(Boolean).join(' ') || null,
      placeholders: [...pathPh, '<out_dir>'],
    };
  }
  if (mode === 'convert') {
    const to = opts.targetFormat ?? defaultConvertTarget(dataset.format);
    return {
      mode, label: 'Convert',
      command: `folo dataset convert ${buildArgs([`--to ${to}`], [suggestedOut(dataset, to)]).join(' ')}`,
      description: `Converts this ${dataset.format.toUpperCase()} dataset into ${CONVERT_DESCS[to]} in a new folder (images are copied unchanged).`,
      warning: pathWarning, placeholders: [...pathPh, '<out_dir>'],
    };
  }
  if (mode === 'export') {
    const imageMode = opts.cocoImageMode ?? 'copy';
    const splitFilter = opts.activeSplit && opts.activeSplit !== 'all' ? opts.activeSplit : null;
    const flags = ['--out <out_dir>', '--format coco', ...(splitFilter ? [`--split ${splitFilter}`] : []), `--images ${imageMode}`, ...(opts.cocoPretty ? ['--pretty'] : [])];
    return {
      mode, label: 'Export COCO',
      command: `folo dataset export ${buildArgs(flags).join(' ')}`,
      description: `Exports ${splitFilter ? `the ${splitFilter} split` : 'all non-empty splits'} to spec-compliant COCO Detection JSON (annotations/instances_<split>.json) and ${COCO_IMAGE_DESCS[imageMode]}${opts.cocoPretty ? ', pretty-printed' : ''}.`,
      warning: pathWarning, placeholders: [...pathPh, '<out_dir>'],
    };
  }
  return {
    mode, label: 'Merge',
    command: `folo dataset merge ${buildArgs([`--out ${suggestedOut(dataset, 'merged')}`, '--splits stratified', '--val 0.2'], ['<other_dataset>']).join(' ')}`,
    description: 'Merges this dataset with another YOLO, COCO, or Pascal VOC folder using collision-safe filenames and stratified train/val splits.',
    warning: pathWarning, placeholders: [...pathPh, '<other_dataset>', '<out_dir>'],
  };
}

/** Formats copy-toast guidance reminding users to replace any placeholders before running. */
export function curateCliCopiedMessage(snippet: Pick<CurateCliCommand, 'label' | 'placeholders'>): string {
  const { placeholders } = snippet;
  const name = snippet.label.toLowerCase();
  if (placeholders.length === 0) return `Run this ${name} command from your terminal.`;
  const list = placeholders.length === 1 ? placeholders[0]! : `${placeholders.slice(0, -1).join(', ')} and ${placeholders.at(-1)!}`;
  return `Replace ${list} before running this ${name} command.`;
}

export interface DatasetCurateCliProps {
  dataset: Dataset;
  stats: DatasetStats;
  activeClass?: number;
  activeSplit?: 'all' | Split;
}

export default function DatasetCurateCli(props: DatasetCurateCliProps) {
  const mode = signal<CurateCliMode>(props.dataset.splits.val === 0 ? 'split' : 'check');
  const targetFormat = signal<ConvertTargetFormat>(defaultConvertTarget(props.dataset.format));
  const cocoImageMode = signal<CocoImageMode>('copy');
  const cocoPretty = signal(false);
  let prevDatasetId = props.dataset.id;
  effect(() => {
    const id = props.dataset.id;
    if (id !== prevDatasetId) {
      prevDatasetId = id;
      targetFormat.set(defaultConvertTarget(props.dataset.format));
      cocoImageMode.set('copy');
      cocoPretty.set(false);
    }
  });
  const snippet = computed(() =>
    buildDatasetCurateCli(props.dataset, mode.get(), {
      stats: props.stats,
      activeClass: props.activeClass,
      activeSplit: props.activeSplit,
      targetFormat: targetFormat.get(),
      cocoImageMode: cocoImageMode.get(),
      cocoPretty: cocoPretty.get(),
    }),
  );

  return (
    <div class="curate" data-dataset-curate-cli>
      <div class="curate-head">
        <span class="curate-label">CLI curation · {SHELL}</span>
        <div class="curate-controls">
          <Segmented label="Dataset curation command" size="sm" bind:value={mode} options={[...CURATE_CLI_MODES]} />
          {mode.get() === 'convert' ? (
            <Segmented label="Target format" size="sm" bind:value={targetFormat} options={[...CONVERT_TARGET_FORMATS]} />
          ) : mode.get() === 'export' ? (
            <div class="curate-export-opts" data-coco-export-options>
              <Segmented label="COCO image mode" size="sm" bind:value={cocoImageMode} options={[...COCO_IMAGE_MODES]} />
              <Switch label="Pretty JSON" bind:checked={cocoPretty} />
            </div>
          ) : null}
        </div>
      </div>
      <CommandLine command={snippet.get().command} label={`Dataset ${snippet.get().label} CLI command`} copied={curateCliCopiedMessage(snippet.get())} />
      {snippet.get().warning ? (
        <p class="curate-warn" data-curate-warning>
          <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
          <span>{snippet.get().warning}</span>
        </p>
      ) : null}
      <p class="curate-desc">{snippet.get().description}</p>
    </div>
  );
}

css`
  .curate {
    flex-basis: 100%;
    width: 100%;
    max-width: 100%;
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-2);
    margin-top: var(--space-1);
    padding-top: var(--space-2);
    border-top: 1px solid var(--line-subtle);
    min-width: 0;
  }
  .curate-head,
  .curate-controls,
  .curate-export-opts {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
    max-width: 100%;
  }
  .curate-head { justify-content: space-between; }
  .curate-export-opts { gap: var(--space-3); }
  .curate-label { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .curate-warn,
  .curate-desc { font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .curate-warn { display: flex; align-items: flex-start; gap: var(--space-2); color: var(--warning-text); }
  .curate-warn :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .curate-desc { color: var(--text-tertiary); }
`;
