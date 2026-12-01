// Run metrics CSV/JSON export builders and shell-safe checkpoint CLI command builders (`folo val` / `folo predict`).
import Copy from '$icons/copy';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import type { Dataset, Epoch, Model, Run } from '$lib/api/types';
import type { EvalSource } from '$lib/evaluated';
import { withoutInexactSeed } from '$lib/seed';
import { copyText, type PageCommand } from '$lib/shell/pageCommands';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { quote, weightsRef } from '$lib/trainCli';
import type { MenuItem } from '$lib/ui/Menu';

/** Single row in the latest-epoch per-class AP export. */
export interface RunPerClassExportRow {
  class: number;
  name: string;
  map50_95: number;
  map50: number;
  precision: number;
  recall: number;
  delta_prev: number | null;
}

/** Structured JSON export payload for a run's metadata, config, epochs, and per-class AP. */
export interface RunMetricsExportPayload {
  exported_at: string;
  run: Pick<Run, 'id' | 'name' | 'status' | 'device' | 'model_id' | 'created' | 'started' | 'finished' | 'epoch' | 'epochs' | 'best'> & {
    dataset_id: string;
    dataset_name: string | null;
  };
  config: Partial<Run['config']>;
  resolved: Run['resolved'] | null;
  epochs: Array<{
    epoch: number;
    duration_s: number;
    train_loss: Epoch['train_loss'];
    val: Omit<Epoch['val'], 'per_class'>;
    per_class: Array<Omit<RunPerClassExportRow, 'delta_prev'>>;
  }>;
  latest_per_class: RunPerClassExportRow[];
}

export const RUN_METRICS_CSV_HEADERS = [
  'epoch', 'duration_s', 'train_box_loss', 'train_cls_loss', 'train_dfl_loss', 'train_total_loss',
  'val_map50', 'val_map50_95', 'val_precision', 'val_recall', 'val_best_f1_conf',
] as const;

export const RUN_PER_CLASS_CSV_HEADERS = ['class_id', 'class_name', 'ap50_95', 'ap50', 'precision', 'recall', 'delta_prev'] as const;

const className = (classes: readonly string[], id: number) => classes[id] ?? `class ${id}`;

/** Latest epoch's per-class AP rows sorted by AP50-95 descending, with delta vs previous epoch. */
export function buildLatestPerClass(epochs: readonly Epoch[], classes: readonly string[]): RunPerClassExportRow[] {
  const last = epochs.at(-1);
  if (!last || last.val.per_class.length === 0) return [];
  const prev = epochs.at(-2);
  return last.val.per_class
    .map((c) => {
      const p = prev?.val.per_class.find((x) => x.class === c.class);
      return { class: c.class, name: className(classes, c.class), map50_95: c.map50_95, map50: c.map50, precision: c.precision, recall: c.recall, delta_prev: p ? c.map50_95 - p.map50_95 : null };
    })
    .sort((a, b) => b.map50_95 - a.map50_95 || a.class - b.class);
}

/** Tabular rows for per-epoch metrics CSV export. */
export const buildRunMetricsCsvRows = (epochs: readonly Epoch[]): CsvCell[][] =>
  epochs.map((e) => [
    e.epoch, e.duration_s, e.train_loss.box, e.train_loss.cls, e.train_loss.dfl, e.train_loss.total,
    e.val.map50, e.val.map50_95, e.val.precision, e.val.recall, e.val.best_f1_conf ?? '',
  ]);

/** Tabular rows for the latest epoch's per-class AP CSV export. */
export const buildPerClassCsvRows = (epochs: readonly Epoch[], classes: readonly string[]): CsvCell[][] =>
  buildLatestPerClass(epochs, classes).map((r) => [r.class, r.name, r.map50_95, r.map50, r.precision, r.recall, r.delta_prev ?? '']);

/** Structured JSON export payload for a run's metrics and config. */
export function buildRunMetricsJson(
  run: Run,
  epochs: readonly Epoch[],
  classes: readonly string[],
  datasetName?: string,
  exportedAt = new Date().toISOString(),
): RunMetricsExportPayload {
  return {
    exported_at: exportedAt,
    run: {
      id: run.id, name: run.name, status: run.status, device: run.device,
      dataset_id: run.config.dataset_id, dataset_name: datasetName ?? run.dataset?.name ?? null,
      model_id: run.model_id, created: run.created, started: run.started, finished: run.finished,
      epoch: run.epoch, epochs: run.epochs, best: run.best,
    },
    config: withoutInexactSeed(run.config),
    resolved: run.resolved ?? null,
    epochs: epochs.map((e) => ({
      epoch: e.epoch,
      duration_s: e.duration_s,
      train_loss: { ...e.train_loss },
      val: {
        map50: e.val.map50, map50_95: e.val.map50_95, precision: e.val.precision, recall: e.val.recall,
        ...(e.val.best_f1_conf !== undefined ? { best_f1_conf: e.val.best_f1_conf } : {}),
      },
      per_class: e.val.per_class.map((c) => ({ class: c.class, name: className(classes, c.class), map50: c.map50, map50_95: c.map50_95, precision: c.precision, recall: c.recall })),
    })),
    latest_per_class: buildLatestPerClass(epochs, classes),
  };
}

/** Downloads per-epoch metrics as CSV. */
export const downloadRunMetricsCsv = (run: Run, epochs: readonly Epoch[]): boolean =>
  exportTableCsv(`${run.name || run.id}-metrics`, RUN_METRICS_CSV_HEADERS, buildRunMetricsCsvRows(epochs), `run-export-csv-${run.id}`);

/** Downloads the latest epoch's per-class AP table as CSV. */
export const downloadRunPerClassCsv = (run: Run, epochs: readonly Epoch[], classes: readonly string[]): boolean =>
  exportTableCsv(`${run.name || run.id}-per-class`, RUN_PER_CLASS_CSV_HEADERS, buildPerClassCsvRows(epochs, classes), `run-export-per-class-${run.id}`);

/** Downloads full run config, per-epoch metrics, and per-class AP as JSON. */
export const downloadRunMetricsJson = (run: Run, epochs: readonly Epoch[], classes: readonly string[], datasetName?: string): boolean =>
  exportTableJson(`${run.name || run.id}-metrics`, buildRunMetricsJson(run, epochs, classes, datasetName), `run-export-json-${run.id}`);

export type CheckpointCliMode = 'val' | 'predict';

/** Shell-safe `folo val` and `folo predict` checkpoint commands and unresolved path placeholders. */
export interface CheckpointCliBundle {
  val: string;
  valThresholds: string;
  predict: string;
  predictThresholds: string;
  modelPlaceholder: string | null;
  dataPlaceholder: string | null;
}

const flagArg = (flag: string, value: string) => (value.startsWith('-') ? quote(`${flag}=${value}`) : `${flag} ${quote(value)}`);

/** Builds `folo val` / `folo predict` checkpoint commands, or null when the run has no saved model. */
export function buildCheckpointCli(run: Run, model: Model | undefined, dataset: Dataset | undefined, evalOn: EvalSource | null = null): CheckpointCliBundle | null {
  if (!run.model_id) return null;
  const fallbackName = model?.name ?? `${run.name || run.id}-best`;
  const ref = model ? weightsRef(run.model_id, model) : ({ kind: 'placeholder', value: `<path to ${fallbackName}.folo>`, file: `${fallbackName}.folo` } as const);
  const modelPart = ref.kind === 'placeholder' ? `--model ${ref.value}` : flagArg('--model', ref.value);
  const modelPlaceholder = ref.kind === 'placeholder' ? ref.file : null;
  const dataPlaceholder = dataset?.path ? null : `${run.dataset?.name ?? run.config.dataset_id}`;
  const dataPart = dataset?.path ? flagArg('--data', dataset.path) : `--data <path to ${dataPlaceholder}>`;

  const valParts = ['folo val', modelPart, dataPart];
  if (evalOn?.split && evalOn.split !== 'val') valParts.push(`--split ${evalOn.split}`);
  const predictParts = ['folo predict', modelPart, '<images>'];

  return {
    val: valParts.join(' '),
    valThresholds: [...valParts, '--save-thresholds thresholds.json'].join(' '),
    predict: predictParts.join(' '),
    predictThresholds: [...predictParts, '--thresholds thresholds.json'].join(' '),
    modelPlaceholder,
    dataPlaceholder,
  };
}

function exportActions(
  getRun: () => Run | undefined,
  getEpochs: () => readonly Epoch[],
  getClasses: () => readonly string[],
  getDatasetName: () => string | undefined,
  hasPerClass: boolean,
): PageCommand[] {
  const withRun = (fn: (r: Run) => void) => () => {
    const r = getRun();
    if (r) fn(r);
  };
  return [
    { id: 'run-export-csv', label: 'Export metrics (CSV)', match: ['download csv'], icon: Download, run: withRun((r) => void downloadRunMetricsCsv(r, getEpochs())) },
    ...(hasPerClass
      ? [{ id: 'run-export-per-class-csv', label: 'Export per-class AP (CSV)', match: ['download per-class csv'], icon: Download, run: withRun((r) => void downloadRunPerClassCsv(r, getEpochs(), getClasses())) }]
      : []),
    { id: 'run-export-json', label: 'Export metrics (JSON)', match: ['download json'], icon: FileJson, run: withRun((r) => void downloadRunMetricsJson(r, getEpochs(), getClasses(), getDatasetName())) },
  ];
}

/** Export menu items for Run detail (`⋯` menu and Per-class header). */
export const runExportMenuItems = (
  getRun: () => Run | undefined,
  getEpochs: () => readonly Epoch[],
  getClasses: () => readonly string[],
  getDatasetName: () => string | undefined,
  hasPerClass: boolean,
): MenuItem[] => exportActions(getRun, getEpochs, getClasses, getDatasetName, hasPerClass).map(({ label, icon, run }) => ({ label, icon, onclick: run }));

/** Command palette entries for checkpoint CLI copy and run metrics export. */
export function runExportPageCommands(
  getRun: () => Run | undefined,
  getEpochs: () => readonly Epoch[],
  getClasses: () => readonly string[],
  getDatasetName: () => string | undefined,
  ckpt: CheckpointCliBundle | null,
  hasEpochs: boolean,
  hasPerClass: boolean,
): PageCommand[] {
  return [
    ...(ckpt
      ? [
          { id: 'run-copy-val-cli', label: 'Copy checkpoint val CLI', match: ['folo val'], icon: Copy, run: () => void copyText(ckpt.val, 'val CLI command') },
          { id: 'run-copy-predict-cli', label: 'Copy checkpoint predict CLI', match: ['folo predict'], icon: Copy, run: () => void copyText(ckpt.predict, 'predict CLI command') },
        ]
      : []),
    ...(hasEpochs ? exportActions(getRun, getEpochs, getClasses, getDatasetName, hasPerClass) : []),
  ];
}
