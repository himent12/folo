// Pure CLI command builders for Model Detail ExportDialog (`folo export`, `folo val`, `folo predict`, `folo quantize`).
import type { ExportFormat, Model, OnnxSwitches } from '$lib/api/types';
import { quote, weightsRef } from '$lib/trainCli';

export type OnnxDynamicAxes = 'static' | 'batch' | 'hw' | 'full';
export type PredictSnippetMode = 'standard' | 'sahi' | 'tta' | 'track';
export type QuantizePreset = 'auto' | 'accurate' | 'p5-tail' | 'none';

export interface ModelCliResult {
  line: string;
  placeholder: string | null;
}

export const ONNX_AXES_OPTIONS: readonly { value: OnnxDynamicAxes; label: string; desc: string }[] = [
  { value: 'static', label: 'Static', desc: 'Fixed batch 1 and training H×W.' },
  { value: 'batch', label: 'Batch', desc: 'Symbolic batch, fixed H×W (`--dynamic-batch`).' },
  { value: 'hw', label: 'H×W', desc: 'Fixed batch 1, symbolic H×W in multiples of 32 (`--dynamic-hw`).' },
  { value: 'full', label: 'Full', desc: 'Symbolic batch, height and width (`--dynamic`).' },
];

export const PREDICT_SNIPPET_OPTIONS: readonly { value: PredictSnippetMode; label: string; desc: string }[] = [
  { value: 'standard', label: 'Standard', desc: 'Single-pass inference on images or a folder.' },
  { value: 'sahi', label: 'SAHI tiled', desc: 'Overlapping 640 px crops (`--tile 640 --tile-overlap 0.2`) for small objects.' },
  { value: 'tta', label: 'TTA', desc: 'Multi-scale + horizontal flip ensembling (`--tta`).' },
  { value: 'track', label: 'ByteTrack', desc: 'Multi-object tracking across ordered frames (`--track`).' },
];

export const QUANTIZE_PRESET_OPTIONS: readonly { value: QuantizePreset; label: string; desc: string }[] = [
  { value: 'auto', label: 'Auto 5%', desc: 'Sensitivity-ranked selective f32 (`--f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35`). Run with `folo predict --precision int8`.' },
  { value: 'accurate', label: '10% f32', desc: 'Higher-sensitivity selective f32 budget (`--max-f32-macs 0.10 --sqnr-threshold 40`) to protect accuracy on hard layers.' },
  { value: 'p5-tail', label: 'P5 tail', desc: 'Keep `neck.out5.*` in f32 (`--f32-policy p5-tail`) and quantize all other eligible convs to int8.' },
  { value: 'none', label: 'Full int8', desc: 'Quantize every eligible backbone and neck conv to int8 (`--f32-policy none`).' },
];

const flagPart = (flag: string, value: string) => (value.startsWith('-') ? quote(`${flag}=${value}`) : `${flag} ${quote(value)}`);

function modelFlag(model: Model): { part: string; placeholder: string | null } {
  const ref = weightsRef(model.id, model);
  if (ref.kind === 'placeholder') return { part: `--model ${ref.value}`, placeholder: ref.file };
  return { part: flagPart('--model', ref.value), placeholder: null };
}

/** Converts UI ONNX export options into the server's `OnnxSwitches` payload. */
export function onnxSwitchesForRequest(opts: {
  decode: boolean;
  half: boolean;
  axes: OnnxDynamicAxes;
  supportsSplitAxes: boolean;
}): OnnxSwitches {
  const base = { decode: opts.decode, half: opts.half };
  if (opts.axes === 'full') return { ...base, dynamic: true };
  if (opts.supportsSplitAxes && (opts.axes === 'batch' || opts.axes === 'hw')) {
    return { ...base, dynamic: false, dynamic_batch: opts.axes === 'batch', dynamic_hw: opts.axes === 'hw' };
  }
  return { ...base, dynamic: false };
}

const AXES_FLAG: Partial<Record<OnnxDynamicAxes, string>> = { full: '--dynamic', batch: '--dynamic-batch', hw: '--dynamic-hw' };
const PREDICT_FLAGS: Record<PredictSnippetMode, readonly string[]> = {
  standard: [],
  sahi: ['--tile', '640', '--tile-overlap', '0.2'],
  tta: ['--tta'],
  track: ['--track'],
};
const QUANTIZE_FLAGS: Record<QuantizePreset, readonly string[]> = {
  auto: ['--f32-policy', 'auto', '--max-f32-macs', '0.05', '--sqnr-threshold', '35'],
  accurate: ['--f32-policy', 'auto', '--max-f32-macs', '0.10', '--sqnr-threshold', '40'],
  'p5-tail': ['--f32-policy', 'p5-tail'],
  none: ['--f32-policy', 'none'],
};

/** Builds a copy-ready `folo export` command. */
export function buildExportCli(model: Model, opts: { format: ExportFormat; decode: boolean; half: boolean; axes: OnnxDynamicAxes }): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo export', part, '--format', opts.format];
  if (opts.format === 'onnx') {
    if (opts.decode) parts.push('--decode');
    if (AXES_FLAG[opts.axes]) parts.push(AXES_FLAG[opts.axes]!);
    if (opts.half) parts.push('--half');
  }
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo val` command, optionally with `--save-thresholds`. */
export function buildValCli(
  model: Model,
  opts?: { datasetPath?: string | null; split?: string | null; saveThresholds?: boolean; thresholdsPath?: string },
): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo val', part, opts?.datasetPath ? flagPart('--data', opts.datasetPath) : '--data <dataset>'];
  if (opts?.split && opts.split !== 'val') parts.push('--split', opts.split);
  if (opts?.saveThresholds !== false) parts.push(flagPart('--save-thresholds', opts?.thresholdsPath?.trim() || 'thresholds.json'));
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo predict` snippet with optional `--thresholds`. */
export function buildPredictCli(model: Model, mode: PredictSnippetMode, opts?: { thresholdsPath?: string | null }): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo predict', part, mode === 'track' ? '<frames_dir>' : '<images>'];
  if (opts?.thresholdsPath) parts.push(flagPart('--thresholds', opts.thresholdsPath));
  parts.push(...PREDICT_FLAGS[mode]);
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo quantize` int8 calibration command. */
export function buildQuantizeCli(model: Model, preset: QuantizePreset): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  return { line: ['folo quantize', part, '--data', '<dataset>', ...QUANTIZE_FLAGS[preset]].join(' '), placeholder };
}
