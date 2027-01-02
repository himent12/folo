// Builds the `folo train` CLI command for a TrainConfig (inverse of `crates/folo-cli/src/train/config.rs`).
import type { Model, TrainConfig } from '$lib/api/types';
import { DEFAULT_MAX_PREEMPT_RETRIES, validPreemptRetries } from '$lib/cloud';

export type WeightsRef = { kind: 'path'; value: string } | { kind: 'placeholder'; value: string; file: string };
export interface TrainCommand { argv: string[]; parts: string[]; line: string; placeholder: string | null; }

export const modelPath = (model: Model | undefined): string | null => model?.path || null;

export function weightsRef(id: string, model: Model | undefined): WeightsRef {
  if (model?.source === 'published') return { kind: 'path', value: model.id };
  const path = modelPath(model);
  if (path) return { kind: 'path', value: path };
  const file = `${model?.name ?? id}.folo`;
  return { kind: 'placeholder', value: `<path to ${file}>`, file };
}

type Value = string | number | readonly number[] | boolean | null | undefined;
interface Context { data: string; weights: WeightsRef | null; }
interface Flag { flag: string; get: (c: TrainConfig, ctx: Context) => Value; default?: string; always?: boolean; }
const cloudOpt = <T>(c: TrainConfig, pick: (x: NonNullable<TrainConfig['compute']>) => T) => (c.compute?.connection_id ? pick(c.compute) : null);

export const FLAGS: readonly Flag[] = [
  { flag: '--data', get: (_, x) => x.data, always: true },
  { flag: '--model', get: (c, x) => (x.weights ? null : c.arch), default: 'folo-n', always: true },
  { flag: '--weights', get: (_, x) => x.weights?.value },
  { flag: '--epochs', get: (c) => c.epochs, default: '100', always: true },
  { flag: '--batch', get: (c) => c.batch, default: '16', always: true },
  { flag: '--imgsz', get: (c) => c.imgsz, default: '640', always: true },
  { flag: '--device', get: (c) => (c.compute?.connection_id ? null : c.device), default: 'auto' },
  { flag: '--optimizer', get: (c) => c.optimizer, default: 'auto' },
  { flag: '--lr0', get: (c) => c.lr0, default: '0.01' },
  { flag: '--amp', get: (c) => !!c.amp },
  { flag: '--head', get: (c, x) => (c.head === 'o2o' ? 'o2o' : x.weights ? 'o2m' : null) },
  { flag: '--mosaic', get: (c) => c.augment.mosaic, default: '1' },
  { flag: '--mixup', get: (c) => c.augment.mixup, default: '0' },
  { flag: '--hsv', get: (c) => c.augment.hsv, default: '0.015 0.7 0.4' },
  { flag: '--fliplr', get: (c) => c.augment.fliplr, default: '0.5' },
  { flag: '--scale', get: (c) => c.augment.scale, default: '0.5' },
  { flag: '--translate', get: (c) => c.augment.translate, default: '0.1' },
  { flag: '--close-mosaic', get: (c) => c.augment.close_mosaic, default: '10' },
  { flag: '--seed', get: (c) => c.seed, default: '0' },
  { flag: '--name', get: (c) => c.name.trim() || null },
  { flag: '--cloud', get: (c) => c.compute?.connection_id || null },
  { flag: '--offer', get: (c) => cloudOpt(c, (x) => x.offer_id || null) },
  { flag: '--swarm-size', get: (c) => cloudOpt(c, (x) => x.swarm_size ?? null), default: '1' },
  { flag: '--max-hours', get: (c) => cloudOpt(c, (x) => x.max_hours ?? null), default: '12' },
  { flag: '--disk-gb', get: (c) => cloudOpt(c, (x) => x.disk_gb ?? null) },
];

export const SHELL = 'PowerShell', AUTO_BATCH_FLAG = '--set auto_batch=true';
const SINGLE_QUOTE = /['‘’‚‛]/;
export const quote = (word: string): string =>
  /^[\w%+=:./\\-]+$/.test(word) && word !== '--%' ? word : `'${word.replace(/['‘’‚‛]/g, '$&$&')}'`;
/** Formats a CLI `--flag value` pair safely, joining negative values with `=`. */
export const flagArg = (flag: string, value: string): string => (value.startsWith('-') ? quote(`${flag}=${value}`) : `${flag} ${quote(value)}`);

export function splitCliFlags(line: string): string[] {
  const parts: string[] = [];
  let start = 0, inQuote = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (SINGLE_QUOTE.test(ch)) {
      if (inQuote && i + 1 < line.length && SINGLE_QUOTE.test(line[i + 1]!)) i++;
      else inQuote = !inQuote;
    } else if (!inQuote && ch === ' ' && line.startsWith('--', i + 1)) (parts.push(line.slice(start, i)), (start = i + 1));
  }
  return (parts.push(line.slice(start)), parts);
}

export function withAutoBatch(parts: readonly string[], line: string): { parts: string[]; line: string } {
  const has = parts.some((p) => { const t = p.trim(); return t === AUTO_BATCH_FLAG || t === '--set=auto_batch=true'; });
  return has ? { parts: [...parts], line } : { parts: [...parts, AUTO_BATCH_FLAG], line: `${line} ${AUTO_BATCH_FLAG}` };
}

function normalizeServerUrl(raw: string): string | null {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return null;
  try { const parsed = new URL(trimmed); return /^https?:$/i.test(parsed.protocol) ? parsed.toString().replace(/\/+$/, '') : null; }
  catch { return trimmed; }
}

export const cliServerUrl = (configuredUrl: string, mode: string, origin = typeof location !== 'undefined' ? location.origin : ''): string | null =>
  normalizeServerUrl(configuredUrl) ?? (mode === 'live' && /^https?:\/\//i.test(origin) ? normalizeServerUrl(origin) : null);

function pushFlag(argv: string[], parts: string[], flag: string, words: string[], raw = false) {
  if (words.length === 1 && words[0]?.startsWith('-')) {
    const joined = `${flag}=${words[0]}`;
    argv.push(joined); parts.push(quote(joined));
  } else {
    argv.push(flag, ...words);
    parts.push(`${flag} ${(raw ? words : words.map(quote)).join(' ')}`);
  }
}

export function trainCommand(
  config: TrainConfig, data: string, model?: Model,
  opts?: { autoBatch?: boolean; maxPreemptRetries?: number | null; serverUrl?: string | null },
): TrainCommand {
  const isCloud = !!config.compute?.connection_id;
  const weights: WeightsRef | null = config.weights ? (isCloud ? { kind: 'path', value: config.weights } : weightsRef(config.weights, model)) : null;
  const ctx: Context = { data, weights }, argv = ['train'], parts = ['folo train'];
  for (const f of FLAGS) {
    const v = f.get(config, ctx);
    if (v === null || v === undefined || v === false) continue;
    if (v === true) { argv.push(f.flag); parts.push(f.flag); continue; }
    const words = Array.isArray(v) ? v.map(String) : [String(v)];
    if (!f.always && words.join(' ') === f.default) continue;
    pushFlag(argv, parts, f.flag, words, f.flag === '--weights' && weights?.kind === 'placeholder');
  }
  const retries = opts?.maxPreemptRetries, server = opts?.serverUrl?.trim();
  if (isCloud && validPreemptRetries(retries) && retries !== DEFAULT_MAX_PREEMPT_RETRIES) pushFlag(argv, parts, '--max-preempt-retries', [String(retries)]);
  if (isCloud && server) pushFlag(argv, parts, '--server', [server]);
  if (opts?.autoBatch && !isCloud) (argv.push('--set', 'auto_batch=true'), parts.push(AUTO_BATCH_FLAG));
  return { argv, parts, line: parts.join(' '), placeholder: weights?.kind === 'placeholder' ? weights.file : null };
}

export const serverCommand = (est: { cli?: string | null } | null | undefined): string | null => est?.cli || null;
