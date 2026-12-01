// Builds the `folo train` CLI command for a TrainConfig (inverse of `crates/folo-cli/src/train/config.rs`, verified by
// `crates/folo-cli/tests/studio_cli.rs` via `trainCli.fixtures.json`).

import type { Model, TrainConfig } from '$lib/api/types';
import { DEFAULT_MAX_PREEMPT_RETRIES, validPreemptRetries } from '$lib/cloud';

/** Where the run's weights come from in the command: a file (or published name) the CLI opens, or a placeholder. */
export type WeightsRef = { kind: 'path'; value: string } | { kind: 'placeholder'; value: string; file: string };

/** Resolves `--weights` for local CLI runs: published id, server `Model.path`, or `<path to file.folo>` placeholder. */
export function weightsRef(id: string, model: Model | undefined): WeightsRef {
  if (model?.source === 'published') return { kind: 'path', value: model.id };
  const path = modelPath(model);
  if (path) return { kind: 'path', value: path };
  const file = `${model?.name ?? id}.folo`;
  return { kind: 'placeholder', value: `<path to ${file}>`, file };
}

/** The server's path of a model's file (`Model.path`, missing from older servers). */
export const modelPath = (model: Model | undefined): string | null => model?.path || null;

type Value = string | number | readonly number[] | boolean | null | undefined;

interface Flag {
  flag: string;
  get: (c: TrainConfig, ctx: Context) => Value;
  default?: string;
  always?: boolean;
}

interface Context {
  data: string;
  weights: WeightsRef | null;
}

/** `folo train`'s flags in the order the command lists them. */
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
  { flag: '--offer', get: (c) => (c.compute?.connection_id ? (c.compute.offer_id || null) : null) },
  { flag: '--max-hours', get: (c) => (c.compute?.connection_id ? (c.compute.max_hours ?? null) : null), default: '12' },
  { flag: '--disk-gb', get: (c) => (c.compute?.connection_id ? (c.compute.disk_gb ?? null) : null) },
];

/** The shell the command is written for ("In PowerShell:"). */
export const SHELL = 'PowerShell';

/** PowerShell-safe word quoting: bare when plain (except `--%`), else single-quoted with ASCII & typographic quotes doubled. */
export const quote = (word: string): string =>
  /^[\w%+=:./\\-]+$/.test(word) && word !== '--%' ? word : `'${word.replace(/['‘’‚‛]/g, '$&$&')}'`;

export interface TrainCommand {
  /** The arguments after `folo`, as the CLI receives them. */
  argv: string[];
  /** One segment per flag, quoted (`folo train`, `--data D:/x`, …). */
  parts: string[];
  /** The command line. */
  line: string;
  /** The weights file named by placeholder (not runnable as-is), else null. */
  placeholder: string | null;
}

/** CLI override flag enabling the GPU VRAM-budget auto-batch prober (`TrainConfig.auto_batch`). */
export const AUTO_BATCH_FLAG = '--set auto_batch=true';

const SINGLE_QUOTE = /['‘’‚‛]/;

/** Splits a PowerShell CLI command line into top-level flag segments, ignoring ` --` inside single-quoted strings. */
export function splitCliFlags(line: string): string[] {
  const parts: string[] = [];
  let start = 0;
  let inQuote = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (SINGLE_QUOTE.test(ch)) {
      if (inQuote && i + 1 < line.length && SINGLE_QUOTE.test(line[i + 1]!)) i++;
      else inQuote = !inQuote;
      continue;
    }
    if (!inQuote && ch === ' ' && line.startsWith('--', i + 1)) {
      parts.push(line.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(line.slice(start));
  return parts;
}

/** Appends `--set auto_batch=true` to a structured CLI preview (`parts` and `line`) without mutating inputs. */
export function withAutoBatch(parts: readonly string[], line: string): { parts: string[]; line: string } {
  const has = parts.some((p) => {
    const t = p.trim();
    return t === AUTO_BATCH_FLAG || t === '--set=auto_batch=true';
  });
  return has ? { parts: [...parts], line } : { parts: [...parts, AUTO_BATCH_FLAG], line: `${line} ${AUTO_BATCH_FLAG}` };
}

function normalizeServerUrl(raw: string): string | null {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    return /^https?:$/i.test(parsed.protocol) ? parsed.toString().replace(/\/+$/, '') : null;
  } catch {
    return trimmed;
  }
}

/** Resolves `--server` URL for CLI handoffs: explicit `configuredUrl`, else `origin` in live mode, else null. */
export function cliServerUrl(configuredUrl: string, mode: string, origin = typeof location !== 'undefined' ? location.origin : ''): string | null {
  const explicit = normalizeServerUrl(configuredUrl);
  if (explicit) return explicit;
  return mode === 'live' && /^https?:\/\//i.test(origin) ? normalizeServerUrl(origin) : null;
}

function pushFlag(argv: string[], parts: string[], flag: string, words: string[], raw = false) {
  // Attach values starting with `-` as `--flag=value` so clap never reads them as flags.
  if (words.length === 1 && words[0]?.startsWith('-')) {
    const joined = `${flag}=${words[0]}`;
    argv.push(joined);
    parts.push(quote(joined));
    return;
  }
  argv.push(flag, ...words);
  parts.push(`${flag} ${(raw ? words : words.map(quote)).join(' ')}`);
}

/** Builds a `folo train` CLI command from `config`, dataset `data` path, optional `model`, and local/cloud options. */
export function trainCommand(
  config: TrainConfig,
  data: string,
  model?: Model,
  opts?: { autoBatch?: boolean; maxPreemptRetries?: number | null; serverUrl?: string | null },
): TrainCommand {
  const isCloud = !!config.compute?.connection_id;
  const weights: WeightsRef | null = config.weights ? (isCloud ? { kind: 'path', value: config.weights } : weightsRef(config.weights, model)) : null;
  const ctx: Context = { data, weights };
  const argv = ['train'];
  const parts = ['folo train'];
  for (const f of FLAGS) {
    const v = f.get(config, ctx);
    if (v === null || v === undefined || v === false) continue;
    if (v === true) {
      argv.push(f.flag);
      parts.push(f.flag);
      continue;
    }
    const words = Array.isArray(v) ? v.map(String) : [String(v)];
    if (!f.always && words.join(' ') === f.default) continue;
    pushFlag(argv, parts, f.flag, words, f.flag === '--weights' && weights?.kind === 'placeholder');
  }
  const retries = opts?.maxPreemptRetries;
  if (isCloud && validPreemptRetries(retries) && retries !== DEFAULT_MAX_PREEMPT_RETRIES) pushFlag(argv, parts, '--max-preempt-retries', [String(retries)]);
  const server = opts?.serverUrl?.trim();
  if (isCloud && server) pushFlag(argv, parts, '--server', [server]);
  if (opts?.autoBatch && !isCloud) {
    argv.push('--set', 'auto_batch=true');
    parts.push(AUTO_BATCH_FLAG);
  }
  return { argv, parts, line: parts.join(' '), placeholder: weights?.kind === 'placeholder' ? weights.file : null };
}

/** The command a server built for the run (preferred over Studio's own when present). */
export const serverCommand = (est: { cli?: string | null } | null | undefined): string | null => est?.cli || null;
