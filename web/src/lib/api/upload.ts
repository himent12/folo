// Chunked multipart uploads for labeling jobs (under the server's 64 MiB request cap).
import type { LabelImagesAdded, UploadImageMeta } from './types';

export const UPLOAD_CHUNK_BYTES = 48 * 2 ** 20;
export const UPLOAD_CHUNK_FILES = 50;
export interface UploadProgress { sent: number; total: number; }

export function chunkFiles<F extends { size: number }>(files: readonly F[], maxBytes = UPLOAD_CHUNK_BYTES, maxFiles = UPLOAD_CHUNK_FILES): F[][] {
  const out: F[][] = [];
  let cur: F[] = [];
  let bytes = 0;
  for (const f of files) {
    if (cur.length && (cur.length >= maxFiles || bytes + f.size > maxBytes)) { out.push(cur); cur = []; bytes = 0; }
    cur.push(f);
    bytes += f.size;
  }
  if (cur.length) out.push(cur);
  return out;
}

export function mergeAdded(parts: readonly LabelImagesAdded[]): LabelImagesAdded | null {
  const last = parts.at(-1);
  return last ? { added: parts.flatMap((p) => p.added), skipped: parts.flatMap((p) => p.skipped), job: last.job } : null;
}

export class UploadIncomplete extends Error {
  constructor(readonly added: LabelImagesAdded, readonly unsent: number, override readonly cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.name = 'UploadIncomplete';
  }
}

export interface ResolvedUploadMeta {
  readonly positional: boolean;
  readonly entries: readonly (UploadImageMeta | undefined)[];
}

function fileBasename(name: string): string {
  const norm = name.replace(/\\/g, '/');
  const slash = norm.lastIndexOf('/');
  return slash >= 0 ? norm.slice(slash + 1) : norm;
}

/**
 * Resolves upload metadata across the FULL file list once before chunking, enforcing the exact
 * Rust `attach_upload_meta` contract:
 * - entries must either all specify `file` or all omit `file` (positional counts must match);
 * - Pass 1 matches verbatim `m.file === f.name` across all files (rejecting duplicate filenames);
 * - Pass 2 matches unambiguous upload basenames (`basename(f.name) === m.file`) among remaining
 *   unmatched files and entries, rejecting ambiguous basenames and unmatched metadata references.
 */
export function resolveUploadMeta<F extends { name: string }>(
  files: readonly F[],
  meta?: readonly UploadImageMeta[],
  makeError: (message: string) => Error = (message) => new Error(message),
): ResolvedUploadMeta {
  if (!meta || meta.length === 0) {
    return { positional: false, entries: files.map(() => undefined) };
  }
  const namedCount = meta.filter((m) => m.file !== undefined && m.file !== null).length;
  if (namedCount > 0 && namedCount < meta.length) {
    throw makeError('meta entries must either all specify `file` or all omit `file`');
  }
  if (namedCount === 0) {
    if (meta.length !== files.length) {
      throw makeError(`meta has ${meta.length} entries for ${files.length} uploaded images (omit \`file\` only when counts match)`);
    }
    return { positional: true, entries: [...meta] };
  }

  const byName = new Map<string, UploadImageMeta>();
  for (const m of meta) {
    const key = m.file ?? '';
    if (!key.trim()) throw makeError('meta entry `file` must not be empty');
    if (byName.has(key)) throw makeError(`duplicate meta entry for file '${key}'`);
    byName.set(key, m);
  }

  const exactCounts = new Map<string, number>();
  for (const f of files) exactCounts.set(f.name, (exactCounts.get(f.name) ?? 0) + 1);

  const entries: (UploadImageMeta | undefined)[] = files.map(() => undefined);
  const matchedKeys = new Set<string>();

  // Pass 1: resolve verbatim exact filename matches across the entire upload first.
  for (let i = 0; i < files.length; i++) {
    const name = files[i]!.name;
    if (byName.has(name)) {
      if ((exactCounts.get(name) ?? 0) > 1) {
        throw makeError(`multiple uploaded images share file name '${name}'; disambiguate or match positionally`);
      }
      matchedKeys.add(name);
      entries[i] = byName.get(name);
    }
  }

  // Pass 2: resolve unambiguous upload-basename matches only among remaining unmatched files & keys.
  if (matchedKeys.size < byName.size) {
    const baseCounts = new Map<string, number>();
    for (let i = 0; i < files.length; i++) {
      if (entries[i] !== undefined) continue;
      const base = fileBasename(files[i]!.name);
      baseCounts.set(base, (baseCounts.get(base) ?? 0) + 1);
    }
    for (let i = 0; i < files.length; i++) {
      if (entries[i] !== undefined) continue;
      const base = fileBasename(files[i]!.name);
      if (byName.has(base) && !matchedKeys.has(base)) {
        if ((baseCounts.get(base) ?? 0) > 1) {
          throw makeError(`meta basename '${base}' matches multiple uploaded images; specify full filenames or match positionally`);
        }
        matchedKeys.add(base);
        entries[i] = byName.get(base);
      }
    }
  }

  if (matchedKeys.size !== byName.size) {
    for (const key of byName.keys()) {
      if (!matchedKeys.has(key)) {
        throw makeError(`meta references '${key}', which was not in the uploaded images`);
      }
    }
  }

  return { positional: false, entries };
}

/**
 * Builds the outgoing `meta` JSON array for one multipart chunk from a pre-resolved `ResolvedUploadMeta`.
 * Rewrites named entries' `file` field to the actual uploaded filename so the server matches verbatim.
 */
export function sliceChunkMeta<F extends { name: string }>(
  chunk: readonly F[],
  chunkOffset: number,
  resolved: ResolvedUploadMeta,
): UploadImageMeta[] | undefined {
  if (chunk.length === 0) return undefined;
  if (resolved.positional) {
    const slice = resolved.entries.slice(chunkOffset, chunkOffset + chunk.length).filter((m): m is UploadImageMeta => m !== undefined);
    return slice.length > 0 ? slice : undefined;
  }
  const out: UploadImageMeta[] = [];
  for (let i = 0; i < chunk.length; i++) {
    const m = resolved.entries[chunkOffset + i];
    if (!m) continue;
    out.push({ ...m, file: chunk[i]!.name });
  }
  return out.length > 0 ? out : undefined;
}

/** Matches each file in a single request chunk to its corresponding `UploadImageMeta` entry (or `undefined`). */
export function matchChunkMeta<F extends { name: string }>(
  chunk: readonly F[],
  meta?: readonly UploadImageMeta[],
  makeError?: (message: string) => Error,
): (UploadImageMeta | undefined)[] {
  return [...resolveUploadMeta(chunk, meta, makeError).entries];
}

export async function uploadInChunks<F extends { size: number }>(
  files: readonly F[],
  send: (chunk: F[], offset: number) => Promise<LabelImagesAdded>,
  onprogress?: (p: UploadProgress) => void,
): Promise<LabelImagesAdded | null> {
  const parts: LabelImagesAdded[] = [];
  let sent = 0;
  for (const chunk of chunkFiles(files)) {
    try { parts.push(await send(chunk, sent)); }
    catch (e) { const done = mergeAdded(parts); throw done ? new UploadIncomplete(done, files.length - sent, e) : e; }
    sent += chunk.length;
    onprogress?.({ sent, total: files.length });
  }
  return mergeAdded(parts);
}
