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

function fileBasename(name: string): string {
  const norm = name.replace(/\\/g, '/');
  const slash = norm.lastIndexOf('/');
  return slash >= 0 ? norm.slice(slash + 1) : norm;
}

function matchNamedMeta<F extends { name: string }>(
  chunk: readonly F[],
  meta: readonly UploadImageMeta[],
  chunkOffset: number,
): (UploadImageMeta | undefined)[] {
  const out: (UploadImageMeta | undefined)[] = chunk.map(() => undefined);
  const used = new Set<number>();

  // Pass 1: resolve all exact verbatim filename matches across the chunk first so a nested file
  // sharing a basename never steals an exact match from an earlier/later top-level file.
  for (let i = 0; i < chunk.length; i++) {
    const fileName = chunk[i]!.name;
    for (let j = 0; j < meta.length; j++) {
      if (!used.has(j) && meta[j]!.file === fileName) {
        used.add(j);
        out[i] = meta[j];
        break;
      }
    }
  }

  // Pass 2: resolve unambiguous basename matches only among remaining unmatched files & meta entries.
  // Count basenames across ALL metadata entries so an ambiguous basename (e.g. dir1/dup.jpg +
  // dir2/dup.jpg) never guesses the remaining entry after one exact path matched in Pass 1.
  const metaBaseCounts = new Map<string, number>();
  for (let j = 0; j < meta.length; j++) {
    if (!meta[j]!.file) continue;
    const base = fileBasename(meta[j]!.file!);
    metaBaseCounts.set(base, (metaBaseCounts.get(base) ?? 0) + 1);
  }
  const fileBaseCounts = new Map<string, number>();
  for (let i = 0; i < chunk.length; i++) {
    if (out[i] !== undefined) continue;
    const base = fileBasename(chunk[i]!.name);
    fileBaseCounts.set(base, (fileBaseCounts.get(base) ?? 0) + 1);
  }
  for (let i = 0; i < chunk.length; i++) {
    if (out[i] !== undefined) continue;
    const base = fileBasename(chunk[i]!.name);
    if (metaBaseCounts.get(base) === 1 && fileBaseCounts.get(base) === 1) {
      for (let j = 0; j < meta.length; j++) {
        const mf = meta[j]!.file;
        if (!used.has(j) && mf && fileBasename(mf) === base) {
          used.add(j);
          out[i] = meta[j];
          break;
        }
      }
    }
    if (out[i] === undefined) {
      const posIdx = chunkOffset + i;
      if (posIdx < meta.length && !used.has(posIdx) && !meta[posIdx]!.file) {
        used.add(posIdx);
        out[i] = meta[posIdx];
      }
    }
  }
  return out;
}

/**
 * Selects the upload metadata entries matching a single multipart `chunk` starting at `chunkOffset`.
 * Slices positionally when entries omit `file`; otherwise resolves verbatim exact matches across
 * the chunk before falling back to unambiguous basenames so multi-chunk uploads never send
 * unmatched metadata entries.
 */
export function selectChunkMeta<F extends { name: string }>(
  chunk: readonly F[],
  chunkOffset: number,
  meta?: readonly UploadImageMeta[],
): UploadImageMeta[] | undefined {
  if (!meta || meta.length === 0 || chunk.length === 0) return undefined;
  if (meta.every((m) => !m.file)) {
    const slice = meta.slice(chunkOffset, chunkOffset + chunk.length);
    return slice.length > 0 ? slice : undefined;
  }
  const out = matchNamedMeta(chunk, meta, chunkOffset).filter((m): m is UploadImageMeta => m !== undefined);
  return out.length > 0 ? out : undefined;
}

/** Matches each file in a chunk to its corresponding `UploadImageMeta` entry (or `undefined`). */
export function matchChunkMeta<F extends { name: string }>(
  chunk: readonly F[],
  meta?: readonly UploadImageMeta[],
): (UploadImageMeta | undefined)[] {
  if (!meta || meta.length === 0) return chunk.map(() => undefined);
  if (meta.every((m) => !m.file)) return chunk.map((_, i) => meta[i]);
  return matchNamedMeta(chunk, meta, 0);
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
