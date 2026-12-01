// Chunked multipart uploads for labeling jobs (under the server's 64 MiB request cap).
import type { LabelImagesAdded } from './types';

/** Max bytes per upload chunk (under the server's 64 MiB cap). */
export const UPLOAD_CHUNK_BYTES = 48 * 2 ** 20;
/** Max files per upload chunk. */
export const UPLOAD_CHUNK_FILES = 50;

/** Upload progress: files sent so far out of total. */
export interface UploadProgress {
  sent: number;
  total: number;
}

/** Splits `files` in order into chunks bounded by `maxBytes` and `maxFiles` (oversized single files go alone). */
export function chunkFiles<F extends { size: number }>(files: readonly F[], maxBytes = UPLOAD_CHUNK_BYTES, maxFiles = UPLOAD_CHUNK_FILES): F[][] {
  const out: F[][] = [];
  let cur: F[] = [];
  let bytes = 0;
  for (const f of files) {
    if (cur.length && (cur.length >= maxFiles || bytes + f.size > maxBytes)) {
      out.push(cur);
      cur = [];
      bytes = 0;
    }
    cur.push(f);
    bytes += f.size;
  }
  if (cur.length) out.push(cur);
  return out;
}

/** Merges chunked upload answers in order, taking the latest job snapshot. */
export function mergeAdded(parts: readonly LabelImagesAdded[]): LabelImagesAdded | null {
  const last = parts.at(-1);
  return last ? { added: parts.flatMap((p) => p.added), skipped: parts.flatMap((p) => p.skipped), job: last.job } : null;
}

/** Error thrown when an upload fails after one or more earlier chunks already added images. */
export class UploadIncomplete extends Error {
  constructor(
    readonly added: LabelImagesAdded,
    readonly unsent: number,
    override readonly cause: unknown,
  ) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.name = 'UploadIncomplete';
  }
}

/** Sends `files` sequentially in chunks, merging responses or throwing `UploadIncomplete` on partial failure. */
export async function uploadInChunks<F extends { size: number }>(
  files: readonly F[],
  send: (chunk: F[]) => Promise<LabelImagesAdded>,
  onprogress?: (p: UploadProgress) => void,
): Promise<LabelImagesAdded | null> {
  const parts: LabelImagesAdded[] = [];
  let sent = 0;
  for (const chunk of chunkFiles(files)) {
    try {
      parts.push(await send(chunk));
    } catch (e) {
      const done = mergeAdded(parts);
      throw done ? new UploadIncomplete(done, files.length - sent, e) : e;
    }
    sent += chunk.length;
    onprogress?.({ sent, total: files.length });
  }
  return mergeAdded(parts);
}
