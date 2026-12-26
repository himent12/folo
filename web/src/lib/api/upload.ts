// Chunked multipart uploads for labeling jobs (under the server's 64 MiB request cap).
import type { LabelImagesAdded, UploadImageMeta } from './types';

export const UPLOAD_CHUNK_BYTES = 48 * 2 ** 20;
export const UPLOAD_CHUNK_FILES = 50;
/** Server cap on the multipart `meta` JSON field (`MAX_META_BYTES` in `bench_label.rs`). */
export const UPLOAD_CHUNK_META_BYTES = 4 * 2 ** 20;
/** Server cap on total proposed boxes across all entries in one upload (`MAX_META_TOTAL_BOXES`). */
export const UPLOAD_CHUNK_META_BOXES = 50_000;
/** Server cap on boxes for a single image (`crate::label::prompt::MAX_BOXES`). */
export const UPLOAD_MAX_BOXES_PER_IMAGE = 1_000;
export interface UploadProgress { sent: number; total: number; }
export interface UploadChunkLimits {
  maxBytes?: number; maxFiles?: number; maxMetaBytes?: number; maxMetaBoxes?: number;
  maxBoxesPerImage?: number; makeError?: (message: string) => Error;
}
export interface ResolvedUploadMeta { readonly positional: boolean; readonly entries: readonly (UploadImageMeta | undefined)[]; }

const utf8Encoder = new TextEncoder();
const utf8ByteLength = (s: string) => utf8Encoder.encode(s).byteLength;
const fileBasename = (name: string) => { const norm = name.replace(/\\/g, '/'), i = norm.lastIndexOf('/'); return i >= 0 ? norm.slice(i + 1) : norm; };
const defaultErr = (message: string) => new Error(message);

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

/**
 * Resolves upload metadata across the FULL file list once before chunking, enforcing the exact
 * Rust `attach_upload_meta` contract (all-named vs positional, verbatim exact match before unambiguous basename).
 */
export function resolveUploadMeta<F extends { name: string }>(
  files: readonly F[], meta?: readonly UploadImageMeta[], makeError: (message: string) => Error = defaultErr,
): ResolvedUploadMeta {
  if (!meta?.length) return { positional: false, entries: files.map(() => undefined) };
  const namedCount = meta.filter((m) => m.file !== undefined && m.file !== null).length;
  if (namedCount > 0 && namedCount < meta.length) throw makeError('meta entries must either all specify `file` or all omit `file`');
  if (namedCount === 0) {
    if (meta.length !== files.length) throw makeError(`meta has ${meta.length} entries for ${files.length} uploaded images (omit \`file\` only when counts match)`);
    return { positional: true, entries: [...meta] };
  }

  const byName = new Map<string, UploadImageMeta>();
  for (const m of meta) {
    const key = m.file ?? '';
    if (!key.trim()) throw makeError('meta entry `file` must not be empty');
    if (byName.has(key)) throw makeError(`duplicate meta entry for file '${key}'`);
    byName.set(key, m);
  }

  const entries: (UploadImageMeta | undefined)[] = files.map(() => undefined);
  const matchedKeys = new Set<string>();
  const matchPass = (keyOf: (name: string) => string, dupMsg: (k: string) => string) => {
    const counts = new Map<string, number>();
    for (let i = 0; i < files.length; i++) if (entries[i] === undefined) { const k = keyOf(files[i]!.name); counts.set(k, (counts.get(k) ?? 0) + 1); }
    for (let i = 0; i < files.length; i++) {
      if (entries[i] !== undefined) continue;
      const k = keyOf(files[i]!.name);
      if (byName.has(k) && !matchedKeys.has(k)) {
        if ((counts.get(k) ?? 0) > 1) throw makeError(dupMsg(k));
        matchedKeys.add(k);
        entries[i] = byName.get(k);
      }
    }
  };
  matchPass((n) => n, (k) => `multiple uploaded images share file name '${k}'; disambiguate or match positionally`);
  if (matchedKeys.size < byName.size) matchPass(fileBasename, (k) => `meta basename '${k}' matches multiple uploaded images; specify full filenames or match positionally`);
  if (matchedKeys.size !== byName.size) {
    for (const key of byName.keys()) if (!matchedKeys.has(key)) throw makeError(`meta references '${key}', which was not in the uploaded images`);
  }
  return { positional: false, entries };
}

/** Builds the outgoing `meta` JSON array for one multipart chunk from a pre-resolved `ResolvedUploadMeta`. */
export function sliceChunkMeta<F extends { name: string }>(chunk: readonly F[], chunkOffset: number, resolved: ResolvedUploadMeta): UploadImageMeta[] | undefined {
  if (!chunk.length) return undefined;
  const out: UploadImageMeta[] = [];
  for (let i = 0; i < chunk.length; i++) {
    const m = resolved.entries[chunkOffset + i];
    if (m) out.push(resolved.positional ? m : { ...m, file: chunk[i]!.name });
  }
  return out.length ? out : undefined;
}

/** Matches each file in a single request chunk to its corresponding `UploadImageMeta` entry (or `undefined`). */
export const matchChunkMeta = <F extends { name: string }>(chunk: readonly F[], meta?: readonly UploadImageMeta[], makeError?: (message: string) => Error): (UploadImageMeta | undefined)[] =>
  [...resolveUploadMeta(chunk, meta, makeError).entries];

/** Splits `files` into multipart chunks respecting image + serialized UTF-8 `meta` byte and box budgets. */
export function chunkFilesWithMeta<F extends { name: string; size: number }>(files: readonly F[], resolved?: ResolvedUploadMeta, limits?: UploadChunkLimits): F[][] {
  const maxBytes = limits?.maxBytes ?? UPLOAD_CHUNK_BYTES, maxFiles = limits?.maxFiles ?? UPLOAD_CHUNK_FILES;
  const maxMetaBytes = limits?.maxMetaBytes ?? UPLOAD_CHUNK_META_BYTES, maxMetaBoxes = limits?.maxMetaBoxes ?? UPLOAD_CHUNK_META_BOXES;
  const maxBoxesPerImage = limits?.maxBoxesPerImage ?? UPLOAD_MAX_BOXES_PER_IMAGE, makeError = limits?.makeError ?? defaultErr;
  const out: F[][] = [];
  let cur: F[] = [], imageBytes = 0, metaBytes = 0, metaCount = 0, metaBoxes = 0;

  for (let i = 0; i < files.length; i++) {
    const f = files[i]!, rawMeta = resolved?.entries[i];
    let entryBytes = 0, entryBoxes = 0;
    if (rawMeta) {
      const outgoing = resolved!.positional ? rawMeta : { ...rawMeta, file: f.name };
      entryBytes = utf8ByteLength(JSON.stringify(outgoing));
      entryBoxes = outgoing.boxes?.length ?? 0;
      if (entryBoxes > maxBoxesPerImage) throw makeError(`meta for '${f.name}' has ${entryBoxes} boxes (an image takes at most ${maxBoxesPerImage} boxes)`);
      if (entryBoxes > maxMetaBoxes) throw makeError(`meta for '${f.name}' has ${entryBoxes} boxes (exceeds the ${maxMetaBoxes}-box per-request limit)`);
      if (2 + entryBytes > maxMetaBytes) throw makeError(`meta for '${f.name}' is ${2 + entryBytes} UTF-8 bytes (exceeds the ${maxMetaBytes}-byte limit)`);
    }
    const nextMetaBytes = entryBytes === 0 ? metaBytes : metaCount === 0 ? 2 + entryBytes : metaBytes + 1 + entryBytes;
    if (cur.length && (cur.length >= maxFiles || imageBytes + f.size + nextMetaBytes > maxBytes || nextMetaBytes > maxMetaBytes || metaBoxes + entryBoxes > maxMetaBoxes)) {
      out.push(cur); cur = []; imageBytes = metaBytes = metaCount = metaBoxes = 0;
    }
    cur.push(f); imageBytes += f.size;
    if (entryBytes > 0) { metaBytes = metaCount === 0 ? 2 + entryBytes : metaBytes + 1 + entryBytes; metaCount++; metaBoxes += entryBoxes; }
  }
  if (cur.length) out.push(cur);
  return out;
}

export const chunkFiles = <F extends { size: number }>(files: readonly F[], maxBytes = UPLOAD_CHUNK_BYTES, maxFiles = UPLOAD_CHUNK_FILES): F[][] =>
  chunkFilesWithMeta(files as readonly (F & { name: string })[], undefined, { maxBytes, maxFiles });

export async function uploadInChunks<F extends { name: string; size: number }>(
  files: readonly F[], send: (chunk: F[], offset: number) => Promise<LabelImagesAdded>,
  onprogress?: (p: UploadProgress) => void, resolved?: ResolvedUploadMeta, limits?: UploadChunkLimits, signal?: AbortSignal,
): Promise<LabelImagesAdded | null> {
  const parts: LabelImagesAdded[] = [];
  let sent = 0;
  for (const chunk of chunkFilesWithMeta(files, resolved, limits)) {
    if (signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');
    try { parts.push(await send(chunk, sent)); }
    catch (e) {
      if ((e instanceof DOMException || e instanceof Error) && e.name === 'AbortError') throw e;
      const done = mergeAdded(parts);
      throw done ? new UploadIncomplete(done, files.length - sent, e) : e;
    }
    sent += chunk.length;
    onprogress?.({ sent, total: files.length });
  }
  return mergeAdded(parts);
}
