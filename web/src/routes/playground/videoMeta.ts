// Zero-dependency container header probe for local video frame duration (WebM/Matroska and MP4/MOV).
export const MIN_FRAME_STEP_SEC = 1 / 240;
export const MAX_FRAME_STEP_SEC = 2.0;

const HEAD_PROBE_BYTES = 512 * 1024;
const MAX_MOOV_BYTES = 2 * 1024 * 1024;
const MAX_TOP_BOXES = 64;

export const isValidFrameStep = (sec: number): boolean =>
  Number.isFinite(sec) && sec >= MIN_FRAME_STEP_SEC && sec <= MAX_FRAME_STEP_SEC;

/** Robustly summarizes positive inter-frame deltas (inlier mean around the median). */
export function summarizeFrameDeltas(deltas: number[]): number | null {
  const valid = deltas.filter((d) => Number.isFinite(d) && d > 0).sort((a, b) => a - b);
  if (!valid.length) return null;
  const median = valid[Math.floor(valid.length / 2)]!;
  let sum = 0, count = 0;
  for (const d of valid) if (d >= median * 0.5 && d <= median * 1.5) { sum += d; count++; }
  return count > 0 ? sum / count : median;
}

// --- WebM / Matroska (EBML) ---

const ID_SEGMENT = 0x18538067, ID_INFO = 0x1549a966, ID_TIMESTAMP_SCALE = 0x2ad7b1, ID_TRACKS = 0x1654ae6b;
const ID_TRACK_ENTRY = 0xae, ID_TRACK_NUMBER = 0xd7, ID_TRACK_TYPE = 0x83, ID_DEFAULT_DURATION = 0x23e383;
const ID_CLUSTER = 0x1f43b675, ID_CLUSTER_TIMESTAMP = 0xe7, ID_SIMPLE_BLOCK = 0xa3, ID_BLOCK_GROUP = 0xa0, ID_BLOCK = 0xa1;
const EBML_TERMINATORS = new Set([0x1a45dfa3, ID_SEGMENT, ID_INFO, ID_TRACKS, ID_CLUSTER, 0x114d9b74, 0x1c53bb6b, 0x1043a770, 0x1254c367, 0x1941a469]);

function readUintBe(buf: Uint8Array, pos: number, len: number): number {
  if (len <= 0 || len > 8 || pos + len > buf.length) return 0;
  let val = 0;
  for (let i = 0; i < len; i++) val = val * 256 + buf[pos + i]!;
  return val;
}

function readEbmlId(buf: Uint8Array, pos: number, end: number): { id: number; next: number } | null {
  if (pos >= end) return null;
  let len = 0;
  for (let mask = 0x80; mask >= 0x10; mask >>= 1) {
    len++;
    if (buf[pos]! & mask) return pos + len <= end ? { id: readUintBe(buf, pos, len), next: pos + len } : null;
  }
  return null;
}

function readEbmlSize(buf: Uint8Array, pos: number, end: number): { size: number | null; next: number } | null {
  if (pos >= end || buf[pos] === 0) return null;
  const b0 = buf[pos]!;
  let len = 1, mask = 0x80;
  while (len <= 8 && (b0 & mask) === 0) { len++; mask >>= 1; }
  if (len > 8 || pos + len > end) return null;
  const firstMask = mask - 1;
  let val = b0 & firstMask, allOnes = val === firstMask;
  for (let i = 1; i < len; i++) { const b = buf[pos + i]!; if (b !== 0xff) allOnes = false; val = val * 256 + b; }
  return { size: allOnes ? null : val, next: pos + len };
}

function readBlockHeader(buf: Uint8Array, pos: number, end: number): { track: number; relTs: number } | null {
  const trk = readEbmlSize(buf, pos, end);
  if (!trk || trk.size === null || trk.next + 2 > end) return null;
  const raw = (buf[trk.next]! << 8) | buf[trk.next + 1]!;
  return { track: trk.size, relTs: raw >= 0x8000 ? raw - 0x10000 : raw };
}

function walkEbml(
  buf: Uint8Array,
  start: number,
  end: number,
  opts: { unknownParent?: boolean; requireKnownSize?: boolean },
  fn: (id: number, dataStart: number, dataEnd: number, size: number | null) => boolean | void,
): number {
  let pos = start;
  while (pos < end) {
    const idR = readEbmlId(buf, pos, end);
    if (!idR) break;
    if (opts.unknownParent && EBML_TERMINATORS.has(idR.id)) return pos;
    const szR = readEbmlSize(buf, idR.next, end);
    if (!szR || (opts.requireKnownSize && szR.size === null)) break;
    const dataEnd = szR.size === null ? end : Math.min(end, szR.next + szR.size);
    if (dataEnd < szR.next || fn(idR.id, szR.next, dataEnd, szR.size) === false || dataEnd <= pos) break;
    pos = dataEnd;
  }
  return end;
}

/** Extracts the frame duration (in seconds) of a WebM / Matroska buffer from `DefaultDuration` or block timestamps. */
export function parseWebmFrameStep(buf: Uint8Array): number | null {
  if (buf.length < 4 || buf[0] !== 0x1a || buf[1] !== 0x45 || buf[2] !== 0xdf || buf[3] !== 0xa3) return null;
  let timestampScale = 1_000_000, videoTrack: number | null = null, defaultDurationNs: number | null = null;
  const timestamps: number[] = [];

  walkEbml(buf, 0, buf.length, {}, (id, segStart, segEnd) => {
    if (id !== ID_SEGMENT) return;
    let sp = segStart;
    while (sp < segEnd) {
      const sId = readEbmlId(buf, sp, segEnd);
      if (!sId) break;
      const sSz = readEbmlSize(buf, sId.next, segEnd);
      if (!sSz) break;
      const cStart = sSz.next, cEnd = sSz.size === null ? segEnd : Math.min(segEnd, cStart + sSz.size), unknownParent = sSz.size === null;
      let nextSp = cEnd;
      if (sId.id === ID_INFO) {
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent, requireKnownSize: true }, (iid, ds, _de, sz) => {
          if (iid === ID_TIMESTAMP_SCALE && sz! > 0 && sz! <= 8) { const sc = readUintBe(buf, ds, sz!); if (sc > 0) timestampScale = sc; }
        });
      } else if (sId.id === ID_TRACKS) {
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent }, (tid, ds, de) => {
          if (tid !== ID_TRACK_ENTRY) return;
          let num: number | null = null, type: number | null = null, defDur: number | null = null;
          walkEbml(buf, ds, de, { requireKnownSize: true }, (eid, eds, _ede, esz) => {
            if (eid === ID_TRACK_NUMBER) num = readUintBe(buf, eds, esz!);
            else if (eid === ID_TRACK_TYPE) type = readUintBe(buf, eds, esz!);
            else if (eid === ID_DEFAULT_DURATION) defDur = readUintBe(buf, eds, esz!);
          });
          if (type === 1 && videoTrack === null) { if (num !== null) videoTrack = num; if (defDur !== null && defDur > 0) defaultDurationNs = defDur; }
        });
        if (defaultDurationNs !== null && isValidFrameStep(defaultDurationNs / 1e9)) return false;
      } else if (sId.id === ID_CLUSTER && timestamps.length < 48) {
        let clusterTs = 0;
        const pushBlock = (bs: number, be: number) => {
          const blk = readBlockHeader(buf, bs, be);
          if (blk && (videoTrack === null || blk.track === videoTrack)) timestamps.push(clusterTs + blk.relTs);
        };
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent }, (clid, ds, de, sz) => {
          if (timestamps.length >= 48) return false;
          if (clid === ID_CLUSTER_TIMESTAMP && sz !== null) clusterTs = readUintBe(buf, ds, sz);
          else if (clid === ID_SIMPLE_BLOCK) pushBlock(ds, de);
          else if (clid === ID_BLOCK_GROUP) walkEbml(buf, ds, de, { requireKnownSize: true }, (bid, bds, bde) => { if (bid === ID_BLOCK) pushBlock(bds, bde); });
        });
      }
      if (nextSp <= sp) break;
      sp = nextSp;
    }
    return false;
  });

  if (defaultDurationNs !== null && isValidFrameStep(defaultDurationNs / 1e9)) return defaultDurationNs / 1e9;
  if (timestamps.length >= 2) {
    timestamps.sort((a, b) => a - b);
    const diffs = timestamps.slice(1).map((t, i) => t - timestamps[i]!).filter((d) => d > 0);
    const avgTicks = summarizeFrameDeltas(diffs);
    if (avgTicks !== null) { const sec = (avgTicks * timestampScale) / 1e9; if (isValidFrameStep(sec)) return sec; }
  }
  return null;
}

// --- MP4 / MOV (ISO BMFF) ---

const readU32 = (buf: Uint8Array, pos: number) => ((buf[pos]! << 24) | (buf[pos + 1]! << 16) | (buf[pos + 2]! << 8) | buf[pos + 3]!) >>> 0;
const readFourCC = (buf: Uint8Array, pos: number) => String.fromCharCode(buf[pos]!, buf[pos + 1]!, buf[pos + 2]!, buf[pos + 3]!);

interface BoxHeader { type: string; headerLen: number; size: number; bodyStart: number; end: number }

function readBox(buf: Uint8Array, pos: number, limit: number, maxSize = limit - pos): BoxHeader | null {
  if (pos + 8 > limit) return null;
  let size = readU32(buf, pos), headerLen = 8;
  const type = readFourCC(buf, pos + 4);
  if (size === 1) {
    if (pos + 16 > limit) return null;
    size = readU32(buf, pos + 8) * 4294967296 + readU32(buf, pos + 12);
    headerLen = 16;
  } else if (size === 0) size = maxSize;
  return size >= headerLen ? { type, headerLen, size, bodyStart: pos + headerLen, end: Math.min(limit, pos + size) } : null;
}

function walkBoxes(buf: Uint8Array, start: number, end: number, fn: (box: BoxHeader) => boolean | void): void {
  for (let pos = start; pos < end;) {
    const box = readBox(buf, pos, end);
    if (!box || box.end <= pos || fn(box) === false) break;
    pos = box.end;
  }
}

function parseSttsDelta(buf: Uint8Array, start: number, end: number): number | null {
  if (start + 8 > end) return null;
  const maxEntries = Math.min(readU32(buf, start + 4), 512);
  const counts = new Map<number, number>();
  let totalSamples = 0;
  for (let i = 0, p = start + 8; i < maxEntries && p + 8 <= end; i++, p += 8) {
    const sampleCount = readU32(buf, p), sampleDelta = readU32(buf, p + 4);
    if (sampleCount > 0 && sampleDelta > 0) { counts.set(sampleDelta, (counts.get(sampleDelta) ?? 0) + sampleCount); totalSamples += sampleCount; }
  }
  if (!totalSamples) return null;
  const sorted = [...counts.entries()].sort((a, b) => a[0] - b[0]);
  let seen = 0, median = sorted[0]![0];
  for (const [delta, count] of sorted) if ((seen += count) >= totalSamples / 2) { median = delta; break; }
  const tol = Math.max(1, median * 0.1);
  let weightedSum = 0, weightedCount = 0;
  for (const [delta, count] of sorted) if (Math.abs(delta - median) <= tol) { weightedSum += delta * count; weightedCount += count; }
  return weightedCount > 0 ? weightedSum / weightedCount : median;
}

function parseMoovFrameStep(buf: Uint8Array, start: number, end: number): number | null {
  let found: number | null = null;
  walkBoxes(buf, start, end, (trak) => {
    if (trak.type !== 'trak') return;
    walkBoxes(buf, trak.bodyStart, trak.end, (mdia) => {
      if (mdia.type !== 'mdia') return;
      let isVideo = false, timescale = 0, sampleDelta: number | null = null;
      walkBoxes(buf, mdia.bodyStart, mdia.end, (mb) => {
        if (mb.type === 'hdlr' && mb.bodyStart + 12 <= mb.end) isVideo = readFourCC(buf, mb.bodyStart + 8) === 'vide';
        else if (mb.type === 'mdhd' && mb.bodyStart + 16 <= mb.end) {
          const ver = buf[mb.bodyStart]!;
          if (ver === 0) timescale = readU32(buf, mb.bodyStart + 12);
          else if (ver === 1 && mb.bodyStart + 24 <= mb.end) timescale = readU32(buf, mb.bodyStart + 20);
        } else if (mb.type === 'minf') {
          walkBoxes(buf, mb.bodyStart, mb.end, (stbl) => {
            if (stbl.type === 'stbl') walkBoxes(buf, stbl.bodyStart, stbl.end, (sb) => { if (sb.type === 'stts') sampleDelta = parseSttsDelta(buf, sb.bodyStart, sb.end); });
          });
        }
      });
      if (isVideo && timescale > 0 && sampleDelta !== null && isValidFrameStep(sampleDelta / timescale)) { found = sampleDelta / timescale; return false; }
    });
    if (found !== null) return false;
  });
  return found;
}

/** Extracts the video frame duration (in seconds) from an MP4 / MOV buffer containing a `moov` box. */
export function parseMp4FrameStep(buf: Uint8Array): number | null {
  let found: number | null = null;
  walkBoxes(buf, 0, buf.length, (box) => {
    if (box.type === 'moov') { const step = parseMoovFrameStep(buf, box.bodyStart, box.end); if (step !== null) { found = step; return false; } }
  });
  return found;
}

async function probeMp4Blob(blob: Blob, head: Uint8Array): Promise<number | null> {
  const fromHead = parseMp4FrameStep(head);
  if (fromHead !== null || blob.size <= head.length) return fromHead;
  for (let i = 0, offset = 0; i < MAX_TOP_BOXES && offset + 8 <= blob.size; i++) {
    const hdr = new Uint8Array(await blob.slice(offset, Math.min(blob.size, offset + 16)).arrayBuffer());
    const box = readBox(hdr, 0, hdr.length, blob.size - offset);
    if (!box) break;
    if (box.type === 'moov') {
      const moovBody = new Uint8Array(await blob.slice(offset + box.headerLen, offset + box.headerLen + Math.min(box.size - box.headerLen, MAX_MOOV_BYTES)).arrayBuffer());
      return parseMoovFrameStep(moovBody, 0, moovBody.length);
    }
    offset += box.size;
  }
  return null;
}

const ISO_BMFF_BOXES = new Set(['ftyp', 'moov', 'mdat', 'free', 'wide', 'skip']);

/** Probes a local video File/Blob to determine its frame duration in seconds, or null when unavailable. */
export async function probeVideoFrameStep(file: Blob): Promise<number | null> {
  try {
    if (!file || file.size < 8) return null;
    const head = new Uint8Array(await file.slice(0, Math.min(file.size, HEAD_PROBE_BYTES)).arrayBuffer());
    if (head.length >= 4 && head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) return parseWebmFrameStep(head);
    return head.length >= 8 && ISO_BMFF_BOXES.has(readFourCC(head, 4)) ? await probeMp4Blob(file, head) : null;
  } catch { return null; }
}
