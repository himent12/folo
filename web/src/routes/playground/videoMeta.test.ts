import { describe, expect, it } from 'vitest';
import { parseMp4FrameStep, parseWebmFrameStep, probeVideoFrameStep, summarizeFrameDeltas } from './videoMeta';

const concat = (...parts: Uint8Array[]): Uint8Array<ArrayBuffer> => {
  const out = new Uint8Array(new ArrayBuffer(parts.reduce((n, p) => n + p.length, 0)));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
};
const ebmlVint = (n: number | null) =>
  n === null ? new Uint8Array([0xff]) : n < 0x7f ? new Uint8Array([0x80 | n]) : n < 0x3fff ? new Uint8Array([0x40 | (n >> 8), n & 0xff]) : new Uint8Array([0x20 | (n >> 16), (n >> 8) & 0xff, n & 0xff]);
const ebmlUint = (v: number, len = 4) => Uint8Array.from({ length: len }, (_, i) => Math.floor(v / 256 ** (len - 1 - i)) & 0xff);
const ebmlId = (id: number) => {
  const out: number[] = [];
  for (let v = id; v > 0; v = Math.floor(v / 256)) out.unshift(v & 0xff);
  return new Uint8Array(out);
};
const ebmlElem = (id: number, body: Uint8Array, unknown = false) => concat(ebmlId(id), ebmlVint(unknown ? null : body.length), body);
const simpleBlock = (track: number, relTs: number) => ebmlElem(0xa3, new Uint8Array([0x80 | track, (relTs >> 8) & 0xff, relTs & 0xff, 0x80, 0x00]));
const u32 = (n: number) => new Uint8Array([(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]);
const fourcc = (s: string) => new Uint8Array([...s].map((c) => c.charCodeAt(0)));
const mp4Box = (type: string, body: Uint8Array) => concat(u32(body.length + 8), fourcc(type), body);

function makeWebm(opts: { defaultDurationNs?: number; blocks?: { track: number; relTs: number }[]; unknownSegmentSize?: boolean; extraClusters?: Uint8Array[] }): Uint8Array {
  const ebml = ebmlElem(0x1a45dfa3, ebmlElem(0x4286, new Uint8Array([1])));
  const info = ebmlElem(0x1549a966, ebmlElem(0x2ad7b1, ebmlUint(1_000_000, 4)));
  const videoParts = [ebmlElem(0xd7, new Uint8Array([1])), ebmlElem(0x83, new Uint8Array([1]))];
  if (opts.defaultDurationNs !== undefined) videoParts.push(ebmlElem(0x23e383, ebmlUint(opts.defaultDurationNs, 4)));
  const audioEntry = ebmlElem(0xae, concat(ebmlElem(0xd7, new Uint8Array([2])), ebmlElem(0x83, new Uint8Array([2]))));
  const tracks = ebmlElem(0x1654ae6b, concat(audioEntry, ebmlElem(0xae, concat(...videoParts))));
  const clusters = opts.extraClusters ?? [ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(0, 2)), ...(opts.blocks ?? []).map((b) => simpleBlock(b.track, b.relTs))))];
  return concat(ebml, ebmlElem(0x18538067, concat(info, tracks, ...clusters), opts.unknownSegmentSize));
}

function makeMp4(opts: { timescale: number; stts: [number, number][]; trailingMoov?: boolean; mdhdV1?: boolean }): Uint8Array<ArrayBuffer> {
  const ftyp = mp4Box('ftyp', fourcc('isom0000'));
  const hdlr = (tag: string) => mp4Box('hdlr', concat(new Uint8Array(8), fourcc(tag), new Uint8Array(12)));
  const mdhd = mp4Box('mdhd', opts.mdhdV1
    ? concat(new Uint8Array([1, 0, 0, 0]), new Uint8Array(16), u32(opts.timescale), new Uint8Array(8))
    : concat(new Uint8Array(12), u32(opts.timescale), new Uint8Array(4)));
  const minf = mp4Box('minf', mp4Box('stbl', mp4Box('stts', concat(new Uint8Array(4), u32(opts.stts.length), ...opts.stts.map(([c, d]) => concat(u32(c), u32(d)))))));
  const moov = mp4Box('moov', concat(mp4Box('trak', mp4Box('mdia', concat(hdlr('soun'), mdhd, minf))), mp4Box('trak', mp4Box('mdia', concat(hdlr('vide'), mdhd, minf)))));
  return opts.trailingMoov ? concat(ftyp, mp4Box('mdat', new Uint8Array(600 * 1024)), moov) : concat(ftyp, moov);
}

describe('Playground video container frame-step probing', () => {
  it('summarizes inter-frame deltas accurately under 1 ms rounding jitter and dropped frames', () => {
    expect(summarizeFrameDeltas([33, 34, 33, 33, 34, 33])).toBeCloseTo(33.333, 2);
    expect(summarizeFrameDeltas([100, 100, 200, 100, 100])).toBeCloseTo(100, 5);
  });

  it('extracts WebM frame duration from DefaultDuration, SimpleBlocks (ignoring audio), 30fps rounding, and unknown-size clusters', () => {
    expect(parseWebmFrameStep(makeWebm({ defaultDurationNs: 100_000_000 }))).toBeCloseTo(0.1, 6);
    expect(parseWebmFrameStep(makeWebm({
      unknownSegmentSize: true,
      blocks: [{ track: 2, relTs: 0 }, { track: 1, relTs: 0 }, { track: 2, relTs: 20 }, { track: 2, relTs: 40 }, { track: 1, relTs: 100 }, { track: 2, relTs: 60 }, { track: 1, relTs: 200 }, { track: 1, relTs: 300 }],
    }))).toBeCloseTo(0.1, 6);
    expect(parseWebmFrameStep(makeWebm({ blocks: [0, 33, 67, 100, 133, 167, 200].map((relTs) => ({ track: 1, relTs })) }))).toBeCloseTo(1 / 30, 4);

    const c1 = ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(0, 2)), simpleBlock(1, 0)), true);
    const c2 = ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(100, 2)), simpleBlock(1, 0), simpleBlock(1, 100), simpleBlock(1, 200)), true);
    expect(parseWebmFrameStep(makeWebm({ unknownSegmentSize: true, extraClusters: [c1, c2] }))).toBeCloseTo(0.1, 6);
  });

  it('extracts MP4 frame duration across front moov, 1 kHz 30 fps, v1 mdhd, and trailing moov, and handles corrupt inputs safely', async () => {
    expect(parseMp4FrameStep(makeMp4({ timescale: 10_000, stts: [[10, 1000], [1, 1500]] }))).toBeCloseTo(0.1, 6);
    expect(parseMp4FrameStep(makeMp4({ timescale: 1000, stts: [[120, 33], [60, 34]] }))).toBeCloseTo(1 / 30, 5);
    expect(parseMp4FrameStep(makeMp4({ timescale: 30_000, stts: [[120, 1001]], mdhdV1: true }))).toBeCloseTo(1001 / 30_000, 6);
    expect(await probeVideoFrameStep(new Blob([makeMp4({ timescale: 24_000, stts: [[48, 1000]], trailingMoov: true })], { type: 'video/mp4' }))).toBeCloseTo(1 / 24, 6);

    expect(parseWebmFrameStep(new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x00, 0x00]))).toBeNull();
    expect(parseMp4FrameStep(new Uint8Array([0, 0, 0, 0, 0x66, 0x74, 0x79, 0x70]))).toBeNull();
    expect(await probeVideoFrameStep(new Blob(['not a video'], { type: 'text/plain' }))).toBeNull();
    expect(await probeVideoFrameStep(new Blob([]))).toBeNull();
  });
});
