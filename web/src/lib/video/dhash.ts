// Bit-exact 64-bit perceptual dHash matching `crates/folo-data/src/audit.rs::dhash_image` and 64x36 local luma grid signatures.

/** Default maximum Hamming distance (0..=64) for perceptual near-duplicates, matching `folo_data::DEFAULT_DHASH_THRESHOLD`. */
export const DEFAULT_DHASH_THRESHOLD = 6;

/** Width of the local mean-luminance comparison grid used to disambiguate static-camera dHash collisions. */
export const LUMA_GRID_W = 64;
/** Height of the local mean-luminance comparison grid. */
export const LUMA_GRID_H = 36;
/** Total cells in a 64x36 local luminance grid (`64 * 36 = 2304`). */
export const LUMA_GRID_LEN = LUMA_GRID_W * LUMA_GRID_H;
/** Default per-cell luminance delta (`0..255`) required to treat a 64x36 cell as changed. */
export const LUMA_CELL_DIFF_THRESH = 10;
/** Default maximum changed cells (`0..=2304`) allowed for two frames to still count as near-duplicates. */
export const LUMA_MAX_DIFF_CELLS = 6;

const U64_MASK = 0xffff_ffff_ffff_ffffn;
const RESIZE_WEIGHT_BITS = 11;
const RESIZE_WEIGHT_ONE = 1 << RESIZE_WEIGHT_BITS;
const RESIZE_ROUND = 1 << (2 * RESIZE_WEIGHT_BITS - 1);
const RESIZE_SHIFT = 2 * RESIZE_WEIGHT_BITS;
const DHASH_HEX_RE = /^(?:0[xX])?([0-9a-fA-F]{16})$/;

interface ResizeTaps {
  i0: Int32Array;
  i1: Int32Array;
  w: Int32Array;
}

function rgbLuma(r: number, g: number, b: number): number {
  return 77 * r + 150 * g + 29 * b;
}

function buildResizeTaps(dst: number, src: number, srcExtent: number): ResizeTaps {
  const i0 = new Int32Array(dst);
  const i1 = new Int32Array(dst);
  const w = new Int32Array(dst);
  const scale = srcExtent / dst;
  const max = src - 1;
  for (let d = 0; d < dst; d++) {
    const s = Math.min(max, Math.max(0, (d + 0.5) * scale - 0.5));
    const idx0 = Math.floor(s);
    i0[d] = idx0;
    i1[d] = Math.min(src - 1, idx0 + 1);
    w[d] = Math.min(RESIZE_WEIGHT_ONE, Math.round((s - idx0) * RESIZE_WEIGHT_ONE));
  }
  return { i0, i1, w };
}

/** Integer box-filter pre-reduction matching `crates/folo-data/src/resize.rs::box_downsample_alloc`. */
function boxDownsampleToRgb(
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  channels: 3 | 4,
  fx: number,
  fy: number,
): { width: number; height: number; rgb: Uint8Array } {
  const ow = Math.ceil(width / fx);
  const oh = Math.ceil(height / fy);
  const rgb = new Uint8Array(ow * oh * 3);
  const rowStride = width * channels;
  for (let oy = 0; oy < oh; oy++) {
    const y0 = oy * fy;
    const y1 = Math.min(height, y0 + fy);
    const ny = y1 - y0;
    for (let ox = 0; ox < ow; ox++) {
      const x0 = ox * fx;
      const x1 = Math.min(width, x0 + fx);
      const n = (x1 - x0) * ny;
      const half = Math.floor(n / 2);
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let y = y0; y < y1; y++) {
        let p = y * rowStride + x0 * channels;
        for (let x = x0; x < x1; x++) {
          sr += data[p]!;
          sg += data[p + 1]!;
          sb += data[p + 2]!;
          p += channels;
        }
      }
      const out = (oy * ow + ox) * 3;
      rgb[out] = Math.floor((sr + half) / n);
      rgb[out + 1] = Math.floor((sg + half) / n);
      rgb[out + 2] = Math.floor((sb + half) / n);
    }
  }
  return { width: ow, height: oh, rgb };
}

/** Resizes an RGB/RGBA image to 9x8 using the exact 11-bit fixed-point bilinear path of `folo-data::resize`. */
function resizeTo9x8Rgb(
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  channels: 3 | 4,
): Uint8Array {
  const dstW = 9;
  const dstH = 8;
  const fx = Math.max(1, Math.floor(width / dstW));
  const fy = Math.max(1, Math.floor(height / dstH));

  let srcData: Uint8ClampedArray | Uint8Array = data;
  let srcW = width;
  let srcH = height;
  let srcChannels: 3 | 4 = channels;
  let extW = width;
  let extH = height;

  if (fx >= 2 || fy >= 2) {
    const boxed = boxDownsampleToRgb(data, width, height, channels, fx, fy);
    srcData = boxed.rgb;
    srcW = boxed.width;
    srcH = boxed.height;
    srcChannels = 3;
    extW = width / fx;
    extH = height / fy;
  }

  const xt = buildResizeTaps(dstW, srcW, extW);
  const yt = buildResizeTaps(dstH, srcH, extH);
  const out = new Uint8Array(dstW * dstH * 3);
  const vRow = new Int32Array(srcW * 3);
  const srcStride = srcW * srcChannels;

  for (let y = 0; y < dstH; y++) {
    const y0 = yt.i0[y]!;
    const y1 = yt.i1[y]!;
    const wy = yt.w[y]!;
    const iwy = RESIZE_WEIGHT_ONE - wy;
    const topOff = y0 * srcStride;
    const botOff = y1 * srcStride;

    if (y0 === y1 || wy === 0) {
      for (let c = 0; c < srcW; c++) {
        const s = topOff + c * srcChannels;
        const d = c * 3;
        vRow[d] = srcData[s]! << RESIZE_WEIGHT_BITS;
        vRow[d + 1] = srcData[s + 1]! << RESIZE_WEIGHT_BITS;
        vRow[d + 2] = srcData[s + 2]! << RESIZE_WEIGHT_BITS;
      }
    } else {
      for (let c = 0; c < srcW; c++) {
        const st = topOff + c * srcChannels;
        const sb = botOff + c * srcChannels;
        const d = c * 3;
        vRow[d] = srcData[st]! * iwy + srcData[sb]! * wy;
        vRow[d + 1] = srcData[st + 1]! * iwy + srcData[sb + 1]! * wy;
        vRow[d + 2] = srcData[st + 2]! * iwy + srcData[sb + 2]! * wy;
      }
    }

    for (let x = 0; x < dstW; x++) {
      const k0 = xt.i0[x]! * 3;
      const k1 = xt.i1[x]! * 3;
      const wx = xt.w[x]!;
      const iwx = RESIZE_WEIGHT_ONE - wx;
      const o = (y * dstW + x) * 3;
      out[o] = (vRow[k0]! * iwx + vRow[k1]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
      out[o + 1] = (vRow[k0 + 1]! * iwx + vRow[k1 + 1]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
      out[o + 2] = (vRow[k0 + 2]! * iwx + vRow[k1 + 2]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
    }
  }
  return out;
}

function computeDhash(
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  channels: 3 | 4,
): bigint {
  if (!Number.isFinite(width) || !Number.isFinite(height)) {
    return 0n;
  }
  const w = Math.floor(width);
  const h = Math.floor(height);
  if (w <= 0 || h <= 0) {
    return 0n;
  }
  const required = w * h * channels;
  if (data.length < required) {
    throw new RangeError(`image buffer too small: got ${data.length} bytes, need at least ${required} for ${w}x${h}x${channels}`);
  }

  let hash = 0n;

  if (w >= 9 && h >= 8) {
    const xEdges = new Int32Array(10);
    const yEdges = new Int32Array(9);
    for (let g = 0; g < 10; g++) xEdges[g] = Math.floor((g * w) / 9);
    for (let g = 0; g < 9; g++) yEdges[g] = Math.floor((g * h) / 8);

    const rowStride = w * channels;
    const sums: bigint[] = [0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n];

    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 9; gx++) sums[gx] = 0n;
      const yStart = yEdges[gy]!;
      const yEnd = yEdges[gy + 1]!;
      for (let y = yStart; y < yEnd; y++) {
        const rowBase = y * rowStride;
        for (let gx = 0; gx < 9; gx++) {
          const xStart = xEdges[gx]!;
          const xEnd = xEdges[gx + 1]!;
          let rowSum = 0;
          let p = rowBase + xStart * channels;
          for (let x = xStart; x < xEnd; x++) {
            rowSum += 77 * data[p]! + 150 * data[p + 1]! + 29 * data[p + 2]!;
            p += channels;
          }
          sums[gx] = sums[gx]! + BigInt(rowSum);
        }
      }
      for (let gx = 0; gx < 8; gx++) {
        const wl = BigInt(xEdges[gx + 1]! - xEdges[gx]!);
        const wr = BigInt(xEdges[gx + 2]! - xEdges[gx + 1]!);
        if (sums[gx]! * wr > sums[gx + 1]! * wl) {
          hash |= 1n << BigInt(gy * 8 + gx);
        }
      }
    }
    return hash;
  }

  const small = resizeTo9x8Rgb(data, w, h, channels);
  for (let y = 0; y < 8; y++) {
    const rowOff = y * 9 * 3;
    for (let x = 0; x < 8; x++) {
      const a = rowOff + x * 3;
      const b = a + 3;
      if (rgbLuma(small[a]!, small[a + 1]!, small[a + 2]!) > rgbLuma(small[b]!, small[b + 1]!, small[b + 2]!)) {
        hash |= 1n << BigInt(y * 8 + x);
      }
    }
  }
  return hash;
}

/** Computes the 64-bit horizontal gradient difference hash (`dHash`) of an RGBA pixel buffer (alpha ignored). */
export function dhashRgba(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): bigint {
  return computeDhash(rgba, width, height, 4);
}

/** Computes the 64-bit horizontal gradient difference hash (`dHash`) of an interleaved RGB pixel buffer. */
export function dhashRgb(rgb: Uint8Array, width: number, height: number): bigint {
  return computeDhash(rgb, width, height, 3);
}

/** Formats a 64-bit `dHash` as 16 zero-padded lowercase hexadecimal characters. */
export function formatDhash(hash: bigint): string {
  return (hash & U64_MASK).toString(16).padStart(16, '0');
}

/** Parses a 16-character hexadecimal `dHash` string (with optional `0x` prefix), returning `null` if invalid. */
export function parseDhash(hex: string): bigint | null {
  const match = DHASH_HEX_RE.exec(hex.trim());
  if (!match) return null;
  return BigInt(`0x${match[1]!}`);
}

function popcount32(v: number): number {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** Returns the exact Hamming distance (`0..=64`) between two 64-bit perceptual hashes. */
export function hammingDistance(a: bigint, b: bigint): number {
  const diff = (a ^ b) & U64_MASK;
  const lo = Number(diff & 0xffff_ffffn);
  const hi = Number((diff >> 32n) & 0xffff_ffffn);
  return popcount32(lo) + popcount32(hi);
}

function computeLumaGrid64x36(
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  channels: 3 | 4,
): Uint8Array {
  const out = new Uint8Array(LUMA_GRID_LEN);
  if (!Number.isFinite(width) || !Number.isFinite(height)) {
    return out;
  }
  const w = Math.floor(width);
  const h = Math.floor(height);
  if (w <= 0 || h <= 0) {
    return out;
  }
  const required = w * h * channels;
  if (data.length < required) {
    throw new RangeError(`image buffer too small: got ${data.length} bytes, need at least ${required} for ${w}x${h}x${channels}`);
  }

  const x0 = new Int32Array(LUMA_GRID_W);
  const x1 = new Int32Array(LUMA_GRID_W);
  for (let gx = 0; gx < LUMA_GRID_W; gx++) {
    const start = Math.floor((gx * w) / LUMA_GRID_W);
    x0[gx] = start;
    x1[gx] = w >= LUMA_GRID_W ? Math.floor(((gx + 1) * w) / LUMA_GRID_W) : start + 1;
  }

  const y0 = new Int32Array(LUMA_GRID_H);
  const y1 = new Int32Array(LUMA_GRID_H);
  for (let gy = 0; gy < LUMA_GRID_H; gy++) {
    const start = Math.floor((gy * h) / LUMA_GRID_H);
    y0[gy] = start;
    y1[gy] = h >= LUMA_GRID_H ? Math.floor(((gy + 1) * h) / LUMA_GRID_H) : start + 1;
  }

  const rowStride = w * channels;
  const colSums = new Float64Array(LUMA_GRID_W);

  for (let gy = 0; gy < LUMA_GRID_H; gy++) {
    colSums.fill(0);
    const ys = y0[gy]!;
    const ye = y1[gy]!;
    const cellH = ye - ys;
    for (let y = ys; y < ye; y++) {
      const rowBase = y * rowStride;
      for (let gx = 0; gx < LUMA_GRID_W; gx++) {
        const xs = x0[gx]!;
        const xe = x1[gx]!;
        let sum = 0;
        let p = rowBase + xs * channels;
        for (let x = xs; x < xe; x++) {
          sum += 77 * data[p]! + 150 * data[p + 1]! + 29 * data[p + 2]!;
          p += channels;
        }
        colSums[gx] = colSums[gx]! + sum;
      }
    }
    const rowOut = gy * LUMA_GRID_W;
    for (let gx = 0; gx < LUMA_GRID_W; gx++) {
      const area = (x1[gx]! - x0[gx]!) * cellH;
      out[rowOut + gx] = Math.floor((colSums[gx]! + 128 * area) / (256 * area));
    }
  }
  return out;
}

/** Computes a 64x36 rounded mean BT.601 luminance signature (`Uint8Array` of length 2304) from RGBA pixels. */
export function lumaGrid64x36Rgba(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array {
  return computeLumaGrid64x36(rgba, width, height, 4);
}

/** Computes a 64x36 rounded mean BT.601 luminance signature (`Uint8Array` of length 2304) from RGB pixels. */
export function lumaGrid64x36Rgb(rgb: Uint8Array, width: number, height: number): Uint8Array {
  return computeLumaGrid64x36(rgb, width, height, 3);
}

/**
 * Compares two 64x36 luminance grids and returns `true` if they are near-duplicates
 * (at most `maxDiffCells` cells differ by `>= cellDiffThresh`), early-aborting on the `(maxDiffCells + 1)`-th change.
 */
export function lumaGridsNearDuplicate(
  a: Uint8Array,
  b: Uint8Array,
  cellDiffThresh = LUMA_CELL_DIFF_THRESH,
  maxDiffCells = LUMA_MAX_DIFF_CELLS,
): boolean {
  if (a.length !== LUMA_GRID_LEN || b.length !== LUMA_GRID_LEN) return false;
  const thresh = Number.isFinite(cellDiffThresh) ? cellDiffThresh : LUMA_CELL_DIFF_THRESH;
  const limit = Number.isFinite(maxDiffCells) ? Math.max(0, Math.floor(maxDiffCells)) : LUMA_MAX_DIFF_CELLS;
  let diffCells = 0;
  for (let i = 0; i < LUMA_GRID_LEN; i++) {
    if (Math.abs(a[i]! - b[i]!) >= thresh) {
      diffCells++;
      if (diffCells > limit) return false;
    }
  }
  return true;
}
