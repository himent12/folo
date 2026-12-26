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
const RESIZE_WEIGHT_BITS = 11, RESIZE_WEIGHT_ONE = 1 << RESIZE_WEIGHT_BITS;
const RESIZE_ROUND = 1 << (2 * RESIZE_WEIGHT_BITS - 1), RESIZE_SHIFT = 2 * RESIZE_WEIGHT_BITS;
const DHASH_HEX_RE = /^(?:0[xX])?([0-9a-fA-F]{16})$/;

type PixelBuf = Uint8ClampedArray | Uint8Array;
const rgbLuma = (r: number, g: number, b: number) => 77 * r + 150 * g + 29 * b;

function validateDims(data: PixelBuf, width: number, height: number, channels: 3 | 4): [number, number] | null {
  if (!Number.isFinite(width) || !Number.isFinite(height)) return null;
  const w = Math.floor(width), h = Math.floor(height);
  if (w <= 0 || h <= 0) return null;
  const required = w * h * channels;
  if (data.length < required) {
    throw new RangeError(`image buffer too small: got ${data.length} bytes, need at least ${required} for ${w}x${h}x${channels}`);
  }
  return [w, h];
}

function buildResizeTaps(dst: number, src: number, srcExtent: number) {
  const i0 = new Int32Array(dst), i1 = new Int32Array(dst), w = new Int32Array(dst);
  const scale = srcExtent / dst, max = src - 1;
  for (let d = 0; d < dst; d++) {
    const s = Math.min(max, Math.max(0, (d + 0.5) * scale - 0.5)), idx0 = Math.floor(s);
    i0[d] = idx0;
    i1[d] = Math.min(max, idx0 + 1);
    w[d] = Math.min(RESIZE_WEIGHT_ONE, Math.round((s - idx0) * RESIZE_WEIGHT_ONE));
  }
  return { i0, i1, w };
}

/** Integer box-filter pre-reduction matching `crates/folo-data/src/resize.rs::box_downsample_alloc`. */
function boxDownsampleToRgb(data: PixelBuf, width: number, height: number, channels: 3 | 4, fx: number, fy: number) {
  const ow = Math.ceil(width / fx), oh = Math.ceil(height / fy), rgb = new Uint8Array(ow * oh * 3), rowStride = width * channels;
  for (let oy = 0; oy < oh; oy++) {
    const y0 = oy * fy, y1 = Math.min(height, y0 + fy), ny = y1 - y0;
    for (let ox = 0; ox < ow; ox++) {
      const x0 = ox * fx, x1 = Math.min(width, x0 + fx), n = (x1 - x0) * ny, half = Math.floor(n / 2);
      let sr = 0, sg = 0, sb = 0;
      for (let y = y0; y < y1; y++) {
        for (let p = y * rowStride + x0 * channels, end = y * rowStride + x1 * channels; p < end; p += channels) {
          sr += data[p]!; sg += data[p + 1]!; sb += data[p + 2]!;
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
function resizeTo9x8Rgb(data: PixelBuf, width: number, height: number, channels: 3 | 4): Uint8Array {
  const dstW = 9, dstH = 8, fx = Math.max(1, Math.floor(width / dstW)), fy = Math.max(1, Math.floor(height / dstH));
  let srcData: PixelBuf = data, srcW = width, srcH = height, srcChannels: 3 | 4 = channels, extW = width, extH = height;
  if (fx >= 2 || fy >= 2) {
    const boxed = boxDownsampleToRgb(data, width, height, channels, fx, fy);
    srcData = boxed.rgb; srcW = boxed.width; srcH = boxed.height; srcChannels = 3; extW = width / fx; extH = height / fy;
  }
  const xt = buildResizeTaps(dstW, srcW, extW), yt = buildResizeTaps(dstH, srcH, extH);
  const out = new Uint8Array(dstW * dstH * 3), vRow = new Int32Array(srcW * 3), srcStride = srcW * srcChannels;
  for (let y = 0; y < dstH; y++) {
    const y0 = yt.i0[y]!, y1 = yt.i1[y]!, wy = yt.w[y]!, iwy = RESIZE_WEIGHT_ONE - wy;
    const topOff = y0 * srcStride, botOff = y1 * srcStride;
    for (let c = 0; c < srcW; c++) {
      const st = topOff + c * srcChannels, sb = botOff + c * srcChannels, d = c * 3;
      if (y0 === y1 || wy === 0) {
        vRow[d] = srcData[st]! << RESIZE_WEIGHT_BITS;
        vRow[d + 1] = srcData[st + 1]! << RESIZE_WEIGHT_BITS;
        vRow[d + 2] = srcData[st + 2]! << RESIZE_WEIGHT_BITS;
      } else {
        vRow[d] = srcData[st]! * iwy + srcData[sb]! * wy;
        vRow[d + 1] = srcData[st + 1]! * iwy + srcData[sb + 1]! * wy;
        vRow[d + 2] = srcData[st + 2]! * iwy + srcData[sb + 2]! * wy;
      }
    }
    for (let x = 0; x < dstW; x++) {
      const k0 = xt.i0[x]! * 3, k1 = xt.i1[x]! * 3, wx = xt.w[x]!, iwx = RESIZE_WEIGHT_ONE - wx, o = (y * dstW + x) * 3;
      out[o] = (vRow[k0]! * iwx + vRow[k1]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
      out[o + 1] = (vRow[k0 + 1]! * iwx + vRow[k1 + 1]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
      out[o + 2] = (vRow[k0 + 2]! * iwx + vRow[k1 + 2]! * wx + RESIZE_ROUND) >>> RESIZE_SHIFT;
    }
  }
  return out;
}

function computeDhash(data: PixelBuf, width: number, height: number, channels: 3 | 4): bigint {
  const dims = validateDims(data, width, height, channels);
  if (!dims) return 0n;
  const [w, h] = dims;
  let hash = 0n;
  if (w >= 9 && h >= 8) {
    const xEdges = Int32Array.from({ length: 10 }, (_, g) => Math.floor((g * w) / 9));
    const yEdges = Int32Array.from({ length: 9 }, (_, g) => Math.floor((g * h) / 8));
    const rowStride = w * channels;
    const sums: bigint[] = new Array(9).fill(0n);
    for (let gy = 0; gy < 8; gy++) {
      sums.fill(0n);
      for (let y = yEdges[gy]!, yEnd = yEdges[gy + 1]!; y < yEnd; y++) {
        const rowBase = y * rowStride;
        for (let gx = 0; gx < 9; gx++) {
          let rowSum = 0;
          for (let p = rowBase + xEdges[gx]! * channels, end = rowBase + xEdges[gx + 1]! * channels; p < end; p += channels) {
            rowSum += rgbLuma(data[p]!, data[p + 1]!, data[p + 2]!);
          }
          sums[gx] = sums[gx]! + BigInt(rowSum);
        }
      }
      for (let gx = 0; gx < 8; gx++) {
        const wl = BigInt(xEdges[gx + 1]! - xEdges[gx]!), wr = BigInt(xEdges[gx + 2]! - xEdges[gx + 1]!);
        if (sums[gx]! * wr > sums[gx + 1]! * wl) hash |= 1n << BigInt(gy * 8 + gx);
      }
    }
    return hash;
  }
  const small = resizeTo9x8Rgb(data, w, h, channels);
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const a = (y * 9 + x) * 3, b = a + 3;
      if (rgbLuma(small[a]!, small[a + 1]!, small[a + 2]!) > rgbLuma(small[b]!, small[b + 1]!, small[b + 2]!)) {
        hash |= 1n << BigInt(y * 8 + x);
      }
    }
  }
  return hash;
}

/** Computes the 64-bit horizontal gradient difference hash (`dHash`) of an RGBA pixel buffer (alpha ignored). */
export const dhashRgba = (rgba: PixelBuf, width: number, height: number): bigint => computeDhash(rgba, width, height, 4);
/** Computes the 64-bit horizontal gradient difference hash (`dHash`) of an interleaved RGB pixel buffer. */
export const dhashRgb = (rgb: Uint8Array, width: number, height: number): bigint => computeDhash(rgb, width, height, 3);
/** Formats a 64-bit `dHash` as 16 zero-padded lowercase hexadecimal characters. */
export const formatDhash = (hash: bigint): string => (hash & U64_MASK).toString(16).padStart(16, '0');

/** Parses a 16-character hexadecimal `dHash` string (with optional `0x` prefix), returning `null` if invalid. */
export function parseDhash(hex: string): bigint | null {
  const match = DHASH_HEX_RE.exec(hex.trim());
  return match ? BigInt(`0x${match[1]!}`) : null;
}

function popcount32(v: number): number {
  v -= (v >>> 1) & 0x55555555;
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** Returns the exact Hamming distance (`0..=64`) between two 64-bit perceptual hashes. */
export function hammingDistance(a: bigint, b: bigint): number {
  const diff = (a ^ b) & U64_MASK;
  return popcount32(Number(diff & 0xffff_ffffn)) + popcount32(Number((diff >> 32n) & 0xffff_ffffn));
}

function lumaSpans(size: number, bins: number) {
  const lo = new Int32Array(bins), hi = new Int32Array(bins);
  for (let g = 0; g < bins; g++) {
    const start = Math.floor((g * size) / bins);
    lo[g] = start;
    hi[g] = size >= bins ? Math.floor(((g + 1) * size) / bins) : start + 1;
  }
  return [lo, hi] as const;
}

function computeLumaGrid64x36(data: PixelBuf, width: number, height: number, channels: 3 | 4): Uint8Array {
  const out = new Uint8Array(LUMA_GRID_LEN);
  const dims = validateDims(data, width, height, channels);
  if (!dims) return out;
  const [w, h] = dims, [x0, x1] = lumaSpans(w, LUMA_GRID_W), [y0, y1] = lumaSpans(h, LUMA_GRID_H);
  const rowStride = w * channels, colSums = new Float64Array(LUMA_GRID_W);
  for (let gy = 0; gy < LUMA_GRID_H; gy++) {
    colSums.fill(0);
    const ys = y0[gy]!, ye = y1[gy]!, cellH = ye - ys;
    for (let y = ys; y < ye; y++) {
      const rowBase = y * rowStride;
      for (let gx = 0; gx < LUMA_GRID_W; gx++) {
        let sum = 0;
        for (let p = rowBase + x0[gx]! * channels, end = rowBase + x1[gx]! * channels; p < end; p += channels) {
          sum += rgbLuma(data[p]!, data[p + 1]!, data[p + 2]!);
        }
        colSums[gx]! += sum;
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
export const lumaGrid64x36Rgba = (rgba: PixelBuf, width: number, height: number): Uint8Array => computeLumaGrid64x36(rgba, width, height, 4);
/** Computes a 64x36 rounded mean BT.601 luminance signature (`Uint8Array` of length 2304) from RGB pixels. */
export const lumaGrid64x36Rgb = (rgb: Uint8Array, width: number, height: number): Uint8Array => computeLumaGrid64x36(rgb, width, height, 3);

/**
 * Compares two 64x36 luminance grids and returns `true` if they are near-duplicates
 * (at most `maxDiffCells` cells differ by `>= cellDiffThresh`), early-aborting on the `(maxDiffCells + 1)`-th change.
 */
export function lumaGridsNearDuplicate(a: Uint8Array, b: Uint8Array, cellDiffThresh = LUMA_CELL_DIFF_THRESH, maxDiffCells = LUMA_MAX_DIFF_CELLS): boolean {
  if (a.length !== LUMA_GRID_LEN || b.length !== LUMA_GRID_LEN) return false;
  const thresh = Number.isFinite(cellDiffThresh) ? cellDiffThresh : LUMA_CELL_DIFF_THRESH;
  const limit = Number.isFinite(maxDiffCells) ? Math.max(0, Math.floor(maxDiffCells)) : LUMA_MAX_DIFF_CELLS;
  let diffCells = 0;
  for (let i = 0; i < LUMA_GRID_LEN; i++) {
    if (Math.abs(a[i]! - b[i]!) >= thresh && ++diffCells > limit) return false;
  }
  return true;
}
