//! The MCU loop: which blocks of a scan are reconstructed, and their way from planes to RGB rows.

use super::header::{Frame, Sampling};
use super::huffman::{Bits, Block, Stream, Table};
use super::kernels::{idct, upsample_h, upsample_v, ycc_to_rgb};
use crate::buffers::scratch_u8;
use crate::image::Image;
use std::sync::OnceLock;

/// Whether this CPU runs the decoder.
pub(super) fn supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
    })
}

/// Rows kept from the MCU row above when chroma is halved vertically: a chroma row blends with both neighbours, so
/// the last one of an MCU row, and its two luma rows, wait for the next.
const CARRY: usize = 2;

/// Skipping this many blocks pays for the multi-symbol table.
const SKIP_TABLE_BLOCKS: usize = 512;

/// See [`Frame::decode_region`]. `None` as well when the CPU is not [`supported`].
pub(super) fn decode(frame: &Frame, bytes: &[u8], region: [u32; 4]) -> Option<Image> {
    if !supported() {
        return None;
    }
    let [x0, y0, x1, y1] = region.map(|v| v as usize);
    let (w, h) = (frame.width as usize, frame.height as usize);
    assert!(x0 < x1 && x1 <= w && y0 < y1 && y1 <= h, "JPEG region {region:?} outside {w}x{h}");
    let stream = Stream::new(bytes.get(frame.scan.clone())?);
    let mut data = crate::buffers::scratch(w * h * 3);
    if cfg!(debug_assertions) {
        // A caller that reads outside its region then fails the parity tests instead of finding zeros.
        data.fill(0xA5);
    }
    // SAFETY: `supported` checked above that the CPU has the features `run` is compiled for.
    let done = unsafe {
        match frame.sampling {
            Sampling::Grey => Scan::<1, 1, 1>::new(frame, bytes, [x0, y0, x1, y1]).run(&stream, &mut data),
            Sampling::S444 => Scan::<3, 1, 1>::new(frame, bytes, [x0, y0, x1, y1]).run(&stream, &mut data),
            Sampling::S422 => Scan::<3, 2, 1>::new(frame, bytes, [x0, y0, x1, y1]).run(&stream, &mut data),
            Sampling::S420 => Scan::<3, 2, 2>::new(frame, bytes, [x0, y0, x1, y1]).run(&stream, &mut data),
        }
    };
    stream.recycle();
    if done.is_none() {
        crate::buffers::recycle(data);
        return None;
    }
    Some(Image { width: frame.width, height: frame.height, data })
}

/// A scan of `N` components whose luma has `H x V` blocks in an MCU, and the MCUs a region needs.
struct Scan<'a, const N: usize, const H: usize, const V: usize> {
    frame: &'a Frame,
    /// Tables of each `[DC, AC]` class and slot in use.
    tables: [[Option<Box<Table>>; 4]; 2],
    steps: [Block; N],
    /// Pixels wanted, `[x0, y0, x1, y1)`.
    region: [usize; 4],
    /// MCUs of the image, `[across, down]`.
    mcus: [usize; 2],
    /// MCU columns and rows to reconstruct, `[from, to)`.
    cols: [usize; 2],
    rows: [usize; 2],
}

impl<'a, const N: usize, const H: usize, const V: usize> Scan<'a, N, H, V> {
    fn new(frame: &'a Frame, bytes: &[u8], region: [usize; 4]) -> Self {
        let mcus = [(frame.width as usize).div_ceil(8 * H), (frame.height as usize).div_ceil(8 * V)];
        // Triangle upsampling reads one chroma sample further on each side, which is two pixels.
        let need = |lo: usize, hi: usize, scale: usize, count: usize| {
            let margin = if scale == 2 { 2 } else { 0 };
            [lo.saturating_sub(margin) / (8 * scale), (hi + margin).div_ceil(8 * scale).min(count)]
        };
        let [x0, y0, x1, y1] = region;
        let (cols, rows) = (need(x0, x1, H, mcus[0]), need(y0, y1, V, mcus[1]));
        let skipped = (rows[1] * mcus[0]).saturating_sub((rows[1] - rows[0]) * (cols[1] - cols[0]));
        let mut tables: [[Option<Box<Table>>; 4]; 2] = Default::default();
        for c in &frame.comps[..N] {
            for (class, slot) in [(0, c.dc), (1, c.ac)] {
                tables[class][slot].get_or_insert_with(|| {
                    let mut table = Box::new(Table::new());
                    let at = frame.huffman[class][slot].expect("checked by Frame::parse");
                    table.fill(&bytes[at..], class == 0);
                    if class == 1 && skipped * (N - 1 + H * V) >= SKIP_TABLE_BLOCKS {
                        table.fill_skip();
                    }
                    table
                });
            }
        }
        let steps = std::array::from_fn(|k| {
            let at = frame.quant[frame.comps[k].quant].expect("checked by Frame::parse");
            Block::from_zigzag(&bytes[at..at + 64])
        });
        Scan { frame, tables, steps, region, mcus, cols, rows }
    }

    /// Writes the region's rows into the RGB image `out`, or returns `None` when the data is corrupt.
    ///
    /// # CPU features
    /// Uses the instructions that [`supported`] checks for, so a caller compiled without them has to check first.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn run(&self, stream: &Stream, out: &mut [u8]) -> Option<()> {
        let carry = if V == 2 { CARRY } else { 0 };
        let span = self.cols[1] - self.cols[0];
        // Planes of one MCU row (after the carried rows): luma, then each chroma.
        let (luma_w, chroma_w) = (span * 8 * H, span * 8);
        let luma_len = luma_w * (8 * V + carry);
        let chroma_len = if N == 3 { chroma_w * (8 + carry) } else { 0 };
        let mut planes = scratch_u8(luma_len + 2 * chroma_len);
        let mut lines = scratch_u8(if H == 2 { 2 * (luma_w + chroma_w) } else { 0 });
        let tables: [(&Table, &Table); N] = std::array::from_fn(|k| {
            let c = &self.frame.comps[k];
            let get =
                |class: usize, slot: usize| self.tables[class][slot].as_deref().expect("built in `new`");
            (get(0, c.dc), get(1, c.ac))
        });
        // Whether every value of a component times its step fits in 16 bits, as in any but coarse images.
        let fits: [bool; N] = std::array::from_fn(|k| {
            let step = self.steps[k].0.iter().max().map_or(0, |&q| i32::from(q));
            step << tables[k].1.value_bits <= 1 << 15
        });
        let mut intervals = stream.ends.iter();
        let mut end = *intervals.next()?;
        let mut bits = Bits::new(stream, 0, end);
        let mut pred = [0i32; N];
        let mut until_restart = self.frame.restart;
        for my in 0..self.rows[1] {
            let shown = my >= self.rows[0];
            // Nothing right of the region matters in its last row.
            let across = if my + 1 == self.rows[1] { self.cols[1] } else { self.mcus[0] };
            for mx in 0..across {
                if self.frame.restart > 0 {
                    if until_restart == 0 {
                        if bits.overrun() {
                            return None;
                        }
                        let start = end;
                        end = *intervals.next()?;
                        (bits, pred, until_restart) =
                            (Bits::new(stream, start, end), [0; N], self.frame.restart);
                    }
                    until_restart -= 1;
                }
                let column = if shown && mx < self.cols[1] { mx.checked_sub(self.cols[0]) } else { None };
                for k in 0..N {
                    let ((dc, ac), pred) = (tables[k], &mut pred[k]);
                    let (bw, bh) = if k == 0 { (H, V) } else { (1, 1) };
                    let Some(column) = column else {
                        for _ in 0..bw * bh {
                            bits.skip(dc, ac, pred)?;
                        }
                        continue;
                    };
                    let (plane, stride) =
                        if k == 0 { (0, luma_w) } else { (luma_len + (k - 1) * chroma_len, chroma_w) };
                    for by in 0..bh {
                        for bx in 0..bw {
                            let mut coefs = Block([0; 64]);
                            let mut read = bits.block(dc, ac, &mut coefs, pred)?;
                            read.large &= !fits[k];
                            let at = plane + (carry + by * 8) * stride + (column * bw + bx) * 8;
                            idct(&coefs, *pred, &self.steps[k], read, &mut planes, at, stride);
                        }
                    }
                }
            }
            if bits.overrun() {
                return None;
            }
            if !shown {
                continue;
            }
            self.emit(my, &planes, &mut lines, out);
            if V == 2 {
                let mut keep = |plane: usize, stride: usize, rows: usize| {
                    planes.copy_within(plane + rows * stride..plane + (rows + carry) * stride, plane);
                };
                keep(0, luma_w, 16);
                (0..N - 1).for_each(|c| keep(luma_len + c * chroma_len, chroma_w, 8));
            }
        }
        Some(())
    }

    /// Converts the rows that MCU row `my` completes.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn emit(&self, my: usize, planes: &[u8], lines: &mut [u8], out: &mut [u8]) {
        let [x0, y0, x1, y1] = self.region;
        let left = self.cols[0] * 8 * H;
        let luma_w = (self.cols[1] - self.cols[0]) * 8 * H;
        let chroma_w = luma_w / H;
        let stride = self.frame.width as usize * 3;
        let (from, to) = (x0 - left, x1 - left);
        let row = |plane: usize, w: usize, y: usize| &planes[plane + y * w..plane + (y + 1) * w];
        // Rows of this MCU row, counted from its top; the carried ones come before it when chroma is halved.
        let top = my * 8 * V;
        let (first, last) = if V == 2 {
            (top.saturating_sub(CARRY), if my + 1 == self.mcus[1] { top + 16 } else { top + 14 })
        } else {
            (top, top + 8)
        };
        let carry = if V == 2 { CARRY } else { 0 };
        let (luma_len, chroma_len) = (luma_w * (8 * V + carry), chroma_w * (8 + carry));
        let (wide, narrow) = lines.split_at_mut(if H == 2 { 2 * luma_w } else { 0 });
        for y in first.max(y0)..last.min(y1) {
            let out = &mut out[y * stride + x0 * 3..y * stride + x1 * 3];
            let luma = &row(0, luma_w, y + carry - top)[from..to];
            if N == 1 {
                crate::simd::planar::luma_to_rgb(luma, out);
                continue;
            }
            let chroma = |c: usize, y: usize| row(luma_len + c * chroma_len, chroma_w, y);
            if H == 1 {
                ycc_to_rgb(luma, &chroma(0, y - top)[from..to], &chroma(1, y - top)[from..to], out);
                continue;
            }
            let (wide, narrow) = (&mut wide[..2 * luma_w], &mut narrow[..chroma_w]);
            for (c, wide) in wide.chunks_exact_mut(luma_w).enumerate() {
                if V == 1 {
                    upsample_h(chroma(c, y - top), wide);
                    continue;
                }
                // Even rows lean on the chroma row above, odd ones on the row below; the image's edges repeat.
                let (near, last) = (y / 2, self.mcus[1] * 8 - 1);
                let far = if y % 2 == 0 { near.saturating_sub(1) } else { (near + 1).min(last) };
                let at = |cy: usize| chroma(c, cy + CARRY - top / 2);
                upsample_v(at(near), at(far), narrow);
                upsample_h(narrow, wide);
            }
            let (cb, cr) = wide.split_at(luma_w);
            ycc_to_rgb(luma, &cb[from..to], &cr[from..to], out);
        }
    }
}
