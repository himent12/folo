//! Letterbox of borrowed pixels on the host: resize, padding and conversion in one pass over the caller's rows.
//!
//! The bytes are those of [`folo_data::Letterbox::apply`], which only takes an owned [`Image`]. Reductions by whole
//! numbers go through folo-data's own kernels, a few source rows at a time in a small buffer.
//! Bilinear sampling needs taps computed for the whole frame, so `kernel.rs` implements it for borrowed rows.

use std::cell::Cell;
use std::ops::Range;

use folo_data::resize::resize_plan;
use folo_data::{Image, Letterbox, PAD_VALUE, par};
use rayon::prelude::*;

use super::super::letterbox::INV_255;
use super::kernel::{self, Sums, Tap};
use super::{Layout, Raw};

const PAD: u32 = u32::from_le_bytes([PAD_VALUE, PAD_VALUE, PAD_VALUE, 0]);
/// RGB bytes copied at a time for a box reduction, but at least the rows of one output row.
const BAND_BYTES: usize = 24 << 10;
/// A larger band buffer is freed after its frame. Only extreme aspect ratios need one.
const KEEP_BYTES: usize = 1 << 20;
/// Output pixels below which one thread does everything.
const MIN_PIXELS: usize = 1 << 14;

/// Whole rows of the network input of one image.
pub(super) enum Canvas<'a> {
    /// `[R, G, B, 0]` words.
    Words(&'a mut [u32]),
    /// `[R, G, B]` planes in `0..1`.
    Planes([&'a mut [f32]; 3]),
}

impl<'a> Canvas<'a> {
    /// The planes of a `[3, H, W]` buffer.
    pub(super) fn planes(dst: &'a mut [f32]) -> Self {
        let plane = dst.len() / 3;
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        Canvas::Planes([r, g, b])
    }

    fn split_at(self, pixels: usize) -> (Self, Self) {
        match self {
            Canvas::Words(w) => {
                let (a, b) = w.split_at_mut(pixels);
                (Canvas::Words(a), Canvas::Words(b))
            }
            Canvas::Planes(p) => {
                let [(r0, r1), (g0, g1), (b0, b1)] = p.map(|p| p.split_at_mut(pixels));
                (Canvas::Planes([r0, g0, b0]), Canvas::Planes([r1, g1, b1]))
            }
        }
    }

    fn pixels(&self) -> usize {
        match self {
            Canvas::Words(w) => w.len(),
            Canvas::Planes([r, ..]) => r.len(),
        }
    }

    fn pad(self) {
        match self {
            Canvas::Words(w) => w.fill(PAD),
            Canvas::Planes(p) => p.into_iter().for_each(|p| p.fill(PAD_VALUE as f32 * INV_255)),
        }
    }
}

/// Buffers a thread keeps between bands and frames.
#[derive(Default)]
struct Scratch {
    band: Vec<u8>,
    words: Vec<u32>,
    sums: [Vec<Sums>; 2],
}

impl Scratch {
    /// Nothing under `f` may wait for other Rayon work: a stolen band would find the buffers gone.
    fn with(f: impl FnOnce(&mut Scratch)) {
        thread_local!(static SCRATCH: Cell<Scratch> = Cell::default());
        let mut scratch = SCRATCH.take();
        f(&mut scratch);
        if scratch.band.capacity() > KEEP_BYTES {
            scratch.band = Vec::new();
        }
        SCRATCH.set(scratch);
    }
}

/// Where the rows of the resized image come from.
enum Rows<'a> {
    /// The size stays.
    Copy(Raw<'a>),
    /// Every output pixel is the mean of a whole block, `fy` rows high.
    Box {
        src: Raw<'a>,
        fy: usize,
    },
    Bilinear(Bilinear<'a>),
}

struct Bilinear<'a> {
    src: Source<'a>,
    columns: Vec<Tap>,
    /// Top and bottom source row and the weight of the bottom one, per output row.
    rows: Vec<[u32; 3]>,
}

enum Source<'a> {
    Frame(Raw<'a>),
    /// Reduced by whole numbers first.
    Reduced(Reduced),
}

/// Blocks of `fx x fy` source pixels averaged into words, from folo-core's buffer cache.
struct Reduced {
    words: Vec<u32>,
    /// Of `words`, that is `Rgba` or `Bgra`.
    layout: Layout,
    width: usize,
    height: usize,
}

impl Drop for Reduced {
    fn drop(&mut self) {
        folo_core::cpu::q8::recycle(std::mem::take(&mut self.words));
    }
}

/// Writes `src` under the geometry `lb` into `out`, a canvas of `lb.out`.
pub(super) fn letterbox(src: Raw<'_>, lb: &Letterbox, out: Canvas<'_>) {
    assert_eq!(lb.orig.map(|v| v as usize), [src.width, src.height], "letterbox of another size");
    let ([ow, _], [rw, rh]) = (lb.out.map(|v| v as usize), lb.resized.map(|v| v as usize));
    let [left, top] = lb.pad.map(|v| v as usize);
    let (head, rest) = out.split_at(top * ow);
    let (mut body, tail) = rest.split_at(rh * ow);
    head.pad();
    tail.pad();

    let rows = Rows::new(src, rw, rh);
    let step = rows.step(ow, rh);
    let mut bands = Vec::with_capacity(rh.div_ceil(step));
    for y in (0..rh).step_by(step) {
        let (band, rest) = body.split_at(step.min(rh - y) * ow);
        bands.push((y, band));
        body = rest;
    }
    let write = |(y, band)| Scratch::with(|s| rows.write(y, [left, rw, ow], band, s));
    if serial(rw * rh) { bands.into_iter().for_each(write) } else { bands.into_par_iter().for_each(write) }
}

fn serial(pixels: usize) -> bool {
    pixels < MIN_PIXELS || par::is_serial() || rayon::current_num_threads() <= 1
}

/// Averages the blocks of a source rectangle into the first `width` columns of `out`, rows of `stride` words. Both
/// sides of the rectangle must be whole multiples of the output's. The channels keep the order of `src`.
fn reduce(
    src: Raw<'_>,
    rows: Range<usize>,
    cols: Range<usize>,
    [left, width, stride]: [usize; 3],
    band: &mut Vec<u8>,
    out: &mut [u32],
) {
    let (w, h, n) = (cols.len(), rows.len(), out.len() / stride);
    let mut data = std::mem::take(band);
    data.resize(w * h * 3, 0);
    src.copy_opaque(rows, cols, &mut data);
    let img = Image { width: w as u32, height: h as u32, data };
    let lb = Letterbox {
        orig: [img.width, img.height],
        resized: [width as u32, n as u32],
        out: [stride as u32, n as u32],
        ratio: [1.0; 2],
        pad: [left as f32, 0.0],
    };
    par::serial(|| lb.apply_rgb0_u8(&img, PAD_VALUE, out));
    *band = img.data;
}

impl Reduced {
    fn new(src: Raw<'_>, fx: usize, fy: usize) -> Self {
        let (width, height) = (src.width.div_ceil(fx), src.height.div_ceil(fy));
        let mut words = folo_core::cpu::q8::alloc(1, 4, width * height);
        // The last block of a row, and the last row, can be smaller. Each is a reduction by its own size.
        let (whole_w, whole_h) = (src.width / fx, src.height / fy);
        let step = (BAND_BYTES / (src.width * 3 * fy)).max(1);
        let write = |rows: Range<usize>, out: &mut [u32]| {
            Scratch::with(|s| {
                if whole_w > 0 {
                    reduce(src, rows.clone(), 0..whole_w * fx, [0, whole_w, width], &mut s.band, out);
                }
                if whole_w < width {
                    s.words.resize(out.len() / width, 0);
                    reduce(src, rows, whole_w * fx..src.width, [0, 1, 1], &mut s.band, &mut s.words);
                    for (row, &px) in out.chunks_exact_mut(width).zip(&s.words) {
                        row[width - 1] = px;
                    }
                }
            });
        };
        let (whole, rest) = words[..width * height].split_at_mut(whole_h * width);
        let band = |(i, out): (usize, &mut [u32])| {
            let y = i * step * fy;
            write(y..y + out.len() / width * fy, out);
        };
        if serial(width * height) {
            whole.chunks_mut(step * width).enumerate().for_each(band);
        } else {
            whole.par_chunks_mut(step * width).enumerate().for_each(band);
        }
        if !rest.is_empty() {
            write(whole_h * fy..src.height, rest);
        }
        if cfg!(target_endian = "big") {
            // `raw` reads the words as bytes.
            words.iter_mut().for_each(|w| *w = w.to_le());
        }
        let layout = if src.layout.is_bgr() { Layout::Bgra } else { Layout::Rgba };
        Reduced { words, layout, width, height }
    }

    fn raw(&self) -> Raw<'_> {
        let words = &self.words[..self.width * self.height];
        // SAFETY: a word is four initialized bytes, and bytes need no alignment. `new` left them in the memory order
        // of `layout`, with 0 for alpha.
        let data = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) };
        Raw { data, width: self.width, height: self.height, layout: self.layout, stride: self.width * 4 }
    }
}

impl<'a> Rows<'a> {
    fn new(src: Raw<'a>, rw: usize, rh: usize) -> Self {
        if (src.width, src.height) == (rw, rh) {
            return Rows::Copy(src);
        }
        let (fx, fy) = ((src.width / rw).max(1), (src.height / rh).max(1));
        if (src.width, src.height) == (fx * rw, fy * rh) {
            return Rows::Box { src, fy };
        }
        let plan = resize_plan(src.width as u32, src.height as u32, rw as u32, rh as u32);
        debug_assert_eq!(plan.prefilter.map(|f| f as usize), [fx, fy]);
        let (src, channels) = if fx > 1 || fy > 1 {
            (Source::Reduced(Reduced::new(src, fx, fy)), 4)
        } else {
            (Source::Frame(src), src.layout.channels())
        };
        let rows = plan.y0.iter().zip(&plan.y1).zip(&plan.wy).map(|((&y0, &y1), &wy)| [y0, y1, wy]).collect();
        Rows::Bilinear(Bilinear { src, columns: kernel::taps(&plan.x0, &plan.wx, channels), rows })
    }

    /// Output rows of `ow` pixels that go through the caches together.
    fn block(&self, ow: usize) -> usize {
        match self {
            Rows::Box { src, fy } => (BAND_BYTES / (src.width * 3 * fy).max(ow * 4)).max(1),
            _ => 1,
        }
    }

    /// Output rows per Rayon task, a multiple of [`Self::block`].
    fn step(&self, ow: usize, rh: usize) -> usize {
        let tasks = (rh * ow / (MIN_PIXELS / 4)).clamp(1, 4 * rayon::current_num_threads());
        rh.div_ceil(tasks).next_multiple_of(self.block(ow))
    }

    /// Writes the rows from `y` on, with their padding left and right of the `rw` pixels at `left`.
    fn write(&self, y: usize, [left, rw, ow]: [usize; 3], mut out: Canvas<'_>, s: &mut Scratch) {
        let rows = self.block(ow);
        let (mut y, mut kept) = (y, [u32::MAX; 2]);
        while out.pixels() > 0 {
            let block = (rows * ow).min(out.pixels());
            let (now, rest) = out.split_at(block);
            out = rest;
            match now {
                Canvas::Words(words) => {
                    self.words(y, [left, rw, ow], words, &mut s.band, &mut s.sums, &mut kept)
                }
                Canvas::Planes(planes) => {
                    s.words.resize(planes[0].len(), 0);
                    self.words(y, [left, rw, ow], &mut s.words, &mut s.band, &mut s.sums, &mut kept);
                    kernel::to_planes(&s.words, planes, INV_255);
                }
            }
            y += rows;
        }
    }

    fn words(
        &self,
        y: usize,
        [left, rw, ow]: [usize; 3],
        out: &mut [u32],
        band: &mut Vec<u8>,
        sums: &mut [Vec<Sums>; 2],
        kept: &mut [u32; 2],
    ) {
        if let Rows::Box { src, fy } = self {
            let rows = y * fy..(y + out.len() / ow) * fy;
            reduce(*src, rows, 0..src.width, [left, rw, ow], band, out);
            if src.layout.is_bgr() {
                // The padding is grey, so it may trade places too.
                kernel::swap_red_blue(out);
            }
            return;
        }
        out[..left].fill(PAD);
        out[left + rw..].fill(PAD);
        let out = &mut out[left..left + rw];
        match self {
            Rows::Copy(src) => kernel::unpack(src.row(y), src.layout, out),
            Rows::Bilinear(b) => b.row(y, out, sums, kept),
            Rows::Box { .. } => unreachable!("handled above"),
        }
    }
}

impl Bilinear<'_> {
    /// `kept` names the source rows that `sums` holds from the output row before.
    fn row(&self, y: usize, out: &mut [u32], sums: &mut [Vec<Sums>; 2], kept: &mut [u32; 2]) {
        let src = match &self.src {
            Source::Frame(raw) => *raw,
            Source::Reduced(reduced) => reduced.raw(),
        };
        let [y0, y1, wy] = self.rows[y];
        let y1 = if wy == 0 { y0 } else { y1 };
        if kept[0] != y0 && kept[1] == y0 {
            sums.swap(0, 1);
            kept.swap(0, 1);
        }
        for (slot, y) in [(0, y0), (1, y1)] {
            if kept[slot] != y && (slot == 0 || y1 != y0) {
                sums[slot].resize(out.len(), Sums::default());
                kernel::resample(src.row(y as usize), src.layout, &self.columns, &mut sums[slot]);
                kept[slot] = y;
            }
        }
        kernel::blend(&sums[0], &sums[usize::from(y1 != y0)], wy, out);
    }
}
