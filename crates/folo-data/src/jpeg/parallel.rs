//! One image on several threads, with the pixels one thread gives.
//!
//! Where an MCU starts in the bit stream is only known after reading everything before it. Huffman codes help here: a
//! reader that starts at a wrong place soon falls in step with the right one. So each thread takes a piece of the
//! stream and steps over the MCUs it seems to hold ([`walk`]). Then one thread follows the true MCUs from piece to
//! piece ([`starts`]): as soon as a true MCU starts at a bit where the piece's own walk had one start, the rest of that
//! walk is right too, because all that decoding depends on is the place in the stream and the DC values so far. That
//! gives the exact [`Start`] of a few MCU rows, and [`Scan::run`] decodes the bands between them side by side.
//!
//! Nothing is assumed: a walk that the true MCUs never meet is not used, and the image is then decoded by one thread.

use super::header::Frame;
use super::huffman::{Bits, Stream, Table};
use super::rows::Start;
use super::scan::{Part, Scan};
use rayon::prelude::*;

/// Most threads for one image: more gain little, as every band decodes up to two rows of its neighbours again.
const MAX_THREADS: usize = 8;

/// Fewest threads worth it: the walks cost about half as much as decoding the stream.
const MIN_THREADS: usize = 3;

/// Fewest stream bytes and pixel rows for each thread.
const MIN_BYTES: usize = 16 << 10;
const MIN_ROWS: usize = 160;

/// MCUs at the start of a piece whose place is kept. Photos are in step after a few dozen; flat images may never be.
const FIRST: usize = 4096;

/// After those, the place of every `MARK`th MCU is kept.
const MARK: usize = 64;

crate::pub_structs! {
    /// MCU rows that one thread decodes.
    pub(super) struct Band<const N: usize> { part: Part, start: Start<N>, }
}

crate::short_fns!(pub(super) fn threads(frame: &Frame, stream: &Stream, threads: usize) -> usize => { let bytes = stream.ends.last().map_or(0, |&end| end); let n = threads.min(MAX_THREADS).min(bytes / MIN_BYTES).min(frame.height as usize / MIN_ROWS); if n < MIN_THREADS || frame.restart > 0 { 1 } else { n } } => "How many of `threads` threads a whole image is worth: 1 when it is small or has restart markers.";);

/// Splits the image into bands for `n` threads. `None` when one thread has to decode it.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(super) fn bands<const N: usize, const H: usize, const V: usize>(
    scan: &Scan<N, H, V>,
    stream: &Stream,
    n: usize,
) -> Option<Vec<Band<N>>> {
    let (w, h) = (scan.frame.width as usize, scan.frame.height as usize);
    let rows = scan.mcus[1].div_ceil(n);
    let parts: Vec<Part> = (0..scan.mcus[1])
        .step_by(rows)
        .map(|row| {
            let top = row * 8 * V;
            let region = [0, top, w, (top + rows * 8 * V).min(h)];
            let mut part = Part::new::<H, V>(scan.frame, region);
            part.top = top;
            part
        })
        .collect();
    let wanted: Vec<usize> = parts.iter().map(|part| part.rows[0] * scan.mcus[0]).collect();

    // Every MCU ends before the last byte's padding of up to 7 bits.
    let end = *stream.ends.first()?;
    let (bits, size) = ((end * 8).saturating_sub(7), end.div_ceil(n) * 8);
    let walks: Vec<Option<Walk<N>>> = (0..n)
        .into_par_iter()
        .with_max_len(1)
        .map(|i| walk(scan, stream, (i * size).min(bits), ((i + 1) * size).min(bits)))
        .collect();
    let starts = starts(scan, stream, &walks, &wanted)?;
    Some(parts.into_iter().zip(starts).map(|(part, start)| Band { part, start }).collect())
}

/// Decodes `bands`, which [`bands`] made, into the RGB image `data`. `None` when the stream is corrupt.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(super) fn run<const N: usize, const H: usize, const V: usize>(
    scan: &Scan<N, H, V>,
    stream: &Stream,
    bands: &[Band<N>],
    data: &mut [u8],
) -> Option<()> {
    let rows = bands.get(1).map_or(scan.frame.height as usize, |band| band.part.top);
    data.par_chunks_mut(rows * scan.frame.width as usize * 3)
        .zip_eq(bands)
        .with_max_len(1)
        .try_for_each(|(out, band)| scan.run(stream, &band.part, (band.part.rows[0], band.start), None, out))
}

crate::pub_structs! {
    /// The MCUs a reader sees that starts anywhere, and which are right once it is in step.
    struct Walk<const N: usize> {
        first: Vec<Start<N>> => "Its first MCUs. The DC values count from the walk's start.",
        marks: Vec<Start<N>> => "Its MCUs 0, `MARK`, `2 * MARK`, ...",
        count: usize => "MCUs that start before the piece's end, and the one after them.", end: Start<N>,
    }
}

crate::short_fns!(#[inline] #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")] fn step<const N: usize, const H: usize, const V: usize>( tables: &[(&Table, &Table); N], bits: &mut Bits, pred: &mut [i32; N], ) -> Option<()> => { for (k, ((dc, ac), pred)) in tables.iter().zip(pred).enumerate() { for _ in 0..if k == 0 { H * V } else { 1 } { bits.skip(dc, ac, pred)?; } } Some(()) } => "Steps over the MCU at `bits`, or returns `None` when there cannot be one.";);

/// Walks from bit `from` until an MCU starts at bit `to` or later. `None` when nothing there looks like MCUs, or like
/// more of them than the image has.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn walk<const N: usize, const H: usize, const V: usize>(
    scan: &Scan<N, H, V>,
    stream: &Stream,
    from: usize,
    to: usize,
) -> Option<Walk<N>> {
    let (tables, most) = (scan.tables(), scan.mcus[0] * scan.mcus[1]);
    let mut at = Start { bit: from, pred: [0; N] };
    let mut walk = Walk { first: Vec::with_capacity(FIRST), marks: Vec::new(), count: 0, end: at };
    let mut bits = Bits::at_bit(stream, from, stream.ends[0]);
    while at.bit < to {
        if walk.count < FIRST {
            walk.first.push(at);
        }
        if walk.count % MARK == 0 {
            walk.marks.push(at);
        }
        walk.count += 1;
        if walk.count > most {
            return None;
        }
        if step::<N, H, V>(&tables, &mut bits, &mut at.pred).is_some() {
            at.bit = bits.bit();
            continue;
        }
        // No MCU, so the walk was out of step: it starts over where that showed, always further on.
        at = Start { bit: bits.bit().max(at.bit + 1), pred: [0; N] };
        bits = Bits::at_bit(stream, at.bit, stream.ends[0]);
        walk.first.clear();
        walk.marks.clear();
        walk.count = 0;
    }
    walk.end = at;
    Some(walk)
}

/// The true starts of the MCUs with the ascending numbers `wanted`, or `None` when a walk that is needed never gets in
/// step or the stream is corrupt.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn starts<const N: usize, const H: usize, const V: usize>(
    scan: &Scan<N, H, V>,
    stream: &Stream,
    walks: &[Option<Walk<N>>],
    wanted: &[usize],
) -> Option<Vec<Start<N>>> {
    let tables = scan.tables();
    let mut out = Vec::with_capacity(wanted.len());
    // The next true MCU and its number.
    let (mut now, mut number) = (Start { bit: 0, pred: [0; N] }, 0usize);
    for walk in walks {
        let mut bits = Bits::at_bit(stream, now.bit, stream.ends[0]);
        let mut seen = walk.iter().flat_map(|walk| &walk.first).enumerate().peekable();
        let (met, base) = loop {
            if wanted.get(out.len()) == Some(&number) {
                out.push(now);
            }
            if out.len() == wanted.len() {
                return Some(out);
            }
            while seen.next_if(|(_, start)| start.bit < now.bit).is_some() {}
            let &(index, start) = seen.peek()?;
            if start.bit == now.bit {
                break (index, start.pred);
            }
            step::<N, H, V>(&tables, &mut bits, &mut now.pred)?;
            (now.bit, number) = (bits.bit(), number + 1);
        };
        // From here on the true MCU `number + i` is the walk's `met + i`, with other DC values before both.
        let walk = walk.as_ref()?;
        let shift: [i32; N] = std::array::from_fn(|k| now.pred[k].wrapping_sub(base[k]));
        let right = |start: &Start<N>| Start {
            bit: start.bit,
            pred: std::array::from_fn(|k| start.pred[k].wrapping_add(shift[k])),
        };
        while let Some(&next) = wanted.get(out.len())
            && next - number < walk.count - met
        {
            let index = met + (next - number);
            let mut start = right(&walk.marks[index / MARK]);
            let mut bits = Bits::at_bit(stream, start.bit, stream.ends[0]);
            for _ in 0..index % MARK {
                step::<N, H, V>(&tables, &mut bits, &mut start.pred)?;
            }
            start.bit = bits.bit();
            out.push(start);
        }
        (now, number) = (right(&walk.end), number + walk.count - met);
    }
    (out.len() == wanted.len()).then_some(out)
}
