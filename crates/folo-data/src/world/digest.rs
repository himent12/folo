//! 64-bit FNV-1a, the digest of `.fep` shards: byte by byte, or the same value on several threads for large data.
//!
//! A step is `h = (h ^ byte) * PRIME`. The xor only changes the low byte of `h`, so everything above it is just
//! multiplied along: `n` bytes that take a lone low byte `l` to `e` take a whole `h` with that low byte to
//! `e + (h - l) * PRIME^n`. Units of the data can therefore be hashed separately once the low byte before each of them
//! is known. Two passes over all units at once find it. The low half of that byte depends on nothing above it, so
//! the first pass maps its 16 values before each unit to those after it; with these chained, the second pass does the
//! same for the high half.

use crate::synthetic::raster::with_avx2;
use rayon::prelude::*;
use std::io::Write;

pub(crate) const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Bytes hashed as one unit.
const UNIT: usize = 4096;
/// Units hashed in turns by one thread, so that a multiplication need not wait for the one before it.
const LANES: usize = 8;
/// Less than this is hashed byte by byte.
const MIN_BYTES: usize = 1 << 20;
/// Units hashed at a time (64 MB of whole ones). Parts may overlap, as the frames of a damaged shard can, so there is
/// no other limit on how many units they have and on the memory those need.
const BATCH: usize = 16 << 10;

#[inline]
pub(crate) fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    hash
}

/// [`fnv1a_update`] with all of `parts` in order.
pub(crate) fn fnv1a_parts<'a>(hash: u64, parts: impl Iterator<Item = &'a [u8]> + Clone) -> u64 {
    if worth_splitting(parts.clone()) { in_units(hash, parts) } else { parts.fold(hash, fnv1a_update) }
}

/// Writes `parts` to `out` and returns [`fnv1a_parts`]. Large data is hashed while it is written.
pub(crate) fn write_hashed(out: &mut impl Write, hash: u64, parts: &[&[u8]]) -> std::io::Result<u64> {
    let mut write = || parts.iter().try_for_each(|p| out.write_all(p));
    if !worth_splitting(parts.iter().copied()) {
        write()?;
        return Ok(parts.iter().fold(hash, |h, p| fnv1a_update(h, p)));
    }
    let mut digest = hash;
    rayon::in_place_scope(|s| {
        s.spawn(|_| digest = in_units(hash, parts.iter().copied()));
        write()
    })?;
    Ok(digest)
}

fn worth_splitting<'a>(parts: impl Iterator<Item = &'a [u8]>) -> bool {
    !crate::par::is_serial()
        && rayon::current_num_threads() > 2
        && parts.fold(0usize, |sum, p| sum.saturating_add(p.len())) >= MIN_BYTES
}

fn in_units<'a>(mut hash: u64, parts: impl Iterator<Item = &'a [u8]>) -> u64 {
    let mut units = parts.flat_map(|p| p.chunks(UNIT));
    loop {
        let batch = Units::new(units.by_ref().take(BATCH).collect());
        if batch.all.is_empty() {
            return hash;
        }
        hash = hash_batch(hash, &batch);
    }
}

fn hash_batch(mut hash: u64, units: &Units<'_>) -> u64 {
    let lows = |start: &(dyn Fn(usize) -> [u16; 16] + Sync)| units.run(start, low_bytes_whole, low_bytes_one);

    let after = lows(&|_| std::array::from_fn(|half| half as u16));
    let halves = chain(hash as u8 & 15, &after, |half, after| after[half as usize] as u8 & 15);
    let after = lows(&|unit| std::array::from_fn(|high| (high << 4) as u16 | u16::from(halves[unit])));
    let lows = chain(hash as u8, &after, |low, after| after[low as usize >> 4] as u8);

    let ends =
        units.run(&|unit| u64::from(lows[unit]), hash_whole, |unit, hash| *hash = fnv1a_update(*hash, unit));
    for ((unit, low), end) in units.all.iter().zip(lows).zip(ends) {
        let above = hash.wrapping_sub(u64::from(low));
        hash = end.wrapping_add(above.wrapping_mul(FNV_PRIME.wrapping_pow(unit.len() as u32)));
    }
    hash
}

/// The state before each unit, given what each one turns its 16 possible states into.
fn chain(mut state: u8, after: &[[u16; 16]], next: impl Fn(u8, &[u16; 16]) -> u8) -> Vec<u8> {
    let step = |after| {
        let before = state;
        state = next(before, after);
        before
    };
    after.iter().map(step).collect()
}

struct Units<'a> {
    all: Vec<&'a [u8]>,
    /// Groups of units of [`UNIT`] bytes, as indices into `all`.
    whole: Vec<[usize; LANES]>,
    /// The other units: shorter ones, and too few whole ones for a group.
    rest: Vec<usize>,
}

impl<'a> Units<'a> {
    fn new(all: Vec<&'a [u8]>) -> Self {
        let (whole, mut rest): (Vec<usize>, Vec<usize>) = (0..all.len()).partition(|&i| all[i].len() == UNIT);
        let (whole, left) = whole.as_chunks::<LANES>();
        rest.extend(left);
        Units { all, whole: whole.to_vec(), rest }
    }

    /// The state after each unit, from `start(unit)` before it, with functions that take the states through a group
    /// of whole units and through one unit.
    fn run<S: Copy + Default + Send + Sync>(
        &self,
        start: &(dyn Fn(usize) -> S + Sync),
        group: impl Fn(&[&[u8]; LANES], &mut [S; LANES]) + Sync,
        one: impl Fn(&[u8], &mut S) + Sync,
    ) -> Vec<S> {
        let grouped: Vec<[S; LANES]> = self
            .whole
            .par_iter()
            .with_min_len(2)
            .map(|ids| {
                let mut states = ids.map(start);
                group(&ids.map(|i| self.all[i]), &mut states);
                states
            })
            .collect();
        let single: Vec<S> = self
            .rest
            .par_iter()
            .with_min_len(8)
            .map(|&i| {
                let mut state = start(i);
                one(self.all[i], &mut state);
                state
            })
            .collect();
        let mut out = vec![S::default(); self.all.len()];
        for (&i, s) in self.whole.as_flattened().iter().zip(grouped.into_flattened()) {
            out[i] = s;
        }
        for (&i, s) in self.rest.iter().zip(single) {
            out[i] = s;
        }
        out
    }
}

with_avx2! {
    /// Takes 16 low bytes of a hash through each unit. The upper halves of the `u16`s hold rubbish.
    fn low_bytes_whole(units: &[&[u8]; LANES], lows: &mut [[u16; 16]; LANES]) = low_bytes_whole_body;
}
with_avx2! {
    /// [`low_bytes_whole`] for one unit of any length.
    fn low_bytes_one(unit: &[u8], lows: &mut [u16; 16]) = low_bytes_one_body;
}

#[inline(always)]
fn low_bytes_whole_body(units: &[&[u8]; LANES], lows: &mut [[u16; 16]; LANES]) {
    let units = units.map(|u| &u[..UNIT]);
    for i in 0..UNIT {
        for (unit, lows) in units.iter().zip(&mut *lows) {
            low_step(unit[i], lows);
        }
    }
}

#[inline(always)]
fn low_bytes_one_body(unit: &[u8], lows: &mut [u16; 16]) {
    unit.iter().for_each(|&b| low_step(b, lows));
}

#[inline(always)]
fn low_step(byte: u8, lows: &mut [u16; 16]) {
    for l in lows {
        *l = (*l ^ u16::from(byte)).wrapping_mul(FNV_PRIME as u16);
    }
}

fn hash_whole(units: &[&[u8]; LANES], hashes: &mut [u64; LANES]) {
    let units = units.map(|u| &u[..UNIT]);
    for i in 0..UNIT {
        for (unit, h) in units.iter().zip(&mut *hashes) {
            *h = (*h ^ u64::from(unit[i])).wrapping_mul(FNV_PRIME);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn units_hash_like_bytes_in_order() {
        assert_eq!(fnv1a_update(FNV_OFFSET_BASIS, b"foobar"), 0x8594_4171_f739_67e8);
        let mut rng = Rng::new(5);
        let data: Vec<u8> = (0..3 * MIN_BYTES / 2).map(|_| rng.next_u32() as u8).collect();
        for case in 0..40u64 {
            let start = if case == 0 { FNV_OFFSET_BASIS } else { rng.next_u64() };
            let mut left = &data[..if case < 4 { data.len() } else { rng.below(20 * UNIT) }];
            let longest =
                [1, 7, UNIT, UNIT + 1, 50_000, data.len() + 1][case as usize % 6].max(left.len() / 300 + 1);
            let mut parts: Vec<&[u8]> = vec![&[]];
            while !left.is_empty() {
                let (part, rest) = left.split_at((1 + rng.below(longest)).min(left.len()));
                parts.push(part);
                left = rest;
            }
            let want = parts.iter().fold(start, |h, p| fnv1a_update(h, p));
            assert_eq!(in_units(start, parts.iter().copied()), want, "{case}");
            assert_eq!(fnv1a_parts(start, parts.iter().copied()), want, "{case}");
            let mut out = Vec::new();
            assert_eq!(write_hashed(&mut out, start, &parts).unwrap(), want);
            assert_eq!(out, parts.concat());
        }
        let mut full = std::io::Cursor::new([0u8; 10]);
        assert!(write_hashed(&mut full.get_mut().as_mut_slice(), 1, &[&data]).is_err());
    }

    #[test]
    fn more_units_than_a_batch_hash_like_bytes_in_order() {
        let mut rng = Rng::new(6);
        let data: Vec<u8> = (0..3 * UNIT + 5).map(|_| rng.next_u32() as u8).collect();
        // Overlapping parts, of one unit and of several.
        for (len, count) in [(3, 2 * BATCH + 9), (data.len() - 40, BATCH / 4 + 1), (UNIT, BATCH)] {
            let parts = (0..count).map(|i| &data[i % 40..][..len]);
            let want = parts.clone().fold(1, fnv1a_update);
            assert_eq!(in_units(1, parts.clone()), want, "{len}");
            assert_eq!(fnv1a_parts(1, parts), want, "{len}");
        }
    }
}
