//! The vectorized fit against the plain loops that defined the packed bytes.

use folo_core::f16;
use folo_core::rng::Rng;

use super::fit::{Fit, Tree, fit};
use super::pack::push_codes;

fn nearest_code(book: &[f32], z: f32) -> usize {
    let (mut lo, mut hi) = (0, book.len() - 1);
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if 2.0 * z > book[mid] + book[mid + 1] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// One element at a time, with literals in a mask of their own.
fn plain_fit(weights: &[f32], group: usize, mut book: Vec<f32>, escape: bool) -> Fit {
    let (len, levels, min_scale) = (weights.len(), book.len(), 1e-7f32);
    let mut scales: Vec<f32> = weights
        .chunks_exact(group)
        .map(|w| (w.iter().map(|&v| v * v).sum::<f32>() / group as f32).sqrt().max(min_scale))
        .collect();
    let mut rare = vec![false; len];
    if escape {
        let mut mags: Vec<f32> = (0..len).map(|i| (weights[i] / scales[i / group]).abs()).collect();
        mags.sort_by(f32::total_cmp);
        let pos = ((len - 1) as f64 * (1.0 - 0.008)).clamp(0.0, (len - 1) as f64);
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        let cut = match hi == lo {
            true => mags[lo],
            false => mags[lo] + (mags[hi] - mags[lo]) * (pos - lo as f64) as f32,
        };
        for (g, s) in scales.iter_mut().enumerate() {
            let mut sum_sq = 0.0f32;
            for i in g * group..(g + 1) * group {
                rare[i] = (weights[i] / *s).abs() > cut;
                if !rare[i] {
                    sum_sq += weights[i] * weights[i];
                }
            }
            *s = (sum_sq / group as f32).sqrt().max(min_scale);
        }
    }
    let assign = |book: &[f32], scales: &[f32]| -> Vec<usize> {
        let code = |i: usize| nearest_code(book, weights[i] / scales[i / group]);
        (0..len).map(|i| if rare[i] { levels } else { code(i) }).collect()
    };
    for _ in 0..10 {
        let mut codes = assign(&book, &scales);
        let (mut counts, mut sums) = (vec![0usize; levels], vec![0.0f64; levels]);
        for (i, &c) in codes.iter().enumerate().filter(|&(_, &c)| c < levels) {
            counts[c] += 1;
            sums[c] += f64::from(weights[i] / scales[i / group]);
        }
        for j in 0..levels {
            let mean = if counts[j] > 0 { (sums[j] / counts[j] as f64) as f32 } else { book[j] };
            book[j] = f16::from_f32(mean).to_f32();
        }
        if !book.windows(2).all(|w| w[0] <= w[1]) {
            book.sort_by(f32::total_cmp);
            codes = assign(&book, &scales);
        }
        for (g, s) in scales.iter_mut().enumerate() {
            let (mut xy, mut yy) = (0.0f64, 0.0f64);
            for i in (g * group..(g + 1) * group).filter(|&i| codes[i] < levels) {
                let y = f64::from(book[codes[i]]);
                xy += f64::from(weights[i]) * y;
                yy += y * y;
            }
            *s = f16::from_f32(((xy / yy.max(1e-12)) as f32).max(min_scale)).to_f32();
        }
    }
    let codes = assign(&book, &scales).into_iter().map(|c| c as u8).collect();
    Fit { book, scales, codes }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn fit_matches_the_plain_loops_bit_for_bit() {
    let mut rng = Rng::seed(41);
    type Draw = fn(&mut Rng, usize) -> f32;
    let draws: [(&str, Draw); 8] = [
        ("normal", |r, _| r.normal() * 0.02),
        ("uniform", |r, _| r.uniform(-0.5, 0.5)),
        ("ties", |r, _| (r.uniform(-4.0, 4.0)).round() * 0.125),
        ("constant", |_, _| -0.25),
        ("zero", |_, i| if i % 2 == 0 { 0.0 } else { -0.0 }),
        ("sparse", |_, i| if i % 37 == 5 { 3.0 } else { 0.0 }),
        ("wide", |r, i| r.normal() * 10f32.powi((i % 60) as i32 - 30)),
        ("extreme", |r, i| [f32::MAX, 1e-45, f32::MIN, -1e-39, 1e19, -1.0][i % 6] * r.uniform(0.5, 1.0)),
    ];
    // Around the lanes of a vector, the four groups summed together and the elements of a block.
    let shapes = [(1, 1), (1, 9), (3, 5), (7, 3), (8, 4), (9, 6), (64, 7), (127, 9), (128, 33), (120, 70)];
    for bits_per_code in 3..=8 {
        let escape = bits_per_code <= 5;
        let levels = (1usize << bits_per_code) - usize::from(escape);
        let start: Vec<f32> =
            (0..levels).map(|i| (i as f32 + 0.5) / levels as f32 * 5.0 - 2.5).map(|v| v * v.abs()).collect();
        for (name, draw) in draws {
            for (group, groups) in shapes {
                let w: Vec<f32> = (0..group * groups).map(|i| draw(&mut rng, i)).collect();
                let got = fit(&w, group, start.clone(), escape);
                let want = plain_fit(&w, group, start.clone(), escape);
                let tag = format!("{bits_per_code} bits, {name}, {groups} groups of {group}");
                assert_eq!(bits(&got.book), bits(&want.book), "{tag}: book");
                assert_eq!(bits(&got.scales), bits(&want.scales), "{tag}: scales");
                assert_eq!(got.codes, want.codes, "{tag}: codes");
            }
        }
    }
}

#[test]
fn tree_finds_the_code_of_a_binary_search() {
    let mut rng = Rng::seed(43);
    let special = [f32::NEG_INFINITY, f32::MIN, -1e-45, -0.0, 0.0, 1e-45, f32::MAX, f32::INFINITY, f32::NAN];
    for levels in [7usize, 8, 15, 16, 31, 32, 64, 128, 256] {
        for round in 0..6 {
            let mut book: Vec<f32> = (0..levels).map(|_| rng.normal()).collect();
            match round {
                1 => book.iter_mut().for_each(|v| *v = (*v * 2.0).round()),
                2 => book[levels - 2..].fill(f32::INFINITY),
                3 => (book[0], book[levels - 1]) = (f32::NEG_INFINITY, f32::INFINITY),
                // Not a sorted book for `<=`: the search still has one answer.
                4 => (book[0], book[1]) = (-f32::NAN, f32::NAN),
                _ => {}
            }
            book.sort_by(f32::total_cmp);
            let tree = Tree::new(&book);
            let mut w: Vec<f32> = (0..200).map(|_| rng.normal() * 1.5).collect();
            // Entries, and the thresholds between them with their neighbours.
            w.extend(&book);
            w.extend(
                book.windows(2).map(|p| (p[0] + p[1]) * 0.5).flat_map(|t| [t, t.next_up(), t.next_down()]),
            );
            w.extend(special);
            for (len, scale) in (0..18).map(|n| (n, 1.0)).chain([(w.len(), 1.0), (w.len(), 0.37)]) {
                let w = &w[w.len() - len..];
                let keep = (levels < 256).then_some(levels as u8);
                let marked: Vec<u8> = (0..len).map(|i| if i % 5 == 3 { levels as u8 } else { 1 }).collect();
                for keep in [None, keep] {
                    let want: Vec<u8> = (w.iter().zip(&marked))
                        .map(
                            |(&v, &c)| if Some(c) == keep { c } else { nearest_code(&book, v / scale) as u8 },
                        )
                        .collect();
                    let (mut fast, mut plain) = (marked.clone(), marked.clone());
                    let (mut fast_z, mut plain_z) = (vec![9.0; len], vec![9.0; len]);
                    tree.assign(w, scale, keep, &mut fast, &mut fast_z);
                    tree.assign_scalar(w, scale, keep, &mut plain, &mut plain_z);
                    assert_eq!((&fast, &plain), (&want, &want), "{levels} levels, round {round}, {len} long");
                    assert_eq!(bits(&fast_z), bits(&plain_z), "{levels} levels, round {round}, {len} long");
                }
            }
        }
    }
}

#[test]
fn codes_are_written_lowest_bit_first() {
    let mut rng = Rng::seed(47);
    for width in 3..=8u8 {
        for len in (0..26).chain([1000, 1003]) {
            let codes: Vec<u8> = (0..len).map(|_| (rng.next_u64() % (1 << width)) as u8).collect();
            let mut want = vec![0u8; (len * usize::from(width)).div_ceil(8)];
            for (i, bit) in codes.iter().flat_map(|&c| (0..width).map(move |b| c >> b & 1)).enumerate() {
                want[i / 8] |= bit << (i % 8);
            }
            let mut got = vec![0xa5];
            push_codes(&mut got, &codes, width);
            assert_eq!((got[0], &got[1..]), (0xa5, &want[..]), "{len} codes of {width} bits");
        }
    }
}
