//! Stable radix sort for the long lists of small records that NMS and the evaluator order by an integer key.

/// Records from which this beats a comparison sort. A shorter list does not repay the counting.
const MIN_LEN: usize = 512;
const DIGIT_BITS: u32 = 11;
const DIGITS: usize = 1 << DIGIT_BITS;

/// Sort `v` by `key`, whose values fit in `bits` bits, keeping the order of records with equal keys.
pub(crate) fn sort_by_int_key<T: Copy + Default>(v: &mut Vec<T>, bits: u32, key: impl Fn(&T) -> u64) {
    debug_assert!(v.iter().all(|x| bits >= 64 || key(x) >> bits == 0), "a key has more than {bits} bits");
    if bits == 0 {
        return;
    }
    if v.len() < MIN_LEN || v.len() > u32::MAX as usize {
        v.sort_by_key(key);
        return;
    }
    // Least significant digit first. One read counts every digit.
    let digit = |x: &T, d: usize| (key(x) >> (d as u32 * DIGIT_BITS)) as usize & (DIGITS - 1);
    let mut counts = vec![[0u32; DIGITS]; bits.min(64).div_ceil(DIGIT_BITS) as usize];
    for x in v.iter() {
        for (d, count) in counts.iter_mut().enumerate() {
            count[digit(x, d)] += 1;
        }
    }
    let mut out = vec![T::default(); v.len()];
    for (d, next) in counts.iter_mut().enumerate() {
        let mut start = 0;
        for n in next.iter_mut() {
            start += std::mem::replace(n, start);
        }
        for x in v.iter() {
            let slot = &mut next[digit(x, d)];
            out[*slot as usize] = *x;
            *slot += 1;
        }
        std::mem::swap(v, &mut out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_stable_comparison_sort() {
        let mut rng = folo_core::rng::Rng::seed(0x4AD1);
        for n in [0, 1, MIN_LEN - 1, MIN_LEN, MIN_LEN + 1, 5000] {
            for bits in [0u32, 1, 10, 11, 12, 22, 23, 32, 45, 64] {
                // Small key ranges repeat keys, where the second field shows whether their order was kept.
                let mask = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
                let mut v: Vec<(u64, u32)> = (0..n as u32).map(|i| (rng.next_u64() & mask, i)).collect();
                let mut want = v.clone();
                want.sort_by_key(|x| x.0);
                sort_by_int_key(&mut v, bits, |x| x.0);
                assert_eq!(v, want, "n={n} bits={bits}");
            }
        }
    }
}
