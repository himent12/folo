//! Cross-size static liveness aliasing for internal forward-plan buffers.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use crate::context::binds::FxHashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LiveInterval {
    pub(super) size: u64,
    pub(super) usage: wgpu::BufferUsages,
    pub(super) first_use: usize,
    pub(super) last_use: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct BufferSlot {
    pub(super) size: u64,
    pub(super) usage: wgpu::BufferUsages,
    pub(super) members: Vec<usize>,
}

/// Assigns each internal buffer lifetime to a physical slot of matching `usage` and `slot.size >= iv.size`
/// so two lifetimes share a slot only when their `[first_use, last_use]` op-index intervals are strictly
/// disjoint (`a.last_use < b.first_use`).
///
/// Processing intervals in descending `size` (ascending `(first_use, last_use)` within each size) and picking
/// the smallest fitting slot (`slot.size`), breaking ties by earliest upcoming use (filling bounded holes
/// first) and then oldest prior use (maximizing GPU pipelining distance), guarantees total slot bytes never
/// exceed exact-size interval coloring while collapsing multi-resolution activations across size classes.
pub(super) fn alias_internal_intervals(intervals: &[LiveInterval]) -> (Vec<usize>, Vec<BufferSlot>) {
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by_key(|&i| (Reverse(intervals[i].size), intervals[i].first_use, intervals[i].last_use, i));

    let mut slot_of = vec![0usize; intervals.len()];
    let mut slots: Vec<BufferSlot> = Vec::new();
    let mut ranges: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut by_usage: FxHashMap<wgpu::BufferUsages, BTreeMap<u64, Vec<usize>>> = FxHashMap::default();

    for idx in order {
        let iv = intervals[idx];
        debug_assert!(iv.first_use <= iv.last_use);
        let by_size = by_usage.entry(iv.usage).or_default();
        let mut chosen: Option<(usize, usize, usize, Option<usize>)> = None;
        for (_, slot_ids) in by_size.range(iv.size..) {
            for &slot_id in slot_ids {
                let rs = &ranges[slot_id];
                let pos = rs.partition_point(|&(first, _)| first < iv.first_use);
                let prev_last = (pos > 0).then(|| rs[pos - 1].1);
                let next_first = rs.get(pos).map_or(usize::MAX, |r| r.0);
                if prev_last.is_some_and(|l| l >= iv.first_use) || iv.last_use >= next_first {
                    continue;
                }
                if chosen.is_none_or(|(_, _, bn, bp)| (next_first, prev_last) < (bn, bp)) {
                    chosen = Some((slot_id, pos, next_first, prev_last));
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        if let Some((slot_id, pos, _, _)) = chosen {
            ranges[slot_id].insert(pos, (iv.first_use, iv.last_use));
            slots[slot_id].members.insert(pos, idx);
            slot_of[idx] = slot_id;
        } else {
            let slot_id = slots.len();
            slots.push(BufferSlot { size: iv.size, usage: iv.usage, members: vec![idx] });
            ranges.push(vec![(iv.first_use, iv.last_use)]);
            by_size.entry(iv.size).or_default().push(slot_id);
            slot_of[idx] = slot_id;
        }
    }

    (slot_of, slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RW: wgpu::BufferUsages =
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC).union(wgpu::BufferUsages::COPY_DST);
    const STORAGE_DST: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

    fn iv(size: u64, usage: wgpu::BufferUsages, first_use: usize, last_use: usize) -> LiveInterval {
        LiveInterval { size, usage, first_use, last_use }
    }

    fn verify_slot_invariants(intervals: &[LiveInterval], slot_of: &[usize], slots: &[BufferSlot]) {
        assert_eq!(slot_of.len(), intervals.len());
        let mut seen = vec![false; intervals.len()];
        for (slot_id, slot) in slots.iter().enumerate() {
            assert!(!slot.members.is_empty());
            let (mut prev_last, mut max_sz) = (None::<usize>, 0u64);
            for &idx in &slot.members {
                assert!(!seen[idx] && slot_of[idx] == slot_id);
                seen[idx] = true;
                let cur = intervals[idx];
                assert!(cur.size <= slot.size && cur.usage == slot.usage);
                max_sz = max_sz.max(cur.size);
                assert!(prev_last.is_none_or(|p| p < cur.first_use), "overlap in slot {slot_id}: {cur:?}");
                prev_last = Some(cur.last_use);
            }
            assert_eq!(max_sz, slot.size);
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn alias_empty_and_sequential_chain_uses_two_slots() {
        let (slot_of, slots) = alias_internal_intervals(&[]);
        assert!(slot_of.is_empty() && slots.is_empty());

        // Producer-consumer chain: [0,1], [1,2], ..., [9,10].
        // Adjacent intervals share an op index and must not alias; alternating ones do.
        let chain: Vec<_> = (0..10).map(|i| iv(1024, RW, i, i + 1)).collect();
        let (slot_of, slots) = alias_internal_intervals(&chain);
        verify_slot_invariants(&chain, &slot_of, &slots);
        assert_eq!(slots.len(), 2);
        for i in 0..9 {
            assert_ne!(slot_of[i], slot_of[i + 1]);
        }
        for i in 0..8 {
            assert_eq!(slot_of[i], slot_of[i + 2]);
        }
    }

    #[test]
    fn alias_preserves_skip_connections_same_op_and_distinct_buckets() {
        // Long residual [0, 10] overlapping an inner chain [1,2]..[5,6], plus same-op point intervals
        // [5,5] & [5,5] and strictly disjoint different size / different usage intervals.
        let intervals = vec![
            iv(1024, RW, 0, 10),
            iv(1024, RW, 1, 2),
            iv(1024, RW, 2, 3),
            iv(1024, RW, 3, 4),
            iv(1024, RW, 4, 5),
            iv(1024, RW, 5, 5),
            iv(1024, RW, 5, 5),
            iv(2048, RW, 11, 12),
            iv(1024, STORAGE_DST, 13, 14),
        ];
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        verify_slot_invariants(&intervals, &slot_of, &slots);
        // Residual [0,10] never shares with any inner interval; the two [5,5] never share with [4,5] or each other.
        for i in 1..7 {
            assert_ne!(slot_of[0], slot_of[i]);
        }
        assert_ne!(slot_of[4], slot_of[5]);
        assert_ne!(slot_of[4], slot_of[6]);
        assert_ne!(slot_of[5], slot_of[6]);
        // Disjoint 2048 B RW interval aliases with a non-overlapping 1024 B RW lifetime, while distinct
        // usage (STORAGE_DST) still gets its own dedicated slot.
        assert_eq!(slots[slot_of[7]].size, 2048);
        assert!(slots[slot_of[7]].members.len() >= 2);
        assert_eq!(slots[slot_of[8]].members, vec![8]);
        // Peak live in RW is 4 at op 5 (one aliases with the 2048 B slot at [11,12]), plus 1 STORAGE_DST = 5 slots.
        assert_eq!(slots.len(), 5);
        assert_eq!(slots.iter().map(|s| s.size).sum::<u64>(), 2048 + 3 * 1024 + 1024);
    }

    #[test]
    fn alias_prefers_oldest_dead_slot_and_handles_unsorted_inputs() {
        // Out-of-order inputs: slot A dies at op 1, slot B dies at op 3, interval C starts at op 5.
        // Oldest-dead selection must reuse slot A (last_use 1 < 3) for maximum GPU pipelining distance.
        let intervals = vec![
            iv(512, RW, 5, 6), // C (input idx 0)
            iv(512, RW, 0, 3), // B (input idx 1)
            iv(512, RW, 0, 1), // A (input idx 2)
        ];
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        verify_slot_invariants(&intervals, &slot_of, &slots);
        assert_eq!(slots.len(), 2);
        assert_eq!(slot_of[0], slot_of[2]);
        assert_ne!(slot_of[0], slot_of[1]);
    }

    #[test]
    fn alias_matches_exact_chromatic_number_on_random_dags() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let sizes = [256u64, 512, 1024];
        let usages = [RW, STORAGE_DST];
        for _ in 0..64 {
            let n = 1 + (next() as usize % 32);
            let mut intervals = Vec::with_capacity(n);
            for _ in 0..n {
                let a = next() as usize % 20;
                let b = a + (next() as usize % 8);
                let size = sizes[next() as usize % sizes.len()];
                let usage = usages[next() as usize % usages.len()];
                intervals.push(iv(size, usage, a, b));
            }
            let (slot_of, slots) = alias_internal_intervals(&intervals);
            verify_slot_invariants(&intervals, &slot_of, &slots);

            // Cross-size best-fit never exceeds exact-size slot counts per `(size, usage)` bucket
            // and never uses more total bytes than exact-size interval coloring.
            let mut exact_bytes = 0u64;
            for &size in &sizes {
                for &usage in &usages {
                    let bucket_slots = slots.iter().filter(|s| s.size == size && s.usage == usage).count();
                    let max_live = (0..28)
                        .map(|t| {
                            intervals
                                .iter()
                                .filter(|x| {
                                    x.size == size && x.usage == usage && x.first_use <= t && t <= x.last_use
                                })
                                .count()
                        })
                        .max()
                        .unwrap_or(0);
                    assert!(
                        bucket_slots <= max_live,
                        "size={size} slots={bucket_slots} > max_live={max_live}"
                    );
                    exact_bytes += max_live as u64 * size;
                }
            }
            let total_bytes: u64 = slots.iter().map(|s| s.size).sum();
            assert!(total_bytes <= exact_bytes);
        }

        // Multi-resolution pyramid (descending + ascending stages): cross-size aliasing saves >= 50%.
        let pyramid: Vec<_> = [16u64, 16, 8, 8, 4, 4, 2, 2, 4, 8, 16]
            .iter()
            .enumerate()
            .map(|(i, &m)| iv(m << 20, RW, i, i + 1))
            .collect();
        let (slot_of, slots) = alias_internal_intervals(&pyramid);
        verify_slot_invariants(&pyramid, &slot_of, &slots);
        assert_eq!(slots.len(), 2);
        assert_eq!(slots.iter().map(|s| s.size).sum::<u64>(), 32 << 20);
    }
}
