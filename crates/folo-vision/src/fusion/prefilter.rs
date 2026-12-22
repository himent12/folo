//! Ordered neighbourhoods for box fusion and score calibration.
//!
//! Group exclusive followers by owner once. For non-exclusive neighbourhoods, an
//! intersection of four bitsets tests 64 boxes at a time. The mask is only a
//! prefilter. The caller still computes the original overlap and threshold.

use crate::boxes::Xyxy;

/// Invert NMS owner positions while keeping candidates in ascending input order.
pub(super) struct Members {
    offsets: Vec<usize>,
    indices: Vec<usize>,
    /// True when every kept candidate `k` is already present in its own bucket `kp`.
    has_self: bool,
}

impl Members {
    pub(super) fn new(kept: &[usize], classes: &[u32], agnostic: bool, owners: &[u32]) -> Self {
        let pairs = owners.iter().enumerate().filter_map(|(j, &owner)| {
            let p = owner as usize;
            (p < kept.len() && (agnostic || classes[j] == classes[kept[p]])).then_some((p, j))
        });
        let mut grouped = Self::group(kept.len(), pairs);
        grouped.has_self = kept.iter().enumerate().all(|(kp, &k)| owners.get(k) == Some(&(kp as u32)));
        grouped
    }

    // Stable counting sort. The same two passes invert owners and group
    // dense class IDs, so the common case needs no per-box binary search.
    fn group(count: usize, pairs: impl DoubleEndedIterator<Item = (usize, usize)> + Clone) -> Self {
        let mut offsets = vec![0; count + 1];
        for (p, _) in pairs.clone() {
            offsets[p] += 1;
        }
        let mut len = 0;
        for end in &mut offsets {
            len += *end;
            *end = len;
        }
        let mut indices = vec![0; len];
        for (p, j) in pairs.rev() {
            offsets[p] -= 1;
            indices[offsets[p]] = j;
        }
        Self { offsets, indices, has_self: false }
    }

    /// Visit every member of bucket `kp` in ascending input order, inserting `k` if omitted from a custom owner array.
    #[inline]
    pub(super) fn for_each(&self, kp: usize, k: usize, mut f: impl FnMut(usize)) {
        let group = &self.indices[self.offsets[kp]..self.offsets[kp + 1]];
        if self.has_self {
            for &j in group {
                f(j);
            }
            return;
        }
        let at = group.partition_point(|&j| j < k);
        for &j in &group[..at] {
            f(j);
        }
        f(k);
        for &j in &group[at + usize::from(group.get(at) == Some(&k))..] {
            f(j);
        }
    }

    /// A custom owner array can omit the kept box. Merge it at its original position.
    #[inline]
    pub(super) fn of(&self, kp: usize, k: usize) -> impl Iterator<Item = usize> + '_ {
        let group = &self.indices[self.offsets[kp]..self.offsets[kp + 1]];
        let at = group.partition_point(|&j| j < k);
        group[..at]
            .iter()
            .copied()
            .chain(std::iter::once(k))
            .chain(group[at + usize::from(group.get(at) == Some(&k))..].iter().copied())
    }
}

const BINS: usize = 64;

/// For each x or y bin, candidates starting at or before it, or ending at or after it.
pub(super) struct Bands {
    prefix: Vec<u64>,
    words: usize,
    origin: [f64; 2],
    scale: [f64; 2],
    inset: f64,
}

impl Bands {
    pub(super) fn new(order: &[usize], boxes: &[Xyxy], threshold: f32) -> Self {
        let words = order.len().div_ceil(64);
        // Projecting rectangles onto either axis can only increase IoU.
        // Intervals of lengths w,v with IoU >= t must intersect by at
        // least (w+v)*t/(1+t). Inset each end by its share of that distance.
        // Use a loose bound (1% extra leeway for f32 area and union
        // rounding). Keep the full intervals for tiny thresholds and
        // extreme dimensions, where area arithmetic may under/overflow.
        let inset = if threshold >= 0.10
            && order.iter().all(|&j| {
                let b = boxes[j];
                (1e-12..=1e12).contains(&b.width()) && (1e-12..=1e12).contains(&b.height())
            }) {
            let t = threshold.min(1.0) as f64;
            0.99 * t / (1.0 + t)
        } else {
            0.0
        };
        let mut index =
            Self { prefix: vec![0; 4 * BINS * words], words, origin: [0.; 2], scale: [0.; 2], inset };
        // Clamping outliers to an edge bin preserves every potential overlap.
        let mut sample = [[0.; BINS]; 2];
        for i in 0..BINS {
            let b = boxes[order[i * order.len() / BINS]];
            sample[0][i] = 0.5 * b.x1 + 0.5 * b.x2;
            sample[1][i] = 0.5 * b.y1 + 0.5 * b.y2;
        }
        for (axis, xs) in sample.iter_mut().enumerate() {
            xs.sort_unstable_by(f32::total_cmp);
            let (lo, hi) = (xs[2] as f64, xs[BINS - 3] as f64);
            if lo.is_finite() && hi.is_finite() && hi > lo {
                index.origin[axis] = lo;
                index.scale[axis] = BINS as f64 / (hi - lo);
            }
        }
        for (i, &j) in order.iter().enumerate() {
            let [x1, y1, x2, y2] = index.bounds(boxes[j]);
            for (axis, bin) in [x1, y1, BINS - 1 - x2, BINS - 1 - y2].into_iter().enumerate() {
                index.prefix[(axis * BINS + bin) * words + i / 64] |= 1 << (i % 64);
            }
        }
        for table in index.prefix.chunks_exact_mut(BINS * words) {
            for p in words..table.len() {
                table[p] |= table[p - words];
            }
        }
        index
    }

    #[inline]
    fn bounds(&self, b: Xyxy) -> [usize; 4] {
        // float-to-integer casts saturate at zero for negative values
        let bin = |v: f64, a: usize| (((v - self.origin[a]) * self.scale[a]) as usize).min(BINS - 1);
        let [x1, y1, x2, y2] = b.to_array().map(f64::from);
        let (dx, dy) = ((x2 - x1) * self.inset, (y2 - y1) * self.inset);
        [bin(x1 + dx, 0), bin(y1 + dy, 1), bin(x2 - dx, 0), bin(y2 - dy, 1)]
    }

    #[inline]
    pub(super) fn query(&self, b: Xyxy) -> impl Fn(usize) -> u64 + '_ {
        let [x1, y1, x2, y2] = self.bounds(b);
        let [a, b, c, d] = [x2, BINS + y2, 3 * BINS - 1 - x1, 4 * BINS - 1 - y1]
            .map(|bin| &self.prefix[bin * self.words..][..self.words]);
        move |w| a[w] & b[w] & c[w] & d[w]
    }
}

/// Class buckets shared by owner assignment, voting and consensus.
pub(super) struct Buckets<'a> {
    boxes: &'a [Xyxy],
    classes: &'a [u32],
    agnostic: bool,
    order: Vec<usize>,
    offsets: Vec<usize>,
    bands: Option<Bands>,
    hits: Vec<usize>,
}

impl<'a> Buckets<'a> {
    pub(super) fn new(
        kept: &[usize],
        boxes: &'a [Xyxy],
        classes: &'a [u32],
        agnostic: bool,
        iou: f32,
    ) -> Self {
        let n = boxes.len();
        let (order, offsets) = if agnostic {
            ((0..n).collect(), Vec::new())
        } else {
            let max = classes[..n].iter().copied().max().unwrap_or(0) as usize;
            if max < n {
                let groups = Members::group(max + 1, (0..n).map(|j| (classes[j] as usize, j)));
                (groups.indices, groups.offsets)
            } else {
                // Arbitrary u32 class IDs must not dictate allocation size.
                let mut order: Vec<_> = (0..n).collect();
                order.sort_by_key(|&j| classes[j]);
                (order, Vec::new())
            }
        };
        // A nonpositive or unordered cutoff can admit even disjoint boxes.
        let bands = (iou > 0.
            && kept.len() >= 12
            && boxes.len() >= 64
            && (agnostic
                || offsets.windows(2).any(|w| w[1] - w[0] >= 64)
                || (offsets.is_empty()
                    && order.chunk_by(|&a, &b| classes[a] == classes[b]).any(|g| g.len() >= 64))))
        .then(|| Bands::new(&order, boxes, iou));
        Self { boxes, classes, agnostic, order, offsets, bands, hits: Vec::new() }
    }

    pub(super) fn of(&mut self, k: usize) -> &[usize] {
        let (lo, hi) = if self.agnostic {
            (0, self.order.len())
        } else if !self.offsets.is_empty() {
            let c = self.classes[k] as usize;
            (self.offsets[c], self.offsets[c + 1])
        } else {
            let c = self.classes[k];
            let lo = self.order.partition_point(|&i| self.classes[i] < c);
            let hi = self.order.partition_point(|&i| self.classes[i] <= c);
            (lo, hi)
        };
        let Some(bands) = &self.bands else { return &self.order[lo..hi] };
        if hi - lo < 64 || !self.boxes[k].is_finite() || self.boxes[k].area() <= 0. {
            return &self.order[lo..hi];
        }
        let inside = bands.query(self.boxes[k]);
        self.hits.clear();
        for w in lo / 64..hi.div_ceil(64) {
            let mut bits = inside(w);
            if w == lo / 64 {
                bits &= u64::MAX << (lo % 64);
            }
            if w == (hi - 1) / 64 {
                bits &= u64::MAX >> (63 - (hi - 1) % 64);
            }
            // Near-identical boxes give an almost full mask. Bail out
            // early rather than copy most of the bucket to scratch.
            if (bits == u64::MAX && w == lo.div_ceil(64))
                || (self.hits.len() + bits.count_ones() as usize) * 2 >= hi - lo
            {
                return &self.order[lo..hi];
            }
            while bits != 0 {
                let p = w * 64 + bits.trailing_zeros() as usize;
                self.hits.push(self.order[p]);
                bits &= bits - 1;
            }
        }
        &self.hits
    }
}
