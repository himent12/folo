//! Strided views over storage, and the row iterator CPU kernels use to walk them.

use crate::shape::{DimVec, copy_dims, dims_from_fn};
use crate::{Error, Result, Shape};

/// Maps logical indices to storage indices: `storage[offset + sum(i_k * strides[k])]`.
#[derive(Debug, PartialEq, Eq)]
pub struct Layout {
    shape: Shape,
    strides: DimVec,
    offset: usize,
}

impl Clone for Layout {
    #[inline]
    fn clone(&self) -> Self {
        Layout { shape: self.shape.clone(), strides: copy_dims(&self.strides), offset: self.offset }
    }
}

macro_rules! layout_getters {
    ($($doc:literal pub fn $name:ident(&$self:ident) -> $ret:ty { $body:expr })*) => {
        $(#[doc = $doc] #[inline] pub fn $name(&$self) -> $ret { $body })*
    };
}

impl Layout {
    /// Row-major layout at offset 0.
    pub fn contiguous(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        Layout { strides: shape.contiguous_strides(), shape, offset: 0 }
    }

    /// Row-major layout starting at `offset`.
    pub(crate) fn contiguous_at(shape: Shape, offset: usize) -> Self {
        Layout { strides: shape.contiguous_strides(), shape, offset }
    }

    /// A layout from raw parts; caller must keep it inside storage bounds.
    pub fn new(shape: Shape, strides: DimVec, offset: usize) -> Self {
        assert_eq!(shape.rank(), strides.len(), "Layout::new: rank of shape and strides differ");
        Layout { shape, strides, offset }
    }

    layout_getters! {
        "Logical shape." pub fn shape(&self) -> &Shape { &self.shape }
        "Logical dimensions." pub fn dims(&self) -> &[usize] { self.shape.dims() }
        "Strides in elements, one per dimension." pub fn strides(&self) -> &[usize] { &self.strides }
        "Element offset of `[0, 0, ..]`." pub fn offset(&self) -> usize { self.offset }
        "Number of logical elements." pub fn numel(&self) -> usize { self.shape.numel() }
        "Rank." pub fn rank(&self) -> usize { self.shape.rank() }
    }

    /// True if elements are row-major without gaps (size-1 dims ignored).
    pub fn is_contiguous(&self) -> bool {
        let mut acc = 1;
        for (&d, &s) in self.shape.dims().iter().zip(&self.strides).rev() {
            if d != 1 {
                if s != acc {
                    return false;
                }
                acc *= d;
            }
        }
        true
    }

    /// `Some(start..end)` of the storage range if contiguous.
    pub fn contiguous_range(&self) -> Option<std::ops::Range<usize>> {
        self.is_contiguous().then(|| self.offset..self.offset + self.numel())
    }

    /// One past the largest touched storage index (0 if empty), or `None` on `usize` overflow.
    pub fn storage_extent(&self) -> Option<usize> {
        if self.shape.dims().contains(&0) {
            return Some(0);
        }
        let mut end = self.offset;
        for (&d, &s) in self.shape.dims().iter().zip(&self.strides) {
            end = end.checked_add((d - 1).checked_mul(s)?)?;
        }
        end.checked_add(1)
    }

    /// True if the layout fits a storage of `len` elements.
    pub fn fits(&self, len: usize) -> bool {
        self.storage_extent().is_some_and(|e| e <= len)
    }

    /// True if no two logical elements share a storage slot (sufficient check; broadcast views fail).
    pub fn is_non_overlapping(&self) -> bool {
        let mut dims: DimVec = (0..self.rank()).filter(|&i| self.shape[i] > 1).collect();
        dims.sort_unstable_by_key(|&i| self.strides[i]);
        let mut reach = 0usize;
        for &i in &dims {
            if self.strides[i] <= reach {
                return false;
            }
            let Some(r) = (self.shape[i] - 1).checked_mul(self.strides[i]).and_then(|v| v.checked_add(reach))
            else {
                return false;
            };
            reach = r;
        }
        true
    }

    /// True if some dimension of size > 1 has stride 0.
    pub fn has_broadcast(&self) -> bool {
        self.shape.dims().iter().zip(&self.strides).any(|(&d, &s)| d > 1 && s == 0)
    }

    pub(crate) fn transpose(&self, a: usize, b: usize) -> Layout {
        let mut l = self.clone();
        l.shape.dims_mut().swap(a, b);
        l.strides.swap(a, b);
        l
    }

    pub(crate) fn permute(&self, perm: &[usize]) -> Layout {
        Layout {
            shape: dims_from_fn(perm.len(), |i| self.shape[perm[i]]).into(),
            strides: dims_from_fn(perm.len(), |i| self.strides[perm[i]]),
            offset: self.offset,
        }
    }

    pub(crate) fn slice(&self, dim: usize, start: usize, len: usize, step: usize) -> Layout {
        let mut l = self.clone();
        if len > 0 {
            l.offset += start * self.strides[dim];
        }
        l.shape.dims_mut()[dim] = len;
        l.strides[dim] *= step;
        l
    }

    pub(crate) fn broadcast_to(&self, target: &Shape, op: &'static str) -> Result<Layout> {
        if !self.shape.broadcasts_to(target) {
            return Err(Error::ShapeMismatch { op, lhs: self.shape.clone(), rhs: target.clone() });
        }
        let off = target.rank() - self.rank();
        let strides = dims_from_fn(target.rank(), |i| match i.checked_sub(off) {
            Some(i) if self.shape[i] != 1 => self.strides[i],
            _ => 0,
        });
        Ok(Layout { shape: target.clone(), strides, offset: self.offset })
    }

    pub(crate) fn unsqueeze(&self, dim: usize) -> Layout {
        let mut l = self.clone();
        let s = if dim < self.rank() { self.strides[dim] * self.shape[dim] } else { 1 };
        l.shape.dims_mut().insert(dim, 1);
        l.strides.insert(dim, s);
        l
    }

    pub(crate) fn squeeze(&self, dim: usize) -> Layout {
        let mut l = self.clone();
        l.shape.dims_mut().remove(dim);
        l.strides.remove(dim);
        l
    }

    pub(crate) fn reshape(&self, shape: &Shape) -> Option<Layout> {
        if self.is_contiguous() || self.numel() == 0 {
            return Some(Layout {
                shape: shape.clone(),
                strides: shape.contiguous_strides(),
                offset: self.offset,
            });
        }
        let (old_d, old_s, new_d) = (self.shape.dims(), &self.strides, shape.dims());
        let mut new_s = DimVec::from_elem(0, new_d.len());
        let (mut view_d, mut chunk_base, mut t_num, mut v_num) =
            (new_d.len() as isize - 1, *old_s.last().unwrap_or(&1), 1usize, 1usize);
        for td in (0..old_d.len()).rev() {
            t_num *= old_d[td];
            if td == 0 || (old_d[td - 1] != 1 && old_s[td - 1] != t_num * chunk_base) {
                while view_d >= 0 && (v_num < t_num || new_d[view_d as usize] == 1) {
                    new_s[view_d as usize] = v_num * chunk_base;
                    v_num *= new_d[view_d as usize];
                    view_d -= 1;
                }
                if v_num != t_num {
                    return None;
                }
                if td > 0 {
                    (chunk_base, t_num, v_num) = (old_s[td - 1], 1, 1);
                }
            }
        }
        (view_d == -1).then(|| Layout { shape: shape.clone(), strides: new_s, offset: self.offset })
    }
}

/// Plan for walking `K` strided operands of the same shape row by row.
#[derive(Debug, Clone)]
pub(crate) struct RowPlan<const K: usize> {
    outer: DimVec,
    outer_strides: [DimVec; K],
    pub base: [usize; K],
    pub len: usize,
    pub inner: [usize; K],
    pub rows: usize,
}

impl<const K: usize> RowPlan<K> {
    pub fn new(shape: &[usize], strides: [&[usize]; K], base: [usize; K]) -> Self {
        let mut dims = DimVec::new();
        let mut st: [DimVec; K] = std::array::from_fn(|_| DimVec::new());
        for (i, &d) in shape.iter().enumerate() {
            if d == 1 {
                continue;
            }
            if let Some(&last) = dims.last()
                && (0..K).all(|k| st[k][st[k].len() - 1] == strides[k][i] * d)
            {
                *dims.last_mut().unwrap() = last * d;
                for k in 0..K {
                    *st[k].last_mut().unwrap() = strides[k][i];
                }
                continue;
            }
            dims.push(d);
            for k in 0..K {
                st[k].push(strides[k][i]);
            }
        }
        if shape.contains(&0) {
            return RowPlan {
                outer: DimVec::new(),
                outer_strides: std::array::from_fn(|_| DimVec::new()),
                base,
                len: 0,
                inner: [0; K],
                rows: 0,
            };
        }
        let (len, inner) = match dims.pop() {
            Some(d) => (d, std::array::from_fn(|k| st[k].pop().unwrap())),
            None => (1, [0; K]),
        };
        RowPlan { rows: dims.iter().product(), outer: dims, outer_strides: st, base, len, inner }
    }

    fn row_start(&self, row: usize) -> (DimVec, [usize; K]) {
        let nd = self.outer.len();
        let (mut idx, mut rem, mut offs) = (DimVec::from_elem(0, nd), row, self.base);
        for d in (0..nd).rev() {
            let i = rem % self.outer[d];
            rem /= self.outer[d];
            idx[d] = i;
            for (k, o) in offs.iter_mut().enumerate() {
                *o += i * self.outer_strides[k][d];
            }
        }
        (idx, offs)
    }

    pub(crate) fn start_offset(&self, row: usize) -> [usize; K] {
        self.row_start(row).1
    }

    #[inline]
    pub fn for_rows(&self, range: std::ops::Range<usize>, mut f: impl FnMut(usize, [usize; K])) {
        if range.is_empty() {
            return;
        }
        let nd = self.outer.len();
        if nd == 0 {
            f(range.start, self.base);
            return;
        }
        if nd == 1 {
            let step: [usize; K] = std::array::from_fn(|k| self.outer_strides[k][0]);
            for row in range {
                f(row, std::array::from_fn(|k| self.base[k] + row * step[k]));
            }
            return;
        }
        let (mut idx, mut offs) = self.row_start(range.start);
        for row in range {
            f(row, offs);
            let mut d = nd;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                for (k, o) in offs.iter_mut().enumerate() {
                    *o += self.outer_strides[k][d];
                }
                if idx[d] < self.outer[d] {
                    break;
                }
                for (k, o) in offs.iter_mut().enumerate() {
                    *o -= idx[d] * self.outer_strides[k][d];
                }
                idx[d] = 0;
            }
        }
    }
}

impl RowPlan<1> {
    pub(crate) fn transpose_plane(&self) -> Option<(usize, usize)> {
        let &cols = self.outer.last()?;
        let &s = self.outer_strides[0].last()?;
        (cols > 1 && s == 1 && self.len > 1 && self.inner[0] > 1).then_some((self.rows / cols, cols))
    }

    pub(crate) fn block_transpose_plane(&self) -> Option<(usize, usize, usize, usize)> {
        let nd = self.outer.len();
        if self.inner[0] != 1 || self.len <= 1 || nd < 2 {
            return None;
        }
        let (cols, rows) = (self.outer[nd - 2], self.outer[nd - 1]);
        let (s_col, s_row) = (self.outer_strides[0][nd - 2], self.outer_strides[0][nd - 1]);
        (cols > 1 && rows > 1 && s_col == self.len && s_row > 0).then_some((
            self.rows / (cols * rows),
            cols,
            rows,
            s_row,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_row_plan() {
        let l = Layout::contiguous([2, 3, 4]);
        let (t, n) = (l.transpose(1, 2), l.slice(1, 1, 2, 1));
        assert!(l.is_contiguous() && !t.is_contiguous() && t.strides() == [12, 1, 4]);
        assert_eq!((n.offset(), n.is_contiguous(), n.storage_extent()), (4, false, Some(24)));
        let huge = Layout::new(Shape::new(&[2]), smallvec::smallvec![usize::MAX], 1);
        assert!(huge.storage_extent().is_none() && !huge.fits(1));
        let half = 1usize << (usize::BITS / 2);
        assert!(!Layout::new(Shape::new(&[half, half]), smallvec::smallvec![1, half], 0).fits(1));
        let b = Layout::contiguous([3, 1]).broadcast_to(&Shape::new(&[2, 3, 5]), "b").unwrap();
        assert!(b.strides() == [0, 1, 0] && b.has_broadcast() && !b.is_non_overlapping());
        let deep = Layout::contiguous([2, 1, 3, 1, 4]).slice(2, 1, 2, 1).permute(&[4, 0, 1, 2, 3]);
        assert_eq!((deep.clone(), deep.dims()), (deep.clone(), &[4, 2, 1, 2, 1][..]));
        assert_eq!((deep.strides(), deep.offset()), (&[1, 12, 12, 4, 4][..], 4));
        let wide = deep.broadcast_to(&Shape::new(&[3, 4, 2, 5, 2, 1]), "b").unwrap();
        assert_eq!((wide.strides(), wide.offset()), (&[0, 1, 12, 0, 4, 0][..], 4));
        assert!(
            l.permute(&[2, 0, 1]).is_non_overlapping()
                && n.is_non_overlapping()
                && l.slice(2, 0, 2, 2).is_non_overlapping()
        );
        assert!(!Layout::new(Shape::new(&[256, 256]), smallvec::smallvec![1, 1], 0).is_non_overlapping());

        assert!(Layout::contiguous([4, 6]).transpose(0, 1).reshape(&Shape::new(&[24])).is_none());
        let l2 = Layout::contiguous([4, 6, 5]).slice(2, 0, 2, 1);
        assert_eq!(l2.reshape(&Shape::new(&[24, 2])).unwrap().strides(), &[5, 1]);
        assert_eq!(l2.reshape(&Shape::new(&[4, 3, 2, 2])).unwrap().strides(), &[30, 10, 5, 1]);
        assert!(l2.reshape(&Shape::new(&[48])).is_none());

        let plan = |x: &Layout| RowPlan::<1>::new(x.dims(), [x.strides()], [x.offset()]);
        let p0 = plan(&l);
        assert_eq!((p0.rows, p0.len, p0.inner[0]), (1, 24, 1));
        let p = plan(&l.transpose(0, 2));
        let (mut seen, mut all, mut mid) = (vec![], vec![], vec![]);
        p.for_rows(0..p.rows, |_, [o]| {
            all.push(o);
            seen.extend((0..p.len).map(|i| o + i * p.inner[0]));
        });
        p.for_rows(5..p.rows, |_, [o]| mid.push(o));
        let expect: Vec<usize> =
            (0..4).flat_map(|a| (0..3).flat_map(move |b| (0..2).map(move |c| a + b * 4 + c * 12))).collect();
        assert!(seen == expect && mid == all[5..]);

        let mut offs = vec![];
        RowPlan::<1>::new(&[12], [&[1]], [5]).for_rows(0..1, |r, [o]| offs.push((r, o)));
        assert_eq!(offs, [(0, 5)]);
        offs.clear();
        plan(&Layout::contiguous([4, 6]).slice(1, 2, 3, 1)).for_rows(1..4, |r, [o]| offs.push((r, o)));
        assert_eq!(offs, [(1, 8), (2, 14), (3, 20)]);
        assert_eq!(
            plan(&Layout::contiguous([2, 16, 8, 64]).permute(&[0, 2, 1, 3])).block_transpose_plane(),
            Some((2, 8, 16, 8 * 64))
        );
        assert_eq!(
            plan(&Layout::contiguous([2, 8, 16, 64]).permute(&[0, 2, 1, 3])).block_transpose_plane(),
            Some((2, 16, 8, 16 * 64))
        );
    }
}
