//! Shapes, dimension arguments and broadcasting rules.

use smallvec::SmallVec;

use crate::{Error, Result};

/// Inline storage for dimension lists (up to rank 4 without heap allocation).
pub type DimVec = SmallVec<[usize; INLINE_RANK]>;

const INLINE_RANK: usize = 4;

/// `rank` entries computed by index, written straight into the inline buffer for the usual ranks.
///
/// Shapes and strides are copied for every view, result and graph edge. `SmallVec`'s own `clone` and `collect`
/// push one element at a time through the growth check.
#[inline]
pub(crate) fn dims_from_fn(rank: usize, mut f: impl FnMut(usize) -> usize) -> DimVec {
    if rank > INLINE_RANK {
        return (0..rank).map(f).collect();
    }
    let mut buf = [0; INLINE_RANK];
    for (i, d) in buf.iter_mut().enumerate().take(rank) {
        *d = f(i);
    }
    DimVec::from_buf_and_len(buf, rank)
}

/// Copy a dimension list ([`dims_from_fn`]).
#[inline]
pub(crate) fn copy_dims(d: &[usize]) -> DimVec {
    dims_from_fn(d.len(), |i| d[i])
}

/// Extent of each dimension of a tensor, outermost first (`[]` is a scalar).
#[derive(PartialEq, Eq, Hash, Default)]
pub struct Shape(DimVec);

impl Clone for Shape {
    #[inline]
    fn clone(&self) -> Self {
        Shape(copy_dims(&self.0))
    }
}

macro_rules! shape_fns {
    ($($($doc:literal)? $(#[$m:meta])* $vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $($(#[doc = $doc])? $(#[$m])* $vis fn $name ($($args)*) $(-> $ret)? { $($body)* })*
    };
}

impl Shape {
    shape_fns! {
        "Shape from a dimension slice." pub fn new(dims: &[usize]) -> Self { Shape(copy_dims(dims)) }
        "Rank-0 (scalar) shape." pub fn scalar() -> Self { Shape(DimVec::new()) }
        "Dimensions, outermost first." #[inline] pub fn dims(&self) -> &[usize] { &self.0 }
        "Number of dimensions." #[inline] pub fn rank(&self) -> usize { self.0.len() }
        "Total number of elements (1 for a scalar)." #[inline] pub fn numel(&self) -> usize { self.0.iter().product() }
        "Size of dimension `d` (negative counts from the end)." pub fn dim(&self, d: impl Dim) -> Result<usize> { Ok(self.0[d.to_index(self.rank(), "dim")?]) }
        "True if `self` can broadcast to `target`." pub fn broadcasts_to(&self, target: &Shape) -> bool { self.rank() <= target.rank() && self.0.iter().zip(&target.0[target.rank() - self.rank()..]).all(|(&a, &b)| a == b || a == 1) }
        pub(crate) fn dims_mut(&mut self) -> &mut DimVec { &mut self.0 }
        pub(crate) fn with_dim(&self, d: usize, size: usize) -> Shape { let mut v = self.clone(); v.0[d] = size; v }
    }

    /// Row-major (C-contiguous) strides in elements.
    pub fn contiguous_strides(&self) -> DimVec {
        let mut acc = 1;
        let mut strides = copy_dims(&self.0);
        for s in strides.iter_mut().rev() {
            acc *= std::mem::replace(s, acc);
        }
        strides
    }

    /// NumPy/PyTorch broadcast of two shapes: right-aligned, dims match or are 1.
    pub fn broadcast(&self, other: &Shape, op: &'static str) -> Result<Shape> {
        let r = self.rank().max(other.rank());
        let mut out = DimVec::from_elem(1, r);
        for (i, o) in out.iter_mut().enumerate() {
            let a = if i < r - self.rank() { 1 } else { self.0[i - (r - self.rank())] };
            let b = if i < r - other.rank() { 1 } else { other.0[i - (r - other.rank())] };
            *o = if a == b || b == 1 {
                a
            } else if a == 1 {
                b
            } else {
                return Err(Error::ShapeMismatch { op, lhs: self.clone(), rhs: other.clone() });
            };
        }
        Ok(Shape(out))
    }
}

impl std::fmt::Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0.as_slice())
    }
}
impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self, f)
    }
}
impl std::ops::Index<usize> for Shape {
    type Output = usize;
    fn index(&self, i: usize) -> &usize {
        &self.0[i]
    }
}

macro_rules! shape_from {
    ($($src:ty => |$d:ident| $body:expr;)*) => {
        $(impl From<$src> for Shape { fn from($d: $src) -> Self { $body } })*
        impl<const N: usize> From<[usize; N]> for Shape { fn from(d: [usize; N]) -> Self { Shape::new(&d) } }
        impl<const N: usize> From<&[usize; N]> for Shape { fn from(d: &[usize; N]) -> Self { Shape::new(d) } }
    };
}
shape_from! {
    &[usize] => |d| Shape::new(d);
    Vec<usize> => |d| Shape(DimVec::from_vec(d));
    DimVec => |d| Shape(d);
    &Shape => |s| s.clone();
    () => |_d| Shape::scalar();
    usize => |d| Shape::new(&[d]);
    (usize, usize) => |d| Shape::new(&[d.0, d.1]);
    (usize, usize, usize) => |d| Shape::new(&[d.0, d.1, d.2]);
    (usize, usize, usize, usize) => |d| Shape::new(&[d.0, d.1, d.2, d.3]);
}

/// Single dimension argument (`usize` or signed; negative counts from the end).
pub trait Dim: Copy {
    /// Resolve against a tensor of rank `rank`.
    fn to_index(self, rank: usize, op: &'static str) -> Result<usize>;
}

impl Dim for usize {
    fn to_index(self, rank: usize, op: &'static str) -> Result<usize> {
        if self >= rank {
            return Err(Error::DimOutOfRange { op, dim: self as isize, rank });
        }
        Ok(self)
    }
}
macro_rules! signed_dim_impl {
    ($($t:ty),*) => {$(impl Dim for $t {
        fn to_index(self, rank: usize, op: &'static str) -> Result<usize> {
            let (d, r) = (self as i64, rank as i64);
            let idx = if d < 0 { d + r } else { d };
            if idx < 0 || idx >= r { return Err(Error::DimOutOfRange { op, dim: d as isize, rank }); }
            Ok(idx as usize)
        }
    })*};
}
signed_dim_impl!(i32, i64, isize);

/// Set of dimension arguments for reductions: a [`Dim`], array, slice, `Vec`, or [`AllDims`].
pub trait Dims {
    /// Resolve against `rank`; returns sorted unique indices.
    fn to_indices(&self, rank: usize, op: &'static str) -> Result<DimVec>;
}

/// Every dimension, for reductions over the whole tensor: `t.sum(AllDims, false)`.
#[derive(Debug, Clone, Copy)]
pub struct AllDims;
impl Dims for AllDims {
    fn to_indices(&self, rank: usize, _op: &'static str) -> Result<DimVec> {
        Ok((0..rank).collect())
    }
}

/// Target shape for [`crate::Tensor::reshape`] (one entry may be `-1` to infer).
pub trait ShapeSpec {
    /// Resolve against an element count.
    fn resolve(&self, numel: usize, op: &'static str) -> Result<Shape>;
}

fn resolve_signed(spec: &[i64], numel: usize, op: &'static str) -> Result<Shape> {
    let (mut infer, mut known, mut dims) = (None, 1usize, DimVec::with_capacity(spec.len()));
    for (i, &d) in spec.iter().enumerate() {
        if d == -1 {
            if infer.replace(i).is_some() {
                return Err(Error::invalid_arg(op, format!("more than one -1 in {spec:?}")));
            }
            dims.push(1);
        } else if d < 0 {
            return Err(Error::invalid_arg(op, format!("negative dimension in {spec:?}")));
        } else {
            known *= d as usize;
            dims.push(d as usize);
        }
    }
    if let Some(i) = infer {
        if known == 0 || !numel.is_multiple_of(known) {
            return Err(Error::invalid_arg(op, format!("cannot infer -1 in {spec:?} for {numel} elements")));
        }
        dims[i] = numel / known;
    } else if known != numel {
        return Err(Error::invalid_arg(op, format!("shape {spec:?} does not hold {numel} elements")));
    }
    Ok(Shape(dims))
}

impl ShapeSpec for Shape {
    fn resolve(&self, numel: usize, op: &'static str) -> Result<Shape> {
        if self.numel() != numel {
            return Err(Error::invalid_shape(op, self, format!("does not hold {numel} elements")));
        }
        Ok(self.clone())
    }
}

macro_rules! impl_slice_containers {
    ($trait:ident::$m:ident($a:ident: $at:ty, $b:ident: $bt:ty) -> $ret:ty; $($t:ty),*) => {
        $(
            impl<const N: usize> $trait for [$t; N] { fn $m(&self, $a: $at, $b: $bt) -> $ret { self.as_slice().$m($a, $b) } }
            impl<const N: usize> $trait for &[$t; N] { fn $m(&self, $a: $at, $b: $bt) -> $ret { self.as_slice().$m($a, $b) } }
            impl $trait for Vec<$t> { fn $m(&self, $a: $at, $b: $bt) -> $ret { self.as_slice().$m($a, $b) } }
        )*
        impl $trait for DimVec { fn $m(&self, $a: $at, $b: $bt) -> $ret { self.as_slice().$m($a, $b) } }
        impl $trait for &DimVec { fn $m(&self, $a: $at, $b: $bt) -> $ret { self.as_slice().$m($a, $b) } }
    };
}

macro_rules! impl_dim_and_spec_elems {
    ($($t:ty),*) => {
        impl ShapeSpec for &Shape { fn resolve(&self, n: usize, op: &'static str) -> Result<Shape> { (*self).resolve(n, op) } }
        impl ShapeSpec for () { fn resolve(&self, n: usize, op: &'static str) -> Result<Shape> { Shape::scalar().resolve(n, op) } }
        $(
            impl Dims for $t {
                fn to_indices(&self, r: usize, op: &'static str) -> Result<DimVec> { Ok(smallvec::smallvec![self.to_index(r, op)?]) }
            }
            impl Dims for &[$t] {
                fn to_indices(&self, r: usize, op: &'static str) -> Result<DimVec> {
                    let mut v = self.iter().map(|d| d.to_index(r, op)).collect::<Result<DimVec>>()?;
                    v.sort_unstable();
                    let n = v.len();
                    v.dedup();
                    if v.len() != n { return Err(Error::invalid_arg(op, format!("repeated dimension in {v:?}"))); }
                    Ok(v)
                }
            }
            impl ShapeSpec for &[$t] {
                fn resolve(&self, n: usize, op: &'static str) -> Result<Shape> {
                    let v: SmallVec<[i64; 6]> = self.iter().map(|&d| d as i64).collect();
                    resolve_signed(&v, n, op)
                }
            }
        )*
    };
}
impl_dim_and_spec_elems!(usize, i32, i64, isize);
impl_slice_containers!(Dims::to_indices(r: usize, op: &'static str) -> Result<DimVec>; usize, i32, i64, isize);
impl_slice_containers!(ShapeSpec::resolve(n: usize, op: &'static str) -> Result<Shape>; usize, i32, i64, isize);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_strides_and_spec() {
        let a = Shape::new(&[8, 1, 6, 1]);
        assert_eq!(a.broadcast(&Shape::new(&[7, 1, 5]), "t").unwrap().dims(), &[8, 7, 6, 5]);
        assert!(Shape::new(&[3]).broadcast(&Shape::new(&[4]), "t").is_err());
        let msg = Shape::new(&[2, 3]).broadcast(&Shape::new(&[4, 3]), "add").unwrap_err().to_string();
        assert!(msg.contains("add") && msg.contains("[2, 3]") && msg.contains("[4, 3]"), "{msg}");
        assert!(
            Shape::new(&[1, 3]).broadcasts_to(&Shape::new(&[2, 2, 3]))
                && !Shape::new(&[2, 3]).broadcasts_to(&Shape::new(&[3, 3]))
        );
        let s = Shape::new(&[2, 3, 4]);
        assert_eq!(
            (s.numel(), s.contiguous_strides().as_slice(), Shape::scalar().numel()),
            (24, &[12, 4, 1][..], 1)
        );
        // Rank 6 is past the inline buffer.
        let deep = Shape::new(&[2, 3, 1, 4, 5, 6]);
        assert_eq!((deep.clone(), deep.rank()), (deep.clone(), 6));
        assert_eq!(deep.contiguous_strides().as_slice(), [360, 120, 120, 30, 6, 1]);
        assert_eq!(deep.with_dim(1, 7).dims(), [2, 7, 1, 4, 5, 6]);
        assert!(s.dim(-1).unwrap() == 4 && s.dim(3).is_err());
        assert_eq!([2, -1].resolve(12, "r").unwrap().dims(), &[2, 6]);
        assert!([5, -1].resolve(12, "r").is_err() && [-1, -1].resolve(12, "r").is_err());
        assert_eq!([3usize, 4].resolve(12, "r").unwrap().dims(), &[3, 4]);
        assert!(
            [1, 1].to_indices(2, "s").is_err() && [-1, 0].to_indices(3, "s").unwrap().as_slice() == [0, 2]
        );
    }
}
