//! Element types.

use half::f16;

use crate::storage::CpuStorage;

/// The element type of a tensor (`F32` compute, `F16` compact/GPU, `U8` images, `U32`/`I64` indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE float.
    F32,
    /// 16-bit IEEE half float (storage only on CPU).
    F16,
    /// Unsigned byte.
    U8,
    /// Unsigned 32-bit integer.
    U32,
    /// Signed 64-bit integer.
    I64,
}

impl DType {
    /// Size of one element in bytes.
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::F16 => 2,
            Self::U8 => 1,
            Self::I64 => 8,
        }
    }
    /// True for floating-point types.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16)
    }
    /// Lowercase name (`"f32"`, `"u8"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::U8 => "u8",
            Self::U32 => "u32",
            Self::I64 => "i64",
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Rust type that can be a tensor element: `f32`, `f16`, `u8`, `u32`, `i64`.
pub trait Element:
    sealed::Sealed + Copy + Default + Send + Sync + PartialOrd + std::fmt::Debug + bytemuck::Pod + 'static
{
    /// Matching [`DType`].
    const DTYPE: DType;
    /// Lossy conversion to `f64`.
    fn to_f64(self) -> f64;
    /// Lossy (saturating, truncating toward zero for integers) conversion from `f64`.
    fn from_f64(v: f64) -> Self;
    #[doc(hidden)]
    fn into_storage(v: Vec<Self>) -> CpuStorage;
    #[doc(hidden)]
    fn slice(s: &CpuStorage) -> Option<&[Self]>;
    #[doc(hidden)]
    fn slice_mut(s: &mut CpuStorage) -> Option<&mut [Self]>;
    #[doc(hidden)]
    fn from_storage(s: CpuStorage) -> Option<Vec<Self>>;
}

macro_rules! element {
    ($($t:ty => $v:ident, $to:expr, $from:expr;)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: DType = DType::$v;
            #[inline] fn to_f64(self) -> f64 { ($to)(self) }
            #[inline] fn from_f64(v: f64) -> Self { ($from)(v) }
            fn into_storage(v: Vec<Self>) -> CpuStorage { CpuStorage::$v(v) }
            fn slice(s: &CpuStorage) -> Option<&[Self]> { match s { CpuStorage::$v(v) => Some(v), _ => None } }
            fn slice_mut(s: &mut CpuStorage) -> Option<&mut [Self]> { match s { CpuStorage::$v(v) => Some(v), _ => None } }
            fn from_storage(s: CpuStorage) -> Option<Vec<Self>> { match s { CpuStorage::$v(v) => Some(v), _ => None } }
        }
    )*};
}

element! {
    f32 => F32, |x: f32| x as f64, |v: f64| v as f32;
    f16 => F16, |x: f16| x.to_f64(), f16::from_f64;
    u8 => U8, |x: u8| x as f64, |v: f64| v as u8;
    u32 => U32, |x: u32| x as f64, |v: f64| v as u32;
    i64 => I64, |x: i64| x as f64, |v: f64| v as i64;
}
