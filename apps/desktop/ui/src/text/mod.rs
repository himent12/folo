// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system.rs (font_name_with_fallbacks),
// crates/gpui/src/platform/windows/directx_renderer.rs,
// crates/gpui/src/platform/blade/blade_renderer.rs (get_gamma_ratios)
//! Text: the value types and `PlatformTextSystem` (`types.rs`), `TextSystem`, line layout, wrapping and
//! painting (the rest), and the DirectWrite and cosmic-text backends.

/// A small, fast, non-cryptographic hasher (the "Fx" hash rustc and GPUI use) for the text and frame caches.
pub(crate) mod fx_hash {
    use std::collections::HashMap;
    use std::hash::{BuildHasherDefault, Hasher};

    const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

    /// The Fx hasher: rotate, xor, multiply per word.
    #[derive(Default, Clone, Copy)]
    pub(crate) struct FxHasher(u64);

    impl FxHasher {
        /// Seeds an `FxHasher` directly from a previously finalized hash state.
        #[inline]
        pub(crate) const fn from_hash(hash: u64) -> Self {
            Self(hash)
        }

        #[inline]
        fn add(&mut self, word: u64) {
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(SEED);
        }
    }

    impl Hasher for FxHasher {
        #[inline]
        fn write(&mut self, mut bytes: &[u8]) {
            while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
                self.add(u64::from_le_bytes(*chunk));
                bytes = rest;
            }
            if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
                self.add(u32::from_le_bytes(*chunk) as u64);
                bytes = rest;
            }
            for &byte in bytes {
                self.add(byte as u64);
            }
        }
        #[inline]
        fn write_u8(&mut self, i: u8) {
            self.add(i as u64);
        }
        #[inline]
        fn write_u32(&mut self, i: u32) {
            self.add(i as u64);
        }
        #[inline]
        fn write_u64(&mut self, i: u64) {
            self.add(i);
        }
        #[inline]
        fn write_usize(&mut self, i: usize) {
            self.add(i as u64);
        }
        #[inline]
        fn finish(&self) -> u64 {
            self.0
        }
    }

    /// A `HashMap` with the Fx hasher.
    pub(crate) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
}

/// Generates a borrowed lookup-key trait (`PartialEq`/`Eq`/`Hash`/`Borrow`) so a `HashMap` can be
/// queried with a zero-allocation borrowed view `$ref_ty` without cloning `$owned`.
macro_rules! impl_borrowed_key {
    ($vis:vis trait $trait_name:ident, $method:ident, $owned:ty, $ref_ty:ty, borrow $borrow_for:ty => |$b:ident| $b_expr:expr) => {
        $vis trait $trait_name {
            fn $method(&self) -> $ref_ty;
        }
        impl PartialEq for dyn $trait_name + '_ {
            fn eq(&self, other: &Self) -> bool { self.$method() == other.$method() }
        }
        impl Eq for dyn $trait_name + '_ {}
        impl std::hash::Hash for dyn $trait_name + '_ {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) { self.$method().hash(state); }
        }
        impl $trait_name for $ref_ty {
            fn $method(&self) -> $ref_ty { *self }
        }
        impl PartialEq for $owned {
            fn eq(&self, other: &Self) -> bool { self.$method() == other.$method() }
        }
        impl std::hash::Hash for $owned {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) { self.$method().hash(state); }
        }
        impl<'a> std::borrow::Borrow<dyn $trait_name + 'a> for $borrow_for {
            fn borrow(&self) -> &(dyn $trait_name + 'a) {
                let $b = self;
                $b_expr
            }
        }
    };
}

/// Gamma ratios for brightening / darkening edges (GPUI's `get_gamma_ratios`, after Windows Terminal's
/// `dwrite.cpp`): the gamma rounded to a tenth in 1.0..=2.2, normalized.
pub(crate) fn gamma_ratios(gamma: f32) -> [f32; 4] {
    const TABLE: [[f32; 4]; 13] = [
        [0.0000 / 4.0, 0.0000 / 4.0, 0.0000 / 4.0, 0.0000 / 4.0], // 1.0
        [0.0166 / 4.0, -0.0807 / 4.0, 0.2227 / 4.0, -0.0751 / 4.0], // 1.1
        [0.0350 / 4.0, -0.1760 / 4.0, 0.4325 / 4.0, -0.1370 / 4.0], // 1.2
        [0.0543 / 4.0, -0.2821 / 4.0, 0.6302 / 4.0, -0.1876 / 4.0], // 1.3
        [0.0739 / 4.0, -0.3963 / 4.0, 0.8167 / 4.0, -0.2287 / 4.0], // 1.4
        [0.0933 / 4.0, -0.5161 / 4.0, 0.9926 / 4.0, -0.2616 / 4.0], // 1.5
        [0.1121 / 4.0, -0.6395 / 4.0, 1.1588 / 4.0, -0.2877 / 4.0], // 1.6
        [0.1300 / 4.0, -0.7649 / 4.0, 1.3159 / 4.0, -0.3080 / 4.0], // 1.7
        [0.1469 / 4.0, -0.8911 / 4.0, 1.4644 / 4.0, -0.3234 / 4.0], // 1.8
        [0.1627 / 4.0, -1.0170 / 4.0, 1.6051 / 4.0, -0.3347 / 4.0], // 1.9
        [0.1773 / 4.0, -1.1420 / 4.0, 1.7385 / 4.0, -0.3426 / 4.0], // 2.0
        [0.1908 / 4.0, -1.2652 / 4.0, 1.8650 / 4.0, -0.3476 / 4.0], // 2.1
        [0.2031 / 4.0, -1.3864 / 4.0, 1.9851 / 4.0, -0.3501 / 4.0], // 2.2
    ];
    const NORM13: f32 = ((0x10000 as f64) / (255.0 * 255.0) * 4.0) as f32;
    const NORM24: f32 = ((0x100 as f64) / (255.0) * 4.0) as f32;

    let r = TABLE[((gamma * 10.0).round() as usize).clamp(10, 22) - 10];
    [r[0] * NORM13, r[1] * NORM24, r[2] * NORM13, r[3] * NORM24]
}

/// GPUI's family aliases (`text_system::font_name_with_fallbacks`).
pub(crate) fn font_name_with_fallbacks<'a>(name: &'a str, system: &'a str) -> &'a str {
    match name {
        ".SystemUIFont" => system,
        ".ZedSans" | "Zed Plex Sans" => "IBM Plex Sans",
        ".ZedMono" | "Zed Plex Mono" => "Lilex",
        _ => name,
    }
}

#[cfg(any(test, feature = "test-support"))]
mod fixed;
mod line_layout;
mod line_wrapper;
mod paint;
mod system;
mod types;
mod window_text_system;

#[cfg(windows)]
pub mod dwrite;
#[cfg(any(not(windows), feature = "portable-text"))]
pub mod portable;

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-support"))]
pub use fixed::*;
pub use line_layout::*;
pub(crate) use line_wrapper::runs_after_truncation;
pub use line_wrapper::*;
pub use paint::*;
pub use system::*;
pub use types::*;
pub(crate) use window_text_system::TextCacheKey;
pub use window_text_system::*;
