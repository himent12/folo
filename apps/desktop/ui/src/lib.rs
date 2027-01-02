//! folo-ui: FOLO Desktop's own UI framework (`ui/DESIGN.md`). GPUI's API for the subset the app uses,
//! rendered on the CPU in tiles, with Win32, winit and headless platforms.
//!
//! Everything public is re-exported flat from the crate root (and `prelude`), as GPUI does (`ui/README.md`).

/// Defines a struct whose fields default to [`Default::default()`] unless given `= expr`.
#[macro_export]
#[doc(hidden)]
macro_rules! struct_defaults {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $( $(#[$fmeta:meta])* $fvis:vis $field:ident : $fty:ty $(= $val:expr)? ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis struct $name {
            $( $(#[$fmeta])* $fvis $field: $fty, )*
        }
        impl Default for $name {
            fn default() -> Self {
                Self { $( $field: $crate::struct_defaults!(@val $($val)?), )* }
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident => $(#[$cmeta:meta])* $cvis:vis fn $ctor:ident ( $($params:tt)* ) {
            $( $(#[$fmeta:meta])* $fvis:vis $field:ident : $fty:ty $(= $val:expr)? ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis struct $name {
            $( $(#[$fmeta])* $fvis $field: $fty, )*
        }
        impl $name {
            $(#[$cmeta])*
            $cvis fn $ctor($($params)*) -> Self {
                Self { $( $field: $crate::struct_defaults!(@val $($val)?), )* }
            }
        }
    };
    (@val $e:expr) => { $e };
    (@val) => { ::core::default::Default::default() };
}

/// Defines a group of short single-expression functions or methods with their attributes and docs.
#[macro_export]
#[doc(hidden)]
macro_rules! impl_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis fn $name:ident [ $($gen:tt)* ] ($($p:tt)*) $(-> $r:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name < $($gen)* > ($($p)*) $(-> $r)? { $body }
        $crate::impl_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident $(< $($lt:lifetime $(,)?)* $($g:ident $(: $b1:ident $(+ $b2:ident)*)? $(,)?)* >)? ($($p:tt)*) $(-> $r:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name $(< $($lt,)* $($g $(: $b1 $(+ $b2)*)?,)* >)? ($($p)*) $(-> $r)? { $body }
        $crate::impl_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident $(< $($lt:lifetime $(,)?)* $($g:ident $(: $b1:ident $(+ $b2:ident)*)? $(,)?)* >)? ($($p:tt)*) $(-> $r:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis const fn $name $(< $($lt,)* $($g $(: $b1 $(+ $b2)*)?,)* >)? ($($p)*) $(-> $r)? { $body }
        $crate::impl_fns!($($rest)*);
    };
}

/// Defines one or more structs compactly while preserving all docs, attributes, and visibility.
#[macro_export]
#[doc(hidden)]
macro_rules! pub_structs {
    () => {};
    ($(#[$m:meta])* $vis:vis struct $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis struct $name { $($body)* }
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis struct $name:ident [ $($gen:tt)* ] { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis struct $name < $($gen)* > { $($body)* }
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis struct $name:ident ( $($body:tt)* ); $($rest:tt)*) => {
        $(#[$m])* $vis struct $name ( $($body)* );
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis struct $name:ident [ $($gen:tt)* ] ( $($body:tt)* ); $($rest:tt)*) => {
        $(#[$m])* $vis struct $name < $($gen)* > ( $($body)* );
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis struct $name:ident; $($rest:tt)*) => {
        $(#[$m])* $vis struct $name;
        $crate::pub_structs!($($rest)*);
    };
}

/// Defines one or more enums compactly while preserving all docs, attributes, and visibility.
#[macro_export]
#[doc(hidden)]
macro_rules! pub_enums {
    () => {};
    ($(#[$m:meta])* $vis:vis enum $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis enum $name { $($body)* }
        $crate::pub_enums!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis enum $name:ident [ $($gen:tt)* ] { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis enum $name < $($gen)* > { $($body)* }
        $crate::pub_enums!($($rest)*);
    };
}

mod action;
mod app;
mod assets;
mod color;
mod easing;
mod element;
mod elements;
mod executor;
mod geometry;
mod headless_app;
mod image;
mod input_events;
mod interactive;
mod keymap;
mod keystroke;
mod opacity;
mod path_builder;
mod path_cache;
mod platform;
pub mod prelude;
pub mod raster;
mod scene;
mod shared_string;
mod style;
mod styled;
mod svg;
pub mod text;
mod view;
mod window;

pub use action::*;
pub use app::*;
pub use assets::*;
pub use color::*;
pub use easing::*;
pub use element::*;
pub use elements::*;
pub use executor::*;
pub use geometry::*;
pub use headless_app::*;
pub use image::*;
pub use input_events::*;
pub use interactive::*;
pub use keymap::*;
pub use keystroke::*;
pub use opacity::OpacityGroup;
pub use path_builder::*;
pub use platform::*;
pub use scene::*;
pub use shared_string::*;
pub use style::*;
pub use styled::*;
pub use svg::*;
pub use text::*;
pub use view::*;
pub use window::*;

/// Generates a trait-object bridge (`Borrow<dyn $trait>`) for zero-clone `HashMap` lookups with a
/// borrowed key view.
macro_rules! impl_borrowed_key {
    (@eq_hash $method:ident; $($ty:ty),+) => {$(
        impl PartialEq for $ty { fn eq(&self, other: &Self) -> bool { self.$method() == other.$method() } }
        impl std::hash::Hash for $ty { fn hash<H: std::hash::Hasher>(&self, s: &mut H) { self.$method().hash(s); } }
    )+};
    ($vis:vis trait $trait:ident, $method:ident, $owned:ty, $ref_ty:ty, borrow $borrow_for:ty => |$b:ident| $b_expr:expr) => {
        $vis trait $trait {
            fn $method(&self) -> $ref_ty;
        }
        impl $trait for $ref_ty {
            fn $method(&self) -> $ref_ty { *self }
        }
        $crate::impl_borrowed_key!(@eq_hash $method; dyn $trait + '_, $owned);
        impl Eq for dyn $trait + '_ {}
        impl<'a> std::borrow::Borrow<dyn $trait + 'a> for $borrow_for {
            fn borrow(&self) -> &(dyn $trait + 'a) { let $b = self; $b_expr }
        }
    };
    ($trait:ident, $owned:ty => $borrowed:ident, |$s:ident| $to_ref:expr) => {
        $crate::impl_borrowed_key!(pub(crate) trait $trait, as_key_ref, $owned, $borrowed<'_>, borrow $owned => |this| this);
        impl $trait for $owned {
            fn as_key_ref(&self) -> $borrowed<'_> { let $s = self; $to_ref }
        }
    };
}
pub(crate) use impl_borrowed_key;
