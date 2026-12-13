// Adapted from GPUI (Apache-2.0): crates/refineable/src/refineable.rs, crates/refineable/derive_refineable
//! `Refineable`: partial updates (refinements) merged onto full values.

use crate::{Corners, Edges, Point, Size};
use std::fmt::Debug;

/// A type that partial updates (its `Refinement`) can be applied to.
pub trait Refineable: Clone {
    /// The partial form of this type: every field optional.
    type Refinement: Refineable<Refinement = Self::Refinement> + Default;

    /// Applies the `Some` fields of `refinement` to `self`.
    fn refine(&mut self, refinement: &Self::Refinement);

    /// `self` with `refinement` applied.
    fn refined(mut self, refinement: Self::Refinement) -> Self {
        self.refine(&refinement);
        self
    }
}

macro_rules! refine_field {
    (full_ty plain $ty:ty) => { $ty };
    (full_ty opt $ty:ty) => { Option<$ty> };
    (full_ty nested $ty:ty => $rty:ty) => { $ty };
    (ref_ty plain $ty:ty) => { Option<$ty> };
    (ref_ty opt $ty:ty) => { Option<$ty> };
    (ref_ty nested $ty:ty => $rty:ty) => { $rty };
    (default) => { Default::default() };
    (default $expr:expr) => { $expr };
    (full plain, $full:expr, $part:expr) => { if let Some(v) = &$part { $full = v.clone(); } };
    (full opt, $full:expr, $part:expr) => { if let Some(v) = &$part { $full = Some(v.clone()); } };
    (full nested, $full:expr, $part:expr) => { $crate::style::Refineable::refine(&mut $full, &$part) };
    (part nested, $full:expr, $part:expr) => { $crate::style::Refineable::refine(&mut $full, &$part) };
    (part $kind:ident, $full:expr, $part:expr) => { if let Some(v) = &$part { $full = Some(v.clone()); } };
}

macro_rules! refineable {
    (
        $(#[$attr:meta])*
        pub struct $name:ident / $(#[$rattr:meta])* $refinement:ident {
            $( $fdoc:literal $kind:ident $field:ident : $ty:ty $(=> $rty:ty)? $(= $def:expr)? ),* $(,)?
        }
    ) => {
        $(#[$attr])*
        pub struct $name {
            $( #[doc = $fdoc] pub $field: refine_field!(full_ty $kind $ty $(=> $rty)?), )*
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $( $field: refine_field!(default $($def)?), )* }
            }
        }

        #[doc = concat!("A refinement of [`", stringify!($name), "`]: each field `Some` where it overrides.")]
        $(#[$rattr])*
        pub struct $refinement {
            $( #[doc = $fdoc] pub $field: refine_field!(ref_ty $kind $ty $(=> $rty)?), )*
        }

        impl $crate::style::Refineable for $name {
            type Refinement = $refinement;
            fn refine(&mut self, refinement: &$refinement) {
                $( refine_field!(full $kind, self.$field, refinement.$field); )*
            }
        }

        impl $crate::style::Refineable for $refinement {
            type Refinement = $refinement;
            fn refine(&mut self, refinement: &$refinement) {
                $( refine_field!(part $kind, self.$field, refinement.$field); )*
            }
        }

        impl $refinement {
            /// Whether any field is set.
            pub fn is_some(&self) -> bool { false $( || self.$field.is_some() )* }
            /// Whether no field is set (applying it changes nothing).
            pub fn is_empty(&self) -> bool { !self.is_some() }
        }
    };
}

pub(crate) use {refine_field, refineable};

macro_rules! geometry_refinement {
    ($( $(#[$attr:meta])* $ty:ident => $refinement:ident { $($field:ident),+ } )*) => {$(
        $(#[$attr])*
        #[derive(Clone, Default, Debug, PartialEq)]
        pub struct $refinement<T: Clone + Debug + Default + PartialEq> {
            $( #[doc = concat!("The `", stringify!($field), "` override.")] pub $field: Option<T>, )+
        }

        impl<T: Clone + Debug + Default + PartialEq> $refinement<T> {
            /// Whether any component is set.
            pub fn is_some(&self) -> bool { false $( || self.$field.is_some() )+ }
            /// Whether no component is set.
            pub fn is_empty(&self) -> bool { !self.is_some() }
        }

        impl<T: Clone + Debug + Default + PartialEq> Refineable for $ty<T> {
            type Refinement = $refinement<T>;
            fn refine(&mut self, refinement: &$refinement<T>) {
                $( if let Some(v) = &refinement.$field { self.$field = v.clone(); } )+
            }
        }

        impl<T: Clone + Debug + Default + PartialEq> Refineable for $refinement<T> {
            type Refinement = $refinement<T>;
            fn refine(&mut self, refinement: &$refinement<T>) {
                $( if let Some(v) = &refinement.$field { self.$field = Some(v.clone()); } )+
            }
        }
    )*};
}

geometry_refinement! {
    /// A refinement of [`Point`].
    Point => PointRefinement { x, y }
    /// A refinement of [`Size`].
    Size => SizeRefinement { width, height }
    /// A refinement of [`Edges`].
    Edges => EdgesRefinement { top, right, bottom, left }
    /// A refinement of [`Corners`].
    Corners => CornersRefinement { top_left, top_right, bottom_right, bottom_left }
}
