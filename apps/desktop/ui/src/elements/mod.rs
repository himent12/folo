//! The built-in elements. Owner tag: `"elements"`, except `div.rs` (`"window"`, with `interactive/`).
//!
//! Files: `div.rs` (`Div`, `Stateful`), `text.rs` (strings as elements, `StyledText`),
//! `graphics.rs` (`Svg`, `Canvas`), `uniform_list.rs` (+ `UniformListScrollHandle`, `ScrollStrategy`),
//! `overlay.rs` (`Anchored`, `Deferred`), `animation.rs` (`Animation`, `AnimationExt`),
//! `input_handler.rs` (`InputHandler`, `EntityInputHandler`, `ElementInputHandler`).

mod animation;
mod div;
mod graphics;
mod input_handler;
mod overlay;
#[cfg(test)]
mod tests;
mod text;
mod uniform_list;

pub use animation::*;
pub use div::*;
pub use graphics::*;
pub use input_handler::*;
pub use overlay::*;
pub use text::*;
pub use uniform_list::*;

use crate::{App, Bounds, LayoutId, Pixels, Size, Style, Window, point};

/// Implements identity `IntoElement` (`type Element = Self`) for concrete or generic elements.
macro_rules! impl_into_element {
    ([$($gen:tt)+] $ty:ty) => {
        impl<$($gen)+> crate::IntoElement for $ty {
            type Element = Self;
            fn into_element(self) -> Self::Element { self }
        }
    };
    ($ty:ty) => {
        impl crate::IntoElement for $ty {
            type Element = Self;
            fn into_element(self) -> Self::Element { self }
        }
    };
}
pub(crate) use impl_into_element;

/// Implements `Styled` and `InteractiveElement` for any element whose `interactivity` field holds its `Interactivity`.
macro_rules! impl_interactive_element {
    ($ty:ty) => {
        impl crate::Styled for $ty {
            fn style(&mut self) -> &mut crate::StyleRefinement {
                self.interactivity.invalidate_cached_style();
                &mut self.interactivity.base_style
            }
        }
        impl crate::InteractiveElement for $ty {
            fn interactivity(&mut self) -> &mut crate::Interactivity {
                self.interactivity.invalidate_cached_style();
                &mut self.interactivity
            }
        }
    };
}
pub(crate) use impl_interactive_element;

/// GPUI's `Style::paint`: the shadows and background, then `children`, then the border on top.
pub(crate) fn paint_style(
    style: &Style,
    bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
    children: impl FnOnce(&mut Window, &mut App),
) {
    let paint = window.style_paint();
    style.paint_before_children(bounds, &paint, &mut window.next_frame.scene);
    children(window, cx);
    style.paint_after_children(bounds, &paint, &mut window.next_frame.scene);
}

/// Union bounding-box size of `child_layout_ids`, optionally recording each child's bounds into `out`.
pub(crate) fn children_bounds_size(
    child_layout_ids: &[LayoutId],
    window: &mut Window,
    mut out: Option<&mut Vec<Bounds<Pixels>>>,
) -> Size<Pixels> {
    if let Some(vec) = out.as_deref_mut() {
        vec.clear();
    }
    if child_layout_ids.is_empty() {
        return Size::default();
    }
    let mut min = point(Pixels::MAX, Pixels::MAX);
    let mut max = point(Pixels::MIN, Pixels::MIN);
    for &id in child_layout_ids {
        let b = window.layout_bounds(id);
        min = min.min(&b.origin);
        max = max.max(&b.bottom_right());
        if let Some(vec) = out.as_deref_mut() {
            vec.push(b);
        }
    }
    (max - min).into()
}
