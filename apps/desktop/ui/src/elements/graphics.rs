//! Painted leaf elements: `canvas(prepaint, paint)` (custom painting) and `svg()` (single-colour
//! cached SVG icon tinted with the text colour). Owner tag: `"elements"`.

use super::{impl_interactive_element, paint_style};
use crate::{
    App, Bounds, Hitbox, Interactivity, Pixels, Refineable, SharedString, Style, StyleRefinement, Styled,
    Window, element::impl_simple_element,
};

/// A canvas: `prepaint` runs with the laid-out bounds and returns a value `paint` gets.
pub fn canvas<T>(
    prepaint: impl 'static + FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T,
    paint: impl 'static + FnOnce(Bounds<Pixels>, T, &mut Window, &mut App),
) -> Canvas<T> {
    Canvas {
        prepaint: Some(Box::new(prepaint)),
        paint: Some(Box::new(paint)),
        style: StyleRefinement::default(),
    }
}

pub(crate) type PrepaintFn<T> = Box<dyn FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T>;
pub(crate) type PaintFn<T> = Box<dyn FnOnce(Bounds<Pixels>, T, &mut Window, &mut App)>;

/// The canvas element.
pub struct Canvas<T> {
    pub(crate) prepaint: Option<PrepaintFn<T>>,
    pub(crate) paint: Option<PaintFn<T>>,
    pub(crate) style: StyleRefinement,
}

impl<T> Styled for Canvas<T> {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

impl_simple_element!(
    for (T: 'static) Canvas<T>,
    state = (Style, Option<T>),
    request_layout(this, _, window, _) => {
        let mut style = Style::default();
        style.refine(&this.style);
        (window.request_layout_ref(&style, None), style)
    },
    prepaint(this, _, bounds, _, window, cx) => Some((this.prepaint.take().expect("canvas prepaints once"))(bounds, window, cx)),
    paint(this, _, bounds, style, prepaint, window, cx) => {
        let (prepaint, paint) = (prepaint.take().expect("canvas paints once"), this.paint.take().expect("canvas paints once"));
        paint_style(style, bounds, window, cx, |window, cx| paint(bounds, prepaint, window, cx));
    }
);

/// A new SVG element (give it `.path(..)` and a size).
pub fn svg() -> Svg {
    Svg { interactivity: Interactivity::default(), path: None }
}

/// An SVG icon.
pub struct Svg {
    pub(crate) interactivity: Interactivity,
    pub(crate) path: Option<SharedString>,
}

impl Svg {
    /// Sets the asset path (`"icons/logo-mark.svg"`).
    pub fn path(mut self, path: impl Into<SharedString>) -> Self {
        self.path = Some(path.into());
        self
    }
}

impl_interactive_element!(Svg);

impl_simple_element!(
    for () Svg,
    state = ((), Option<Hitbox>),
    id(this) => this.interactivity.element_id.clone(),
    request_layout(this, gid, window, cx) => (
        this.interactivity.request_layout_ref(gid, None, window, cx, |style, w, _| w.request_layout_ref(style, None)),
        (),
    ),
    prepaint(this, gid, bounds, _, window, cx) => this.interactivity.prepaint(gid, None, bounds, bounds.size, window, cx, |_, _, h, _, _| h),
    paint(this, gid, bounds, _, hitbox, window, cx) => {
        let path = this.path.as_ref();
        this.interactivity.paint(gid, None, bounds, hitbox.as_ref(), window, cx, |style, w, cx| {
            if let Some((path, color)) = path.zip(style.text.color)
                && let Err(error) = w.paint_svg_ref(bounds, path, color, cx)
            {
                eprintln!("folo-ui: svg {path}: {error:#}");
            }
        });
    }
);
