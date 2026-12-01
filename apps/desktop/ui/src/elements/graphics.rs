//! Painted leaf elements: `canvas(prepaint, paint)` (custom painting) and `svg()` (single-colour
//! cached SVG icon tinted with the text colour). Owner tag: `"elements"`.

use std::panic;

use super::{impl_interactive_element, impl_into_element, paint_style};
use crate::{
    App, Bounds, Element, ElementId, GlobalElementId, Hitbox, InspectorElementId, Interactivity, LayoutId,
    Pixels, Refineable, SharedString, Style, StyleRefinement, Styled, Window,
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

impl<T: 'static> Element for Canvas<T> {
    type RequestLayoutState = Style;
    type PrepaintState = Option<T>;

    fn id(&self) -> Option<ElementId> {
        None
    }
    fn source_location(&self) -> Option<&'static panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        _: &mut App,
    ) -> (LayoutId, Style) {
        let mut style = Style::default();
        style.refine(&self.style);
        (window.request_layout_ref(&style, None), style)
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Style,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<T> {
        Some((self.prepaint.take().expect("canvas prepaints once"))(bounds, window, cx))
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        style: &mut Style,
        prepaint: &mut Option<T>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let prepaint = prepaint.take().expect("canvas paints once");
        let paint = self.paint.take().expect("canvas paints once");
        paint_style(style, bounds, window, cx, |window, cx| paint(bounds, prepaint, window, cx));
    }
}

impl_into_element!([T: 'static] Canvas<T>);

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

impl Element for Svg {
    type RequestLayoutState = ();
    type PrepaintState = Option<Hitbox>;

    fn id(&self) -> Option<ElementId> {
        self.interactivity.element_id.clone()
    }
    fn source_location(&self) -> Option<&'static panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let id = self.interactivity.request_layout_ref(global_id, inspector_id, window, cx, |style, w, _| {
            w.request_layout_ref(style, None)
        });
        (id, ())
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Hitbox> {
        self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            bounds.size,
            window,
            cx,
            |_, _, h, _, _| h,
        )
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        hitbox: &mut Option<Hitbox>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let path = self.path.as_ref();
        self.interactivity.paint(
            global_id,
            inspector_id,
            bounds,
            hitbox.as_ref(),
            window,
            cx,
            |style, w, cx| {
                if let Some((path, color)) = path.zip(style.text.color)
                    && let Err(error) = w.paint_svg_ref(bounds, path, color, cx)
                {
                    eprintln!("folo-ui: svg {path}: {error:#}");
                }
            },
        );
    }
}

impl_into_element!(Svg);
