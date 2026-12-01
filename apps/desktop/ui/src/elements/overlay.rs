// Adapted from GPUI (Apache-2.0): crates/gpui/src/elements/anchored.rs (the fit and snap rules)
//! Overlay elements: `anchored()` (corner-anchored positioning with window snapping / corner flip) and
//! `deferred(child)` (lays out in place, paints after the tree ordered by priority). Owner tag: `"elements"`.

use std::panic;

use smallvec::SmallVec;

use super::{children_bounds_size, impl_into_element};
use crate::{
    AnyElement, App, Axis, Bounds, Corner, Display, Edges, Element, ElementId, GlobalElementId,
    InspectorElementId, IntoElement, LayoutId, ParentElement, Pixels, Point, Position, Size, Style, Window,
    point,
};

/// A new anchored element.
pub fn anchored() -> Anchored {
    Anchored {
        children: SmallVec::new(),
        anchor_corner: Corner::TopLeft,
        fit_mode: AnchoredFitMode::SwitchAnchor,
        anchor_position: None,
        offset: None,
    }
}

/// How an anchored element stays on screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnchoredFitMode {
    /// Move to the window's edge (with a margin).
    SnapToWindowWithMargin(Edges<Pixels>),
    /// Flip the anchor corner when it would overflow.
    SwitchAnchor,
}

/// The anchored element.
pub struct Anchored {
    pub(crate) children: SmallVec<[AnyElement; 2]>,
    pub(crate) anchor_corner: Corner,
    pub(crate) fit_mode: AnchoredFitMode,
    pub(crate) anchor_position: Option<Point<Pixels>>,
    pub(crate) offset: Option<Point<Pixels>>,
}

impl Anchored {
    /// Which corner sits at the position.
    pub fn anchor(mut self, anchor: Corner) -> Self {
        self.anchor_corner = anchor;
        self
    }
    /// Where to put it (window px).
    pub fn position(mut self, anchor: Point<Pixels>) -> Self {
        self.anchor_position = Some(anchor);
        self
    }
    /// An offset added to the position.
    pub fn offset(mut self, offset: Point<Pixels>) -> Self {
        self.offset = Some(offset);
        self
    }
    /// Keeps it inside the window, `edges` from its sides.
    pub fn snap_to_window_with_margin(mut self, edges: impl Into<Edges<Pixels>>) -> Self {
        self.fit_mode = AnchoredFitMode::SnapToWindowWithMargin(edges.into());
        self
    }
}

impl ParentElement for Anchored {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.children.extend(elements)
    }
}

/// What `Anchored::request_layout` keeps: the children's layout ids.
pub struct AnchoredState {
    pub(crate) child_layout_ids: SmallVec<[LayoutId; 4]>,
}

impl Element for Anchored {
    type RequestLayoutState = AnchoredState;
    type PrepaintState = ();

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
        cx: &mut App,
    ) -> (LayoutId, AnchoredState) {
        let child_layout_ids: SmallVec<[LayoutId; 4]> =
            self.children.iter_mut().map(|child| child.request_layout(window, cx)).collect();
        let style = Style { position: Position::Absolute, display: Display::Flex, ..Style::default() };
        let layout_id = window.request_layout(style, child_layout_ids.iter().copied(), cx);
        (layout_id, AnchoredState { child_layout_ids })
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut AnchoredState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if state.child_layout_ids.is_empty() {
            return;
        }
        let size = children_bounds_size(&state.child_layout_ids, window, None);
        let limits = Bounds { origin: Point::default(), size: window.viewport_size() };
        let desired = fit(
            self.anchor_position.unwrap_or(bounds.origin),
            self.offset.unwrap_or_default(),
            self.anchor_corner,
            self.fit_mode,
            size,
            limits,
        );
        let offset = desired.origin - bounds.origin;
        window.with_element_offset(point(offset.x.round(), offset.y.round()), |window| {
            for child in &mut self.children {
                child.prepaint(window, cx);
            }
        });
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut AnchoredState,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        for child in &mut self.children {
            child.paint(window, cx);
        }
    }
}

impl_into_element!(Anchored);

/// Where an anchored box of `size` lands (window px): corner flip (`SwitchAnchor`) or snapping to `limits`.
pub(crate) fn fit(
    anchor_position: Point<Pixels>,
    offset: Point<Pixels>,
    anchor_corner: Corner,
    fit_mode: AnchoredFitMode,
    size: Size<Pixels>,
    limits: Bounds<Pixels>,
) -> Bounds<Pixels> {
    let mut desired = Bounds::from_corner_and_size(anchor_corner, anchor_position + offset, size);
    if fit_mode == AnchoredFitMode::SwitchAnchor {
        let (mut corner, mut off) = (anchor_corner, offset);
        if desired.left() < limits.left() || desired.right() > limits.right() {
            let flipped = corner.other_side_corner_along(Axis::Horizontal);
            let foff = point(-off.x, off.y);
            let switched = Bounds::from_corner_and_size(flipped, anchor_position + foff, size);
            if switched.left() >= limits.left() && switched.right() <= limits.right() {
                (corner, off, desired) = (flipped, foff, switched);
            }
        }
        if desired.top() < limits.top() || desired.bottom() > limits.bottom() {
            let flipped = corner.other_side_corner_along(Axis::Vertical);
            let foff = point(off.x, -off.y);
            let switched = Bounds::from_corner_and_size(flipped, anchor_position + foff, size);
            if switched.top() >= limits.top() && switched.bottom() <= limits.bottom() {
                desired = switched;
            }
        }
    }
    let edges = match fit_mode {
        AnchoredFitMode::SnapToWindowWithMargin(edges) => edges,
        AnchoredFitMode::SwitchAnchor => Edges::default(),
    };
    if desired.right() > limits.right() - edges.right {
        desired.origin.x -= desired.right() - (limits.right() - edges.right);
    }
    if desired.left() < limits.left() + edges.left {
        desired.origin.x = limits.origin.x + edges.left;
    }
    if desired.bottom() > limits.bottom() - edges.bottom {
        desired.origin.y -= desired.bottom() - (limits.bottom() - edges.bottom);
    }
    if desired.top() < limits.top() + edges.top {
        desired.origin.y = limits.origin.y + edges.top;
    }
    desired
}

/// Defers `child`'s paint.
pub fn deferred(child: impl IntoElement) -> Deferred {
    Deferred { child: Some(child.into_any_element()), priority: 0 }
}

/// The deferred element.
pub struct Deferred {
    pub(crate) child: Option<AnyElement>,
    pub(crate) priority: usize,
}

impl Deferred {
    /// Sets the priority (higher paints on top).
    pub fn with_priority(mut self, priority: usize) -> Self {
        self.priority = priority;
        self
    }
}

impl Element for Deferred {
    type RequestLayoutState = ();
    type PrepaintState = ();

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
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.as_mut().expect("deferred lays out once").request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        _: &mut App,
    ) {
        let child = self.child.take().expect("deferred prepaints once");
        let offset = window.element_offset();
        window.defer_draw(child, offset, self.priority);
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut (),
        _: &mut (),
        _: &mut Window,
        _: &mut App,
    ) {
    }
}

impl_into_element!(Deferred);
