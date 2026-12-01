//! `Div` and `Stateful<E>`: the flex box everything is built from. Owner tag: `"window"` (with `interactive/`).

use smallvec::SmallVec;

use super::{children_bounds_size, impl_interactive_element, impl_into_element};
use crate::{
    AnyElement, App, Bounds, Element, ElementId, GlobalElementId, Hitbox, InspectorElementId,
    InteractiveElement, Interactivity, LayoutId, ParentElement, Pixels, StatefulInteractiveElement,
    StyleRefinement, Styled, Window, interactive::skips_children,
};

/// A new `Div`.
pub fn div() -> Div {
    Div { interactivity: Interactivity::default(), children: SmallVec::new() }
}

/// The flex box element.
pub struct Div {
    pub(crate) interactivity: Interactivity,
    pub(crate) children: SmallVec<[AnyElement; 4]>,
}

/// What `Div::request_layout` keeps: the children's layout ids.
pub struct DivFrameState {
    pub(crate) child_layout_ids: SmallVec<[LayoutId; 4]>,
}

/// What `Div::prepaint` keeps for paint.
pub struct DivPrepaintState {
    pub(crate) hitbox: Option<Hitbox>,
}

impl_interactive_element!(Div);

impl ParentElement for Div {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.children.extend(elements)
    }
}

impl Element for Div {
    type RequestLayoutState = DivFrameState;
    type PrepaintState = DivPrepaintState;

    fn id(&self) -> Option<ElementId> {
        self.interactivity.element_id.clone()
    }
    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut child_layout_ids = SmallVec::new();
        let children = &mut self.children;
        let layout_id = self.interactivity.request_layout_ref(
            global_id,
            inspector_id,
            window,
            cx,
            |style, window, cx| {
                window.with_text_style_ref(style.text_style(), |window| {
                    child_layout_ids.extend(children.iter_mut().map(|c| c.request_layout(window, cx)));
                });
                window.request_layout_ref(style, child_layout_ids.iter().copied())
            },
        );
        (layout_id, DivFrameState { child_layout_ids })
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let needs_content_size =
            self.interactivity.scroll_offset.is_some() || self.interactivity.tracked_scroll_handle.is_some();
        let content_size = if !needs_content_size {
            bounds.size
        } else {
            let mut handle_state =
                self.interactivity.tracked_scroll_handle.as_ref().map(|h| h.0.borrow_mut());
            children_bounds_size(
                &request_layout.child_layout_ids,
                window,
                handle_state.as_deref_mut().map(|s| &mut s.child_bounds),
            )
        };

        let children = &mut self.children;
        let hitbox = self.interactivity.prepaint(
            global_id,
            inspector_id,
            bounds,
            content_size,
            window,
            cx,
            |style, scroll_offset, hitbox, window, cx| {
                if !skips_children(style) {
                    window.with_element_offset(scroll_offset, |window| {
                        for child in children.iter_mut() {
                            child.prepaint(window, cx);
                        }
                    });
                }
                hitbox
            },
        );
        DivPrepaintState { hitbox }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let children = &mut self.children;
        self.interactivity.paint(
            global_id,
            inspector_id,
            bounds,
            prepaint.hitbox.as_ref(),
            window,
            cx,
            |style, window, cx| {
                if !skips_children(style) {
                    for child in children.iter_mut() {
                        child.paint(window, cx);
                    }
                }
            },
        );
    }
}

impl_into_element!(Div);

/// An element with an id (`div().id("x")`): enables the stateful listeners.
pub struct Stateful<E> {
    pub(crate) element: E,
}

impl<E: InteractiveElement> InteractiveElement for Stateful<E> {
    fn interactivity(&mut self) -> &mut Interactivity {
        self.element.interactivity()
    }
}
impl<E: InteractiveElement> StatefulInteractiveElement for Stateful<E> {}
impl<E: Styled> Styled for Stateful<E> {
    fn style(&mut self) -> &mut StyleRefinement {
        self.element.style()
    }
}
impl<E: ParentElement> ParentElement for Stateful<E> {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.element.extend(elements)
    }
}

impl<E: Element> Element for Stateful<E> {
    type RequestLayoutState = E::RequestLayoutState;
    type PrepaintState = E::PrepaintState;

    fn id(&self) -> Option<ElementId> {
        self.element.id()
    }
    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        self.element.request_layout(id, inspector_id, window, cx)
    }

    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        self.element.prepaint(id, inspector_id, bounds, request_layout, window, cx)
    }

    fn paint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.element.paint(id, inspector_id, bounds, request_layout, prepaint, window, cx)
    }
}

impl_into_element!([E: Element] Stateful<E>);
