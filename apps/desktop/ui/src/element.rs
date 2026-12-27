// Adapted from GPUI (Apache-2.0): crates/gpui/src/element.rs (the `Element` trait), crates/gpui/src/util.rs (`FluentBuilder`)
//! The element protocol: `Element`, `IntoElement`, `AnyElement`, `Render`, `RenderOnce`, `ParentElement`,
//! element ids and layout ids. Owner tag: `"elements"`.

use std::{any::Any, fmt, hash::Hash, mem, panic, sync::Arc};

use smallvec::SmallVec;

use crate::{
    App, AvailableSpace, Bounds, Context, Entity, EntityId, FluentBuilder, FocusHandle, FocusId, Pixels,
    Point, SharedString, Size, Window,
};

/// An element: GPUI 0.2.2's trait, unchanged (the app implements it by hand in `src/input.rs`).
pub trait Element: 'static + IntoElement {
    /// State kept from `request_layout` to `prepaint` and `paint`.
    type RequestLayoutState: 'static;
    /// State kept from `prepaint` to `paint`.
    type PrepaintState: 'static;

    /// The id that keys this element's state across frames, if it has one.
    fn id(&self) -> Option<ElementId>;
    /// Where the element was built (inspector only; we return `None` everywhere).
    fn source_location(&self) -> Option<&'static panic::Location<'static>>;

    /// Asks the window for a layout node and returns its id.
    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState);

    /// Runs once the layout is known: hitboxes, child prepaint, anything paint needs.
    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState;

    /// Paints into the window's next frame (scene, listeners, cursor styles).
    fn paint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    );

    /// Type-erases the element.
    fn into_any(self) -> AnyElement {
        AnyElement::new(self)
    }
}

/// Something that can become an element (every builder the app returns from `render`).
pub trait IntoElement: Sized {
    /// The element it becomes.
    type Element: Element;
    /// Converts to the element.
    fn into_element(self) -> Self::Element;
    /// Converts to a type-erased element.
    fn into_any_element(self) -> AnyElement {
        self.into_element().into_any()
    }
}

/// A view's state renders its element tree each frame.
pub trait Render: 'static + Sized {
    /// Builds this frame's tree.
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement;
}

/// A component consumed by rendering (`#[derive(IntoElement)]` in GPUI; here implemented by hand).
pub trait RenderOnce: 'static {
    /// Builds the element tree, consuming the component.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

macro_rules! impl_simple_element {
    (
        for ($($gen:tt)*) $ty:ty,
        state = ($rs:ty, $ps:ty),
        $(id($s0:ident) => $id_body:expr,)?
        request_layout($s1:ident, $g1:pat_param, $w1:pat_param, $c1:pat_param) => $req:expr,
        prepaint($s2:ident, $g2:pat_param, $b2:pat_param, $r2:pat_param, $w2:pat_param, $c2:pat_param) => $pre:expr,
        paint($s3:ident, $g3:pat_param, $b3:pat_param, $r3:pat_param, $p3:pat_param, $w3:pat_param, $c3:pat_param) => $pnt:expr
        $(, into_any_element($sa:ident) => $any:expr)?
    ) => {
        impl<$($gen)*> $crate::Element for $ty {
            type RequestLayoutState = $rs;
            type PrepaintState = $ps;
            fn id(&self) -> Option<$crate::ElementId> {
                $(let $s0 = self; return $id_body;)?
                #[allow(unreachable_code)]
                None
            }
            fn source_location(&self) -> Option<&'static std::panic::Location<'static>> { None }
            fn request_layout(&mut self, $g1: Option<&$crate::GlobalElementId>, _: Option<&$crate::InspectorElementId>, $w1: &mut $crate::Window, $c1: &mut $crate::App) -> ($crate::LayoutId, $rs) { let $s1 = self; $req }
            fn prepaint(&mut self, $g2: Option<&$crate::GlobalElementId>, _: Option<&$crate::InspectorElementId>, $b2: $crate::Bounds<$crate::Pixels>, $r2: &mut $rs, $w2: &mut $crate::Window, $c2: &mut $crate::App) -> $ps { let $s2 = self; $pre }
            fn paint(&mut self, $g3: Option<&$crate::GlobalElementId>, _: Option<&$crate::InspectorElementId>, $b3: $crate::Bounds<$crate::Pixels>, $r3: &mut $rs, $p3: &mut $ps, $w3: &mut $crate::Window, $c3: &mut $crate::App) { let $s3 = self; $pnt }
            $(fn into_any(self) -> $crate::AnyElement { let $sa = self; $any })?
        }
        impl<$($gen)*> $crate::IntoElement for $ty {
            type Element = Self;
            fn into_element(self) -> Self { self }
            $(fn into_any_element(self) -> $crate::AnyElement { let $sa = self; $any })?
        }
    };
}
pub(crate) use impl_simple_element;

/// Glue that makes a `RenderOnce` an element.
pub struct Component<C: RenderOnce> {
    component: Option<C>,
}

impl<C: RenderOnce> Component<C> {
    /// Wraps a component.
    pub fn new(component: C) -> Self {
        Self { component: Some(component) }
    }
}

impl_simple_element!(
    for (C: RenderOnce) Component<C>,
    state = (AnyElement, ()),
    request_layout(this, _, window, cx) => {
        let mut el = this.component.take().expect("a component renders once").render(window, cx).into_any_element();
        (el.request_layout(window, cx), el)
    },
    prepaint(_this, _, _, el, window, cx) => { el.prepaint(window, cx); },
    paint(_this, _, _, el, _, window, cx) => { el.paint(window, cx); }
);

/// An element with children (`child`, `children`).
pub trait ParentElement {
    /// Appends children.
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>);

    /// Adds one child.
    fn child(mut self, child: impl IntoElement) -> Self
    where
        Self: Sized,
    {
        self.extend(std::iter::once(child.into_any_element()));
        self
    }

    /// Adds several children.
    fn children(mut self, children: impl IntoIterator<Item = impl IntoElement>) -> Self
    where
        Self: Sized,
    {
        self.extend(children.into_iter().map(IntoElement::into_any_element));
        self
    }
}

pub(crate) trait ElementObject {
    fn inner_element(&mut self) -> &mut dyn Any;
    fn request_layout(&mut self, window: &mut Window, cx: &mut App) -> LayoutId;
    fn prepaint(&mut self, window: &mut Window, cx: &mut App);
    fn paint(&mut self, window: &mut Window, cx: &mut App);
    fn layout_as_root(
        &mut self,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels>;
}

pub(crate) enum ElementDrawPhase<RequestLayoutState, PrepaintState> {
    Start,
    LaidOut {
        layout_id: LayoutId,
        global_id: Option<GlobalElementId>,
        available_space: Option<Size<AvailableSpace>>,
        request_layout: RequestLayoutState,
    },
    Prepaint {
        global_id: Option<GlobalElementId>,
        bounds: Bounds<Pixels>,
        request_layout: RequestLayoutState,
        prepaint: PrepaintState,
    },
    Painted,
}

pub(crate) struct Drawable<E: Element> {
    pub(crate) element: E,
    pub(crate) phase: ElementDrawPhase<E::RequestLayoutState, E::PrepaintState>,
}

fn with_pushed_id<R>(
    window: &mut Window,
    global_id: Option<&GlobalElementId>,
    f: impl FnOnce(&mut Window) -> R,
) -> R {
    let pushed = if let Some(id) = global_id.and_then(|g| g.0.last()) {
        window.element_id_stack.push(id.clone());
        true
    } else {
        false
    };
    let out = f(window);
    if pushed {
        window.element_id_stack.pop();
    }
    out
}

impl<E: Element> ElementObject for Drawable<E> {
    fn inner_element(&mut self) -> &mut dyn Any {
        &mut self.element
    }

    fn request_layout(&mut self, window: &mut Window, cx: &mut App) -> LayoutId {
        let ElementDrawPhase::Start = mem::replace(&mut self.phase, ElementDrawPhase::Painted) else {
            panic!("must call request_layout only once");
        };
        window.frame_times.elements += 1;
        let global_id = self.element.id().map(|id| {
            window.element_id_stack.push(id);
            window.intern_global_id()
        });
        let (layout_id, request_layout) = self.element.request_layout(global_id.as_ref(), None, window, cx);
        if global_id.is_some() {
            window.element_id_stack.pop();
        }
        self.phase =
            ElementDrawPhase::LaidOut { layout_id, global_id, available_space: None, request_layout };
        layout_id
    }

    fn prepaint(&mut self, window: &mut Window, cx: &mut App) {
        let ElementDrawPhase::LaidOut { layout_id, global_id, mut request_layout, .. } =
            mem::replace(&mut self.phase, ElementDrawPhase::Painted)
        else {
            panic!("must call request_layout before prepaint");
        };
        let (bounds, prepaint) = with_pushed_id(window, global_id.as_ref(), |window| {
            let bounds = window.layout_bounds(layout_id);
            let prepaint =
                self.element.prepaint(global_id.as_ref(), None, bounds, &mut request_layout, window, cx);
            (bounds, prepaint)
        });
        self.phase = ElementDrawPhase::Prepaint { global_id, bounds, request_layout, prepaint };
    }

    fn paint(&mut self, window: &mut Window, cx: &mut App) {
        let ElementDrawPhase::Prepaint { global_id, bounds, mut request_layout, mut prepaint } =
            mem::replace(&mut self.phase, ElementDrawPhase::Painted)
        else {
            panic!("must call prepaint before paint");
        };
        with_pushed_id(window, global_id.as_ref(), |window| {
            self.element.paint(
                global_id.as_ref(),
                None,
                bounds,
                &mut request_layout,
                &mut prepaint,
                window,
                cx,
            );
        });
    }

    fn layout_as_root(
        &mut self,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels> {
        if matches!(self.phase, ElementDrawPhase::Start) {
            ElementObject::request_layout(self, window, cx);
        }
        let ElementDrawPhase::LaidOut { layout_id, global_id, available_space: prev, request_layout } =
            mem::replace(&mut self.phase, ElementDrawPhase::Painted)
        else {
            panic!("cannot measure after painting");
        };
        if prev != Some(available_space) {
            window.compute_layout(layout_id, available_space, cx);
        }
        self.phase = ElementDrawPhase::LaidOut {
            layout_id,
            global_id,
            available_space: Some(available_space),
            request_layout,
        };
        window.layout_bounds(layout_id).size
    }
}

enum AnyElementInner {
    TextStart(SharedString),
    TextLaidOut(LayoutId),
    TextPrepaint(LayoutId),
    TextPainted,
    Div(Box<Drawable<crate::Div>>),
    Other(Box<dyn ElementObject>),
}

/// A type-erased element. Plain text lives inline with no heap allocation (24 bytes total);
/// `Div` avoids trait-object vtable dispatch.
pub struct AnyElement(AnyElementInner);

impl AnyElement {
    /// Erases `element`.
    pub fn new<E: Element>(element: E) -> Self {
        Self(AnyElementInner::Other(Box::new(Drawable { element, phase: ElementDrawPhase::Start })))
    }
    /// Wraps plain text inline without heap allocation.
    pub(crate) fn text(text: SharedString) -> Self {
        Self(AnyElementInner::TextStart(text))
    }
    /// Wraps a `Div` without trait-object vtable indirection.
    pub(crate) fn div(element: crate::Div) -> Self {
        Self(AnyElementInner::Div(Box::new(Drawable { element, phase: ElementDrawPhase::Start })))
    }
    /// Whether this element is a non-`Text`, non-`Div` element (such as `Canvas`, `AnyView`, or a
    /// custom `Element`) that may register key/action/focus handlers directly on `Window`.
    #[inline]
    pub(crate) fn is_other(&self) -> bool {
        matches!(self.0, AnyElementInner::Other(_))
    }
    /// The element as `T`, if it is one.
    ///
    /// Plain text leaves (`&'static str`, `String`, `SharedString`) are stored inline as
    /// `SharedString` and can be downcast as `SharedString` prior to `request_layout`.
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        match &mut self.0 {
            AnyElementInner::TextStart(text) => (text as &mut dyn Any).downcast_mut::<T>(),
            AnyElementInner::TextLaidOut(_)
            | AnyElementInner::TextPrepaint(_)
            | AnyElementInner::TextPainted => None,
            AnyElementInner::Div(d) => (&mut d.element as &mut dyn Any).downcast_mut::<T>(),
            AnyElementInner::Other(o) => o.inner_element().downcast_mut::<T>(),
        }
    }
    /// Phase 1: requests the layout of the element and its children.
    pub fn request_layout(&mut self, window: &mut Window, cx: &mut App) -> LayoutId {
        match &mut self.0 {
            AnyElementInner::TextStart(_) => {
                let AnyElementInner::TextStart(text) =
                    mem::replace(&mut self.0, AnyElementInner::TextPainted)
                else {
                    unreachable!()
                };
                window.frame_times.elements += 1;
                let layout_id = window.request_text_layout(text, None, None);
                self.0 = AnyElementInner::TextLaidOut(layout_id);
                layout_id
            }
            AnyElementInner::TextLaidOut(_)
            | AnyElementInner::TextPrepaint(_)
            | AnyElementInner::TextPainted => {
                panic!("must call request_layout only once")
            }
            AnyElementInner::Div(d) => ElementObject::request_layout(d.as_mut(), window, cx),
            AnyElementInner::Other(o) => o.request_layout(window, cx),
        }
    }
    /// Phase 2. Returns the focus handle a child asked to be focused during prepaint.
    pub fn prepaint(&mut self, window: &mut Window, cx: &mut App) -> Option<FocusHandle> {
        let focus_assigned = window.next_frame.focus.is_some();
        match &mut self.0 {
            AnyElementInner::TextLaidOut(layout_id) => {
                let layout_id = *layout_id;
                self.0 = AnyElementInner::TextPainted;
                let bounds = window.layout_bounds(layout_id);
                window.prepaint_text_node(layout_id, bounds);
                self.0 = AnyElementInner::TextPrepaint(layout_id);
            }
            AnyElementInner::TextStart(_)
            | AnyElementInner::TextPrepaint(_)
            | AnyElementInner::TextPainted => {
                panic!("must call request_layout before prepaint")
            }
            AnyElementInner::Div(d) => ElementObject::prepaint(d.as_mut(), window, cx),
            AnyElementInner::Other(o) => o.prepaint(window, cx),
        }
        window
            .next_frame
            .focus
            .filter(|_| !focus_assigned)
            .and_then(|id| FocusHandle::for_id(id, &cx.focus_handles))
    }
    /// Phase 3.
    pub fn paint(&mut self, window: &mut Window, cx: &mut App) {
        match &mut self.0 {
            AnyElementInner::TextPrepaint(layout_id) => {
                let layout_id = *layout_id;
                self.0 = AnyElementInner::TextPainted;
                window.paint_inline_text_node(layout_id, cx);
            }
            AnyElementInner::TextStart(_)
            | AnyElementInner::TextLaidOut(_)
            | AnyElementInner::TextPainted => {
                panic!("must call prepaint before paint")
            }
            AnyElementInner::Div(d) => ElementObject::paint(d.as_mut(), window, cx),
            AnyElementInner::Other(o) => o.paint(window, cx),
        }
    }
    /// Lays the element out as its own root in `available_space` and returns its size.
    pub fn layout_as_root(
        &mut self,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels> {
        match &mut self.0 {
            AnyElementInner::TextStart(_) | AnyElementInner::TextLaidOut(_) => {
                if matches!(self.0, AnyElementInner::TextStart(_)) {
                    self.request_layout(window, cx);
                }
                let AnyElementInner::TextLaidOut(layout_id) =
                    mem::replace(&mut self.0, AnyElementInner::TextPainted)
                else {
                    unreachable!()
                };
                window.compute_layout(layout_id, available_space, cx);
                self.0 = AnyElementInner::TextLaidOut(layout_id);
                window.layout_bounds(layout_id).size
            }
            AnyElementInner::TextPrepaint(_) | AnyElementInner::TextPainted => {
                panic!("cannot measure after painting")
            }
            AnyElementInner::Div(d) => ElementObject::layout_as_root(d.as_mut(), available_space, window, cx),
            AnyElementInner::Other(o) => o.layout_as_root(available_space, window, cx),
        }
    }
    /// Prepaints at `origin` (after a layout), offset from the current element offset.
    pub fn prepaint_at(
        &mut self,
        origin: Point<Pixels>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<FocusHandle> {
        window.with_absolute_element_offset(origin, |window| self.prepaint(window, cx))
    }
    /// `layout_as_root` then `prepaint_at(origin)`.
    pub fn prepaint_as_root(
        &mut self,
        origin: Point<Pixels>,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<FocusHandle> {
        self.layout_as_root(available_space, window, cx);
        self.prepaint_at(origin, window, cx)
    }
}

impl_simple_element!(
    for () AnyElement,
    state = ((), ()),
    request_layout(this, _, window, cx) => (this.request_layout(window, cx), ()),
    prepaint(this, _, _, _, window, cx) => { this.prepaint(window, cx); },
    paint(this, _, _, _, _, window, cx) => { this.paint(window, cx); },
    into_any_element(this) => this
);

/// An element that draws nothing and takes no space.
#[derive(Clone, Copy, Debug, Default)]
pub struct Empty;

impl_simple_element!(
    for () Empty,
    state = ((), ()),
    request_layout(_this, _, window, _) => (window.request_default_layout(), ()),
    prepaint(_this, _, _, _, _, _) => {},
    paint(_this, _, _, _, _, _, _) => {}
);

impl<T: IntoElement> IntoElement for Option<T> {
    type Element = Option<T::Element>;
    fn into_element(self) -> Self::Element {
        self.map(IntoElement::into_element)
    }
}

impl<E: Element> Element for Option<E> {
    type RequestLayoutState = Option<E::RequestLayoutState>;
    type PrepaintState = Option<E::PrepaintState>;
    fn id(&self) -> Option<ElementId> {
        self.as_ref().and_then(Element::id)
    }
    fn source_location(&self) -> Option<&'static panic::Location<'static>> {
        None
    }
    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        match self {
            Some(el) => {
                let (layout_id, state) = el.request_layout(id, inspector_id, window, cx);
                (layout_id, Some(state))
            }
            None => (window.request_default_layout(), None),
        }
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
        match (self, request_layout) {
            (Some(el), Some(state)) => Some(el.prepaint(id, inspector_id, bounds, state, window, cx)),
            _ => None,
        }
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
        if let (Some(el), Some(state), Some(prepaint)) = (self, request_layout, prepaint) {
            el.paint(id, inspector_id, bounds, state, prepaint, window, cx);
        }
    }
}

/// A layout node in the window's taffy tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayoutId(pub(crate) taffy::NodeId);

/// An element's identity among its siblings; a path of these keys element state across frames.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ElementId {
    /// A view (the entity that renders it).
    View(EntityId),
    /// An integer.
    Integer(u64),
    /// A name.
    Name(SharedString),
    /// Tracks this focus handle with no other id.
    FocusHandle(FocusId),
    /// A name and an integer (`("row", i)`).
    NamedInteger(SharedString, u64),
}

impl fmt::Display for ElementId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::View(id) => write!(f, "view-{id:?}"),
            Self::Integer(i) => write!(f, "{i}"),
            Self::Name(name) => write!(f, "{name}"),
            Self::FocusHandle(id) => write!(f, "focus-{id:?}"),
            Self::NamedInteger(name, i) => write!(f, "{name}-{i}"),
        }
    }
}

macro_rules! impl_element_id_from {
    ($( $t:ty => |$v:pat_param| $body:expr ),* $(,)?) => {$(
        impl From<$t> for ElementId {
            fn from($v: $t) -> Self { $body }
        }
    )*};
}

impl_element_id_from! {
    usize => |id| ElementId::Integer(id as u64),
    SharedString => |name| ElementId::Name(name),
    &'static str => |name| ElementId::Name(name.into()),
    (&'static str, usize) => |(name, id)| ElementId::NamedInteger(name.into(), id as u64),
    (&'static str, u64) => |(name, id)| ElementId::NamedInteger(name.into(), id),
    (SharedString, usize) => |(name, id)| ElementId::NamedInteger(name, id as u64),
}

/// Path of element ids from root view to an element (hashed once on creation).
#[derive(Clone, Debug, Default)]
pub struct GlobalElementId(pub(crate) Arc<[ElementId]>, u64);

impl GlobalElementId {
    #[inline]
    pub(crate) fn hash_path(path: &[ElementId]) -> u64 {
        let mut hasher = crate::text::fx_hash::FxHasher::default();
        path.hash(&mut hasher);
        std::hash::Hasher::finish(&hasher)
    }
    #[inline]
    pub(crate) fn from_parts(path: &[ElementId], hash: u64) -> Self {
        Self(Arc::from(path), hash)
    }
    #[inline]
    pub(crate) fn path(&self) -> &[ElementId] {
        &self.0
    }
}

impl PartialEq for GlobalElementId {
    fn eq(&self, other: &Self) -> bool {
        self.1 == other.1 && (Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0)
    }
}
impl Eq for GlobalElementId {}
impl Hash for GlobalElementId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.1);
    }
}

/// GPUI's inspector id (unit placeholder; always passed as `None`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InspectorElementId;

/// The id path the window builds while walking the tree.
pub(crate) type ElementIdStack = SmallVec<[ElementId; 32]>;

/// An `Entity<V: Render>` used as a child element renders the view in place.
impl<V: Render> IntoElement for Entity<V> {
    type Element = crate::AnyView;
    fn into_element(self) -> Self::Element {
        self.into()
    }
}

/// Conditional builder steps (`.when(..)`, `.when_some(..)`) for every element.
impl<T: IntoElement> FluentBuilder for T {}
