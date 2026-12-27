//! Interactivity: listeners, state styles, `ScrollHandle`, drag/tooltip types, and the
//! `InteractiveElement` / `StatefulInteractiveElement` traits. Owner tag: `"window"`.
//!
//! Files: `mod.rs` (types, `ScrollHandle`, builder traits), `phases.rs` (layout/prepaint/paint phases and
//! style resolution), `listeners.rs` (event listeners and tooltip state machine).

mod listeners;
mod phases;

pub(crate) use listeners::ActiveTooltip;
pub(crate) use phases::{GroupHitboxes, skips_children};

use std::{
    any::{Any, TypeId},
    cell::RefCell,
    fmt::Debug,
    marker::PhantomData,
    rc::Rc,
    sync::Arc,
};

use crate::{
    Action, AnyView, App, Bounds, ClickEvent, DispatchPhase, ElementId, FocusHandle, Hitbox, HitboxBehavior,
    KeyContext, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Overflow, Pixels,
    Point, ScrollWheelEvent, SharedString, Size, Stateful, StyleRefinement, TooltipId, Window,
    WindowControlArea, window::DispatchNodeId,
};

pub(crate) type MouseDownListener =
    Box<dyn Fn(&MouseDownEvent, DispatchPhase, &Hitbox, &mut Window, &mut App)>;
pub(crate) type MouseUpListener = Box<dyn Fn(&MouseUpEvent, DispatchPhase, &Hitbox, &mut Window, &mut App)>;
pub(crate) type MouseMoveListener =
    Box<dyn Fn(&MouseMoveEvent, DispatchPhase, &Hitbox, &mut Window, &mut App)>;
pub(crate) type ScrollWheelListener =
    Box<dyn Fn(&ScrollWheelEvent, DispatchPhase, &Hitbox, &mut Window, &mut App)>;
pub(crate) type ClickListener = Rc<dyn Fn(&ClickEvent, &mut Window, &mut App)>;
pub(crate) type HoverListener = Box<dyn Fn(&bool, &mut Window, &mut App)>;
pub(crate) type KeyDownListener = Box<dyn Fn(&KeyDownEvent, DispatchPhase, &mut Window, &mut App)>;
pub(crate) type ActionListener = Box<dyn Fn(&dyn Any, DispatchPhase, &mut Window, &mut App)>;
pub(crate) type DropListener = Box<dyn Fn(&dyn Any, &mut Window, &mut App)>;
pub(crate) type TooltipVisibility =
    Rc<dyn Fn(Bounds<Pixels>, Option<crate::HitboxId>, &mut Window, &mut App) -> bool>;
pub(crate) type TooltipBuilder = Rc<dyn Fn(&mut Window, &mut App) -> AnyView>;

pub(crate) struct GroupStyle {
    pub(crate) group: SharedString,
    pub(crate) style: Box<StyleRefinement>,
}

/// The drag in progress: what is dragged (`ExternalPaths` for a file drag) and its type.
pub struct AnyDrag {
    pub(crate) value: Arc<dyn Any>,
    pub(crate) value_type: TypeId,
}

/// A mouse move while something of type `T` is dragged over the window (`on_drag_move`).
pub struct DragMoveEvent<T> {
    /// The mouse move.
    pub event: MouseMoveEvent,
    /// The element's bounds.
    pub bounds: Bounds<Pixels>,
    drag: PhantomData<T>,
    dragged_item: Arc<dyn Any>,
}

impl<T: 'static> DragMoveEvent<T> {
    pub(crate) fn new(event: MouseMoveEvent, bounds: Bounds<Pixels>, dragged_item: Arc<dyn Any>) -> Self {
        DragMoveEvent { event, bounds, drag: PhantomData, dragged_item }
    }

    /// The dragged value.
    pub fn drag<'b>(&'b self, _cx: &'b App) -> &'b T {
        self.dragged_item.downcast_ref::<T>().expect("a drag-move listener only sees drags of its type")
    }

    /// The dragged value without the app.
    pub fn dragged_item(&self) -> &dyn Any {
        self.dragged_item.as_ref()
    }
}

/// A tooltip request: the view and how to tell whether it is still wanted.
#[derive(Clone)]
pub struct AnyTooltip {
    pub(crate) view: AnyView,
    pub(crate) mouse_position: Point<Pixels>,
    pub(crate) check_visible_and_update: TooltipVisibility,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ElementClickedState {
    pub(crate) group: bool,
    pub(crate) element: bool,
}

impl ElementClickedState {
    pub(crate) fn is_clicked(&self) -> bool {
        self.group || self.element
    }
}

#[derive(Default)]
pub(crate) struct InteractiveElementState {
    pub(crate) focus_handle: Option<FocusHandle>,
    pub(crate) clicked_state: Option<Rc<RefCell<ElementClickedState>>>,
    pub(crate) hover_state: Option<Rc<RefCell<bool>>>,
    pub(crate) pending_mouse_down: Option<Rc<RefCell<Option<MouseDownEvent>>>>,
    pub(crate) scroll_offset: Option<Rc<RefCell<Point<Pixels>>>>,
    pub(crate) active_tooltip: Option<Rc<RefCell<Option<ActiveTooltip>>>>,
}

impl InteractiveElementState {
    pub(crate) fn is_empty(&self) -> bool {
        self.focus_handle.is_none()
            && self.clicked_state.is_none()
            && self.hover_state.is_none()
            && self.pending_mouse_down.is_none()
            && self.scroll_offset.is_none()
            && self.active_tooltip.is_none()
    }
}

/// Roles for explicitly named, focus-tracked controls.
#[derive(Clone, Debug, PartialEq)]
pub enum AccessibleRole {
    /// A command.
    Button,
    /// An invokable command with a read-only, public status.
    StatusButton { value: SharedString },
    /// An item in a numbered set. Only a public ordinal and a non-sensitive readout are published.
    IndexedButton { number: usize, value: SharedString },
    /// A navigation destination. The flag marks the current page.
    Link { current: bool },
    /// A link with a changing, public status. The static name stays stable as the readout updates.
    StatusLink { value: SharedString },
    /// A two-state control.
    Toggle { on: bool },
    /// A keyboard-editable field. The contents are private.
    Edit,
    /// A public numeric input. Empty or invalid text can be represented without echoing it.
    Number { value: SharedString },
    /// A dropdown with a public description of its selection or highlighted option.
    ComboBox { value: SharedString, expanded: bool, enabled: bool },
    /// A single Tab stop whose selection changes with the arrow keys.
    Choice { value: SharedString, enabled: bool },
    /// An adjustable numeric range.
    Slider { value: f32, min: f32, max: f32, step: f32 },
    /// A keyboard-inspectable chart with a public readout.
    Chart { value: SharedString, help: &'static str },
}

/// An explicit edit from an assistive client. Delivered on the UI thread to the named control.
#[derive(Clone, Debug)]
pub enum AccessibleValue {
    /// Replacement contents of a numeric input.
    Number(SharedString),
    /// Absolute slider position.
    Range(f32),
}

#[cfg(windows)]
pub(crate) type ValueListener = Rc<dyn Fn(&AccessibleValue, &mut Window, &mut App)>;

#[cfg(windows)]
pub(crate) struct AccessibleControl {
    pub name: &'static str,
    pub role: AccessibleRole,
    pub setter: Option<ValueListener>,
}

/// Cold interactive state allocated lazily only when an element uses listeners, focus, scroll,
/// hover/active styles, tooltips, groups, or accessibility.
#[derive(Default)]
pub(crate) struct InteractiveExtras {
    pub(crate) active: Option<bool>,
    pub(crate) hovered: Option<bool>,
    pub(crate) tooltip_id: Option<TooltipId>,
    pub(crate) content_size: Size<Pixels>,
    pub(crate) scroll_max: Size<Pixels>,
    pub(crate) key_context: Option<KeyContext>,
    pub(crate) focusable: bool,
    pub(crate) tracked_focus_handle: Option<FocusHandle>,
    #[cfg(windows)]
    pub(crate) accessible: Option<AccessibleControl>,
    pub(crate) tracked_scroll_handle: Option<ScrollHandle>,
    pub(crate) scroll_offset: Option<Rc<RefCell<Point<Pixels>>>>,
    pub(crate) hover_style: Option<Box<StyleRefinement>>,
    pub(crate) group_hover_style: Option<GroupStyle>,
    pub(crate) active_style: Option<Box<StyleRefinement>>,
    pub(crate) group_active_style: Option<GroupStyle>,
    pub(crate) group: Option<SharedString>,
    pub(crate) mouse_down_listeners: Vec<MouseDownListener>,
    pub(crate) mouse_up_listeners: Vec<MouseUpListener>,
    pub(crate) mouse_move_listeners: Vec<MouseMoveListener>,
    pub(crate) scroll_wheel_listeners: Vec<ScrollWheelListener>,
    pub(crate) key_down_listeners: Vec<KeyDownListener>,
    pub(crate) action_listeners: Vec<(TypeId, ActionListener)>,
    pub(crate) drop_listeners: Vec<(TypeId, DropListener)>,
    pub(crate) click_listeners: Vec<ClickListener>,
    pub(crate) hover_listener: Option<HoverListener>,
    pub(crate) tooltip_builder: Option<TooltipBuilder>,
    pub(crate) window_control: Option<WindowControlArea>,
    pub(crate) hitbox_behavior: HitboxBehavior,
    pub(crate) tab_index: Option<isize>,
    pub(crate) tab_stop: bool,
    pub(crate) cached_clicked: ElementClickedState,
}

/// Everything an interactive element carries. Built by the builder methods, consumed by its phases.
#[derive(Default)]
pub struct Interactivity {
    pub(crate) element_id: Option<ElementId>,
    pub(crate) base_style: StyleRefinement,
    pub(crate) cached_style: Option<u32>,
    pub(crate) dispatch_node: Option<DispatchNodeId>,
    pub(crate) extras: Option<Box<InteractiveExtras>>,
}

impl Interactivity {
    #[inline]
    pub(crate) fn invalidate_cached_style(&mut self) {
        self.cached_style = None;
    }

    #[inline]
    pub(crate) fn extras(&self) -> Option<&InteractiveExtras> {
        self.extras.as_deref()
    }

    #[inline]
    pub(crate) fn extras_mut(&mut self) -> &mut InteractiveExtras {
        self.extras.get_or_insert_with(Default::default)
    }

    #[inline]
    pub(crate) fn scroll_offset(&self) -> Option<&Rc<RefCell<Point<Pixels>>>> {
        self.extras.as_deref().and_then(|e| e.scroll_offset.as_ref())
    }

    #[inline]
    pub(crate) fn tracked_scroll_handle(&self) -> Option<&ScrollHandle> {
        self.extras.as_deref().and_then(|e| e.tracked_scroll_handle.as_ref())
    }
}

// --- ScrollHandle ---

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ScrollToStrategy {
    #[default]
    FirstVisible,
    Top,
}

#[derive(Default, Debug)]
pub(crate) struct ScrollHandleState {
    pub(crate) offset: Rc<RefCell<Point<Pixels>>>,
    pub(crate) bounds: Bounds<Pixels>,
    pub(crate) max_offset: Size<Pixels>,
    pub(crate) child_bounds: Vec<Bounds<Pixels>>,
    pub(crate) scroll_to_bottom: bool,
    pub(crate) overflow: Point<Overflow>,
    pub(crate) active_item: Option<(usize, ScrollToStrategy)>,
}

/// A handle to a scroll container (`.track_scroll(&handle)`).
#[derive(Clone, Debug, Default)]
pub struct ScrollHandle(pub(crate) Rc<RefCell<ScrollHandleState>>);

impl ScrollHandle {
    /// A new handle.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `self` and `other` point to the same underlying scroll state.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// The current offset.
    pub fn offset(&self) -> Point<Pixels> {
        *self.0.borrow().offset.borrow()
    }

    /// Sets the offset (clamped at the next prepaint) and clears any queued deferred scroll request.
    pub fn set_offset(&self, position: Point<Pixels>) {
        let mut state = self.0.borrow_mut();
        state.active_item = None;
        state.scroll_to_bottom = false;
        *state.offset.borrow_mut() = position;
    }

    /// The largest offset (content size plus padding minus container size, two decimals).
    pub fn max_offset(&self) -> Size<Pixels> {
        self.0.borrow().max_offset
    }

    /// The container's bounds last frame.
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.0.borrow().bounds
    }

    /// The bounds of child `ix` last frame.
    pub fn bounds_for_item(&self, ix: usize) -> Option<Bounds<Pixels>> {
        self.0.borrow().child_bounds.get(ix).copied()
    }

    /// Scrolls the least that makes child `ix` visible, at the next frame.
    pub fn scroll_to_item(&self, ix: usize) {
        self.0.borrow_mut().active_item = Some((ix, ScrollToStrategy::FirstVisible));
    }

    /// Scrolls child `ix` to the top, at the next frame.
    pub fn scroll_to_top_of_item(&self, ix: usize) {
        self.0.borrow_mut().active_item = Some((ix, ScrollToStrategy::Top));
    }

    /// Scrolls to the end at the next frame.
    pub fn scroll_to_bottom(&self) {
        self.0.borrow_mut().scroll_to_bottom = true;
    }

    /// How many children the container had last frame.
    pub fn children_count(&self) -> usize {
        self.0.borrow().child_bounds.len()
    }
}

impl ScrollHandleState {
    pub(crate) fn scroll_to_active_item(&mut self) {
        let Some((index, strategy)) = self.active_item else { return };
        let Some(bounds) = self.child_bounds.get(index).copied() else { return };
        self.active_item = None;
        let (container, overflow) = (self.bounds, self.overflow);
        let mut offset = self.offset.borrow_mut();
        let fit_axis = |cur: &mut Pixels, b_lo: Pixels, b_hi: Pixels, c_lo: Pixels, c_hi: Pixels| {
            if b_lo + *cur < c_lo {
                *cur = c_lo - b_lo;
            } else if b_hi + *cur > c_hi {
                *cur = c_hi - b_hi;
            }
        };
        if overflow.y == Overflow::Scroll {
            match strategy {
                ScrollToStrategy::FirstVisible => fit_axis(
                    &mut offset.y,
                    bounds.top(),
                    bounds.bottom(),
                    container.top(),
                    container.bottom(),
                ),
                ScrollToStrategy::Top => offset.y = container.top() - bounds.top(),
            }
        }
        if overflow.x == Overflow::Scroll {
            fit_axis(&mut offset.x, bounds.left(), bounds.right(), container.left(), container.right());
        }
    }
}

// --- Builder traits ---

macro_rules! mouse_listener_methods {
    ($(
        $doc:literal $name:ident ($($btn:ident : MouseButton,)?) : $event:ty => $field:ident | $e:ident, $phase:ident, $hitbox:ident, $win:ident | $cond:expr;
    )*) => {$(
        #[doc = $doc]
        fn $name(mut self, $($btn: MouseButton,)? listener: impl Fn(&$event, &mut Window, &mut App) + 'static) -> Self {
            self.interactivity().extras_mut().$field.push(Box::new(move |$e, $phase, $hitbox, $win, cx| {
                if $cond { listener($e, $win, cx) }
            }));
            self
        }
    )*};
    (key $( $doc:literal $name:ident => $want:ident; )*) => {$(
        #[doc = $doc]
        fn $name(mut self, listener: impl Fn(&KeyDownEvent, &mut Window, &mut App) + 'static) -> Self {
            self.interactivity().extras_mut().key_down_listeners.push(Box::new(move |e, phase, w, cx| {
                if phase == DispatchPhase::$want { listener(e, w, cx) }
            }));
            self
        }
    )*};
}

/// An element with event listeners and state styles.
pub trait InteractiveElement: Sized {
    /// The element's interactivity.
    fn interactivity(&mut self) -> &mut Interactivity;

    /// Names a group, for `group_hover` / `group_active` on descendants.
    fn group(mut self, group: impl Into<SharedString>) -> Self {
        self.interactivity().extras_mut().group = Some(group.into());
        self
    }

    /// Gives the element an id, making it stateful (clicks, scrolling, tooltips, hover listeners).
    fn id(mut self, id: impl Into<ElementId>) -> Stateful<Self> {
        self.interactivity().element_id = Some(id.into());
        Stateful { element: self }
    }

    /// Exposes a static, public name and role to Windows UI Automation. Requires a tracked
    /// focus handle. Commands require a click listener to be enabled. Pass only public values.
    #[cfg_attr(not(windows), allow(unused_mut))]
    fn accessible(mut self, name: &'static str, role: AccessibleRole) -> Self {
        #[cfg(windows)]
        {
            self.interactivity().extras_mut().accessible =
                Some(AccessibleControl { name, role, setter: None });
        }
        #[cfg(not(windows))]
        let _ = (name, role);
        self
    }

    /// Makes a previously declared accessible number or slider writable.
    #[cfg_attr(not(windows), allow(unused_mut))]
    fn on_accessible_value(
        mut self,
        setter: impl Fn(&AccessibleValue, &mut Window, &mut App) + 'static,
    ) -> Self {
        #[cfg(windows)]
        if let Some(extras) = self.interactivity().extras.as_deref_mut()
            && let Some(control) = &mut extras.accessible
            && matches!(control.role, AccessibleRole::Slider { .. } | AccessibleRole::Number { .. })
        {
            control.setter = Some(Rc::new(setter));
        }
        #[cfg(not(windows))]
        let _ = setter;
        self
    }

    /// Tracks a focus handle (focus styles, key dispatch, tab stops).
    fn track_focus(mut self, focus_handle: &FocusHandle) -> Self {
        let extras = self.interactivity().extras_mut();
        extras.focusable = true;
        extras.tracked_focus_handle = Some(focus_handle.clone());
        self
    }

    /// Adds a key context (`"TextInput"`); one that does not parse is ignored, as GPUI does.
    fn key_context<C: TryInto<KeyContext, Error = E>, E: Debug>(mut self, key_context: C) -> Self {
        if let Ok(key_context) = key_context.try_into() {
            self.interactivity().extras_mut().key_context = Some(key_context);
        }
        self
    }

    /// Style while hovered.
    fn hover(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self {
        self.interactivity().extras_mut().hover_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Style while the named group is hovered.
    fn group_hover(
        mut self,
        group_name: impl Into<SharedString>,
        f: impl FnOnce(StyleRefinement) -> StyleRefinement,
    ) -> Self {
        self.interactivity().extras_mut().group_hover_style =
            Some(GroupStyle { group: group_name.into(), style: Box::new(f(StyleRefinement::default())) });
        self
    }

    mouse_listener_methods! {
        "Bubble-phase left/right/middle mouse down on the element."
        on_mouse_down(button: MouseButton,): MouseDownEvent => mouse_down_listeners
            |e, phase, hb, w| phase == DispatchPhase::Bubble && e.button == button && hb.is_hovered(w);
        "Capture-phase mouse down of any button on the element."
        capture_any_mouse_down(): MouseDownEvent => mouse_down_listeners
            |_e, phase, hb, w| phase == DispatchPhase::Capture && hb.is_hovered(w);
        "Mouse up on the element."
        on_mouse_up(button: MouseButton,): MouseUpEvent => mouse_up_listeners
            |e, phase, hb, w| phase == DispatchPhase::Bubble && e.button == button && hb.is_hovered(w);
        "Mouse down outside the element (capture phase; tests raw bounds as GPUI)."
        on_mouse_down_out(): MouseDownEvent => mouse_down_listeners
            |_e, phase, hb, w| phase == DispatchPhase::Capture && !hb.contains(&w.mouse_position());
        "Mouse up of `button` outside the element (capture phase)."
        on_mouse_up_out(button: MouseButton,): MouseUpEvent => mouse_up_listeners
            |e, phase, hb, w| phase == DispatchPhase::Capture && e.button == button && !hb.is_hovered(w);
        "A mouse move over the element (bubble phase, only while hovered)."
        on_mouse_move(): MouseMoveEvent => mouse_move_listeners
            |_e, phase, hb, w| phase == DispatchPhase::Bubble && hb.is_hovered(w);
        "Scroll wheel over the element."
        on_scroll_wheel(): ScrollWheelEvent => scroll_wheel_listeners
            |_e, phase, hb, w| phase == DispatchPhase::Bubble && hb.should_handle_scroll(w);
    }

    /// Mouse moves while a `T` is dragged over the element.
    fn on_drag_move<T: 'static>(
        mut self,
        listener: impl Fn(&DragMoveEvent<T>, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.interactivity().extras_mut().mouse_move_listeners.push(Box::new(
            move |event, phase, hitbox, window, cx| {
                if phase == DispatchPhase::Capture
                    && let Some(drag) = window.active_drag.as_ref()
                    && drag.value_type == TypeId::of::<T>()
                {
                    let event = DragMoveEvent::new(event.clone(), hitbox.bounds, drag.value.clone());
                    listener(&event, window, cx)
                }
            },
        ));
        self
    }

    /// Bubble-phase handler of action `A` when the element is on the focus path.
    fn on_action<A: Action>(mut self, listener: impl Fn(&A, &mut Window, &mut App) + 'static) -> Self {
        self.interactivity().extras_mut().action_listeners.push((
            TypeId::of::<A>(),
            Box::new(move |action, phase, window, cx| {
                if phase == DispatchPhase::Bubble
                    && let Some(action) = action.downcast_ref::<A>()
                {
                    listener(action, window, cx)
                }
            }),
        ));
        self
    }

    mouse_listener_methods! { key
        "Bubble-phase key down when the element is on the focus path." on_key_down => Bubble;
        "Capture-phase key down when the element is on the focus path." capture_key_down => Capture;
    }

    /// A `T` (`ExternalPaths` for files) dropped on the element.
    fn on_drop<T: 'static>(mut self, listener: impl Fn(&T, &mut Window, &mut App) + 'static) -> Self {
        self.interactivity().extras_mut().drop_listeners.push((
            TypeId::of::<T>(),
            Box::new(move |value, window, cx| {
                if let Some(value) = value.downcast_ref::<T>() {
                    listener(value, window, cx)
                }
            }),
        ));
        self
    }

    /// Blocks mouse events and hover for whatever is under the element.
    fn occlude(mut self) -> Self {
        self.interactivity().extras_mut().hitbox_behavior = HitboxBehavior::BlockMouse;
        self
    }

    /// Makes the element a window control area (caption, minimize, maximize, close).
    fn window_control_area(mut self, area: WindowControlArea) -> Self {
        self.interactivity().extras_mut().window_control = Some(area);
        self
    }
}

/// An interactive element with an id: clicks, active styles, scrolling, tooltips, hover listeners.
pub trait StatefulInteractiveElement: InteractiveElement {
    /// Scrolls horizontally on overflow.
    fn overflow_x_scroll(mut self) -> Self {
        self.interactivity().base_style.overflow.x = Some(Overflow::Scroll);
        self
    }

    /// Scrolls vertically on overflow.
    fn overflow_y_scroll(mut self) -> Self {
        self.interactivity().base_style.overflow.y = Some(Overflow::Scroll);
        self
    }

    /// Reports scroll state to (and takes offsets from) `scroll_handle`.
    fn track_scroll(mut self, scroll_handle: &ScrollHandle) -> Self {
        self.interactivity().extras_mut().tracked_scroll_handle = Some(scroll_handle.clone());
        self
    }

    /// Style while pressed.
    fn active(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self {
        self.interactivity().extras_mut().active_style = Some(Box::new(f(StyleRefinement::default())));
        self
    }

    /// Style while the named group is pressed.
    fn group_active(
        mut self,
        group_name: impl Into<SharedString>,
        f: impl FnOnce(StyleRefinement) -> StyleRefinement,
    ) -> Self {
        self.interactivity().extras_mut().group_active_style =
            Some(GroupStyle { group: group_name.into(), style: Box::new(f(StyleRefinement::default())) });
        self
    }

    /// A click (mouse down and up on the element, or Enter / Space while focused).
    fn on_click(mut self, listener: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static) -> Self {
        self.interactivity().extras_mut().click_listeners.push(Rc::new(listener));
        self
    }

    /// Hover enter (`true`) and leave (`false`).
    fn on_hover(mut self, listener: impl Fn(&bool, &mut Window, &mut App) + 'static) -> Self {
        self.interactivity().extras_mut().hover_listener = Some(Box::new(listener));
        self
    }

    /// A tooltip shown after the hover delay.
    fn tooltip(mut self, build_tooltip: impl Fn(&mut Window, &mut App) -> AnyView + 'static) -> Self {
        self.interactivity().extras_mut().tooltip_builder = Some(Rc::new(build_tooltip));
        self
    }
}
