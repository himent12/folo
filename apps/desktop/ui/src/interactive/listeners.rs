//! Event listeners registered on the window at paint (mouse, click, hover, scroll, keyboard, actions)
//! and the tooltip state machine. Owner tag: `"window"`.

use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    time::Duration,
};

use crate::{
    AnyTooltip, App, AsyncApp, Bounds, ClickEvent, DispatchPhase, Hitbox, HitboxId, InteractiveElementState,
    Interactivity, KeyUpEvent, KeyboardButton, KeyboardClickEvent, MouseButton, MouseClickEvent,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, Overflow, Pixels, ScrollWheelEvent, Style, Task, TooltipId,
    Window,
    interactive::{ClickListener, ElementClickedState, TooltipBuilder, TooltipVisibility},
};

const TOOLTIP_SHOW_DELAY: Duration = Duration::from_millis(500);

pub(crate) enum ActiveTooltip {
    WaitingForShow { _task: Task<()>, source_hitbox: Option<HitboxId> },
    Visible { tooltip: AnyTooltip },
}

type TooltipState = Rc<RefCell<Option<ActiveTooltip>>>;
type PrepaintHoverCheck = Rc<dyn Fn(Option<HitboxId>, &Window) -> bool>;

fn clear_active_tooltip(active_tooltip: &TooltipState, window: &mut Window) {
    let prev = active_tooltip.borrow_mut().take();
    if matches!(prev, Some(ActiveTooltip::Visible { .. })) {
        window.refresh();
    }
    drop(prev);
}

pub(crate) fn set_tooltip_on_window(
    active_tooltip: &TooltipState,
    source_hitbox: Option<HitboxId>,
    window: &mut Window,
) -> Option<TooltipId> {
    let tooltip = match active_tooltip.borrow_mut().as_mut() {
        Some(ActiveTooltip::Visible { tooltip }) => tooltip.clone(),
        Some(ActiveTooltip::WaitingForShow { source_hitbox: slot, .. }) => {
            *slot = source_hitbox;
            return None;
        }
        None => return None,
    };
    Some(window.set_tooltip_for(tooltip, source_hitbox))
}

impl TooltipId {
    /// Whether the mouse is over the tooltip shown this frame with this id.
    pub fn is_hovered(&self, window: &Window) -> bool {
        window.hovered.get()
            && window
                .tooltip_bounds
                .as_ref()
                .is_some_and(|(id, bounds)| id == self && bounds.contains(&window.mouse_position()))
    }
}

macro_rules! forward_mouse_listeners {
    ($window:expr, $hitbox:expr, $( $vec:expr => $event:ty ),+ $(,)?) => {$(
        for listener in $vec.drain(..) {
            let hitbox = $hitbox.clone();
            $window.on_mouse_event(move |event: &$event, phase, window, cx| {
                listener(event, phase, &hitbox, window, cx)
            });
        }
    )+};
}

impl Interactivity {
    pub(crate) fn paint_mouse_listeners(
        &mut self,
        hitbox: &Hitbox,
        element_state: Option<&mut InteractiveElementState>,
        window: &mut Window,
    ) {
        let is_focused = self.tracked_focus_handle.as_ref().is_some_and(|handle| handle.is_focused(window));

        if let Some(focus_handle) = self.tracked_focus_handle.clone() {
            window.on_mouse_down_focus(hitbox.id, focus_handle);
        }

        forward_mouse_listeners!(
            window, hitbox,
            self.mouse_down_listeners => MouseDownEvent,
            self.mouse_up_listeners => MouseUpEvent,
            self.mouse_move_listeners => MouseMoveEvent,
            self.scroll_wheel_listeners => ScrollWheelEvent,
        );

        if self.hover_style.is_some() || self.base_style.mouse_cursor.is_some() {
            window.on_hover_refresh(hitbox.id, hitbox.is_hovered(window));
        }

        let drop_listeners = std::mem::take(&mut self.drop_listeners);
        if !drop_listeners.is_empty() {
            let hitbox = hitbox.clone();
            window.on_mouse_event(move |_: &MouseUpEvent, phase, window, cx| {
                if phase != DispatchPhase::Bubble || !hitbox.is_hovered(window) {
                    return;
                }
                let Some(drag_type) = window.active_drag.as_ref().map(|d| d.value_type) else { return };
                for (drop_type, listener) in &drop_listeners {
                    if *drop_type == drag_type
                        && let Some(drag) = window.active_drag.take()
                    {
                        listener(drag.value.as_ref(), window, cx);
                        window.refresh();
                        cx.stop_propagation();
                    }
                }
            });
        }

        let Some(element_state) = element_state else { return };
        let click_listeners = std::mem::take(&mut self.click_listeners);
        if !click_listeners.is_empty() {
            self.paint_click_listeners(hitbox, element_state, click_listeners, is_focused, window);
        }

        if let Some(hover_listener) = self.hover_listener.take() {
            let hitbox = hitbox.clone();
            let was_hovered = element_state.hover_state.get_or_insert_with(Default::default).clone();
            let has_mouse_down =
                element_state.pending_mouse_down.get_or_insert_with(Default::default).clone();
            window.on_mouse_event(move |_: &MouseMoveEvent, phase, window, cx| {
                if phase != DispatchPhase::Bubble {
                    return;
                }
                let is_hovered = has_mouse_down.borrow().is_none()
                    && window.active_drag.is_none()
                    && hitbox.is_hovered(window);
                let changed = {
                    let mut was = was_hovered.borrow_mut();
                    let changed = is_hovered != *was;
                    *was = is_hovered;
                    changed
                };
                if changed {
                    hover_listener(&is_hovered, window, cx);
                }
            });
        }

        if let Some(build_tooltip) = self.tooltip_builder.take() {
            self.paint_tooltip_listeners(hitbox, element_state, build_tooltip, window);
        }

        let is_currently_clicked =
            element_state.clicked_state.as_ref().is_some_and(|s| s.borrow().is_clicked());
        if self.active_style.is_some() || self.group_active_style.is_some() || is_currently_clicked {
            let active_state = element_state.clicked_state.get_or_insert_with(Default::default).clone();
            let active_up = active_state.clone();
            window.on_mouse_event(move |_: &MouseUpEvent, phase, window, _| {
                if phase == DispatchPhase::Capture && active_up.borrow().is_clicked() {
                    *active_up.borrow_mut() = ElementClickedState::default();
                    window.refresh();
                }
            });
            if !is_currently_clicked {
                let group_hitbox = self
                    .group_active_style
                    .as_ref()
                    .and_then(|group| window.group_hitboxes.get(&group.group));
                let hitbox = hitbox.clone();
                window.on_mouse_event(move |_: &MouseDownEvent, phase, window, _| {
                    if phase == DispatchPhase::Bubble && !window.default_prevented() {
                        let group = group_hitbox.is_some_and(|id| id.is_hovered(window));
                        let element = hitbox.is_hovered(window);
                        if group || element {
                            *active_state.borrow_mut() = ElementClickedState { group, element };
                            window.refresh();
                        }
                    }
                });
            }
        }
    }

    fn paint_click_listeners(
        &mut self,
        hitbox: &Hitbox,
        element_state: &mut InteractiveElementState,
        click_listeners: Vec<ClickListener>,
        is_focused: bool,
        window: &mut Window,
    ) {
        let pending_mouse_down =
            element_state.pending_mouse_down.get_or_insert_with(Default::default).clone();
        let click_listeners: Rc<[ClickListener]> = click_listeners.into();

        let (pending_down, hb_down) = (pending_mouse_down.clone(), hitbox.clone());
        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
            if phase == DispatchPhase::Bubble
                && event.button == MouseButton::Left
                && hb_down.is_hovered(window)
            {
                *pending_down.borrow_mut() = Some(event.clone());
                window.refresh();
            }
        });

        if is_focused {
            let click_listeners = click_listeners.clone();
            let bounds = hitbox.bounds;
            window.on_key_event(move |event: &KeyUpEvent, phase, window, cx| {
                if !phase.bubble() || window.default_prevented() || event.keystroke.modifiers.modified() {
                    return;
                }
                let button = match event.keystroke.key.as_str() {
                    "enter" => KeyboardButton::Enter,
                    "space" => KeyboardButton::Space,
                    _ => return,
                };
                let click = ClickEvent::Keyboard(KeyboardClickEvent { button, bounds });
                for listener in click_listeners.iter() {
                    listener(&click, window, cx);
                }
            });
        }

        let mut captured_mouse_down = None;
        let hitbox = hitbox.clone();
        window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| match phase {
            DispatchPhase::Capture => {
                let mut pending = pending_mouse_down.borrow_mut();
                if pending.is_some() {
                    captured_mouse_down = pending.take().filter(|_| hitbox.is_hovered(window));
                    window.refresh();
                }
            }
            DispatchPhase::Bubble => {
                if let Some(down) = captured_mouse_down.take() {
                    let click = ClickEvent::Mouse(MouseClickEvent { down, up: event.clone() });
                    for listener in click_listeners.iter() {
                        listener(&click, window, cx);
                    }
                }
            }
        });
    }

    fn paint_tooltip_listeners(
        &self,
        hitbox: &Hitbox,
        element_state: &mut InteractiveElementState,
        build_tooltip: TooltipBuilder,
        window: &mut Window,
    ) {
        let active_tooltip = element_state.active_tooltip.get_or_insert_with(Default::default).clone();
        let pending_mouse_down =
            element_state.pending_mouse_down.get_or_insert_with(Default::default).clone();
        let check_prepaint: PrepaintHoverCheck = Rc::new({
            let pending = pending_mouse_down.clone();
            let source_bounds = hitbox.bounds;
            move |source_hitbox: Option<HitboxId>, window: &Window| {
                window.hovered.get()
                    && window.pressed_buttons.is_empty()
                    && window.active_drag.is_none()
                    && pending.borrow().is_none()
                    && match source_hitbox {
                        Some(id) => id.is_hovered(window),
                        None => source_bounds.contains(&window.mouse_position()),
                    }
            }
        });
        let check_hovered: Rc<dyn Fn(&Window) -> bool> = Rc::new({
            let hitbox = hitbox.clone();
            move |window: &Window| {
                window.pressed_buttons.is_empty()
                    && window.active_drag.is_none()
                    && pending_mouse_down.borrow().is_none()
                    && hitbox.is_hovered(window)
            }
        });
        let source_hitbox = hitbox.id;
        let tooltip_id = self.tooltip_id;

        let tt_move = active_tooltip.clone();
        window.on_mouse_event(move |_: &MouseMoveEvent, phase, window, cx| {
            handle_tooltip_mouse_move(
                &tt_move,
                source_hitbox,
                &build_tooltip,
                &check_hovered,
                &check_prepaint,
                phase,
                window,
                cx,
            )
        });
        let tt_down = active_tooltip.clone();
        window.on_mouse_event(move |_: &MouseDownEvent, _, window, _| {
            if !tooltip_id.is_some_and(|id| id.is_hovered(window)) {
                clear_active_tooltip(&tt_down, window);
            }
        });
        window.on_mouse_event(move |_: &ScrollWheelEvent, _, window, _| {
            if !tooltip_id.is_some_and(|id| id.is_hovered(window)) {
                clear_active_tooltip(&active_tooltip, window);
            }
        });
    }

    pub(crate) fn paint_keyboard_listeners(&mut self, window: &mut Window) {
        if let Some(context) = self.key_context.clone() {
            window.set_key_context(context);
        }
        for listener in self.key_down_listeners.drain(..) {
            window.on_key_event(move |event: &crate::KeyDownEvent, phase, window, cx| {
                listener(event, phase, window, cx)
            });
        }
        for (action_type, listener) in self.action_listeners.drain(..) {
            window.on_action(action_type, listener);
        }
    }

    pub(crate) fn paint_hover_group_handler(&self, window: &mut Window) {
        if let Some(group_hitbox) =
            self.group_hover_style.as_ref().and_then(|g| window.group_hitboxes.get(&g.group))
        {
            window.on_hover_refresh(group_hitbox, group_hitbox.is_hovered(window));
        }
    }

    pub(crate) fn paint_scroll_listener(&self, hitbox: &Hitbox, style: &Style, window: &mut Window) {
        let Some(scroll_offset) = self.scroll_offset.clone() else { return };
        let (scroll_max, overflow) = (self.scroll_max, style.overflow);
        let (allow_concurrent, restrict_axis) =
            (style.allow_concurrent_scroll, style.restrict_scroll_to_axis);
        let line_height = window.line_height();
        let hitbox = hitbox.clone();
        window.on_mouse_event(move |event: &ScrollWheelEvent, phase, window, _| {
            if phase != DispatchPhase::Bubble
                || window.default_prevented()
                || !hitbox.should_handle_scroll(window)
            {
                return;
            }
            let delta = event.delta.pixel_delta(line_height);
            let axis_delta = |primary, secondary, ov_primary, ov_secondary| {
                if ov_primary != Overflow::Scroll {
                    Pixels::ZERO
                } else if primary != Pixels::ZERO {
                    primary
                } else if !restrict_axis && ov_secondary != Overflow::Scroll {
                    secondary
                } else {
                    Pixels::ZERO
                }
            };
            let mut dx = axis_delta(delta.x, delta.y, overflow.x, overflow.y);
            let mut dy = axis_delta(delta.y, delta.x, overflow.y, overflow.x);
            if !allow_concurrent && dx != Pixels::ZERO && dy != Pixels::ZERO {
                if dx.abs() > dy.abs() {
                    dy = Pixels::ZERO;
                } else {
                    dx = Pixels::ZERO;
                }
            }
            let clamp_axis = |current: Pixels, delta: Pixels, max: Pixels| -> Pixels {
                let current = if current.0.is_finite() { current } else { Pixels::ZERO };
                if !delta.0.is_finite() || delta == Pixels::ZERO {
                    return current;
                }
                let min = if max.0.is_finite() && max.0 > 0.0 {
                    -max
                } else if max.0 == f32::INFINITY {
                    Pixels(f32::NEG_INFINITY)
                } else {
                    Pixels::ZERO
                };
                let next = current + delta;
                if next.0.is_finite() {
                    next.clamp(min, Pixels::ZERO)
                } else if next.0.is_sign_negative() {
                    min
                } else {
                    Pixels::ZERO
                }
            };
            let moved = {
                let mut offset = scroll_offset.borrow_mut();
                let old = *offset;
                offset.x = clamp_axis(offset.x, dx, scroll_max.width);
                offset.y = clamp_axis(offset.y, dy, scroll_max.height);
                *offset != old
            };
            if moved {
                window.prevent_default();
                window.refresh();
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_tooltip_mouse_move(
    active_tooltip: &TooltipState,
    source_hitbox: HitboxId,
    build_tooltip: &TooltipBuilder,
    check_is_hovered: &Rc<dyn Fn(&Window) -> bool>,
    check_prepaint: &PrepaintHoverCheck,
    phase: DispatchPhase,
    window: &mut Window,
    cx: &mut App,
) {
    let (waiting, visible) = match active_tooltip.borrow().as_ref() {
        None => (false, false),
        Some(ActiveTooltip::WaitingForShow { .. }) => (true, false),
        Some(ActiveTooltip::Visible { .. }) => (false, true),
    };
    if visible {
        if !check_is_hovered(window) {
            clear_active_tooltip(active_tooltip, window);
        }
        return;
    }
    if waiting {
        if !check_is_hovered(window) {
            let prev = active_tooltip.borrow_mut().take();
            drop(prev);
        }
        return;
    }
    if !check_is_hovered(window) || !phase.bubble() {
        return;
    }
    let handle = window.window_handle();
    let weak_tooltip = Rc::downgrade(active_tooltip);
    let build_tooltip = build_tooltip.clone();
    let check_prepaint = check_prepaint.clone();
    let task = cx.spawn(async move |cx: &mut AsyncApp| {
        cx.background_executor().timer(TOOLTIP_SHOW_DELAY).await;
        let Some(active_tooltip) = weak_tooltip.upgrade() else { return };
        let _ = handle.update(cx, |_, window, cx| {
            let latest_hitbox = match active_tooltip.borrow().as_ref() {
                Some(ActiveTooltip::WaitingForShow { source_hitbox, .. }) => *source_hitbox,
                _ => return,
            };
            if !check_prepaint(latest_hitbox, window) {
                let prev = active_tooltip.borrow_mut().take();
                drop(prev);
                return;
            }
            let view = build_tooltip(window, cx);
            let state = weak_tooltip.clone();
            let check_visible_and_update: TooltipVisibility =
                Rc::new(move |bounds, source_hitbox, window, _cx| {
                    check_tooltip_visible(&state, &check_prepaint, bounds, source_hitbox, window)
                });
            let tooltip =
                AnyTooltip { view, mouse_position: window.mouse_position(), check_visible_and_update };
            let prev = active_tooltip.borrow_mut().replace(ActiveTooltip::Visible { tooltip });
            drop(prev);
            window.refresh();
        });
    });
    let prev = active_tooltip
        .borrow_mut()
        .replace(ActiveTooltip::WaitingForShow { _task: task, source_hitbox: Some(source_hitbox) });
    drop(prev);
}

fn check_tooltip_visible(
    active_tooltip: &Weak<RefCell<Option<ActiveTooltip>>>,
    check_prepaint: &PrepaintHoverCheck,
    _tooltip_bounds: Bounds<Pixels>,
    source_hitbox: Option<HitboxId>,
    window: &mut Window,
) -> bool {
    let Some(active_tooltip) = active_tooltip.upgrade() else { return false };
    let visible = matches!(active_tooltip.borrow().as_ref(), Some(ActiveTooltip::Visible { .. }));
    if visible && !check_prepaint(source_hitbox, window) {
        let prev = active_tooltip.borrow_mut().take();
        drop(prev);
    }
    active_tooltip.borrow().is_some()
}
