//! Input dispatch, in the order of GPUI 0.2.2's `window.rs`. Owner tag: `"window"`.
//!
//! Mouse events hit-test against the rendered frame and run capture (paint order) then bubble (reverse
//! paint order), honouring `stop_propagation` and `prevent_default`. Key events walk the focus path:
//! keymap bindings first (global/window capture, window/global bubble), then key listeners, then text
//! input when unhandled on a platform without OS text input.

use std::any::Any;

use crate::{
    Action, AnyDrag, App, Bounds, DispatchEventResult, DispatchPhase, ExternalPaths, FileDropEvent,
    KeyDownEvent, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels,
    PlatformInput, Point, ScrollWheelEvent, Window, WindowControlArea,
    window::{AnyMouseListener, DispatchNodeId, MouseDownEntry, MouseMoveEntry},
};

fn walk_path(
    path: &[DispatchNodeId],
    phase: DispatchPhase,
    mut f: impl FnMut(DispatchNodeId) -> bool,
) -> bool {
    match phase {
        DispatchPhase::Capture => path.iter().all(|&id| f(id)),
        DispatchPhase::Bubble => path.iter().rev().all(|&id| f(id)),
    }
}

fn pointer_position(event: &PlatformInput) -> Option<Point<Pixels>> {
    match event {
        PlatformInput::MouseMove(e) => Some(e.position),
        PlatformInput::MouseDown(e) => Some(e.position),
        PlatformInput::MouseUp(e) => Some(e.position),
        PlatformInput::ScrollWheel(e) => Some(e.position),
        _ => None,
    }
}

impl Window {
    fn sync_pressed_button(&mut self, button: Option<MouseButton>) {
        match button {
            Some(btn) if !self.pressed_buttons.contains(&btn) => self.pressed_buttons.push(btn),
            Some(_) => {}
            None => self.pressed_buttons.clear(),
        }
    }

    /// The `on_input` callback: updates mouse/modifier state, translates file drops, then dispatches.
    pub(crate) fn dispatch_event(&mut self, event: PlatformInput, cx: &mut App) -> DispatchEventResult {
        cx.propagate_event = true;
        self.default_prevented = false;

        match &event {
            PlatformInput::MouseMove(e) => {
                self.mouse_position = e.position;
                self.modifiers = e.modifiers;
                self.sync_pressed_button(e.pressed_button);
            }
            PlatformInput::MouseDown(e) => {
                self.mouse_position = e.position;
                self.modifiers = e.modifiers;
                self.sync_pressed_button(Some(e.button));
            }
            PlatformInput::MouseUp(e) => {
                self.mouse_position = e.position;
                self.modifiers = e.modifiers;
                self.pressed_buttons.retain(|b| *b != e.button);
            }
            PlatformInput::MouseExited(e) => {
                self.modifiers = e.modifiers;
                self.sync_pressed_button(e.pressed_button);
            }
            PlatformInput::ModifiersChanged(e) => self.modifiers = e.modifiers,
            PlatformInput::ScrollWheel(e) => {
                self.mouse_position = e.position;
                self.modifiers = e.modifiers;
            }
            PlatformInput::FileDrop(_) | PlatformInput::KeyDown(_) | PlatformInput::KeyUp(_) => {}
        }
        let event = match event {
            PlatformInput::FileDrop(e) => self.translate_file_drop(e, cx),
            other => other,
        };

        let viewport = Bounds { origin: Point::default(), size: self.viewport_size };
        if pointer_position(&event).is_some_and(|pos| viewport.contains(&pos)) {
            self.hovered.set(true);
        }

        if let Some(mouse_event) = event.mouse_event() {
            self.dispatch_mouse_event(mouse_event, cx);
        } else if let Some(key_event) = event.keyboard_event() {
            self.dispatch_key_event(key_event, cx);
            if let PlatformInput::KeyDown(key_down) = &event
                && cx.propagate_event
                && self.platform_window.inserts_key_text()
            {
                self.insert_text_for_key(key_down, cx);
            }
        }

        DispatchEventResult { propagate: cx.propagate_event, default_prevented: self.default_prevented }
    }

    /// Translates a file drop into an active `ExternalPaths` drag and corresponding mouse events.
    fn translate_file_drop(&mut self, event: FileDropEvent, cx: &mut App) -> PlatformInput {
        let drag_move = |position| {
            PlatformInput::MouseMove(MouseMoveEvent {
                position,
                pressed_button: Some(MouseButton::Left),
                modifiers: Modifiers::default(),
            })
        };
        match event {
            FileDropEvent::Entered { position, paths } => {
                self.mouse_position = position;
                self.active_drag.get_or_insert_with(|| AnyDrag::new(paths));
                drag_move(position)
            }
            FileDropEvent::Pending { position } => {
                self.mouse_position = position;
                drag_move(position)
            }
            FileDropEvent::Submit { position } => {
                cx.activate(true);
                self.mouse_position = position;
                PlatformInput::MouseUp(MouseUpEvent {
                    button: MouseButton::Left,
                    position,
                    modifiers: Modifiers::default(),
                    click_count: 1,
                })
            }
            FileDropEvent::Exited => {
                self.active_drag = None;
                self.pressed_buttons.clear();
                if self.hovered.get() {
                    self.on_hover_status_change(false, cx);
                    cx.propagate_event = true;
                }
                PlatformInput::FileDrop(FileDropEvent::Exited)
            }
        }
    }

    /// Dispatches a mouse event to the rendered frame's matching listener bucket.
    pub(crate) fn dispatch_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        let hit_test = self.hit_test_mouse(&self.rendered_frame);
        if hit_test != self.mouse_hit_test {
            self.mouse_hit_test = hit_test;
            self.reset_cursor_style(cx);
        }

        // Take the listener bucket out for dispatch (listeners receive `&mut Window`) and restore it.
        if event.is::<MouseDownEvent>() {
            let mut list = std::mem::take(&mut self.rendered_frame.mouse_down_listeners);
            self.run_mouse_phases(&mut list, cx, |entry, phase, w, cx| match (phase, entry) {
                (DispatchPhase::Bubble, MouseDownEntry::Focus { hitbox_id, focus_handle }) => {
                    if hitbox_id.is_hovered(w) && !w.default_prevented() {
                        w.focus(focus_handle);
                        w.prevent_default();
                    }
                }
                (_, MouseDownEntry::Boxed(f)) => f(event, phase, w, cx),
                _ => {}
            });
            self.rendered_frame.mouse_down_listeners = list;
        } else if event.is::<MouseMoveEvent>() {
            let mut list = std::mem::take(&mut self.rendered_frame.mouse_move_listeners);
            self.run_mouse_phases(&mut list, cx, |entry, phase, w, cx| match (phase, entry) {
                (DispatchPhase::Capture, MouseMoveEntry::HoverRefresh { hitbox_id, was_hovered }) => {
                    if hitbox_id.is_hovered(w) != *was_hovered {
                        w.refresh();
                    }
                }
                (_, MouseMoveEntry::Boxed(f)) => f(event, phase, w, cx),
                _ => {}
            });
            self.rendered_frame.mouse_move_listeners = list;
        } else {
            let slot: fn(&mut crate::window::Frame) -> &mut Vec<AnyMouseListener> =
                if event.is::<MouseUpEvent>() {
                    |f| &mut f.mouse_up_listeners
                } else if event.is::<ScrollWheelEvent>() {
                    |f| &mut f.scroll_wheel_listeners
                } else {
                    |f| &mut f.other_mouse_listeners
                };
            let mut list = std::mem::take(slot(&mut self.rendered_frame));
            self.run_mouse_phases(&mut list, cx, |f: &mut AnyMouseListener, phase, w, cx| {
                f(event, phase, w, cx)
            });
            *slot(&mut self.rendered_frame) = list;
        }

        if self.active_drag.is_some() {
            if event.is::<MouseMoveEvent>() {
                self.refresh();
            } else if event.is::<MouseUpEvent>() {
                self.active_drag = None;
                self.refresh();
            }
        }
    }

    fn run_mouse_phases<T>(
        &mut self,
        list: &mut [T],
        cx: &mut App,
        mut run: impl FnMut(&mut T, DispatchPhase, &mut Window, &mut App),
    ) {
        for entry in list.iter_mut() {
            run(entry, DispatchPhase::Capture, self, cx);
            if !cx.propagate_event {
                return;
            }
        }
        for entry in list.iter_mut().rev() {
            run(entry, DispatchPhase::Bubble, self, cx);
            if !cx.propagate_event {
                return;
            }
        }
    }

    fn focus_node(&self) -> Option<DispatchNodeId> {
        let tree = &self.rendered_frame.dispatch_tree;
        self.focus.and_then(|id| tree.focusable_node_id(id)).or_else(|| tree.root_node_id())
    }

    /// Dispatches a key event: bindings first, then key listeners (draws first if dirty).
    pub(crate) fn dispatch_key_event(&mut self, event: &dyn Any, cx: &mut App) {
        if self.dirty.get() {
            self.draw(cx);
        }
        let Some(node) = self.focus_node() else { return };
        if let Some(key_down) = event.downcast_ref::<KeyDownEvent>() {
            cx.propagate_event = true;
            if self.dispatch_keystroke_bindings(&key_down.keystroke, cx) {
                return;
            }
        }
        let path = self.rendered_frame.dispatch_tree.dispatch_path(node);
        for phase in [DispatchPhase::Capture, DispatchPhase::Bubble] {
            if !walk_path(&path, phase, |id| {
                for listener in self.rendered_frame.dispatch_tree.node(id).key_listeners.clone() {
                    listener(event, phase, self, cx);
                    if !cx.propagate_event {
                        return false;
                    }
                }
                true
            }) {
                return;
            }
        }
    }

    /// Matches `keystroke` under the focus path's contexts and dispatches bound actions until handled.
    pub(crate) fn dispatch_keystroke_bindings(&mut self, keystroke: &Keystroke, cx: &mut App) -> bool {
        let Some(node) = self.focus_node() else { return false };
        let path = self.rendered_frame.dispatch_tree.dispatch_path(node);
        let matched = self.rendered_frame.dispatch_tree.bindings_for_input(keystroke, &path);
        for action in matched.bindings {
            self.dispatch_action_on_node(node, action.as_ref(), cx);
            if !cx.propagate_event {
                return true;
            }
        }
        false
    }

    /// Sends unhandled key text to the focused input handler (for platforms without OS text input).
    pub(crate) fn insert_text_for_key(&mut self, event: &KeyDownEvent, cx: &mut App) {
        let m = event.keystroke.modifiers;
        if m.control || m.alt || m.platform || m.function {
            return;
        }
        let Some(text) = event.keystroke.key_char.as_deref() else { return };
        let Some(handler) = self.input_handler.clone() else { return };
        handler.0.borrow_mut().replace_text_in_range(None, text, self, cx);
        cx.propagate_event = false;
    }

    /// Dispatches `action` from the focused element (or root) after current effects.
    pub fn dispatch_action(&mut self, action: Box<dyn Action>, cx: &mut App) {
        let focus = self.focused_id(cx);
        let handle = self.handle;
        cx.defer(move |cx| {
            let _ = handle.update(cx, |_, window, cx| {
                let tree = &window.rendered_frame.dispatch_tree;
                if let Some(node) =
                    focus.and_then(|id| tree.focusable_node_id(id)).or_else(|| tree.root_node_id())
                {
                    window.dispatch_action_on_node(node, action.as_ref(), cx);
                }
            });
        });
    }

    /// GPUI's `dispatch_action_on_node`: global capture, window capture, window bubble, global bubble.
    pub(crate) fn dispatch_action_on_node(
        &mut self,
        node: DispatchNodeId,
        action: &dyn Action,
        cx: &mut App,
    ) {
        let path = self.rendered_frame.dispatch_tree.dispatch_path(node);
        let action_type = action.as_any().type_id();
        let dispatch_global = |phase: DispatchPhase, cx: &mut App| -> bool {
            let Some(listeners) = cx.global_action_listeners.get(&action_type).cloned() else {
                return true;
            };
            let run = |listener: &crate::app::GlobalActionListener, cx: &mut App| {
                if phase == DispatchPhase::Bubble {
                    cx.propagate_event = false;
                }
                listener(action.as_any(), phase, cx);
                cx.propagate_event
            };
            match phase {
                DispatchPhase::Capture => listeners.iter().all(|l| run(l, cx)),
                DispatchPhase::Bubble => listeners.iter().rev().all(|l| run(l, cx)),
            }
        };

        cx.propagate_event = true;
        if !dispatch_global(DispatchPhase::Capture, cx) {
            return;
        }
        for phase in [DispatchPhase::Capture, DispatchPhase::Bubble] {
            if !walk_path(&path, phase, |id| {
                for listener in self.rendered_frame.dispatch_tree.node(id).action_listeners.clone() {
                    if listener.action_type == action_type {
                        if phase == DispatchPhase::Bubble {
                            cx.propagate_event = false;
                        }
                        (listener.listener)(action.as_any(), phase, self, cx);
                        if !cx.propagate_event {
                            return false;
                        }
                    }
                }
                true
            }) {
                return;
            }
        }
        let _ = dispatch_global(DispatchPhase::Bubble, cx);
    }

    /// Leaving the window clears hover via a synthetic mouse-move with an empty hit test.
    pub(crate) fn on_hover_status_change(&mut self, hovered: bool, cx: &mut App) {
        if self.hovered.replace(hovered) == hovered {
            return;
        }
        if !hovered {
            let event = MouseMoveEvent {
                position: self.mouse_position,
                pressed_button: self.pressed_buttons.first().copied(),
                modifiers: self.modifiers,
            };
            cx.propagate_event = true;
            self.dispatch_mouse_event(&event, cx);
        }
        self.refresh();
    }

    /// Returns the non-occluded window control area under the mouse in the rendered frame.
    pub fn hit_test_window_control(&self) -> Option<WindowControlArea> {
        let hit_test = self.rendered_frame.hit_test(self.mouse_position);
        self.rendered_frame
            .window_control_hitboxes
            .iter()
            .find(|c| hit_test.ids.contains(&c.hitbox.id))
            .map(|c| c.area)
    }
}

impl AnyDrag {
    pub(crate) fn new(paths: ExternalPaths) -> Self {
        Self { value: std::sync::Arc::new(paths), value_type: std::any::TypeId::of::<ExternalPaths>() }
    }
}
