//! A window's winit events, turned into the core's callbacks with GPUI's semantics.

use super::input::{self, ChromeAction, KeyInput, TextRules};
use super::window::WindowInner;
use crate::platform::services::clamp_cancelled_position;
use crate::{
    KeyDownEvent, KeyUpEvent, ModifiersChangedEvent, MouseButton, MouseDownEvent, MouseExitEvent,
    MouseMoveEvent, MouseUpEvent, PlatformInput, PlatformInputHandler, RequestFrameOptions, ScrollWheelEvent,
    point, px,
};
use std::ops::Range;
use std::time::Instant;
use winit::event::{ElementState, Ime, KeyEvent, MouseButton as WinitButton, WindowEvent};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;

impl WindowInner {
    pub fn handle_event(&self, event: WindowEvent) {
        match event {
            WindowEvent::RedrawRequested => {
                let options = {
                    let mut s = self.state.borrow_mut();
                    s.redraw_pending = false;
                    let requested = std::mem::take(&mut s.frame_requested);
                    RequestFrameOptions {
                        require_presentation: !requested || s.full_present,
                        force_render: false,
                    }
                };
                self.draw(options);
            }
            WindowEvent::Resized(_) => {
                self.state.borrow_mut().full_present = true;
                self.track_restore_bounds();
                self.notify_resize();
                self.state.borrow_mut().frame_requested = false;
                self.draw(RequestFrameOptions { require_presentation: true, force_render: false });
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                {
                    let mut s = self.state.borrow_mut();
                    s.scale_factor = scale_factor as f32;
                    s.full_present = true;
                }
                self.notify_resize();
            }
            WindowEvent::Moved(_) => {
                self.track_restore_bounds();
                self.update_frame_interval();
                self.call_cb(|c| &mut c.moved, |cb| cb());
            }
            WindowEvent::CloseRequested => self.request_close(),
            WindowEvent::Focused(active) => {
                self.state.borrow_mut().active = active;
                if !active {
                    self.cancel_presses();
                }
                self.call_cb(|c| &mut c.active_status_change, |cb| cb(active));
            }
            WindowEvent::ThemeChanged(_) => {
                self.call_cb(|c| &mut c.appearance_changed, |cb| cb());
            }
            WindowEvent::CursorEntered { .. } => {
                self.state.borrow_mut().hovered = true;
                self.call_cb(|c| &mut c.hover_status_change, |cb| cb(true));
            }
            WindowEvent::CursorLeft { .. } => {
                let (position, pressed_button, modifiers) = {
                    let mut s = self.state.borrow_mut();
                    s.hovered = false;
                    (s.mouse_position, s.pressed_buttons.first().copied(), s.modifiers)
                };
                self.dispatch(PlatformInput::MouseExited(MouseExitEvent {
                    position,
                    pressed_button,
                    modifiers,
                }));
                self.call_cb(|c| &mut c.hover_status_change, |cb| cb(false));
            }
            WindowEvent::CursorMoved { position, .. } => {
                let scale = self.scale_factor();
                let position = point(px(position.x as f32 / scale), px(position.y as f32 / scale));
                let (dragging, pressed_button, modifiers) = {
                    let mut s = self.state.borrow_mut();
                    s.mouse_position = position;
                    (s.file_drops.is_active(), s.pressed_buttons.first().copied(), s.modifiers)
                };
                let input = if dragging {
                    PlatformInput::FileDrop(crate::FileDropEvent::Pending { position })
                } else {
                    PlatformInput::MouseMove(MouseMoveEvent { position, pressed_button, modifiers })
                };
                self.dispatch(input);
            }
            WindowEvent::MouseInput { state: element, button, .. } => self.mouse_button(element, button),
            WindowEvent::MouseWheel { delta, phase, .. } => {
                let (position, modifiers, scale) = {
                    let s = self.state.borrow();
                    (s.mouse_position, s.modifiers, s.scale_factor)
                };
                self.dispatch(PlatformInput::ScrollWheel(ScrollWheelEvent {
                    position,
                    delta: input::scroll_delta(delta, scale),
                    modifiers,
                    touch_phase: input::touch_phase(phase),
                }));
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                let (modifiers, capslock) = {
                    let mut s = self.state.borrow_mut();
                    s.modifiers = input::modifiers(modifiers.state());
                    (s.modifiers, s.capslock)
                };
                self.dispatch(PlatformInput::ModifiersChanged(ModifiersChangedEvent { modifiers, capslock }));
            }
            WindowEvent::KeyboardInput { event, is_synthetic, .. } if !is_synthetic => self.key(&event),
            WindowEvent::Ime(ime) => self.ime(ime),
            WindowEvent::HoveredFile(p) => self.state.borrow_mut().file_drops.hovered(p),
            WindowEvent::DroppedFile(p) => self.state.borrow_mut().file_drops.dropped(p),
            WindowEvent::HoveredFileCancelled => self.state.borrow_mut().file_drops.cancelled(),
            _ => {}
        }
    }

    pub fn end_batch(&self) {
        let events = {
            let mut s = self.state.borrow_mut();
            s.ime.end_batch();
            let pos = s.mouse_position;
            s.file_drops.flush(pos)
        };
        for event in events {
            self.dispatch(PlatformInput::FileDrop(event));
        }
    }

    fn notify_resize(&self) {
        let (size, scale) = (self.content_size(), self.scale_factor());
        self.call_cb(|c| &mut c.resize, |cb| cb(size, scale));
    }

    pub fn request_close(&self) {
        if self.call_cb(|c| &mut c.should_close, |cb| cb()).unwrap_or(true) {
            self.close();
        }
    }

    fn cancel_presses(&self) {
        let (buttons, pos, modifiers, click_count) = {
            let mut s = self.state.borrow_mut();
            s.chrome.cancel();
            let st = &mut *s;
            let buttons = take_cancelled_buttons(&mut st.pressed_buttons, &mut st.cancelled_buttons);
            (buttons, st.mouse_position, st.modifiers, st.clicks.count.max(1))
        };
        if buttons.is_empty() {
            return;
        }
        let sz = self.content_size();
        let (x, y) = clamp_cancelled_position(pos.x.0, pos.y.0, 0., 0., sz.width.0, sz.height.0);
        let position = point(px(x), px(y));
        for button in buttons {
            self.dispatch(PlatformInput::MouseUp(MouseUpEvent { button, position, modifiers, click_count }));
        }
    }

    fn mouse_button(&self, element: ElementState, button: WinitButton) {
        let Some(button) = input::button(button) else { return };
        let left = button == MouseButton::Left;
        let hit_area =
            || left.then(|| self.call_cb(|c| &mut c.hit_test_window_control, |cb| cb()).flatten()).flatten();
        match element {
            ElementState::Pressed => {
                let area = hit_area();
                let (position, modifiers, click_count) = {
                    let mut s = self.state.borrow_mut();
                    let st = &mut *s;
                    let count =
                        input::record_click(&mut st.clicks, button, st.mouse_position, Instant::now());
                    record_press(&mut st.pressed_buttons, &mut st.cancelled_buttons, button);
                    (st.mouse_position, st.modifiers, count)
                };
                let result = self.dispatch(PlatformInput::MouseDown(MouseDownEvent {
                    button,
                    position,
                    modifiers,
                    click_count,
                    first_mouse: false,
                }));
                if left {
                    let action = self.state.borrow_mut().chrome.press(
                        area,
                        !result.propagate || result.default_prevented,
                        click_count,
                    );
                    self.act(action);
                }
            }
            ElementState::Released => {
                let release = {
                    let mut s = self.state.borrow_mut();
                    let st = &mut *s;
                    consume_release(&mut st.pressed_buttons, &mut st.cancelled_buttons, button)
                        .then(|| (st.mouse_position, st.modifiers, st.clicks.count.max(1)))
                };
                let Some((position, modifiers, click_count)) = release else { return };
                let area = hit_area();
                let result = self.dispatch(PlatformInput::MouseUp(MouseUpEvent {
                    button,
                    position,
                    modifiers,
                    click_count,
                }));
                if left {
                    let action = self.state.borrow_mut().chrome.release(area, !result.propagate);
                    self.act(action);
                }
            }
        }
    }

    fn act(&self, action: ChromeAction) {
        match action {
            ChromeAction::None => {}
            ChromeAction::Drag if self.window.drag_window().is_ok() => {
                self.state.borrow_mut().pressed_buttons.retain(|b| *b != MouseButton::Left);
            }
            ChromeAction::Drag => {}
            ChromeAction::ToggleMaximize => self.window.set_maximized(!self.window.is_maximized()),
            ChromeAction::Minimize => self.window.set_minimized(true),
            ChromeAction::Close => self.request_close(),
        }
    }

    fn key(&self, event: &KeyEvent) {
        let (pressed, unmodified) = (event.state == ElementState::Pressed, event.key_without_modifiers());
        let modifiers = {
            let mut s = self.state.borrow_mut();
            if pressed && input::is_capslock(&event.logical_key) {
                s.capslock = input::toggle(s.capslock);
            }
            s.modifiers
        };
        let keystroke = input::keystroke(
            KeyInput {
                logical: &event.logical_key,
                unmodified: &unmodified,
                physical: event.physical_key,
                text: event.text.as_deref(),
            },
            modifiers,
        );
        if !pressed {
            self.dispatch(PlatformInput::KeyUp(KeyUpEvent { keystroke }));
            return;
        }
        let already_committed = self.state.borrow_mut().ime.on_key_char(keystroke.key_char.as_deref());
        let result = self.dispatch(PlatformInput::KeyDown(KeyDownEvent {
            keystroke: keystroke.clone(),
            is_held: event.repeat,
        }));
        if result.propagate
            && !self.state.borrow().ime.composing
            && !already_committed
            && TextRules::CURRENT.types_text(&keystroke.modifiers)
            && let Some(text) = &keystroke.key_char
        {
            self.with_input_handler(|handler| handler.replace_text_in_range(None, text));
        }
    }

    fn ime(&self, ime: Ime) {
        match ime {
            Ime::Enabled => {}
            Ime::Preedit(text, _) if text.is_empty() => {
                if self.state.borrow_mut().ime.on_preedit(true) {
                    self.with_input_handler(cancel_composition);
                }
            }
            Ime::Preedit(text, cursor) => {
                self.state.borrow_mut().ime.on_preedit(false);
                let selected = cursor.map(|(s, e)| utf16_range(&text, s..e));
                let area = self.with_input_handler(|h| {
                    h.replace_and_mark_text_in_range(None, &text, selected);
                    let range = h.selected_text_range(false)?.range;
                    h.bounds_for_range(range)
                });
                if let Some(Some(bounds)) = area {
                    self.set_ime_area(bounds);
                }
            }
            Ime::Commit(text) => {
                if !self.state.borrow_mut().ime.on_commit(&text) {
                    self.with_input_handler(|h| h.replace_text_in_range(None, &text));
                }
            }
            Ime::Disabled => {
                if self.state.borrow_mut().ime.on_disabled() {
                    self.with_input_handler(cancel_composition);
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct ImeBatchState {
    pub composing: bool,
    ended_composition: bool,
    key_text: Option<String>,
    commit_text: Option<String>,
}

impl ImeBatchState {
    pub fn end_batch(&mut self) {
        (self.ended_composition, self.key_text, self.commit_text) = (false, None, None);
    }
    pub fn on_preedit(&mut self, empty: bool) -> bool {
        if empty {
            let was = std::mem::take(&mut self.composing);
            if was {
                self.ended_composition = true;
            }
            was
        } else {
            self.composing = true;
            self.ended_composition = false;
            false
        }
    }
    pub fn on_disabled(&mut self) -> bool {
        self.ended_composition = false;
        std::mem::take(&mut self.composing)
    }
    pub fn on_key_char(&mut self, text: Option<&str>) -> bool {
        self.ended_composition = false;
        if text.is_some() && self.commit_text.as_deref() == text {
            (self.commit_text, self.key_text) = (None, None);
            true
        } else {
            self.key_text = text.map(str::to_owned);
            false
        }
    }
    pub fn on_commit(&mut self, text: &str) -> bool {
        if std::mem::take(&mut self.composing) | std::mem::take(&mut self.ended_composition) {
            (self.key_text, self.commit_text) = (None, None);
            false
        } else if self.key_text.as_deref() == Some(text) {
            (self.key_text, self.commit_text) = (None, None);
            true
        } else {
            self.commit_text = Some(text.to_owned());
            false
        }
    }
}

pub(crate) fn cancel_composition(handler: &mut dyn PlatformInputHandler) {
    if let Some(marked) = handler.marked_text_range() {
        handler.replace_text_in_range(Some(marked), "");
    }
    handler.unmark_text();
}

pub(crate) fn utf16_range(text: &str, bytes: Range<usize>) -> Range<usize> {
    let units = |end: usize| text.get(..end.min(text.len())).map_or(0, |s| s.encode_utf16().count());
    units(bytes.start)..units(bytes.end)
}

fn record_press(pressed: &mut Vec<MouseButton>, cancelled: &mut Vec<MouseButton>, button: MouseButton) {
    cancelled.retain(|b| *b != button);
    if !pressed.contains(&button) {
        pressed.push(button);
    }
}

fn take_cancelled_buttons(
    pressed: &mut Vec<MouseButton>,
    cancelled: &mut Vec<MouseButton>,
) -> Vec<MouseButton> {
    let buttons = std::mem::take(pressed);
    for &b in &buttons {
        if !cancelled.contains(&b) {
            cancelled.push(b);
        }
    }
    buttons
}

fn consume_release(
    pressed: &mut Vec<MouseButton>,
    cancelled: &mut Vec<MouseButton>,
    button: MouseButton,
) -> bool {
    pressed.retain(|b| *b != button);
    if let Some(ix) = cancelled.iter().position(|b| *b == button) {
        cancelled.remove(ix);
        false
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Field {
        text: String,
        selection: Range<usize>,
        marked: Option<Range<usize>>,
    }

    impl PlatformInputHandler for Field {
        fn selected_text_range(&mut self, _: bool) -> Option<crate::UTF16Selection> {
            Some(crate::UTF16Selection { range: self.selection.clone(), reversed: false })
        }
        fn marked_text_range(&mut self) -> Option<Range<usize>> {
            self.marked.clone()
        }
        fn text_for_range(&mut self, r: Range<usize>, _: &mut Option<Range<usize>>) -> Option<String> {
            self.text.get(r).map(str::to_owned)
        }
        fn replace_text_in_range(&mut self, r: Option<Range<usize>>, text: &str) {
            let r = r.or(self.marked.take()).unwrap_or(self.selection.clone());
            self.text.replace_range(r.clone(), text);
            self.selection = r.start + text.len()..r.start + text.len();
            self.marked = None;
        }
        fn replace_and_mark_text_in_range(
            &mut self,
            r: Option<Range<usize>>,
            text: &str,
            _: Option<Range<usize>>,
        ) {
            let r = r.or(self.marked.clone()).unwrap_or(self.selection.clone());
            self.text.replace_range(r.clone(), text);
            self.marked = Some(r.start..r.start + text.len());
            self.selection = r.start + text.len()..r.start + text.len();
        }
        fn unmark_text(&mut self) {
            self.marked = None;
        }
        fn bounds_for_range(&mut self, _: Range<usize>) -> Option<crate::Bounds<crate::Pixels>> {
            None
        }
        fn character_index_for_point(&mut self, _: crate::Point<crate::Pixels>) -> Option<usize> {
            None
        }
    }

    #[test]
    fn utf16_cancelled_composition_buttons_and_ime_dedup() {
        assert_eq!(utf16_range("abc", 1..2), 1..2);
        assert_eq!(utf16_range("日本😀x", 3..6), 1..2);
        assert_eq!(utf16_range("日本😀x", 6..10), 2..4);
        assert_eq!(utf16_range("ab", 5..9), 2..2);

        let mut field = Field { text: "ab".into(), selection: 2..2, marked: None };
        field.replace_and_mark_text_in_range(None, "ni", Some(2..2));
        assert_eq!((field.text.as_str(), field.marked.clone()), ("abni", Some(2..4)));
        cancel_composition(&mut field);
        assert_eq!((field.text.as_str(), field.marked.clone(), field.selection.clone()), ("ab", None, 2..2));
        cancel_composition(&mut field);
        assert_eq!((field.text.as_str(), field.selection.clone()), ("ab", 2..2));

        let (mut pressed, mut cancelled) = (Vec::new(), Vec::new());
        record_press(&mut pressed, &mut cancelled, MouseButton::Left);
        assert_eq!(take_cancelled_buttons(&mut pressed, &mut cancelled), vec![MouseButton::Left]);
        assert!(!consume_release(&mut pressed, &mut cancelled, MouseButton::Left));
        record_press(&mut pressed, &mut cancelled, MouseButton::Left);
        assert!(consume_release(&mut pressed, &mut cancelled, MouseButton::Left));
        record_press(&mut pressed, &mut cancelled, MouseButton::Right);
        assert_eq!(take_cancelled_buttons(&mut pressed, &mut cancelled), vec![MouseButton::Right]);
        record_press(&mut pressed, &mut cancelled, MouseButton::Right);
        assert!(consume_release(&mut pressed, &mut cancelled, MouseButton::Right));

        // Events: 'P'=preedit, 'E'=empty preedit (clears active), 'e'=duplicate empty preedit,
        // 'K'=key("o"), 'C'=commit("o")
        for (seq, want) in [("KCKC", "oo"), ("CKCK", "oo"), ("PECK", "oo"), ("PEeCK", "oo"), ("PEKC", "o")] {
            let (mut ime, mut typed) = (ImeBatchState::default(), String::new());
            for ev in seq.bytes() {
                match ev {
                    b'P' => assert!(!ime.on_preedit(false)),
                    b'E' => assert!(ime.on_preedit(true)),
                    b'e' => assert!(!ime.on_preedit(true)),
                    b'K' => {
                        if !ime.on_key_char(Some("o")) {
                            typed.push('o');
                        }
                    }
                    b'C' => {
                        if !ime.on_commit("o") {
                            typed.push('o');
                        }
                    }
                    _ => unreachable!(),
                }
            }
            assert_eq!(typed, want, "{seq}");
        }
    }
}
