//! winit keyboard, pointer, cursor, file-drop, and custom caption (`Chrome`) translation to GPUI types.

use crate::platform::services::ClickTracker;
use crate::{
    Capslock, CursorStyle, ExternalPaths, FileDropEvent, Keystroke, Modifiers, MouseButton,
    NavigationDirection, Pixels, Point, ScrollDelta, TouchPhase, WindowControlArea, point, px,
};
use smallvec::SmallVec;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use winit::event::{MouseButton as WinitButton, MouseScrollDelta, TouchPhase as WinitPhase};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::CursorIcon;

pub(crate) const DOUBLE_CLICK_INTERVAL: Duration =
    Duration::from_millis(if cfg!(target_os = "macos") { 500 } else { 400 });
pub(crate) const DOUBLE_CLICK_DISTANCE: f32 = 5.0;
pub(crate) const SCROLL_LINES: f32 = if cfg!(target_os = "macos") { 1.0 } else { 3.0 };

pub(crate) fn modifiers(state: ModifiersState) -> Modifiers {
    Modifiers {
        control: state.control_key(),
        alt: state.alt_key(),
        shift: state.shift_key(),
        platform: state.super_key(),
        function: false,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KeyInput<'a> {
    pub logical: &'a Key,
    pub unmodified: &'a Key,
    pub physical: PhysicalKey,
    pub text: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextRules {
    MacOs,
    Windows,
    Xkb,
}

impl TextRules {
    pub(crate) const CURRENT: Self = if cfg!(target_os = "macos") {
        Self::MacOs
    } else if cfg!(windows) {
        Self::Windows
    } else {
        Self::Xkb
    };

    fn has_key_char(self, m: &Modifiers) -> bool {
        match self {
            Self::MacOs => !m.control && !m.platform,
            Self::Windows => !m.control || m.alt,
            Self::Xkb => !m.control,
        }
    }

    pub(crate) fn types_text(self, m: &Modifiers) -> bool {
        !m.platform
            && !m.function
            && match self {
                Self::MacOs => !m.control,
                Self::Windows => m.control == m.alt,
                Self::Xkb => !m.control && !m.alt,
            }
    }
}

pub(crate) fn keystroke(input: KeyInput<'_>, modifiers: Modifiers) -> Keystroke {
    keystroke_for(TextRules::CURRENT, input, modifiers)
}

fn keystroke_for(rules: TextRules, input: KeyInput<'_>, mut modifiers: Modifiers) -> Keystroke {
    let key = if rules == TextRules::MacOs && modifiers.alt { input.unmodified } else { input.logical };
    let key = key_name(key, input.physical, modifiers.shift);
    if modifiers.shift && key.chars().count() == 1 && key.to_lowercase() == key.to_uppercase() {
        modifiers.shift = false;
    }
    let has_char = rules.has_key_char(&modifiers);
    let key_char = input
        .text
        .filter(|t| has_char && t.chars().next().is_some_and(|c| c as u32 >= 32 && c as u32 != 127))
        .map(str::to_owned);
    Keystroke { modifiers, key, key_char }
}

pub(crate) fn is_capslock(key: &Key) -> bool {
    matches!(key, Key::Named(NamedKey::CapsLock))
}

pub(crate) fn toggle(capslock: Capslock) -> Capslock {
    Capslock { on: !capslock.on }
}

fn key_name(key: &Key, physical: PhysicalKey, shift: bool) -> String {
    match key {
        Key::Named(named) => {
            #[rustfmt::skip]
            let s = match named {
                NamedKey::ArrowLeft => "left", NamedKey::ArrowRight => "right",
                NamedKey::ArrowUp => "up", NamedKey::ArrowDown => "down",
                NamedKey::PageUp => "pageup", NamedKey::PageDown => "pagedown",
                NamedKey::BrowserBack => "back", NamedKey::BrowserForward => "forward",
                NamedKey::Super | NamedKey::Meta => "platform", NamedKey::Fn => "function",
                NamedKey::Control => "control", NamedKey::ContextMenu => "menu",
                other => return format!("{other:?}").to_lowercase(),
            };
            s.into()
        }
        Key::Character(text) => {
            let mut chars = text.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) if c.is_ascii_graphic() => c.to_ascii_lowercase().to_string(),
                _ => ascii_at(physical, shift).map(str::to_owned).unwrap_or_else(|| text.to_lowercase()),
            }
        }
        Key::Dead(c) => ascii_at(physical, shift)
            .map(str::to_owned)
            .or_else(|| c.map(|c| c.to_string()))
            .unwrap_or_else(|| "dead".into()),
        Key::Unidentified(_) => ascii_at(physical, shift).unwrap_or("unidentified").to_owned(),
    }
}

fn ascii_at(physical: PhysicalKey, shift: bool) -> Option<&'static str> {
    let PhysicalKey::Code(code) = physical else { return None };
    let pair = |p: &'static str, s: &'static str| Some(if shift { s } else { p });
    use KeyCode::*;
    #[rustfmt::skip]
    let res = match code {
        KeyA => Some("a"), KeyB => Some("b"), KeyC => Some("c"), KeyD => Some("d"), KeyE => Some("e"),
        KeyF => Some("f"), KeyG => Some("g"), KeyH => Some("h"), KeyI => Some("i"), KeyJ => Some("j"),
        KeyK => Some("k"), KeyL => Some("l"), KeyM => Some("m"), KeyN => Some("n"), KeyO => Some("o"),
        KeyP => Some("p"), KeyQ => Some("q"), KeyR => Some("r"), KeyS => Some("s"), KeyT => Some("t"),
        KeyU => Some("u"), KeyV => Some("v"), KeyW => Some("w"), KeyX => Some("x"), KeyY => Some("y"),
        KeyZ => Some("z"),
        Digit0 => pair("0", ")"), Digit1 => pair("1", "!"), Digit2 => pair("2", "@"), Digit3 => pair("3", "#"),
        Digit4 => pair("4", "$"), Digit5 => pair("5", "%"), Digit6 => pair("6", "^"), Digit7 => pair("7", "&"),
        Digit8 => pair("8", "*"), Digit9 => pair("9", "("),
        Minus => pair("-", "_"), Equal => pair("=", "+"), BracketLeft => pair("[", "{"),
        BracketRight => pair("]", "}"), Backslash => pair("\\", "|"), Semicolon => pair(";", ":"),
        Quote => pair("'", "\""), Backquote => pair("`", "~"), Comma => pair(",", "<"),
        Period => pair(".", ">"), Slash => pair("/", "?"),
        _ => None,
    };
    res
}

pub(crate) fn button(button: WinitButton) -> Option<MouseButton> {
    Some(match button {
        WinitButton::Left => MouseButton::Left,
        WinitButton::Right => MouseButton::Right,
        WinitButton::Middle => MouseButton::Middle,
        WinitButton::Back => MouseButton::Navigate(NavigationDirection::Back),
        WinitButton::Forward => MouseButton::Navigate(NavigationDirection::Forward),
        WinitButton::Other(_) => return None,
    })
}

pub(crate) fn record_click(
    clicks: &mut ClickTracker,
    btn: MouseButton,
    pos: Point<Pixels>,
    now: Instant,
) -> usize {
    clicks.press(
        btn,
        pos.x.0,
        pos.y.0,
        now,
        DOUBLE_CLICK_INTERVAL,
        DOUBLE_CLICK_DISTANCE,
        DOUBLE_CLICK_DISTANCE,
    )
}

pub(crate) fn scroll_delta(delta: MouseScrollDelta, scale: f32) -> ScrollDelta {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => ScrollDelta::Lines(point(x * SCROLL_LINES, y * SCROLL_LINES)),
        MouseScrollDelta::PixelDelta(p) => {
            ScrollDelta::Pixels(point(px(p.x as f32 / scale), px(p.y as f32 / scale)))
        }
    }
}

pub(crate) fn touch_phase(phase: WinitPhase) -> TouchPhase {
    match phase {
        WinitPhase::Started => TouchPhase::Started,
        WinitPhase::Moved => TouchPhase::Moved,
        WinitPhase::Ended | WinitPhase::Cancelled => TouchPhase::Ended,
    }
}

pub(crate) fn cursor_icon(style: CursorStyle) -> Option<CursorIcon> {
    use CursorStyle::*;
    #[rustfmt::skip]
    let icon = match style {
        Arrow => CursorIcon::Default, IBeam => CursorIcon::Text, Crosshair => CursorIcon::Crosshair,
        ClosedHand => CursorIcon::Grabbing, OpenHand => CursorIcon::Grab, PointingHand => CursorIcon::Pointer,
        ResizeLeft => CursorIcon::WResize, ResizeRight => CursorIcon::EResize,
        ResizeLeftRight => CursorIcon::EwResize, ResizeUp => CursorIcon::NResize,
        ResizeDown => CursorIcon::SResize, ResizeUpDown => CursorIcon::NsResize,
        ResizeUpLeftDownRight => CursorIcon::NwseResize, ResizeUpRightDownLeft => CursorIcon::NeswResize,
        ResizeColumn => CursorIcon::ColResize, ResizeRow => CursorIcon::RowResize,
        IBeamCursorForVerticalLayout => CursorIcon::VerticalText,
        OperationNotAllowed => CursorIcon::NotAllowed, DragLink => CursorIcon::Alias,
        DragCopy => CursorIcon::Copy, ContextualMenu => CursorIcon::ContextMenu,
        None => return Option::None,
    };
    Some(icon)
}

#[derive(Debug, Default)]
pub(crate) struct FileDropTracker {
    hovered: SmallVec<[PathBuf; 2]>,
    dropped: SmallVec<[PathBuf; 2]>,
    active: bool,
    cancelled: bool,
}

impl FileDropTracker {
    pub fn hovered(&mut self, path: PathBuf) {
        self.hovered.push(path);
    }
    pub fn dropped(&mut self, path: PathBuf) {
        self.dropped.push(path);
    }
    pub fn cancelled(&mut self) {
        self.hovered.clear();
        self.cancelled = true;
    }
    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn flush(&mut self, position: Point<Pixels>) -> SmallVec<[FileDropEvent; 2]> {
        let mut events = SmallVec::new();
        if !self.dropped.is_empty() {
            if !self.active {
                let paths = ExternalPaths(std::mem::take(&mut self.dropped));
                events.push(FileDropEvent::Entered { position, paths });
            }
            self.dropped.clear();
            self.hovered.clear();
            events.push(FileDropEvent::Submit { position });
            self.active = false;
            self.cancelled = false;
            return events;
        }
        if std::mem::take(&mut self.cancelled) {
            if self.active {
                events.push(FileDropEvent::Exited);
            }
            self.active = false;
        }
        if !self.hovered.is_empty() {
            let paths = ExternalPaths(std::mem::take(&mut self.hovered));
            events.push(FileDropEvent::Entered { position, paths });
            self.active = true;
        }
        events
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChromeAction {
    None,
    Drag,
    ToggleMaximize,
    Minimize,
    Close,
}

#[derive(Debug, Default)]
pub(crate) struct Chrome {
    armed: Option<WindowControlArea>,
}

impl Chrome {
    pub fn press(&mut self, area: Option<WindowControlArea>, handled: bool, clicks: usize) -> ChromeAction {
        self.armed = None;
        if handled {
            return ChromeAction::None;
        }
        match area {
            Some(WindowControlArea::Drag) if clicks == 2 => ChromeAction::ToggleMaximize,
            Some(WindowControlArea::Drag) => ChromeAction::Drag,
            Some(btn) => {
                self.armed = Some(btn);
                ChromeAction::None
            }
            None => ChromeAction::None,
        }
    }

    pub fn cancel(&mut self) {
        self.armed = None;
    }

    pub fn release(&mut self, area: Option<WindowControlArea>, handled: bool) -> ChromeAction {
        let armed = self.armed.take();
        if handled || armed != area {
            return ChromeAction::None;
        }
        match armed {
            Some(WindowControlArea::Min) => ChromeAction::Minimize,
            Some(WindowControlArea::Max) => ChromeAction::ToggleMaximize,
            Some(WindowControlArea::Close) => ChromeAction::Close,
            _ => ChromeAction::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalPosition;
    use winit::keyboard::SmolStr;

    fn ch(s: &str) -> Key {
        Key::Character(SmolStr::new(s))
    }

    fn make_key(
        rules: TextRules,
        l: Key,
        u: Key,
        code: KeyCode,
        text: Option<&str>,
        mods: &str,
    ) -> Keystroke {
        let m = Modifiers {
            control: mods.contains("ctrl"),
            alt: mods.contains("alt"),
            shift: mods.contains("shift"),
            platform: mods.contains("cmd"),
            function: false,
        };
        keystroke_for(
            rules,
            KeyInput { logical: &l, unmodified: &u, physical: PhysicalKey::Code(code), text },
            m,
        )
    }

    fn typed(rules: TextRules, l: &str, u: &str, code: KeyCode, text: &str, mods: &str) -> Option<String> {
        let k = make_key(rules, ch(l), ch(u), code, Some(text), mods);
        k.key_char.filter(|_| rules.types_text(&k.modifiers))
    }

    #[test]
    fn keystrokes_named_keys_and_non_ascii_layouts() {
        let cur = TextRules::CURRENT;
        #[rustfmt::skip]
        let char_cases = [
            ("a", "a", KeyCode::KeyA, Some("a"), "", "a", Some("a")),
            ("A", "a", KeyCode::KeyA, Some("A"), "shift", "shift-a", Some("A")),
            ("!", "1", KeyCode::Digit1, Some("!"), "shift", "!", Some("!")),
            ("k", "k", KeyCode::KeyK, Some("k"), "ctrl", "ctrl-k", None),
            ("ф", "ф", KeyCode::KeyA, Some("ф"), "ctrl", "ctrl-a", None),
            ("ф", "ф", KeyCode::KeyA, Some("ф"), "", "a", Some("ф")),
            ("É", "é", KeyCode::IntlBackslash, Some("É"), "shift", "shift-é", Some("É")),
        ];
        for (l, u, code, txt, mods, want, kc) in char_cases {
            let k = make_key(cur, ch(l), ch(u), code, txt, mods);
            assert_eq!((k.unparse(), k.key_char.as_deref()), (want.into(), kc));
        }
        assert!(
            make_key(cur, ch(","), ch(","), KeyCode::Comma, Some(","), "ctrl").should_match(
                &crate::KeybindingKeystroke::from_keystroke(Keystroke::parse("ctrl-,").unwrap())
            )
        );

        #[rustfmt::skip]
        let named_cases = [
            (NamedKey::Escape, Some("\u{1b}"), "", "escape", None), (NamedKey::Enter, Some("\r"), "", "enter", None),
            (NamedKey::Tab, Some("\t"), "shift", "shift-tab", None), (NamedKey::F11, None, "", "f11", None),
            (NamedKey::ArrowLeft, None, "alt", "alt-left", None), (NamedKey::ArrowUp, None, "", "up", None),
            (NamedKey::PageUp, None, "", "pageup", None), (NamedKey::PageDown, None, "", "pagedown", None),
            (NamedKey::Backspace, Some("\u{8}"), "", "backspace", None), (NamedKey::Delete, Some("\u{7f}"), "", "delete", None),
            (NamedKey::Home, None, "", "home", None), (NamedKey::Space, Some(" "), "", "space", Some(" ")),
        ];
        for (key, text, mods, want, kc) in named_cases {
            let k = make_key(cur, Key::Named(key), Key::Named(key), KeyCode::Escape, text, mods);
            assert!(
                k.unparse() == want
                    && k.key_char.as_deref() == kc
                    && Keystroke::parse(want).unwrap().key == k.key
            );
        }
        assert_eq!(
            make_key(
                cur,
                Key::Named(NamedKey::Super),
                Key::Named(NamedKey::Super),
                KeyCode::SuperLeft,
                None,
                "cmd"
            )
            .key,
            "platform"
        );
        let m = modifiers(ModifiersState::SHIFT | ModifiersState::SUPER);
        assert!(m.shift && m.platform && !m.control && !m.alt);
        assert!(
            is_capslock(&Key::Named(NamedKey::CapsLock))
                && !is_capslock(&ch("a"))
                && toggle(Capslock { on: false }).on
        );

        use TextRules::*;
        let opt_s = make_key(MacOs, ch("ß"), ch("s"), KeyCode::KeyS, Some("ß"), "alt");
        assert_eq!((opt_s.unparse(), opt_s.key_char.as_deref()), ("alt-s".into(), Some("ß")));
        #[rustfmt::skip]
        let rule_cases = [
            (MacOs, "ß", "s", KeyCode::KeyS, "ß", "alt", Some("ß")), (MacOs, "€", "2", KeyCode::Digit2, "€", "alt shift", Some("€")),
            (MacOs, "a", "a", KeyCode::KeyA, "a", "", Some("a")), (MacOs, "s", "s", KeyCode::KeyS, "s", "cmd", None),
            (MacOs, "ß", "s", KeyCode::KeyS, "ß", "cmd alt", None), (MacOs, "s", "s", KeyCode::KeyS, "s", "ctrl", None),
            (MacOs, "ß", "s", KeyCode::KeyS, "ß", "ctrl alt", None), (Windows, "€", "e", KeyCode::KeyE, "€", "ctrl alt", Some("€")),
            (Windows, "@", "q", KeyCode::KeyQ, "@", "ctrl alt", Some("@")), (Xkb, "€", "e", KeyCode::KeyE, "€", "", Some("€")),
            (Xkb, "{", "7", KeyCode::Digit7, "{", "", Some("{")), (Xkb, "k", "k", KeyCode::KeyK, "k", "ctrl alt", None),
        ];
        for (r, l, u, c, t, m, want) in rule_cases {
            assert_eq!(typed(r, l, u, c, t, m).as_deref(), want);
        }
        for r in [Windows, Xkb] {
            assert!(
                ["alt", "ctrl", "ctrl shift", "cmd"].iter().all(|m| typed(
                    r,
                    "k",
                    "k",
                    KeyCode::KeyK,
                    "k",
                    m
                )
                .is_none())
            );
            assert_eq!(typed(r, "A", "a", KeyCode::KeyA, "A", "shift").as_deref(), Some("A"));
        }
    }

    #[test]
    fn pointer_wheel_file_drops_and_chrome() {
        assert!(
            matches!(scroll_delta(MouseScrollDelta::LineDelta(0., -1.), 1.5), ScrollDelta::Lines(p) if (p.x, p.y) == (0., -SCROLL_LINES))
        );
        assert!(
            matches!(scroll_delta(MouseScrollDelta::PixelDelta(PhysicalPosition::new(3., 30.)), 1.5), ScrollDelta::Pixels(p) if (p.x, p.y) == (px(2.), px(20.)))
        );
        assert!(matches!(touch_phase(WinitPhase::Cancelled), TouchPhase::Ended));
        assert!(
            button(WinitButton::Back) == Some(MouseButton::Navigate(NavigationDirection::Back))
                && button(WinitButton::Other(9)).is_none()
        );
        assert!(
            cursor_icon(CursorStyle::IBeam) == Some(CursorIcon::Text)
                && cursor_icon(CursorStyle::ResizeUpLeftDownRight) == Some(CursorIcon::NwseResize)
                && cursor_icon(CursorStyle::None).is_none()
        );

        let (mut drops, at) = (FileDropTracker::default(), point(px(5.), px(6.)));
        drops.hovered("a.png".into());
        drops.hovered("b.png".into());
        assert!(
            matches!(&drops.flush(at)[..], [FileDropEvent::Entered { paths, .. }] if paths.paths().len() == 2)
                && drops.is_active()
        );
        drops.dropped("a.png".into());
        assert!(matches!(&drops.flush(at)[..], [FileDropEvent::Submit { .. }]) && !drops.is_active());
        drops.dropped("c.png".into());
        assert!(matches!(
            &drops.flush(at)[..],
            [FileDropEvent::Entered { .. }, FileDropEvent::Submit { .. }]
        ));
        drops.hovered("d.png".into());
        drops.flush(at);
        drops.cancelled();
        assert!(matches!(&drops.flush(at)[..], [FileDropEvent::Exited]) && drops.flush(at).is_empty());

        use WindowControlArea::*;
        let mut chrome = Chrome::default();
        assert!(
            chrome.press(Some(Drag), false, 1) == ChromeAction::Drag
                && chrome.press(Some(Drag), false, 2) == ChromeAction::ToggleMaximize
                && chrome.press(Some(Drag), true, 1) == ChromeAction::None
                && chrome.press(None, false, 1) == ChromeAction::None
        );
        for (area, want) in
            [(Close, ChromeAction::Close), (Min, ChromeAction::Minimize), (Max, ChromeAction::ToggleMaximize)]
        {
            assert!(
                chrome.press(Some(area), false, 1) == ChromeAction::None
                    && chrome.release(Some(area), false) == want
            );
        }
        for (ph, area, rh, cancel) in [
            (false, Min, false, false),
            (true, Close, false, false),
            (false, Close, true, false),
            (false, Close, false, true),
        ] {
            chrome.press(Some(Close), ph, 1);
            if cancel {
                chrome.cancel();
            }
            assert_eq!(chrome.release(Some(area), rh), ChromeAction::None);
        }
    }
}
