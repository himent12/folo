// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/{events.rs, keyboard.rs}
//! Win32 keyboard, dead-key, and IME handling with GPUI's semantics.

use super::util::*;
use super::window::{WindowInner, WindowState};
use crate::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::UI::Input::Ime::*;
use ::windows::Win32::UI::Input::KeyboardAndMouse::*;
use ::windows::Win32::UI::WindowsAndMessaging::*;

struct Imc(HWND, HIMC);
impl Imc {
    fn get(hwnd: HWND) -> Self {
        // SAFETY: acquires our window's input context; released in Drop.
        Self(hwnd, unsafe { ImmGetContext(hwnd) })
    }
}
impl Drop for Imc {
    fn drop(&mut self) {
        // SAFETY: releases the context acquired by `Imc::get`.
        let _ = unsafe { ImmReleaseContext(self.0, self.1) };
    }
}

impl WindowInner {
    fn make_key_event(
        &self,
        hwnd: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
        down: bool,
    ) -> Option<PlatformInput> {
        let mut state = self.state.borrow_mut();
        key_event(hwnd, wparam, lparam, &mut state, |keystroke| {
            if down {
                PlatformInput::KeyDown(KeyDownEvent { keystroke, is_held: lparam.0 & (1 << 30) != 0 })
            } else {
                PlatformInput::KeyUp(KeyUpEvent { keystroke })
            }
        })
    }

    pub(crate) fn handle_key_down(
        &self,
        hwnd: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
        sys: bool,
    ) -> Option<isize> {
        let Some(input) = self.make_key_event(hwnd, wparam, lparam, true) else {
            return (!sys).then_some(1);
        };
        if !sys && self.with_input_handler(|h| h.marked_text_range()).flatten().is_some() {
            translate_message(hwnd, wparam, lparam);
            return Some(0);
        }
        match self.dispatch_input(input) {
            Some(r) if !r.propagate => {
                if sys {
                    self.state.borrow_mut().system_key_handled = true;
                }
                Some(0)
            }
            Some(_) if !sys => {
                translate_message(hwnd, wparam, lparam);
                Some(1)
            }
            None if !sys => Some(1),
            _ => None,
        }
    }

    pub(crate) fn handle_key_up(
        &self,
        hwnd: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
        sys: bool,
    ) -> Option<isize> {
        let Some(input) = self.make_key_event(hwnd, wparam, lparam, false) else {
            return (!sys).then_some(1);
        };
        let res = self.dispatch_input(input);
        if sys { res.map(|_| 0) } else { Some(if res.is_some_and(|r| !r.propagate) { 0 } else { 1 }) }
    }

    pub(crate) fn handle_char(&self, wparam: WPARAM) -> Option<isize> {
        let text = parse_char(&mut self.state.borrow_mut(), wparam)?;
        self.with_input_handler(|h| h.replace_text_in_range(None, &text));
        Some(0)
    }

    pub(crate) fn handle_dead_char(&self, wparam: WPARAM) -> Option<isize> {
        let ch = char::from_u32(wparam.0 as u32)?.to_string();
        self.with_input_handler(|h| h.replace_and_mark_text_in_range(None, &ch, None));
        None
    }

    pub(crate) fn handle_system_command(&self, wparam: WPARAM) -> Option<isize> {
        if let Some(handled) = self.offscreen_system_command(wparam.0 as u32) {
            return Some(handled);
        }
        (wparam.0 == SC_KEYMENU as usize && std::mem::take(&mut self.state.borrow_mut().system_key_handled))
            .then_some(0)
    }

    fn caret_position(&self) -> Option<POINT> {
        let (given, scale) = {
            let state = self.state.borrow();
            (state.ime_position, state.scale_factor)
        };
        let bounds = given.or_else(|| {
            self.with_input_handler(|h| {
                let range = h.selected_text_range(false)?.range;
                h.bounds_for_range(range)
            })
            .flatten()
        })?;
        Some(POINT {
            x: (bounds.origin.x.0 * scale) as i32,
            y: (bounds.origin.y.0 * scale) as i32 + ((bounds.size.height.0 * scale) as i32 / 2),
        })
    }

    pub(crate) fn handle_ime_position(&self, hwnd: HWND) -> Option<isize> {
        let caret = self.caret_position();
        let imc = Imc::get(hwnd);
        if let Some(caret) = caret {
            let comp = COMPOSITIONFORM { dwStyle: CFS_POINT, ptCurrentPos: caret, ..Default::default() };
            let cand = CANDIDATEFORM { dwStyle: CFS_CANDIDATEPOS, ptCurrentPos: caret, ..Default::default() };
            // SAFETY: valid input context owned by `imc`.
            unsafe {
                let _ = ImmSetCompositionWindow(imc.1, &comp);
                let _ = ImmSetCandidateWindow(imc.1, &cand);
            }
        }
        Some(0)
    }

    pub(crate) fn handle_ime_composition(&self, hwnd: HWND, lparam: LPARAM) -> Option<isize> {
        let imc = Imc::get(hwnd);
        let flags = lparam.0 as u32;
        if flags == 0 {
            if composition_ended_drops_text(self.with_input_handler(|h| h.marked_text_range()).flatten()) {
                self.with_input_handler(|h| h.replace_text_in_range(None, ""))?;
            }
            return Some(0);
        }
        if flags & GCS_COMPSTR.0 != 0 {
            let text = composition_string(imc.1, GCS_COMPSTR)?;
            let caret = (!text.is_empty() && flags & GCS_CURSORPOS.0 != 0)
                .then(|| {
                    // SAFETY: querying cursor position on a live input context.
                    let pos = unsafe { ImmGetCompositionStringW(imc.1, GCS_CURSORPOS, None, 0) };
                    usize::try_from(pos).ok().map(|p| p..p)
                })
                .flatten();
            self.with_input_handler(|h| h.replace_and_mark_text_in_range(None, &text, caret))?;
        }
        if flags & GCS_RESULTSTR.0 != 0 {
            let text = composition_string(imc.1, GCS_RESULTSTR)?;
            self.with_input_handler(|h| h.replace_text_in_range(None, &text))?;
            return Some(0);
        }
        None
    }
}

fn composition_ended_drops_text(marked: Option<std::ops::Range<usize>>) -> bool {
    marked.is_some_and(|r| !r.is_empty())
}

pub(crate) fn position_ime(window: &WindowInner) {
    window.handle_ime_position(window.hwnd);
}

fn composition_string(ctx: HIMC, kind: IME_COMPOSITION_STRING) -> Option<String> {
    // SAFETY: sizes then fills the UTF-16 composition buffer on a valid HIMC.
    unsafe {
        let len = ImmGetCompositionStringW(ctx, kind, None, 0);
        if len < 0 {
            return None;
        }
        let mut buffer = vec![0u16; len as usize / 2 + 1];
        ImmGetCompositionStringW(ctx, kind, Some(buffer.as_mut_ptr() as *mut _), len as u32);
        Some(String::from_utf16_lossy(&buffer[..len as usize / 2]))
    }
}

fn translate_message(hwnd: HWND, wparam: WPARAM, lparam: LPARAM) {
    let msg =
        MSG { hwnd, message: WM_KEYDOWN, wParam: wparam, lParam: lparam, time: 0, pt: POINT::default() };
    // SAFETY: complete MSG for our window.
    let _ = unsafe { TranslateMessage(&msg) };
}

fn parse_char(state: &mut WindowState, wparam: WPARAM) -> Option<String> {
    match wparam.loword() {
        unit @ 0xD800..=0xDBFF => {
            state.pending_surrogate = Some(unit);
            None
        }
        unit @ 0xDC00..=0xDFFF => String::from_utf16(&[state.pending_surrogate.take()?, unit]).ok(),
        unit => {
            state.pending_surrogate = None;
            char::from_u32(unit as u32).filter(|c| !c.is_control()).map(|c| c.to_string())
        }
    }
}

fn key_event(
    hwnd: HWND,
    wparam: WPARAM,
    lparam: LPARAM,
    state: &mut WindowState,
    f: impl FnOnce(Keystroke) -> PlatformInput,
) -> Option<PlatformInput> {
    let vkey = VIRTUAL_KEY(wparam.loword());
    let (modifiers, altgr) = current_modifiers_with_altgr();
    match vkey {
        VK_SHIFT | VK_CONTROL | VK_MENU | VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN => {
            if state.last_reported_modifiers.replace(modifiers) == Some(modifiers) {
                return None;
            }
            Some(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers,
                capslock: current_capslock(),
            }))
        }
        VK_PACKET => {
            translate_message(hwnd, wparam, lparam);
            None
        }
        VK_CAPITAL => {
            let capslock = current_capslock();
            if state.last_reported_capslock.replace(capslock) == Some(capslock) {
                return None;
            }
            Some(PlatformInput::ModifiersChanged(ModifiersChangedEvent { modifiers, capslock }))
        }
        vkey => {
            // SAFETY: plain query for our window.
            let vkey = if vkey == VK_PROCESSKEY {
                VIRTUAL_KEY(unsafe { ImmGetVirtualKey(hwnd) } as u16)
            } else {
                vkey
            };
            Some(f(parse_normal_key(vkey, lparam, modifiers, altgr)?))
        }
    }
}

pub(crate) fn immutable_key_name(vkey: VIRTUAL_KEY) -> Option<&'static str> {
    const F: [&str; 24] = [
        "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15",
        "f16", "f17", "f18", "f19", "f20", "f21", "f22", "f23", "f24",
    ];
    #[rustfmt::skip]
    let name = match vkey {
        VK_SPACE => "space", VK_BACK => "backspace", VK_RETURN => "enter", VK_TAB => "tab",
        VK_UP => "up", VK_DOWN => "down", VK_RIGHT => "right", VK_LEFT => "left",
        VK_HOME => "home", VK_END => "end", VK_PRIOR => "pageup", VK_NEXT => "pagedown",
        VK_BROWSER_BACK => "back", VK_BROWSER_FORWARD => "forward", VK_ESCAPE => "escape",
        VK_INSERT => "insert", VK_DELETE => "delete", VK_APPS => "menu",
        v if (VK_F1.0..=VK_F24.0).contains(&v.0) => F[(v.0 - VK_F1.0) as usize],
        _ => return None,
    };
    Some(name)
}

fn parse_normal_key(
    vkey: VIRTUAL_KEY,
    lparam: LPARAM,
    mut modifiers: Modifiers,
    altgr: bool,
) -> Option<Keystroke> {
    let mut key_char = None;
    let key = match immutable_key_name(vkey) {
        Some(name) => name.to_string(),
        None => {
            let scan = (lparam.hiword() & 0xFF) as u32;
            key_char = generate_key_char(
                vkey,
                scan,
                modifiers.control || altgr,
                modifiers.shift,
                modifiers.alt || altgr,
            );
            if modifiers.shift && converts_to_shifted_key(vkey) {
                let shifted = generate_key_char(vkey, scan, false, true, false)?;
                modifiers.shift = false;
                shifted
            } else {
                // SAFETY: plain layout query.
                let data = unsafe { MapVirtualKeyW(vkey.0 as u32, MAPVK_VK_TO_CHAR) };
                if data == 0 {
                    return None;
                }
                char::from_u32(data & 0xFFFF)?.to_ascii_lowercase().to_string()
            }
        }
    };
    Some(Keystroke { modifiers, key, key_char })
}

fn converts_to_shifted_key(vkey: VIRTUAL_KEY) -> bool {
    #[rustfmt::skip]
    let oem = matches!(
        vkey,
        VK_OEM_3 | VK_OEM_MINUS | VK_OEM_PLUS | VK_OEM_4 | VK_OEM_5 | VK_OEM_6 | VK_OEM_1 | VK_OEM_7
            | VK_OEM_COMMA | VK_OEM_PERIOD | VK_OEM_2 | VK_OEM_102 | VK_OEM_8 | VK_ABNT_C1
    );
    oem || (VK_0.0..=VK_9.0).contains(&vkey.0)
}

pub(crate) fn generate_key_char(
    vkey: VIRTUAL_KEY,
    scan_code: u32,
    control: bool,
    shift: bool,
    alt: bool,
) -> Option<String> {
    let mut state = [0u8; 256];
    if control {
        state[VK_CONTROL.0 as usize] = 0x80;
    }
    if shift {
        state[VK_SHIFT.0 as usize] = 0x80;
    }
    if alt {
        state[VK_MENU.0 as usize] = 0x80;
    }
    let mut buffer = [0u16; 8];
    // SAFETY: valid buffers; flag 4 leaves dead-key keyboard state untouched.
    let len = unsafe { ToUnicode(vkey.0 as u32, scan_code, Some(&state), &mut buffer, 1 << 2) };
    match len {
        len if len > 0 => String::from_utf16(&buffer[..len as usize])
            .ok()
            .filter(|s| s.chars().next().is_some_and(|c| !c.is_control())),
        len if len < 0 => String::from_utf16(&buffer[..(-len) as usize]).ok(),
        _ => None,
    }
}

fn key_pressed(vkey: VIRTUAL_KEY) -> bool {
    // SAFETY: plain query of this thread's key state.
    unsafe { GetKeyState(vkey.0 as i32) < 0 }
}

fn keyboard_uses_altgr() -> bool {
    const ALTGR_LANGS: [&str; 16] = [
        "0407", "040C", "040A", "0415", "0413", "0816", "041D", "0414", "040B", "041F", "0419", "0405",
        "040E", "0424", "041B", "0418",
    ];
    let mut name = [0u16; KL_NAMELENGTH as usize];
    // SAFETY: buffer of documented KL_NAMELENGTH.
    if unsafe { GetKeyboardLayoutNameW(&mut name) }.is_err() {
        return false;
    }
    let id = String::from_utf16_lossy(&name[..name.iter().position(|&u| u == 0).unwrap_or(name.len())]);
    let lang = id.get(id.len().saturating_sub(4)..).unwrap_or("").to_ascii_uppercase();
    ALTGR_LANGS.contains(&lang.as_str())
}

pub(crate) fn current_modifiers() -> Modifiers {
    current_modifiers_with_altgr().0
}

fn current_modifiers_with_altgr() -> (Modifiers, bool) {
    let (lmenu, rmenu, lcontrol) = (key_pressed(VK_LMENU), key_pressed(VK_RMENU), key_pressed(VK_LCONTROL));
    let altgr = rmenu && lcontrol && keyboard_uses_altgr();
    (
        Modifiers {
            control: key_pressed(VK_CONTROL) && !altgr,
            alt: (lmenu || rmenu) && !altgr,
            shift: key_pressed(VK_SHIFT),
            platform: key_pressed(VK_LWIN) || key_pressed(VK_RWIN),
            function: false,
        },
        altgr,
    )
}

pub(crate) fn current_capslock() -> Capslock {
    // SAFETY: plain query of this thread's key state.
    Capslock { on: unsafe { GetKeyState(VK_CAPITAL.0 as i32) } & 1 != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_names_ime_and_shifted_punctuation() {
        assert_eq!(immutable_key_name(VK_RETURN), Some("enter"));
        assert_eq!(immutable_key_name(VK_F11), Some("f11"));
        assert_eq!(immutable_key_name(VK_F24), Some("f24"));
        assert_eq!(immutable_key_name(VK_PRIOR), Some("pageup"));
        assert_eq!(immutable_key_name(VK_A), None);
        assert!(!composition_ended_drops_text(None) && !composition_ended_drops_text(Some(3..3)));
        assert!(composition_ended_drops_text(Some(2..5)));
        assert!(
            converts_to_shifted_key(VK_4)
                && converts_to_shifted_key(VK_OEM_PERIOD)
                && !converts_to_shifted_key(VK_A)
        );
    }
}
