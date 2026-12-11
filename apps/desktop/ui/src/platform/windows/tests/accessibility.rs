//! Exercise the COM interfaces and posted requests on our own hidden window.
use super::{destroy, open_app, platform, pump};
use crate::*;
use ::windows::{Win32::UI::Accessibility::*, core::Interface};
use std::{cell::Cell, rc::Rc};

#[derive(Default)]
struct State {
    checked: Cell<bool>,
    scope: Cell<u64>,
    covered: Cell<bool>,
}

struct Controls {
    toggle: FocusHandle,
    disabled: FocusHandle,
    state: Rc<State>,
}

impl Render for Controls {
    fn render(&mut self, w: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        w.set_accessibility_scope(self.state.scope.get());
        let state = self.state.clone();
        let toggle = div()
            .id("private-key")
            .track_focus(&self.toggle)
            .accessible("Boxes", AccessibleRole::Toggle { on: state.checked.get() })
            .size(px(30.))
            .on_click(move |event, w, _| {
                assert!(matches!(event, ClickEvent::Accessibility(_)));
                state.checked.set(!state.checked.get());
                w.refresh();
            });
        let disabled = div()
            .id("disabled")
            .track_focus(&self.disabled)
            .accessible("Save", AccessibleRole::Button)
            .size(px(30.));
        div().size_full().flex().child(toggle).child(disabled).child("Unpublished contents").children(
            self.state.covered.get().then(|| div().absolute().left_0().top_0().size_full().occlude()),
        )
    }
}

#[test]
fn uia_uses_current_visible_controls_and_rejects_stale_actions() {
    let platform = platform();
    let state = Rc::new(State::default());
    let (app, handle, hwnd) = open_app(&platform, |_, cx| {
        cx.new(|cx| Controls {
            toggle: cx.focus_handle().tab_stop(true),
            disabled: cx.focus_handle().tab_stop(true).tab_index(-1),
            state: state.clone(),
        })
    });
    let update = |f: fn(&mut Window, &mut App)| {
        app.update(|cx| cx.update_window(handle.into(), |_, w, cx| f(w, cx))).unwrap()
    };
    let root = app
        .update(|cx| {
            cx.update_window(handle.into(), |_, w, cx| {
                let root = w.platform_window.accessibility().unwrap().root_provider().unwrap();
                w.draw(cx);
                root
            })
        })
        .unwrap();
    let fragment: IRawElementProviderFragment = root.cast().unwrap();
    let tree: IRawElementProviderFragmentRoot = root.cast().unwrap();
    // SAFETY: live local providers, valid generated COM parameters. No OS focus or input.
    unsafe {
        let disabled = fragment.Navigate(NavigateDirection_FirstChild).unwrap();
        let button: IRawElementProviderSimple = disabled.cast().unwrap();
        assert_eq!(button.GetPropertyValue(UIA_NamePropertyId).unwrap().to_string(), "Save");
        assert!(!bool::try_from(&button.GetPropertyValue(UIA_IsEnabledPropertyId).unwrap()).unwrap());
        let invoke: IInvokeProvider = button.GetPatternProvider(UIA_InvokePatternId).unwrap().cast().unwrap();
        assert_eq!(invoke.Invoke().unwrap_err().code().0 as u32, UIA_E_ELEMENTNOTENABLED);

        let toggle = disabled.Navigate(NavigateDirection_NextSibling).unwrap();
        assert!(toggle.Navigate(NavigateDirection_NextSibling).is_err());
        let control: IRawElementProviderSimple = toggle.cast().unwrap();
        let pattern: IToggleProvider =
            control.GetPatternProvider(UIA_TogglePatternId).unwrap().cast().unwrap();
        assert_eq!(pattern.ToggleState().unwrap(), ToggleState_Off);
        let r = toggle.BoundingRectangle().unwrap();
        assert!(r.width > 0. && r.height > 0.);
        let hit = tree.ElementProviderFromPoint(r.left + 1., r.top + 1.).unwrap();
        assert!(hit.cast::<IToggleProvider>().is_ok());
        toggle.SetFocus().unwrap();
        pump();
        update(|w, cx| {
            w.platform_window.accessibility().unwrap().window_focus(true);
            w.draw(cx);
        });
        assert!(bool::try_from(&control.GetPropertyValue(UIA_HasKeyboardFocusPropertyId).unwrap()).unwrap());
        assert!(tree.GetFocus().unwrap().cast::<IToggleProvider>().is_ok());
        assert!(!state.checked.get());
        pattern.Toggle().unwrap();
        assert!(!state.checked.get()); // COM only posted a request.
        pump();
        update(Window::draw);
        assert!(state.checked.get());
        assert_eq!(pattern.ToggleState().unwrap(), ToggleState_On);

        pattern.Toggle().unwrap();
        state.scope.set(1);
        update(|w, _| w.refresh());
        pump();
        assert!(state.checked.get());
        assert_eq!(pattern.Toggle().unwrap_err().code().0 as u32, UIA_E_ELEMENTNOTAVAILABLE);
        let replacement = fragment.Navigate(NavigateDirection_LastChild).unwrap();
        state.covered.set(true);
        update(Window::draw);
        assert!(fragment.Navigate(NavigateDirection_FirstChild).is_err());
        state.covered.set(false);
        update(Window::draw);
        assert!(replacement.SetFocus().is_err());
        let live = fragment.Navigate(NavigateDirection_LastChild).unwrap();
        destroy(hwnd);
        assert!(live.SetFocus().is_err());
        assert!(fragment.Navigate(NavigateDirection_FirstChild).is_err());
    }
}
