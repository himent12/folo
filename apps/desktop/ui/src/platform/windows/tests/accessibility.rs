//! Exercise the COM interfaces and posted requests on our own hidden window.
use super::{destroy, open_app, platform, pump};
use crate::*;
use ::windows::{
    Win32::{Foundation::S_OK, UI::Accessibility::*},
    core::{HRESULT, Interface},
};
use std::{cell::Cell, ffi::c_void, ptr, rc::Rc};

// The projected API starts with a null interface. Exercise the raw ABI as a
// native client would, with a non-null sentinel in each output slot.
fn check_absent(call: impl FnOnce(*mut *mut c_void) -> HRESULT) {
    let mut slot = ptr::dangling_mut::<c_void>();
    assert_eq!(call(&mut slot), S_OK);
    assert!(slot.is_null());
}

#[derive(Default)]
struct State {
    checked: Cell<bool>,
    selected: Cell<bool>,
    scope: Cell<u64>,
    covered: Cell<bool>,
}

struct Controls {
    toggle: FocusHandle,
    row: FocusHandle,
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
        let state = self.state.clone();
        let row = div()
            .id("unpublished-filename")
            .track_focus(&self.row)
            .accessible(
                "Annotation",
                AccessibleRole::IndexedButton {
                    number: 3,
                    value: if state.selected.get() { "selected" } else { "not selected" }.into(),
                },
            )
            .size(px(30.))
            .on_click(move |_, w, _| {
                state.selected.set(true);
                w.refresh();
            });
        div()
            .size_full()
            .flex()
            .child(toggle)
            .child(disabled)
            .child(row)
            .child("Unpublished contents")
            .children(
                self.state.covered.get().then(|| div().absolute().left_0().top_0().size_full().occlude()),
            )
    }
}

#[test]
fn uia_retries_the_first_snapshot_after_a_nested_window_update() {
    let bridge = super::super::accessibility::Accessibility::new(Default::default());
    let attempts = Rc::new(Cell::new(0));
    let requests = attempts.clone();
    bridge.on_request(move |_| {
        requests.set(requests.get() + 1);
        requests.get() > 1
    });
    for _ in 0..3 {
        assert!(bridge.root_provider().is_some());
    }
    assert_eq!(attempts.get(), 2);
}

#[test]
fn uia_uses_current_visible_controls_and_rejects_stale_actions() {
    let platform = platform();
    let state = Rc::new(State::default());
    let (app, handle, hwnd) = open_app(&platform, |_, cx| {
        cx.new(|cx| Controls {
            toggle: cx.focus_handle().tab_stop(true),
            row: cx.focus_handle().tab_stop(true),
            disabled: cx.focus_handle().tab_stop(true).tab_index(-1),
            state: state.clone(),
        })
    });
    let update = |f: fn(&mut Window, &mut App)| {
        app.update(|cx| cx.update_window(handle.into(), |_, w, cx| f(w, cx))).unwrap()
    };
    // The first request arrives while the window and app are leased. A client
    // retaining this root must get children without another lookup or draw.
    let root = app
        .update(|cx| {
            cx.update_window(handle.into(), |_, w, _| {
                w.platform_window.accessibility().unwrap().root_provider().unwrap()
            })
        })
        .unwrap();
    let fragment: IRawElementProviderFragment = root.cast().unwrap();
    let tree: IRawElementProviderFragmentRoot = root.cast().unwrap();
    // SAFETY: live local providers, valid generated COM parameters. No OS focus or input.
    unsafe {
        check_absent(|out| (tree.vtable().GetFocus)(tree.as_raw(), out));
        check_absent(|out| (root.vtable().GetPatternProvider)(root.as_raw(), UIA_InvokePatternId, out));
        check_absent(|out| (fragment.vtable().Navigate)(fragment.as_raw(), NavigateDirection_Parent, out));
        let disabled = fragment.Navigate(NavigateDirection_FirstChild).unwrap();
        let button: IRawElementProviderSimple = disabled.cast().unwrap();
        assert_eq!(button.GetPropertyValue(UIA_NamePropertyId).unwrap().to_string(), "Save");
        assert!(!bool::try_from(&button.GetPropertyValue(UIA_IsEnabledPropertyId).unwrap()).unwrap());
        let invoke: IInvokeProvider = button.GetPatternProvider(UIA_InvokePatternId).unwrap().cast().unwrap();
        assert_eq!(invoke.Invoke().unwrap_err().code().0 as u32, UIA_E_ELEMENTNOTENABLED);

        let toggle = disabled.Navigate(NavigateDirection_NextSibling).unwrap();
        let row = toggle.Navigate(NavigateDirection_NextSibling).unwrap();
        assert!(row.Navigate(NavigateDirection_NextSibling).is_err());
        check_absent(|out| (row.vtable().Navigate)(row.as_raw(), NavigateDirection_NextSibling, out));
        let numbered: IRawElementProviderSimple = row.cast().unwrap();
        check_absent(|out| (numbered.vtable().HostRawElementProvider)(numbered.as_raw(), out));
        check_absent(|out| {
            (numbered.vtable().GetPatternProvider)(numbered.as_raw(), UIA_TogglePatternId, out)
        });
        assert_eq!(numbered.GetPropertyValue(UIA_NamePropertyId).unwrap().to_string(), "Annotation 3");
        let status: IValueProvider = numbered.GetPatternProvider(UIA_ValuePatternId).unwrap().cast().unwrap();
        assert!(status.IsReadOnly().unwrap().as_bool());
        assert_eq!(status.Value().unwrap().to_string(), "not selected");
        let select: IInvokeProvider =
            numbered.GetPatternProvider(UIA_InvokePatternId).unwrap().cast().unwrap();
        select.Invoke().unwrap();
        pump();
        update(Window::draw);
        assert!(state.selected.get());
        assert_eq!(numbered.GetPropertyValue(UIA_ItemStatusPropertyId).unwrap().to_string(), "selected");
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
        assert!(select.Invoke().is_err());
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

struct Form {
    edit: FocusHandle,
    range: FocusHandle,
    result: Rc<Cell<f32>>,
    max: f32,
}

impl Render for Form {
    fn render(&mut self, w: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let edit = self.result.clone();
        let range = self.result.clone();
        div().size_full().flex().when(w.accessibility_requested(), |d| {
            d.child(
                div()
                    .track_focus(&self.edit)
                    .size(px(30.))
                    .accessible(
                        "Count",
                        AccessibleRole::Number { value: self.result.get().to_string().into() },
                    )
                    .on_accessible_value(move |v, w, _| {
                        let AccessibleValue::Number(text) = v else { panic!("wrong action") };
                        edit.set(text.parse().unwrap());
                        w.refresh();
                    }),
            )
            .child(
                div()
                    .track_focus(&self.range)
                    .size(px(30.))
                    .accessible(
                        "Range",
                        AccessibleRole::Slider { value: self.result.get(), min: 0., max: self.max, step: 1. },
                    )
                    .on_accessible_value(move |v, w, _| {
                        let AccessibleValue::Range(value) = v else { panic!("wrong action") };
                        range.set(*value);
                        w.refresh();
                    }),
            )
        })
    }
}

#[test]
fn uia_edits_are_window_local_and_revalidated_before_dispatch() {
    use ::windows::core::w;
    let open = |platform: &Rc<super::WindowsPlatform>, result: Rc<Cell<f32>>| {
        let (app, handle, hwnd) = open_app(platform, |_, cx| {
            cx.new(|cx| Form {
                edit: cx.focus_handle().tab_stop(true),
                range: cx.focus_handle().tab_stop(true),
                result,
                max: 10.,
            })
        });
        let root: IRawElementProviderFragment = app
            .update(|cx| {
                handle.update(cx, |_, w, _| {
                    w.platform_window.accessibility().unwrap().root_provider().unwrap().cast().unwrap()
                })
            })
            .unwrap();
        app.update(|cx| cx.update_window(handle.into(), |_, w, cx| w.draw(cx))).unwrap();
        (app, handle, hwnd, root)
    };
    let (a, b) = (Rc::new(Cell::new(1.)), Rc::new(Cell::new(2.)));
    let (pa, pb) = (platform(), platform());
    let (app, handle, hwnd, root) = open(&pa, a.clone());
    let (_other, _, other_hwnd, _other_root) = open(&pb, b.clone());
    // SAFETY: local COM interfaces on hidden windows. No OS input or focus changes.
    unsafe {
        let edit = root.Navigate(NavigateDirection_FirstChild).unwrap();
        let value: IValueProvider = edit.cast().unwrap();
        let range: IRangeValueProvider = root.Navigate(NavigateDirection_LastChild).unwrap().cast().unwrap();
        assert!(edit.cast::<IInvokeProvider>().unwrap().Invoke().is_err());
        assert!(value.SetValue(w!("private text")).is_err());
        assert!(range.SetValue(f64::NAN).is_err());
        assert!(range.SetValue(11.).is_err());
        value.SetValue(w!("3")).unwrap();
        pump();
        app.update(|cx| cx.update_window(handle.into(), |_, w, cx| w.draw(cx))).unwrap();
        assert_eq!((a.get(), b.get()), (3., 2.));
        assert_eq!(value.Value().unwrap().to_string(), "3");
        assert_eq!(range.Value().unwrap(), 3.);
        range.SetValue(8.).unwrap();
        value.SetValue(w!("4")).unwrap();
        app.update(|cx| {
            handle.update(cx, |form, w, cx| {
                form.max = 6.;
                form.edit = cx.focus_handle().tab_stop(true);
                w.refresh();
            })
        })
        .unwrap();
        pump();
        assert_eq!((a.get(), b.get()), (3., 2.));
        assert!(value.SetValue(w!("4")).is_err());
        range.SetValue(5.).unwrap();
        destroy(hwnd);
        pump();
        assert!(range.SetValue(6.).is_err());
        assert_eq!((a.get(), b.get()), (3., 2.));
        destroy(other_hwnd);
    }
}
