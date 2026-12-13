//! Exercise the COM interfaces and posted requests on our own hidden window.
use super::{destroy, open_app, platform, pump};
use crate::*;
use ::windows::{
    Win32::{Foundation::S_OK, UI::Accessibility::*},
    core::{HRESULT, Interface, w},
};
use std::{cell::Cell, ffi::c_void, ptr, rc::Rc};

// Exercise the raw ABI with a non-null sentinel in each output slot.
fn check_absent(call: impl FnOnce(*mut *mut c_void) -> HRESULT) {
    let mut slot = ptr::dangling_mut::<c_void>();
    assert!(call(&mut slot) == S_OK && slot.is_null());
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
        let (s1, s2) = (self.state.clone(), self.state.clone());
        let toggle = div()
            .id("private-key")
            .track_focus(&self.toggle)
            .accessible("Boxes", AccessibleRole::Toggle { on: s1.checked.get() })
            .size(px(30.))
            .on_click(move |ev, w, _| {
                assert!(matches!(ev, ClickEvent::Accessibility(_)));
                s1.checked.set(!s1.checked.get());
                w.refresh();
            });
        let disabled = div()
            .id("disabled")
            .track_focus(&self.disabled)
            .accessible("Save", AccessibleRole::StatusButton { value: "Waiting for data".into() })
            .size(px(30.));
        let val = if s2.selected.get() { "selected" } else { "not selected" }.into();
        let row = div()
            .id("unpublished-filename")
            .track_focus(&self.row)
            .accessible("Annotation", AccessibleRole::IndexedButton { number: 3, value: val })
            .size(px(30.))
            .on_click(move |_, w, _| {
                s2.selected.set(true);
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
fn uia_controls_focus_actions_and_stale_rejection() {
    let bridge = super::super::accessibility::Accessibility::new(Default::default());
    let attempts = Rc::new(Cell::new(0));
    let reqs = attempts.clone();
    bridge.on_request(move |_| {
        reqs.set(reqs.get() + 1);
        reqs.get() > 1
    });
    for _ in 0..3 {
        assert!(bridge.root_provider().is_some());
    }
    assert_eq!(attempts.get(), 2);

    let (platform, state) = (platform(), Rc::new(State::default()));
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
    let root = app
        .update(|cx| {
            cx.update_window(handle.into(), |_, w, _| {
                w.platform_window.accessibility().unwrap().root_provider().unwrap()
            })
        })
        .unwrap();
    let (fragment, tree): (IRawElementProviderFragment, IRawElementProviderFragmentRoot) =
        (root.cast().unwrap(), root.cast().unwrap());
    // SAFETY: live local providers, valid generated COM parameters. No OS focus or input.
    unsafe {
        check_absent(|out| (tree.vtable().GetFocus)(tree.as_raw(), out));
        check_absent(|out| (root.vtable().GetPatternProvider)(root.as_raw(), UIA_InvokePatternId, out));
        check_absent(|out| (fragment.vtable().Navigate)(fragment.as_raw(), NavigateDirection_Parent, out));

        let disabled = fragment.Navigate(NavigateDirection_FirstChild).unwrap();
        let button: IRawElementProviderSimple = disabled.cast().unwrap();
        assert_eq!(button.GetPropertyValue(UIA_NamePropertyId).unwrap().to_string(), "Save");
        let readout: IValueProvider = button.GetPatternProvider(UIA_ValuePatternId).unwrap().cast().unwrap();
        assert!(readout.IsReadOnly().unwrap().as_bool() && readout.Value().unwrap() == "Waiting for data");
        assert_eq!(
            button.GetPropertyValue(UIA_ItemStatusPropertyId).unwrap().to_string(),
            "Waiting for data"
        );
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
        assert!(status.IsReadOnly().unwrap().as_bool() && status.Value().unwrap() == "not selected");
        let select: IInvokeProvider =
            numbered.GetPatternProvider(UIA_InvokePatternId).unwrap().cast().unwrap();
        select.Invoke().unwrap();
        pump();
        update(Window::draw);
        assert!(
            state.selected.get()
                && numbered.GetPropertyValue(UIA_ItemStatusPropertyId).unwrap().to_string() == "selected"
        );

        let control: IRawElementProviderSimple = toggle.cast().unwrap();
        let pattern: IToggleProvider =
            control.GetPatternProvider(UIA_TogglePatternId).unwrap().cast().unwrap();
        assert_eq!(pattern.ToggleState().unwrap(), ToggleState_Off);
        let r = toggle.BoundingRectangle().unwrap();
        assert!(r.width > 0. && r.height > 0.);
        assert!(
            tree.ElementProviderFromPoint(r.left + 1., r.top + 1.).unwrap().cast::<IToggleProvider>().is_ok()
        );
        toggle.SetFocus().unwrap();
        pump();
        update(|w, cx| {
            w.platform_window.accessibility().unwrap().window_focus(true);
            w.draw(cx);
        });
        assert!(bool::try_from(&control.GetPropertyValue(UIA_HasKeyboardFocusPropertyId).unwrap()).unwrap());
        assert!(tree.GetFocus().unwrap().cast::<IToggleProvider>().is_ok() && !state.checked.get());
        pattern.Toggle().unwrap();
        assert!(!state.checked.get());
        pump();
        update(Window::draw);
        assert!(state.checked.get() && pattern.ToggleState().unwrap() == ToggleState_On);

        pattern.Toggle().unwrap();
        state.scope.set(1);
        update(|w, _| w.refresh());
        pump();
        assert!(state.checked.get() && select.Invoke().is_err());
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
        assert!(live.SetFocus().is_err() && fragment.Navigate(NavigateDirection_FirstChild).is_err());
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
        let (edit, range) = (self.result.clone(), self.result.clone());
        div().size_full().flex().when(w.accessibility_requested(), |d| {
            let num = div()
                .track_focus(&self.edit)
                .size(px(30.))
                .accessible("Count", AccessibleRole::Number { value: self.result.get().to_string().into() })
                .on_accessible_value(move |v, w, _| {
                    let AccessibleValue::Number(t) = v else { panic!("wrong action") };
                    edit.set(t.parse().unwrap());
                    w.refresh();
                });
            let slider = div()
                .track_focus(&self.range)
                .size(px(30.))
                .accessible(
                    "Range",
                    AccessibleRole::Slider { value: self.result.get(), min: 0., max: self.max, step: 1. },
                )
                .on_accessible_value(move |v, w, _| {
                    let AccessibleValue::Range(val) = v else { panic!("wrong action") };
                    range.set(*val);
                    w.refresh();
                });
            d.child(num).child(slider)
        })
    }
}

#[test]
fn uia_edits_are_window_local_and_revalidated_before_dispatch() {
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
    let (a, b, pa, pb) = (Rc::new(Cell::new(1.)), Rc::new(Cell::new(2.)), platform(), platform());
    let (app, handle, hwnd, root) = open(&pa, a.clone());
    let (_other, _, other_hwnd, _other_root) = open(&pb, b.clone());
    // SAFETY: local COM interfaces on hidden windows. No OS input or focus changes.
    unsafe {
        let edit = root.Navigate(NavigateDirection_FirstChild).unwrap();
        let value: IValueProvider = edit.cast().unwrap();
        let range: IRangeValueProvider = root.Navigate(NavigateDirection_LastChild).unwrap().cast().unwrap();
        assert!(edit.cast::<IInvokeProvider>().unwrap().Invoke().is_err());
        assert!(
            value.SetValue(w!("private text")).is_err()
                && range.SetValue(f64::NAN).is_err()
                && range.SetValue(11.).is_err()
        );
        value.SetValue(w!("3")).unwrap();
        pump();
        app.update(|cx| cx.update_window(handle.into(), |_, w, cx| w.draw(cx))).unwrap();
        assert_eq!(
            (a.get(), b.get(), value.Value().unwrap().to_string(), range.Value().unwrap()),
            (3., 2., "3".into(), 3.)
        );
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
        assert!(a.get() == 3. && b.get() == 2. && value.SetValue(w!("4")).is_err());
        range.SetValue(5.).unwrap();
        destroy(hwnd);
        pump();
        assert!(range.SetValue(6.).is_err() && (a.get(), b.get()) == (3., 2.));
        destroy(other_hwnd);
    }
}
