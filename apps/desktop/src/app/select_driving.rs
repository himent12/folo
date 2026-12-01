//! Driving select menus in headless tests via real key presses and pointer clicks.

use folo_ui::{HeadlessApp, WindowHandle};

use super::FoloApp;
use super::tests::drive;

/// Dispatches a key down + key up pair with idle and frame pumps between them.
pub(crate) fn press(app: &mut HeadlessApp, window: WindowHandle<FoloApp>, key: &str) {
    use folo_ui::{KeyDownEvent, KeyUpEvent, Keystroke, PlatformInput};
    let keystroke = Keystroke::parse(key).unwrap();
    for ev in [
        PlatformInput::KeyDown(KeyDownEvent { keystroke: keystroke.clone(), is_held: false }),
        PlatformInput::KeyUp(KeyUpEvent { keystroke }),
    ] {
        app.simulate_input(window.into(), ev);
        app.run_until_idle();
        app.frame(window.into());
    }
}

/// Left-clicks at `(x, y)` (hover frame, then down + up + frame).
pub(crate) fn click_at(app: &mut HeadlessApp, window: WindowHandle<FoloApp>, x: f32, y: f32) {
    click_n_at(app, window, x, y, 1);
}

/// Left-clicks at `(x, y)` reporting `click_count` (e.g. `2` for double-click).
pub(crate) fn click_n_at(
    app: &mut HeadlessApp,
    window: WindowHandle<FoloApp>,
    x: f32,
    y: f32,
    click_count: usize,
) {
    use folo_ui::{
        Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PlatformInput, point, px,
    };
    let (position, modifiers, button) = (point(px(x), px(y)), Modifiers::default(), MouseButton::Left);
    app.simulate_input(
        window.into(),
        PlatformInput::MouseMove(MouseMoveEvent { position, pressed_button: None, modifiers }),
    );
    app.run_until_idle();
    app.frame(window.into());
    app.simulate_input(
        window.into(),
        PlatformInput::MouseDown(MouseDownEvent {
            button,
            position,
            modifiers,
            click_count,
            first_mouse: false,
        }),
    );
    app.run_until_idle();
    app.simulate_input(
        window.into(),
        PlatformInput::MouseUp(MouseUpEvent { button, position, modifiers, click_count }),
    );
    app.run_until_idle();
    app.frame(window.into());
}

/// Focuses select `key`, opens it with Enter, and returns its measured trigger bounds.
pub(crate) fn open_select(
    app: &mut HeadlessApp,
    window: WindowHandle<FoloApp>,
    key: &'static str,
) -> folo_ui::Bounds<folo_ui::Pixels> {
    drive(app, window, move |this, w, cx| w.focus(&this.fh(key, cx)));
    app.frame(window.into());
    press(app, window, "enter");
    drive(app, window, move |this, _, _| {
        assert_eq!(this.menu_open, Some(key), "Enter opens {key}");
        this.menu_trigger.get().expect("the open menu's trigger was measured")
    })
}

/// Opens select `key` (scrolling the page if row `i` wouldn't fit below it) and clicks option `i`.
pub(crate) fn click_option(
    app: &mut HeadlessApp,
    window: WindowHandle<FoloApp>,
    key: &'static str,
    i: usize,
) {
    let viewport_h = drive(app, window, |_, w, _| f32::from(w.viewport_size().height));
    let fits = |trigger: folo_ui::Bounds<folo_ui::Pixels>| {
        let below = viewport_h - f32::from(trigger.bottom()) - 12.;
        5. + 33. * (i as f32 + 1.) <= below.min(288.)
    };
    let mut trigger = open_select(app, window, key);
    if !fits(trigger) {
        let top = f32::from(trigger.top());
        press(app, window, "escape");
        drive(app, window, move |this, _, _| {
            let at = this.page_scroll.offset();
            this.page_scroll.set_offset(folo_ui::point(at.x, at.y - folo_ui::px(top - 200.)));
        });
        app.frame(window.into());
        trigger = open_select(app, window, key);
    }
    assert!(fits(trigger), "{key}'s menu opens below it, row {i} shown: {trigger:?}");
    let menu_top = f32::from(trigger.bottom()) + 4.;
    click_at(app, window, f32::from(trigger.left()) + 40., menu_top + 5. + 33. * i as f32 + 16.);
    assert_eq!(drive(app, window, |this, _, _| this.menu_open), None, "the click closes {key}'s menu");
}
