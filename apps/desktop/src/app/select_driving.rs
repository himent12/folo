//! Driving select menus in headless tests via real key presses and pointer clicks.

use folo_ui::{Bounds, KeyDownEvent, KeyUpEvent, Keystroke, Pixels, PlatformInput};

use super::test_helpers::AppHarness;

impl AppHarness {
    /// Dispatch key down and key up, draining work and drawing a frame after each.
    pub(crate) fn press(&mut self, key: &str) {
        let keystroke = Keystroke::parse(key).unwrap();
        self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: keystroke.clone(), is_held: false }));
        self.frame();
        self.sim(PlatformInput::KeyUp(KeyUpEvent { keystroke }));
        self.frame();
    }

    /// Hover first, then draw the next frame only after both button events.
    pub(crate) fn click_n(&mut self, x: f32, y: f32, click_count: usize) {
        self.hover(x, y);
        self.mouse_down(x, y, click_count);
        self.mouse_up(x, y, click_count);
        self.frame();
    }

    /// Focus the trigger directly and measure it after Enter opens the menu.
    fn open_select(&mut self, key: &'static str) -> Bounds<Pixels> {
        self.drive_frame(|app, w, cx| w.focus(&app.fh(key, cx)));
        self.press("enter");
        self.read(|app| {
            assert_eq!(app.menu_open, Some(key), "Enter opens {key}");
            app.menu_trigger.get().expect("the open menu's trigger was measured")
        })
    }

    /// Open the select, scrolling and reopening if the requested row would not fit below it.
    #[track_caller]
    pub(crate) fn click_option(&mut self, key: &'static str, i: usize) {
        let viewport_h = self.drive(|_, w, _| f32::from(w.viewport_size().height));
        let fits = |trigger: Bounds<Pixels>| {
            let below = viewport_h - f32::from(trigger.bottom()) - 12.;
            5. + 33. * (i as f32 + 1.) <= below.min(288.)
        };
        let mut trigger = self.open_select(key);
        if !fits(trigger) {
            let top = f32::from(trigger.top());
            self.press("escape");
            self.drive_frame(|app, _, _| {
                let at = app.page_scroll.offset();
                app.page_scroll.set_offset(folo_ui::point(at.x, at.y - folo_ui::px(top - 200.)));
            });
            trigger = self.open_select(key);
        }
        assert!(fits(trigger), "{key}'s menu opens below it, row {i} shown: {trigger:?}");
        let menu_top = f32::from(trigger.bottom()) + 4.;
        self.click_n(f32::from(trigger.left()) + 40., menu_top + 5. + 33. * i as f32 + 16., 1);
        assert_eq!(self.read(|app| app.menu_open), None, "the click closes {key}'s menu");
    }
}
