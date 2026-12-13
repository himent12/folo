//! The Settings page: connection, appearance, keyboard shortcuts and about.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ScreenDivExt, col, dot, help_rich, hstack, panel_col, settings_row, sm, text_box, vstack};
use crate::app::{FoloApp, ServerMode, act};
use crate::controls::Btn;
use crate::screens::page_header;
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

pub(super) const COLUMN_MAX: f32 = 880.;

const GO_TO_KEYS: [(&str, &[&str]); 12] = [
    ("Overview", &["Ctrl", "1"]),
    ("Datasets", &["Ctrl", "2"]),
    ("Runs", &["Ctrl", "3"]),
    ("Models", &["Ctrl", "4"]),
    ("Benchmarks", &["Ctrl", "5"]),
    ("Playground", &["Ctrl", "6"]),
    ("Labeling", &["Ctrl", "7"]),
    ("World Models", &["Ctrl", "8"]),
    ("RL", &["Ctrl", "9"]),
    ("Settings", &["Ctrl", "Comma"]),
    ("Next region", &["F6"]),
    ("Previous region", &["Shift", "F6"]),
];

/// Base HTTP(S) URL of FOLO Studio served by the actively connected `folo serve`, or `None` when
/// not connected to a healthy FOLO server or when the connected URL embeds credentials.
pub(crate) fn studio_url(
    server_mode: ServerMode,
    connected: bool,
    connected_url: Option<&str>,
) -> Option<String> {
    if server_mode != ServerMode::Local || !connected {
        return None;
    }
    let raw = crate::app::persistable_server_url(connected_url?)?;
    let backend = crate::api::http::HttpBackend::new(&raw);
    let base = backend.base();
    let lower = base.to_ascii_lowercase();
    for scheme in ["http://", "https://"] {
        if lower.starts_with(scheme) {
            return Some(format!("{scheme}{}", &base[scheme.len()..]));
        }
    }
    None
}

impl FoloApp {
    /// Land on the Cloud section immediately. The matching instance may still be loading.
    pub(crate) fn open_cloud_settings(&mut self, id: Option<String>, w: &mut Window, cx: &mut Context<Self>) {
        self.navigate(crate::app::Route::Settings, w, cx);
        if self.route == crate::app::Route::Settings && self.cloud_on() {
            // Connection is always the first section, Cloud the second when enabled.
            self.page_scroll.scroll_to_top_of_item(1);
            self.focus_key("set-jump-Cloud", w, cx);
            self.cloud.reveal_instance = id;
            cx.notify();
        }
    }

    pub fn settings(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        // The run link is the non-destructive control in the matching row. Never
        // steal focus back if the user moved on while the ledger was loading.
        if self.cloud.reveal_instance.is_some() {
            if !self.cloud_on()
                || !self.fh("set-jump-Cloud", cx).is_focused(window)
                || self.cloud.instances.error().is_some()
            {
                self.cloud.reveal_instance = None;
            } else if let Some(rows) = self.cloud.instances.ready()
                && !self.cloud.connections.is_loading()
                && let Some(id) = self.cloud.reveal_instance.take()
                && rows.iter().any(|i| i.id == id && i.run_id.is_some())
            {
                self.focus_key_and_reveal(&format!("cloud-run-{id}"), window, cx);
            }
        }
        let row = |title: &str, help: &str, control: AnyElement| {
            settings_row(&t, title, help_rich(&t, help), control)
        };
        let url =
            text_box(&t, self, self.server_url.clone(), true, 32., window, cx).w(px(232.)).into_any_element();
        let fail_hint = self.store.health.error().and_then(|e| e.hint.clone());
        let status = match &self.store.health {
            Load::Ready(h) => hstack(8.).child(dot(t.success_solid)).child(sm(
                t.text_secondary,
                format!("Connected · {} · v{}", self.store.api.describe(), h.version),
            )),
            Load::Failed(e) => {
                hstack(8.).child(dot(t.danger_solid)).child(sm(t.danger_text, e.message.clone()))
            }
            _ => div()
                .child(sm(t.text_tertiary, self.connecting.clone().unwrap_or_else(|| "Connecting…".into()))),
        };
        let studio_connected = self.connecting.is_none() && matches!(self.store.health, Load::Ready(_));
        let studio_target = studio_url(self.server_mode, studio_connected, self.connected_url.as_deref());
        let mut ui = self.kit(window, cx);
        let mode_seg = ui.seg(
            "set-server",
            &["Built-in demo", "folo serve"],
            usize::from(self.server_mode != ServerMode::Mock),
            |this, i, cx| {
                let mode = if i == 0 { ServerMode::Mock } else { ServerMode::Local };
                if mode != this.server_mode || (mode == ServerMode::Mock && this.connecting.is_some()) {
                    this.switch_source(mode, cx);
                }
            },
        );
        let connect = ui
            .sec("set-connect", "Connect", Some("icons/plug.svg"), |this, _, cx| this.connect_server(cx))
            .into_any_element();
        let spawn = ui.switch("set-spawn", self.spawn_server, |this, _, cx| {
            this.spawn_server = !this.spawn_server;
            cx.notify();
        });
        let studio_controls = if let Some(url) = studio_target {
            let open_url = url.clone();
            let open_btn = ui.sec(
                "set-studio-open",
                "Open in browser",
                Some("icons/external-link.svg"),
                move |_, _, cx| cx.open_url(&open_url),
            );
            let copy_btn =
                ui.sec("set-studio-copy", "Copy URL", Some("icons/copy.svg"), move |this, _, cx| {
                    cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(url.clone()));
                    this.toast(Tone::Neutral, "Studio URL copied", Some(url.clone().into()), cx);
                });
            hstack(8.).child(open_btn).child(copy_btn).into_any_element()
        } else {
            let reason = if self.server_mode == ServerMode::Mock {
                "Connect to folo serve to open FOLO Studio"
            } else if self.connecting.is_some() {
                "Wait for the connection to folo serve to finish"
            } else if !matches!(self.store.health, Load::Ready(_)) {
                "Connect to a reachable folo serve to open FOLO Studio"
            } else {
                "FOLO Studio links are disabled when the server URL contains embedded credentials"
            };
            ui.dis(
                "set-studio-open",
                "Open in browser",
                Btn::Secondary,
                Some("icons/external-link.svg"),
                reason,
            )
            .into_any_element()
        };
        let connection = panel_col(&t)
            .child(panel_header(&t, "Connection").child(status))
            .when_some(fail_hint, |d, h| d.child(div().pad_xy(16., 8.).rule_b(&t).child(sm(t.text_tertiary, h))))
            .child(row("Data source", "Built-in demo data runs inside the app; `folo serve` is the FOLO engine over HTTP.", mode_seg.into_any_element()))
            .child(row(
                "Server address",
                if self.server_mode == ServerMode::Mock {
                    "Address of `folo serve`. Connect switches the data source to it."
                } else {
                    "Where `folo serve` listens. Press Enter or Connect to connect again."
                },
                hstack(8.)
                    .on_key_down(cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                        if ev.keystroke.key == "enter" {
                            this.connect_server(cx);
                            cx.stop_propagation();
                        }
                    }))
                    .child(url)
                    .child(connect)
                    .into_any_element(),
            ))
            .child(row(
                "Start a local server automatically",
                "When no server is running at the address above, launch `folo serve` on a free port and stop it on exit.",
                spawn.into_any_element(),
            ))
            .child(row("FOLO Studio", "Web UI served by `folo serve` for browser access.", studio_controls));

        let appearance = self.appearance_panel(window, cx);
        let actions: [(&str, &[&str]); 10] = [
            ("Command palette", &["Ctrl", "K"]),
            ("New run", &["Ctrl", "N"]),
            ("Open image", &["Ctrl", "O"]),
            ("Toggle sidebar", &["Ctrl", "B"]),
            ("Switch theme", &["Ctrl", "Shift", "L"]),
            ("Full screen", &["F11"]),
            ("Back", &["Alt", "←"]),
            ("Forward", &["Alt", "→"]),
            ("Close / back", &["Esc"]),
            ("Submit the open dialog or form", &["Ctrl", "Enter"]),
        ];
        let key_col = |title: &str, items: &[(&'static str, &[&str])]| {
            col().flex_1().child(div().pt(px(4.)).pb(px(6.)).child(overline(&t, title))).children(
                items.iter().map(|&(name, keys)| {
                    hstack(0.)
                        .justify_between()
                        .h(px(36.))
                        .rule_b(&t)
                        .child(sm(t.text_secondary, name))
                        .child(shortcut(&t, keys))
                }),
            )
        };
        let keys = panel_col(&t).child(panel_header(&t, "Keyboard shortcuts")).child(
            div()
                .flex()
                .gap(px(32.))
                .pad_xy(16., 8.)
                .child(key_col("Actions", &actions))
                .child(key_col("Go to", &GO_TO_KEYS)),
        );
        let about = panel(&t).child(
            hstack(14.).p(px(16.)).child(crate::app::logo(&t, 28.)).child(
                vstack(2.)
                    .child(
                        text(ty::BASE, t.text_primary)
                            .med()
                            .child(format!("FOLO Desktop {}", env!("CARGO_PKG_VERSION"))),
                    )
                    .child(sm(t.text_tertiary, "Forecast Outcomes, Look Once · folo-ui · MIT OR Apache-2.0")),
            ),
        );
        // Each section is one direct scroll child, including its optional subpanels. Use the
        // layout engine's measured positions even when data, themes or the window change size.
        let mut sections = vec![("Connection", "set-server", connection.into_any_element())];
        if self.cloud_on() {
            let cloud =
                vstack(16.).child(self.cloud_panel(window, cx)).children(self.instances_panel(window, cx));
            let target = if self.cloud.providers.ready().is_some_and(|p| !p.is_empty()) {
                "cloud-connect"
            } else {
                "cloud-connect-disabled"
            };
            sections.push(("Cloud", target, cloud.into_any_element()));
        }
        sections.push(("Diagnostics", "set-check-system", self.diagnostics_panel(window, cx)));
        if self.store.features.iter().any(|f| f == "throughput") {
            sections.push(("Throughput", "tp-reload", self.throughput_panel(window, cx)));
        }
        sections.push(("Appearance", "set-theme", appearance.into_any_element()));
        sections.push((
            "Shortcuts",
            "set-jump-Shortcuts",
            vstack(16.).child(keys).child(about).into_any_element(),
        ));

        let mut links = hstack(4.).child(sm(t.text_tertiary, "Jump to").mr(px(4.)));
        let mut scroll =
            col().id("page").size_full().overflow_y_scroll().track_scroll(&self.page_scroll).on_scroll_wheel(
                cx.listener(|this, _, w, cx| {
                    this.reveal_shortcuts = false;
                    this.store.reveal_diagnostics = false;
                    if w.default_prevented() && this.close_menus() {
                        cx.notify();
                    }
                }),
            );
        for (i, (name, target, content)) in sections.into_iter().enumerate() {
            // Cloud and throughput rows can grow after the first frame. Follow them until
            // they settle, unless the user has scrolled or left the target control.
            if (self.reveal_shortcuts && name == "Shortcuts")
                || (self.store.reveal_diagnostics && name == "Diagnostics")
            {
                let focused = self.fh(target, cx).is_focused(window) && self.scroll_drag.is_none();
                if focused {
                    self.page_scroll.scroll_to_top_of_item(i);
                }
                let cloud_loading = self.cloud_on()
                    && (self.cloud.connections.is_loading()
                        || self.cloud.providers.is_loading()
                        || self.cloud.instances.is_loading());
                let throughput_loading =
                    self.store.features.iter().any(|f| f == "throughput") && self.throughput.is_loading();
                if name == "Diagnostics" {
                    self.store.reveal_diagnostics = focused && cloud_loading;
                } else {
                    self.reveal_shortcuts = focused && (cloud_loading || throughput_loading);
                }
            }
            let key = format!("set-jump-{name}");
            let link = hstack(4.)
                .id(SharedString::from(key.clone()))
                .accessible(name, folo_ui::AccessibleRole::Button)
                .h(px(28.))
                .px(px(8.))
                .rounded(px(radius::SM))
                .cursor_pointer()
                .hover(|s| s.bg(t.bg_hover))
                .active(|s| s.bg(t.bg_active))
                .child(sm(t.text_primary, name).med());
            links = links.child(self.bind(
                link,
                &key,
                radius::SM,
                window,
                cx,
                act(move |this, w, cx| {
                    this.close_menus();
                    this.reveal_shortcuts = name == "Shortcuts";
                    this.store.reveal_diagnostics = name == "Diagnostics";
                    this.page_scroll.scroll_to_top_of_item(i);
                    this.focus_key(target, w, cx);
                    cx.notify();
                }),
            ));
            scroll = scroll.child(
                div()
                    .w_full()
                    .flex_none()
                    .px(px(self.gutter()))
                    .pt(px(16.))
                    .child(div().w_full().max_w(px(COLUMN_MAX)).mx_auto().child(content)),
            );
        }
        let header = page_header(
            &t,
            "Settings",
            "Preferences are stored on this computer.",
            vec![links.into_any_element()],
        );
        col()
            .size_full()
            .child(
                div()
                    .flex_none()
                    .px(px(self.gutter()))
                    .pt(px(20.))
                    .child(header.w_full().max_w(px(COLUMN_MAX)).mx_auto().rule_b(&t).pb(px(12.))),
            )
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .child(scroll.child(div().flex_none().h(px(32.))))
                    .children(self.scroll_chrome(self.page_scroll.clone(), t.bg_app, 0., 0., cx)),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::studio_url;
    use crate::api::Backend;
    use crate::app::test_helpers::AppHarness;
    use crate::app::{Route, ServerMode};
    use crate::store::Load;
    use crate::theme::Mode;
    use folo_test_support::TestDir;
    use folo_ui::px;

    #[test]
    fn section_links_scroll_and_continue_tab_order_with_or_without_server_features() {
        let mut h = AppHarness::open_keys(960., 620., Mode::Light);
        h.nav(Route::Settings);
        h.activate_settle("set-jump-Cloud");
        assert!(h.is_focused("cloud-connect"));
        h.activate_settle("set-jump-Throughput");
        assert!(h.is_focused("tp-reload"));
        h.activate_settle("set-jump-Appearance");
        assert!(h.is_focused("set-theme"));
        let offset = h.read(|t| t.page_scroll.offset().y);
        assert!(offset < px(-400.));
        h.press_settle("tab");
        assert!(h.is_focused("set-dark-theme"));
        assert_eq!(h.read(|t| t.page_scroll.offset().y), offset);
        h.focus("set-jump-Shortcuts");
        h.press_settle("space");
        assert!(h.is_focused("set-jump-Shortcuts"));
        assert!(h.read(|t| t.page_scroll.offset().y < offset));
        h.activate_settle("set-jump-Connection");
        assert!(h.is_focused("set-server"));
        assert_eq!(h.read(|t| t.page_scroll.offset().y), px(0.));

        h.drive_settle(|this, _, cx| {
            this.store.features.clear();
            cx.notify();
        });
        assert!(!h.is_mounted("set-jump-Cloud") && !h.is_mounted("set-jump-Throughput"));
        h.activate_settle("set-jump-Appearance");
        assert!(h.is_focused("set-theme"));
        assert!(h.read(|t| t.page_scroll.offset().y < px(-200.)));
    }

    #[test]
    fn every_page_shortcut_is_listed() {
        for n in ["1", "2", "3", "4", "5", "6", "7", "8"] {
            assert!(super::GO_TO_KEYS.iter().any(|(_, k)| *k == ["Ctrl", n]), "Ctrl {n}");
        }
        assert!(super::GO_TO_KEYS.iter().any(|(name, k)| *name == "Benchmarks" && *k == ["Ctrl", "5"]));
        assert!(super::GO_TO_KEYS.iter().any(|(name, k)| *name == "Playground" && *k == ["Ctrl", "6"]));
        assert!(super::GO_TO_KEYS.iter().any(|(name, k)| *name == "World Models" && *k == ["Ctrl", "8"]));
    }

    #[test]
    fn studio_url_requires_valid_credential_free_local_server() {
        for (m, c, u, want) in [
            (ServerMode::Mock, true, Some("http://127.0.0.1:7878"), None),
            (ServerMode::Local, false, Some("http://127.0.0.1:7878"), None),
            (ServerMode::Local, true, Some("http://127.0.0.1:99999"), None),
            (ServerMode::Local, true, Some("https://user:pass@host:7878"), None),
            (ServerMode::Local, true, Some("HTTP://127.0.0.1:7878/"), Some("http://127.0.0.1:7878")),
            (ServerMode::Local, true, Some("10.0.0.5:7878"), Some("http://10.0.0.5:7878")),
        ] {
            assert_eq!(studio_url(m, c, u).as_deref(), want);
        }
    }

    #[test]
    fn sidebar_toggle_and_ctrl_5_6_shortcuts_work() {
        let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);

        h.press("ctrl-5");
        assert_eq!(h.read(|t| t.route.clone()), Route::Benches);
        h.press("ctrl-6");
        assert_eq!(h.read(|t| t.route.clone()), Route::Playground);

        let wide_content = h.drive(|t, w, _| {
            assert!(!t.sidebar_collapsed && !t.sidebar_compact(w));
            t.content_width(w)
        });
        h.press("ctrl-b");
        let collapsed_content = h.drive(|t, w, _| {
            assert!(t.sidebar_collapsed && t.sidebar_compact(w));
            t.content_width(w)
        });
        assert!(
            collapsed_content > wide_content,
            "collapsing sidebar widens content ({collapsed_content} <= {wide_content})"
        );

        h.activate("nav-sidebar-toggle");
        assert!(!h.read(|t| t.sidebar_collapsed));
        h.focus("nav-sidebar-toggle");
        h.press("f6");
        assert!(
            h.is_focused("titlebar-search"),
            "F6 from nav-sidebar-toggle cycles out of the sidebar region to titlebar-search"
        );

        let themes_dir = TestDir::new("desktop-themes-open");
        let missing_themes = themes_dir.path().join("themes");
        assert!(!missing_themes.exists());
        let ok_health = crate::api::mock::MockBackend::new(4200, true).health().unwrap();
        h.drive_frame(|this, w, cx| {
            this.themes.folder = Some(missing_themes.clone());
            (this.server_mode, this.connected_url, this.store.health) =
                (ServerMode::Local, Some("http://127.0.0.1:7878".into()), Load::Ready(ok_health));
            this.server_url.update(cx, |i, cx| i.set_text("http://unsubmitted:9999", cx));
            this.navigate(Route::Settings, w, cx);
        });
        h.activate("set-themes-open");
        assert!(missing_themes.is_dir(), "Open folder creates the custom themes directory");

        h.activate("set-studio-copy");
        assert_eq!(
            (h.clipboard(), h.last_toast_pair().0),
            ("http://127.0.0.1:7878".into(), "Studio URL copied".into())
        );

        let mut narrow = AppHarness::open_keys(1000., 700., Mode::Dark);
        narrow.press("ctrl-b");
        narrow.drive_frame(|this, w, cx| {
            assert!(this.narrow && this.sidebar_compact(w) && !this.sidebar_collapsed);
            this.open_palette(w, cx);
        });
        narrow.read(|this| {
            let p = this.palette.as_ref().unwrap();
            assert!(
                !p.shown.is_empty() && p.shown.iter().all(|(_, t)| !t.to_lowercase().contains("sidebar"))
            );
        });
    }
}
