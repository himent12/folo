//! The Settings page: connection, appearance, keyboard shortcuts and about.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, col, dot, help_rich, hstack, panel_col, settings_row, sm, text_box, vstack};
use crate::app::{FoloApp, ServerMode};
use crate::controls::Btn;
use crate::screens::page_header;
use crate::store::Load;
use crate::theme::{theme, ty};
use crate::ui::*;

pub(super) const COLUMN_MAX: f32 = 880.;

const GO_TO_KEYS: [(&str, &[&str]); 11] = [
    ("Overview", &["Ctrl", "1"]),
    ("Datasets", &["Ctrl", "2"]),
    ("Runs", &["Ctrl", "3"]),
    ("Models", &["Ctrl", "4"]),
    ("Benchmarks", &["Ctrl", "5"]),
    ("Playground", &["Ctrl", "6"]),
    ("Labeling", &["Ctrl", "7"]),
    ("World Models", &["Ctrl", "8"]),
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
    pub fn settings(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let header = page_header(&t, "Settings", "Preferences are stored on this computer.", vec![])
            .w_full()
            .max_w(px(COLUMN_MAX))
            .mx_auto();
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
        let keys = panel_col(&t).child(panel_header(&t, "Keyboard")).child(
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
        let body = vstack(16.)
            .w_full()
            .max_w(px(COLUMN_MAX))
            .mx_auto()
            .child(connection)
            .when(self.cloud_on(), |d| {
                d.child(self.cloud_panel(window, cx)).children(self.instances_panel(window, cx))
            })
            .when(self.store.features.iter().any(|f| f == "throughput"), |d| {
                d.child(self.throughput_panel(window, cx))
            })
            .child(appearance)
            .child(keys)
            .child(about);
        self.page_frame(&t, header, body, cx)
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
            (ServerMode::Local, true, None, None),
            (ServerMode::Local, true, Some("http://127.0.0.1:99999"), None),
            (ServerMode::Local, true, Some("https://user:pass@host:7878"), None),
            (ServerMode::Local, true, Some("http://127.0.0.1:54321/"), Some("http://127.0.0.1:54321")),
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
