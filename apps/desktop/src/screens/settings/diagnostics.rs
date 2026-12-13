//! A shareable snapshot of the active connection. Like Studio, use the system
//! request for latency. Never forward arbitrary server strings to the clipboard.
use folo_ui::{
    AccessibleRole, AnyElement, ClipboardItem, Context, InteractiveElement, IntoElement, ParentElement,
    Window,
};

use super::{help_rich, hstack, panel_col, settings_row, sm_tnum};
use crate::app::{FoloApp, ServerMode};
use crate::theme::{Mode, theme};
use crate::ui::{Tone, panel_header};

// Both the report and the on-screen list use these public labels. An extension's
// arbitrary feature string might contain a private path, host or access token.
const TOOLS: &[(&str, &str)] = &[
    (folo_api::FEATURE_WORLD_MODELS, "World Models"),
    (folo_api::FEATURE_WORLD_RL, "RL Lab"),
    (folo_api::FEATURE_RL, "RL Studio"),
    ("predict_options", "SAHI and TTA"),
    (folo_api::FEATURE_AGENT_LABELING, "Labeling"),
    (folo_api::FEATURE_VISION_BENCH, "Benchmarks"),
    (folo_api::FEATURE_CLOUD, "Cloud"),
    ("cloud_spot_resume", "Spot recovery"),
    (folo_api::FEATURE_THROUGHPUT, "Throughput"),
    (folo_api::FEATURE_QUEUE_CONTROL, "Run queue"),
    (folo_api::FEATURE_RUN_CLI, "Run commands"),
];

fn version(raw: &str) -> Option<String> {
    let mut parts = raw.split('.');
    let mut number = || {
        let part = parts.next()?;
        if part.len() > 5 || !part.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        part.parse::<u16>().ok()
    };
    let (major, minor, patch) = (number()?, number()?, number()?);
    parts.next().is_none().then(|| format!("v{major}.{minor}.{patch}"))
}

struct Snapshot {
    server: String,
    latency: String,
    hardware: String,
    tools: Vec<&'static str>,
    tools_pending: Option<&'static str>,
    environment: String,
}

impl Snapshot {
    fn tool_summary(&self) -> String {
        if let Some(state) = self.tools_pending {
            state.into()
        } else if self.tools.is_empty() {
            "No recognized tools reported".into()
        } else {
            self.tools.join(" · ")
        }
    }

    fn report(&self) -> String {
        format!(
            "FOLO Desktop {}\n{}\nServer: {}\nSystem request: {}\nHardware: {}\nTools: {}",
            env!("CARGO_PKG_VERSION"),
            self.environment,
            self.server,
            self.latency,
            self.hardware,
            self.tool_summary(),
        )
    }
}

impl FoloApp {
    fn diagnostics(&self, mode: Mode) -> Snapshot {
        let store = &self.store;
        let switching = self.connecting.is_some();
        let builtin = self.server_mode == ServerMode::Mock;
        let health = store.health.ready().filter(|_| !switching);
        let system = store.system.ready().filter(|_| !switching && !store.unreachable());
        let server = if switching {
            "Connecting".into()
        } else if store.unreachable() {
            "Disconnected".into()
        } else if builtin {
            "Built-in demo".into()
        } else if let Some(h) = health {
            let label = if h.mock { "Mock server" } else { "FOLO server" };
            version(&h.version).map_or_else(|| label.into(), |v| format!("{label} {v}"))
        } else if store.health.error().is_some() {
            "Health check failed".into()
        } else {
            "Checking server".into()
        };
        let latency = match (system, store.system_latency, store.system.error()) {
            _ if switching => "Connecting".into(),
            _ if store.unreachable() => "Unavailable".into(),
            (_, _, Some(error)) => match error.code.as_str() {
                "server_unreachable" => "Unavailable",
                "timeout" | "request_timeout" => "Request timed out",
                "unauthorized" | "forbidden" => "Access denied",
                "invalid_response" | "not_folo" => "Invalid response",
                _ => "Request failed",
            }
            .into(),
            _ if builtin => "No network".into(),
            (Some(_), Some(d), None) if d.as_millis() == 0 => "<1 ms".into(),
            (Some(_), Some(d), None) => format!("{} ms", d.as_millis()),
            _ => "Checking…".into(),
        };
        let pending = if switching {
            "Connecting"
        } else if store.unreachable() || store.system.error().is_some() {
            "Unavailable"
        } else {
            "Checking…"
        };
        let hardware = system.map_or_else(
            || pending.to_owned(),
            |s| {
                let device = match store.capabilities.as_ref().map(|c| c.device.as_str()) {
                    Some("cpu") => " · Auto CPU",
                    Some(d) if d.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok()).is_some() => {
                        " · Auto GPU"
                    }
                    _ => "",
                };
                let gpus = s.gpus.len();
                let ram = s.memory.total_bytes as f64 / 1_073_741_824.;
                let threads = s.cpu.threads;
                format!(
                    "{threads} CPU thread{} · {ram:.1} GiB RAM · {gpus} GPU{}{device}",
                    if threads == 1 { "" } else { "s" },
                    if gpus == 1 { "" } else { "s" }
                )
            },
        );
        let tools_pending = system.is_none().then_some(pending);
        let tools = TOOLS
            .iter()
            .filter(|(key, _)| tools_pending.is_none() && store.features.iter().any(|f| f == key))
            .map(|&(_, name)| name)
            .collect();
        let environment =
            format!("{} · {} · {} theme", std::env::consts::OS, std::env::consts::ARCH, mode.as_str());
        Snapshot { server, latency, hardware, tools, tools_pending, environment }
    }

    pub(super) fn diagnostics_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let info = self.diagnostics(t.mode);
        let tools = info.tool_summary();
        let checking = self.store.system_check_requested;
        let readout = if !window.accessibility_requested() {
            String::new()
        } else if checking {
            "Checking server".into()
        } else {
            info.report().replace('\n', ". ")
        };
        let copy_status =
            self.store.diagnostics_copy_status.unwrap_or("Copy a report without addresses or credentials");
        let mut ui = self.kit(window, cx);
        let check = ui
            .sec(
                "set-check-system",
                if checking { "Checking…" } else { "Refresh" },
                Some("icons/refresh-cw.svg"),
                |app, _, cx| {
                    if app.connecting.is_some() || app.hold_loading {
                        app.toast(Tone::Neutral, "Waiting for the connection", None, cx);
                    } else {
                        app.store.system_check_requested = true;
                        app.refresh_system(cx);
                        cx.notify();
                    }
                },
            )
            .accessible("Refresh diagnostics", AccessibleRole::StatusButton { value: readout.into() });
        let copy = ui
            .sec("set-copy-diagnostics", "Copy diagnostics", Some("icons/copy.svg"), |app, _, cx| {
                let report = app.diagnostics(theme(cx).mode).report();
                cx.write_to_clipboard(ClipboardItem::new_string(report.clone()));
                if cx
                    .read_from_clipboard()
                    .and_then(|item| item.text())
                    .is_some_and(|text| text.replace("\r\n", "\n") == report)
                {
                    app.store.diagnostics_copy_status = Some("Diagnostics copied");
                    app.toast(Tone::Success, "Diagnostics copied", None, cx);
                } else {
                    app.store.diagnostics_copy_status = Some("Could not confirm the copy");
                    app.toast(
                        Tone::Neutral,
                        "Could not confirm the copy",
                        Some("Try copying again.".into()),
                        cx,
                    );
                }
            })
            .accessible("Copy diagnostics", AccessibleRole::StatusButton { value: copy_status.into() });
        let row = |title: &str, help: &str, control: AnyElement| {
            settings_row(&t, title, help_rich(&t, help), control)
        };
        let value = |s: String| sm_tnum(t.text_primary, s).into_any_element();
        let count = if info.tools_pending.is_none() { info.tools.len().to_string() } else { "—".into() };
        panel_col(&t)
            .child(panel_header(&t, "Diagnostics"))
            .child(row(
                "Server and latency",
                &info.server,
                hstack(12.).child(sm_tnum(t.text_primary, info.latency)).child(check).into_any_element(),
            ))
            .child(row(
                "Server hardware",
                "Resources reported by the connected server.",
                value(info.hardware),
            ))
            .child(row("Available tools", &tools, value(count)))
            .child(row(
                "Desktop environment",
                &info.environment,
                value(format!("v{}", env!("CARGO_PKG_VERSION"))),
            ))
            .child(row(
                "Bug report summary",
                "Copy these details without server addresses, credentials, paths or error messages.",
                copy.into_any_element(),
            ))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::api::http::HttpBackend;
    use crate::app::Route;
    use crate::app::test_helpers::{AppHarness, err_load};

    #[test]
    fn diagnostics_copy_only_recognized_facts_and_follow_the_active_connection() {
        assert_eq!(version("0.12.3").as_deref(), Some("v0.12.3"));
        for unsafe_input in ["1.2", "123456.0.1", "0.3.7\nextra", "1.2.3.4", "1.2.3+workspace"] {
            assert_eq!(version(unsafe_input), None);
        }
        let mut h = AppHarness::open_keys(960., 620., Mode::Light);
        h.nav(Route::Settings);
        h.activate_settle("set-jump-Diagnostics");
        h.assert_focused("set-check-system");
        let seq = h.read(|app| app.system_seq);
        h.activate_settle("set-check-system");
        h.check(|app| app.system_seq == seq + 1 && !app.store.system_check_requested);
        h.activate_settle("set-copy-diagnostics");
        let demo = h.clipboard();
        assert!(demo.contains("Built-in demo") && demo.contains("No network"));
        h.mutate_settle(|app| {
            app.server_mode = ServerMode::Local;
            let store = &mut app.store;
            let health = store.health.ready_mut().unwrap();
            health.mock = false;
            health.version = "0.1.0+private".into();
            store.system.ready_mut().unwrap().cpu.name = "private hardware label".into();
            store.data_dir = Some("private folder".into());
            store.features = vec!["private token".into(), "world_rl".into(), "world_rl".into()];
            store.system_latency = Some(Duration::from_micros(300));
            app.connected_url = Some("https://private.example/secret".into());
        });
        h.activate_settle("set-copy-diagnostics");
        let live = h.clipboard();
        assert!(live.contains("<1 ms") && live.contains("CPU thread") && live.ends_with("Tools: RL Lab"));
        assert!(!live.contains("private") && !live.contains("secret"));
        h.upd_cx(|app, _| {
            app.connecting = Some("private destination".into());
            let switching = app.diagnostics(Mode::Light).report();
            assert!(switching.contains("Hardware: Connecting") && switching.contains("Tools: Connecting"));
            assert!(!switching.contains("private") && !switching.contains("CPU thread"));
            app.connecting = None;
            app.store.system = crate::store::Load::Loading;
            let loading = app.diagnostics(Mode::Light).report();
            assert!(loading.contains("Hardware: Checking…") && loading.contains("Tools: Checking…"));
        });
        h.mutate_settle(|app| {
            app.store.system = err_load("invalid_response", "private error");
            assert_eq!(app.diagnostics(Mode::Light).latency, "Invalid response");
            app.store.system = err_load("server_unreachable", "private error");
        });
        h.activate_settle("set-copy-diagnostics");
        let failed = h.clipboard();
        assert!(failed.contains("System request: Unavailable") && failed.contains("Tools: Unavailable"));
        assert!(!failed.contains("private") && !failed.contains("CPU thread") && !failed.contains("RL Lab"));
    }

    #[test]
    #[ignore = "requires an isolated FOLO server"]
    fn live_settings_diagnostics() {
        let origin = std::env::var("FOLO_DIAGNOSTICS_TEST_SERVER").expect("provide a local server");
        let api = Arc::new(HttpBackend::new(&origin));
        for (mode, width, height, scene) in
            [(Mode::Dark, 1440., 960., "diagnostics"), (Mode::Light, 960., 620., "diagnostics-compact")]
        {
            let mut h = AppHarness::open_live(api.clone(), width, height, mode);
            h.nav(Route::Settings);
            h.activate_settle("set-jump-Diagnostics");
            h.assert_focused("set-check-system");
            h.activate_settle("set-check-system");
            h.check(|app| app.store.system_latency.is_some() && !app.store.system_check_requested);
            h.capture_live(scene);
            h.activate_settle("set-copy-diagnostics");
            let report = h.clipboard();
            assert!(report.contains(" ms") && report.contains("CPU thread") && !report.contains(&origin));
            if let Some(dir) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
                std::fs::write(std::path::PathBuf::from(dir).join(format!("{scene}.txt")), report).unwrap();
            }
        }
    }
}
