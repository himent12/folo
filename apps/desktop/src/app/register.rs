//! Add a dataset by its path on the connected server. The browse dialog only
//! fills the path field, so remote paths never go through host path resolution.
use folo_ui::{App, Context, Entity, Focusable, Subscription, Window};

use super::actions::picked;
use super::{FoloApp, set_input, text_input};
use crate::api::{ApiError, DatasetFormat, RegisterDataset};
use crate::input::{InputEvent, TextInput};
use crate::ui::Tone;

pub(crate) struct RegisterForm {
    pub path: Entity<TextInput>,
    pub name: Entity<TextInput>,
    pub format: usize,
    pub submitting: bool,
    pub error: Option<ApiError>,
    _listeners: [Subscription; 2],
}

pub(crate) struct FolderFields {
    pub name: String,
    pub path: String,
    pub format: DatasetFormat,
}

fn clean_path(raw: &str) -> &str {
    let value = raw.trim();
    for quote in ['"', '\''] {
        if let Some(inner) = value.strip_prefix(quote).and_then(|v| v.strip_suffix(quote)) {
            return inner.trim();
        }
    }
    value
}

fn folder_name(path: &str) -> String {
    let mut parts = path.rsplit(['/', '\\']).filter(|v| !v.is_empty());
    let last = parts.next().unwrap_or_default();
    let mut base = last;
    if let Some((stem, ext)) = last.rsplit_once('.') {
        if ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml") {
            base = parts.next().unwrap_or(last);
        } else if ext.eq_ignore_ascii_case("json") {
            base = if parts.next().is_some_and(|v| v.eq_ignore_ascii_case("annotations")) {
                parts.next().unwrap_or(stem)
            } else {
                stem
            };
        }
    }
    let mut name = String::new();
    for c in base.chars() {
        if c.is_ascii_alphanumeric() {
            name.push(c);
        } else if !name.is_empty() {
            if matches!(c, '.' | '_') {
                name.push(c);
            } else if !name.ends_with('-') {
                name.push('-');
            }
        }
        if name.len() == 64 {
            break;
        }
    }
    name.truncate(name.trim_end_matches(['.', '_', '-']).len());
    name
}

impl RegisterForm {
    pub(crate) fn fields(&self, cx: &App) -> FolderFields {
        let path = clean_path(&self.path.read(cx).text()).to_owned();
        let name = self.name.read(cx).text().trim().to_owned();
        FolderFields {
            name,
            path,
            format: [DatasetFormat::Auto, DatasetFormat::Yolo, DatasetFormat::Coco][self.format],
        }
    }
}

impl FolderFields {
    pub(crate) fn path_error(&self) -> Option<&'static str> {
        let full = self.path.starts_with(['/', '\\'])
            || matches!(self.path.as_bytes(), [drive, b':', b'/' | b'\\', ..] if drive.is_ascii_alphabetic());
        (!full || self.path.contains(['\0', '\r', '\n'])).then_some("Enter a full path on the server.")
    }

    pub(crate) fn name_error(&self) -> Option<&'static str> {
        (!self.name.is_empty()
            && (self.name.len() > 64
                || !self.name.as_bytes()[0].is_ascii_alphanumeric()
                || !self.name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))))
        .then_some("Start with a letter or digit. Use up to 64 letters, digits, dots, dashes or underscores.")
    }
}

impl FoloApp {
    /// Open the registration form, preserving the native folder picker as a shortcut.
    pub fn add_dataset_folder(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.register.is_some()
            || !self.require_server(
                "Registering folders needs folo serve",
                "The built-in demo has a fixed set of datasets.",
                cx,
            )
        {
            return;
        }
        self.remember_focus(w, cx);
        let path = text_input("/data/parts or D:/datasets/parts", "", cx);
        let name = text_input("Use the folder name", "", cx);
        let listeners = [&path, &name].map(|input| {
            cx.subscribe(input, |app, _, InputEvent::Changed(_), cx| {
                if let Some(f) = &mut app.register {
                    f.error = None;
                    cx.notify();
                }
            })
        });
        w.focus(&path.read(cx).focus_handle(cx));
        self.register = Some(RegisterForm {
            path,
            name,
            format: 0,
            submitting: false,
            error: None,
            _listeners: listeners,
        });
        cx.notify();
    }

    pub(crate) fn browse_dataset(&mut self, cx: &mut Context<Self>) {
        let Some(f) = self.register.as_ref().filter(|f| !f.submitting) else { return };
        let field = f.path.clone();
        let rx = cx.prompt_for_paths(folo_ui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose dataset folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Some(p) = picked(&this, rx.await, cx) {
                this.update(cx, |app, cx| {
                    if app
                        .register
                        .as_ref()
                        .is_some_and(|f| !f.submitting && f.path.entity_id() == field.entity_id())
                    {
                        set_input(&field, p.to_string_lossy().into_owned(), cx);
                        cx.notify();
                    }
                })
                .ok();
            }
        })
        .detach();
    }

    pub(crate) fn close_register(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.register.take().is_some_and(|f| f.submitting) {
            self.toast(
                Tone::Info,
                "Indexing in the background",
                Some("The dataset will appear when it's ready.".into()),
                cx,
            );
        }
        self.restore_focus(w);
        cx.notify();
    }

    /// Use Studio's naming convention, including a unique suffix for a known folder name.
    pub(crate) fn dataset_name_suggestion(&self, path: &str) -> String {
        let base = folder_name(path);
        let list = self.store.datasets.ready().map(Vec::as_slice).unwrap_or_default();
        let mut name = base.clone();
        for n in 2.. {
            if name.is_empty() || !list.iter().any(|d| d.name.eq_ignore_ascii_case(&name)) {
                break;
            }
            let suffix = format!("-{n}");
            name = base[..base.len().min(64 - suffix.len())].to_string() + &suffix;
        }
        name
    }

    pub(crate) fn submit_register(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let Some(form) = self.register.as_ref().filter(|f| !f.submitting) else { return };
        let fields = form.fields(cx);
        if fields.name_error().is_some() || fields.path_error().is_some() {
            return;
        }
        // Only the server can reserve a unique folder-derived name while holding the registry lock.
        let req = RegisterDataset {
            name: (!fields.name.is_empty()).then_some(fields.name),
            path: fields.path,
            format: fields.format,
        };
        let field = form.path.clone();
        let f = self.register.as_mut().unwrap();
        f.submitting = true;
        f.error = None;
        cx.notify();
        self.fetch(
            cx,
            move |api| api.register_dataset(&req),
            move |app, result, cx| {
                let current = app.register.as_mut().filter(|f| f.path.entity_id() == field.entity_id());
                match result {
                    Ok(ds) => {
                        if current.is_some() {
                            app.register = None;
                            app.restore_pending = true;
                        }
                        app.dataset_added(ds, "Added", cx);
                    }
                    Err(e) => match current {
                        Some(f) => {
                            f.submitting = false;
                            f.error = Some(e);
                        }
                        None => app.toast_api_err(e, cx),
                    },
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_paths_accept_other_platforms_and_keep_the_original_separators() {
        for (path, expected) in [
            (r#""D:\My Datasets\Parts\data.yaml""#, "Parts"),
            ("'/srv/data/Aircraft Parts/annotations/instances_val.json'", "Aircraft-Parts"),
            (r"\\server\vision\sample-set\", "sample-set"),
            ("/srv/test/instances.json", "instances"),
        ] {
            let fields = FolderFields {
                path: clean_path(path).to_owned(),
                name: String::new(),
                format: DatasetFormat::Auto,
            };
            assert!(fields.path_error().is_none());
            assert_eq!(folder_name(&fields.path), expected);
        }
        assert_eq!(clean_path(r#" "D:\Data Set" "#), r"D:\Data Set");
        for raw in ["", "local", "C:relative", "https://example.test", "/one\n/two"] {
            let fields = FolderFields { path: raw.to_owned(), name: "!".into(), format: DatasetFormat::Auto };
            assert!(fields.path_error().is_some() && fields.name_error().is_some());
        }
    }

    #[test]
    fn remote_registration_keeps_the_fields_for_retry_and_submits_once() {
        use std::sync::{Arc, Mutex};

        use crate::api::mock::MockBackend;
        use crate::api::{ApiResult, Backend, Dataset, ExportResult, Health, SystemResponse};
        use crate::app::test_helpers::{AppHarness, delegate_backend_core};
        use crate::app::{Route, ServerMode};
        use crate::theme::Mode;

        struct RegistrationBackend {
            inner: MockBackend,
            requests: Mutex<Vec<RegisterDataset>>,
        }
        impl Backend for RegistrationBackend {
            delegate_backend_core!();

            fn health(&self) -> ApiResult<Health> {
                self.inner.health()
            }

            fn system(&self) -> ApiResult<SystemResponse> {
                self.inner.system()
            }

            fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult> {
                self.inner.export_model(id, format)
            }

            fn is_remote(&self) -> bool {
                true
            }

            fn register_dataset(&self, request: &RegisterDataset) -> ApiResult<Dataset> {
                self.requests.lock().unwrap().push(request.clone());
                if request.path != "/srv/data/parts" {
                    return Err(ApiError::new("path_not_found", "Check the path on the server."));
                }
                self.inner.dataset("ds_8f2c")
            }
        }

        let api =
            Arc::new(RegistrationBackend { inner: MockBackend::new(0, true), requests: Mutex::default() });
        let mut h = AppHarness::open_api_keys(api.clone(), 960., 620., Mode::Dark);
        h.nav(Route::Datasets);
        h.mutate_settle(|t| t.server_mode = ServerMode::Local);
        h.activate_settle("ds-add");
        h.assert_keys(&["reg-format", "reg-browse", "reg-cancel"]);
        h.act_settle(|t, cx| {
            let f = t.register.as_ref().unwrap();
            t.set_text(&f.path, "relative", cx);
            t.set_text(&f.name, "new-parts", cx);
            t.submit_register(cx);
        });
        assert!(api.requests.lock().unwrap().is_empty());
        h.focus("reg-format");
        h.press("end");
        h.act_settle(|t, cx| {
            t.set_text(&t.register.as_ref().unwrap().path, "/bad/path", cx);
            t.submit_register(cx);
            t.submit_register(cx);
        });
        assert_eq!(api.requests.lock().unwrap().len(), 1);
        h.act_settle(|t, cx| {
            let f = t.register.as_ref().unwrap();
            assert!(!f.submitting && f.error.as_ref().unwrap().code == "path_not_found");
            assert_eq!(f.fields(cx).name, "new-parts");
            assert_eq!(f.fields(cx).path, "/bad/path");
            assert_eq!(f.fields(cx).format, DatasetFormat::Coco);
            t.set_text(&f.path, r#""/srv/data/parts""#, cx);
        });
        h.activate_settle("reg-add");
        assert!(h.read(|t| t.register.is_none()));
        let calls = api.requests.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].name.as_deref(), Some("new-parts"));
        assert_eq!(calls[1].path, "/srv/data/parts");
        assert_eq!(calls[1].format, DatasetFormat::Coco);
        drop(calls);

        h.nav(Route::Datasets);
        h.activate_settle("ds-add");
        h.act_settle(|t, cx| {
            t.set_text(&t.register.as_ref().unwrap().path, "/srv/data/parts", cx);
            t.submit_register(cx);
        });
        let calls = api.requests.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert!(calls[2].name.is_none());
        assert!(serde_json::to_value(&calls[2]).unwrap().get("name").is_none());
    }
}
