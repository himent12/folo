//! Shared run/model identity descriptions, evaluation split labels, and end-to-end helpers.

use crate::api::*;

use super::FoloApp;

impl FoloApp {
    /// Run identity line: `"<arch> · <dataset>"`.
    pub fn run_meta(&self, r: &Run) -> String {
        format!("{} · {}", self.store.run_arch(r).as_str(), self.store.run_dataset_name(r))
    }

    /// Split a run's per-epoch scores come from (`"val"`, or `"train"` when val has 0 images).
    pub fn eval_split(&self, r: &Run) -> &'static str {
        self.store
            .dataset_summary(&r.config.dataset_id)
            .map_or("val", |d| if d.splits.val == 0 { "train" } else { "val" })
    }

    /// Title for the mAP chart matching [`Self::eval_split`].
    pub fn map_title(&self, r: &Run) -> &'static str {
        if self.eval_split(r) == "train" { "mAP on training images" } else { "Validation mAP" }
    }

    /// Shared run subtitle row (arch, optional e2e tag, dataset, device, precision, start time).
    pub fn run_subtitle(
        &self,
        t: &crate::theme::Theme,
        r: &Run,
        size: crate::theme::TypeStep,
        color: folo_ui::Hsla,
        id: &str,
    ) -> folo_ui::Div {
        let mut rest = vec![self.store.run_dataset_name(r)];
        match &r.cloud {
            Some(c) => rest.push(self.cloud_device(r, c)),
            None if r.started.is_some() => rest.push(crate::ui::device_label(&r.device)),
            None => {}
        }
        if r.config.amp {
            rest.push("mixed precision".into());
        }
        if let Some(s) = r.started.as_deref().and_then(crate::api::time::parse) {
            let now = self.store.api.now();
            let when = if r.status.is_active() {
                crate::api::time::ago_live(s, now)
            } else {
                crate::api::time::ago(s, now)
            };
            rest.push(format!("started {when}"));
        }
        let arch = self.store.run_arch(r);
        let tag = (r.config.head == Head::O2o).then(|| crate::ui::e2e_tag(t, format!("e2e-{id}-{}", r.id)));
        crate::ui::meta_row(size, color, arch.as_str(), tag, &rest)
    }

    /// True when `m` uses the NMS-free end-to-end one-to-one head (`Head::O2o`).
    pub fn model_e2e(&self, m: &Model) -> bool {
        m.head == Head::O2o
    }

    /// Tooltip help shown wherever an end-to-end badge appears.
    pub const E2E_HELP: &'static str =
        "End-to-end: predicts boxes directly, without non-maximum suppression (NMS)";
}
