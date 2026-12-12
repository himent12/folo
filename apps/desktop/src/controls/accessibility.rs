//! Public descriptions for shared controls. Never use element IDs or arbitrary option text as labels.

use crate::app::{FoloApp, Route};
use crate::charts::nearest;
use folo_ui::{AccessibleRole, SharedString};

pub(super) fn slider_name(key: &str) -> Option<&'static str> {
    Some(match key {
        "play-conf" => "Confidence",
        "play-iou" => "IoU threshold",
        "sample-conf" => "Sample confidence",
        "nr-epochs" => "Epochs slider",
        "nr-lr0" => "Learning rate slider",
        "nr-close" => "Final epochs without mosaic slider",
        "nr-mosaic" => "Mosaic",
        "nr-mixup" => "Mixup",
        "nr-fliplr" => "Horizontal flip",
        "nr-scale" => "Scale jitter",
        _ => return None,
    })
}

pub(super) fn dropdown(
    key: &str,
    selected: usize,
    highlight: usize,
    open: bool,
    disabled: &[bool],
) -> Option<(&'static str, AccessibleRole)> {
    let name = match key {
        "nr-dataset" => "Training dataset",
        "nr-weights" => "Start from",
        "nr-run-on" => "Training location",
        "nr-gpu" => "Cloud GPU",
        "play-model" => "Model",
        "play-model-b" => "Model B",
        "samples-epoch" => "Sample epoch",
        _ => return None,
    };
    // Lists can contain paths, IDs or account names. Announce the position and state only.
    let n = disabled.len();
    let value = if n == 0 {
        "No options".into()
    } else if highlight >= n {
        "No selection".into()
    } else {
        let state = if disabled[highlight] {
            "unavailable"
        } else if highlight == selected {
            "selected"
        } else {
            "highlighted"
        };
        let option = if key == "nr-run-on" && highlight == 0 { "This machine, " } else { "" };
        format!("{option}{} of {n}, {state}", highlight + 1).into()
    };
    Some((name, AccessibleRole::ComboBox { value, expanded: open, enabled: disabled.contains(&false) }))
}

pub(super) fn choice(
    key: &str,
    selected: Option<&str>,
    enabled: bool,
) -> Option<(&'static str, AccessibleRole)> {
    let name = match key {
        "nr-arch-fam" => "Architecture",
        "nr-arch" => "Model scale",
        "nr-batch" => "Batch size",
        "nr-imgsz" => "Image size",
        "nr-opt" => "Optimizer",
        "nr-device" => "Device",
        "play-mode" => "Playground mode",
        "play-target" => "Inference location",
        "run-loss-smooth" => "Loss smoothing",
        "run-loss-scale" => "Loss scale",
        "run-x-fit" => "Epoch range",
        _ => return None,
    };
    let value = match selected {
        None => "No selection".into(),
        Some(text @ ("Auto" | "GPU 0" | "CPU")) if key == "nr-device" => SharedString::new(text),
        Some(_) if key == "nr-device" => "Custom device".into(),
        // Only the fixed presets and generated numeric labels listed above.
        Some(text) => SharedString::new(text),
    };
    Some((name, AccessibleRole::Choice { value, enabled }))
}

impl FoloApp {
    /// Read the same epoch cursor as the Run charts. Only use numbers and fixed metric names.
    pub(super) fn run_chart_readout(&self, step: f32) -> SharedString {
        let Route::Run(id) = &self.route else { return "No run".into() };
        let Some(data) = self.store.run_data.get(id).and_then(|d| d.ready()) else {
            return "Waiting for metrics".into();
        };
        let d = data.derived();
        let at = self.chart_hover.map(|f| f / step);
        let title = match self.chart_hover_on {
            Some("run-loss") => "Raw training loss",
            Some("run-pr") => "Precision and recall",
            Some("run-lr") => "Learning rate",
            Some("run-ips") => "Throughput",
            _ => "Validation",
        };
        let mut result = String::with_capacity(112);
        result.push_str(title);
        let mut first = true;
        let mut add = |name: &str, pts: &[(f32, f32)]| {
            use std::fmt::Write;
            let Some(i) = nearest(pts, at.unwrap_or(f32::MAX)) else { return };
            let (x, y) = pts[i];
            if first {
                let _ = write!(result, ", epoch {:.0}", x.ceil());
                first = false;
            }
            if y.abs() < 0.001 && y != 0.0 {
                let _ = write!(result, ", {name} {y:.3e}");
            } else {
                let _ = write!(result, ", {name} {y:.3}");
            }
        };
        match self.chart_hover_on {
            Some("run-loss") => {
                for (i, name) in ["box", "classification", "DFL", "total"].iter().enumerate() {
                    if self.loss_parts[i] {
                        add(name, &d.loss[i]);
                    }
                }
            }
            Some("run-pr") => {
                add("precision", &d.precision);
                add("recall", &d.recall);
            }
            Some("run-lr") => add("rate", &d.lr),
            Some("run-ips") => add("images per second", &d.ips),
            _ => {
                add("mAP50-95", &d.map50_95);
                add("mAP50", &d.map50);
            }
        }
        if first {
            result.push_str(", no recorded values");
        }
        result.into()
    }

    /// Match the actual entity. Placeholders and visible labels are never authorization to read a field.
    pub(crate) fn dialog_field(
        &self,
        input: &folo_ui::Entity<crate::input::TextInput>,
    ) -> Option<crate::input::PublicField> {
        use crate::input::PublicField::{Label, Number};
        let f = self.new_run.as_ref()?;
        [
            (&f.name, Label("Run name")),
            (&f.epochs_input, Number("Epochs")),
            (&f.lr_input, Number("Learning rate")),
            (&f.close_input, Number("Final epochs without mosaic")),
            (&f.hours_input, Number("Maximum hours")),
        ]
        .into_iter()
        .find_map(|(entity, field)| (entity.entity_id() == input.entity_id()).then_some(field))
    }
}
