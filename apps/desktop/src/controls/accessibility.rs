//! Public descriptions for shared controls. Never use element IDs or arbitrary option text as labels.

use crate::api::{Label, SplitsExt};
use crate::app::{FoloApp, Route};
use crate::charts::nearest;
use folo_ui::{AccessibleRole, SharedString};

pub(super) fn slider_name(key: &str) -> Option<&'static str> {
    Some(match key {
        "world-ep-frame" => "Episode frame",
        "play-conf" => "Confidence",
        "play-iou" => "IoU threshold",
        "sample-conf" => "Sample confidence",
        "rl-step" => "Policy replay step",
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
    detail: Option<String>,
) -> Option<(&'static str, AccessibleRole)> {
    let name = match key {
        "nr-dataset" => "Training dataset",
        "nr-weights" => "Start from",
        "nr-run-on" => "Training location",
        "nr-gpu" => "Cloud GPU",
        "nr-swarm" => "GPU swarm",
        "nr-preempt" => "Preemption retries",
        "play-model" => "Model",
        "play-model-b" => "Model B",
        "model-cmp-add" => "Add model",
        "model-cmp-slot-0" => "Baseline model",
        "model-cmp-slot-1" => "Model 2",
        "model-cmp-slot-2" => "Model 3",
        "model-cmp-slot-3" => "Model 4",
        "samples-epoch" => "Sample epoch",
        "label-class-picker" => "Annotation class",
        "world-ep-select" => "Select episode",
        "rl-metric" => "Learning curve metric",
        _ => return None,
    };
    // The detail is derived from public numeric fields and fixed presets, never the label.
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
        let mut position = format!("{} of {n}, {state}", highlight + 1);
        if let Some(detail) = detail {
            position.push_str(", ");
            position.push_str(&detail);
        }
        position.into()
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
        "model-cmp-ap" => "Average precision",
        "play-mode" => "Playground mode",
        "play-preset" => "Inference preset",
        "play-method" => "Inference method",
        "play-tile-size" => "Tile size in pixels",
        "play-overlap" => "Tile overlap",
        "play-scales" => "Test-time augmentation scales",
        "play-target" => "Inference location",
        "reg-format" => "Dataset format",
        "rl-env" => "Environment",
        "rl-budget" => "Policy iterations",
        "run-loss-smooth" => "Loss smoothing",
        "run-loss-scale" => "Loss scale",
        "run-x-fit" | "ov-x-fit" => "Epoch range",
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
    /// Describe the option under the keyboard cursor without disclosing a user-supplied name.
    pub(super) fn public_option(&self, key: &str, i: usize) -> Option<String> {
        fn describe_model(app: &FoloApp, m: &crate::api::Model) -> String {
            let arch = app.store.model_arch(m).as_str();
            let head = if app.model_e2e(m) { "end-to-end" } else { "NMS" };
            let map = m.metrics.as_ref().map_or(String::new(), |v| format!(", mAP {:.3}", v.map50_95));
            format!("{arch}, {} pixels, {head}{map}", m.imgsz)
        }
        Some(match key {
            "nr-dataset" => {
                let dataset = self.store.datasets.ready()?.get(i)?;
                format!(
                    "{} images, {} training, {} validation, {} classes",
                    dataset.splits.total(),
                    dataset.splits.train,
                    dataset.splits.val,
                    dataset.classes.len()
                )
            }
            "rl-metric" => (*crate::world::rl::METRICS.get(i)?).to_owned(),
            "world-ep-select" => {
                let state = &self.world.inspector;
                let ep = state.page.ready()?.episodes.get(i)?;
                format!("Episode {}, {}, {} frames", state.offset + i as u64 + 1, ep.split.label(), ep.frames)
            }
            "play-model" | "play-model-b" => describe_model(self, self.store.models.ready()?.get(i)?),
            "model-cmp-add" => describe_model(self, self.comparison_options(None).get(i)?),
            _ if key.starts_with("model-cmp-slot-") => {
                let slot = key.strip_prefix("model-cmp-slot-")?.parse::<usize>().ok()?;
                describe_model(self, self.comparison_options(Some(slot)).get(i)?)
            }
            "nr-weights" if i == 0 => "From scratch".into(),
            "nr-weights" => {
                let choices = self.nr_start_choices();
                let id = choices.get(i)?.id.as_ref()?;
                self.store
                    .models
                    .ready()?
                    .iter()
                    .find(|m| &m.id == id)
                    .map_or_else(|| "Saved checkpoint".into(), |m| describe_model(self, m))
            }
            "nr-run-on" if i == 0 => "This machine".into(),
            "nr-run-on" => match self.cloud.connections.ready()?.get(i - 1)?.provider.as_str() {
                "runpod" => "RunPod",
                "colab" => "Google Colab",
                "remote" => "Remote server",
                _ => "Cloud connection",
            }
            .into(),
            "nr-swarm" if i == 0 => "1 GPU".into(),
            "nr-swarm" => format!("{} GPUs", i + 1),
            "nr-preempt" if i == 0 => "Off".into(),
            "nr-preempt" if i == 1 => "1 retry".into(),
            "nr-preempt" => format!("{i} retries"),
            "nr-gpu" => {
                let id = self.new_run.as_ref()?.run_on.as_ref()?;
                let list = self.cloud.offers.get(id)?.ready()?;
                let offer = *crate::cloud::menu_order(&list.offers).get(i)?;
                let memory = if offer.vram_bytes > 0 {
                    let (amount, unit) = crate::ui::bytes(offer.vram_bytes);
                    format!(", {amount} {unit} VRAM")
                } else {
                    String::new()
                };
                format!("{} GPU{memory}, {}", offer.gpu_count, crate::ui::fmt_price(offer.price_per_hour))
            }
            "label-class-picker" => format!("Class {}", i + 1),
            "samples-epoch" => {
                let Route::Run(id) = &self.route else { return None };
                let latest = self.evaluated_epoch(self.store.run(id)?);
                if i == 0 {
                    format!("Latest, epoch {latest}")
                } else {
                    let past = crate::screens::runs::samples::sample_epochs(latest);
                    format!("Epoch {}", past.get(i - 1)?)
                }
            }
            _ => return None,
        })
    }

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
        if let Some(f) = &self.register {
            return [(&f.path, Label("Server path")), (&f.name, Label("Dataset name"))]
                .into_iter()
                .find_map(|(entity, field)| (entity.entity_id() == input.entity_id()).then_some(field));
        }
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
