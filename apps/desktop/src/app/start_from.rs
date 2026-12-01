//! New run's Start from: trainable weights in priority order (scratch, matching arch, other sizes,
//! published weights, plus preserved base weights).

use folo_ui::Context;

use crate::api::{Model, ModelSource};
use crate::ui::f3;

use super::FoloApp;
use super::forms::ARCHS;

/// One Start from option: weights id (`None` = from scratch), label, secondary detail, and arch.
#[derive(Clone, Debug, PartialEq)]
pub struct StartChoice {
    pub id: Option<String>,
    pub label: String,
    pub detail: Option<String>,
    pub arch: Option<usize>,
    pub family: Option<crate::arch::ArchFamily>,
}

fn trainable(m: &Model) -> bool {
    m.fused != Some(true)
}

fn arch_index(scale: crate::api::Arch) -> Option<usize> {
    ARCHS.iter().position(|a| *a == scale)
}

fn score(m: &Model) -> f32 {
    m.metrics.as_ref().map_or(-1., |s| s.map50_95)
}

fn model_choice(m: &Model, ma: crate::arch::ModelArch, detail: Option<String>) -> StartChoice {
    StartChoice {
        id: Some(m.id.clone()),
        label: m.name.clone(),
        detail,
        arch: arch_index(ma.scale),
        family: Some(ma.family),
    }
}

/// Ordered Start from options for `target`, preserving `current` when it matches `base` weights.
pub fn start_choices_with_arch(
    models: &[Model],
    target: crate::arch::ModelArch,
    current: Option<&str>,
    base: Option<&str>,
    arch_of: impl Fn(&Model) -> crate::arch::ModelArch,
) -> Vec<StartChoice> {
    let mut out =
        vec![StartChoice { id: None, label: "From scratch".into(), detail: None, arch: None, family: None }];
    let published = |m: &&Model| m.source == Some(ModelSource::Published);
    let mut trained: Vec<&Model> = models.iter().filter(|m| trainable(m) && !published(m)).collect();
    trained.sort_by(|a, b| {
        let (ma, mb) = (arch_of(a), arch_of(b));
        (ma != target)
            .cmp(&(mb != target))
            .then((ma.family != target.family).cmp(&(mb.family != target.family)))
            .then(score(b).total_cmp(&score(a)))
    });
    for m in trained {
        let ma = arch_of(m);
        let detail = match (ma != target, m.metrics.as_ref().map(|s| f3(s.map50_95))) {
            (true, Some(s)) => Some(format!("{} · {s}", ma.as_str())),
            (true, None) => Some(ma.as_str().to_string()),
            (false, s) => s,
        };
        out.push(model_choice(m, ma, detail));
    }
    for m in models.iter().filter(|m| trainable(m) && published(m)) {
        let ma = arch_of(m);
        let detail = if ma.is_v2() { format!("{} · published", ma.as_str()) } else { "published".into() };
        out.push(model_choice(m, ma, Some(detail)));
    }
    if let Some(w) = current.filter(|w| base == Some(*w) && !out.iter().any(|c| c.id.as_deref() == Some(*w)))
    {
        let file = w.rsplit(['/', '\\']).next().unwrap_or(w);
        out.push(StartChoice {
            id: Some(w.to_string()),
            label: file.to_string(),
            detail: Some("the earlier run's".into()),
            arch: None,
            family: None,
        });
    }
    out
}

#[cfg(test)]
#[allow(dead_code)]
pub fn start_choices(
    models: &[Model],
    arch: usize,
    current: Option<&str>,
    base: Option<&str>,
) -> Vec<StartChoice> {
    let target = crate::arch::ModelArch::v1(ARCHS[arch.min(ARCHS.len() - 1)]);
    start_choices_with_arch(models, target, current, base, |m| crate::arch::ModelArch::v1(m.arch))
}

fn pretrained_on(about: &str) -> Option<&str> {
    about.match_indices("on ").find_map(|(i, _)| {
        let before_ok = i == 0 || about[..i].ends_with(' ');
        let rest = &about[i + 3..];
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-')).unwrap_or(rest.len());
        let word = rest[..end].trim_end_matches('-');
        (before_ok && word.starts_with(|c: char| c.is_ascii_uppercase())).then_some(word)
    })
}

fn published_summary(m: &Model) -> String {
    let on = m
        .about
        .as_deref()
        .and_then(pretrained_on)
        .map_or("Pretrained".to_string(), |d| format!("Pretrained on {d}"));
    let n = m.classes.len();
    format!("{on} ({n} {}) · good for fine-tuning", if n == 1 { "class" } else { "classes" })
}

impl FoloApp {
    /// Start from options for the open New run form.
    pub fn nr_start_choices(&self) -> Vec<StartChoice> {
        let Some(f) = self.new_run.as_ref() else { return Vec::new() };
        let models = self.store.models.ready().map(Vec::as_slice).unwrap_or_default();
        start_choices_with_arch(
            models,
            f.model_arch(),
            f.weights.as_deref(),
            f.base.as_ref().and_then(|b| b.weights.as_deref()),
            |m| self.store.model_arch(m),
        )
    }

    /// Error message when picked weights were deleted while selected.
    pub fn nr_weights_gone(&self) -> Option<String> {
        let f = self.new_run.as_ref()?;
        let w = f.weights.as_deref()?;
        let models = self.store.models.ready()?;
        let from_base = f.base.as_ref().and_then(|b| b.weights.as_deref()) == Some(w);
        (!models.iter().any(|m| m.id == w) && !from_base).then(|| {
            let name = f.weights_name.clone().unwrap_or_else(|| w.to_string());
            format!("{name} was deleted. Pick other weights, or From scratch.")
        })
    }

    /// Picks a Start from option, switching architecture family/scale to match.
    pub fn pick_start(&mut self, c: &StartChoice, cx: &mut Context<Self>) {
        let Some(f) = self.new_run.as_mut() else { return };
        f.weights = c.id.clone();
        f.weights_name = c.id.as_ref().map(|_| c.label.clone());
        f.arch_touched = true;
        if let Some(a) = c.arch {
            f.arch = a;
        }
        if let Some(fam) = c.family {
            f.arch_family = fam;
        }
        if let Some(wid) = c.id.as_deref() {
            self.probe_model_arch(wid, cx);
        }
        self.resuggest_run_name(cx);
        cx.notify();
    }

    /// Index of the form's currently selected weights in `choices`, or `None` if gone.
    pub fn nr_start_selected(&self, choices: &[StartChoice]) -> Option<usize> {
        let current = self.new_run.as_ref()?.weights.as_deref();
        choices.iter().position(|c| c.id.as_deref() == current)
    }

    /// Sets the scale index by hand (no-op if unchanged).
    pub fn nr_set_arch(&mut self, arch: usize, cx: &mut Context<Self>) {
        let Some(f) = self.new_run.as_mut().filter(|f| f.arch != arch) else { return };
        f.arch = arch;
        f.arch_touched = true;
        self.nr_arch_changed(cx);
    }

    /// Sets the architecture family (`FOLO v1` / `FOLO v2`) by hand.
    pub fn nr_set_arch_family(&mut self, family: crate::arch::ArchFamily, cx: &mut Context<Self>) {
        let Some(f) = self.new_run.as_mut().filter(|f| f.arch_family != family) else { return };
        f.arch_family = family;
        f.arch_touched = true;
        self.nr_arch_changed(cx);
    }

    /// Clears incompatible weights after a manual architecture change and updates the suggested name.
    pub fn nr_arch_changed(&mut self, cx: &mut Context<Self>) {
        let models = self.store.models.ready().map(Vec::as_slice).unwrap_or_default();
        if let Some(f) = self.new_run.as_ref()
            && let Some(w) = f.weights.as_deref()
        {
            let target = f.model_arch();
            let incompatible =
                models.iter().find(|m| m.id == w).is_none_or(|m| self.store.model_arch(m) != target);
            if incompatible && let Some(f) = self.new_run.as_mut() {
                f.weights = None;
                f.weights_name = None;
            }
        }
        self.resuggest_run_name(cx);
    }

    /// Hint text shown under Start from.
    pub fn nr_start_hint(&self) -> String {
        let Some(f) = self.new_run.as_ref() else { return String::new() };
        let Some(w) = f.weights.as_deref() else {
            return "Trained weights learn a small dataset much faster".into();
        };
        let models = self.store.models.ready().map(Vec::as_slice).unwrap_or_default();
        let Some(m) = models.iter().find(|m| m.id == w) else { return format!("Weights {w}") };
        if m.source == Some(ModelSource::Published) {
            return published_summary(m);
        }
        let on = m.run_id.as_deref().and_then(|r| self.store.run(r)).map(|r| self.store.run_dataset_name(r));
        match (m.metrics.as_ref(), on) {
            (Some(s), Some(ds)) => format!("mAP50-95 {} on {ds}", f3(s.map50_95)),
            (Some(s), None) => format!("mAP50-95 {}", f3(s.map50_95)),
            (None, Some(ds)) => format!("Trained on {ds}"),
            (None, None) => "Trained weights".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::tests::{drive, open, open_with};
    use crate::api::mock::MockBackend;
    use crate::api::{Arch, Backend, Dataset, ModelSource};
    use crate::app::FoloApp;

    fn ds_mut<'a>(this: &'a mut FoloApp, id: &str) -> &'a mut Dataset {
        this.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == id).unwrap()
    }

    #[test]
    fn start_from_offers_this_size_first_then_others_then_published_and_sends_the_pick() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| {
            let models = this.store.models.ready_mut().unwrap();
            let mut p = models[0].clone();
            (p.id, p.name, p.source, p.about, p.arch) = (
                "folo-n-coco".into(),
                "folo-n-coco".into(),
                Some(ModelSource::Published),
                Some("folo-n trained from scratch on COCO train2017 at 640 px".into()),
                Arch::N,
            );
            models.push(p);
            this.open_new_run(None, w, cx);
        });
        drive(&mut app, window, |this, _, cx| {
            let arch = this.new_run.as_ref().unwrap().arch;
            let choices = this.nr_start_choices();
            assert_eq!(choices[0].label, "From scratch");
            let sizes: Vec<bool> = choices[1..]
                .iter()
                .filter(|c| c.detail.as_deref() != Some("published"))
                .map(|c| c.arch == Some(arch))
                .collect();
            assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "{sizes:?}");
            let published = choices.iter().position(|c| c.id.as_deref() == Some("folo-n-coco")).unwrap();
            assert_eq!(published, choices.len() - 1);
            this.pick_start(&choices[published].clone(), cx);
            let config = this.form_config(cx).unwrap();
            assert_eq!((config.weights.as_deref(), config.arch), (Some("folo-n-coco"), Arch::N));
            let n = this.store.models.ready().unwrap().last().unwrap().classes.len();
            assert_eq!(
                this.nr_start_hint(),
                format!("Pretrained on COCO ({n} classes) · good for fine-tuning")
            );
            this.new_run.as_mut().unwrap().arch = 1;
            this.nr_arch_changed(cx);
            assert_eq!(this.form_config(cx).unwrap().weights, None);
        });
    }

    #[test]
    fn a_dataset_with_no_training_image_keeps_new_run_from_starting() {
        let api = Arc::new(MockBackend::new(4200, true).with_no_training_images("ds_8f2c"));
        let (mut app, window) = open_with(api.clone());
        drive(&mut app, window, |this, w, cx| this.open_new_run(Some("ds_8f2c"), w, cx));
        let runs = api.runs().unwrap().len();
        drive(&mut app, window, |this, w, cx| {
            let why = this.dataset_blocked().expect("blocked");
            assert!(why.ends_with("has no training images. Pick another dataset."), "{why}");
            this.submit_new_run(w, cx);
            assert!(!this.new_run.as_ref().unwrap().submitting);
        });
        assert_eq!(api.runs().unwrap().len(), runs);
    }

    #[test]
    fn a_train_only_dataset_says_its_scores_are_on_the_training_images() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| this.open_new_run(Some("ds_8f2c"), w, cx));
        drive(&mut app, window, |this, _, _| {
            assert_eq!(this.dataset_val_note(), None);
            ds_mut(this, "ds_8f2c").splits.val = 0;
            let note = this.dataset_val_note().expect("said");
            assert!(note.starts_with("No validation images: each epoch is scored on the training images"));
            assert_eq!(this.dataset_blocked(), None);
        });
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            ds_mut(this, "ds_8f2c").splits.train = 0;
            assert_eq!(this.dataset_val_note(), None);
        });
    }

    #[test]
    fn a_dataset_counted_empty_before_is_asked_for_again() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| {
            ds_mut(this, "ds_8f2c").splits.train = 0;
            this.open_new_run(Some("ds_8f2c"), w, cx);
        });
        drive(&mut app, window, |this, _, _| assert_eq!(this.dataset_blocked(), None));
    }

    #[test]
    fn weights_deleted_while_picked_hold_start_until_another_pick() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| this.open_new_run(None, w, cx));
        drive(&mut app, window, |this, w, cx| {
            let pick = this.nr_start_choices()[1].clone();
            this.pick_start(&pick, cx);
            let id = pick.id.clone().unwrap();
            this.store.models.ready_mut().unwrap().retain(|m| m.id != id);
            assert!(this.nr_start_choices().iter().all(|c| c.id.as_deref() != Some(id.as_str())));
            assert_eq!(
                this.nr_weights_gone().as_deref(),
                Some(format!("{} was deleted. Pick other weights, or From scratch.", pick.label).as_str())
            );
            this.submit_new_run(w, cx);
            assert!(!this.new_run.as_ref().unwrap().submitting);
            assert_eq!(this.nr_start_selected(&this.nr_start_choices()), None);
            let scratch = this.nr_start_choices()[0].clone();
            this.pick_start(&scratch, cx);
            assert_eq!(this.nr_weights_gone(), None);
        });
    }

    #[test]
    fn weights_of_an_unknown_size_go_when_the_size_changes() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| {
            let mut config = this.store.runs.ready().unwrap()[0].config.clone();
            config.weights = Some("runs/a/weights/last.folo".into());
            this.open_new_run_from(&config, None, w, cx);
        });
        drive(&mut app, window, |this, _, cx| {
            assert_eq!(this.form_config(cx).unwrap().weights.as_deref(), Some("runs/a/weights/last.folo"));
            assert!(this.nr_start_choices().iter().any(|c| c.label == "last.folo"));
            let arch = this.new_run.as_ref().unwrap().arch;
            this.nr_set_arch(arch, cx);
            assert_eq!(this.form_config(cx).unwrap().weights.as_deref(), Some("runs/a/weights/last.folo"));
            this.nr_set_arch((arch + 1) % 5, cx);
            assert_eq!(this.form_config(cx).unwrap().weights, None);
        });
    }

    #[test]
    fn a_late_empty_count_never_undoes_a_newer_one() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, _, _| {
            let list = this.store.datasets.ready_mut().unwrap();
            let fresh = list[0].clone();
            let mut stale = fresh.clone();
            stale.splits.train = 0;
            list[0].splits.train = 0;
            assert!(super::super::new_run::recount_dataset(list, fresh.clone()));
            assert!(!super::super::new_run::recount_dataset(list, stale));
            assert_eq!(list[0].splits.train, fresh.splits.train);
        });
    }
}
