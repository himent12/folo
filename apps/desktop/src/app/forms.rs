//! The New run and Generate synthetic forms: state, offered choices, Start-from weights priority,
//! and parsing/carry-over.

use folo_ui::{Context, Entity, Subscription};

use crate::api::*;
use crate::arch::{ArchFamily, ModelArch};
use crate::input::TextInput;
use crate::ui::f3;

use super::FoloApp;

pub const ARCHS: [Arch; 5] = Arch::ALL;
pub const BATCHES: [u32; 7] = [2, 4, 8, 16, 32, 64, 128];
pub const IMGSZ: [u32; 5] = [320, 480, 640, 800, 1024];
pub const DEVICES: [&str; 3] = ["auto", "gpu:0", "cpu"];
pub const OPTIMIZERS: [Optimizer; 4] = [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd];

/// Image sizes and class sets offered for synthetic datasets.
pub const SYNTH_IMGSZ: [u32; 3] = [256, 320, 640];
pub const SYNTH_CLASSES: [&[&str]; 3] = [
    &["circle", "square", "triangle"],
    &["circle", "square", "triangle", "star", "hexagon"],
    &["circle", "square", "triangle", "star", "ring", "cross", "hexagon", "heart"],
];

/// Maximum run name length accepted by `POST /api/runs`.
pub const MAX_RUN_NAME: usize = 64;

/// Close mosaic: a whole number of epochs, at most the run's length.
pub fn parse_close(s: &str, epochs: f32) -> Option<u32> {
    s.trim().parse::<u32>().ok().filter(|v| (*v as f32) <= epochs)
}

/// Default close mosaic for `epochs`: 10 capped at half the run.
pub fn auto_close_mosaic(epochs: u32) -> u32 {
    capped_close_mosaic(10, epochs)
}

/// Parsed device string matching `folo_vision::train::config::resolve_device`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedDevice {
    /// One of [`DEVICES`]: `0 = auto`, `1 = gpu:0`, `2 = cpu`.
    Preset(usize),
    /// Non-zero GPU adapter index (`gpu:<n>` or `cuda:<n>` for `n > 0`).
    Gpu(usize),
    /// Unrecognized device string preserved verbatim.
    Unknown(String),
}

/// Parses a device string (`auto`/`""`, `cpu`, `gpu`/`cuda`, `gpu:<n>`/`cuda:<n>`).
pub fn parse_device(raw: &str) -> ParsedDevice {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => ParsedDevice::Preset(0),
        "gpu" | "cuda" => ParsedDevice::Preset(1),
        "cpu" => ParsedDevice::Preset(2),
        other => match other
            .strip_prefix("gpu:")
            .or_else(|| other.strip_prefix("cuda:"))
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(0) => ParsedDevice::Preset(1),
            Some(i) => ParsedDevice::Gpu(i),
            None => ParsedDevice::Unknown(raw.trim().to_string()),
        },
    }
}

/// GPU adapter index for a device string (`"gpu"`, `"cuda"`, `"gpu:1"`, `"CUDA:0"`).
pub fn gpu_index(device: &str) -> Option<usize> {
    match parse_device(device) {
        ParsedDevice::Preset(1) => Some(0),
        ParsedDevice::Gpu(i) => Some(i),
        _ => None,
    }
}

/// Human-readable label for a device string (`"auto"` -> `"Auto"`, `"gpu:1"` -> `"GPU 1"`).
pub fn device_label(device: &str) -> String {
    match parse_device(device) {
        ParsedDevice::Preset(0) => "Auto".into(),
        ParsedDevice::Preset(1) => "GPU 0".into(),
        ParsedDevice::Preset(2) => "CPU".into(),
        ParsedDevice::Preset(_) => device.to_string(),
        ParsedDevice::Gpu(i) => format!("GPU {i}"),
        ParsedDevice::Unknown(s) => s,
    }
}

/// Index of `o` in [`OPTIMIZERS`], `None` for `Optimizer::Unknown`.
pub fn optimizer_index(o: Optimizer) -> Option<usize> {
    OPTIMIZERS.iter().position(|x| *x == o)
}

/// Parses a synthetic image count in `1..=100_000` (plain or grouped by thousands via `,`, `_`, ` `).
pub fn parse_images(s: &str) -> Option<u64> {
    let t = s.trim();
    let t = t.strip_prefix('+').unwrap_or(t);
    if t.starts_with('+') {
        return None;
    }
    let groups: Vec<&str> = t.split([',', '_', ' ']).collect();
    if let [head, rest @ ..] = groups.as_slice()
        && !rest.is_empty()
        && !((1..=3).contains(&head.len()) && rest.iter().all(|g| g.len() == 3))
    {
        return None;
    }
    groups.concat().parse::<u64>().ok().filter(|v| (1..=100_000).contains(v))
}

/// Field validation errors for the Generate synthetic dataset dialog.
pub fn synth_errors(name: &str, images: &str) -> (Option<&'static str>, Option<&'static str>) {
    (
        name.trim().is_empty().then_some("Give the dataset a name"),
        parse_images(images).is_none().then_some("A whole number from 1 to 100,000"),
    )
}

pub struct SynthForm {
    pub id: u64,
    pub name: Entity<TextInput>,
    pub images: Entity<TextInput>,
    pub imgsz: usize,
    pub classes: usize,
    pub submitting: bool,
    pub sent_name: String,
    pub error: Option<ApiError>,
}

/// Concatenates `base` and `suffix`, trimming `base` (and trailing `-`) to fit [`MAX_RUN_NAME`] chars.
pub fn fit_run_name(base: &str, suffix: &str) -> String {
    let room = MAX_RUN_NAME.saturating_sub(suffix.chars().count());
    let cut: String = base.chars().take(room).collect();
    format!("{}{suffix}", cut.trim_end_matches('-'))
}

/// Validation message for a typed run name.
pub fn run_name_error(name: &str) -> Option<String> {
    let n = name.trim().chars().count();
    if n == 0 {
        Some("Give the run a name.".into())
    } else if n > MAX_RUN_NAME {
        Some(format!("At most {MAX_RUN_NAME} characters (this one has {n})."))
    } else {
        None
    }
}

/// Suggested run name for any canonical architecture (`shapes-n-4` / `shapes-folo2-n-4`).
pub fn suggested_model_name(dataset: &str, arch: ModelArch, n: usize) -> String {
    fit_run_name(dataset, &format!("-{}-{n}", arch.name_suffix()))
}

#[cfg(test)]
pub fn suggested_name(dataset: &str, arch: Arch, n: usize) -> String {
    suggested_model_name(dataset, ModelArch::v1(arch), n)
}

/// First unused `name-N` (N >= 2) fitting [`MAX_RUN_NAME`].
pub fn again_run_name(name: &str, runs: &[Run]) -> String {
    (2..)
        .map(|n| fit_run_name(name, &format!("-{n}")))
        .find(|candidate| !runs.iter().any(|r| r.name == *candidate))
        .expect("a free number")
}

/// First unused [`suggested_model_name`] starting at `runs.len() + 1`.
pub fn free_model_run_name(dataset: &str, arch: ModelArch, runs: &[Run]) -> String {
    (runs.len() + 1..)
        .map(|n| suggested_model_name(dataset, arch, n))
        .find(|name| !runs.iter().any(|r| r.name == *name))
        .expect("one of len + 1 names is free")
}

#[cfg(test)]
pub fn free_run_name(dataset: &str, arch: Arch, runs: &[Run]) -> String {
    free_model_run_name(dataset, ModelArch::v1(arch), runs)
}

pub struct NewRunForm {
    pub name: Entity<TextInput>,
    pub name_suggested: Option<String>,
    pub dataset: String,
    pub arch_family: ArchFamily,
    pub arch: usize,
    pub epochs: f32,
    pub batch: usize,
    pub custom_batch: Option<u32>,
    pub imgsz: usize,
    pub custom_imgsz: Option<u32>,
    pub device: usize,
    pub custom_device: Option<String>,
    pub optimizer: usize,
    pub optimizer_unknown: bool,
    pub lr0: f32,
    pub mosaic: f32,
    pub mixup: f32,
    pub fliplr: f32,
    pub close_mosaic: f32,
    pub scale: f32,
    pub note: Option<String>,
    pub weights: Option<String>,
    pub weights_name: Option<String>,
    pub base: Option<TrainConfig>,
    pub source_run_id: Option<String>,
    pub arch_touched: bool,
    pub epochs_input: Entity<TextInput>,
    pub lr_input: Entity<TextInput>,
    pub epochs_invalid: bool,
    pub lr_invalid: bool,
    pub close_input: Entity<TextInput>,
    pub close_invalid: bool,
    pub close_auto: bool,
    pub amp: bool,
    pub e2e: bool,
    pub advanced: bool,
    pub run_on: Option<String>,
    pub swarm_size: u32,
    pub offer: Option<String>,
    pub max_hours: f32,
    pub hours_input: Entity<TextInput>,
    pub hours_invalid: bool,
    pub hours_edited: bool,
    pub compute_error: Option<(crate::cloud::ComputeField, String)>,
    pub want_offer: Option<String>,
    pub(super) _subs: Vec<Subscription>,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

impl NewRunForm {
    /// Updates `close_mosaic` to follow `epochs` while `close_auto` is active, returning new text if changed.
    pub fn follow_epochs(&mut self) -> Option<String> {
        if !self.close_auto || self.epochs_invalid {
            return None;
        }
        let v = auto_close_mosaic(self.epochs.round() as u32);
        self.close_invalid = false;
        if self.close_mosaic.round() as u32 == v {
            return None;
        }
        self.close_mosaic = v as f32;
        Some(v.to_string())
    }

    /// Validates close-mosaic text against the current epoch count.
    pub fn check_close(&mut self, s: &str) {
        match parse_close(s, self.epochs) {
            Some(v) => {
                self.close_mosaic = v as f32;
                self.close_invalid = false;
            }
            None => self.close_invalid = true,
        }
    }

    /// Picks optimizer `i` of [`OPTIMIZERS`] (clearing any unknown prefilled state).
    pub fn pick_optimizer(&mut self, i: usize) {
        self.optimizer = i;
        self.optimizer_unknown = false;
    }

    /// Prefills the optimizer from a run's config; unknown optimizers block Start until replaced.
    pub fn prefill_optimizer(&mut self, o: Optimizer) {
        match optimizer_index(o) {
            Some(i) => self.pick_optimizer(i),
            None => {
                self.optimizer = 0;
                self.optimizer_unknown = true;
            }
        }
    }

    /// Why the form cannot start for its optimizer, if it cannot.
    pub fn optimizer_blocks(&self) -> Option<&'static str> {
        self.optimizer_unknown
            .then_some("Pick an optimizer first: the run this was made from used an unknown one")
    }

    /// Selected batch size (preserved custom value or preset).
    pub fn batch_value(&self) -> u32 {
        self.custom_batch.unwrap_or(BATCHES[self.batch])
    }

    /// Selected image size (preserved custom value or preset).
    pub fn imgsz_value(&self) -> u32 {
        self.custom_imgsz.unwrap_or(IMGSZ[self.imgsz])
    }

    /// Selected device string (preserved custom value or preset).
    pub fn device_value(&self) -> &str {
        self.custom_device.as_deref().unwrap_or(DEVICES[self.device])
    }

    /// Picks preset device `i` of [`DEVICES`] (clearing any custom device).
    pub fn pick_device(&mut self, i: usize) {
        self.device = i;
        self.custom_device = None;
    }

    /// Canonical architecture selected in the New run form (`folo-*` or `folo2-*`).
    pub fn model_arch(&self) -> ModelArch {
        ModelArch::new(self.arch_family, ARCHS[self.arch.min(ARCHS.len() - 1)])
    }
}

/// Parses typed epochs in `1..=10_000`.
pub fn parse_epochs(s: &str) -> Option<u32> {
    s.trim().parse::<u32>().ok().filter(|v| (1..=10_000).contains(v))
}

/// Formats a learning rate for its input field without rounding tiny rates to `0.000`.
pub fn format_lr(v: f32) -> String {
    if v >= 0.001 { format!("{v:.3}") } else { format!("{v}") }
}

/// Parses a finite learning rate in `(0.0, 10.0)`.
pub fn parse_lr(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0 && *v < 10.0)
}

/// Largest offered batch size `<= v` (or index 0 if below all).
pub fn batch_index(v: u32) -> usize {
    BATCHES.iter().rposition(|b| *b <= v).unwrap_or(0)
}

/// Half of `v` snapped to an offered batch size for OOM retries; `None` at the minimum.
pub fn retry_batch(v: u32) -> Option<u32> {
    (v > BATCHES[0]).then(|| BATCHES[batch_index(v / 2)])
}

/// Carries hidden settings (`seed`, `hsv`, `translate`, `cos_lr`, `patience`, `lrf`, `warmup_epochs`) from `base` into `c`.
pub fn carry_over(base: Option<&TrainConfig>, mut c: TrainConfig) -> TrainConfig {
    if let Some(b) = base {
        c.seed = b.seed;
        c.augment.hsv = b.augment.hsv;
        c.augment.translate = b.augment.translate;
        c.cos_lr = b.cos_lr;
        c.patience = b.patience;
        c.lrf = b.lrf;
        c.warmup_epochs = b.warmup_epochs;
    }
    c
}

// ---- Start from weights selection ----

/// One Start from option: weights id (`None` = from scratch), label, secondary detail, and arch.
#[derive(Clone, Debug, PartialEq)]
pub struct StartChoice {
    pub id: Option<String>,
    pub label: String,
    pub detail: Option<String>,
    pub arch: Option<usize>,
    pub family: Option<ArchFamily>,
}

fn model_choice(m: &Model, ma: ModelArch, detail: Option<String>) -> StartChoice {
    StartChoice {
        id: Some(m.id.clone()),
        label: m.name.clone(),
        detail,
        arch: ARCHS.iter().position(|a| *a == ma.scale),
        family: Some(ma.family),
    }
}

/// Ordered Start from options for `target`, preserving `current` when it matches `base` weights.
pub fn start_choices_with_arch(
    models: &[Model],
    target: ModelArch,
    current: Option<&str>,
    base: Option<&str>,
    arch_of: impl Fn(&Model) -> ModelArch,
) -> Vec<StartChoice> {
    let mut out =
        vec![StartChoice { id: None, label: "From scratch".into(), detail: None, arch: None, family: None }];
    let trainable = |m: &&Model| m.fused != Some(true);
    let published = |m: &&Model| m.source == Some(ModelSource::Published);
    let score = |m: &Model| m.metrics.as_ref().map_or(-1., |s| s.map50_95);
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
    let target = ModelArch::v1(ARCHS[arch.min(ARCHS.len() - 1)]);
    start_choices_with_arch(models, target, current, base, |m| ModelArch::v1(m.arch))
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
    pub fn nr_set_arch_family(&mut self, family: ArchFamily, cx: &mut Context<Self>) {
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

    use super::*;
    use crate::api::mock::MockBackend;
    use crate::app::FoloApp;
    use crate::app::tests::{drive, open, open_with};

    fn ds_mut<'a>(this: &'a mut FoloApp, id: &str) -> &'a mut Dataset {
        this.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == id).unwrap()
    }

    #[test]
    fn oom_retries_halve_to_offered_sizes() {
        for (from, to) in [(16, Some(8)), (8, Some(4)), (4, Some(2)), (2, None), (48, Some(16))] {
            assert_eq!(retry_batch(from), to);
        }
        for b in BATCHES {
            if let Some(to) = retry_batch(b) {
                assert_eq!(BATCHES[batch_index(to)], to);
            }
        }
        assert_eq!((BATCHES[batch_index(1)], BATCHES[batch_index(500)]), (2, 128));
    }

    #[test]
    fn hidden_settings_carry_over() {
        let base = TrainConfig {
            name: "a".into(),
            dataset_id: "ds".into(),
            arch: Arch::S,
            epochs: 50,
            batch: 8,
            imgsz: 640,
            device: "auto".into(),
            optimizer: Optimizer::Auto,
            lr0: 0.01,
            weights: Some("runs/a/best.folo".into()),
            augment: Augment { hsv: [0.1, 0.2, 0.3], translate: 0.25, ..Augment::default() },
            seed: 42,
            amp: true,
            head: Default::default(),
            compute: None,
            cos_lr: None,
            patience: None,
            lrf: None,
            warmup_epochs: None,
        };
        let edited = TrainConfig {
            name: "a-2".into(),
            weights: None,
            seed: 0,
            augment: Augment::default(),
            amp: false,
            ..base.clone()
        };
        let out = carry_over(Some(&base), edited.clone());
        assert_eq!(
            (out.weights, out.seed, out.augment.hsv, out.augment.translate, out.name.as_str(), out.amp),
            (None, 42, [0.1, 0.2, 0.3], 0.25, "a-2", false)
        );
        assert_eq!(
            carry_over(Some(&base), TrainConfig { head: Head::O2o, ..edited.clone() }).head,
            Head::O2o
        );
        assert_eq!(carry_over(None, edited.clone()), edited);
    }

    #[test]
    fn suggested_names_follow_the_choices() {
        for (ds, arch, n, want) in [
            ("shapes-ux", Arch::S, 4, "shapes-ux-s-4"),
            ("shapes-ux", Arch::N, 4, "shapes-ux-n-4"),
            ("bccd", Arch::X, 12, "bccd-x-12"),
        ] {
            assert_eq!(suggested_name(ds, arch, n), want);
        }
    }

    #[test]
    fn the_suggested_run_name_is_never_one_a_run_has() {
        let base = MockBackend::new(4200, true).runs().unwrap().remove(0);
        let runs = |names: &[&str]| -> Vec<Run> {
            names.iter().map(|n| Run { name: n.to_string(), ..base.clone() }).collect()
        };
        let left = runs(&["a", "b", "shapes-v-n-5", "shapes-v-n-6", "c"]);
        assert_eq!(free_run_name("shapes-v", Arch::N, &left), "shapes-v-n-7");
        assert_eq!(free_run_name("shapes-v", Arch::N, &runs(&["shapes-v-n-5"])), "shapes-v-n-2");
        assert_eq!(free_run_name("shapes-v", Arch::S, &left), "shapes-v-s-6");
        assert_eq!(free_run_name("shapes-v", Arch::S, &[]), "shapes-v-s-1");
    }

    #[test]
    fn every_suggested_name_fits_the_servers_limit() {
        let long = "a-very-long-dataset-name-registered-from-a-deeply-nested-folder-of-images";
        let s = suggested_name(long, Arch::S, 12);
        assert!(s.chars().count() == MAX_RUN_NAME && s.starts_with("a-very-long") && s.ends_with("-s-12"));
        assert_eq!(fit_run_name(&format!("{}-tail", "x".repeat(61)), "-2"), format!("{}-2", "x".repeat(61)));
        assert_eq!(fit_run_name(&"é".repeat(70), "").chars().count(), MAX_RUN_NAME);
        let base = MockBackend::new(4200, true).runs().unwrap().remove(0);
        let at_limit = "r".repeat(MAX_RUN_NAME);
        let two = again_run_name(&at_limit, &[]);
        assert_eq!((two.chars().count(), two.ends_with("-2")), (MAX_RUN_NAME, true));
        let three = again_run_name(&at_limit, &[Run { name: two, ..base }]);
        assert!(three.ends_with("-3") && three.chars().count() == MAX_RUN_NAME);
        assert_eq!(again_run_name("shapes-s-1", &[]), "shapes-s-1-2");
        assert_eq!(run_name_error("  ").as_deref(), Some("Give the run a name."));
        assert_eq!(run_name_error(&at_limit), None);
        assert_eq!(
            run_name_error(&format!("{at_limit}x")).as_deref(),
            Some("At most 64 characters (this one has 65).")
        );
    }

    #[test]
    fn typed_numbers_validate() {
        assert_eq!(parse_epochs(" 250 "), Some(250));
        for bad in ["0", "10001", "12.5"] {
            assert_eq!(parse_epochs(bad), None);
        }
        assert_eq!((parse_lr("1e-3"), parse_lr("0.01")), (Some(0.001), Some(0.01)));
        for bad in ["0", "abc", "NaN"] {
            assert_eq!(parse_lr(bad), None);
        }
        assert_eq!((format_lr(0.01).as_str(), format_lr(0.0001).as_str()), ("0.010", "0.0001"));
        assert_eq!(parse_lr(&format_lr(0.0001)), Some(0.0001));
    }

    #[test]
    fn optimizer_picker_offers_every_optimizer() {
        for o in [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd] {
            assert_eq!(optimizer_index(o).map(|i| OPTIMIZERS[i]), Some(o), "{o:?}");
        }
        assert_eq!(optimizer_index(Optimizer::Unknown), None);
    }

    #[test]
    fn close_mosaic_capped_as_the_engine_runs_it() {
        assert_eq!([15, 100, 1].map(|e| capped_close_mosaic(10, e)), [7, 10, 0]);
    }

    #[test]
    fn close_mosaic_default_is_studios() {
        assert_eq!([1, 2, 5, 20, 100].map(auto_close_mosaic), [0, 1, 2, 10, 10]);
    }

    #[test]
    fn close_mosaic_bounded_by_epochs() {
        for (s, e, want) in [
            ("200", 100., None),
            ("200", 300., Some(200)),
            ("20", 100., Some(20)),
            ("20", 10., None),
            (" 7 ", 10., Some(7)),
            ("x", 10., None),
        ] {
            assert_eq!(parse_close(s, e), want);
        }
    }

    #[test]
    fn synthetic_image_count() {
        assert_eq!((parse_images("1,000"), parse_images(" 240 ")), (Some(1000), Some(240)));
        for ok in ["12000", "12,000", "100,000", "1_000", "1 000", "999", "+100,000", "+1,000", "+12"] {
            assert!(parse_images(ok).is_some(), "{ok}");
        }
        for bad in [
            "0", "100001", "ten", "1,5", "1,0", "10,00", "1,0000", "1000,000", ",500", "1,000,", "1,,000",
            "+,100", "+", "++1", "+1,5", "+ 1,000",
        ] {
            assert_eq!(parse_images(bad), None, "{bad}");
        }
        let img_err = Some("A whole number from 1 to 100,000");
        assert_eq!(synth_errors("s", "1,5").1, img_err);
        assert_eq!(synth_errors("shapes", "1,000"), (None, None));
        assert_eq!(synth_errors("  ", "0"), (Some("Give the dataset a name"), img_err));
        assert_eq!(synth_errors("s", "200000").1, img_err);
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
