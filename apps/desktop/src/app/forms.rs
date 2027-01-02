//! The New run and Generate synthetic forms: state, offered choices, Start-from weights priority,
//! and parsing/carry-over.

use super::Cx;
use folo_ui::{Entity, Subscription};

use crate::api::*;
use crate::arch::{ArchFamily, ModelArch};
use crate::input::TextInput;
use crate::store::is_detector;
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

crate::impl_fns! {
    /// Close mosaic: a whole number of epochs, at most the run's length.
    pub fn parse_close(s: &str, epochs: f32) -> Option<u32> => s.trim().parse::<u32>().ok().filter(|v| (*v as f32) <= epochs);
    /// Default close mosaic for `epochs`: 10 capped at half the run.
    pub fn auto_close_mosaic(epochs: u32) -> u32 => capped_close_mosaic(10, epochs);
    /// Index of `o` in [`OPTIMIZERS`], `None` for `Optimizer::Unknown`.
    pub fn optimizer_index(o: Optimizer) -> Option<usize> => OPTIMIZERS.iter().position(|x| *x == o);
    /// Field validation errors for the Generate synthetic dataset dialog.
    pub fn synth_errors(name: &str, images: &str) -> (Option<&'static str>, Option<&'static str>) => (name.trim().is_empty().then_some("Give the dataset a name"), parse_images(images).is_none().then_some("A whole number from 1 to 100,000"));
    /// Concatenates `base` and `suffix`, trimming `base` (and trailing `-`) to fit [`MAX_RUN_NAME`] chars.
    pub fn fit_run_name(base: &str, suffix: &str) -> String => { let room = MAX_RUN_NAME.saturating_sub(suffix.chars().count()); let cut: String = base.chars().take(room).collect(); format!("{}{suffix}", cut.trim_end_matches('-')) };
    /// Suggested run name for any canonical architecture (`shapes-n-4` / `shapes-folo2-n-4`).
    pub fn suggested_model_name(dataset: &str, arch: ModelArch, n: usize) -> String => fit_run_name(dataset, &format!("-{}-{n}", arch.name_suffix()));
    #[cfg(test)]
    pub fn suggested_name(dataset: &str, arch: Arch, n: usize) -> String => suggested_model_name(dataset, ModelArch::v1(arch), n);
    /// First unused `name-N` (N >= 2) fitting [`MAX_RUN_NAME`].
    pub fn again_run_name(name: &str, runs: &[Run]) -> String => (2..).map(|n| fit_run_name(name, &format!("-{n}"))).find(|c| !runs.iter().any(|r| r.name == *c)).expect("a free number");
    /// First unused [`suggested_model_name`] starting at `runs.len() + 1`.
    pub fn free_model_run_name(dataset: &str, arch: ModelArch, runs: &[Run]) -> String => (runs.len() + 1..).map(|n| suggested_model_name(dataset, arch, n)).find(|name| !runs.iter().any(|r| r.name == *name)).expect("one of len + 1 names is free");
    #[cfg(test)]
    pub fn free_run_name(dataset: &str, arch: Arch, runs: &[Run]) -> String => free_model_run_name(dataset, ModelArch::v1(arch), runs);
    /// Parses typed epochs in `1..=10_000`.
    pub fn parse_epochs(s: &str) -> Option<u32> => s.trim().parse::<u32>().ok().filter(|v| (1..=10_000).contains(v));
    /// Formats a learning rate for its input field without rounding tiny rates to `0.000`.
    pub fn format_lr(v: f32) -> String => if v >= 0.001 { format!("{v:.3}") } else { format!("{v}") };
    /// Parses a finite learning rate in `(0.0, 10.0)`.
    pub fn parse_lr(s: &str) -> Option<f32> => s.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0 && *v < 10.0);
    /// Largest offered batch size `<= v` (or index 0 if below all).
    pub fn batch_index(v: u32) -> usize => BATCHES.iter().rposition(|b| *b <= v).unwrap_or(0);
    /// Half of `v` snapped to an offered batch size for OOM retries; `None` at the minimum.
    pub fn retry_batch(v: u32) -> Option<u32> => (v > BATCHES[0]).then(|| BATCHES[batch_index(v / 2)]);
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

/// Strips surrounding whitespace and at most one leading `+`, returning `None` if empty or `++`.
pub(crate) fn trim_optional_plus(s: &str) -> Option<&str> {
    let t = s.trim();
    let t = t.strip_prefix('+').unwrap_or(t);
    (!t.is_empty() && !t.starts_with('+')).then_some(t)
}

/// Parses an unsigned integer in `min..=max` (plain or grouped by thousands via `,`, `_`, ` `).
pub(crate) fn parse_grouped_u64(s: &str, min: u64, max: u64) -> Option<u64> {
    let groups: Vec<&str> = trim_optional_plus(s)?.split([',', '_', ' ']).collect();
    if let [head, rest @ ..] = groups.as_slice()
        && !rest.is_empty()
        && !((1..=3).contains(&head.len()) && rest.iter().all(|g| g.len() == 3))
    {
        return None;
    }
    groups.concat().parse::<u64>().ok().filter(|v| (min..=max).contains(v))
}

/// Parses a synthetic image count in `1..=100_000` (plain or grouped by thousands via `,`, `_`, ` `).
pub fn parse_images(s: &str) -> Option<u64> {
    parse_grouped_u64(s, 1, 100_000)
}

crate::struct_defaults! {
/// State for the Generate synthetic dataset dialog.
pub struct SynthForm => pub(super) fn new(id: u64, name: Entity<TextInput>, images: Entity<TextInput>) {
    pub id: u64 = id,
    pub name: Entity<TextInput> = name,
    pub images: Entity<TextInput> = images,
    pub imgsz: usize = 1,
    pub classes: usize,
    pub submitting: bool,
    pub sent_name: String,
    pub error: Option<ApiError>,
}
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

crate::struct_defaults! {
pub struct NewRunForm => pub(super) fn new(
    [name, epochs_input, lr_input, close_input, hours_input]: [Entity<TextInput>; 5],
    suggested: String,
    dataset: String,
    (arch_family, arch, epochs, batch, imgsz, close_mosaic): (ArchFamily, usize, f32, usize, usize, f32),
    subs: Vec<Subscription>,
) {
    pub name: Entity<TextInput> = name,
    pub name_suggested: Option<String> = Some(suggested),
    pub dataset: String = dataset,
    pub arch_family: ArchFamily = arch_family,
    pub arch: usize = arch,
    pub epochs: f32 = epochs,
    pub batch: usize = batch,
    pub custom_batch: Option<u32>,
    pub imgsz: usize = imgsz,
    pub custom_imgsz: Option<u32>,
    pub device: usize,
    pub custom_device: Option<String>,
    pub optimizer: usize,
    pub optimizer_unknown: bool,
    pub lr0: f32 = 0.01,
    pub mosaic: f32 = 1.0,
    pub mixup: f32,
    pub fliplr: f32 = 0.5,
    pub close_mosaic: f32 = close_mosaic,
    pub scale: f32 = 0.5,
    pub note: Option<String>,
    pub weights: Option<String>,
    pub weights_name: Option<String>,
    pub base: Option<TrainConfig>,
    pub source_run_id: Option<String>,
    pub arch_touched: bool,
    pub epochs_input: Entity<TextInput> = epochs_input,
    pub lr_input: Entity<TextInput> = lr_input,
    pub epochs_invalid: bool,
    pub lr_invalid: bool,
    pub close_input: Entity<TextInput> = close_input,
    pub close_invalid: bool,
    pub close_auto: bool = true,
    pub amp: bool,
    pub e2e: bool,
    pub advanced: bool,
    pub run_on: Option<String>,
    pub swarm_size: u32 = 1,
    pub preempt_retries: u32 = crate::cloud::DEFAULT_RETRIES,
    pub offer: Option<String>,
    pub max_hours: f32 = folo_api::DEFAULT_MAX_HOURS,
    pub hours_input: Entity<TextInput> = hours_input,
    pub hours_invalid: bool,
    pub hours_edited: bool,
    pub compute_error: Option<(crate::cloud::ComputeField, String)>,
    pub want_offer: Option<String>,
    pub(super) _subs: Vec<Subscription> = subs,
    pub submitting: bool,
    pub error: Option<ApiError>,
}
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

    crate::impl_fns! {
        /// Picks optimizer `i` of [`OPTIMIZERS`] (clearing any unknown prefilled state).
        pub fn pick_optimizer(&mut self, i: usize) => (self.optimizer, self.optimizer_unknown) = (i, false);
        /// Why the form cannot start for its optimizer, if it cannot.
        pub fn optimizer_blocks(&self) -> Option<&'static str> => self.optimizer_unknown.then_some("Pick an optimizer first: the run this was made from used an unknown one");
        /// Selected batch size (preserved custom value or preset).
        pub fn batch_value(&self) -> u32 => self.custom_batch.unwrap_or(BATCHES[self.batch]);
        /// Selected image size (preserved custom value or preset).
        pub fn imgsz_value(&self) -> u32 => self.custom_imgsz.unwrap_or(IMGSZ[self.imgsz]);
        /// Selected device string (preserved custom value or preset).
        pub fn device_value(&self) -> &str => self.custom_device.as_deref().unwrap_or(DEVICES[self.device]);
        /// Picks preset device `i` of [`DEVICES`] (clearing any custom device).
        pub fn pick_device(&mut self, i: usize) => (self.device, self.custom_device) = (i, None);
        /// Canonical architecture selected in the New run form (`folo-*` or `folo2-*`).
        pub fn model_arch(&self) -> ModelArch => ModelArch::new(self.arch_family, ARCHS[self.arch.min(ARCHS.len() - 1)]);
    }

    /// Prefills the optimizer from a run's config; unknown optimizers block Start until replaced.
    pub fn prefill_optimizer(&mut self, o: Optimizer) {
        match optimizer_index(o) {
            Some(i) => self.pick_optimizer(i),
            None => (self.optimizer, self.optimizer_unknown) = (0, true),
        }
    }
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
    let trainable = |m: &&Model| m.fused != Some(true) && is_detector(m);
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
    pub fn pick_start(&mut self, c: &StartChoice, cx: &mut Cx<'_>) {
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
    pub fn nr_set_arch(&mut self, arch: usize, cx: &mut Cx<'_>) {
        let Some(f) = self.new_run.as_mut().filter(|f| f.arch != arch) else { return };
        f.arch = arch;
        f.arch_touched = true;
        self.nr_arch_changed(cx);
    }

    /// Sets the architecture family (`FOLO v1` / `FOLO v2`) by hand.
    pub fn nr_set_arch_family(&mut self, family: ArchFamily, cx: &mut Cx<'_>) {
        let Some(f) = self.new_run.as_mut().filter(|f| f.arch_family != family) else { return };
        f.arch_family = family;
        f.arch_touched = true;
        self.nr_arch_changed(cx);
    }

    /// Clears incompatible weights after a manual architecture change and updates the suggested name.
    pub fn nr_arch_changed(&mut self, cx: &mut Cx<'_>) {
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
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn form_parsing_naming_and_carry_over_rules() {
        for (from, to) in [(16, Some(8)), (4, Some(2)), (2, None), (48, Some(16))] {
            assert_eq!(retry_batch(from), to);
        }
        assert_eq!((BATCHES[batch_index(1)], BATCHES[batch_index(500)]), (2, 128));

        // Carry-over preserves hidden seed/augment while letting explicit edits win.
        let base = MockBackend::new(4200, true).run("run_7d1e").unwrap().config;
        let base = TrainConfig {
            weights: Some("runs/a/best.folo".into()),
            augment: Augment { hsv: [0.1, 0.2, 0.3], translate: 0.25, ..Augment::default() },
            seed: 42,
            amp: true,
            ..base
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

        // Free run names, 64-char server limit, UTF-8 truncation, and again_run_name collisions.
        let r0 = MockBackend::new(4200, true).runs().unwrap().remove(0);
        let mk_runs =
            |ns: &[&str]| ns.iter().map(|n| Run { name: (*n).into(), ..r0.clone() }).collect::<Vec<_>>();
        let left = mk_runs(&["a", "b", "shapes-v-n-5", "shapes-v-n-6", "c"]);
        assert_eq!(
            (
                free_run_name("shapes-v", Arch::N, &left).as_str(),
                free_run_name("shapes-v", Arch::S, &[]).as_str()
            ),
            ("shapes-v-n-7", "shapes-v-s-1")
        );
        let long = suggested_name(
            "a-very-long-dataset-name-registered-from-a-deeply-nested-folder-of-images",
            Arch::S,
            12,
        );
        assert!(long.chars().count() == MAX_RUN_NAME && long.ends_with("-s-12"));
        assert_eq!(fit_run_name(&"é".repeat(70), "").chars().count(), MAX_RUN_NAME);
        let at_limit = "r".repeat(MAX_RUN_NAME);
        let two = again_run_name(&at_limit, &[]);
        assert!(two.chars().count() == MAX_RUN_NAME && two.ends_with("-2"));
        assert!(again_run_name(&at_limit, &[Run { name: two, ..r0 }]).ends_with("-3"));
        assert!(
            run_name_error("  ").is_some()
                && run_name_error(&at_limit).is_none()
                && run_name_error(&format!("{at_limit}x")).is_some()
        );

        // Numeric validators, close_mosaic caps, and synthetic image counts.
        assert_eq!(
            (parse_epochs(" 250 "), parse_epochs("0"), parse_epochs("10001")),
            (Some(250), None, None)
        );
        assert_eq!((parse_lr("1e-3"), parse_lr("0"), parse_lr("NaN")), (Some(0.001), None, None));
        assert_eq!(parse_lr(&format_lr(0.0001)), Some(0.0001));
        assert_eq!(
            ([15, 100, 1].map(|e| capped_close_mosaic(10, e)), [1, 2, 5, 20].map(auto_close_mosaic)),
            ([7, 10, 0], [0, 1, 2, 10])
        );
        assert_eq!(
            (parse_close("200", 100.), parse_close("200", 300.), parse_close(" 7 ", 10.)),
            (None, Some(200), Some(7))
        );
        for ok in ["1,000", "100,000", "1_000", "+1,000"] {
            assert!(parse_images(ok).is_some(), "{ok}");
        }
        for bad in ["0", "100001", "1,5", "10,00", "1,,000", "+1,5"] {
            assert_eq!(parse_images(bad), None, "{bad}");
        }
        assert!(
            synth_errors("shapes", "1,000") == (None, None)
                && synth_errors("  ", "0").0.is_some()
                && synth_errors("s", "1,5").1.is_some()
        );
    }

    #[test]
    fn start_from_ordering_deleted_weights_unknown_arch_and_dataset_guards() {
        let mut h = AppHarness::open();
        h.drive(|this, w, cx| {
            let models = this.model_list_mut();
            let mut p = models[0].clone();
            (p.id, p.name, p.source, p.about, p.arch) = (
                "folo-n".into(),
                "folo-n".into(),
                Some(ModelSource::Published),
                Some("folo-n trained from scratch on COCO train2017 at 640 px".into()),
                Arch::N,
            );
            models.push(p);
            this.open_new_run(None, w, cx);
        });
        h.drive(|this, w, cx| {
            let arch = this.nr().arch;
            let choices = this.nr_start_choices();
            assert_eq!(choices[0].label, "From scratch");
            let sizes: Vec<bool> = choices[1..]
                .iter()
                .filter(|c| c.detail.as_deref() != Some("published"))
                .map(|c| c.arch == Some(arch))
                .collect();
            assert!(sizes.windows(2).all(|w| w[0] >= w[1]));
            let published = choices.iter().position(|c| c.id.as_deref() == Some("folo-n")).unwrap();
            assert_eq!(published, choices.len() - 1);
            this.pick_start(&choices[published].clone(), cx);
            assert_eq!(this.form_config(cx).unwrap().weights.as_deref(), Some("folo-n"));
            assert!(this.nr_start_hint().starts_with("Pretrained on COCO ("));
            this.nr_mut().arch = 1;
            this.nr_arch_changed(cx);
            assert_eq!(this.form_config(cx).unwrap().weights, None);

            // Deleting picked weights blocks submission until another choice is picked.
            let pick = this.nr_start_choices()[1].clone();
            this.pick_start(&pick, cx);
            let id = pick.id.clone().unwrap();
            this.model_list_mut().retain(|m| m.id != id);
            assert!(this.nr_weights_gone().is_some());
            this.submit_new_run(w, cx);
            assert!(!this.nr().submitting && this.nr_start_selected(&this.nr_start_choices()).is_none());
            this.pick_start(&this.nr_start_choices()[0].clone(), cx);
            assert_eq!(this.nr_weights_gone(), None);

            // Unknown-size weights clear when arch changes.
            let mut config = this.run_list()[0].config.clone();
            config.weights = Some("runs/a/weights/last.folo".into());
            this.open_new_run_from(&config, None, w, cx);
            let arch = this.nr().arch;
            this.nr_set_arch(arch, cx);
            assert_eq!(this.form_config(cx).unwrap().weights.as_deref(), Some("runs/a/weights/last.folo"));
            this.nr_set_arch((arch + 1) % 5, cx);
            assert_eq!(this.form_config(cx).unwrap().weights, None);

            // Train-only val note & recount monotonicity.
            this.open_new_run(Some("ds_8f2c"), w, cx);
            assert_eq!(this.dataset_val_note(), None);
            this.ds_item_mut("ds_8f2c").splits.val = 0;
            assert!(this.dataset_val_note().is_some() && this.dataset_blocked().is_none());
            this.ds_item_mut("ds_8f2c").splits.train = 0;
            assert_eq!(this.dataset_val_note(), None);
            let list = this.ds_list_mut();
            let mut fresh = list[0].clone();
            fresh.splits.train = 50;
            let mut stale = fresh.clone();
            stale.splits.train = 0;
            list[0].splits.train = 0;
            assert!(
                super::super::new_run::recount_dataset(list, fresh)
                    && !super::super::new_run::recount_dataset(list, stale)
                    && list[0].splits.train == 50
            );
            this.ds_item_mut("ds_8f2c").splits.train = 0;
            this.open_new_run(Some("ds_8f2c"), w, cx);
        });
        h.app.run_until_idle();
        h.act(|this, _| {
            assert!(this.ds_item_mut("ds_8f2c").splits.train > 0 && this.dataset_blocked().is_none());
        });

        // Empty training split blocks starting a run; previously empty count triggers recount.
        let api = Arc::new(MockBackend::new(4200, true).with_no_training_images("ds_8f2c"));
        let mut h = AppHarness::open_with(api.clone());
        let runs = api.runs().unwrap().len();
        h.drive(|this, w, cx| {
            this.open_new_run(Some("ds_8f2c"), w, cx);
            assert!(this.dataset_blocked().is_some());
            this.submit_new_run(w, cx);
            assert!(!this.nr().submitting);
        });
        assert_eq!(api.runs().unwrap().len(), runs);
    }
}
