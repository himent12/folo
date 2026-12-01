//! The New run and Generate synthetic forms: their state, offered choices, and parsing/carry-over.

use crate::api::*;
use crate::input::TextInput;
use folo_ui::{Entity, Subscription};

/// Close mosaic: a whole number of epochs, at most the run's length.
pub fn parse_close(s: &str, epochs: f32) -> Option<u32> {
    s.trim().parse::<u32>().ok().filter(|v| (*v as f32) <= epochs)
}

/// Default close mosaic for `epochs`: 10 capped at half the run.
pub fn auto_close_mosaic(epochs: u32) -> u32 {
    capped_close_mosaic(10, epochs)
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
    pub fn model_arch(&self) -> crate::arch::ModelArch {
        crate::arch::ModelArch::new(self.arch_family, ARCHS[self.arch.min(ARCHS.len() - 1)])
    }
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

/// Image sizes and class sets offered for synthetic datasets.
pub const SYNTH_IMGSZ: [u32; 3] = [256, 320, 640];
pub const SYNTH_CLASSES: [&[&str]; 3] = [
    &["circle", "square", "triangle"],
    &["circle", "square", "triangle", "star", "hexagon"],
    &["circle", "square", "triangle", "star", "ring", "cross", "hexagon", "heart"],
];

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

/// Maximum run name length accepted by `POST /api/runs`.
pub const MAX_RUN_NAME: usize = 64;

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
pub fn suggested_model_name(dataset: &str, arch: crate::arch::ModelArch, n: usize) -> String {
    fit_run_name(dataset, &format!("-{}-{n}", arch.name_suffix()))
}

#[cfg(test)]
pub fn suggested_name(dataset: &str, arch: Arch, n: usize) -> String {
    suggested_model_name(dataset, crate::arch::ModelArch::v1(arch), n)
}

/// First unused `name-N` (N >= 2) fitting [`MAX_RUN_NAME`].
pub fn again_run_name(name: &str, runs: &[Run]) -> String {
    (2..)
        .map(|n| fit_run_name(name, &format!("-{n}")))
        .find(|candidate| !runs.iter().any(|r| r.name == *candidate))
        .expect("a free number")
}

/// First unused [`suggested_model_name`] starting at `runs.len() + 1`.
pub fn free_model_run_name(dataset: &str, arch: crate::arch::ModelArch, runs: &[Run]) -> String {
    (runs.len() + 1..)
        .map(|n| suggested_model_name(dataset, arch, n))
        .find(|name| !runs.iter().any(|r| r.name == *name))
        .expect("one of len + 1 names is free")
}

#[cfg(test)]
pub fn free_run_name(dataset: &str, arch: Arch, runs: &[Run]) -> String {
    free_model_run_name(dataset, crate::arch::ModelArch::v1(arch), runs)
}

pub struct NewRunForm {
    pub name: Entity<TextInput>,
    pub name_suggested: Option<String>,
    pub dataset: String,
    pub arch_family: crate::arch::ArchFamily,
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

pub const ARCHS: [Arch; 5] = Arch::ALL;
pub const BATCHES: [u32; 7] = [2, 4, 8, 16, 32, 64, 128];

/// Largest offered batch size `<= v` (or index 0 if below all).
pub fn batch_index(v: u32) -> usize {
    BATCHES.iter().rposition(|b| *b <= v).unwrap_or(0)
}

/// Half of `v` snapped to an offered batch size for OOM retries; `None` at the minimum.
pub fn retry_batch(v: u32) -> Option<u32> {
    (v > BATCHES[0]).then(|| BATCHES[batch_index(v / 2)])
}

/// Carries hidden settings (`seed`, `hsv`, `translate`) from `base` into `c`.
pub fn carry_over(base: Option<&TrainConfig>, mut c: TrainConfig) -> TrainConfig {
    if let Some(b) = base {
        c.seed = b.seed;
        c.augment.hsv = b.augment.hsv;
        c.augment.translate = b.augment.translate;
    }
    c
}

pub const IMGSZ: [u32; 5] = [320, 480, 640, 800, 1024];
pub const DEVICES: [&str; 3] = ["auto", "gpu:0", "cpu"];
pub const OPTIMIZERS: [Optimizer; 4] = [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd];

#[cfg(test)]
mod retry_tests {
    use super::{BATCHES, batch_index, carry_over, retry_batch};
    use crate::api::{Arch, Augment, Head, Optimizer, TrainConfig};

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
}

#[cfg(test)]
mod form_tests {
    use super::*;
    use crate::api::{Arch, Backend, Run};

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
        let base = crate::api::mock::MockBackend::new(4200, true).runs().unwrap().remove(0);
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
        let base = crate::api::mock::MockBackend::new(4200, true).runs().unwrap().remove(0);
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
