//! Benchmark creation and "Design with an agent" forms: sources, generated-scene validation,
//! creating a benchmark, asking an agent for a plan, and applying a proposal.

use folo_ui::{AppContext, Context, Entity, Focusable, Window};

use super::{BENCH_GEN_IMGSZ, BENCH_SPLITS, BenchSourceKind, DesignForm, NewBenchForm};
use crate::api::*;
use crate::app::{FoloApp, Route, SYNTH_CLASSES};
use crate::input::TextInput;
use crate::ui::Tone;

const GENERATED_SUGGESTED_NAME: &str = "generated-shapes";

/// True when `source` is the wire representation of a server-generated synthetic benchmark.
pub fn is_generated_source(source: &BenchSource) -> bool {
    matches!(source, BenchSource::Dataset { dataset_id, split: None } if dataset_id == GENERATED_BENCH_SOURCE_ID)
}

fn trim_optional_plus(s: &str) -> Option<&str> {
    let t = s.trim();
    let t = t.strip_prefix('+').unwrap_or(t);
    (!t.is_empty() && !t.starts_with('+')).then_some(t)
}

/// Parses a generated benchmark's image count (`1..=5000`), accepting optional thousands separators.
pub fn parse_bench_gen_images(s: &str) -> Option<u32> {
    let groups: Vec<&str> = trim_optional_plus(s)?.split([',', '_', ' ']).collect();
    if let [head, rest @ ..] = groups.as_slice()
        && !rest.is_empty()
        && !((1..=3).contains(&head.len()) && rest.iter().all(|g| g.len() == 3))
    {
        return None;
    }
    groups.concat().parse::<u32>().ok().filter(|v| (1..=folo_bench::source::MAX_IMAGES).contains(v))
}

/// Parses a generated benchmark's deterministic RNG seed (`0..=2^53 - 1`).
pub fn parse_bench_gen_seed(s: &str) -> Option<u64> {
    trim_optional_plus(s)?.parse::<u64>().ok().filter(|v| *v <= folo_bench::source::MAX_SEED)
}

/// Parses comma-separated class names (`1..=8` unique non-empty names) for a generated benchmark.
pub fn parse_bench_gen_classes(s: &str) -> Result<Vec<String>, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("Enter 1 to 8 comma-separated class names.".into());
    }
    let out: Vec<String> = trimmed
        .split(',')
        .map(|p| match p.trim() {
            "" => Err("Remove empty class names between commas.".to_string()),
            name => Ok(name.to_string()),
        })
        .collect::<Result<_, _>>()?;
    folo_bench::GeneratedSourceSpec {
        images: 1,
        classes: out.clone(),
        imgsz: folo_bench::MIN_IMGSZ,
        seed: 0,
        vary_aspect: false,
    }
    .to_synthetic_config()?;
    Ok(out)
}

/// Field-level validation errors for the New benchmark form's Generated source mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GeneratedBenchErrors {
    pub images: Option<&'static str>,
    pub seed: Option<&'static str>,
    pub classes: Option<String>,
}

impl GeneratedBenchErrors {
    /// True when any field carries a validation error.
    pub fn any(&self) -> bool {
        self.images.is_some() || self.seed.is_some() || self.classes.is_some()
    }
}

/// Validates all Generated-source inputs against `folo-bench::GeneratedSourceSpec` rules.
pub fn validate_generated_bench(
    images_text: &str,
    seed_text: &str,
    classes_text: &str,
    imgsz: u32,
    vary_aspect: bool,
) -> Result<folo_bench::GeneratedSourceSpec, GeneratedBenchErrors> {
    let (images, seed) = (parse_bench_gen_images(images_text), parse_bench_gen_seed(seed_text));
    let mut errs = GeneratedBenchErrors {
        images: images.is_none().then_some("Whole number 1 to 5,000"),
        seed: seed.is_none().then_some("Whole number 0 to 9,007,199,254,740,991"),
        classes: None,
    };
    let classes = parse_bench_gen_classes(classes_text).map_err(|e| errs.classes = Some(e)).ok();
    if errs.any() {
        return Err(errs);
    }
    let spec = folo_bench::GeneratedSourceSpec {
        images: images.unwrap(),
        classes: classes.unwrap(),
        imgsz,
        seed: seed.unwrap(),
        vary_aspect,
    };
    spec.to_synthetic_config().map_err(|e| GeneratedBenchErrors { classes: Some(e), ..errs })?;
    Ok(spec)
}

/// Where a benchmark's images, or a loop's pool, can come from.
#[derive(Clone, Debug, PartialEq)]
pub enum SourcePick {
    Dataset { id: String, name: String, splits: Splits },
    Job { id: String, name: String, labeled: u64, images: u64 },
}

/// Which source a form picked, by kind and id.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceId {
    Dataset(String),
    Job(String),
}

/// What a form's source choice is in the current [`FoloApp::bench_sources`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceChoice {
    At(usize),
    Missing,
    Deleted,
}

impl SourceChoice {
    /// Index into `sources` when present.
    pub fn index(self) -> Option<usize> {
        match self {
            SourceChoice::At(i) => Some(i),
            _ => None,
        }
    }
}

impl SourcePick {
    /// Typed source identifier.
    pub fn id(&self) -> SourceId {
        match self {
            Self::Dataset { id, .. } => SourceId::Dataset(id.clone()),
            Self::Job { id, .. } => SourceId::Job(id.clone()),
        }
    }

    /// Display name of the dataset or labeling job.
    pub fn name(&self) -> &str {
        match self {
            Self::Dataset { name, .. } | Self::Job { name, .. } => name,
        }
    }

    /// Number of images available for a benchmark from `split` (or labeled count for a job).
    pub fn images(&self, split: Split) -> u64 {
        match self {
            Self::Dataset { splits, .. } => match split {
                Split::Train => splits.train,
                Split::Val => splits.val,
                Split::Test => splits.test,
            },
            Self::Job { labeled, .. } => *labeled,
        }
    }

    /// Number of pool images available to an improvement loop.
    pub fn pool_images(&self) -> u64 {
        match self {
            Self::Dataset { splits, .. } => splits.train,
            Self::Job { images, .. } => *images,
        }
    }

    /// Keeps `split` if it has images, else picks the first non-empty split.
    pub fn split_with_images(&self, split: usize) -> usize {
        if self.images(BENCH_SPLITS[split]) > 0 {
            split
        } else {
            (0..BENCH_SPLITS.len()).find(|&i| self.images(BENCH_SPLITS[i]) > 0).unwrap_or(split)
        }
    }

    /// Wire `BenchSource` for this pick at `split`.
    pub fn source(&self, split: Split) -> BenchSource {
        match self {
            Self::Dataset { id, .. } => BenchSource::Dataset { dataset_id: id.clone(), split: Some(split) },
            Self::Job { id, .. } => BenchSource::LabelJob { job_id: id.clone() },
        }
    }

    /// Default benchmark name derived from this source and `split`.
    pub fn suggested_name(&self, split: Split) -> String {
        match self {
            Self::Dataset { name, .. } => format!("{name} {}", split.as_str()),
            Self::Job { name, .. } => name.clone(),
        }
    }
}

fn prefilled_input(placeholder: &'static str, value: String, cx: &mut Context<FoloApp>) -> Entity<TextInput> {
    cx.new(|cx| {
        let mut i = TextInput::new(placeholder, cx);
        i.set_text(value, cx);
        i
    })
}

fn maybe_update_name(
    f: &NewBenchForm,
    allow: impl FnOnce(&str) -> bool,
    next: String,
    cx: &mut Context<FoloApp>,
) {
    let ok = allow(&f.name.read(cx).text());
    if ok {
        f.name.update(cx, |input, cx| input.set_text(next, cx));
    }
}

impl FoloApp {
    /// True when the connected server advertises `bench_generated_source`.
    pub fn bench_generated_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_BENCH_GENERATED_SOURCE)
    }

    /// Where images can come from: the datasets, then the labeling jobs with labeled images.
    pub fn bench_sources(&self) -> Vec<SourcePick> {
        let datasets = self.store.datasets.ready().into_iter().flatten().map(|d| SourcePick::Dataset {
            id: d.id.clone(),
            name: d.name.clone(),
            splits: d.splits,
        });
        let jobs = self.bench.jobs.ready().into_iter().flatten().filter(|j| j.counts.labeled > 0).map(|j| {
            SourcePick::Job {
                id: j.id.clone(),
                name: j.name.clone(),
                labeled: j.counts.labeled,
                images: j.counts.images,
            }
        });
        datasets.chain(jobs).collect()
    }

    /// Where a form's `picked` source is in `sources`.
    pub fn source_choice(&self, sources: &[SourcePick], picked: Option<&SourceId>) -> SourceChoice {
        let Some(id) = picked else {
            return if sources.is_empty() { SourceChoice::Missing } else { SourceChoice::At(0) };
        };
        if let Some(i) = sources.iter().position(|s| s.id() == *id) {
            return SourceChoice::At(i);
        }
        let listed = match id {
            SourceId::Dataset(_) => self.store.datasets.ready().is_some(),
            SourceId::Job(_) => self.bench.jobs.ready().is_some(),
        };
        if listed { SourceChoice::Deleted } else { SourceChoice::Missing }
    }

    /// Opens the New benchmark form.
    pub fn open_new_bench(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_agents(cx);
        let first = self.bench_sources().into_iter().next();
        let source_kind = if first.is_none() && self.bench_generated_on() {
            BenchSourceKind::Generated
        } else {
            BenchSourceKind::Existing
        };
        let split = first.as_ref().map_or(0, |s| s.split_with_images(0));
        let name = if source_kind == BenchSourceKind::Generated {
            GENERATED_SUGGESTED_NAME.to_string()
        } else {
            first.as_ref().map_or_else(|| "benchmark".to_string(), |s| s.suggested_name(BENCH_SPLITS[split]))
        };
        let input = prefilled_input("Benchmark name", name, cx);
        let fh = input.read(cx).focus_handle(cx);
        self.bench.form_seq += 1;
        self.bench.new_bench = Some(NewBenchForm {
            name: input,
            seq: self.bench.form_seq,
            source_kind,
            source: first.as_ref().map(SourcePick::id),
            split,
            gen_images: prefilled_input("64", folo_bench::DEFAULT_IMAGES.to_string(), cx),
            gen_imgsz: 2,
            gen_classes: prefilled_input(
                "circle, square, triangle",
                folo_bench::DEFAULT_CLASSES.join(", "),
                cx,
            ),
            gen_seed: prefilled_input("0", "0".to_string(), cx),
            gen_vary_aspect: false,
            submitting: false,
            error: None,
        });
        window.focus(&fh);
        cx.notify();
    }

    /// Switches the New benchmark form between Existing and Generated scenes.
    pub fn pick_bench_source_kind(&mut self, kind: BenchSourceKind, cx: &mut Context<Self>) {
        if kind == BenchSourceKind::Generated && !self.bench_generated_on() {
            return;
        }
        let sources = self.bench_sources();
        let Some(f) = self.bench.new_bench.as_ref().filter(|f| f.source_kind != kind) else { return };
        let existing_name = self
            .source_choice(&sources, f.source.as_ref())
            .index()
            .map_or_else(|| "benchmark".to_string(), |i| sources[i].suggested_name(BENCH_SPLITS[f.split]));
        let suggested = |k| match k {
            BenchSourceKind::Existing => existing_name.clone(),
            BenchSourceKind::Generated => GENERATED_SUGGESTED_NAME.to_string(),
        };
        let (old_s, next_s) = (suggested(f.source_kind), suggested(kind));
        let f = self.bench.new_bench.as_mut().unwrap();
        f.source_kind = kind;
        f.error = None;
        maybe_update_name(f, |cur| cur == old_s || cur.trim().is_empty(), next_s, cx);
        cx.notify();
    }

    /// Fills the generated-source Classes input with one of the built-in shape presets (`3`, `5`, `8`).
    pub fn set_bench_gen_class_preset(&mut self, preset: usize, cx: &mut Context<Self>) {
        let (Some(classes), Some(f)) = (SYNTH_CLASSES.get(preset), self.bench.new_bench.as_mut()) else {
            return;
        };
        let joined = classes.join(", ");
        f.gen_classes.update(cx, |input, cx| input.set_text(joined, cx));
        f.error = None;
        cx.notify();
    }

    /// Sets the New benchmark form's source and split, and updates its name if unedited.
    pub fn pick_bench_source(
        &mut self,
        source: Option<SourceId>,
        split: Option<usize>,
        cx: &mut Context<Self>,
    ) {
        let sources = self.bench_sources();
        let Some(f) = self.bench.new_bench.as_ref() else { return };
        let at = |id: Option<&SourceId>| self.source_choice(&sources, id).index().map(|i| &sources[i]);
        let old = at(f.source.as_ref()).map(|x| x.suggested_name(BENCH_SPLITS[f.split]));
        let (source_changed, source) = (source.is_some(), source.or_else(|| f.source.clone()));
        let next = at(source.as_ref()).cloned();
        let f = self.bench.new_bench.as_mut().unwrap();
        f.source = source;
        f.split = split.unwrap_or(f.split).min(BENCH_SPLITS.len() - 1);
        if source_changed && let Some(s) = &next {
            f.split = s.split_with_images(f.split);
        }
        f.error = None;
        if let Some(next_name) = next.map(|s| s.suggested_name(BENCH_SPLITS[f.split])) {
            maybe_update_name(f, |cur| old.as_deref().is_none_or(|o| o == cur), next_name, cx);
        }
        cx.notify();
    }

    /// Creates the benchmark the form describes (the default plan) and opens it.
    pub fn submit_new_bench(&mut self, cx: &mut Context<Self>) {
        let (generated_on, sources) = (self.bench_generated_on(), self.bench_sources());
        let choice =
            self.source_choice(&sources, self.bench.new_bench.as_ref().and_then(|f| f.source.as_ref()));
        let Some(f) = self.bench.new_bench.as_mut().filter(|f| !f.submitting) else { return };
        type CreateBenchReq = Box<dyn FnOnce(&dyn Backend) -> ApiResult<Bench> + Send>;
        let build = || -> Result<CreateBenchReq, Option<(&'static str, &'static str)>> {
            let name = f.name.read(cx).text().trim().to_string();
            if name.is_empty() {
                return Err(Some(("invalid_body", "Name the benchmark")));
            }
            if name.chars().count() > 100 {
                return Err(Some(("invalid_body", "Benchmark name must be at most 100 characters")));
            }
            match f.source_kind {
                BenchSourceKind::Existing => {
                    let src = match choice {
                        SourceChoice::At(i) => &sources[i],
                        SourceChoice::Missing => {
                            return Err(Some((
                                "invalid_body",
                                "Add a dataset or labeling job first: a benchmark copies its images",
                            )));
                        }
                        SourceChoice::Deleted => {
                            return Err(Some(("invalid_body", "That source was deleted: pick another")));
                        }
                    };
                    let split = BENCH_SPLITS[f.split];
                    if src.images(split) == 0 {
                        return Err(Some(("invalid_body", "That source has no images: pick another")));
                    }
                    let req = CreateBench {
                        name,
                        description: String::new(),
                        source: src.source(split),
                        max_images: None,
                        seed: 0,
                        plan: None,
                    };
                    Ok(Box::new(move |api| api.create_bench(&req)))
                }
                BenchSourceKind::Generated => {
                    if !generated_on {
                        return Err(Some((
                            "not_supported",
                            "This server doesn't advertise generated benchmark sources",
                        )));
                    }
                    let imgsz = BENCH_GEN_IMGSZ[f.gen_imgsz.min(BENCH_GEN_IMGSZ.len() - 1)];
                    let spec = validate_generated_bench(
                        &f.gen_images.read(cx).text(),
                        &f.gen_seed.read(cx).text(),
                        &f.gen_classes.read(cx).text(),
                        imgsz,
                        f.gen_vary_aspect,
                    )
                    .map_err(|_| None)?;
                    let req = CreateGeneratedBench {
                        name,
                        description: String::new(),
                        source: GeneratedBenchSource {
                            kind: "generated",
                            images: spec.images,
                            classes: spec.classes,
                            imgsz: spec.imgsz,
                            seed: spec.seed,
                            vary_aspect: spec.vary_aspect,
                        },
                        plan: None,
                    };
                    Ok(Box::new(move |api| api.create_generated_bench(&req)))
                }
            }
        };
        let req = match build() {
            Ok(req) => req,
            Err(err) => {
                f.error = err.map(|(c, m)| ApiError::new(c, m));
                cx.notify();
                return;
            }
        };
        f.submitting = true;
        f.error = None;
        let seq = f.seq;
        self.fetch(cx, req, move |this, r, cx| {
            let mine = this.bench.new_bench.as_ref().is_some_and(|f| f.seq == seq);
            match r {
                Ok(b) => {
                    this.touch(&b.id);
                    if let Some(l) = this.bench.list.ready_mut()
                        && !l.iter().any(|x| x.id == b.id)
                    {
                        l.insert(0, b.clone());
                    }
                    this.toast(Tone::Success, format!("Created {}", b.name), None, cx);
                    if mine {
                        this.bench.new_bench = None;
                        this.route_pending = Some(Route::Bench(b.id));
                    }
                }
                Err(e) => match this.bench.new_bench.as_mut().filter(|f| f.seq == seq) {
                    Some(f) => {
                        f.submitting = false;
                        f.error = Some(e);
                    }
                    None => {
                        this.toast(Tone::Danger, "Couldn't create the benchmark", Some(e.message.into()), cx)
                    }
                },
            }
        });
        cx.notify();
    }

    /// Opens "Design with an agent" for a benchmark, with the first installed agent.
    pub fn open_design(&mut self, bench: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_agents(cx);
        let agent = self.bench_agents().first().map_or(LabelAgentId::Claude, |a| a.id);
        let note = cx.new(|cx| TextInput::new("Optional: what matters most, what to leave out", cx));
        let fh = note.read(cx).focus_handle(cx);
        self.bench.form_seq += 1;
        self.bench.design = Some(DesignForm {
            bench: bench.to_string(),
            agent,
            note,
            asking: false,
            proposal: None,
            applying: false,
            error: None,
            seq: self.bench.form_seq,
        });
        window.focus(&fh);
        cx.notify();
    }

    /// Asks the chosen agent for a plan.
    pub fn ask_design(&mut self, cx: &mut Context<Self>) {
        if self.bench_agents().is_empty() {
            return;
        }
        let Some(f) = self.bench.design.as_mut().filter(|f| !f.asking) else { return };
        let req = DesignBench {
            agent: f.agent,
            model: None,
            effort: None,
            note: f.note.read(cx).text().trim().to_string(),
        };
        f.asking = true;
        f.error = None;
        let (id, seq) = (f.bench.clone(), f.seq);
        self.fetch(
            cx,
            move |api| api.design_bench(&id, &req),
            move |this, r, _| {
                let Some(f) = this.bench.design.as_mut().filter(|f| f.seq == seq) else { return };
                f.asking = false;
                match r {
                    Ok(d) => f.proposal = Some(d),
                    Err(e) => f.error = Some(e),
                }
            },
        );
        cx.notify();
    }

    /// Makes the proposed plan the benchmark's.
    pub fn apply_design(&mut self, cx: &mut Context<Self>) {
        let Some(f) = self.bench.design.as_mut().filter(|f| !f.applying) else { return };
        let Some(plan) = f.proposal.as_ref().map(|d| d.plan.clone()) else { return };
        f.applying = true;
        f.error = None;
        let (id, seq, since) = (f.bench.clone(), f.seq, self.bench.ev_seq);
        let req = UpdateBench { name: None, description: None, plan: Some(plan) };
        self.fetch(
            cx,
            move |api| api.update_bench(&id, &req),
            move |this, r, cx| match r {
                Ok(b) => {
                    this.bench.design.take_if(|f| f.seq == seq);
                    if !this.bench.touched.get(&b.id).is_some_and(|&s| s > since) {
                        this.touch(&b.id);
                        if let Some(old) =
                            this.bench.list.ready_mut().and_then(|l| l.iter_mut().find(|x| x.id == b.id))
                        {
                            *old = b;
                        }
                    }
                    this.toast(Tone::Success, "Plan updated", None, cx);
                }
                Err(e) => {
                    if let Some(f) = this.bench.design.as_mut().filter(|f| f.seq == seq) {
                        f.applying = false;
                        f.error = Some(e);
                    }
                }
            },
        );
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_name_and_count_what_a_benchmark_would_copy() {
        let ds = SourcePick::Dataset {
            id: "ds_1".into(),
            name: "pond".into(),
            splits: Splits { train: 800, val: 200, test: 0 },
        };
        assert_eq!(ds.suggested_name(Split::Val), "pond val");
        assert_eq!((ds.images(Split::Train), ds.images(Split::Test)), (800, 0));
        assert_eq!((ds.split_with_images(1), ds.split_with_images(2)), (0, 2));
        let train_only = SourcePick::Dataset {
            id: "ds_2".into(),
            name: "t".into(),
            splits: Splits { train: 9, val: 0, test: 0 },
        };
        assert_eq!(train_only.split_with_images(0), 2);
        assert_eq!(
            ds.source(Split::Test),
            BenchSource::Dataset { dataset_id: "ds_1".into(), split: Some(Split::Test) }
        );
        let job = SourcePick::Job { id: "lb_1".into(), name: "rejects".into(), labeled: 120, images: 150 };
        assert_eq!(
            (job.suggested_name(Split::Val), job.images(Split::Test), job.pool_images()),
            ("rejects".into(), 120, 150)
        );
        assert_eq!(job.source(Split::Val), BenchSource::LabelJob { job_id: "lb_1".into() });
    }
}
