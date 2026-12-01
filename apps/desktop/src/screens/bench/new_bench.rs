//! The New benchmark form, and the source picker it shares with the New loop form.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::{field, form_body, form_row, hwrap, panel_sub, sm, vstack, with_form_error};
use crate::app::{FoloApp, SYNTH_CLASSES, act};
use crate::bench::{
    BENCH_GEN_IMGSZ, BENCH_SPLITS, BenchForm, BenchSourceKind, SourceChoice, SourceId, SourcePick,
    validate_generated_bench,
};
use crate::controls::Btn;
use crate::theme::{Theme, ty};
use crate::ui::*;

impl FoloApp {
    /// A picker of image sources: the datasets (their split counts beside them), then labeling jobs.
    pub(super) fn source_select(
        &self,
        key: &'static str,
        sources: &[SourcePick],
        choice: SourceChoice,
        w: &Window,
        cx: &mut Context<Self>,
        pick: impl Fn(&mut Self, SourceId, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        let label: SharedString = match choice {
            SourceChoice::At(i) => sources[i].name().to_string().into(),
            SourceChoice::Missing => "No datasets or labeling jobs".into(),
            SourceChoice::Deleted => "Pick a source".into(),
        };
        let ids: Vec<SourceId> = sources.iter().map(SourcePick::id).collect();
        let options = sources
            .iter()
            .map(|s| {
                let meta = match s {
                    SourcePick::Dataset { splits, .. } => format!(
                        "{} train · {} val · {} test",
                        int(splits.train),
                        int(splits.val),
                        int(splits.test)
                    ),
                    SourcePick::Job { labeled, .. } => format!("labeling job · {} labeled", int(*labeled)),
                };
                (s.name().to_string().into(), Some(meta.into()))
            })
            .collect();
        self.select(
            key,
            label,
            options,
            choice.index().unwrap_or(sources.len()),
            w,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(id) = ids.get(i) {
                    pick(this, id.clone(), cx);
                }
            }),
        )
    }

    pub(super) fn new_bench_form(&mut self, t: &Theme, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = *t;
        let (generated_on, sources) = (self.bench_generated_on(), self.bench_sources());
        let Some(f) = self.bench.new_bench.as_ref() else { return div().into_any_element() };
        let (source_kind, split, gen_imgsz, gen_vary_aspect, submitting, error) =
            (f.source_kind, f.split, f.gen_imgsz, f.gen_vary_aspect, f.submitting, f.error.clone());
        let choice = self.source_choice(&sources, f.source.as_ref());
        let (name_input, gen_images_input, gen_classes_input, gen_seed_input) =
            (f.name.clone(), f.gen_images.clone(), f.gen_classes.clone(), f.gen_seed.clone());

        let name_text = name_input.read(cx).text().to_string();
        let name_bad = name_text.trim().is_empty() || name_text.trim().chars().count() > 100;
        let mut u = self.bui(t, w, cx);
        let name = u.text_field(name_input, 260., name_bad, true);
        let kind_ctl = generated_on.then(|| {
            u.seg(
                "bench-new-kind",
                &["Dataset / Job", "Generated"],
                usize::from(source_kind == BenchSourceKind::Generated),
                |this, i, cx| {
                    this.pick_bench_source_kind(
                        if i == 1 { BenchSourceKind::Generated } else { BenchSourceKind::Existing },
                        cx,
                    );
                },
            )
        });

        let (source_fields, note, disabled_reason): (AnyElement, String, Option<&'static str>) =
            if source_kind == BenchSourceKind::Existing {
                let src_select =
                    u.app.source_select("bench-new-ds", &sources, choice, u.w, u.cx, |this, id, cx| {
                        this.pick_bench_source(Some(id), None, cx)
                    });
                let (picked, deleted) =
                    (choice.index().map(|i| &sources[i]), choice == SourceChoice::Deleted);
                let counts: Vec<u64> =
                    BENCH_SPLITS.iter().map(|s| picked.map_or(0, |p| p.images(*s))).collect();
                let split_ctl = matches!(picked, Some(SourcePick::Dataset { .. })).then(|| {
                    let names: Vec<String> = BENCH_SPLITS
                        .iter()
                        .zip(&counts)
                        .map(|(s, n)| format!("{}\u{a0}{}", s.as_str(), int(*n)))
                        .collect();
                    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                    let off: Vec<Option<SharedString>> =
                        counts.iter().map(|n| (*n == 0).then(|| "No images in this split".into())).collect();
                    u.app.segmented_with(
                        "bench-new-split",
                        &refs,
                        split,
                        &off,
                        u.w,
                        u.cx,
                        Rc::new(|this, i, _, cx| this.pick_bench_source(None, Some(i), cx)),
                    )
                });
                let empty = picked.is_none_or(|p| p.images(BENCH_SPLITS[split]) == 0);
                let note = match picked.map(|p| (p, p.images(BENCH_SPLITS[split]))) {
                Some((_, n)) if n > 500 => format!("{} images: a seeded sample of 500 is copied and frozen with their boxes.", int(n)),
                Some((SourcePick::Job { .. }, n)) => format!("{} of the job, copied and frozen with their boxes.", counted(n, "labeled image", "labeled images")),
                Some((_, 0)) => "This split has no images: pick another.".into(),
                Some((_, n)) => format!("{}, copied and frozen with their boxes.", counted(n, "image", "images")),
                None if deleted => "That source was deleted. Pick another.".into(),
                None if generated_on => "Add a dataset or label images in a labeling job first, or switch Source to Generated.".into(),
                None => "Add a dataset or label images in a labeling job first.".into(),
            };
                let why_off = if empty {
                    Some(if deleted {
                        "Pick another source"
                    } else if picked.is_none() {
                        "Add a dataset or labeling job first"
                    } else {
                        "This split has no images: pick another"
                    })
                } else if name_bad {
                    Some("Enter a benchmark name (1 to 100 characters)")
                } else {
                    None
                };
                let row = form_row()
                    .child(field(&t, "Name", name))
                    .when_some(kind_ctl, |d, k| d.child(field(&t, "Source", k)))
                    .child(field(&t, "Images from", div().w(px(240.)).child(src_select)))
                    .when_some(split_ctl, |d, s| d.child(field(&t, "Split", s)))
                    .into_any_element();
                (row, note, why_off)
            } else {
                let imgsz_i = gen_imgsz.min(BENCH_GEN_IMGSZ.len() - 1);
                let (imgs_text, seed_text, cls_text) = (
                    gen_images_input.read(u.cx).text().to_string(),
                    gen_seed_input.read(u.cx).text().to_string(),
                    gen_classes_input.read(u.cx).text().to_string(),
                );
                let checked = validate_generated_bench(
                    &imgs_text,
                    &seed_text,
                    &cls_text,
                    BENCH_GEN_IMGSZ[imgsz_i],
                    gen_vary_aspect,
                );
                let errs = checked.as_ref().err().cloned().unwrap_or_default();
                let images_ctl = u.text_field(gen_images_input, 104., errs.images.is_some(), true);
                let seed_ctl = u.text_field(gen_seed_input, 120., errs.seed.is_some(), true);
                let classes_ctl = u.text_field(gen_classes_input, 320., errs.classes.is_some(), true);
                let size_ctl = u.seg_nums(
                    "bench-new-gen-imgsz",
                    &BENCH_GEN_IMGSZ,
                    "\u{a0}px",
                    imgsz_i,
                    |this, i, cx| {
                        if let Some(f) = this.bench.new_bench.as_mut() {
                            (f.gen_imgsz, f.error) = (i.min(BENCH_GEN_IMGSZ.len() - 1), None);
                            cx.notify();
                        }
                    },
                );
                let vary_ctl = u.chip(
                    "bench-new-gen-vary-aspect",
                    "Varied aspect",
                    gen_vary_aspect,
                    "Mix 1:1, 4:3, 3:4, 16:9, and 3:2 aspect ratios instead of square frames",
                    |this, _, cx| {
                        if let Some(f) = this.bench.new_bench.as_mut() {
                            (f.gen_vary_aspect, f.error) = (!f.gen_vary_aspect, None);
                            cx.notify();
                        }
                    },
                );
                let presets = [
                    ("bench-new-gen-cls-0", "3 shapes"),
                    ("bench-new-gen-cls-1", "5 shapes"),
                    ("bench-new-gen-cls-2", "8 shapes"),
                ];
                let preset_row = hwrap(8.).child(classes_ctl).children(presets.into_iter().enumerate().map(
                    |(idx, (key, label))| {
                        u.app.chip(
                            key,
                            label,
                            SYNTH_CLASSES[idx].join(", ") == cls_text.trim(),
                            None,
                            None,
                            u.w,
                            u.cx,
                            act(move |this, _, cx| this.set_bench_gen_class_preset(idx, cx)),
                        )
                    },
                ));
                let note = checked.as_ref().map_or_else(
                |_| "Deterministic procedural scenes (1 to 5,000 images, 1 to 8 classes) generated directly on the server without registering a dataset.".into(),
                generated_preview_note,
            );
                let why_off = if !generated_on {
                    Some("This server doesn't advertise bench_generated_source")
                } else if errs.any() {
                    Some("Fix the highlighted generated-source fields first")
                } else if name_bad {
                    Some("Enter a benchmark name (1 to 100 characters)")
                } else {
                    None
                };
                let ferr = |l: &str, ctl: AnyElement, err: Option<String>| {
                    vstack(4.)
                        .child(caption(&t, l))
                        .child(ctl)
                        .when_some(err, |d, m| d.child(text(ty::XS, t.danger_text).child(m)))
                };
                let rows = vstack(12.)
                    .child(
                        form_row()
                            .child(field(&t, "Name", name))
                            .when_some(kind_ctl, |d, k| d.child(field(&t, "Source", k)))
                            .child(ferr(
                                "Images",
                                images_ctl.into_any_element(),
                                errs.images.map(str::to_string),
                            ))
                            .child(ferr("Seed", seed_ctl.into_any_element(), errs.seed.map(str::to_string))),
                    )
                    .child(
                        form_row()
                            .child(field(&t, "Image size", size_ctl))
                            .child(field(&t, "Aspect ratio", vary_ctl))
                            .child(ferr(
                                "Classes (comma-separated, 1–8)",
                                preset_row.into_any_element(),
                                errs.classes,
                            )),
                    )
                    .into_any_element();
                (rows, note, why_off)
            };

        let create = u.opt(
            "bench-new-create",
            if submitting { "Creating…" } else { "Create benchmark" },
            Btn::Primary,
            Some("icons/plus.svg"),
            if submitting { Some("Creating the benchmark") } else { disabled_reason },
            |this, _, cx| this.submit_new_bench(cx),
        );
        let cancel = u.plain("bench-new-cancel", "Cancel", |this, w, cx| {
            this.close_bench_form(BenchForm::NewBench, w, cx)
        });
        let body = form_body().child(source_fields).child(sm(t.text_secondary, note));
        panel_sub(&t, "New benchmark", "Default plan: twelve conditions at three severities")
            .child(
                with_form_error(body, &t, error, false)
                    .child(div().flex().gap(px(8.)).child(create).child(cancel)),
            )
            .into_any_element()
    }
}

/// Preview caption for a valid generated benchmark specification (proper singular/plural nouns).
pub(super) fn generated_preview_note(spec: &folo_bench::GeneratedSourceSpec) -> String {
    let geom = if spec.vary_aspect {
        format!("up to {} px (varied aspect)", spec.imgsz)
    } else {
        format!("{}×{} px", spec.imgsz, spec.imgsz)
    };
    format!(
        "{} deterministic {geom} {} ({}, seed {}), generated on the server with exact boxes.",
        int(spec.images as u64),
        if spec.images == 1 { "scene" } else { "scenes" },
        counted(spec.classes.len() as u64, "class", "classes"),
        spec.seed,
    )
}

#[cfg(test)]
mod tests {
    use super::generated_preview_note;
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::bench::{
        BenchSourceKind, parse_bench_gen_classes, parse_bench_gen_images, parse_bench_gen_seed,
        validate_generated_bench,
    };
    use crate::screens::bench::format::{is_generated_bench, source_line};

    #[test]
    fn generated_bench_validators_enforce_server_bounds() {
        for (s, want) in [
            ("64", Some(64)),
            ("1,000", Some(1000)),
            ("5000", Some(5000)),
            ("0", None),
            ("5001", None),
            ("1,5", None),
        ] {
            assert_eq!(parse_bench_gen_images(s), want);
        }
        for (s, want) in [
            ("0", Some(0)),
            ("9007199254740991", Some(folo_bench::source::MAX_SEED)),
            ("9007199254740992", None),
            ("-1", None),
        ] {
            assert_eq!(parse_bench_gen_seed(s), want);
        }
        assert_eq!(parse_bench_gen_classes("bolt, nut").unwrap(), vec!["bolt", "nut"]);
        for bad in ["", "circle, , square", "circle, circle", "a,b,c,d,e,f,g,h,i"] {
            assert!(parse_bench_gen_classes(bad).is_err());
        }
        let spec = validate_generated_bench("32", "42", "circle, square", 320, true).unwrap();
        assert_eq!((spec.images, spec.seed, spec.imgsz, spec.vary_aspect), (32, 42, 320, true));
        assert_eq!(spec.classes, vec!["circle", "square"]);
    }

    #[test]
    fn new_bench_generated_source_creates_benchmark_and_renders_header_badge() {
        let mut h = AppHarness::open();
        h.drive_frame(|this, w, cx| {
            this.navigate(Route::Benches, w, cx);
            this.open_new_bench(w, cx);
            this.pick_bench_source_kind(BenchSourceKind::Generated, cx);
            let f = this.bench.new_bench.as_mut().unwrap();
            f.name.update(cx, |i, cx| i.set_text("Synthetic Smoke", cx));
            f.gen_images.update(cx, |i, cx| i.set_text("12", cx));
            f.gen_seed.update(cx, |i, cx| i.set_text("7", cx));
            f.gen_vary_aspect = true;
            this.set_bench_gen_class_preset(1, cx);
        });
        h.assert_keys(&[
            "bench-new-kind",
            "bench-new-gen-imgsz",
            "bench-new-gen-vary-aspect",
            "bench-new-gen-cls-1",
        ]);
        h.drive_settle(|this, _, cx| this.submit_new_bench(cx));

        let created_id = h.read(|this| {
            let Route::Bench(id) = &this.route else { panic!("expected Bench route, got {:?}", this.route) };
            let b =
                this.bench.list.ready().unwrap().iter().find(|x| x.id == *id).expect("created bench in list");
            assert_eq!((b.name.as_str(), b.images, b.seed, b.classes.len()), ("Synthetic Smoke", 12, 7, 5));
            assert!(is_generated_bench(b));
            let src = source_line(b);
            assert!(
                src.contains("generated (12×640px, varied aspect, seed 7)") && !src.contains("· val"),
                "{src}"
            );
            id.clone()
        });
        assert!(!created_id.is_empty());
    }

    #[test]
    fn generated_bench_source_hidden_when_server_feature_absent() {
        let mut h = AppHarness::open();
        h.drive_frame(|this, w, cx| {
            this.store.features.retain(|f| f != crate::api::FEATURE_BENCH_GENERATED_SOURCE);
            assert!(!this.bench_generated_on());
            this.navigate(Route::Benches, w, cx);
            this.open_new_bench(w, cx);
            this.pick_bench_source_kind(BenchSourceKind::Generated, cx);
            assert_eq!(this.bench.new_bench.as_ref().unwrap().source_kind, BenchSourceKind::Existing);
        });
        h.assert_no_keys(&["bench-new-kind"]);
    }

    #[test]
    fn generated_bench_preview_pluralizes_cleanly_and_invalid_submit_leaves_no_stale_banner() {
        let one = generated_preview_note(&validate_generated_bench("1", "0", "circle", 640, false).unwrap());
        assert!(one.starts_with("1 deterministic 640×640 px scene (1 class, seed 0)"), "{one}");
        let many = generated_preview_note(
            &validate_generated_bench("64", "0", "circle, square, triangle", 640, false).unwrap(),
        );
        assert!(
            many.starts_with("64 deterministic 640×640 px scenes (3 classes, seed 0)")
                && !many.contains("classs"),
            "{many}"
        );

        let mut h = AppHarness::open();
        h.drive(|this, w, cx| {
            this.navigate(Route::Benches, w, cx);
            this.open_new_bench(w, cx);
            this.pick_bench_source_kind(BenchSourceKind::Generated, cx);
            this.bench
                .new_bench
                .as_mut()
                .unwrap()
                .gen_classes
                .update(cx, |i, cx| i.set_text("circle, circle", cx));
            this.submit_new_bench(cx);
            assert!(this.bench.new_bench.as_ref().unwrap().error.is_none());
            let f = this.bench.new_bench.as_mut().unwrap();
            f.gen_classes.update(cx, |i, cx| i.set_text("circle", cx));
            assert!(f.error.is_none());
            assert!(validate_generated_bench("64", "0", &f.gen_classes.read(cx).text(), 640, false).is_ok());
        });
    }
}
