//! The New loop form on the Loops tab.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::{field, form_body, form_row, panel_sub, sm, with_form_error};
use crate::api::Bench;
use crate::app::FoloApp;
use crate::bench::{
    BenchForm, LOOP_EPOCHS, LOOP_GENERATIONS, SourceChoice, SourcePick, loop_pool_likely_empty,
    loop_pool_overlaps,
};
use crate::controls::Btn;
use crate::theme::Theme;
use crate::ui::*;

impl FoloApp {
    /// The New loop form: the teacher, the pool it labels, how many generations and how long each
    /// student trains (its architecture and image size are the teacher's).
    pub(super) fn new_loop_form(
        &mut self,
        t: &Theme,
        b: &Bench,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let teachers = self.bench_teachers(b);
        let others: Vec<_> = self
            .store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| !teachers.iter().any(|t| t.id == m.id))
            .cloned()
            .collect();
        let off: Vec<Option<SharedString>> = (0..teachers.len() + others.len())
            .map(|i| {
                (i >= teachers.len()).then(|| "Its classes aren't this benchmark's, in the same order".into())
            })
            .collect();
        let models: Vec<_> = teachers.iter().chain(&others).cloned().collect();
        let sources = self.bench_sources();
        let Some(f) = self.bench.new_loop.as_ref() else { return div().into_any_element() };
        let (teacher, generations, epochs, submitting, error) =
            (f.teacher.clone(), f.generations, f.epochs, f.submitting, f.error.clone());
        let choice = self.source_choice(&sources, f.pool.as_ref());
        let teacher_gone = self.loop_teacher_deleted();
        let teacher_i = teacher.as_ref().and_then(|id| teachers.iter().position(|m| &m.id == id));
        let ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
        let teacher_label: SharedString = teacher_i.and_then(|i| teachers.get(i)).map_or_else(
            || {
                if teacher_gone || !teachers.is_empty() { "Pick a teacher" } else { "No model can teach" }
                    .into()
            },
            |m| m.name.clone().into(),
        );
        let teacher_opts = models
            .iter()
            .map(|m| {
                (
                    m.name.clone().into(),
                    Some(format!("{} · {} px", self.store.model_arch(m).as_str(), m.imgsz).into()),
                )
            })
            .collect();
        let mut u = self.bui(t, w, cx);
        let teacher_select = u.sel_with(
            "bench-loop-teacher",
            teacher_label,
            teacher_opts,
            teacher_i.unwrap_or(models.len()),
            &off,
            move |this, i, cx| {
                if let Some(f) = this.bench.new_loop.as_mut() {
                    (f.teacher, f.error) = (ids.get(i).cloned(), None);
                }
                cx.notify();
            },
        );
        let pool_select =
            u.app.source_select("bench-loop-pool", &sources, choice, u.w, u.cx, |this, id, cx| {
                if let Some(f) = this.bench.new_loop.as_mut() {
                    (f.pool, f.error) = (Some(id), None);
                }
                cx.notify();
            });
        let gen_ctl = u.seg_nums("bench-loop-gens", &LOOP_GENERATIONS, "", generations, |this, i, cx| {
            if let Some(f) = this.bench.new_loop.as_mut() {
                f.generations = i.min(LOOP_GENERATIONS.len() - 1);
            }
            cx.notify();
        });
        let ep_ctl = u.seg_nums("bench-loop-epochs", &LOOP_EPOCHS, "", epochs, |this, i, cx| {
            if let Some(f) = this.bench.new_loop.as_mut() {
                f.epochs = i.min(LOOP_EPOCHS.len() - 1);
            }
            cx.notify();
        });
        let picked = choice.index().map(|i| &sources[i]);
        let pool_images = picked.map(SourcePick::pool_images);
        let pool_noun =
            if matches!(picked, Some(SourcePick::Job { .. })) { "images of the job" } else { "train images" };
        let (overlaps, likely_empty) = (
            picked.is_some_and(|p| loop_pool_overlaps(b, p)),
            picked.is_some_and(|p| loop_pool_likely_empty(b, p)),
        );
        let gens = LOOP_GENERATIONS[generations];
        let (note, note_color) = match (teacher_i.and_then(|i| teachers.get(i)), pool_images) {
            (None, _) if teacher_gone => ("Its teacher was deleted. Pick another.".into(), t.text_secondary),
            (_, None) if choice == SourceChoice::Deleted => {
                ("Its pool was deleted. Pick another.".into(), t.text_secondary)
            }
            (None, _) if !teachers.is_empty() => {
                ("Pick a teacher: it labels the pool.".into(), t.text_secondary)
            }
            (None, _) => (
                "No model can teach yet: a teacher is trained on this benchmark's classes, in its order."
                    .into(),
                t.text_secondary,
            ),
            (_, None) => (
                "Add a dataset or label images in a labeling job first: the teacher labels its images."
                    .into(),
                t.text_secondary,
            ),
            (_, Some(0)) => ("That pool has no images: pick another.".into(), t.text_secondary),
            (Some(_), Some(n)) if likely_empty => (
                format!(
                    "All {} {pool_noun} come from this benchmark's source and will be excluded unless files changed on disk. Pick another pool.",
                    int(n)
                ),
                t.warning_text,
            ),
            (Some(m), Some(n)) => (
                format!(
                    "{} labels {} {pool_noun} by itself; a {} student trains {} epochs on those labels alone and runs here. {}{}",
                    m.name,
                    int(n),
                    u.app.store.model_arch(m).as_str(),
                    LOOP_EPOCHS[epochs],
                    if gens > 1 {
                        format!("Each student teaches the next, {gens} generations in all.")
                    } else {
                        "One generation.".into()
                    },
                    if overlaps {
                        " Images that are also in this benchmark are left out of the pool."
                    } else {
                        ""
                    },
                ),
                t.text_secondary,
            ),
        };
        let bid = b.id.clone();
        let start_off = if submitting {
            Some("Starting the loop")
        } else if teacher_i.is_none() || pool_images.unwrap_or(0) == 0 {
            Some("It needs a model to teach and a pool with images")
        } else {
            None
        };
        let start = u.opt(
            "bench-loop-start",
            if submitting { "Starting…" } else { "Start loop" },
            Btn::Primary,
            Some("icons/repeat.svg"),
            start_off,
            move |this, _, cx| this.submit_new_loop(&bid, cx),
        );
        let cancel = u.plain("bench-loop-cancel", "Cancel", |this, w, cx| {
            this.close_bench_form(BenchForm::NewLoop, w, cx)
        });
        let body = form_body()
            .child(
                form_row()
                    .child(field(&t, "Teacher", div().w(px(220.)).child(teacher_select)))
                    .child(field(&t, "Pool it labels", div().w(px(220.)).child(pool_select)))
                    .child(field(&t, "Generations", gen_ctl))
                    .child(field(&t, "Epochs per student", ep_ctl)),
            )
            .child(sm(note_color, note));
        panel_sub(&t, "New loop", "Does a model's own labeling train a better model?")
            .child(
                with_form_error(body, &t, error, false)
                    .child(div().flex().gap(px(8.)).child(start).child(cancel)),
            )
            .into_any_element()
    }
}
