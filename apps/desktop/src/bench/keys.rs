//! Esc and Ctrl+Enter on the Benchmarks screens' inline forms and pending delete confirmations.

use folo_ui::{Context, Window};

use super::load::route_bench;
use super::state::BenchTab;
use crate::app::{FoloApp, Route};

/// The bench form the page on screen shows, the one a key goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchForm {
    NewBench,
    NewLoop,
    Design,
    External,
}

impl BenchForm {
    fn opener(self) -> &'static str {
        match self {
            BenchForm::NewBench => "bench-new",
            BenchForm::NewLoop => "bench-loop-new",
            BenchForm::Design => "bench-design",
            BenchForm::External => "bench-external-open",
        }
    }
}

impl FoloApp {
    /// Closes `form` and returns focus to the button that opened it.
    pub fn close_bench_form(&mut self, form: BenchForm, window: &mut Window, cx: &mut Context<Self>) {
        match form {
            BenchForm::Design => self.bench.design = None,
            BenchForm::NewLoop => self.bench.new_loop = None,
            BenchForm::NewBench => self.bench.new_bench = None,
            BenchForm::External => self.bench.external = None,
        }
        let opener = self.fh(form.opener(), cx);
        window.focus(&opener);
        cx.notify();
    }

    /// The inline form shown on the page now, if any (a form left on another tab isn't).
    pub fn shown_bench_form(&self) -> Option<BenchForm> {
        let here = route_bench(&self.route);
        let on_tab = |tab: BenchTab, bench: &str| {
            matches!(&self.route, Route::Bench(_)) && self.bench.tab == tab && here == Some(bench)
        };
        if self.bench.external.as_ref().is_some_and(|f| on_tab(BenchTab::Leaderboard, &f.bench)) {
            Some(BenchForm::External)
        } else if self.bench.design.as_ref().is_some_and(|f| on_tab(BenchTab::Plan, &f.bench)) {
            Some(BenchForm::Design)
        } else if self.bench.new_loop.as_ref().is_some_and(|f| on_tab(BenchTab::Loops, &f.bench)) {
            Some(BenchForm::NewLoop)
        } else if self.bench.new_bench.is_some() && self.route == Route::Benches {
            Some(BenchForm::NewBench)
        } else {
            None
        }
    }

    /// Esc: closes a visible entry image preview, stands down a pending delete, or closes the open form.
    pub fn dismiss_bench_form(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if let Route::BenchEntry(bid, eid) = &self.route
            && let Some((_, _, img_id)) =
                self.bench.selected_entry_image.as_ref().filter(|(sb, se, _)| sb == bid && se == eid).cloned()
        {
            let (bid, eid) = (bid.clone(), eid.clone());
            self.bench.selected_entry_image = None;
            self.bench.entry_image_reveal = None;
            let entry_ready = self.bench_by_id(&bid).is_some()
                && self
                    .bench
                    .entries
                    .get(&bid)
                    .and_then(|l| l.ready())
                    .and_then(|l| l.iter().find(|e| e.id == eid))
                    .is_some_and(|e| e.status == crate::api::BenchEntryStatus::Done)
                && self.bench.results.get(&(bid.clone(), eid.clone())).is_some_and(|l| l.ready().is_some());
            let filter = self.bench.entry_image_filter;
            let visible = entry_ready
                && self.bench.entry_images.get(&(bid.clone(), eid)).and_then(|x| x.page.ready()).is_some_and(
                    |p| {
                        p.images.iter().any(|im| {
                            im.image.id == img_id
                                && crate::screens::bench::entry_image_matches_filter(im, filter)
                        })
                    },
                );
            if visible {
                self.bench.entry_image_reveal = Some(crate::bench::EntryImageReveal::Tile(img_id.clone()));
                let prefix =
                    if self.bench_image_failed(&bid, &img_id, None) { "eimg-retry-" } else { "eimg-open-" };
                let fh = self.fh(format!("{prefix}{img_id}"), cx);
                window.focus(&fh);
                cx.notify();
                return true;
            }
        }
        if let Some((bench, item)) = self.bench.confirm_delete.take()
            && matches!(&self.route, Route::Bench(cur) if cur == &bench)
        {
            let target = match item {
                None => Some("bench-del".to_string()),
                Some(id) if self.bench.tab == BenchTab::Loops && self.has_bench_loop(&bench, &id) => {
                    Some(format!("bench-loop-{id}-del"))
                }
                Some(id) if self.bench.tab == BenchTab::Leaderboard && self.has_bench_entry(&bench, &id) => {
                    Some(format!("bench-entry-{id}-del"))
                }
                Some(_) => None,
            };
            if let Some(target) = target {
                let fh = self.fh(target, cx);
                window.focus(&fh);
                cx.notify();
                return true;
            }
        }
        let Some(form) = self.shown_bench_form() else { return false };
        self.close_bench_form(form, window, cx);
        true
    }

    /// Ctrl+Enter: submits the inline bench form on screen. False when none is open.
    pub fn submit_bench_form(&mut self, cx: &mut Context<Self>) -> bool {
        match self.shown_bench_form() {
            Some(BenchForm::NewBench) => self.submit_new_bench(cx),
            Some(BenchForm::NewLoop) => {
                let Some(bench) = self.bench.new_loop.as_ref().map(|f| f.bench.clone()) else { return false };
                self.submit_new_loop(&bench, cx);
            }
            Some(BenchForm::Design) => {
                if self.bench.design.as_ref().is_some_and(|f| f.proposal.is_none()) {
                    self.ask_design(cx);
                }
            }
            Some(BenchForm::External) => self.submit_external_entry(cx),
            None => return false,
        }
        true
    }
}
