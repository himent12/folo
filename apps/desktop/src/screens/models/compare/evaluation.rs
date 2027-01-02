//! Fresh, independent evaluations for the selected checkpoints. The model detail cache has
//! no dataset revision, so it cannot establish whether two AP reports are comparable.

use crate::app::Cx;
use std::collections::HashMap;

use crate::api::{ApiResult, Backend, Model, ModelEval, ModelSource};
use crate::app::{FoloApp, ServerMode};
use crate::store::{Load, Store};

/// Selection and independently retryable evaluation reads for Model Compare.
#[derive(Default)]
pub struct ModelCompareState {
    /// Ordered model ids. Slot zero is the baseline.
    pub ids: Vec<String>,
    /// Models visible under a list filter, resolved once the run and dataset lists are available.
    pub(crate) from_filter: Option<Vec<String>>,
    /// Show AP at 0.5 IoU instead of the mean over 0.5 through 0.95.
    pub(super) ap50: bool,
    reads: HashMap<String, Read>,
    ticket: u64,
}

struct Read {
    model: Model,
    dataset_id: Option<String>,
    ticket: u64,
    reply: Load<Evaluation>,
}

pub(super) struct Evaluation {
    pub report: ModelEval,
    pub revision: Option<String>,
}

fn dataset_id<'a>(store: &'a Store, model: &Model) -> Option<&'a str> {
    (!matches!(model.source, Some(ModelSource::Published | ModelSource::File)))
        .then(|| store.run(model.run_id.as_deref()?).map(|r| r.config.dataset_id.as_str()))
        .flatten()
}

fn evaluate(api: &dyn Backend, id: &str, dataset: Option<&str>, demo: bool) -> ApiResult<Evaluation> {
    // /eval does not carry a revision. Keep individual AP when either read fails or the
    // dataset changes while the server is scoring the model. Demo fixtures are immutable.
    let revision = || {
        if demo {
            return Some("demo".to_string());
        }
        api.dataset(dataset?).ok()?.revision.filter(|v| !v.trim().is_empty())
    };
    let before = revision();
    let mut report = api.model_eval(id)?;
    let known = demo || (dataset.is_some() && dataset == report.dataset_id.as_deref());
    let revision = before.filter(|v| known && revision().as_ref() == Some(v));
    // Comparison never renders the dense matrix or PR curves. Drop them before caching.
    report.pr = Vec::new();
    report.confusion = Vec::new();
    Ok(Evaluation { report, revision })
}

impl ModelCompareState {
    crate::impl_fns! {
        /// Forget reports on navigation or explicit refresh. Outstanding callbacks are keyed by
        /// monotonically increasing tickets so a rapid return cannot adopt an older response.
        pub(crate) fn clear_reports(&mut self) => self.reads.clear();
        /// Let the next render recover requests interrupted by a lost connection.
        pub(crate) fn forget_unreachable(&mut self) =>
            self.reads.retain(|_, read| read.reply.error().is_none_or(|e| e.code != "server_unreachable"));
        pub(super) fn reply(&self, id: &str) -> Option<&Load<Evaluation>> => self.reads.get(id).map(|read| &read.reply);
        pub(super) fn pending(&self) -> bool => self.ids.iter().any(|id| self.reply(id).is_none_or(Load::is_loading));
    }

    // Adding or replacing a model refreshes its peers. Reordering the same group or removing a candidate preserves the remaining evaluations.
    fn keep_selection(&mut self, store: &Store, models: &[Model]) -> bool {
        self.reads.retain(|_, read| {
            models.iter().any(|m| m == &read.model && dataset_id(store, m) == read.dataset_id.as_deref())
        });
        self.reads.len() != models.len()
    }
}

impl FoloApp {
    pub(super) fn ensure_comparison(&mut self, models: &[Model], cx: &mut Cx<'_>) {
        if models.len() < 2 {
            self.model_compare.clear_reports();
            return;
        }
        if !self.model_compare.keep_selection(&self.store, models) {
            return;
        }
        for model in models {
            self.read_comparison(model, cx);
        }
    }

    pub(super) fn read_comparison(&mut self, model: &Model, cx: &mut Cx<'_>) {
        let dataset = dataset_id(&self.store, model).map(str::to_owned);
        let demo = self.server_mode == ServerMode::Mock;
        self.model_compare.ticket += 1;
        let ticket = self.model_compare.ticket;
        let key = model.id.clone();
        self.model_compare.reads.insert(
            key.clone(),
            Read { model: model.clone(), dataset_id: dataset.clone(), ticket, reply: Load::Loading },
        );
        let id = key.clone();
        self.fetch(
            cx,
            move |api| evaluate(api, &id, dataset.as_deref(), demo),
            move |this, result, _| {
                if let Some(read) = this.model_compare.reads.get_mut(&key).filter(|r| r.ticket == ticket) {
                    read.reply = result.into();
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ApiError;
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn comparison_waits_for_context_and_recovers_when_the_dataset_list_fails() {
        let mut h = AppHarness::open();
        h.mutate_settle(|app| app.store.datasets = Load::Loading);
        h.drive_settle(|app, w, cx| app.open_model_compare(Some("m_7c12".into()), w, cx));
        h.check(|app| app.model_compare.reads.is_empty() && app.model_compare.ids.len() == 1);
        h.mutate_settle(|app| app.store.datasets = Load::Failed(ApiError::new("failed", "test")));
        h.assert_mounted(&["model-cmp-retry", "model-cmp-copy-csv"]);
        h.check(|app| app.model_compare_export_inputs().is_some());
        h.activate_settle("model-cmp-retry");
        h.check(|app| app.model_compare.ids.len() == 2 && app.model_compare_export_inputs().is_some());
    }

    #[test]
    fn group_refreshes_on_add_but_not_on_reorder_and_failed_reads_retry_alone() {
        let mut h = AppHarness::open();
        h.drive_settle(|app, w, cx| app.open_model_compare(Some("m_7c12".into()), w, cx));
        let (base, peer, fresh, first) = h.read(|app| {
            let state = &app.model_compare;
            (
                state.ids[0].clone(),
                state.ids[1].clone(),
                app.comparison_options(None)[0].id.clone(),
                state.ticket,
            )
        });
        h.act_settle(|app, cx| app.model_compare_make_baseline(&peer, cx));
        h.check(|app| app.model_compare.ticket == first);
        h.act_settle(|app, cx| app.model_compare_add(fresh.clone(), cx));
        h.check(|app| app.model_compare.ticket == first + 3 && !app.model_compare.pending());
        h.mutate_settle(|app| {
            let read = app.model_compare.reads.get_mut(&base).unwrap();
            read.reply = Load::Failed(ApiError::new("no_matching_dataset", "test"));
        });
        h.activate_settle(&format!("model-cmp-retry-{base}"));
        h.assert_focused(&format!("model-cmp-open-{base}"));
        h.check(|app| {
            app.model_compare.ticket == first + 4 && app.model_compare.reply(&base).unwrap().ready().is_some()
        });
        h.act_settle(|app, cx| app.model_compare_remove(&fresh, cx));
        h.check(|app| app.model_compare.ticket == first + 4 && app.model_compare.reads.len() == 2);
        h.mutate_settle(|app| app.model_item_mut(&peer).bytes += 1);
        h.check(|app| app.model_compare.ticket == first + 6);
    }
}
