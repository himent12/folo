//! Model ranking rule shared across default picks and leaderboards (matches Studio's `rankByContext`).

use std::cmp::Ordering;

use super::Store;
use crate::api::Model;

/// Order `a` before `b` by higher mAP50-95 (unevaluated last), `-best` before `-last`, then earlier `created`.
pub fn better_model(a: &Model, b: &Model) -> Ordering {
    let score = |m: &Model| m.metrics.as_ref().map_or(-1., |x| x.map50_95);
    let checkpoint = |m: &Model| {
        if m.name.ends_with("-best") {
            0
        } else if m.name.ends_with("-last") {
            2
        } else {
            1
        }
    };
    score(b)
        .total_cmp(&score(a))
        .then_with(|| checkpoint(a).cmp(&checkpoint(b)))
        .then_with(|| a.created.cmp(&b.created))
}

impl Store {
    /// Dataset id a model was trained on (via its source run).
    pub fn model_dataset(&self, m: &Model) -> Option<&str> {
        m.run_id.as_ref().and_then(|r| self.run(r)).map(|r| r.config.dataset_id.as_str())
    }

    /// Best model among those trained on `dataset` if any, else overall.
    pub fn best_model(&self, dataset: Option<&str>) -> Option<&Model> {
        let models = self.models.ready()?;
        models
            .iter()
            .filter(|m| dataset.is_some_and(|d| self.model_dataset(m) == Some(d)))
            .min_by(|a, b| better_model(a, b))
            .or_else(|| models.iter().min_by(|a, b| better_model(a, b)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::api::{Backend, ModelMetrics, mock::MockBackend};

    #[test]
    fn the_best_model_is_the_highest_map_then_best_before_last() {
        let api = MockBackend::new(4200, true);
        let base = api.models().unwrap()[0].clone();
        let model = |id: &str, name: &str, created: &str, map: Option<f32>| Model {
            id: id.into(),
            name: name.into(),
            created: created.into(),
            run_id: None,
            metrics: map.map(|v| ModelMetrics {
                map50: v,
                map50_95: v,
                precision: 0.,
                recall: 0.,
                best_f1_conf: None,
            }),
            ..base.clone()
        };
        let mut list = [
            model("m_new", "bccd-n-last", "2026-11-10T02:00:00Z", Some(0.)),
            model("m_tie", "bccd-n-best", "2026-11-10T02:00:01Z", Some(0.)),
            model("m_raw", "imported", "2026-11-10T03:00:00Z", None),
            model("m_good", "shapes-n-best", "2026-11-09T01:00:00Z", Some(0.254)),
        ];
        list.sort_by(better_model);
        assert_eq!(
            list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["m_good", "m_tie", "m_new", "m_raw"]
        );

        let mut store = Store::new(Arc::new(MockBackend::new(4200, true)));
        let runs = api.runs().unwrap();
        let on_ds = &runs[0];
        let other = runs.iter().find(|r| r.config.dataset_id != on_ds.config.dataset_id).unwrap();
        store.runs = crate::store::Load::Ready(runs.clone());
        store.models = crate::store::Load::Ready(vec![
            Model { run_id: Some(other.id.clone()), ..list[0].clone() },
            Model { run_id: Some(on_ds.id.clone()), ..list[1].clone() },
        ]);
        assert_eq!(store.best_model(Some(&on_ds.config.dataset_id)).map(|m| m.id.as_str()), Some("m_tie"));
        assert_eq!(store.best_model(None).map(|m| m.id.as_str()), Some("m_good"));
        assert_eq!(store.best_model(Some("ds_none")).map(|m| m.id.as_str()), Some("m_good"));
    }
}
