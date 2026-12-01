//! Bounded LRU cache of recent `predict_batch` payloads (`folo://predictions/{batch_id}`).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use serde_json::Value;

pub(crate) const MAX_BATCHES: usize = 64;
pub(crate) const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;

struct Entry {
    value: Arc<Value>,
    bytes: usize,
}

pub(crate) enum BatchLookup {
    Found(Arc<Value>),
    Evicted,
    NotFound,
}

pub(crate) struct BatchCache {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    seq: u64,
    order: VecDeque<String>,
    entries: HashMap<String, Entry>,
}

impl BatchCache {
    pub(crate) fn new() -> Self {
        Self::with_limits(MAX_BATCHES, MAX_BATCH_BYTES)
    }

    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            seq: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    /// Allocates `pb_<n>`, builds its payload, and inserts it; leaves `seq` and cache untouched if oversized.
    pub(crate) fn try_insert_next(&mut self, build: impl FnOnce(&str) -> Value) -> Option<String> {
        if self.max_entries == 0 {
            return None;
        }
        let next_seq = self.seq.saturating_add(1);
        let id = format!("pb_{next_seq}");
        let value = Arc::new(build(&id));
        self.try_insert(id.clone(), value).then(|| {
            self.seq = next_seq;
            id
        })
    }

    /// Inserts or replaces `id` as MRU, evicting LRU entries to satisfy `max_entries` and `max_bytes`.
    pub(crate) fn try_insert(&mut self, id: String, value: Arc<Value>) -> bool {
        let bytes = estimate_json_bytes(&value);
        if self.max_entries == 0 || bytes > self.max_bytes {
            return false;
        }
        if let Some(old) = self.entries.get_mut(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes).saturating_add(bytes);
            (old.value, old.bytes) = (value, bytes);
            self.promote(&id);
        } else {
            self.order.push_back(id.clone());
            self.entries.insert(id, Entry { value, bytes });
            self.total_bytes = self.total_bytes.saturating_add(bytes);
        }
        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else { break };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
        true
    }

    pub(crate) fn get(&mut self, id: &str) -> Option<Arc<Value>> {
        let value = Arc::clone(&self.entries.get(id)?.value);
        self.promote(id);
        Some(value)
    }

    pub(crate) fn lookup(&mut self, id: &str) -> BatchLookup {
        if let Some(v) = self.get(id) {
            return BatchLookup::Found(v);
        }
        if is_issued_batch_id(id, self.seq) { BatchLookup::Evicted } else { BatchLookup::NotFound }
    }

    fn promote(&mut self, id: &str) {
        if !self.order.back().is_some_and(|k| k == id)
            && let Some(pos) = self.order.iter().position(|k| k == id)
            && let Some(key) = self.order.remove(pos)
        {
            self.order.push_back(key);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }
    #[cfg(test)]
    pub(crate) fn contains(&self, id: &str) -> bool {
        self.entries.contains_key(id)
    }
}

fn is_issued_batch_id(id: &str, issued: u64) -> bool {
    let Some(rest) = id.strip_prefix("pb_") else { return false };
    !rest.is_empty()
        && !rest.starts_with('0')
        && rest.bytes().all(|b| b.is_ascii_digit())
        && rest.parse::<u64>().is_ok_and(|n| n <= issued)
}

fn estimate_json_bytes(v: &Value) -> usize {
    let (mut total, mut stack) = (0usize, vec![v]);
    while let Some(cur) = stack.pop() {
        let add = match cur {
            Value::Null | Value::Bool(true) => 4,
            Value::Bool(false) => 5,
            Value::Number(_) => 8,
            Value::String(s) => s.len().saturating_add(2),
            Value::Array(items) => {
                stack.extend(items.iter());
                items.len().saturating_add(2)
            }
            Value::Object(map) => {
                let mut n = 2usize;
                for (k, val) in map {
                    n = n.saturating_add(k.len()).saturating_add(4);
                    stack.push(val);
                }
                n
            }
        };
        total = total.saturating_add(add);
    }
    total
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn evicts_least_recently_used_and_promotes_on_get() {
        let mut cache = BatchCache::with_limits(3, usize::MAX);
        for i in 1..=3 {
            assert!(cache.try_insert(format!("pb_{i}"), Arc::new(json!({ "id": i }))));
        }
        assert_eq!(cache.get("pb_1").unwrap()["id"], 1);
        assert!(cache.try_insert("pb_4".into(), Arc::new(json!({ "id": 4 }))));
        assert_eq!(
            (
                cache.len(),
                cache.contains("pb_1"),
                cache.contains("pb_2"),
                cache.contains("pb_3"),
                cache.contains("pb_4")
            ),
            (3, true, false, true, true)
        );

        assert!(cache.try_insert("pb_3".into(), Arc::new(json!({ "id": 33 }))));
        assert_eq!((cache.len(), cache.get("pb_3").unwrap()["id"].as_i64()), (3, Some(33)));
        assert!(cache.try_insert("pb_5".into(), Arc::new(json!({ "id": 5 }))));
        assert_eq!(
            (cache.contains("pb_1"), cache.contains("pb_3"), cache.contains("pb_4"), cache.contains("pb_5")),
            (false, true, true, true)
        );
    }

    #[test]
    fn enforces_byte_budget_and_rejects_oversized_single_entry() {
        let payload = |n: usize| Arc::new(json!({ "blob": "x".repeat(n) }));
        let one = estimate_json_bytes(&payload(100));
        let budget = one * 2 + 10;
        let mut cache = BatchCache::with_limits(10, budget);
        assert!(
            cache.try_insert("pb_1".into(), payload(100)) && cache.try_insert("pb_2".into(), payload(100))
        );
        assert_eq!((cache.len(), cache.total_bytes()), (2, one * 2));

        assert!(cache.try_insert("pb_3".into(), payload(100)));
        assert_eq!(
            (
                cache.len(),
                cache.contains("pb_1"),
                cache.contains("pb_2"),
                cache.contains("pb_3"),
                cache.total_bytes()
            ),
            (2, false, true, true, one * 2)
        );

        assert!(!cache.try_insert("pb_big".into(), payload(1000)));
        assert!(cache.len() == 2 && !cache.contains("pb_big") && cache.total_bytes() <= budget);
        assert!(cache.try_insert_next(|id| json!({ "batch_id": id, "blob": "x".repeat(1000) })).is_none());
        assert_eq!(
            (cache.len(), cache.try_insert_next(|id| json!({ "batch_id": id })).as_deref()),
            (2, Some("pb_1"))
        );
    }

    #[test]
    fn zero_capacity_never_stores_entries() {
        let mut cache = BatchCache::with_limits(0, 1024);
        assert!(!cache.try_insert("pb_1".into(), Arc::new(json!({ "id": 1 }))));
        assert!(cache.try_insert_next(|id| json!({ "batch_id": id })).is_none());
        assert_eq!((cache.len(), cache.total_bytes(), cache.get("pb_1").is_none()), (0, 0, true));
    }

    #[test]
    fn insert_next_and_lookup_distinguish_evicted_from_unknown() {
        let mut cache = BatchCache::with_limits(2, usize::MAX);
        let ids: Vec<_> =
            (0..3).map(|_| cache.try_insert_next(|id| json!({ "batch_id": id })).unwrap()).collect();
        assert_eq!(ids, ["pb_1", "pb_2", "pb_3"]);
        assert!(matches!(cache.lookup("pb_1"), BatchLookup::Evicted));
        assert!(matches!(cache.lookup("pb_2"), BatchLookup::Found(v) if v["batch_id"] == "pb_2"));
        assert!(matches!(cache.lookup("pb_3"), BatchLookup::Found(v) if v["batch_id"] == "pb_3"));
        for unknown in ["pb_4", "pb_01", "pb_0", "bogus"] {
            assert!(matches!(cache.lookup(unknown), BatchLookup::NotFound), "{unknown}");
        }
    }
}
