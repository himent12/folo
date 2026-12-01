//! Bounded ring of recently deleted runs, models, and datasets so stale links redirect cleanly.

use std::collections::{HashMap, VecDeque};

/// Maximum deletions retained in memory.
pub const KEEP: usize = 256;

/// Bounded FIFO map of recently deleted item ids to display names.
#[derive(Default)]
pub struct Deleted {
    names: HashMap<String, String>,
    order: VecDeque<String>,
}

impl Deleted {
    /// Records `id` (named `name`) as deleted, evicting the oldest entry past [`KEEP`].
    pub fn insert(&mut self, id: String, name: String) {
        if self.names.insert(id.clone(), name).is_some() {
            self.order.retain(|i| *i != id);
        }
        self.order.push_back(id);
        while self.order.len() > KEEP {
            if let Some(old) = self.order.pop_front() {
                self.names.remove(&old);
            }
        }
    }

    /// Removes `id` when re-registered.
    pub fn remove(&mut self, id: &str) {
        if self.names.remove(id).is_some() {
            self.order.retain(|i| i != id);
        }
    }

    pub fn get(&self, id: &str) -> Option<&String> {
        self.names.get(id)
    }

    pub fn clear(&mut self) {
        self.names.clear();
        self.order.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.order.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{Deleted, KEEP};

    #[test]
    fn only_the_latest_deletions_are_kept() {
        let mut d = Deleted::default();
        for i in 0..KEEP + 44 {
            d.insert(format!("run_{i}"), format!("run {i}"));
        }
        assert_eq!(d.len(), KEEP);
        assert!(d.get("run_0").is_none() && d.get("run_43").is_none());
        assert_eq!(d.get("run_44").map(String::as_str), Some("run 44"));
        assert_eq!(
            d.get(&format!("run_{}", KEEP + 43)).map(String::as_str),
            Some(&*format!("run {}", KEEP + 43))
        );
        d.insert("run_44".into(), "run 44".into());
        assert_eq!(d.len(), KEEP);
        d.insert("one more".into(), "x".into());
        assert!(d.get("run_44").is_some() && d.get("run_45").is_none());
        d.remove("run_44");
        assert!(d.get("run_44").is_none() && d.len() == KEEP - 1);
    }
}
