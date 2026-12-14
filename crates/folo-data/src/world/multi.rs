//! Multi-domain world dataset mixing ([`MultiWorldDataset`], [`DomainBalanceMode`], and [`merge_box_sidecars`]).

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::image::Image;
use crate::world::boxes::WorldBoxSidecar;
use crate::world::dataset::{EpisodeTransitions, WorldDataset};
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// How episode counts are balanced across domains in a [`MultiWorldDataset`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainBalanceMode {
    /// Concatenate all domain episodes in source order without repetition.
    #[default]
    Concat,
    /// Deterministically repeat shorter domain episode lists up to the largest domain episode count.
    EqualPerDomain,
}

#[derive(Clone, Debug)]
struct VirtualEpisode {
    domain_idx: usize,
    local_ep: usize,
    id: String,
}

/// Merges multiple [`WorldBoxSidecar`]s across domains with namespaced episode IDs (`"{domain_idx}:{ep_id}"`),
/// validating that every sidecar is well-formed and shares identical ordered `classes`.
pub fn merge_box_sidecars(sidecars: &[WorldBoxSidecar]) -> Result<WorldBoxSidecar> {
    if sidecars.is_empty() {
        return Err(DataError::Config("merge_box_sidecars requires at least one box sidecar".into()));
    }
    sidecars[0].validate()?;
    let classes = sidecars[0].classes.clone();
    let mut episodes = BTreeMap::new();
    for (domain_idx, sc) in sidecars.iter().enumerate() {
        if domain_idx > 0 {
            sc.validate()?;
            if sc.classes != classes {
                return Err(DataError::Config(format!(
                    "domain {domain_idx} box sidecar classes {:?} != domain 0 classes {:?}",
                    sc.classes, classes
                )));
            }
        }
        for (ep_id, frames) in &sc.episodes {
            let namespaced = format!("{domain_idx}:{ep_id}");
            if episodes.insert(namespaced.clone(), frames.clone()).is_some() {
                return Err(DataError::Format(format!(
                    "duplicate namespaced episode id {namespaced:?} while merging box sidecars"
                )));
            }
        }
    }
    Ok(WorldBoxSidecar { classes, episodes })
}

/// A [`WorldDataset`] that combines multiple domain datasets with namespaced episode IDs (`"{domain_idx}:{ep_id}"`)
/// and optional deterministic per-domain balancing ([`DomainBalanceMode::EqualPerDomain`]).
#[derive(Clone)]
pub struct MultiWorldDataset {
    sources: Vec<Arc<dyn WorldDataset>>,
    mode: DomainBalanceMode,
    entries: Vec<VirtualEpisode>,
    boxes: Option<WorldBoxSidecar>,
}

impl MultiWorldDataset {
    /// Combines `sources` into a single [`MultiWorldDataset`] under `mode`.
    ///
    /// Validates that `sources` is non-empty, every source has at least one episode, all sources share the same
    /// [`Split`] and identical [`ActionSpace`], and all sources agree on `has_rewards` and `has_dones`.
    pub fn new(sources: Vec<Arc<dyn WorldDataset>>, mode: DomainBalanceMode) -> Result<Self> {
        if sources.is_empty() {
            return Err(DataError::Config("MultiWorldDataset requires at least one source dataset".into()));
        }
        let first = &sources[0];
        let mut max_len = 0usize;
        for (i, src) in sources.iter().enumerate() {
            if src.is_empty() {
                return Err(DataError::Config(format!("MultiWorldDataset source {i} has 0 episodes")));
            }
            if i > 0 {
                if src.split() != first.split() {
                    return Err(DataError::Config(format!(
                        "MultiWorldDataset source {i} split {:?} != source 0 split {:?}",
                        src.split(),
                        first.split()
                    )));
                }
                if src.action_space() != first.action_space() {
                    return Err(DataError::Config(format!(
                        "MultiWorldDataset source {i} action_space {:?} != source 0 {:?}",
                        src.action_space(),
                        first.action_space()
                    )));
                }
                if src.has_rewards() != first.has_rewards() {
                    return Err(DataError::Config(format!(
                        "MultiWorldDataset source {i} has_rewards={} != source 0 has_rewards={}",
                        src.has_rewards(),
                        first.has_rewards()
                    )));
                }
                if src.has_dones() != first.has_dones() {
                    return Err(DataError::Config(format!(
                        "MultiWorldDataset source {i} has_dones={} != source 0 has_dones={}",
                        src.has_dones(),
                        first.has_dones()
                    )));
                }
            }
            max_len = max_len.max(src.len());
        }

        let total = match mode {
            DomainBalanceMode::Concat => {
                let mut sum = 0usize;
                for src in &sources {
                    sum = sum.checked_add(src.len()).ok_or_else(|| {
                        DataError::Config("MultiWorldDataset episode count overflow".into())
                    })?;
                }
                sum
            }
            DomainBalanceMode::EqualPerDomain => sources.len().checked_mul(max_len).ok_or_else(|| {
                DataError::Config("MultiWorldDataset balanced episode count overflow".into())
            })?,
        };

        let mut entries = Vec::with_capacity(total);
        let mut seen_ids = HashSet::with_capacity(total);
        for (domain_idx, src) in sources.iter().enumerate() {
            let n = src.len();
            let target = match mode {
                DomainBalanceMode::Concat => n,
                DomainBalanceMode::EqualPerDomain => max_len,
            };
            for k in 0..target {
                let local_ep = k % n;
                let rep = k / n;
                let base_id = src.episode_id(local_ep);
                let id = if rep == 0 {
                    format!("{domain_idx}:{base_id}")
                } else {
                    format!("{domain_idx}#{rep}:{base_id}")
                };
                if !seen_ids.insert(id.clone()) {
                    return Err(DataError::Format(format!(
                        "MultiWorldDataset produced duplicate namespaced episode id {id:?}"
                    )));
                }
                entries.push(VirtualEpisode { domain_idx, local_ep, id });
            }
        }

        Ok(Self { sources, mode, entries, boxes: None })
    }

    /// Underlying source datasets in domain-index order.
    pub fn sources(&self) -> &[Arc<dyn WorldDataset>] {
        &self.sources
    }

    /// Number of merged source domains.
    pub fn domain_count(&self) -> usize {
        self.sources.len()
    }

    /// Configured domain balancing mode.
    pub fn balance_mode(&self) -> DomainBalanceMode {
        self.mode
    }

    /// Source domain index owning virtual episode `ep`.
    pub fn episode_domain(&self, ep: usize) -> Option<usize> {
        self.entries.get(ep).map(|e| e.domain_idx)
    }

    /// Merges one [`WorldBoxSidecar`] per source domain into a unified sidecar whose keys match this
    /// dataset's namespaced virtual episode IDs (including deterministic repeats under
    /// [`DomainBalanceMode::EqualPerDomain`]).
    ///
    /// Validates matching ordered `classes`, valid boxes, and exact per-episode frame counts.
    pub fn merge_box_sidecars(&self, sidecars: &[WorldBoxSidecar]) -> Result<WorldBoxSidecar> {
        if sidecars.len() != self.sources.len() {
            return Err(DataError::Config(format!(
                "MultiWorldDataset::merge_box_sidecars expected {} sidecars, got {}",
                self.sources.len(),
                sidecars.len()
            )));
        }
        sidecars[0].validate()?;
        let classes = sidecars[0].classes.clone();
        for (domain_idx, sc) in sidecars.iter().enumerate().skip(1) {
            sc.validate()?;
            if sc.classes != classes {
                return Err(DataError::Config(format!(
                    "domain {domain_idx} box sidecar classes {:?} != domain 0 classes {:?}",
                    sc.classes, classes
                )));
            }
        }
        let mut episodes = BTreeMap::new();
        for entry in &self.entries {
            let src = &self.sources[entry.domain_idx];
            let local_id = src.episode_id(entry.local_ep);
            let frames = sidecars[entry.domain_idx].episodes.get(local_id).ok_or_else(|| {
                DataError::Format(format!(
                    "domain {} box sidecar is missing episode {local_id:?}",
                    entry.domain_idx
                ))
            })?;
            let expected_len = src.episode_len(entry.local_ep);
            if frames.len() != expected_len {
                return Err(DataError::Format(format!(
                    "domain {} box sidecar episode {local_id:?} has {} frames, expected {expected_len}",
                    entry.domain_idx,
                    frames.len()
                )));
            }
            episodes.insert(entry.id.clone(), frames.clone());
        }
        Ok(WorldBoxSidecar { classes, episodes })
    }

    /// Attaches merged per-domain box sidecars so [`WorldDataset::load_boxes`] serves unified boxes even
    /// when backing sources are in-memory datasets without on-disk sidecar files.
    pub fn with_box_sidecars(mut self, sidecars: &[WorldBoxSidecar]) -> Result<Self> {
        let merged = self.merge_box_sidecars(sidecars)?;
        self.boxes = Some(merged);
        Ok(self)
    }

    fn entry(&self, ep: usize) -> Result<&VirtualEpisode> {
        self.entries.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.entries.len() })
    }
}

impl WorldDataset for MultiWorldDataset {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn split(&self) -> Split {
        self.sources[0].split()
    }

    fn action_space(&self) -> &ActionSpace {
        self.sources[0].action_space()
    }

    fn fps(&self) -> f32 {
        self.sources[0].fps()
    }

    fn resolution(&self) -> [u32; 2] {
        self.sources[0].resolution()
    }

    fn has_rewards(&self) -> bool {
        self.sources[0].has_rewards()
    }

    fn has_dones(&self) -> bool {
        self.sources[0].has_dones()
    }

    fn episode_len(&self, ep: usize) -> usize {
        let e = &self.entries[ep];
        self.sources[e.domain_idx].episode_len(e.local_ep)
    }

    fn episode_id(&self, ep: usize) -> &str {
        &self.entries[ep].id
    }

    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        let e = &self.entries[ep];
        self.sources[e.domain_idx].episode_resolution(e.local_ep)
    }

    fn get_frame(&self, ep: usize, frame: usize) -> Result<Image> {
        let e = self.entry(ep)?;
        self.sources[e.domain_idx].get_frame(e.local_ep, frame)
    }

    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        let e = self.entries.get(ep)?;
        self.sources[e.domain_idx].get_raw_rgb24(e.local_ep, frame)
    }

    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        let e = self.entry(ep)?;
        self.sources[e.domain_idx].get_transitions(e.local_ep)
    }

    fn get_meta_json(&self, ep: usize) -> Result<Option<String>> {
        let e = self.entry(ep)?;
        self.sources[e.domain_idx].get_meta_json(e.local_ep)
    }

    fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        if let Some(ref sc) = self.boxes {
            return Ok(Some(sc.clone()));
        }
        let mut loaded = Vec::with_capacity(self.sources.len());
        let mut any_some = false;
        let mut any_none = false;
        for src in &self.sources {
            match src.load_boxes()? {
                Some(sc) => {
                    any_some = true;
                    loaded.push(sc);
                }
                None => {
                    any_none = true;
                }
            }
        }
        if !any_some {
            return Ok(None);
        }
        if any_none {
            return Err(DataError::Config(
                "MultiWorldDataset sources disagree on box sidecar presence (some have boxes, others do not)"
                    .into(),
            ));
        }
        self.merge_box_sidecars(&loaded).map(Some)
    }
}
