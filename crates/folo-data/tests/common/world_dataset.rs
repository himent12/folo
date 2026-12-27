//! In-memory world dataset with frame read counts and an optional box sidecar override.
#![allow(dead_code)]

use folo_data::world::{
    ActionSpace, EpisodeTransitions, InMemoryWorldDataset, WorldBoxSidecar, WorldDataset,
};
use folo_data::{Image, Split};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Delegate to the in-memory dataset while recording frame reads.
pub struct TestWorld {
    inner: Arc<InMemoryWorldDataset>,
    sidecar: Option<WorldBoxSidecar>,
    /// Number of frame reads across all epochs and workers.
    pub get_frame_calls: AtomicUsize,
}

impl TestWorld {
    /// Optionally supply a sidecar to exercise loader validation.
    pub fn new(inner: Arc<InMemoryWorldDataset>, sidecar: Option<WorldBoxSidecar>) -> Arc<Self> {
        Arc::new(Self { inner, sidecar, get_frame_calls: AtomicUsize::new(0) })
    }
}

impl WorldDataset for TestWorld {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &ActionSpace {
        self.inner.action_space()
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.inner.episode_id(ep)
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame_idx: usize) -> folo_data::Result<Image> {
        self.get_frame_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_frame(ep, frame_idx)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
        match &self.sidecar {
            Some(sidecar) => Ok(Some(sidecar.clone())),
            None => self.inner.load_boxes(),
        }
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
}
