//! Built-in deterministic reference baselines (`StatelessMemoryBaseline`, `ShortBufferMemoryBaseline`,
//! `PersistentSlotOracleBaseline`) and `OmniEntryLongMemoryAdapter` for `folo-bench::omni::long_memory`.

use folo_data::Image;
use folo_vision::{ByteTracker, Detection, TrackConfig, TrackedDetection, Xyxy};

use super::scene::{detect_arena_x_bounds, detect_visible_sprites, step_reflect_1d};
use super::{LongMemoryEntry, OmniBenchError, Result};
use crate::omni::OmniEntry;
use crate::world::WorldRolloutContext;

/// Stateless single-frame baseline: detects visible sprites accurately, emits empty during
/// occlusion, and assigns fresh `track_id`s on every frame (0% in-occlusion recall, 0% re-ID).
#[derive(Clone, Debug)]
pub struct StatelessMemoryBaseline {
    name: String,
    next_id: u64,
}

impl Default for StatelessMemoryBaseline {
    fn default() -> Self {
        Self::new()
    }
}

impl StatelessMemoryBaseline {
    /// Creates a stateless memory baseline named `"stateless-memory-baseline"`.
    pub fn new() -> Self {
        Self::named("stateless-memory-baseline")
    }

    /// Creates a stateless memory baseline with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into(), next_id: 1 }
    }
}

impl LongMemoryEntry for StatelessMemoryBaseline {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, _warmup_frames: &[Image]) -> Result<()> {
        self.next_id = 1;
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        Ok(detect_visible_sprites(frame).into_iter().map(|d| new_track(&mut self.next_id, d)).collect())
    }
}

#[inline]
fn center_dist2(a: &Xyxy, b: &Xyxy) -> f64 {
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let dx = (ax as f64) - (bx as f64);
    let dy = (ay as f64) - (by as f64);
    dx * dx + dy * dy
}

fn new_track(next_id: &mut u64, det: Detection) -> TrackedDetection {
    let track_id = *next_id;
    *next_id = next_id.saturating_add(1);
    TrackedDetection { track_id, age: 1, hits: 1, class_id: det.class, score: det.score, bbox: det.bbox }
}

#[derive(Clone, Debug)]
struct Slot {
    track: TrackedDetection,
    vx: f32,
    missed: u32,
}

#[derive(Clone, Debug)]
struct Slots {
    next_id: u64,
    tracks: Vec<Slot>,
}

impl Slots {
    fn new() -> Self {
        Self { next_id: 1, tracks: Vec::new() }
    }

    fn clear(&mut self) {
        self.tracks.clear();
        self.next_id = 1;
    }

    /// Both baselines match by distance in the same lane. Only the persistent
    /// oracle advances hidden objects and estimates velocity from consecutive hits.
    fn update(&mut self, dets: &[Detection], max_age: u32, max_dist: f64, arena: Option<(f32, f32)>) {
        let mut pairs = Vec::new();
        for (i, slot) in self.tracks.iter_mut().enumerate() {
            let b = &mut slot.track.bbox;
            let previous_x = b.x1;
            if let Some((left, right)) = arena {
                let w = b.width();
                if slot.vx != 0.0 {
                    (b.x1, slot.vx) = step_reflect_1d(b.x1, slot.vx, left, (right - w).max(left));
                }
                b.x2 = b.x1 + w;
            }
            for (j, det) in dets.iter().enumerate() {
                if det.class != slot.track.class_id || (b.y1 as f64 - det.bbox.y1 as f64).abs() > 1.0 {
                    continue;
                }
                let d2 = center_dist2(b, &det.bbox);
                if d2 <= max_dist * max_dist {
                    pairs.push((d2, i, j, previous_x));
                }
            }
            slot.track.age = slot.track.age.saturating_add(1);
        }
        pairs.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
        });
        let mut matched = vec![false; self.tracks.len()];
        let mut used = vec![false; dets.len()];
        for (_, i, j, previous_x) in pairs {
            if matched[i] || used[j] {
                continue;
            }
            matched[i] = true;
            used[j] = true;
            let slot = &mut self.tracks[i];
            let d = dets[j];
            if arena.is_some() && slot.missed == 0 {
                let dx = d.bbox.x1 - previous_x;
                if dx != 0.0 {
                    slot.vx = dx;
                }
            }
            slot.track.bbox = d.bbox;
            slot.track.score = d.score;
            slot.track.hits = slot.track.hits.saturating_add(1);
            slot.missed = 0;
        }
        for (slot, hit) in self.tracks.iter_mut().zip(matched) {
            if !hit {
                slot.missed = slot.missed.saturating_add(1);
            }
        }
        self.tracks.retain(|s| s.missed <= max_age);
        // Retention preserves order and IDs are allocated monotonically.
        for (&d, assigned) in dets.iter().zip(used) {
            if !assigned {
                self.tracks.push(Slot { track: new_track(&mut self.next_id, d), vx: 0.0, missed: 0 });
            }
        }
    }

    fn detections(&self) -> Vec<TrackedDetection> {
        self.tracks.iter().map(|s| s.track).collect()
    }
}

/// Short-buffer tracker baseline (default `max_age = 30` frames = 1s at 30 FPS): associates
/// shared-class sprites purely by spatial proximity, retains slots across `<= max_age` consecutive
/// occluded frames, then evicts them and assigns new IDs on reappearance (demonstrates strong 1s
/// retention collapsing to 0% at 5s/10s/30s).
#[derive(Clone, Debug)]
pub struct ShortBufferMemoryBaseline {
    name: String,
    max_age: u32,
    slots: Slots,
}

impl Default for ShortBufferMemoryBaseline {
    fn default() -> Self {
        Self::new()
    }
}

impl ShortBufferMemoryBaseline {
    /// Creates a short-buffer baseline with `max_age = 30` frames (1s at 30 FPS).
    pub fn new() -> Self {
        Self::named("short-buffer-memory-baseline", 30)
    }

    /// Creates a short-buffer baseline with a custom `max_age` in frames.
    pub fn with_max_age(max_age: u32) -> Self {
        Self::named(format!("short-buffer-{max_age}"), max_age)
    }

    /// Creates a short-buffer baseline with custom display name and `max_age` in frames.
    pub fn named(name: impl Into<String>, max_age: u32) -> Self {
        Self { name: name.into(), max_age, slots: Slots::new() }
    }

    /// Returns the maximum consecutive occluded frames retained before track eviction.
    pub const fn max_age(&self) -> u32 {
        self.max_age
    }

    fn observe(&mut self, frame: &Image) {
        let dets = detect_visible_sprites(frame);
        self.slots.update(&dets, self.max_age, frame.width as f64, None);
    }
}

impl LongMemoryEntry for ShortBufferMemoryBaseline {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()> {
        self.slots.clear();
        for f in warmup_frames {
            self.observe(f);
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        self.observe(frame);
        Ok(self.slots.detections())
    }
}

/// Persistent object-slot memory oracle baseline (retains slots across `900+` frames, default
/// `u32::MAX`): perceives shared-class sprites and visible arena bounds purely from RGB24 pixels,
/// propagates stationary or bouncing hidden slots continuously using observed velocities and arena
/// walls, and preserves 100% re-ID across 30s+ while rejecting newly appearing distractors.
#[derive(Clone, Debug)]
pub struct PersistentSlotOracleBaseline {
    name: String,
    max_age: u32,
    arena_x: Option<(f32, f32)>,
    slots: Slots,
}

impl Default for PersistentSlotOracleBaseline {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentSlotOracleBaseline {
    /// Creates a persistent-slot baseline named `"persistent-slot-oracle-baseline"`.
    pub fn new() -> Self {
        Self::named("persistent-slot-oracle-baseline", u32::MAX)
    }

    /// Creates a persistent-slot baseline with custom display name and `max_age` in frames.
    pub fn named(name: impl Into<String>, max_age: u32) -> Self {
        Self { name: name.into(), max_age, arena_x: None, slots: Slots::new() }
    }

    fn observe(&mut self, frame: &Image) {
        if self.arena_x.is_none() {
            self.arena_x = detect_arena_x_bounds(frame);
        }
        let dets = detect_visible_sprites(frame);
        let arena = self.arena_x.unwrap_or((0.0, frame.width as f32));
        // Tight prediction gate rejects newly appearing distractors.
        self.slots.update(&dets, self.max_age, 2.5, Some(arena));
    }
}

impl LongMemoryEntry for PersistentSlotOracleBaseline {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()> {
        self.slots.clear();
        self.arena_x = warmup_frames.first().and_then(detect_arena_x_bounds);
        for f in warmup_frames {
            self.observe(f);
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        self.observe(frame);
        Ok(self.slots.detections())
    }
}

/// Adapter wrapping any [`OmniEntry`] (including `FoloOmniModel` / `TemporalDetectEngine` wrappers)
/// with a [`ByteTracker`] so it can be evaluated directly by [`super::evaluate_long_memory`].
///
/// Note on [`ByteTracker`] semantics: `ByteTracker::update` returns only active tracks matched on
/// the current frame (tracks coasting without detections remain internal until re-matched on
/// reappearance). Entries that natively emit coasted hidden-object tracks should implement
/// [`LongMemoryEntry`] directly.
pub struct OmniEntryLongMemoryAdapter<E: OmniEntry> {
    entry: E,
    tracker: ByteTracker,
    temporal_ctx: Option<WorldRolloutContext>,
}

impl<E: OmniEntry> OmniEntryLongMemoryAdapter<E> {
    /// Wraps `entry` using [`OmniEntry::detect_static`] and default [`TrackConfig`].
    pub fn new(entry: E) -> Self {
        Self { entry, tracker: ByteTracker::default(), temporal_ctx: None }
    }

    /// Wraps `entry` using [`OmniEntry::detect_static`] and a validated custom [`TrackConfig`].
    pub fn with_track_config(entry: E, track_config: TrackConfig) -> Result<Self> {
        let tracker = ByteTracker::new(track_config)
            .map_err(|e| OmniBenchError::Config(format!("invalid TrackConfig: {e}")))?;
        Ok(Self { entry, tracker, temporal_ctx: None })
    }

    /// Wraps a stateful temporal [`OmniEntry`]: clears stale action histories from `base_ctx`,
    /// updates `env_config.resolution`, seeds `OmniEntry::reset` with the first warmup frame, and
    /// streams each subsequent warmup frame through `OmniEntry::step_observe(frame, None)` exactly once.
    pub fn with_temporal_context(
        entry: E,
        base_ctx: WorldRolloutContext,
        track_config: TrackConfig,
    ) -> Result<Self> {
        let tracker = ByteTracker::new(track_config)
            .map_err(|e| OmniBenchError::Config(format!("invalid TrackConfig: {e}")))?;
        Ok(Self { entry, tracker, temporal_ctx: Some(base_ctx) })
    }

    /// Shared reference to the inner [`OmniEntry`].
    pub fn inner(&self) -> &E {
        &self.entry
    }

    /// Mutable reference to the inner [`OmniEntry`].
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.entry
    }

    /// Unwraps and returns the inner [`OmniEntry`].
    pub fn into_inner(self) -> E {
        self.entry
    }

    fn detect_frame(&mut self, frame: &Image) -> Result<Vec<Detection>> {
        if self.temporal_ctx.is_some() {
            self.entry.step_observe(frame, None)
        } else {
            let (dets, _ms) = self.entry.detect_static(frame)?;
            Ok(dets)
        }
    }
}

impl<E: OmniEntry> LongMemoryEntry for OmniEntryLongMemoryAdapter<E> {
    fn name(&self) -> &str {
        self.entry.name()
    }

    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()> {
        self.tracker.reset();
        if let Some(base) = &self.temporal_ctx {
            let mut ctx = base.clone();
            ctx.context_actions.clear();
            ctx.prefix_actions.clear();
            if let Some(first) = warmup_frames.first() {
                ctx.env_config.resolution = [first.width, first.height];
                ctx.context_frames = vec![first.clone()];
            } else {
                ctx.context_frames.clear();
            }
            self.entry.reset(&ctx)?;
            if let Some(first) = warmup_frames.first() {
                // Prime tracker on frame 0 without re-feeding frame 0 into temporal state.
                let (dets, _ms) = self.entry.detect_static(first)?;
                let _ = self.tracker.update(&dets);
                for frame in &warmup_frames[1..] {
                    let dets = self.entry.step_observe(frame, None)?;
                    let _ = self.tracker.update(&dets);
                }
            }
        } else {
            for frame in warmup_frames {
                let (dets, _ms) = self.entry.detect_static(frame)?;
                let _ = self.tracker.update(&dets);
            }
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        let dets = self.detect_frame(frame)?;
        Ok(self.tracker.update(&dets))
    }
}
