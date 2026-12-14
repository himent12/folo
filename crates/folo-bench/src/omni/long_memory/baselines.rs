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
        let dets = detect_visible_sprites(frame);
        let mut out = Vec::with_capacity(dets.len());
        for d in dets {
            let track_id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            out.push(TrackedDetection {
                track_id,
                age: 1,
                hits: 1,
                class_id: d.class,
                score: d.score,
                bbox: d.bbox,
            });
        }
        Ok(out)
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

/// Deterministic 1-to-1 greedy spatial association matching detections to slots by smallest
/// predicted center distance (same class, same horizontal lane or within `max_dist`).
fn match_slots_spatially(
    slot_boxes: &[Xyxy],
    slot_classes: &[u32],
    dets: &[Detection],
    max_dist: f64,
    require_same_y: bool,
) -> Vec<Option<usize>> {
    let max_d2 = max_dist * max_dist;
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (s_idx, (&sb, &sc)) in slot_boxes.iter().zip(slot_classes.iter()).enumerate() {
        for (d_idx, d) in dets.iter().enumerate() {
            if d.class != sc {
                continue;
            }
            if require_same_y && ((sb.y1 as f64) - (d.bbox.y1 as f64)).abs() > 1.0 {
                continue;
            }
            let d2 = center_dist2(&sb, &d.bbox);
            if d2 <= max_d2 {
                pairs.push((d2, s_idx, d_idx));
            }
        }
    }
    pairs
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut matched_slot = vec![None; slot_boxes.len()];
    let mut used_det = vec![false; dets.len()];
    for (_, s_idx, d_idx) in pairs {
        if matched_slot[s_idx].is_none() && !used_det[d_idx] {
            matched_slot[s_idx] = Some(d_idx);
            used_det[d_idx] = true;
        }
    }
    matched_slot
}

#[derive(Clone, Debug)]
struct ShortMemorySlot {
    track_id: u64,
    class_id: u32,
    bbox: Xyxy,
    score: f32,
    age: u32,
    hits: u32,
    missed_frames: u32,
}

/// Short-buffer tracker baseline (default `max_age = 30` frames = 1s at 30 FPS): associates
/// shared-class sprites purely by spatial proximity, retains slots across `<= max_age` consecutive
/// occluded frames, then evicts them and assigns new IDs on reappearance (demonstrates strong 1s
/// retention collapsing to 0% at 5s/10s/30s).
#[derive(Clone, Debug)]
pub struct ShortBufferMemoryBaseline {
    name: String,
    max_age: u32,
    next_id: u64,
    slots: Vec<ShortMemorySlot>,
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
        Self { name: name.into(), max_age, next_id: 1, slots: Vec::new() }
    }

    /// Returns the maximum consecutive occluded frames retained before track eviction.
    pub const fn max_age(&self) -> u32 {
        self.max_age
    }

    fn observe(&mut self, frame: &Image) -> Vec<TrackedDetection> {
        let dets = detect_visible_sprites(frame);
        let slot_boxes: Vec<Xyxy> = self.slots.iter().map(|s| s.bbox).collect();
        let slot_classes: Vec<u32> = self.slots.iter().map(|s| s.class_id).collect();
        // Match within the same horizontal lane (tolerating horizontal motion during brief occlusions).
        let matches = match_slots_spatially(&slot_boxes, &slot_classes, &dets, frame.width as f64, true);
        let mut matched_det = vec![false; dets.len()];

        for (s_idx, slot) in self.slots.iter_mut().enumerate() {
            slot.age = slot.age.saturating_add(1);
            if let Some(d_idx) = matches[s_idx] {
                matched_det[d_idx] = true;
                let d = &dets[d_idx];
                slot.bbox = d.bbox;
                slot.score = d.score;
                slot.hits = slot.hits.saturating_add(1);
                slot.missed_frames = 0;
            } else {
                slot.missed_frames = slot.missed_frames.saturating_add(1);
            }
        }
        self.slots.retain(|s| s.missed_frames <= self.max_age);

        for (idx, d) in dets.iter().enumerate() {
            if !matched_det[idx] {
                let track_id = self.next_id;
                self.next_id = self.next_id.saturating_add(1);
                self.slots.push(ShortMemorySlot {
                    track_id,
                    class_id: d.class,
                    bbox: d.bbox,
                    score: d.score,
                    age: 1,
                    hits: 1,
                    missed_frames: 0,
                });
            }
        }

        self.slots.sort_unstable_by_key(|s| s.track_id);
        self.slots
            .iter()
            .map(|s| TrackedDetection {
                track_id: s.track_id,
                age: s.age,
                hits: s.hits,
                class_id: s.class_id,
                score: s.score,
                bbox: s.bbox,
            })
            .collect()
    }
}

impl LongMemoryEntry for ShortBufferMemoryBaseline {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()> {
        self.slots.clear();
        self.next_id = 1;
        for f in warmup_frames {
            let _ = self.observe(f);
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        Ok(self.observe(frame))
    }
}

#[derive(Clone, Debug)]
struct PersistentSlot {
    track_id: u64,
    class_id: u32,
    bbox: Xyxy,
    prev_visible_bbox: Option<Xyxy>,
    vx: f32,
    score: f32,
    age: u32,
    hits: u32,
    missed_frames: u32,
}

/// Persistent object-slot memory oracle baseline (retains slots across `900+` frames, default
/// `u32::MAX`): perceives shared-class sprites and visible arena bounds purely from RGB24 pixels,
/// propagates stationary or bouncing hidden slots continuously using observed velocities and arena
/// walls, and preserves 100% re-ID across 30s+ while rejecting newly appearing distractors.
#[derive(Clone, Debug)]
pub struct PersistentSlotOracleBaseline {
    name: String,
    max_age: u32,
    next_id: u64,
    arena_x: Option<(f32, f32)>,
    slots: Vec<PersistentSlot>,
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
        Self { name: name.into(), max_age, next_id: 1, arena_x: None, slots: Vec::new() }
    }

    fn observe(&mut self, frame: &Image) -> Vec<TrackedDetection> {
        if self.arena_x.is_none() {
            self.arena_x = detect_arena_x_bounds(frame);
        }
        let dets = detect_visible_sprites(frame);
        let (a0, a1) = self.arena_x.unwrap_or((0.0, frame.width as f32));

        // Predict every existing slot forward by one continuous step BEFORE matching detections.
        let mut pred_boxes = Vec::with_capacity(self.slots.len());
        let mut pred_vxs = Vec::with_capacity(self.slots.len());
        let mut slot_classes = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let w = slot.bbox.width();
            let x_min = a0;
            let x_max = (a1 - w).max(x_min);
            let (nx, nvx) = if slot.vx != 0.0 {
                step_reflect_1d(slot.bbox.x1, slot.vx, x_min, x_max)
            } else {
                (slot.bbox.x1, 0.0)
            };
            pred_boxes.push(Xyxy::new(nx, slot.bbox.y1, nx + w, slot.bbox.y2));
            pred_vxs.push(nvx);
            slot_classes.push(slot.class_id);
        }

        // Tight spatial association against predicted positions (max 2.5px center error): rejects
        // newly-appearing distractors and matches returning objects by exact spatiotemporal state.
        let matches = match_slots_spatially(&pred_boxes, &slot_classes, &dets, 2.5, true);
        let mut matched_det = vec![false; dets.len()];

        for (s_idx, slot) in self.slots.iter_mut().enumerate() {
            slot.age = slot.age.saturating_add(1);
            if let Some(d_idx) = matches[s_idx] {
                matched_det[d_idx] = true;
                let d = &dets[d_idx];
                if slot.missed_frames == 0
                    && let Some(prev) = slot.prev_visible_bbox
                {
                    let dx = d.bbox.x1 - prev.x1;
                    if dx != 0.0 {
                        slot.vx = dx;
                    } else if slot.vx != 0.0 {
                        // A zero step on a moving sprite can only occur right at a wall reflection.
                        slot.vx = pred_vxs[s_idx];
                    }
                } else {
                    slot.vx = pred_vxs[s_idx];
                }
                slot.bbox = d.bbox;
                slot.prev_visible_bbox = Some(d.bbox);
                slot.score = d.score;
                slot.hits = slot.hits.saturating_add(1);
                slot.missed_frames = 0;
            } else {
                slot.missed_frames = slot.missed_frames.saturating_add(1);
                if slot.missed_frames <= self.max_age {
                    slot.bbox = pred_boxes[s_idx];
                    slot.vx = pred_vxs[s_idx];
                }
            }
        }
        self.slots.retain(|s| s.missed_frames <= self.max_age);

        for (idx, d) in dets.iter().enumerate() {
            if !matched_det[idx] {
                let track_id = self.next_id;
                self.next_id = self.next_id.saturating_add(1);
                self.slots.push(PersistentSlot {
                    track_id,
                    class_id: d.class,
                    bbox: d.bbox,
                    prev_visible_bbox: Some(d.bbox),
                    vx: 0.0,
                    score: d.score,
                    age: 1,
                    hits: 1,
                    missed_frames: 0,
                });
            }
        }

        self.slots.sort_unstable_by_key(|s| s.track_id);
        self.slots
            .iter()
            .map(|s| TrackedDetection {
                track_id: s.track_id,
                age: s.age,
                hits: s.hits,
                class_id: s.class_id,
                score: s.score,
                bbox: s.bbox,
            })
            .collect()
    }
}

impl LongMemoryEntry for PersistentSlotOracleBaseline {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()> {
        self.slots.clear();
        self.next_id = 1;
        self.arena_x = warmup_frames.first().and_then(detect_arena_x_bounds);
        for f in warmup_frames {
            let _ = self.observe(f);
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        Ok(self.observe(frame))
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
