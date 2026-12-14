//! Built-in deterministic reference baselines (`StatelessMemoryBaseline`, `ShortBufferMemoryBaseline`,
//! `PersistentSlotOracleBaseline`) and `OmniEntryLongMemoryAdapter` for `folo-bench::omni::long_memory`.

use folo_data::Image;
use folo_vision::{ByteTracker, Detection, TrackConfig, TrackedDetection, Xyxy};

use super::scene::{curtain_x_bounds, detect_curtain_x_bounds, detect_visible_sprites, step_reflect_1d};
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
            self.next_id += 1;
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

/// Short-buffer tracker baseline (default `max_age = 30` frames = 1s at 30 FPS): remembers tracks
/// across `<= max_age` consecutive occluded frames, then evicts them and assigns new IDs on
/// reappearance (demonstrates strong 1s retention collapsing to 0% at 5s/10s/30s).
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
        let mut matched_det = vec![false; dets.len()];

        for slot in &mut self.slots {
            slot.age += 1;
            if let Some((idx, d)) =
                dets.iter().enumerate().find(|(i, d)| !matched_det[*i] && d.class == slot.class_id)
            {
                matched_det[idx] = true;
                slot.bbox = d.bbox;
                slot.score = d.score;
                slot.hits += 1;
                slot.missed_frames = 0;
            } else {
                slot.missed_frames += 1;
            }
        }
        self.slots.retain(|s| s.missed_frames <= self.max_age);

        for (idx, d) in dets.iter().enumerate() {
            if !matched_det[idx] {
                let track_id = self.next_id;
                self.next_id += 1;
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
    in_curtain: bool,
}

/// Persistent object-slot memory oracle baseline (retains slots across `900+` frames, default
/// `u32::MAX`): perceives sprites and static curtain geometry purely from RGB24 pixels, propagates
/// stationary or bouncing hidden slots behind the occluder, and preserves 100% re-ID across 30s+.
#[derive(Clone, Debug)]
pub struct PersistentSlotOracleBaseline {
    name: String,
    max_age: u32,
    next_id: u64,
    curtain_x: Option<(f32, f32)>,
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
        Self { name: name.into(), max_age, next_id: 1, curtain_x: None, slots: Vec::new() }
    }

    fn observe(&mut self, frame: &Image) -> Vec<TrackedDetection> {
        if self.curtain_x.is_none() {
            self.curtain_x = detect_curtain_x_bounds(frame);
        }
        let dets = detect_visible_sprites(frame);
        let mut matched_det = vec![false; dets.len()];
        let (fallback_c0, fallback_c1) = curtain_x_bounds(frame.width as usize);
        let (c0, c1) = self.curtain_x.unwrap_or((fallback_c0 as f32, fallback_c1 as f32));

        for slot in &mut self.slots {
            slot.age += 1;
            if let Some((idx, d)) =
                dets.iter().enumerate().find(|(i, d)| !matched_det[*i] && d.class == slot.class_id)
            {
                matched_det[idx] = true;
                if slot.missed_frames == 0
                    && let Some(prev) = slot.prev_visible_bbox
                {
                    slot.vx = d.bbox.x1 - prev.x1;
                }
                slot.bbox = d.bbox;
                slot.prev_visible_bbox = Some(d.bbox);
                slot.score = d.score;
                slot.hits += 1;
                slot.missed_frames = 0;
                slot.in_curtain = false;
            } else {
                slot.missed_frames += 1;
                if slot.missed_frames <= self.max_age && slot.vx != 0.0 {
                    let w = slot.bbox.width();
                    let x_min = c0;
                    let x_max = (c1 - w).max(x_min);
                    let next_x = if !slot.in_curtain {
                        slot.in_curtain = true;
                        if slot.vx > 0.0 { x_min } else { x_max }
                    } else {
                        let (nx, nvx) = step_reflect_1d(slot.bbox.x1, slot.vx, x_min, x_max);
                        slot.vx = nvx;
                        nx
                    };
                    slot.bbox = Xyxy::new(next_x, slot.bbox.y1, next_x + w, slot.bbox.y2);
                }
            }
        }
        self.slots.retain(|s| s.missed_frames <= self.max_age);

        for (idx, d) in dets.iter().enumerate() {
            if !matched_det[idx] {
                let track_id = self.next_id;
                self.next_id += 1;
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
                    in_curtain: false,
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
        self.curtain_x = warmup_frames.first().and_then(detect_curtain_x_bounds);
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

    /// Wraps a stateful temporal [`OmniEntry`], calling [`OmniEntry::reset`] with `base_ctx`
    /// updated with each episode's warmup frames and routing frames through [`OmniEntry::step_observe`].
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
            ctx.context_frames = warmup_frames.to_vec();
            self.entry.reset(&ctx)?;
        }
        for frame in warmup_frames {
            let dets = self.detect_frame(frame)?;
            let _ = self.tracker.update(&dets);
        }
        Ok(())
    }

    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>> {
        let dets = self.detect_frame(frame)?;
        Ok(self.tracker.update(&dets))
    }
}
