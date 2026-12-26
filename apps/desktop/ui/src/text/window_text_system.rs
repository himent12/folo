// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system.rs (WindowTextSystem),
// crates/gpui/src/text_system/line_layout.rs (LineLayoutCache)
//! `WindowTextSystem` and its per-window frame cache: layouts used in the previous frame are kept and
//! reused, and `finish_frame` drops anything unused so steady frames shape nothing.

use super::fx_hash::FxHashMap;
use crate::{
    DecorationRun, FontId, FontRun, LineLayout, Pixels, ShapedLine, SharedString, TextRun, TextSystem,
    WrappedLine, WrappedLineLayout, px,
};
use anyhow::Result;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::cmp;
use std::ops::{Deref, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// A position in the current frame's list of used layouts (for reusing a cached element's layouts).
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct LineLayoutIndex {
    lines_index: usize,
    wrapped_lines_index: usize,
}

const EVICTED_FRAME: u64 = u64::MAX;
const UNSET_FRAME: u64 = u64::MAX - 1;

#[inline]
fn mark_key_used(key: &CacheKey, frame: u64, used: &AtomicUsize) -> bool {
    let mut prev = key.last_used_frame.load(Ordering::Relaxed);
    loop {
        if prev == frame || prev == EVICTED_FRAME {
            return false;
        }
        match key.last_used_frame.compare_exchange_weak(prev, frame, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                used.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            Err(actual) => prev = actual,
        }
    }
}

/// Lock-free keep-alive handle for a cached wrapped line layout in [`WindowTextSystem`].
#[derive(Clone)]
pub(crate) struct TextCacheKey(Arc<CacheKey>);

struct CacheEntry<T> {
    key: Arc<CacheKey>,
    layout: Arc<T>,
}

#[derive(Default)]
struct FrameCache<T> {
    entries: FxHashMap<Arc<CacheKey>, CacheEntry<T>>,
    previous_used: Vec<Arc<CacheKey>>,
    current_used: Vec<Arc<CacheKey>>,
}

impl<T> FrameCache<T> {
    fn get_or_touch(
        &mut self,
        key: &dyn AsCacheKeyRef,
        frame: u64,
        used: &AtomicUsize,
    ) -> Option<(Arc<CacheKey>, Arc<T>)> {
        let entry = self.entries.get(key)?;
        if mark_key_used(&entry.key, frame, used) {
            self.current_used.push(entry.key.clone());
        }
        Some((entry.key.clone(), entry.layout.clone()))
    }

    fn insert_or_get(
        &mut self,
        key: Arc<CacheKey>,
        layout: Arc<T>,
        frame: u64,
        used: &AtomicUsize,
    ) -> (Arc<CacheKey>, Arc<T>) {
        if let Some(existing) = self.get_or_touch(key.as_ref() as &dyn AsCacheKeyRef, frame, used) {
            return existing;
        }
        key.last_used_frame.store(frame, Ordering::Relaxed);
        used.fetch_add(1, Ordering::Relaxed);
        self.entries.insert(key.clone(), CacheEntry { key: key.clone(), layout: layout.clone() });
        self.current_used.push(key.clone());
        (key, layout)
    }

    fn reuse(&mut self, range: Range<usize>, frame: u64, used: &AtomicUsize) {
        for key in &self.previous_used[range] {
            if let Some(entry) = self.entries.get(key) {
                mark_key_used(&entry.key, frame, used);
            }
            self.current_used.push(key.clone());
        }
    }

    fn truncate(&mut self, index: usize, frame: u64, used: &AtomicUsize) {
        if index >= self.current_used.len() {
            return;
        }
        for key in self.current_used.drain(index..) {
            if key
                .last_used_frame
                .compare_exchange(frame, UNSET_FRAME, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                used.fetch_sub(1, Ordering::Relaxed);
            }
        }
        for key in &self.current_used {
            if let Some(entry) = self.entries.get(key) {
                mark_key_used(&entry.key, frame, used);
            }
        }
    }

    fn finish_frame(&mut self, frame: u64, used: &AtomicUsize) {
        let used_this_frame = used.swap(0, Ordering::Relaxed);
        debug_assert_eq!(
            used_this_frame,
            self.entries.keys().filter(|k| k.last_used_frame.load(Ordering::Relaxed) == frame).count()
        );
        if used_this_frame < self.entries.len() {
            self.entries.retain(|k, _| {
                let keep = k.last_used_frame.load(Ordering::Relaxed) == frame;
                if !keep {
                    k.last_used_frame.store(EVICTED_FRAME, Ordering::Relaxed);
                }
                keep
            });
        }
        std::mem::swap(&mut self.previous_used, &mut self.current_used);
        self.current_used.clear();
    }
}

#[derive(Default)]
struct CacheState {
    lines: FrameCache<LineLayout>,
    wrapped_lines: FrameCache<WrappedLineLayout>,
}

#[derive(Debug)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
    font_generation: u64,
    last_used_frame: AtomicU64,
}

impl Eq for CacheKey {}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
    font_generation: u64,
}

impl_borrowed_key!(
    trait AsCacheKeyRef,
    as_cache_key_ref,
    CacheKey,
    CacheKeyRef<'_>,
    borrow Arc<CacheKey> => |this| this.as_ref() as &dyn AsCacheKeyRef
);

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            text: &self.text,
            font_size: self.font_size,
            runs: self.runs.as_slice(),
            wrap_width: self.wrap_width,
            max_lines: self.max_lines,
            force_width: self.force_width,
            font_generation: self.font_generation,
        }
    }
}

fn push_decoration(runs: &mut SmallVec<[DecorationRun; 2]>, len: u32, run: &TextRun) -> bool {
    if let Some(last) = runs.last_mut()
        && last.color == run.color
        && last.underline == run.underline
        && last.strikethrough == run.strikethrough
        && last.background_color == run.background_color
    {
        last.len += len;
        false
    } else {
        runs.push(DecorationRun {
            len,
            color: run.color,
            background_color: run.background_color,
            underline: run.underline,
            strikethrough: run.strikethrough,
        });
        true
    }
}

fn push_font_run(font_runs: &mut SmallVec<[FontRun; 4]>, len: usize, font_id: FontId, dec_changed: bool) {
    if let Some(fr) = font_runs.last_mut()
        && fr.font_id == font_id
        && !dec_changed
    {
        fr.len += len;
    } else {
        font_runs.push(FontRun { len, font_id });
    }
}

/// A window's text system: shapes lines through the per-window layout cache (derefs to `TextSystem`).
pub struct WindowTextSystem {
    cache: Mutex<CacheState>,
    frame: AtomicU64,
    lines_used: AtomicUsize,
    wrapped_used: AtomicUsize,
    shaped_lines: AtomicUsize,
    text_system: Arc<TextSystem>,
}

impl Deref for WindowTextSystem {
    type Target = Arc<TextSystem>;
    fn deref(&self) -> &Self::Target {
        &self.text_system
    }
}

impl WindowTextSystem {
    /// A window text system over the app's text system, with an empty layout cache.
    pub fn new(text_system: Arc<TextSystem>) -> Self {
        Self {
            cache: Mutex::default(),
            frame: AtomicU64::new(0),
            lines_used: AtomicUsize::new(0),
            wrapped_used: AtomicUsize::new(0),
            shaped_lines: AtomicUsize::new(0),
            text_system,
        }
    }

    /// Marks wrapped-line cache keys as used in the current frame without locking the cache.
    #[inline]
    pub(crate) fn touch_wrapped_keys(&self, keys: &[TextCacheKey]) {
        let frame = self.frame.load(Ordering::Relaxed);
        for key in keys {
            mark_key_used(&key.0, frame, &self.wrapped_used);
        }
    }

    /// The position in the current frame's used layouts (the window marks a cached element's range).
    pub fn layout_index(&self) -> LineLayoutIndex {
        let s = self.cache.lock();
        LineLayoutIndex {
            lines_index: s.lines.current_used.len(),
            wrapped_lines_index: s.wrapped_lines.current_used.len(),
        }
    }

    /// Carries the previous frame's layouts in `index` over to this frame (a reused element).
    pub fn reuse_layouts(&self, index: Range<LineLayoutIndex>) {
        let mut s = self.cache.lock();
        let frame = self.frame.load(Ordering::Relaxed);
        s.lines.reuse(index.start.lines_index..index.end.lines_index, frame, &self.lines_used);
        s.wrapped_lines.reuse(
            index.start.wrapped_lines_index..index.end.wrapped_lines_index,
            frame,
            &self.wrapped_used,
        );
    }

    /// Forgets the layouts this frame used after `index`.
    pub fn truncate_layouts(&self, index: LineLayoutIndex) {
        let mut s = self.cache.lock();
        let frame = self.frame.load(Ordering::Relaxed);
        s.lines.truncate(index.lines_index, frame, &self.lines_used);
        s.wrapped_lines.truncate(index.wrapped_lines_index, frame, &self.wrapped_used);
    }

    /// How many lines this window has asked the platform to shape (cache misses).
    pub fn shaped_line_count(&self) -> usize {
        self.shaped_lines.load(Ordering::Relaxed)
    }

    /// Ends the frame: layouts used this frame become the "previous frame" the next one reuses.
    pub fn finish_frame(&self) {
        let mut s = self.cache.lock();
        let frame = self.frame.load(Ordering::Relaxed);
        s.lines.finish_frame(frame, &self.lines_used);
        s.wrapped_lines.finish_frame(frame, &self.wrapped_used);
        let next = if frame == UNSET_FRAME - 1 { 0 } else { frame + 1 };
        self.frame.store(next, Ordering::Relaxed);
    }

    fn cached<T>(
        &self,
        key_ref: CacheKeyRef<'_>,
        into_shared: impl FnOnce() -> SharedString,
        used: &AtomicUsize,
        pick: impl Fn(&mut CacheState) -> &mut FrameCache<T>,
        build: impl FnOnce(&SharedString) -> T,
    ) -> (Arc<CacheKey>, Arc<T>) {
        {
            let mut s = self.cache.lock();
            let frame = self.frame.load(Ordering::Relaxed);
            if let Some(hit) = pick(&mut s).get_or_touch(&key_ref as &dyn AsCacheKeyRef, frame, used) {
                return hit;
            }
        }
        let text = into_shared();
        let layout = Arc::new(build(&text));
        let key = Arc::new(CacheKey {
            text,
            font_size: key_ref.font_size,
            runs: SmallVec::from(key_ref.runs),
            wrap_width: key_ref.wrap_width,
            max_lines: key_ref.max_lines,
            force_width: key_ref.force_width,
            font_generation: key_ref.font_generation,
            last_used_frame: AtomicU64::new(EVICTED_FRAME),
        });
        let mut s = self.cache.lock();
        let frame = self.frame.load(Ordering::Relaxed);
        pick(&mut s).insert_or_get(key, layout, frame, used)
    }

    fn layout_line_cached(
        &self,
        text: &str,
        into_shared: impl FnOnce() -> SharedString,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
        font_generation: u64,
    ) -> Arc<LineLayout> {
        let key = CacheKeyRef {
            text,
            font_size,
            runs,
            wrap_width: None,
            max_lines: None,
            force_width,
            font_generation,
        };
        self.cached(
            key,
            into_shared,
            &self.lines_used,
            |s| &mut s.lines,
            |text| {
                self.shaped_lines.fetch_add(1, Ordering::Relaxed);
                let mut layout = self.text_system.platform_text_system.layout_line(text, font_size, runs);
                if let Some(fw) = force_width {
                    let mut pos = 0;
                    for run in &mut layout.runs {
                        for glyph in &mut run.glyphs {
                            if (glyph.position.x - pos * fw).abs() > px(1.) {
                                glyph.position.x = pos * fw;
                            }
                            pos += 1;
                        }
                    }
                }
                layout
            },
        )
        .1
    }

    /// Shapes one line (no newlines) at `font_size`, styled by `runs`, ready to paint.
    pub fn shape_line(
        &self,
        text: SharedString,
        font_size: Pixels,
        runs: &[TextRun],
        force_width: Option<Pixels>,
    ) -> ShapedLine {
        debug_assert!(text.find('\n').is_none(), "text argument should not contain newlines");
        let mut decoration_runs = SmallVec::new();
        for run in runs {
            push_decoration(&mut decoration_runs, run.len as u32, run);
        }
        let layout = self.layout_line_with(&text, || text.clone(), font_size, runs, force_width);
        ShapedLine { layout, text, decoration_runs }
    }

    fn shape_lines(
        &self,
        text: SharedString,
        font_size: Pixels,
        wrap_width: Option<Pixels>,
        line_clamp: Option<usize>,
        mut cache_keys: Option<&mut SmallVec<[TextCacheKey; 1]>>,
        mut build_runs: impl FnMut(&str, &mut SmallVec<[FontRun; 4]>) -> SmallVec<[DecorationRun; 2]>,
    ) -> SmallVec<[WrappedLine; 1]> {
        let font_generation = self.text_system.font_generation();
        let mut font_runs = SmallVec::<[FontRun; 4]>::new();
        let mut lines = SmallVec::new();
        let mut wrapped_lines = 0;

        let mut process = |line_text: SharedString| {
            if line_clamp.is_some_and(|max| wrapped_lines >= max) {
                return;
            }
            font_runs.clear();
            let decoration_runs = build_runs(&line_text, &mut font_runs);
            let max_lines = wrap_width.and(line_clamp.map(|max| max.saturating_sub(wrapped_lines)));
            let key = CacheKeyRef {
                text: &line_text,
                font_size,
                runs: &font_runs,
                wrap_width,
                max_lines,
                force_width: None,
                font_generation,
            };
            let (entry_key, layout) = self.cached(
                key,
                || line_text.clone(),
                &self.wrapped_used,
                |s| &mut s.wrapped_lines,
                |t| {
                    let unwrapped = self.layout_line_cached(
                        t,
                        || t.clone(),
                        font_size,
                        &font_runs,
                        None,
                        font_generation,
                    );
                    let wrap_boundaries = wrap_width
                        .map(|w| unwrapped.compute_wrap_boundaries(t.as_ref(), w, max_lines))
                        .unwrap_or_default();
                    WrappedLineLayout { unwrapped_layout: unwrapped, wrap_boundaries, wrap_width }
                },
            );
            if let Some(keys) = cache_keys.as_deref_mut() {
                keys.push(TextCacheKey(entry_key));
            }
            wrapped_lines += layout.wrap_boundaries.len() + 1;
            lines.push(WrappedLine { layout, decoration_runs, text: line_text });
        };

        if text.contains('\n') {
            for line in text.split('\n') {
                process(line.to_string().into());
            }
        } else {
            process(text);
        }
        lines
    }

    /// Shapes text with newlines into one `WrappedLine` per line, wrapped at `wrap_width` and limited to `line_clamp`.
    pub fn shape_text(
        &self,
        text: SharedString,
        font_size: Pixels,
        runs: &[TextRun],
        wrap_width: Option<Pixels>,
        line_clamp: Option<usize>,
    ) -> Result<SmallVec<[WrappedLine; 1]>> {
        self.shape_text_collecting_keys(text, font_size, runs, wrap_width, line_clamp, None)
    }

    pub(crate) fn shape_text_collecting_keys(
        &self,
        text: SharedString,
        font_size: Pixels,
        runs: &[TextRun],
        wrap_width: Option<Pixels>,
        line_clamp: Option<usize>,
        cache_keys: Option<&mut SmallVec<[TextCacheKey; 1]>>,
    ) -> Result<SmallVec<[WrappedLine; 1]>> {
        let (mut run_ix, mut remaining) = (0, 0);
        let consume = |ix: &mut usize, rem: &mut usize, amount: usize| {
            *rem -= amount;
            if *rem == 0 {
                *ix += usize::from(amount > 0);
                while runs.get(*ix).is_some_and(|r| r.len == 0) {
                    *ix += 1;
                }
                *rem = runs.get(*ix).map_or(0, |r| r.len);
            }
        };
        consume(&mut run_ix, &mut remaining, 0);
        let mut last_resolved: Option<(usize, FontId)> = None;

        Ok(self.shape_lines(text, font_size, wrap_width, line_clamp, cache_keys, |line_text, font_runs| {
            let mut decoration_runs = SmallVec::new();
            let mut left = line_text.len();
            while left > 0 && remaining > 0 {
                let run = &runs[run_ix];
                let take = cmp::min(left, remaining);
                let dec_changed = push_decoration(&mut decoration_runs, take as u32, run);
                let font_id = match last_resolved {
                    Some((idx, id)) if idx == run_ix => id,
                    _ => last_resolved.insert((run_ix, self.resolve_font(&run.font))).1,
                };
                push_font_run(font_runs, take, font_id, dec_changed);
                consume(&mut run_ix, &mut remaining, take);
                left -= take;
            }
            if remaining > 0 {
                consume(&mut run_ix, &mut remaining, 1);
            }
            decoration_runs
        }))
    }

    /// Single-style fast path for plain text elements (test convenience wrapper).
    #[cfg(test)]
    pub(crate) fn shape_text_with_style(
        &self,
        text: SharedString,
        font_size: Pixels,
        style: &crate::TextStyle,
        wrap_width: Option<Pixels>,
        line_clamp: Option<usize>,
    ) -> Result<SmallVec<[WrappedLine; 1]>> {
        self.shape_text_with_style_collecting_keys(text, font_size, style, wrap_width, line_clamp, None)
    }

    /// Single-style fast path for plain text elements, collecting cache keys for zero-replay reuse.
    pub(crate) fn shape_text_with_style_collecting_keys(
        &self,
        text: SharedString,
        font_size: Pixels,
        style: &crate::TextStyle,
        wrap_width: Option<Pixels>,
        line_clamp: Option<usize>,
        cache_keys: Option<&mut SmallVec<[TextCacheKey; 1]>>,
    ) -> Result<SmallVec<[WrappedLine; 1]>> {
        let mut font_id = None;
        Ok(self.shape_lines(text, font_size, wrap_width, line_clamp, cache_keys, |line_text, font_runs| {
            let mut decoration_runs = SmallVec::new();
            if !line_text.is_empty() {
                let id = *font_id.get_or_insert_with(|| self.resolve_font_key(style.font_key_ref()));
                decoration_runs.push(DecorationRun {
                    len: line_text.len() as u32,
                    color: style.color,
                    background_color: style.background_color,
                    underline: style.underline,
                    strikethrough: style.strikethrough,
                });
                font_runs.push(FontRun { len: line_text.len(), font_id: id });
            }
            decoration_runs
        }))
    }

    /// Lays out one line at `font_size`, styled by `runs` (prefer `shape_line`, which can be painted).
    pub fn layout_line(
        &self,
        text: &str,
        font_size: Pixels,
        runs: &[TextRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout> {
        self.layout_line_with(text, || SharedString::new(text), font_size, runs, force_width)
    }

    fn layout_line_with(
        &self,
        text: &str,
        into_shared: impl FnOnce() -> SharedString,
        font_size: Pixels,
        runs: &[TextRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout> {
        let mut last_run = None::<&TextRun>;
        let mut last_font = None;
        let mut font_runs = SmallVec::<[FontRun; 4]>::new();
        for run in runs {
            let dec_changed = !last_run.is_some_and(|p| {
                p.color == run.color && p.underline == run.underline && p.strikethrough == run.strikethrough
            });
            if dec_changed {
                last_run = Some(run);
            }
            let font_id = match last_font {
                Some(id) if !dec_changed => id,
                _ => *last_font.insert(self.resolve_font(&run.font)),
            };
            push_font_run(&mut font_runs, run.len, font_id, dec_changed);
        }
        self.layout_line_cached(
            text,
            into_shared,
            font_size,
            &font_runs,
            force_width,
            self.text_system.font_generation(),
        )
    }
}
