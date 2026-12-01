// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system/line_layout.rs,
// crates/gpui/src/text_system/line.rs, crates/gpui/src/style.rs (TextAlign)
//! `LineLayout` queries and wrap boundaries, `WrappedLineLayout`, `ShapedLine`, `WrappedLine`,
//! `DecorationRun`, and `TextAlign`.

use crate::{
    Bounds, FontId, GlyphPainter, Hsla, LineLayout, LineWrapper, Pixels, Point, ShapedGlyph, ShapedRun,
    SharedString, Size, StrikethroughStyle, TextSystem, UnderlineStyle, paint_line, paint_line_background,
    point, px,
};
use anyhow::Result;
use smallvec::SmallVec;
use std::ops::{ControlFlow, Deref, DerefMut};
use std::sync::Arc;
use unicode_segmentation::{GraphemeIndices, UnicodeSegmentation};

/// How text is aligned horizontally inside its box.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextAlign {
    /// Align to the left edge.
    #[default]
    Left,
    /// Center the text.
    Center,
    /// Align to the right edge.
    Right,
}

/// The decoration (colours, underline, strikethrough) of `len` bytes of a line.
#[derive(Debug, Clone)]
pub struct DecorationRun {
    /// The length of the run in utf-8 bytes.
    pub len: u32,
    /// The color for this run.
    pub color: Hsla,
    /// The background color for this run.
    pub background_color: Option<Hsla>,
    /// The underline style for this run.
    pub underline: Option<UnderlineStyle>,
    /// The strikethrough style for this run.
    pub strikethrough: Option<StrikethroughStyle>,
}

/// Tracks which UAX #29 extended grapheme cluster contains each byte index in a line, with a
/// zero-overhead fast path for ASCII-only text and an O(log N) lookup table built lazily on any
/// backward jump (e.g. RTL runs emitted in visual order).
struct GraphemeCursor<'a> {
    text: &'a str,
    iter: Option<GraphemeIndices<'a>>,
    cur_start: usize,
    next_start: Option<usize>,
    starts: Option<Vec<usize>>,
}

impl<'a> GraphemeCursor<'a> {
    fn new(text: &'a str) -> Self {
        if text.is_ascii() {
            return Self { text, iter: None, cur_start: 0, next_start: None, starts: None };
        }
        let mut iter = text.grapheme_indices(true);
        let cur_start = iter.next().map_or(0, |(i, _)| i);
        let next_start = iter.next().map(|(i, _)| i);
        Self { text, iter: Some(iter), cur_start, next_start, starts: None }
    }

    fn cluster_start(&mut self, byte_ix: usize) -> usize {
        if let Some(starts) = self.starts.as_deref() {
            return starts[starts.partition_point(|&s| s <= byte_ix).saturating_sub(1)];
        }
        let Some(iter) = self.iter.as_mut() else {
            let bytes = self.text.as_bytes();
            return if byte_ix > 0
                && bytes.get(byte_ix) == Some(&b'\n')
                && bytes.get(byte_ix - 1) == Some(&b'\r')
            {
                byte_ix - 1
            } else {
                byte_ix
            };
        };
        if byte_ix < self.cur_start {
            let starts: Vec<usize> = self.text.grapheme_indices(true).map(|(i, _)| i).collect();
            let found =
                starts.get(starts.partition_point(|&s| s <= byte_ix).saturating_sub(1)).copied().unwrap_or(0);
            self.starts = Some(starts);
            return found;
        }
        while let Some(next) = self.next_start
            && next <= byte_ix
        {
            self.cur_start = next;
            self.next_start = iter.next().map(|(i, _)| i);
        }
        self.cur_start
    }
}

impl LineLayout {
    fn run_is_rtl(&self, run_ix: usize) -> bool {
        let Some(run) = self.runs.get(run_ix) else { return false };
        let (Some(first), Some(last)) = (run.glyphs.first(), run.glyphs.last()) else { return false };
        if first.index != last.index {
            return first.index > last.index;
        }
        let prev_desc = self.runs[..run_ix]
            .iter()
            .rev()
            .find_map(|r| r.glyphs.last().map(|g| g.index))
            .is_some_and(|prev_ix| prev_ix > first.index);
        let next_desc = self.runs[run_ix + 1..]
            .iter()
            .find_map(|r| r.glyphs.first().map(|g| g.index))
            .is_some_and(|next_ix| next_ix < last.index);
        prev_desc || next_desc
    }

    fn has_rtl_run(&self) -> bool {
        (0..self.runs.len()).any(|i| self.run_is_rtl(i))
    }

    /// Walks visual clusters across all runs, yielding `(is_rtl, cluster_idx, left_x, right_x)`.
    fn for_each_cluster<T>(
        &self,
        mut f: impl FnMut(bool, usize, Pixels, Pixels) -> ControlFlow<T>,
    ) -> Option<T> {
        for (run_ix, run) in self.runs.iter().enumerate() {
            if run.glyphs.is_empty() {
                continue;
            }
            let is_rtl = self.run_is_rtl(run_ix);
            let run_right = self.runs[run_ix + 1..]
                .iter()
                .find_map(|r| r.glyphs.first().map(|g| g.position.x))
                .unwrap_or(self.width);
            let mut g_ix = 0;
            while g_ix < run.glyphs.len() {
                let cluster_idx = run.glyphs[g_ix].index;
                let left_x = run.glyphs[g_ix].position.x;
                let mut end = g_ix + 1;
                while end < run.glyphs.len() && run.glyphs[end].index == cluster_idx {
                    end += 1;
                }
                let right_x = run.glyphs.get(end).map_or(run_right, |g| g.position.x);
                if let ControlFlow::Break(val) = f(is_rtl, cluster_idx, left_x, right_x) {
                    return Some(val);
                }
                g_ix = end;
            }
        }
        None
    }

    /// The index of the character at `x` (`None` at or past the line's width).
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        if x >= self.width {
            return None;
        }
        for run in self.runs.iter().rev() {
            for glyph in run.glyphs.iter().rev() {
                if glyph.position.x <= x {
                    return Some(glyph.index);
                }
            }
        }
        Some(0)
    }

    /// The character boundary closest to `x` (e.g. to keep the column on up / down arrow keys).
    /// Handles visual-order RTL and mixed bidi runs consistently with [`Self::x_for_index`].
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        if !self.has_rtl_run() {
            let (mut prev_index, mut prev_x) = (0, px(0.));
            for run in &self.runs {
                for glyph in &run.glyphs {
                    if glyph.position.x >= x {
                        return if glyph.position.x - x < x - prev_x { glyph.index } else { prev_index };
                    }
                    prev_index = glyph.index;
                    prev_x = glyph.position.x;
                }
            }
            return if self.len == 1 { usize::from(x > self.width / 2.) } else { self.len };
        }

        let mut sorted: Vec<usize> =
            self.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.index)).collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.last().copied() != Some(self.len) {
            sorted.push(self.len);
        }
        let next_logical =
            |idx: usize| sorted.get(sorted.partition_point(|&i| i <= idx)).copied().unwrap_or(self.len);

        let mut first_left: Option<(Pixels, usize)> = None;
        let mut last_right = self.len;
        if let Some(found) = self.for_each_cluster(|is_rtl, cluster_idx, left_x, right_x| {
            let end_logical = next_logical(cluster_idx);
            let (left_idx, right_idx) =
                if is_rtl { (end_logical, cluster_idx) } else { (cluster_idx, end_logical) };
            if first_left.is_none() {
                first_left = Some((left_x, left_idx));
                if x < left_x {
                    return ControlFlow::Break(left_idx);
                }
            }
            if x < right_x {
                return ControlFlow::Break(if x - left_x <= right_x - x { left_idx } else { right_idx });
            }
            last_right = right_idx;
            ControlFlow::Continue(())
        }) {
            return found;
        }
        if let Some((first_x, left_idx)) = first_left
            && x <= first_x
        {
            return left_idx;
        }
        last_right
    }

    /// The visual horizontal spans `(left_x, right_x)` covered by the logical byte `range`.
    /// Returns a single span for LTR or pure-RTL ranges, and disjoint spans when a logical range
    /// crosses bidi direction boundaries (e.g. mixed Latin and Hebrew).
    pub fn selection_spans(&self, range: std::ops::Range<usize>) -> SmallVec<[(Pixels, Pixels); 1]> {
        let mut spans = SmallVec::new();
        if range.is_empty() {
            return spans;
        }
        if !self.has_rtl_run() {
            let (x1, x2) = (self.x_for_index(range.start), self.x_for_index(range.end));
            spans.push((x1.min(x2), x1.max(x2)));
            return spans;
        }
        self.for_each_cluster::<()>(|_, cluster_idx, left_x, right_x| {
            if range.contains(&cluster_idx) {
                if let Some((_, prev_right)) = spans.last_mut()
                    && left_x <= *prev_right + px(0.5)
                {
                    *prev_right = (*prev_right).max(right_x);
                } else {
                    spans.push((left_x, right_x));
                }
            }
            ControlFlow::Continue(())
        });
        spans
    }

    /// The x position of the character at `index` (the line's logical end past the last glyph).
    /// Handles visual-order RTL runs: for an RTL run, logical `index` maps to the visual right edge
    /// of its cluster, and an index past the end of a trailing RTL run maps to its visual left edge.
    pub fn x_for_index(&self, index: usize) -> Pixels {
        let mut best: Option<(usize, Pixels)> = None;
        let mut max_run: Option<(usize, bool, Pixels)> = None;
        for (run_ix, run) in self.runs.iter().enumerate() {
            let Some(first) = run.glyphs.first() else { continue };
            let is_rtl = self.run_is_rtl(run_ix);
            let run_max_ix = run.glyphs.iter().map(|g| g.index).max().unwrap_or(0);
            if max_run.is_none_or(|(prev, _, _)| run_max_ix >= prev) {
                max_run = Some((run_max_ix, is_rtl, first.position.x));
            }
        }
        if let Some(exact) = self.for_each_cluster(|is_rtl, cluster_idx, left_x, right_x| {
            let edge_x = if is_rtl { right_x } else { left_x };
            if cluster_idx == index {
                return ControlFlow::Break(edge_x);
            }
            if cluster_idx > index && best.is_none_or(|(best_ix, _)| cluster_idx < best_ix) {
                best = Some((cluster_idx, edge_x));
            }
            ControlFlow::Continue(())
        }) {
            return exact;
        }
        best.map(|(_, x)| x)
            .or_else(|| max_run.filter(|(_, rtl, _)| *rtl).map(|(_, _, x)| x))
            .unwrap_or(self.width)
    }

    /// The font of the glyph at `index`.
    /// Handles visual-order RTL runs by picking the glyph with the smallest `glyph.index >= index`.
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        let mut best: Option<(usize, FontId)> = None;
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index == index {
                    return Some(run.font_id);
                }
                if glyph.index > index && best.is_none_or(|(best_ix, _)| glyph.index < best_ix) {
                    best = Some((glyph.index, run.font_id));
                }
            }
        }
        best.map(|(_, font_id)| font_id)
    }

    /// Where the line wraps at `wrap_width` (GPUI's rules, kept grapheme-cluster-safe), at most `max_lines` lines.
    pub(crate) fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        if max_lines.is_some_and(|m| m <= 1) {
            return boundaries;
        }
        let mut cursor = GraphemeCursor::new(text);
        let mut prev_cluster_start = None;
        let mut cluster_boundary = WrapBoundary { run_ix: 0, glyph_ix: 0 };
        let mut cluster_x = px(0.);
        let mut first_non_ws = None;
        let mut last_candidate = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary = WrapBoundary { run_ix: 0, glyph_ix: 0 };
        let mut last_boundary_x = px(0.);
        let mut prev_ch = '\0';
        let mut glyphs = self
            .runs
            .iter()
            .enumerate()
            .flat_map(|(run_ix, run)| {
                run.glyphs
                    .iter()
                    .enumerate()
                    .map(move |(glyph_ix, g)| (WrapBoundary { run_ix, glyph_ix }, g.index, g.position.x))
            })
            .peekable();

        while let Some((boundary, glyph_index, x)) = glyphs.next() {
            if text.as_bytes().get(glyph_index) == Some(&b'\n') {
                continue;
            }
            let cluster_start = cursor.cluster_start(glyph_index);
            if prev_cluster_start != Some(cluster_start) {
                prev_cluster_start = Some(cluster_start);
                cluster_boundary = boundary;
                cluster_x = x;
                let ch = text.get(cluster_start..).and_then(|s| s.chars().next()).unwrap_or('\0');
                if first_non_ws.is_some() && ch != ' ' && (!LineWrapper::is_word_char(ch) || prev_ch == ' ') {
                    last_candidate = Some(boundary);
                    last_candidate_x = x;
                }
                if ch != ' ' && first_non_ws.is_none() {
                    first_non_ws = Some(boundary);
                }
                prev_ch = ch;
            }
            // Defer overflow check until the last glyph of the current cluster.
            if glyphs.peek().is_some_and(|&(_, next_ix, _)| {
                text.as_bytes().get(next_ix) != Some(&b'\n') && cursor.cluster_start(next_ix) == cluster_start
            }) {
                continue;
            }
            let next_x = glyphs.peek().map_or(self.width, |(_, _, x)| *x);
            if next_x - last_boundary_x > wrap_width && cluster_boundary > last_boundary {
                if max_lines.is_some_and(|m| boundaries.len() >= m - 1) {
                    break;
                }
                if let Some(cand) = last_candidate.take() {
                    last_boundary = cand;
                    last_boundary_x = last_candidate_x;
                } else {
                    last_boundary = cluster_boundary;
                    last_boundary_x = cluster_x;
                }
                boundaries.push(last_boundary);
            }
        }
        boundaries
    }
}

/// A line of text that has been wrapped to fit a given width.
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    pub unwrapped_layout: Arc<LineLayout>,
    /// The boundaries at which the line was wrapped.
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,
    /// The width the line was wrapped at, if it was.
    pub wrap_width: Option<Pixels>,
}

/// A boundary at which a line was wrapped: the first glyph of the next visual line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// The index of the run.
    pub run_ix: usize,
    /// The index of the glyph in its run.
    pub glyph_ix: usize,
}

macro_rules! delegate_unwrapped {
    ($(#[doc = $doc:literal] $name:ident -> $ret:ty),* $(,)?) => {
        $( #[doc = $doc] pub fn $name(&self) -> $ret { self.unwrapped_layout.$name } )*
    };
}

impl WrappedLineLayout {
    fn boundary_glyph(&self, b: WrapBoundary) -> &ShapedGlyph {
        &self.unwrapped_layout.runs[b.run_ix].glyphs[b.glyph_ix]
    }
    /// The length of the underlying text, in utf-8 bytes.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }
    /// The width of this line, whether or not it was wrapped.
    pub fn width(&self) -> Pixels {
        self.wrap_width.unwrap_or(Pixels::MAX).min(self.unwrapped_layout.width)
    }
    /// The size of the whole wrapped text for `line_height` (one line per wrap boundary, plus one).
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size { width: self.width(), height: line_height * (self.wrap_boundaries.len() + 1) }
    }
    /// The wrap boundaries in this layout.
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }
    /// The runs in this layout, sans wrapping.
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }
    delegate_unwrapped! {
        /// The ascent of a line in this layout.
        ascent -> Pixels,
        /// The descent of a line in this layout.
        descent -> Pixels,
        /// The font size of this layout.
        font_size -> Pixels,
    }

    /// The index at `position` for `line_height`: `Ok` inside a visual line, `Err` with the nearest end outside one.
    pub fn index_for_position(&self, position: Point<Pixels>, line_height: Pixels) -> Result<usize, usize> {
        self.index_for_position_impl(position, line_height, false)
    }

    /// The character boundary closest to `position` for `line_height` (see `LineLayout::closest_index_for_x`).
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self.index_for_position_impl(position, line_height, true)
    }

    fn index_for_position_impl(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
        closest: bool,
    ) -> Result<usize, usize> {
        let bound = |ix| {
            self.wrap_boundaries.get(ix).map(|&b| {
                let g = self.boundary_glyph(b);
                (g.index, g.position.x)
            })
        };
        let line_ix = (position.y / line_height) as usize;
        let (start_ix, start_x) =
            if line_ix > 0 { bound(line_ix - 1).ok_or(0usize)? } else { (0, Pixels::ZERO) };
        let (end_ix, end_x) =
            bound(line_ix).unwrap_or((self.unwrapped_layout.len, self.unwrapped_layout.width));
        let x = position.x + start_x;
        if x < start_x {
            Err(start_ix)
        } else if x >= end_x {
            Err(end_ix)
        } else if closest {
            Ok(self.unwrapped_layout.closest_index_for_x(x))
        } else {
            Ok(self.unwrapped_layout.index_for_x(x).unwrap_or(end_ix))
        }
    }

    /// The position of the byte `index` for `line_height` (relative to the layout's origin).
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        let mut line_start_ix = 0;
        let ends = self.wrap_boundaries.iter().map(|&b| self.boundary_glyph(b).index).chain([self.len()]);
        for (ix, line_end_ix) in ends.enumerate() {
            if index < line_start_ix {
                break;
            }
            if index > line_end_ix {
                line_start_ix = line_end_ix;
                continue;
            }
            let x =
                self.unwrapped_layout.x_for_index(index) - self.unwrapped_layout.x_for_index(line_start_ix);
            return Some(point(x, ix as f32 * line_height));
        }
        None
    }
}

macro_rules! impl_shaped_line_common {
    ($ty:ty, $layout:ty, |$l:ident| $len:expr) => {
        impl Deref for $ty {
            type Target = Arc<$layout>;
            fn deref(&self) -> &Self::Target {
                &self.layout
            }
        }
        impl DerefMut for $ty {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.layout
            }
        }
        impl $ty {
            /// The length of the line in utf-8 bytes.
            #[allow(clippy::len_without_is_empty)]
            pub fn len(&self) -> usize {
                let $l = &self.layout;
                $len
            }
            /// The decoration runs of the line.
            pub fn decoration_runs(&self) -> &[DecorationRun] {
                &self.decoration_runs
            }
        }
    };
}

/// A line of text that has been shaped and decorated (derefs to its `LineLayout`).
#[derive(Clone, Default, Debug)]
pub struct ShapedLine {
    pub(crate) layout: Arc<LineLayout>,
    /// The text that was shaped for this line.
    pub text: SharedString,
    pub(crate) decoration_runs: SmallVec<[DecorationRun; 2]>,
}

impl_shaped_line_common!(ShapedLine, LineLayout, |l| l.len);

impl ShapedLine {
    /// Overrides the length (to render text a as text b, e.g. invisibles).
    pub fn with_len(mut self, len: usize) -> Self {
        let l = self.layout.as_ref();
        self.layout = Arc::new(LineLayout {
            font_size: l.font_size,
            width: l.width,
            ascent: l.ascent,
            descent: l.descent,
            runs: l.runs.clone(),
            len,
        });
        self
    }

    /// Paints the line's glyphs and decorations, left-aligned, with its top-left at `origin`.
    pub fn paint_with(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        text_system: &TextSystem,
        content_mask: Bounds<Pixels>,
        painter: &mut dyn GlyphPainter,
    ) -> Result<()> {
        paint_line(
            origin,
            &self.layout,
            line_height,
            TextAlign::default(),
            None,
            &self.decoration_runs,
            &[],
            text_system,
            content_mask,
            painter,
        )
    }

    /// Paints the line's background colours (GPUI's `ShapedLine::paint_background`).
    pub fn paint_background_with(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        text_system: &TextSystem,
        painter: &mut dyn GlyphPainter,
    ) -> Result<()> {
        paint_line_background(
            origin,
            &self.layout,
            line_height,
            TextAlign::default(),
            None,
            &self.decoration_runs,
            &[],
            text_system,
            painter,
        )
    }
}

/// A line of text that has been shaped, decorated and wrapped (derefs to its `WrappedLineLayout`).
#[derive(Clone, Default, Debug)]
pub struct WrappedLine {
    pub(crate) layout: Arc<WrappedLineLayout>,
    /// The text that was shaped for this line.
    pub text: SharedString,
    pub(crate) decoration_runs: SmallVec<[DecorationRun; 2]>,
}

impl_shaped_line_common!(WrappedLine, WrappedLineLayout, |l| l.len());

impl WrappedLine {
    /// Paints the wrapped line with its top-left at `origin`, aligned within `bounds`' width (or the wrap width).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_with(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        align: TextAlign,
        bounds: Option<Bounds<Pixels>>,
        text_system: &TextSystem,
        content_mask: Bounds<Pixels>,
        painter: &mut dyn GlyphPainter,
    ) -> Result<()> {
        let align_width = bounds.map(|b| b.size.width).or(self.layout.wrap_width);
        paint_line(
            origin,
            &self.layout.unwrapped_layout,
            line_height,
            align,
            align_width,
            &self.decoration_runs,
            &self.wrap_boundaries,
            text_system,
            content_mask,
            painter,
        )
    }

    /// Paints the wrapped line's background colours (GPUI's `WrappedLine::paint_background`).
    pub fn paint_background_with(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        align: TextAlign,
        bounds: Option<Bounds<Pixels>>,
        text_system: &TextSystem,
        painter: &mut dyn GlyphPainter,
    ) -> Result<()> {
        let align_width = bounds.map(|b| b.size.width).or(self.layout.wrap_width);
        paint_line_background(
            origin,
            &self.layout.unwrapped_layout,
            line_height,
            align,
            align_width,
            &self.decoration_runs,
            &self.wrap_boundaries,
            text_system,
            painter,
        )
    }
}
