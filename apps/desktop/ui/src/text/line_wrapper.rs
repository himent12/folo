// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system/line_wrapper.rs
//! `LineWrapper`: GPUI's wrapping and truncation rules with UAX #29 extended grapheme cluster
//! boundaries, caching each character's and multi-scalar cluster's width.

use super::fx_hash::FxHashMap;
use crate::{FontId, FontRun, Pixels, PlatformTextSystem, SharedString, TextRun, px};
use std::borrow::Cow;
use std::iter;
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation;

/// Wraps and truncates lines of text in one font at one size, caching each character's and
/// multi-scalar grapheme cluster's width.
pub struct LineWrapper {
    platform_text_system: Arc<dyn PlatformTextSystem>,
    pub(crate) font_id: FontId,
    pub(crate) font_size: Pixels,
    cached_ascii_char_widths: [Option<Pixels>; 128],
    cached_other_char_widths: FxHashMap<char, Pixels>,
    cached_grapheme_widths: FxHashMap<Box<str>, Pixels>,
}

impl LineWrapper {
    /// The maximum indent that can be applied to a line.
    pub const MAX_INDENT: u32 = 256;

    pub(crate) fn new(font_id: FontId, font_size: Pixels, text_system: Arc<dyn PlatformTextSystem>) -> Self {
        Self {
            platform_text_system: text_system,
            font_id,
            font_size,
            cached_ascii_char_widths: [None; 128],
            cached_other_char_widths: FxHashMap::default(),
            cached_grapheme_widths: FxHashMap::default(),
        }
    }

    /// The boundaries at which `fragments` wrap at `wrap_width`. Never breaks inside an extended
    /// grapheme cluster (even when consecutive `LineFragment::Text` fragments split one).
    pub fn wrap_line<'a>(
        &'a mut self,
        fragments: &'a [LineFragment],
        wrap_width: Pixels,
    ) -> impl Iterator<Item = Boundary> + 'a {
        self.wrap_line_inner(fragments, wrap_width, true)
    }

    fn wrap_line_inner<'a>(
        &'a mut self,
        fragments: &'a [LineFragment],
        wrap_width: Pixels,
        carry_indent: bool,
    ) -> impl Iterator<Item = Boundary> + 'a {
        let mut width = px(0.);
        let mut first_non_ws = None;
        let mut line_has_non_ws = false;
        let mut indent = None;
        let mut last_cand_ix = 0;
        let mut last_cand_w = px(0.);
        let mut last_wrap_ix = 0;
        let mut prev_c = '\0';
        let mut index = 0;
        let mut frag_ix = 0;
        let mut current_borrowed: &'a str = "";
        let mut merged = String::new();
        let mut using_merged = false;
        let mut text_offset = 0;

        iter::from_fn(move || {
            loop {
                let mut new_prev_c = prev_c;
                let active_len = if using_merged { merged.len() } else { current_borrowed.len() };
                let element = if text_offset < active_len {
                    None
                } else {
                    loop {
                        let frag = fragments.get(frag_ix)?;
                        frag_ix += 1;
                        match frag {
                            LineFragment::Element { width, len_utf8 } => break Some((*width, *len_utf8)),
                            LineFragment::Text { text } => {
                                if matches!(fragments.get(frag_ix), Some(LineFragment::Text { .. })) {
                                    merged.clear();
                                    merged.push_str(text);
                                    while let Some(LineFragment::Text { text: next }) = fragments.get(frag_ix)
                                    {
                                        merged.push_str(next);
                                        frag_ix += 1;
                                    }
                                    using_merged = true;
                                    text_offset = 0;
                                    if !merged.is_empty() {
                                        break None;
                                    }
                                } else {
                                    using_merged = false;
                                    current_borrowed = text;
                                    text_offset = 0;
                                    if !current_borrowed.is_empty() {
                                        break None;
                                    }
                                }
                            }
                        }
                    }
                };

                let (ix, item_width) = if let Some((el_width, len_utf8)) = element {
                    let ix = index;
                    index += len_utf8;
                    if prev_c == ' ' && line_has_non_ws {
                        last_cand_ix = ix;
                        last_cand_w = width;
                    }
                    first_non_ws.get_or_insert(ix);
                    line_has_non_ws = true;
                    (ix, el_width)
                } else {
                    let active = if using_merged { merged.as_str() } else { current_borrowed };
                    let grapheme = active[text_offset..]
                        .graphemes(true)
                        .next()
                        .expect("non-empty active slice yields a grapheme");
                    text_offset += grapheme.len();
                    let ix = index;
                    index += grapheme.len();
                    if grapheme.ends_with('\n') {
                        continue;
                    }
                    let c = grapheme.chars().next().unwrap_or('\0');
                    if line_has_non_ws && c != ' ' && (!Self::is_word_char(c) || prev_c == ' ') {
                        last_cand_ix = ix;
                        last_cand_w = width;
                    }
                    if c != ' ' {
                        first_non_ws.get_or_insert(ix);
                        line_has_non_ws = true;
                    }
                    new_prev_c = c;
                    (ix, self.width_for_grapheme(grapheme))
                };

                width += item_width;
                prev_c = new_prev_c;
                if width > wrap_width && ix > last_wrap_ix {
                    if carry_indent
                        && indent.is_none()
                        && let Some(first) = first_non_ws
                    {
                        indent = Some(Self::MAX_INDENT.min((first - last_wrap_ix) as u32));
                    }
                    if last_cand_ix > 0 {
                        last_wrap_ix = last_cand_ix;
                        width -= last_cand_w;
                        last_cand_ix = 0;
                        line_has_non_ws = true;
                    } else {
                        last_wrap_ix = ix;
                        width = item_width;
                        if carry_indent {
                            line_has_non_ws = new_prev_c != ' ';
                        }
                    }
                    if carry_indent && let Some(ind) = indent {
                        width += self.width_for_char(' ') * ind as f32;
                    }
                    return Some(Boundary::new(last_wrap_ix, indent.unwrap_or(0)));
                }
            }
        })
    }

    fn text_width(&mut self, s: &str) -> Pixels {
        s.graphemes(true).map(|g| self.width_for_grapheme(g)).fold(px(0.), |a, x| a + x)
    }

    /// Truncates `line` to `truncate_width` with `truncation_suffix`, returning the text and fresh runs.
    pub fn truncate_line(
        &mut self,
        line: SharedString,
        truncate_width: Pixels,
        truncation_suffix: &str,
        runs: &[TextRun],
    ) -> (SharedString, Vec<TextRun>) {
        let (result, runs) = self.truncate_line_cow(line, truncate_width, truncation_suffix, runs);
        (result, runs.into_owned())
    }

    /// Truncates `line` when it overflows `truncate_width`, borrowing `runs` when the line already fits.
    pub(crate) fn truncate_line_cow<'a>(
        &mut self,
        line: SharedString,
        truncate_width: Pixels,
        truncation_suffix: &str,
        runs: &'a [TextRun],
    ) -> (SharedString, Cow<'a, [TextRun]>) {
        let (result, truncated) = self.truncate_line_text(line, truncate_width, truncation_suffix);
        let out_runs = if truncated {
            Cow::Owned(runs_after_truncation(&result, truncation_suffix, runs))
        } else {
            Cow::Borrowed(runs)
        };
        (result, out_runs)
    }

    /// Truncates `text` to at most `max_lines` wrapped visual lines at `wrap_width`, fitting
    /// `truncation_suffix` within `wrap_width` on the last visible line whenever wrapping or
    /// explicit newlines exceed `max_lines`.
    pub(crate) fn truncate_multiline_text(
        &mut self,
        text: SharedString,
        wrap_width: Pixels,
        max_lines: usize,
        truncation_suffix: &str,
    ) -> (SharedString, bool) {
        if max_lines == 0 {
            return (SharedString::from(""), !text.is_empty());
        }
        let suffix_width = self.text_width(truncation_suffix);
        let mut lines_used = 0usize;
        let mut para_start = 0usize;
        let mut paragraphs = text.split('\n').peekable();
        while let Some(para) = paragraphs.next() {
            let has_more = paragraphs.peek().is_some();
            let remaining = max_lines - lines_used;
            let fragments = [LineFragment::text(para)];
            let boundaries: Vec<Boundary> =
                self.wrap_line_inner(&fragments, wrap_width, false).take(remaining).collect();
            let overflow_in_para = boundaries.len() >= remaining;
            let overflow_after_para =
                !overflow_in_para && lines_used + boundaries.len() + 1 == max_lines && has_more;
            if overflow_in_para || overflow_after_para {
                let last_line_in_para =
                    if remaining >= 2 { boundaries.get(remaining - 2).map_or(0, |b| b.ix) } else { 0 };
                let tail = &para[last_line_in_para..];
                let (mut width, mut cut_in_tail) = (px(0.), 0usize);
                for (ix, grapheme) in tail.grapheme_indices(true) {
                    let next_width = width + self.width_for_grapheme(grapheme);
                    if next_width + suffix_width <= wrap_width {
                        cut_in_tail = ix + grapheme.len();
                        width = next_width;
                    } else {
                        break;
                    }
                }
                let cut_at = para_start + last_line_in_para + cut_in_tail;
                let mut result = String::with_capacity(cut_at + truncation_suffix.len());
                result.push_str(&text[..cut_at]);
                result.push_str(truncation_suffix);
                return (SharedString::from(result), true);
            }
            lines_used += boundaries.len() + 1;
            para_start += para.len() + 1;
        }
        (text, false)
    }

    /// Truncates only the text string, returning `(text, was_truncated)` without touching runs.
    pub(crate) fn truncate_line_text(
        &mut self,
        line: SharedString,
        truncate_width: Pixels,
        truncation_suffix: &str,
    ) -> (SharedString, bool) {
        let mut width = px(0.);
        let suffix_width = self.text_width(truncation_suffix);
        let mut truncate_ix = 0;
        for (ix, grapheme) in line.grapheme_indices(true) {
            if width + suffix_width < truncate_width {
                truncate_ix = ix;
            }
            width += self.width_for_grapheme(grapheme);
            if width.floor() > truncate_width {
                let mut result = String::with_capacity(truncate_ix + truncation_suffix.len());
                result.push_str(&line[..truncate_ix]);
                result.push_str(truncation_suffix);
                return (SharedString::from(result), true);
            }
        }
        (line, false)
    }

    /// Whether `c` is part of a word that should not be broken: ASCII alphanumerics, Latin-1
    /// Supplement, Latin Extended-A and -B, Cyrillic, `-_.'$%@#^~,=:` and `⋯`.
    pub fn is_word_char(c: char) -> bool {
        c.is_ascii_alphanumeric()
            || matches!(
                c,
                '\u{00C0}'..='\u{00FF}'
                    | '\u{0100}'..='\u{024F}'
                    | '\u{0400}'..='\u{04FF}'
                    | '-' | '_' | '.' | '\'' | '$' | '%' | '@' | '#' | '^' | '~' | ',' | '=' | ':' | '⋯'
            )
    }

    #[inline(always)]
    fn width_for_grapheme(&mut self, grapheme: &str) -> Pixels {
        if grapheme.len() == 1 {
            return self.width_for_char(grapheme.as_bytes()[0] as char);
        }
        let mut chars = grapheme.chars();
        if let Some(first) = chars.next()
            && chars.next().is_none()
        {
            return self.width_for_char(first);
        }
        if let Some(&cached) = self.cached_grapheme_widths.get(grapheme) {
            return cached;
        }
        let width = self.shape_width(grapheme);
        self.cached_grapheme_widths.insert(grapheme.into(), width);
        width
    }

    #[inline(always)]
    fn width_for_char(&mut self, c: char) -> Pixels {
        if (c as u32) < 128 {
            if let Some(w) = self.cached_ascii_char_widths[c as usize] {
                return w;
            }
            let w = self.shape_width(c.encode_utf8(&mut [0; 4]));
            self.cached_ascii_char_widths[c as usize] = Some(w);
            w
        } else if let Some(&w) = self.cached_other_char_widths.get(&c) {
            w
        } else {
            let w = self.shape_width(c.encode_utf8(&mut [0; 4]));
            self.cached_other_char_widths.insert(c, w);
            w
        }
    }

    fn shape_width(&self, s: &str) -> Pixels {
        self.platform_text_system
            .layout_line(s, self.font_size, &[FontRun { len: s.len(), font_id: self.font_id }])
            .width
    }
}

/// Fresh runs for the truncated `result` (`runs` cut where the suffix starts, the run there extended by
/// the suffix and the rest dropped), GPUI's `update_runs_after_truncation` on a copy.
pub(crate) fn runs_after_truncation(result: &str, ellipsis: &str, runs: &[TextRun]) -> Vec<TextRun> {
    let mut runs = runs.to_vec();
    let mut truncate_at = result.len().saturating_sub(ellipsis.len());
    let mut extended = false;
    for (run_index, run) in runs.iter_mut().enumerate() {
        if run.len <= truncate_at {
            truncate_at -= run.len;
        } else {
            run.len = truncate_at + ellipsis.len();
            runs.truncate(run_index + 1);
            extended = true;
            break;
        }
    }
    if !extended && let Some(last) = runs.last_mut() {
        last.len += truncate_at + ellipsis.len();
    }
    runs
}

/// A fragment of a line that can be wrapped.
pub enum LineFragment<'a> {
    /// A text fragment consisting of characters.
    Text {
        /// The text content of the fragment.
        text: &'a str,
    },
    /// A non-text element with a fixed width.
    Element {
        /// The width of the element in pixels.
        width: Pixels,
        /// The UTF-8 encoded length of the element.
        len_utf8: usize,
    },
}

impl<'a> LineFragment<'a> {
    /// A text fragment.
    pub fn text(text: &'a str) -> Self {
        LineFragment::Text { text }
    }
    /// A non-text element with the given width and UTF-8 encoded length.
    pub fn element(width: Pixels, len_utf8: usize) -> Self {
        LineFragment::Element { width, len_utf8 }
    }
}

/// A boundary between two lines of text.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Boundary {
    /// The index of the first character of the next line.
    pub ix: usize,
    /// The indent of the next line.
    pub next_indent: u32,
}

impl Boundary {
    /// A boundary at `ix` whose next line is indented by `next_indent`.
    pub fn new(ix: usize, next_indent: u32) -> Self {
        Self { ix, next_indent }
    }
}
