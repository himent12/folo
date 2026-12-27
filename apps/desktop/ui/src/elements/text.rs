// Adapted from GPUI (Apache-2.0): crates/gpui/src/elements/text.rs (the measure function)
//! Text as elements: `&'static str`, `String`, `SharedString`, and `StyledText` (text with runs).
//! Owner tag: `"elements"`.

use std::{borrow::Cow, cell::RefCell, rc::Rc};

use smallvec::SmallVec;

use crate::{
    App, AvailableSpace, Bounds, IntoElement, LayoutId, Pixels, SharedString, Size, TextAlign, TextOverflow,
    TextRun, TextStyle, WhiteSpace, Window, WrappedLine,
    element::impl_simple_element,
    text::{fx_hash::FxHasher, runs_after_truncation},
    window::TextMeasure,
};

/// Text with explicit runs (fonts, colours, underlines per byte range).
pub struct StyledText {
    pub(crate) text: SharedString,
    pub(crate) runs: Option<Vec<TextRun>>,
    pub(crate) layout: TextLayout,
}

impl StyledText {
    /// Text in the inherited style.
    pub fn new(text: impl Into<SharedString>) -> Self {
        StyledText { text: text.into(), runs: None, layout: TextLayout::default() }
    }
    /// Sets the runs (their lengths must sum to the text's byte length).
    pub fn with_runs(mut self, runs: Vec<TextRun>) -> Self {
        self.runs = Some(runs);
        self
    }
    /// The layout of this element (its lines once measured).
    pub fn layout(&self) -> &TextLayout {
        &self.layout
    }
}

/// Frame state kept for plain text elements (`&'static str`, `SharedString`) without heap indirection.
#[derive(Clone, Copy)]
pub struct PlainTextState {
    layout_id: LayoutId,
    bounds: Option<Bounds<Pixels>>,
}

/// The shaped, wrapped lines of a text element this frame, shared between its phases.
#[derive(Clone, Default)]
pub struct TextLayout(pub(crate) Rc<RefCell<Option<TextLayoutInner>>>);

#[derive(Clone)]
pub(crate) struct TextLayoutInner {
    pub(crate) lines: SmallVec<[WrappedLine; 1]>,
    pub(crate) line_height: Pixels,
    pub(crate) wrap_width: Option<Pixels>,
    pub(crate) truncate_width: Option<Pixels>,
    pub(crate) size: Option<Size<Pixels>>,
    pub(crate) bounds: Option<Bounds<Pixels>>,
}

impl TextLayout {
    fn prepaint(&self, bounds: Bounds<Pixels>, text: &str) {
        self.0.borrow_mut().as_mut().unwrap_or_else(|| panic!("text {text:?} was not measured")).bounds =
            Some(bounds);
    }

    fn paint(&self, text: &str, window: &mut Window, cx: &mut App) {
        let state = self.0.borrow();
        let state = state.as_ref().unwrap_or_else(|| panic!("text {text:?} was not measured"));
        let bounds = state.bounds.unwrap_or_else(|| panic!("text {text:?} was not prepainted"));
        paint_text_lines(state, bounds, window, cx);
    }

    /// The bounds the text was prepainted at, if it was.
    pub fn bounds(&self) -> Option<Bounds<Pixels>> {
        self.0.borrow().as_ref().and_then(|s| s.bounds)
    }
    /// The line height the text was measured with, if it was.
    pub fn line_height(&self) -> Option<Pixels> {
        self.0.borrow().as_ref().map(|s| s.line_height)
    }
    /// How many visual lines the text wrapped into (0 before it is measured).
    pub fn line_count(&self) -> usize {
        self.0.borrow().as_ref().map_or(0, |s| s.lines.iter().map(|l| l.wrap_boundaries().len() + 1).sum())
    }
}

pub(crate) fn text_measure_hash(
    text: &SharedString,
    font_size: Pixels,
    line_height: Pixels,
    runs: Option<&[TextRun]>,
    style: &TextStyle,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    text.as_str().hash(&mut h);
    h.write_u32(font_size.0.to_bits());
    h.write_u32(line_height.0.to_bits());
    let style_font = style.font_key_ref();
    match runs {
        Some(runs) => {
            for run in runs {
                h.write_usize(run.len);
                run.font.as_key_ref().hash(&mut h);
            }
        }
        None => {
            h.write_usize(text.len());
            style_font.hash(&mut h);
        }
    }
    style_font.hash(&mut h);
    (style.white_space == WhiteSpace::Normal).hash(&mut h);
    match &style.text_overflow {
        Some(TextOverflow::Truncate(suffix)) => suffix.as_str().hash(&mut h),
        None => h.write_u8(0),
    }
    style.line_clamp.hash(&mut h);
    h.finish()
}

pub(crate) fn measure_text_node(
    tm: &mut TextMeasure,
    known: Size<Option<Pixels>>,
    available: Size<AvailableSpace>,
    window: &mut Window,
    cx: &mut App,
) -> Size<Pixels> {
    let definite_width = match available.width {
        AvailableSpace::Definite(w) => Some(w),
        AvailableSpace::MinContent | AvailableSpace::MaxContent => None,
    };
    let wrap_width =
        (tm.text_style.white_space == WhiteSpace::Normal).then(|| known.width.or(definite_width)).flatten();
    let (truncate_width, suffix) = match &tm.text_style.text_overflow {
        Some(TextOverflow::Truncate(s)) => (known.width.or(definite_width), s.as_str()),
        None => (None, ""),
    };

    if let Some(layout) = tm.cached.as_ref()
        && let Some(size) = layout.size
        && wrap_width == layout.wrap_width
        && truncate_width == layout.truncate_width
    {
        return size;
    }

    let (text, truncated, is_multiline) = match (truncate_width, wrap_width, tm.text_style.line_clamp) {
        (Some(_), Some(width), Some(max_lines)) => {
            let mut w = cx.text_system().line_wrapper_for_key(tm.text_style.font_key_ref(), tm.font_size);
            let (t, cut) = w.truncate_multiline_text(tm.text.clone(), width, max_lines, suffix);
            (t, cut, true)
        }
        (Some(width), _, _) => {
            let mut w = cx.text_system().line_wrapper_for_key(tm.text_style.font_key_ref(), tm.font_size);
            let (t, cut) = w.truncate_line_text(tm.text.clone(), width, suffix);
            (t, cut, false)
        }
        (None, _, _) => (tm.text.clone(), false, false),
    };

    tm.cache_keys.clear();
    let shaped = match tm.runs.as_deref() {
        None => window.text_system().shape_text_with_style_collecting_keys(
            text,
            tm.font_size,
            &tm.text_style,
            wrap_width,
            tm.text_style.line_clamp,
            Some(&mut tm.cache_keys),
        ),
        Some(explicit_runs) => {
            let run_slice = if !truncated {
                Cow::Borrowed(explicit_runs)
            } else if is_multiline && text.is_empty() {
                Cow::Owned(Vec::new())
            } else {
                Cow::Owned(runs_after_truncation(&text, suffix, explicit_runs))
            };
            window.text_system().shape_text_collecting_keys(
                text,
                tm.font_size,
                run_slice.as_ref(),
                wrap_width,
                tm.text_style.line_clamp,
                Some(&mut tm.cache_keys),
            )
        }
    };
    let lines = shaped.unwrap_or_else(|err| {
        eprintln!("folo-ui: shaping text failed: {err:#}");
        SmallVec::new()
    });

    let mut size: Size<Pixels> = Size::default();
    for line in &lines {
        let ls = line.size(tm.line_height);
        size.height += ls.height;
        size.width = size.width.max(ls.width).ceil();
    }
    let inner = TextLayoutInner {
        lines,
        line_height: tm.line_height,
        wrap_width,
        truncate_width,
        size: Some(size),
        bounds: None,
    };
    if let Some(ext) = tm.external_layout.as_ref() {
        *ext.0.borrow_mut() = Some(inner.clone());
    }
    tm.cached = Some(inner);
    size
}

pub(crate) fn paint_text_lines(
    state: &TextLayoutInner,
    bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let line_height = state.line_height;
    let align = window.text_style_ref().map_or(TextAlign::default(), |s| s.text_align);
    let mut origin = bounds.origin;
    for line in &state.lines {
        if line.decoration_runs().iter().any(|r| r.background_color.is_some())
            && let Err(e) = line.paint_background(origin, line_height, align, Some(bounds), window, cx)
        {
            eprintln!("folo-ui: painting text background failed: {e:#}");
        }
        if let Err(e) = line.paint(origin, line_height, align, Some(bounds), window, cx) {
            eprintln!("folo-ui: painting text failed: {e:#}");
        }
        origin.y += line.size(line_height).height;
    }
}

impl_simple_element!(
    for () &'static str,
    state = (PlainTextState, ()),
    request_layout(this, _, w, _) => {
        let layout_id = w.request_text_layout(SharedString::from(*this), None, None);
        (layout_id, PlainTextState { layout_id, bounds: None })
    },
    prepaint(this, _, bounds, s, w, _) => {
        assert!(w.has_measured_text(s.layout_id), "text {this:?} was not measured");
        s.bounds = Some(bounds);
    },
    paint(this, _, _, s, _, w, cx) => w.paint_text_node(s.layout_id, s.bounds, this, cx),
    into_any_element(this) => crate::AnyElement::text(SharedString::from(this))
);
impl_simple_element!(
    for () SharedString,
    state = (PlainTextState, ()),
    request_layout(this, _, w, _) => {
        let layout_id = w.request_text_layout(this.clone(), None, None);
        (layout_id, PlainTextState { layout_id, bounds: None })
    },
    prepaint(this, _, bounds, s, w, _) => {
        assert!(w.has_measured_text(s.layout_id), "text {this:?} was not measured");
        s.bounds = Some(bounds);
    },
    paint(this, _, _, s, _, w, cx) => w.paint_text_node(s.layout_id, s.bounds, this, cx),
    into_any_element(this) => crate::AnyElement::text(this)
);
impl_simple_element!(
    for () StyledText,
    state = ((), ()),
    request_layout(this, _, w, _) => (
        w.request_text_layout(this.text.clone(), this.runs.take(), Some(this.layout.clone())),
        ()
    ),
    prepaint(this, _, bounds, _, _, _) => this.layout.prepaint(bounds, &this.text),
    paint(this, _, _, _, _, w, cx) => this.layout.paint(&this.text, w, cx)
);

impl IntoElement for String {
    type Element = SharedString;
    fn into_element(self) -> Self::Element {
        self.into()
    }
}
