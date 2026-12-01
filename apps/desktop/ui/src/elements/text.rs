// Adapted from GPUI (Apache-2.0): crates/gpui/src/elements/text.rs (the measure function)
//! Text as elements: `&'static str`, `String`, `SharedString`, and `StyledText` (text with runs).
//! Owner tag: `"elements"`.

use std::{borrow::Cow, cell::RefCell, panic, rc::Rc};

use smallvec::SmallVec;

use super::impl_into_element;
use crate::{
    App, AvailableSpace, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, Pixels, SharedString, Size, TextAlign, TextOverflow, TextRun, WhiteSpace, Window, WrappedLine,
    text::{fx_hash::FxHasher, runs_after_truncation},
    window::MeasureKey,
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

/// The shaped, wrapped lines of a text element this frame, shared between its phases.
#[derive(Clone, Default)]
pub struct TextLayout(pub(crate) Rc<RefCell<Option<TextLayoutInner>>>);

pub(crate) struct TextLayoutInner {
    pub(crate) lines: SmallVec<[WrappedLine; 1]>,
    pub(crate) line_height: Pixels,
    pub(crate) wrap_width: Option<Pixels>,
    pub(crate) truncate_width: Option<Pixels>,
    pub(crate) size: Option<Size<Pixels>>,
    pub(crate) bounds: Option<Bounds<Pixels>>,
}

impl TextLayout {
    fn layout(
        &self,
        text: SharedString,
        runs: Option<Vec<TextRun>>,
        window: &mut Window,
        _: &mut App,
    ) -> LayoutId {
        let text_style = window.text_style();
        let font_size = text_style.font_size.to_pixels(window.rem_size());
        let line_height = text_style.line_height.to_pixels(font_size.into(), window.rem_size());
        let element_state = self.clone();
        let key = measure_key(&text, font_size, line_height, runs.as_deref(), &text_style);
        let reset_state = self.clone();

        window.request_keyed_measured_layout(
            Default::default(),
            key,
            move || *reset_state.0.borrow_mut() = None,
            move |known, available, window, cx| {
                let definite_width = match available.width {
                    AvailableSpace::Definite(w) => Some(w),
                    AvailableSpace::MinContent | AvailableSpace::MaxContent => None,
                };
                let wrap_width = (text_style.white_space == WhiteSpace::Normal)
                    .then(|| known.width.or(definite_width))
                    .flatten();
                let (truncate_width, suffix) = match &text_style.text_overflow {
                    Some(TextOverflow::Truncate(s)) => (known.width.or(definite_width), s.as_str()),
                    None => (None, ""),
                };

                if let Some(layout) = element_state.0.borrow().as_ref()
                    && let Some(size) = layout.size
                    && wrap_width == layout.wrap_width
                    && truncate_width == layout.truncate_width
                {
                    return size;
                }

                let (text, truncated, is_multiline) =
                    match (truncate_width, wrap_width, text_style.line_clamp) {
                        (Some(_), Some(width), Some(max_lines)) => {
                            let mut w =
                                cx.text_system().line_wrapper_for_key(text_style.font_key_ref(), font_size);
                            let (t, cut) = w.truncate_multiline_text(text.clone(), width, max_lines, suffix);
                            (t, cut, true)
                        }
                        (Some(width), _, _) => {
                            let mut w =
                                cx.text_system().line_wrapper_for_key(text_style.font_key_ref(), font_size);
                            let (t, cut) = w.truncate_line_text(text.clone(), width, suffix);
                            (t, cut, false)
                        }
                        (None, _, _) => (text.clone(), false, false),
                    };

                let shaped = match runs.as_deref() {
                    None => window.text_system().shape_text_with_style(
                        text,
                        font_size,
                        &text_style,
                        wrap_width,
                        text_style.line_clamp,
                    ),
                    Some(explicit_runs) => {
                        let run_slice = if !truncated {
                            Cow::Borrowed(explicit_runs)
                        } else if is_multiline && text.is_empty() {
                            Cow::Owned(Vec::new())
                        } else {
                            Cow::Owned(runs_after_truncation(&text, suffix, explicit_runs))
                        };
                        window.text_system().shape_text(
                            text,
                            font_size,
                            run_slice.as_ref(),
                            wrap_width,
                            text_style.line_clamp,
                        )
                    }
                };
                let lines = shaped.unwrap_or_else(|err| {
                    eprintln!("folo-ui: shaping text failed: {err:#}");
                    SmallVec::new()
                });

                let mut size: Size<Pixels> = Size::default();
                for line in &lines {
                    let ls = line.size(line_height);
                    size.height += ls.height;
                    size.width = size.width.max(ls.width).ceil();
                }
                element_state.0.borrow_mut().replace(TextLayoutInner {
                    lines,
                    line_height,
                    wrap_width,
                    truncate_width,
                    size: Some(size),
                    bounds: None,
                });
                size
            },
        )
    }

    fn prepaint(&self, bounds: Bounds<Pixels>, text: &str) {
        self.0.borrow_mut().as_mut().unwrap_or_else(|| panic!("text {text:?} was not measured")).bounds =
            Some(bounds);
    }

    fn paint(&self, text: &str, window: &mut Window, cx: &mut App) {
        let state = self.0.borrow();
        let state = state.as_ref().unwrap_or_else(|| panic!("text {text:?} was not measured"));
        let bounds = state.bounds.unwrap_or_else(|| panic!("text {text:?} was not prepainted"));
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

fn measure_key(
    text: &SharedString,
    font_size: Pixels,
    line_height: Pixels,
    runs: Option<&[TextRun]>,
    style: &crate::TextStyle,
) -> MeasureKey {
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
    MeasureKey::Text { hash: h.finish(), text: text.clone() }
}

macro_rules! text_element {
    ($ty:ty, state $st:ty, layout |$this:ident, $w:ident, $cx:ident| $layout:expr, get |$gthis:ident, $gst:ident| ($tl:expr, $txt:expr)) => {
        impl Element for $ty {
            type RequestLayoutState = $st;
            type PrepaintState = ();
            fn id(&self) -> Option<ElementId> {
                None
            }
            fn source_location(&self) -> Option<&'static panic::Location<'static>> {
                None
            }
            fn request_layout(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                $w: &mut Window,
                $cx: &mut App,
            ) -> (LayoutId, $st) {
                let $this = self;
                $layout
            }
            fn prepaint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                bounds: Bounds<Pixels>,
                $gst: &mut $st,
                _: &mut Window,
                _: &mut App,
            ) {
                let $gthis = self;
                let (layout, txt): (&TextLayout, &str) = ($tl, $txt);
                layout.prepaint(bounds, txt);
            }
            fn paint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                _: Bounds<Pixels>,
                $gst: &mut $st,
                _: &mut (),
                window: &mut Window,
                cx: &mut App,
            ) {
                let $gthis = self;
                let (layout, txt): (&TextLayout, &str) = ($tl, $txt);
                layout.paint(txt, window, cx);
            }
        }
        impl_into_element!($ty);
    };
}

text_element!(&'static str, state TextLayout,
    layout |this, w, cx| { let l = TextLayout::default(); (l.layout(SharedString::from(*this), None, w, cx), l) },
    get |this, l| (l, this)
);
text_element!(SharedString, state TextLayout,
    layout |this, w, cx| { let l = TextLayout::default(); (l.layout(this.clone(), None, w, cx), l) },
    get |this, l| (l, this)
);
text_element!(
    StyledText,
    state(),
    layout | this,
    w,
    cx | (this.layout.layout(this.text.clone(), this.runs.take(), w, cx), ()),
    get | this,
    _s | (&this.layout, &this.text)
);

impl IntoElement for String {
    type Element = SharedString;
    fn into_element(self) -> Self::Element {
        self.into()
    }
}
