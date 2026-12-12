//! Single-line text input with IME support, selection, clipboard, masking, and placeholder.

use std::ops::Range;

use folo_ui::{
    App, Bounds, ClipboardItem, Context, CursorStyle, ElementId, ElementInputHandler, Entity,
    EntityInputHandler, EventEmitter, FocusHandle, Focusable, GlobalElementId, KeyBinding, LayoutId,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, Pixels, Point, ShapedLine,
    SharedString, Style, TextRun, UTF16Selection, UnderlineStyle, Window, actions, div, fill, point,
    prelude::*, px, relative, size,
};

use crate::theme::{alpha, theme};

actions!(
    text_input,
    [
        Backspace,
        Delete,
        Left,
        Right,
        SelectLeft,
        SelectRight,
        SelectAll,
        Home,
        End,
        Paste,
        Cut,
        Copy,
        WordLeft,
        WordRight,
        DeleteWordLeft,
        DeleteWordRight,
        SelectWordLeft,
        SelectWordRight,
        SelectHome,
        SelectEnd
    ]
);

pub fn bind_keys(cx: &mut App) {
    let ctx = Some("TextInput");
    macro_rules! binds {
        ($($key:literal => $act:ident),+ $(,)?) => { [$(KeyBinding::new($key, $act, ctx)),+] };
    }
    cx.bind_keys(binds![
        "backspace" => Backspace, "delete" => Delete, "left" => Left, "right" => Right,
        "shift-left" => SelectLeft, "shift-right" => SelectRight, "ctrl-left" => WordLeft,
        "ctrl-right" => WordRight, "ctrl-backspace" => DeleteWordLeft, "ctrl-delete" => DeleteWordRight,
        "ctrl-shift-left" => SelectWordLeft, "ctrl-shift-right" => SelectWordRight,
        "shift-home" => SelectHome, "shift-end" => SelectEnd, "ctrl-a" => SelectAll, "ctrl-v" => Paste,
        "ctrl-c" => Copy, "ctrl-x" => Cut, "home" => Home, "end" => End,
    ]);
}

#[derive(Clone, Debug)]
pub enum InputEvent {
    Changed(SharedString),
}

/// Opt-in metadata for the shared dialog widget. Only numeric fields expose a value.
#[derive(Clone, Copy)]
pub(crate) enum PublicField {
    Label(&'static str),
    Number(&'static str),
}

pub struct TextInput {
    public_field: std::cell::Cell<Option<PublicField>>,
    focus_handle: FocusHandle,
    content: SharedString,
    placeholder: SharedString,
    selected_range: Range<usize>,
    selection_reversed: bool,
    marked_range: Option<Range<usize>>,
    last_layout: Option<ShapedLine>,
    last_bounds: Option<Bounds<Pixels>>,
    is_selecting: bool,
    scroll_x: Pixels,
    /// Masked secret: bullets on screen, no copy/cut, word navigation treats value as one word.
    masked: bool,
}

const BULLET: char = '•';

fn mask(s: &str) -> String {
    std::iter::repeat_n(BULLET, s.chars().count()).collect()
}
fn masked_offset(s: &str, offset: usize) -> usize {
    s.get(..offset).map_or(s.chars().count(), |h| h.chars().count()) * BULLET.len_utf8()
}
fn unmasked_offset(s: &str, offset: usize) -> usize {
    s.char_indices().nth(offset / BULLET.len_utf8()).map_or(s.len(), |(i, _)| i)
}

impl EventEmitter<InputEvent> for TextInput {}

impl TextInput {
    pub fn new(placeholder: impl Into<SharedString>, cx: &mut Context<Self>) -> Self {
        Self {
            public_field: Default::default(),
            focus_handle: cx.focus_handle().tab_stop(true),
            content: SharedString::default(),
            placeholder: placeholder.into(),
            selected_range: 0..0,
            selection_reversed: false,
            marked_range: None,
            last_layout: None,
            last_bounds: None,
            is_selecting: false,
            scroll_x: px(0.),
            masked: false,
        }
    }

    /// Bind the public label of this field for its next render. Masked inputs always stay private.
    pub(crate) fn label_for_render(&self, field: Option<PublicField>) {
        self.public_field.set(field);
    }

    fn accessible_role(&self) -> Option<(&'static str, folo_ui::AccessibleRole)> {
        use folo_ui::AccessibleRole;
        let field = self.public_field.take()?;
        if self.masked {
            return None;
        }
        Some(match field {
            PublicField::Label(name) => (name, AccessibleRole::Edit),
            PublicField::Number(name) => {
                let value = if self.content.len() <= 64
                    && self.content.trim().parse::<f64>().is_ok_and(f64::is_finite)
                {
                    self.content.clone()
                } else if self.content.is_empty() {
                    "".into()
                } else {
                    "Invalid number".into()
                };
                (name, AccessibleRole::Number { value })
            }
        })
    }

    pub fn masked(mut self) -> Self {
        self.masked = true;
        self
    }
    pub fn text(&self) -> SharedString {
        self.content.clone()
    }
    #[cfg(test)]
    pub(crate) fn last_bounds(&self) -> Option<Bounds<Pixels>> {
        self.last_bounds
    }
    #[cfg(test)]
    pub(crate) fn selection(&self) -> Range<usize> {
        self.selected_range.clone()
    }
    fn shown(&self, offset: usize) -> usize {
        if self.masked { masked_offset(&self.content, offset) } else { offset }
    }
    fn unshown(&self, offset: usize) -> usize {
        if self.masked { unmasked_offset(&self.content, offset) } else { offset }
    }

    pub fn set_text(&mut self, text: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.content = text.into();
        (self.selected_range, self.selection_reversed, self.marked_range) =
            (0..self.content.len(), false, None);
        self.changed(cx);
    }

    fn delete_to(&mut self, target: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.select_to(target, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn move_end_or_propagate(&mut self, offset: usize, cx: &mut Context<Self>) {
        if self.content.is_empty() { cx.propagate() } else { self.move_to(offset, cx) }
    }

    fn copy_selection(&self, cx: &mut Context<Self>) -> bool {
        if self.selected_range.is_empty() || self.masked {
            return false;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(
            self.content[self.selected_range.clone()].to_string(),
        ));
        true
    }

    fn on_mouse_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        if event.modifiers.shift {
            self.is_selecting = true;
            self.select_to(self.index_for_mouse_position(event.position), cx);
        } else if event.click_count >= 2 {
            self.is_selecting = false;
            self.move_to(0, cx);
            self.select_to(self.content.len(), cx);
        } else {
            self.is_selecting = true;
            self.move_to(self.index_for_mouse_position(event.position), cx);
        }
    }

    fn on_mouse_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.is_selecting {
            if event.pressed_button == Some(MouseButton::Left) {
                self.select_to(self.index_for_mouse_position(event.position), cx);
            } else {
                self.is_selecting = false;
            }
        }
    }

    fn move_to(&mut self, offset: usize, cx: &mut Context<Self>) {
        (self.selected_range, self.selection_reversed) = (offset..offset, false);
        cx.notify();
    }

    fn cursor_offset(&self) -> usize {
        if self.selection_reversed { self.selected_range.start } else { self.selected_range.end }
    }

    fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
        let (Some(bounds), Some(line)) = (self.last_bounds.as_ref(), self.last_layout.as_ref()) else {
            return 0;
        };
        if self.content.is_empty() || position.y < bounds.top() {
            return 0;
        }
        if position.y > bounds.bottom() {
            return self.content.len();
        }
        self.unshown(line.closest_index_for_x(position.x - bounds.left() + self.scroll_x))
    }

    fn select_to(&mut self, offset: usize, cx: &mut Context<Self>) {
        if self.selection_reversed {
            self.selected_range.start = offset;
        } else {
            self.selected_range.end = offset;
        }
        if self.selected_range.end < self.selected_range.start {
            self.selection_reversed = !self.selection_reversed;
            self.selected_range = self.selected_range.end..self.selected_range.start;
        }
        cx.notify();
    }

    fn offset_to_utf16(&self, offset: usize) -> usize {
        let (mut utf16, mut utf8) = (0, 0);
        for ch in self.content.chars() {
            if utf8 >= offset {
                break;
            }
            utf8 += ch.len_utf8();
            utf16 += ch.len_utf16();
        }
        utf16
    }

    fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        let (a, b) =
            (utf16_to_utf8(&self.content, range_utf16.start), utf16_to_utf8(&self.content, range_utf16.end));
        a.min(b)..a.max(b)
    }

    fn target_range(&self, range_utf16: Option<Range<usize>>) -> Range<usize> {
        range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone())
    }

    fn splice(&mut self, range: &Range<usize>, clean: &str) {
        self.content = (self.content[0..range.start].to_owned() + clean + &self.content[range.end..]).into();
    }

    fn prev_char(&self) -> usize {
        self.content[..self.cursor_offset()].char_indices().next_back().map_or(0, |(i, _)| i)
    }
    fn next_char(&self, offset: usize) -> usize {
        self.content[offset..].chars().next().map_or(self.content.len(), |c| offset + c.len_utf8())
    }

    fn prev_word(&self) -> usize {
        if self.masked {
            return 0;
        }
        let trimmed = self.content[..self.cursor_offset()].trim_end_matches(|c: char| !c.is_alphanumeric());
        trimmed
            .rfind(|c: char| !c.is_alphanumeric())
            .map_or(0, |i| i + trimmed[i..].chars().next().map_or(1, |c| c.len_utf8()))
    }

    fn next_word(&self) -> usize {
        if self.masked {
            return self.content.len();
        }
        let offset = self.cursor_offset();
        let s = &self.content[offset..];
        let skip = s.len() - s.trim_start_matches(|c: char| !c.is_alphanumeric()).len();
        let rest = &s[skip..];
        offset + skip + rest.find(|c: char| !c.is_alphanumeric()).unwrap_or(rest.len())
    }

    fn changed(&mut self, cx: &mut Context<Self>) {
        cx.emit(InputEvent::Changed(self.content.clone()));
        cx.notify();
    }
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        actual_range: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        let range = self.range_from_utf16(&range_utf16);
        actual_range.replace(self.range_to_utf16(&range));
        let text = &self.content[range];
        Some(if self.masked { mask(text) } else { text.to_string() })
    }

    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.range_to_utf16(&self.selected_range),
            reversed: self.selection_reversed,
        })
    }

    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        self.marked_range.as_ref().map(|r| self.range_to_utf16(r))
    }

    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<Self>) {
        self.marked_range = None;
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (range, clean) = (self.target_range(range_utf16), one_line(new_text));
        if range.is_empty() && clean.is_empty() && self.marked_range.is_none() {
            return;
        }
        self.splice(&range, &clean);
        let caret = range.start + clean.len();
        (self.selected_range, self.selection_reversed, self.marked_range) = (caret..caret, false, None);
        self.changed(cx);
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (range, clean) = (self.target_range(range_utf16), one_line(new_text));
        self.splice(&range, &clean);
        self.marked_range = (!clean.is_empty()).then(|| range.start..range.start + clean.len());
        self.selected_range = new_selected_range_utf16
            .as_ref()
            .map(|r| {
                let (a, b) =
                    (one_line_utf16_to_utf8(new_text, r.start), one_line_utf16_to_utf8(new_text, r.end));
                range.start + a.min(b)..range.start + a.max(b)
            })
            .unwrap_or_else(|| range.start + clean.len()..range.start + clean.len());
        self.selection_reversed = false;
        self.changed(cx);
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let (last_layout, range) = (self.last_layout.as_ref()?, self.range_from_utf16(&range_utf16));
        let x = |o: usize| bounds.left() + last_layout.x_for_index(self.shown(o)) - self.scroll_x;
        let (x1, x2) = (x(range.start), x(range.end));
        Some(Bounds::from_corners(point(x1.min(x2), bounds.top()), point(x1.max(x2), bounds.bottom())))
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<usize> {
        let line_point = self.last_bounds?.localize(&point)?;
        if self.content.is_empty() {
            return Some(0);
        }
        Some(self.offset_to_utf16(
            self.unshown(self.last_layout.as_ref()?.index_for_x(line_point.x + self.scroll_x)?),
        ))
    }
}

struct TextElement(Entity<TextInput>);
struct PrepaintState {
    line: Option<ShapedLine>,
    cursor: Option<PaintQuad>,
    selection: Vec<PaintQuad>,
    scroll_x: Pixels,
    text_dx: Pixels,
}

fn follow_caret(scroll: Pixels, caret: Pixels, text_w: Pixels, width: Pixels, margin: Pixels) -> Pixels {
    let mut s = scroll;
    if caret - s > width - margin {
        s = caret - width + margin;
    }
    if caret - s < px(0.) {
        s = caret;
    }
    s.min((text_w - width + margin).max(px(0.))).max(px(0.))
}

impl IntoElement for TextElement {
    type Element = Self;
    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for TextElement {
    type RequestLayoutState = ();
    type PrepaintState = PrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }
    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&folo_ui::InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let mut style = Style::default();
        (style.size.width, style.size.height) = (relative(1.).into(), window.line_height().into());
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&folo_ui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> PrepaintState {
        let (t, input, style) = (theme(cx), self.0.read(cx), window.text_style());
        let content = input.content.clone();
        let selected_range = input.shown(input.selected_range.start)..input.shown(input.selected_range.end);
        let cursor = input.shown(input.cursor_offset());
        let marked_range = input.marked_range.as_ref().map(|r| input.shown(r.start)..input.shown(r.end));
        let (display_text, color) = if content.is_empty() {
            (input.placeholder.clone(), t.text_tertiary)
        } else if input.masked {
            (mask(&content).into(), style.color)
        } else {
            (content, style.color)
        };
        let run = TextRun {
            len: display_text.len(),
            font: style.font(),
            color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let runs = match marked_range {
            Some(m) => [
                TextRun { len: m.start, ..run.clone() },
                TextRun {
                    len: m.end - m.start,
                    underline: Some(UnderlineStyle {
                        color: Some(run.color),
                        thickness: px(1.0),
                        wavy: false,
                    }),
                    ..run.clone()
                },
                TextRun { len: display_text.len() - m.end, ..run },
            ]
            .into_iter()
            .filter(|r| r.len > 0)
            .collect(),
            None => vec![run],
        };
        let font_size = style.font_size.to_pixels(window.rem_size());
        let line = window.text_system().shape_line(display_text, font_size, &runs, None);
        let empty = input.content.is_empty();
        let caret_x = if empty { px(0.) } else { line.x_for_index(cursor) };
        let scroll_x = if empty {
            px(0.)
        } else {
            follow_caret(input.scroll_x, caret_x, line.width, bounds.size.width, px(8.))
        };
        let (line_h, focused) = (window.line_height(), input.focus_handle.is_focused(window));
        let caret_h = (font_size * 1.25).min(line_h);
        let caret_top = bounds.top() + (line_h - caret_h) / 2.;
        let (selection, cursor) = if selected_range.is_empty() || empty || !focused {
            (
                Vec::new(),
                Some(fill(
                    Bounds::new(point(bounds.left() + caret_x - scroll_x, caret_top), size(px(1.5), caret_h)),
                    t.accent_fill(),
                )),
            )
        } else {
            let quads = line
                .selection_spans(selected_range)
                .into_iter()
                .map(|(x1, x2)| {
                    fill(
                        Bounds::from_corners(
                            point(bounds.left() + x1.min(x2) - scroll_x, caret_top),
                            point(bounds.left() + x1.max(x2) - scroll_x, caret_top + caret_h),
                        ),
                        alpha(t.accent_fill(), 0.28),
                    )
                })
                .collect();
            (quads, None)
        };
        PrepaintState {
            line: Some(line),
            cursor,
            selection,
            scroll_x,
            text_dx: if empty { px(4.) } else { px(0.) },
        }
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&folo_ui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        prepaint: &mut PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus_handle = self.0.read(cx).focus_handle.clone();
        window.handle_input(&focus_handle, ElementInputHandler::new(bounds, self.0.clone()), cx);
        let (line, scroll_x, selection) =
            (prepaint.line.take().unwrap(), prepaint.scroll_x, std::mem::take(&mut prepaint.selection));
        let cursor = focus_handle.is_focused(window).then(|| prepaint.cursor.take()).flatten();
        window.with_content_mask(Some(folo_ui::ContentMask { bounds }), |window| {
            for quad in selection {
                window.paint_quad(quad);
            }
            line.paint(
                point(bounds.origin.x - scroll_x + prepaint.text_dx, bounds.origin.y),
                window.line_height(),
                window,
                cx,
            )
            .unwrap();
            if let Some(cursor) = cursor {
                window.paint_quad(cursor);
            }
        });
        self.0.update(cx, |input, _| {
            (input.last_layout, input.last_bounds, input.scroll_x) = (Some(line), Some(bounds), scroll_x)
        });
    }
}

impl Render for TextInput {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        macro_rules! on_actions {
            ($el:expr; $( $act:ty => |$this:ident, $w:pat, $cx:ident| $body:expr ),+ $(,)?) => {
                $el $( .on_action(cx.listener(|$this, _: &$act, $w, $cx| { $body })) )+
            };
        }
        let mut field = div()
            .flex()
            .flex_1()
            .min_w_0()
            .overflow_hidden()
            .key_context("TextInput")
            .track_focus(&self.focus_handle(cx))
            .cursor(CursorStyle::IBeam);
        if let Some((name, role)) = self.accessible_role() {
            let editable = matches!(role, folo_ui::AccessibleRole::Number { .. });
            field = field.accessible(name, role).when(editable, |d| {
                d.on_accessible_value(cx.listener(|this, v, _, cx| {
                    if !this.masked
                        && let folo_ui::AccessibleValue::Number(text) = v
                    {
                        this.set_text(text.clone(), cx);
                    }
                }))
            });
        }
        on_actions!(
            field;
            Backspace => |t, w, cx| t.delete_to(t.prev_char(), w, cx),
            Delete => |t, w, cx| t.delete_to(t.next_char(t.cursor_offset()), w, cx),
            Left => |t, _, cx| t.move_to(if t.selected_range.is_empty() { t.prev_char() } else { t.selected_range.start }, cx),
            Right => |t, _, cx| t.move_to(if t.selected_range.is_empty() { t.next_char(t.selected_range.end) } else { t.selected_range.end }, cx),
            WordLeft => |t, _, cx| t.move_to(t.prev_word(), cx),
            WordRight => |t, _, cx| t.move_to(t.next_word(), cx),
            DeleteWordLeft => |t, w, cx| t.delete_to(t.prev_word(), w, cx),
            DeleteWordRight => |t, w, cx| t.delete_to(t.next_word(), w, cx),
            SelectWordLeft => |t, _, cx| t.select_to(t.prev_word(), cx),
            SelectWordRight => |t, _, cx| t.select_to(t.next_word(), cx),
            SelectHome => |t, _, cx| t.select_to(0, cx),
            SelectEnd => |t, _, cx| t.select_to(t.content.len(), cx),
            SelectLeft => |t, _, cx| t.select_to(t.prev_char(), cx),
            SelectRight => |t, _, cx| t.select_to(t.next_char(t.cursor_offset()), cx),
            SelectAll => |t, _, cx| { t.move_to(0, cx); t.select_to(t.content.len(), cx); },
            Home => |t, _, cx| t.move_end_or_propagate(0, cx),
            End => |t, _, cx| t.move_end_or_propagate(t.content.len(), cx),
            Paste => |t, w, cx| if let Some(text) = cx.read_from_clipboard().and_then(|i| i.text()) { t.replace_text_in_range(None, &one_line(&text), w, cx); },
            Cut => |t, w, cx| if t.copy_selection(cx) { t.replace_text_in_range(None, "", w, cx); },
            Copy => |t, _, cx| { t.copy_selection(cx); },
        )
        .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
        .on_mouse_up(MouseButton::Left, cx.listener(|t, _: &MouseUpEvent, _, _| t.is_selecting = false))
        .on_mouse_up_out(MouseButton::Left, cx.listener(|t, _: &MouseUpEvent, _, _| t.is_selecting = false))
        .on_mouse_move(cx.listener(Self::on_mouse_move))
        .child(TextElement(cx.entity()))
    }
}

impl Focusable for TextInput {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

fn one_line(s: &str) -> String {
    s.replace("\r\n", " ")
        .chars()
        .filter_map(|c| match c {
            '\r' | '\n' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

fn one_line_utf16_to_utf8(raw: &str, offset: usize) -> usize {
    let (mut raw_utf16, mut clean_utf8, mut chars) = (0, 0, raw.chars().peekable());
    while let Some(ch) = chars.next() {
        if raw_utf16 >= offset {
            break;
        }
        if ch == '\r' && chars.peek() == Some(&'\n') {
            chars.next();
            raw_utf16 += 2;
            clean_utf8 += 1;
        } else if matches!(ch, '\r' | '\n' | '\t') {
            raw_utf16 += 1;
            clean_utf8 += 1;
        } else if ch.is_control() {
            raw_utf16 += ch.len_utf16();
        } else {
            raw_utf16 += ch.len_utf16();
            clean_utf8 += ch.len_utf8();
        }
    }
    clean_utf8
}

fn utf16_to_utf8(s: &str, offset: usize) -> usize {
    let (mut utf8, mut utf16) = (0, 0);
    for ch in s.chars() {
        if utf16 >= offset {
            break;
        }
        utf16 += ch.len_utf16();
        utf8 += ch.len_utf8();
    }
    utf8
}

#[cfg(test)]
mod tests {
    use super::{follow_caret, mask, masked_offset, one_line, unmasked_offset, utf16_to_utf8};

    #[test]
    fn numeric_accessibility_is_opt_in_and_never_echoes_private_or_masked_text() {
        use super::{PublicField, TextInput};
        use folo_ui::{AccessibleRole, AppContext, HeadlessApp};
        HeadlessApp::new(Default::default()).update(|cx| {
            let entity = cx.new(|cx| TextInput::new("100", cx));
            entity.update(cx, |field, cx| {
                field.set_text("123", cx);
                assert!(field.accessible_role().is_none());
                field.label_for_render(Some(PublicField::Label("Run name")));
                assert_eq!(field.accessible_role(), Some(("Run name", AccessibleRole::Edit)));
                let numeric = Some(PublicField::Number("Epochs"));
                field.label_for_render(numeric);
                assert_eq!(
                    field.accessible_role(),
                    Some(("Epochs", AccessibleRole::Number { value: "123".into() }))
                );
                assert!(field.accessible_role().is_none());
                field.set_text("private text", cx);
                field.label_for_render(numeric);
                assert_eq!(
                    field.accessible_role(),
                    Some(("Epochs", AccessibleRole::Number { value: "Invalid number".into() }))
                );
                field.set_text("123", cx);
                field.masked = true;
                field.label_for_render(numeric);
                assert!(field.accessible_role().is_none());
            });
        });
    }

    #[test]
    fn pasted_text_becomes_one_line_without_control_characters() {
        assert_eq!(one_line("http://127.0.0.1:18101\r\n"), "http://127.0.0.1:18101 ");
        assert_eq!(one_line("a\r\nb\nc\rd\te"), "a b c d e");
        assert_eq!(
            (one_line("x\u{0}\u{7f}\u{1b}y").as_str(), one_line("名前 🐟").as_str()),
            ("xy", "名前 🐟")
        );
    }

    #[test]
    fn a_masked_field_maps_offsets_between_text_and_bullets() {
        let s = "ab中d😀";
        assert_eq!((mask(s).as_str(), mask("").as_str()), ("•••••", ""));
        for (n, b) in s.char_indices().map(|(i, _)| i).chain([s.len()]).enumerate() {
            let shown = masked_offset(s, b);
            assert!(
                shown == n * '•'.len_utf8()
                    && mask(s).is_char_boundary(shown)
                    && unmasked_offset(s, shown) == b
            );
        }
        assert_eq!((unmasked_offset(s, 7), unmasked_offset(s, 99)), (2, s.len()));
    }

    #[test]
    fn caret_stays_in_view() {
        use folo_ui::px;
        assert_eq!(follow_caret(px(0.), px(300.), px(300.), px(200.), px(8.)), px(108.));
        assert_eq!(follow_caret(px(108.), px(0.), px(300.), px(200.), px(8.)), px(0.));
        assert_eq!(follow_caret(px(40.), px(50.), px(60.), px(200.), px(8.)), px(0.));
    }

    #[test]
    fn utf16_offsets_land_on_char_boundaries() {
        let s = "ab中d";
        assert_eq!(
            (utf16_to_utf8(s, 0), utf16_to_utf8(s, 2), utf16_to_utf8(s, 3), utf16_to_utf8(s, 99)),
            (0, 2, 5, s.len())
        );
        let start = 2 + utf16_to_utf8("中", 1);
        assert!("ab中".is_char_boundary(start) && start == 5 && utf16_to_utf8("😀x", 2) == 4);
    }
}
