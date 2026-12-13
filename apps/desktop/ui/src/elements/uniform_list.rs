// Adapted from GPUI (Apache-2.0): crates/gpui/src/elements/uniform_list.rs (measure, visible range, scroll_to_item)
//! `uniform_list`: a virtual list of equal-height rows that renders only the visible range, with
//! `UniformListScrollHandle` and `ScrollStrategy`. Owner tag: `"elements"`.

use std::{cell::RefCell, ops::Range, rc::Rc};

use super::impl_interactive_element;
use crate::{
    AnyElement, App, AvailableSpace, Bounds, ContentMask, Edges, ElementId, Hitbox, Interactivity,
    IntoElement, IsZero, Overflow, Pixels, ScrollHandle, Size, Window, element::impl_simple_element, point,
    size, window::MeasureKey,
};

/// A list of `item_count` rows; `f` renders the rows in a range.
pub fn uniform_list<R: IntoElement>(
    id: impl Into<ElementId>,
    item_count: usize,
    f: impl 'static + Fn(Range<usize>, &mut Window, &mut App) -> Vec<R>,
) -> UniformList {
    let mut interactivity = Interactivity { element_id: Some(id.into()), ..Default::default() };
    interactivity.base_style.overflow.y = Some(Overflow::Scroll);
    UniformList {
        item_count,
        render_items: Box::new(move |range, out, window, cx| {
            for item in f(range, window, cx) {
                out(item.into_any_element());
            }
        }),
        interactivity,
        scroll_handle: None,
    }
}

pub(crate) type RenderItems = Box<dyn Fn(Range<usize>, &mut dyn FnMut(AnyElement), &mut Window, &mut App)>;

/// The list element.
pub struct UniformList {
    pub(crate) item_count: usize,
    pub(crate) render_items: RenderItems,
    pub(crate) interactivity: Interactivity,
    pub(crate) scroll_handle: Option<UniformListScrollHandle>,
}

/// What `UniformList::request_layout` keeps.
pub struct UniformListFrameState {
    pub(crate) item_height: Pixels,
    pub(crate) items: Vec<AnyElement>,
}

/// Where `scroll_to_item` puts the item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScrollStrategy {
    /// At the top (or as close as possible).
    #[default]
    Top,
    /// In the centre.
    Center,
    /// At the bottom.
    Bottom,
}

/// The state behind a `UniformListScrollHandle`.
#[derive(Debug, Default)]
pub struct UniformListScrollState {
    /// The underlying scroll handle.
    pub base_handle: ScrollHandle,
    /// A scroll-to request for the next frame.
    pub deferred_scroll_to_item: Option<(usize, ScrollStrategy)>,
    /// The last row height.
    pub last_item_height: Option<Pixels>,
}

/// A handle to a `uniform_list`'s scroll state.
#[derive(Clone, Debug, Default)]
pub struct UniformListScrollHandle(pub Rc<RefCell<UniformListScrollState>>);

impl UniformListScrollHandle {
    /// A new handle.
    pub fn new() -> Self {
        Self::default()
    }
    /// Scrolls row `ix` into view with `strategy` at the next frame.
    pub fn scroll_to_item(&self, ix: usize, strategy: ScrollStrategy) {
        self.0.borrow_mut().deferred_scroll_to_item = Some((ix, strategy));
    }
}

impl UniformList {
    /// Reports to (and takes scroll requests from) `handle`.
    pub fn track_scroll(mut self, handle: UniformListScrollHandle) -> Self {
        self.interactivity.tracked_scroll_handle = Some(handle.0.borrow().base_handle.clone());
        self.scroll_handle = Some(handle);
        self
    }

    fn measure_item(&self, list_width: Option<Pixels>, window: &mut Window, cx: &mut App) -> Size<Pixels> {
        if self.item_count == 0 {
            return Size::default();
        }
        let mut last = None;
        (self.render_items)(0..1, &mut |item| last = Some(item), window, cx);
        let Some(mut item) = last else { return Size::default() };
        let available = size(
            list_width.map_or(AvailableSpace::MinContent, AvailableSpace::Definite),
            AvailableSpace::MinContent,
        );
        item.layout_as_root(available, window, cx)
    }
}

impl_interactive_element!(UniformList);

impl_simple_element!(
    for () UniformList,
    state = (UniformListFrameState, Option<Hitbox>),
    id(this) => this.interactivity.element_id.clone(),
    request_layout(this, gid, window, cx) => {
        let max_items = this.item_count;
        let item_size = this.measure_item(None, window, cx);
        let key = MeasureKey::UniformList {
            item_count: max_items,
            width_bits: item_size.width.0.to_bits(),
            height_bits: item_size.height.0.to_bits(),
        };
        let layout_id = this.interactivity.request_layout_ref(gid, None, window, cx, |style, window, _| {
            window.request_keyed_measured_layout(style, key, || {}, move |known, avail, _, _| {
                let desired_h = item_size.height * max_items as f32;
                let width = known.width.unwrap_or(match avail.width {
                    AvailableSpace::Definite(w) => w,
                    _ => item_size.width,
                });
                let height = match avail.height {
                    AvailableSpace::Definite(h) => desired_h.min(h),
                    _ => desired_h,
                };
                size(width, height)
            })
        });
        (layout_id, UniformListFrameState { item_height: item_size.height, items: Vec::new() })
    },
    prepaint(this, gid, bounds, frame_state, window, cx) => {
        let (border, padding) = this.interactivity.with_prepaint_style(gid, window, |style, w| {
            (style.border_widths.to_pixels(w.rem_size()), style.padding.to_pixels(bounds.size.into(), w.rem_size()))
        });
        let sub = |a: Pixels, b: Pixels, c: Pixels| (a - b - c).max(Pixels::ZERO);
        let inner_size = size(sub(bounds.size.width, border.left, border.right), sub(bounds.size.height, border.top, border.bottom));
        let padded_bounds = Bounds::new(
            bounds.origin + point(border.left + padding.left, border.top + padding.top),
            size(sub(inner_size.width, padding.left, padding.right), sub(inner_size.height, padding.top, padding.bottom)),
        );
        let item_height = frame_state.item_height;
        let has_rows = this.item_count > 0 && item_height > Pixels::ZERO;
        let items_height = item_height * this.item_count as f32;
        let content_height = items_height + padding.top + padding.bottom;
        let content_size = size(padded_bounds.size.width, if has_rows { items_height } else { Pixels::ZERO });
        let shared_scroll = this.interactivity.scroll_offset.clone().expect("a uniform list scrolls (overflow-y: scroll)");
        let deferred_scroll = this.scroll_handle.as_ref().and_then(|h| {
            let mut s = h.0.borrow_mut();
            s.last_item_height = Some(item_height);
            s.deferred_scroll_to_item.take()
        });
        let (item_count, render_items, items) = (this.item_count, &this.render_items, &mut frame_state.items);
        let hitbox = this.interactivity.prepaint(gid, None, bounds, content_size, window, cx, |_, mut scroll_offset, hitbox, window, cx| {
            if !has_rows { return hitbox; }
            let list_height = inner_size.height;
            let min_scroll = (list_height - content_height).min(Pixels::ZERO);
            if !scroll_offset.y.is_zero() && scroll_offset.y < min_scroll {
                shared_scroll.borrow_mut().y = min_scroll;
                scroll_offset.y = min_scroll;
            }
            if let Some((ix, strategy)) = deferred_scroll {
                let mut offset = shared_scroll.borrow_mut();
                let geom = ListGeometry { item_height, padding, list_height, content_height };
                offset.y = geom.scroll_to_item(ix.min(item_count - 1), strategy, offset.y).clamp(min_scroll, Pixels::ZERO);
                scroll_offset = *offset;
            }
            let last = ((list_height - scroll_offset.y - padding.top) / item_height).ceil().max(0.).min(item_count as f32) as usize;
            let first = ((-(scroll_offset.y + padding.top) / item_height).floor().max(0.) as usize).min(last);
            let visible = first..last;
            let max_visible = visible.len();
            if items.capacity() == 0 { *items = window.take_element_scratch(); } else { items.clear(); }
            render_items(visible.clone(), &mut |item| { if items.len() < max_visible { items.push(item); } }, window, cx);
            window.with_content_mask(Some(ContentMask { bounds }), |window| {
                let avail = size(AvailableSpace::Definite(padded_bounds.size.width), AvailableSpace::Definite(item_height));
                for (item, ix) in items.iter_mut().zip(visible) {
                    let origin = padded_bounds.origin + point(scroll_offset.x, item_height * ix as f32 + scroll_offset.y);
                    item.layout_as_root(avail, window, cx);
                    item.prepaint_at(origin, window, cx);
                }
            });
            hitbox
        });
        if has_rows {
            let list_max = (content_height - inner_size.height).max(Pixels::ZERO);
            if list_max.0.is_finite() {
                this.interactivity.scroll_max.height = this.interactivity.scroll_max.height.min(list_max);
                if let Some(h) = this.interactivity.tracked_scroll_handle.as_ref() {
                    let mut s = h.0.borrow_mut();
                    s.max_offset.height = s.max_offset.height.min(list_max);
                }
            }
        }
        hitbox
    },
    paint(this, gid, bounds, frame_state, hitbox, window, cx) => {
        let items = &mut frame_state.items;
        this.interactivity.paint(gid, None, bounds, hitbox.as_ref(), window, cx, |_, w, cx| {
            for item in items.iter_mut() { item.paint(w, cx); }
        });
        if items.capacity() > 0 { window.return_element_scratch(std::mem::take(items)); }
    }
);

/// A list's vertical geometry for `scroll_to_item`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListGeometry {
    pub(crate) item_height: Pixels,
    pub(crate) padding: Edges<Pixels>,
    pub(crate) list_height: Pixels,
    pub(crate) content_height: Pixels,
}

impl ListGeometry {
    pub(crate) fn scroll_to_item(&self, ix: usize, strategy: ScrollStrategy, offset_y: Pixels) -> Pixels {
        let Self { item_height, padding, list_height, content_height } = *self;
        let item_top = item_height * ix as f32 + padding.top;
        let item_bottom = item_top + item_height;
        let scroll_top = -offset_y;
        let (mut offset_y, mut scrolled) = (offset_y, false);
        if item_top < scroll_top + padding.top {
            scrolled = true;
            offset_y = -item_top + padding.top;
        } else if item_bottom > scroll_top + list_height - padding.bottom {
            scrolled = true;
            offset_y = -(item_bottom - list_height) - padding.bottom;
        }
        if scrolled && (item_top < scroll_top || item_bottom > scroll_top + list_height) {
            let max_scroll = content_height - list_height;
            let target = match strategy {
                ScrollStrategy::Top => item_top,
                ScrollStrategy::Center => item_top + item_height / 2.0 - list_height / 2.0,
                ScrollStrategy::Bottom => item_bottom - list_height,
            };
            offset_y = -target.max(Pixels::ZERO).min(max_scroll).max(Pixels::ZERO);
        }
        offset_y
    }
}
