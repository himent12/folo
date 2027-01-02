//! Views as elements: `AnyView` (an entity plus its render function) and `Entity<V: Render>` as a child.
//! Owner tag: `"elements"`.

use crate::{AnyElement, AnyEntity, App, ElementId, Entity, EntityId, IntoElement, Render, Window};

crate::pub_structs! {
    /// A type-erased view: the entity and the function that renders it.
    #[derive(Clone)] pub struct AnyView { pub(crate) entity: AnyEntity, pub(crate) render: fn(&AnyView, &mut Window, &mut App) -> AnyElement, }
}

impl AnyView {
    crate::impl_fns! {
        /// The view's entity id.
        pub fn entity_id(&self) -> EntityId => self.entity.entity_id();
        /// The typed entity, if the view is a `T`.
        pub fn downcast[T: 'static](self) -> Result<Entity<T>, Self> => self.entity.downcast::<T>().map_err(|entity| Self { entity, render: self.render });
    }
}

impl<V: Render> From<Entity<V>> for AnyView {
    crate::impl_fns! { fn from(value: Entity<V>) -> Self => Self { entity: value.into_any(), render: render_view::<V> }; }
}

crate::impl_fns! { fn render_view[V: Render](view: &AnyView, window: &mut Window, cx: &mut App) -> AnyElement => { let view = view.clone().downcast::<V>().unwrap_or_else(|_| panic!("AnyView of the wrong type")); let start = std::time::Instant::now(); let element = view.update(cx, |view, cx| view.render(window, cx).into_any_element()); let micros = start.elapsed().as_micros().min(u128::from(u32::MAX)) as u32; window.frame_times.render_us = window.frame_times.render_us.saturating_add(micros); crate::app::trace::first_render(); element }; }

crate::element::impl_simple_element!(
    for () AnyView,
    state = (Option<AnyElement>, ()),
    id(this) => Some(ElementId::View(this.entity_id())),
    request_layout(this, _, window, cx) => {
        let mut el = (this.render)(this, window, cx);
        (el.request_layout(window, cx), Some(el))
    },
    prepaint(_this, _, _, el, window, cx) => if let Some(el) = el { el.prepaint(window, cx); },
    paint(_this, _, _, el, _, window, cx) => if let Some(el) = el { el.paint(window, cx); }
);
