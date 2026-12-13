//! The UI-thread half of accessibility. Click listeners live for one frame, never in COM.
use crate::{
    AccessibleRole, AccessibleValue, App, Bounds, ClickEvent, FocusHandle, FocusId, Hitbox, HitboxBehavior,
    HitboxId, Pixels, Window,
    interactive::{AccessibleControl, ClickListener, ValueListener},
};

pub(crate) struct Control {
    pub(crate) id: u64,
    pub(crate) focus: FocusId,
    pub(crate) name: &'static str,
    pub(crate) role: AccessibleRole,
    pub(crate) bounds: Bounds<Pixels>,
    pub(crate) click: Option<ClickListener>,
    pub(crate) setter: Option<ValueListener>,
    tab_index: isize,
    tab_slot: usize,
    hitbox: HitboxId,
}

impl Control {
    pub(crate) fn enabled(&self) -> bool {
        match self.role {
            AccessibleRole::Button
            | AccessibleRole::StatusButton { .. }
            | AccessibleRole::IndexedButton { .. }
            | AccessibleRole::Link { .. }
            | AccessibleRole::StatusLink { .. }
            | AccessibleRole::Toggle { .. } => self.click.is_some(),
            AccessibleRole::ComboBox { enabled, .. } | AccessibleRole::Choice { enabled, .. } => enabled,
            _ => true,
        }
    }
}

#[derive(Clone)]
pub(crate) enum Request {
    Snapshot,
    Focus(u64),
    Activate(u64),
    Expand(u64, bool),
    SetValue(u64, AccessibleValue),
}

impl Window {
    /// Invalidate retained native control identities when the view reuses focus keys for
    /// different data. The scope is local to this frame and never exported to clients.
    pub fn set_accessibility_scope(&mut self, scope: u64) {
        self.next_frame.control_scope = scope;
    }

    pub(crate) fn record_control(
        &mut self,
        hitbox: &Hitbox,
        handle: &FocusHandle,
        control: AccessibleControl,
        clicks: &[ClickListener],
    ) {
        let AccessibleControl { name, role, setter } = control;
        if !self.accessibility_requested()
            || self.element_opacity <= 0.0
            || name.is_empty()
            || clicks.len() > 1
        {
            return;
        }
        let bounds = hitbox
            .bounds
            .intersect(&hitbox.content_mask.bounds)
            .intersect(&Bounds::new(Default::default(), self.viewport_size));
        if bounds.is_empty() {
            return;
        }
        let frame = &mut self.next_frame;
        let Some(stop) = frame.dispatch_tree.tab_stops.last() else { return };
        if stop.focus_id != handle.id || !stop.tab_stop {
            return;
        }
        frame.controls.push(Control {
            id: 0,
            focus: handle.id,
            name,
            role,
            setter,
            bounds,
            click: clicks.first().cloned(),
            tab_index: stop.tab_index,
            tab_slot: frame.dispatch_tree.tab_stops.len() - 1,
            hitbox: hitbox.id,
        });
    }

    pub(super) fn publish_controls(&mut self) {
        if let Some(bridge) = self.platform_window.accessibility()
            && bridge.listening()
        {
            let frame = &mut self.rendered_frame;
            // Only do hit testing and ordering after a client asks for the tree. As in Tab
            // traversal the last registration wins. Overlay scrims block the clipped center.
            frame.controls.retain(|c| {
                let center = c.bounds.center();
                frame.dispatch_tree.tab_stop_last_index.get(&c.focus) == Some(&c.tab_slot)
                    && !frame
                        .hitboxes
                        .iter()
                        .rev()
                        .take_while(|h| h.id > c.hitbox)
                        .any(|h| h.behavior != HitboxBehavior::Normal && h.clipped.contains(&center))
            });
            frame.controls.sort_unstable_by_key(|c| (c.tab_index, c.tab_slot));
            bridge.publish(&mut frame.controls, frame.control_scope, self.focus, self.scale_factor);
        }
    }

    pub(super) fn accessibility_request(&mut self, request: Request, cx: &mut App) {
        if self.removed {
            return;
        }
        let id = match &request {
            // The first client opts the view into producing dynamic metadata.
            Request::Snapshot => {
                self.draw(cx);
                return;
            }
            Request::Focus(id)
            | Request::Activate(id)
            | Request::Expand(id, _)
            | Request::SetValue(id, _) => *id,
        };
        // As with keyboard dispatch, flush invalidations before resolving the target. Never
        // route through the current focus, a screen coordinate, or a previous frame's listener.
        if self.dirty.get() {
            self.draw(cx);
        }
        let Some(control) = self.rendered_frame.controls.iter().find(|c| c.id == id && id != 0) else {
            return;
        };
        if !control.enabled() && !matches!(request, Request::Focus(_)) {
            return;
        }
        match request {
            Request::SetValue(_, value) => {
                // Revalidate the current range after a redraw, before calling the current listener.
                let valid = match (&control.role, &value) {
                    (AccessibleRole::Number { .. }, AccessibleValue::Number(_)) => true,
                    (AccessibleRole::Slider { min, max, .. }, AccessibleValue::Range(x)) => {
                        (min..=max).contains(&x)
                    }
                    _ => false,
                };
                if valid && let Some(set) = control.setter.clone() {
                    set(&value, self, cx);
                }
            }
            Request::Expand(_, target) if !matches!(control.role, AccessibleRole::ComboBox { expanded, .. } if expanded != target) =>
                {}
            Request::Focus(_) | Request::Activate(_) | Request::Expand(..) => {
                let (focus, bounds, click) = (control.focus, control.bounds, control.click.clone());
                self.focus_id(focus);
                if !matches!(request, Request::Focus(_))
                    && let Some(click) = click
                {
                    let propagate = std::mem::replace(&mut cx.propagate_event, true);
                    click(&ClickEvent::Accessibility(bounds), self, cx);
                    cx.propagate_event = propagate;
                }
            }
            Request::Snapshot => {}
        }
    }
}
