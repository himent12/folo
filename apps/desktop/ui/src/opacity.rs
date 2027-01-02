//! Opacity groups: an opacity that can change after paint without repainting the UI (the breathing status
//! dot, fades, shimmers: `AnimationExt::with_opacity_animation`). Owner tag: `"window"`.
//!
//! A group's content is painted at base colours (element opacity 1) and its primitive spans recorded.
//! `seal_opacity_groups` stores the base copies and writes faded primitives; later factor changes re-fade
//! from the base copies (`apply_opacity_groups`). Exactness: a group's opacity is `(parent * outer) * factor`,
//! multiplying in the same order as paint-time element opacity.

use crate::{Primitive, Scene};

/// One opacity group of a scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpacityGroup {
    /// Enclosing group, if nested.
    pub parent: Option<u32>,
    /// Element opacity where this group started (1 for nested groups).
    pub outer: f32,
    /// Animated factor.
    pub factor: f32,
}

/// A span of the scene's primitives painted inside its innermost group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupSpan {
    pub(crate) start: u32,
    pub(crate) end: u32,
    pub(crate) group: u32,
}

impl Scene {
    crate::impl_fns! {
        /// Adds a group and returns its index.
        pub(crate) fn push_opacity_group(&mut self, parent: Option<u32>, outer: f32, factor: f32) -> u32 => { self.opacity_groups.push(OpacityGroup { parent, outer, factor }); self.opacity_groups.len() as u32 - 1 };
        /// The effective opacity of `group`: its factor times its parents'.
        pub fn group_opacity(&self, group: u32) -> f32 => { let g = self.opacity_groups[group as usize]; g.parent.map_or(1.0, |p| self.group_opacity(p)) * g.outer * g.factor };
        /// Sets a group's factor (applied on the next `apply_opacity_groups`).
        pub(crate) fn set_group_factor(&mut self, group: u32, factor: f32) => self.opacity_groups[group as usize].factor = factor;
    }

    /// Records that `start..self.primitives.len()` belongs to `group` (skipped if empty).
    pub(crate) fn push_group_span(&mut self, group: u32, start: usize) {
        let end = self.primitives.len();
        if end > start {
            self.group_spans.push(GroupSpan { start: start as u32, end: end as u32, group });
        }
    }

    /// After paint: snapshots grouped primitives at their base colours and fades them.
    pub(crate) fn seal_opacity_groups(&mut self) {
        self.group_base.clear();
        for span in &self.group_spans {
            self.group_base.extend_from_slice(&self.primitives[span.start as usize..span.end as usize]);
        }
        self.apply_opacity_groups();
    }

    /// Fades every grouped primitive from its base copy by its group's current opacity.
    pub(crate) fn apply_opacity_groups(&mut self) {
        if self.group_spans.is_empty() {
            return;
        }
        let mut opacity = Vec::with_capacity(self.opacity_groups.len());
        for g in &self.opacity_groups {
            // Parents precede children (groups are pushed on entry).
            opacity.push(g.parent.map_or(1.0, |p| opacity[p as usize]) * g.outer * g.factor);
        }
        let mut base = self.group_base.iter();
        for span in &self.group_spans {
            let factor = opacity[span.group as usize];
            for dst in &mut self.primitives[span.start as usize..span.end as usize] {
                fade(dst, base.next().expect("a base copy per grouped primitive"), factor);
            }
        }
    }
}

fn fade(dst: &mut Primitive, base: &Primitive, factor: f32) {
    dst.clone_from(base);
    match dst {
        Primitive::Quad(q) => {
            q.background = q.background.opacity(factor);
            q.border_color = q.border_color.opacity(factor);
        }
        Primitive::Shadow(s) => s.color = s.color.opacity(factor),
        Primitive::MonoSprite(s) => s.color = s.color.opacity(factor),
        Primitive::ColorSprite(s) => s.opacity *= factor,
        Primitive::Image(i) => i.opacity *= factor,
        Primitive::Path(p) => p.paint = p.paint.opacity(factor),
        Primitive::Underline(u) => u.color = u.color.opacity(factor),
    }
}
