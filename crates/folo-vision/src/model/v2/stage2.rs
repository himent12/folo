//! Backbone P2/4 stage (`backbone.stage2`) wrapper supporting both current `spec: 3` (`FoloBlock`) and legacy
//! `spec: 2` (`ModuleList<WsQARepConv3x3>`) `.folo` files.

use folo_core::Tensor;
use folo_nn::{Forward, Module, ModuleList, Result};

use super::blocks::{FoloBlock, WsQARepConv3x3};
use crate::model::blocks::Fuse;

/// Backbone P2/4 stage (`backbone.stage2`): [`FoloBlock`] on current `spec: 3` models, or the legacy
/// `ModuleList<WsQARepConv3x3>` chain when loading pre-compaction `spec: 2` `.folo` files.
pub enum Stage2V2 {
    /// Current compact `spec: 3`: `FoloBlock(c1 → c1, stage2_m, c_mid = c1 / 2)`.
    Folo(Box<FoloBlock>),
    /// Legacy `spec: 2`: `stage2_m` sequential `WS-QARepConv3x3(c1 → c1)` layers.
    RepList(ModuleList<WsQARepConv3x3>),
}

impl Stage2V2 {
    /// Forward pass through `backbone.stage2`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Stage2V2::Folo(fb) => fb.forward(x),
            Stage2V2::RepList(list) => {
                let mut y = x.clone();
                for rep in list.iter() {
                    y = rep.forward(&y)?;
                }
                Ok(y)
            }
        }
    }

    /// Borrow the underlying `WS-QARepConv3x3` list (regardless of spec).
    pub fn reps(&self) -> &[WsQARepConv3x3] {
        match self {
            Stage2V2::Folo(fb) => fb.reps.items(),
            Stage2V2::RepList(list) => list.items(),
        }
    }
}

impl Module for Stage2V2 {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Stage2V2::Folo(fb) => fb.visit_children(f),
            Stage2V2::RepList(list) => list.visit_children(f),
        }
    }
}

impl Fuse for Stage2V2 {
    fn fuse_(&mut self) -> Result<()> {
        match self {
            Stage2V2::Folo(fb) => fb.fuse_(),
            Stage2V2::RepList(list) => list.fuse_(),
        }
    }
}
