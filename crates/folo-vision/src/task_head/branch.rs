//! The head branch that predicts a few numbers per anchor next to the detection head.

use folo_core::Tensor;
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Module, Result};

use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::head::{LEVELS, branch_modes, run_branches};

/// One pyramid level of an [`AnchorBranch`]. Tensor names: `conv0.*`, `conv1.*`, `out.{weight, bias}`.
pub struct AnchorLevel {
    /// `Conv(c → hidden, 3)`.
    pub conv0: ConvBnAct,
    /// `Conv(hidden → hidden, 3)`.
    pub conv1: ConvBnAct,
    /// `Conv2d(hidden → outputs, 1)` with bias.
    pub out: Conv2d,
}

impl_module_children!(AnchorLevel => conv0, conv1, out);
impl_fuse!(AnchorLevel => conv0, conv1);

/// `outputs` numbers per anchor from the P3, P4 and P5 neck features, in the detection head's anchor order.
/// Tensor names: `p3.*`, `p4.*`, `p5.*`.
pub struct AnchorBranch {
    /// The levels P3, P4 and P5.
    pub levels: [AnchorLevel; 3],
    outputs: usize,
}

impl AnchorBranch {
    /// A branch over neck features of `channels` channels. The hidden width is `max(C_P3 / 4, outputs)`, as in
    /// YOLO's mask and keypoint branches.
    pub(crate) fn new(channels: [usize; 3], outputs: usize, init: &mut Init) -> Self {
        let hidden = (channels[0] / 4).max(outputs);
        let levels = channels.map(|c| AnchorLevel {
            conv0: init.conv(c, hidden, 3, 1),
            conv1: init.conv(hidden, hidden, 3, 1),
            out: Conv2d::new(Conv2dConfig::new(hidden, outputs, 1), init.rng),
        });
        AnchorBranch { levels, outputs }
    }

    /// Numbers predicted per anchor.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// The outputs `[B, outputs, A]` for the neck features.
    pub fn forward(&self, feats: &[Tensor; 3]) -> Result<Tensor> {
        let flat = run_branches(branch_modes(feats), feats.len(), |i| {
            let l = &self.levels[i];
            let y = l.out.forward(&l.conv1.forward(&l.conv0.forward(&feats[i])?)?)?;
            let [b, h, w] = [y.dims()[0], y.dims()[2], y.dims()[3]];
            Ok(y.reshape([b, self.outputs, h * w])?)
        })?;
        Ok(Tensor::cat(&flat.iter().collect::<Vec<_>>(), 2)?)
    }
}

impl Module for AnchorBranch {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (name, level) in LEVELS.iter().zip(&self.levels) {
            f(name, level);
        }
    }
}

impl Fuse for AnchorBranch {
    fn fuse_(&mut self) -> Result<()> {
        self.levels.iter_mut().try_for_each(Fuse::fuse_)
    }
}
