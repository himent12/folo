//! The detect head of docs/MODEL.md §6: per level a box branch (DFL logits) and a class branch, flattened and
//! concatenated along the anchor axis; with `head = "o2o"` a second, one-to-one copy of both (§6.6).

use folo_core::autograd::ForwardModes;
use folo_core::{Tensor, is_grad_enabled};
use folo_nn::{Activation, Conv2d, Conv2dConfig, ConvBnAct, Forward, Module, Result, init};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use super::init::LayerInit;
use super::v2::CrossKdFeatures;

/// Capture before either the box/class split or the per-level split can move to another worker.
/// A training head can run under no-grad during recalibration or guarded recomputation.
pub(crate) fn branch_modes<'a>(feats: impl IntoIterator<Item = &'a Tensor>) -> Option<ForwardModes> {
    (feats.into_iter().all(|x| x.device().is_cpu()) && !is_grad_enabled()).then(ForwardModes::capture)
}

/// Collect levels in order, restoring the captured modes on each worker in the parallel path.
pub(crate) fn run_branches<T: Send>(
    modes: Option<ForwardModes>,
    n: usize,
    branch: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    if let Some(modes) = modes {
        (0..n).into_par_iter().map(|i| modes.run(|| branch(i))).collect()
    } else {
        (0..n).map(branch).collect()
    }
}

/// The level names of the head, `p3 p4 p5` (strides 8, 16, 32).
pub const LEVELS: [&str; 3] = ["p3", "p4", "p5"];

crate::pub_structs! {
    /// `box_L` of MODEL.md §6.1. The two hidden widths may differ on a compact Nano head.
    /// Tensor names: `conv0.*`, `conv1.*`, `out.{weight, bias}`.
    pub struct BoxBranch {
        pub conv0: ConvBnAct => "First 3×3 convolution, from the feature pyramid.",
        pub conv1: ConvBnAct => "Second 3×3 convolution, producing `c_box` channels.",
        pub out: Conv2d => "`Conv2d(c_box → 4·reg_max, 1×1)` with bias.",
    }
    /// `cls_L` of MODEL.md §6.1: `DWConv(C_L, 3)`, `Conv(C_L→c_cls, 1)`, `DWConv(c_cls, 3)`, `Conv(c_cls→c_cls, 1)`,
    /// `Conv2d(c_cls → nc, 1×1)`. Tensor names: `dw0.*`, `pw0.*`, `dw1.*`, `pw1.*`, `out.{weight, bias}`.
    pub struct ClsBranch {
        pub dw0: ConvBnAct => "`DWConv(C_L, 3)`.",
        pub pw0: ConvBnAct => "`Conv(C_L→c_cls, 1, 1)`.",
        pub dw1: ConvBnAct => "`DWConv(c_cls, 3)`.",
        pub pw1: ConvBnAct => "`Conv(c_cls→c_cls, 1, 1)`.",
        pub out: Conv2d => "`Conv2d(c_cls → nc, 1×1)` with bias: the class-output layer FORMAT.md's partial loading skips.",
    }
    /// One head level: its box and class branches.
    pub struct HeadLevel {
        pub box_branch: BoxBranch => "The box branch, `head.box.L.*` (`head.o2o.box.L.*` in the one-to-one branch).",
        pub cls_branch: ClsBranch => "The class branch, `head.cls.L.*` (`head.o2o.cls.L.*`).",
        pub stride: u32 => "The level's stride.",
    }
    /// The detect head (MODEL.md §6): the one-to-many branch (`head.box.L.*`, `head.cls.L.*`) and, with
    /// `head = "o2o"`, the one-to-one branch (`head.o2o.box.L.*`, `head.o2o.cls.L.*`, §6.6) of the same structure.
    ///
    /// Canonical order (MODEL.md §5): for each level `p3, p4, p5` in turn, `box.conv0, box.conv1, box.out,
    /// cls.dw0, cls.pw0, cls.dw1, cls.pw1, cls.out`, then the same for the one-to-one branch. That is also the order
    /// the weights are drawn in, so the one-to-many branch of an `o2o` model starts as that of an `o2m` model.
    pub struct Detect {
        pub levels: Vec<HeadLevel> => "The levels `p3, p4, p5`.",
        pub o2o: Option<Vec<HeadLevel>> => "The one-to-one branch's levels (`head = \"o2o\"`), or `None`.",
        pub c_box: usize => "Width presented to the final box projection, 32 on compact Nano heads.",
        pub c_cls: usize => "Class branch width, `cls_channels.unwrap_or_else(|| max(C_P3, min(nc, 100)))`.",
        pub reg_max: usize => "DFL bins.",
        pub num_classes: usize => "Number of classes.",
        pub o2o_detach: bool => "Whether [`Detect::forward_o2o`] detaches its inputs while gradients are recorded (§6.6; the default). `false` lets the one-to-one loss train the backbone and neck too (`o2o_attached_epochs`, MODEL.md §6.6).",
    }
}

impl_module_children!(BoxBranch => conv0, conv1, out);
impl_fuse!(BoxBranch => conv0, conv1);
impl_module_children!(ClsBranch => dw0, pw0, dw1, pw1, out);
impl_fuse!(ClsBranch => dw0, pw0, dw1, pw1);
impl_fuse!(HeadLevel => box_branch, cls_branch);

impl BoxBranch {
    /// Forward returning `(box_logits [B, 4·reg_max, H, W], conv0_feat [B, hidden, H, W])` for CrossKD.
    pub fn forward_with_cross(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mid = self.conv0.forward(x)?;
        let out = self.out.forward(&self.conv1.forward(&mid)?)?;
        Ok((out, mid))
    }
}

impl Forward for BoxBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.conv1.forward(&self.conv0.forward(x)?)?)
    }
}

impl ClsBranch {
    /// Forward returning `(cls_logits [B, nc, H, W], pw0_feat [B, c_cls, H, W])` for CrossKD.
    pub fn forward_with_cross(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mid = self.pw0.forward(&self.dw0.forward(x)?)?;
        let out = self.out.forward(&self.pw1.forward(&self.dw1.forward(&mid)?)?)?;
        Ok((out, mid))
    }
}

impl Forward for ClsBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.pw0.forward(&self.dw0.forward(x)?)?;
        let y = self.pw1.forward(&self.dw1.forward(&y)?)?;
        self.out.forward(&y)
    }
}

impl HeadLevel {
    /// MODEL.md §6.1's branches of one level with `c` input channels, drawn from `init` in canonical order.
    fn new(
        c: usize,
        stride: u32,
        widths: [usize; 3],
        nc: usize,
        reg_max: usize,
        init: &mut LayerInit,
    ) -> Self {
        let [hidden, c_box, c_cls] = widths;
        let box_branch = BoxBranch {
            conv0: init.conv(c, hidden, 3, 1),
            conv1: init.conv(hidden, c_box, 3, 1),
            out: init.conv2d(Conv2dConfig::new(c_box, 4 * reg_max, 1)),
        };
        let cls_branch = ClsBranch {
            dw0: init.conv_with(c, c, 3, 1, c, Activation::Silu),
            pw0: init.conv(c, c_cls, 1, 1),
            dw1: init.conv_with(c_cls, c_cls, 3, 1, c_cls, Activation::Silu),
            pw1: init.conv(c_cls, c_cls, 1, 1),
            out: init.conv2d(Conv2dConfig::new(c_cls, nc, 1)),
        };
        HeadLevel { box_branch, cls_branch, stride }
    }
}

/// Which head branch predicts (MODEL.md §6.6): the one-to-many branch with NMS (`o2m`), or the one-to-one branch
/// with a top-k selection and no NMS (`o2o`, only in models with `head = "o2o"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeadMode {
    /// One-to-many outputs, class-aware NMS (§9.3).
    #[default]
    O2m,
    /// One-to-one outputs, top-k, no NMS (§6.6).
    O2o,
}

impl HeadMode {
    /// `"o2m"` or `"o2o"` (the `folo.config` `head` spelling).
    pub fn as_str(self) -> &'static str {
        match self {
            HeadMode::O2m => "o2m",
            HeadMode::O2o => "o2o",
        }
    }
}

impl std::fmt::Display for HeadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for HeadMode {
    type Err = String;

    /// `o2m`, or `o2o` (also spelled `end2end`), any case.
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "o2m" => Ok(HeadMode::O2m),
            "o2o" | "end2end" => Ok(HeadMode::O2o),
            other => Err(format!("unknown head `{other}` (expected o2m or o2o)")),
        }
    }
}

impl Detect {
    pub(crate) fn box_widths(c_p3: usize, reg_max: usize, compact: bool) -> [usize; 2] {
        if compact { [24, 32] } else { [16.max(c_p3 / 4).max(4 * reg_max); 2] }
    }

    pub(crate) fn cls_width(c_p3: usize, num_classes: usize, cls_channels: Option<usize>) -> usize {
        cls_channels.unwrap_or_else(|| c_p3.max(num_classes.min(100)))
    }

    /// A head over level inputs of `in_channels` channels (P3, P4, P5) with `strides`, with the one-to-one
    /// branch when `o2o`, initialised per §2.9 and with the bias priors of §6.5 written over the output biases.
    pub fn new(
        in_channels: [usize; 3],
        strides: [u32; 3],
        num_classes: usize,
        reg_max: usize,
        o2o: bool,
        init: &mut Init,
    ) -> Result<Self> {
        Self::with_head_widths(
            in_channels,
            strides,
            num_classes,
            reg_max,
            o2o,
            false,
            None,
            &mut init.layers(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_head_widths(
        in_channels: [usize; 3],
        strides: [u32; 3],
        num_classes: usize,
        reg_max: usize,
        o2o: bool,
        compact: bool,
        cls_channels: Option<usize>,
        init: &mut LayerInit,
    ) -> Result<Self> {
        let [hidden, c_box] = Self::box_widths(in_channels[0], reg_max, compact);
        let c_cls = Self::cls_width(in_channels[0], num_classes, cls_channels);
        let branch = |init: &mut LayerInit| -> Vec<HeadLevel> {
            in_channels
                .iter()
                .zip(&strides)
                .map(|(&c, &s)| HeadLevel::new(c, s, [hidden, c_box, c_cls], num_classes, reg_max, init))
                .collect()
        };
        let levels = branch(init);
        let o2o = o2o.then(|| branch(init));
        let head = Detect { levels, o2o, c_box, c_cls, reg_max, num_classes, o2o_detach: true };
        head.reset_priors()?;
        Ok(head)
    }

    /// Write MODEL.md §6.5's bias priors in both branches: `box.L.out.bias = 2.0`, `cls.L.out.bias =
    /// ln(5 / nc / (640 / s_L)²)`.
    pub fn reset_priors(&self) -> Result<()> {
        for l in self.levels.iter().chain(self.o2o.iter().flatten()) {
            if let Some(b) = &l.box_branch.out.bias {
                init::constant_(b, init::BOX_BIAS_PRIOR)?;
            }
            if let Some(b) = &l.cls_branch.out.bias {
                init::constant_(b, init::cls_bias_prior(self.num_classes, l.stride))?;
            }
        }
        Ok(())
    }

    /// Raw outputs `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A])` (MODEL.md §6.3) of the one-to-many branch
    /// from the level features.
    ///
    /// On the CPU with nothing recorded (inference), the six branch chains (box and class, three levels) run
    /// side by side on the rayon pool: the P4 / P5 convs are too small to occupy every thread on their own.
    /// Each chain is the same sequence of deterministic ops either way, so the result does not change.
    pub fn forward(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor)> {
        self.forward_levels(&self.levels, feats)
    }

    /// Channel widths `(c_box_hidden, c_cls)` of the intermediate features returned by [`Detect::forward_with_cross`].
    pub fn cross_kd_widths(&self) -> (usize, usize) {
        (self.levels[0].box_branch.conv0.conv.config().out_channels, self.c_cls)
    }

    /// Raw outputs `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A])` of the one-to-many branch plus
    /// intermediate [`CrossKdFeatures`] (`box.conv0` and `cls.pw0` outputs at `[P3, P4, P5]`).
    pub fn forward_with_cross(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor, CrossKdFeatures)> {
        let outs = run_branches(branch_modes(feats), 6, |j| {
            let (l, x) = (&self.levels[j / 2], feats[j / 2]);
            let (b, _, h, w) = x.dims4()?;
            if j.is_multiple_of(2) {
                let (out, mid) = l.box_branch.forward_with_cross(x)?;
                Ok((out.reshape([b, 4 * self.reg_max, h * w])?, mid))
            } else {
                let (out, mid) = l.cls_branch.forward_with_cross(x)?;
                Ok((out.reshape([b, self.num_classes, h * w])?, mid))
            }
        })?;
        let mut it = outs.into_iter();
        let (b0, bf0) = it.next().expect("p3 box");
        let (c0, cf0) = it.next().expect("p3 cls");
        let (b1, bf1) = it.next().expect("p4 box");
        let (c1, cf1) = it.next().expect("p4 cls");
        let (b2, bf2) = it.next().expect("p5 box");
        let (c2, cf2) = it.next().expect("p5 cls");
        Ok((
            Tensor::cat(&[&b0, &b1, &b2], 2)?,
            Tensor::cat(&[&c0, &c1, &c2], 2)?,
            CrossKdFeatures { box_feats: [bf0, bf1, bf2], cls_feats: [cf0, cf1, cf2] },
        ))
    }

    /// The raw outputs of the one-to-one branch (§6.6), laid out like [`Detect::forward`]'s, or `None` without
    /// it. While gradients are recorded its inputs are detached (unless [`Detect::o2o_detach`] is off), so it
    /// trains only itself, never the backbone and neck.
    pub fn forward_o2o(&self, feats: [&Tensor; 3]) -> Result<Option<(Tensor, Tensor)>> {
        let Some(levels) = &self.o2o else { return Ok(None) };
        if self.o2o_detach && is_grad_enabled() {
            let d = feats.map(Tensor::detach);
            return Ok(Some(self.forward_levels(levels, [&d[0], &d[1], &d[2]])?));
        }
        Ok(Some(self.forward_levels(levels, feats)?))
    }

    fn forward_levels(&self, levels: &[HeadLevel], feats: [&Tensor; 3]) -> Result<(Tensor, Tensor)> {
        let branch = |j: usize| -> Result<Tensor> {
            let (l, x) = (&levels[j / 2], feats[j / 2]);
            let (b, _, h, w) = x.dims4()?;
            if j.is_multiple_of(2) {
                Ok(l.box_branch.forward(x)?.reshape([b, 4 * self.reg_max, h * w])?)
            } else {
                Ok(l.cls_branch.forward(x)?.reshape([b, self.num_classes, h * w])?)
            }
        };
        let n = 2 * levels.len().min(feats.len());
        let outs = run_branches(branch_modes(feats), n, branch)?;
        let boxes: Vec<_> = outs.iter().step_by(2).collect();
        let classes: Vec<_> = outs.iter().skip(1).step_by(2).collect();
        Ok((Tensor::cat(&boxes, 2)?, Tensor::cat(&classes, 2)?))
    }
}

impl Module for Detect {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (l, name) in self.levels.iter().zip(LEVELS) {
            f(&format!("box.{name}"), &l.box_branch);
            f(&format!("cls.{name}"), &l.cls_branch);
        }
        for (l, name) in self.o2o.iter().flatten().zip(LEVELS) {
            f(&format!("o2o.box.{name}"), &l.box_branch);
            f(&format!("o2o.cls.{name}"), &l.cls_branch);
        }
    }
}

impl Fuse for Detect {
    fn fuse_(&mut self) -> Result<()> {
        for l in self.levels.iter_mut().chain(self.o2o.iter_mut().flatten()) {
            l.fuse_()?;
        }
        Ok(())
    }
}

#[test]
fn parallel_heads_respect_running_stat_guards_without_gradients() -> Result<()> {
    use crate::model::v2::head::LazyAlignHead;
    use folo_core::rng::Rng;

    let mut rng = Rng::seed(56);
    let init = &mut Init::new(&mut rng);
    let v1 = Detect::new([8; 3], [8, 16, 32], 3, 4, true, init)?;
    let v2 = LazyAlignHead::new([8; 3], [8, 16, 32], 8, 8, 3, 4, true, true, false, init)?;
    let input = Tensor::ones([2, 8, 4, 4]);
    let feats = [&input; 3];
    let stats: Vec<_> = v1
        .named_tensors()
        .into_iter()
        .chain(v2.named_tensors())
        .filter(|t| t.name.ends_with("running_mean") || t.name.ends_with("running_var"))
        .map(|t| t.tensor)
        .collect();
    assert!(!stats.is_empty());
    let run = || -> Result<()> {
        let _g = folo_core::no_grad();
        for suppress in [true, false] {
            let before: Vec<_> = stats.iter().map(Tensor::storage_version).collect();
            let _guard = suppress.then(folo_nn::no_bn_stats_update);
            v1.forward(feats)?;
            v1.forward_o2o(feats)?.unwrap();
            v2.forward(feats)?;
            v2.forward_o2o(feats, None)?.unwrap();
            for (t, version) in stats.iter().zip(before) {
                assert_eq!(t.storage_version() == version, suppress);
            }
        }
        Ok(())
    };
    // The external caller must hand off to a worker even in a single-thread global pool.
    run()?;
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(run)
}
