//! Distillation kernels: fused class and DFL terms (docs/MODEL.md §8.9) on raw buffers.
//! [`crate::distill`] wraps them for folo-core tensors.

use super::detect::{DetectDesc, MAX_REG_MAX, common_prelude};
use crate::context::GpuContext;
use crate::error::{Result, shape_err};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const KD_COMMON: &str = include_str!("../shaders/kd_common.wgsl");

fn prelude(spec: &Spec) -> String {
    let tw = if spec.get_bool("TF16") { "u32" } else { "f32" };
    let mut extra = format!("alias TW = {tw};\n");
    for flag in ["TF16", "HAS_GT", "USE_VER_W"] {
        if spec.get(flag).is_none() {
            extra.push_str(&format!("const {flag}: bool = false;\n"));
        }
    }
    format!("{}{KD_COMMON}", common_prelude(&extra))
}

macro_rules! kd_kernel {
    ($id:ident, $name:literal, $file:literal, [$($acc:ident),*]) => {
        static $id: KernelDef = KernelDef {
            name: $name,
            storage: &[$(Access::$acc),*],
            source: Source::Generated(|spec| format!("{}{}", prelude(spec), include_str!(concat!("../shaders/", $file)))),
        };
    };
}

kd_kernel!(CLS_FWD, "det_kd_cls_fwd", "kd_cls_fwd.wgsl", [Read, Read, ReadWrite, ReadWrite, Read]);
kd_kernel!(CLS_BWD, "det_kd_cls_bwd", "kd_cls_bwd.wgsl", [Read, Read, Read, ReadWrite, Read]);
kd_kernel!(DFL, "det_kd_dfl", "kd_dfl.wgsl", [Read, Read, Read, ReadWrite, ReadWrite, Read, Read]);
kd_kernel!(GT_VERIFY, "det_kd_gt_verify", "kd_gt_verify.wgsl", [Read, Read, Read, Read, Read, ReadWrite]);
kd_kernel!(COMBINE, "det_kd_combine", "kd_combine.wgsl", [Read, Read, Read, ReadWrite, ReadWrite]);

const CLS_CHUNK: usize = 1024;
const DFL_WG: u32 = 256;

/// Problem sizes and settings of one distillation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KdDesc {
    /// Images.
    pub b: usize,
    /// Anchors per image.
    pub a: usize,
    /// Classes.
    pub nc: usize,
    /// DFL bins per side (at most [`MAX_REG_MAX`]).
    pub reg_max: usize,
    /// Whether the teacher's outputs are f16 (else f32).
    pub teacher_f16: bool,
    /// BCKD focal disagreement exponent (`0.0` = plain Bernoulli KL).
    pub bckd_gamma: f32,
}

impl KdDesc {
    /// Class partial sums: one per `(image · class, 1024-anchor chunk)`.
    pub fn cls_partials(&self) -> usize {
        self.b * self.nc * self.a.div_ceil(CLS_CHUNK)
    }

    fn dfl_grid(&self, ctx: &GpuContext) -> Result<[u32; 3]> {
        ctx.grid_1d((self.b * self.a) as u64, DFL_WG)
    }

    /// DFL partial sums: one per workgroup of the DFL grid.
    pub fn dfl_partials(&self, ctx: &GpuContext) -> Result<usize> {
        let g = self.dfl_grid(ctx)?;
        Ok(g[0] as usize * g[1] as usize)
    }

    /// Errors on sizes the kernels do not take.
    pub fn validate(&self) -> Result<()> {
        shape_error_if!(
            !(2..=MAX_REG_MAX).contains(&self.reg_max),
            format!("distill: reg_max {} must be in 2..={MAX_REG_MAX}", self.reg_max)
        );
        shape_error_if!(
            self.nc == 0 || self.a == 0 || self.b == 0,
            "distill: empty batch, anchors or classes"
        );
        let elems = |c: usize| self.b.checked_mul(c)?.checked_mul(self.a);
        let words = elems(4 * self.reg_max).zip(elems(self.nc)).map(|(x, y)| x.max(y));
        if words.is_none_or(|w| w >= u32::MAX as usize / 4) {
            return Err(shape_err("distill: problem too large for 32-bit indexing"));
        }
        Ok(())
    }

    fn spec(&self) -> Spec {
        Spec::new().bool("TF16", self.teacher_f16)
    }
}

fn dispatch_dfl(
    ctx: &GpuContext,
    d: &KdDesc,
    (mode, temp, scale, use_ver_w): (u32, f32, f32, bool),
    bufs: [&wgpu::Buffer; 7],
) -> Result<()> {
    let k =
        ctx.kernel(&DFL, d.spec().u32("R", d.reg_max as u32).u32("MODE", mode).bool("USE_VER_W", use_ver_w))?;
    ctx.dispatch(
        &k,
        &bufs,
        &Params::new().uz(d.a)?.uz(d.nc)?.uz(d.b * d.a)?.f(temp).f(scale),
        d.dfl_grid(ctx)?,
    )
}

/// Forward distillation: class/DFL partials into `part_cls`/`part_dfl`, non-finite flag into `misc`, and final
/// reduction into `stats`/`total`.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    ctx: &GpuContext,
    d: &KdDesc,
    student: [&wgpu::Buffer; 2],
    teacher: [&wgpu::Buffer; 2],
    gt_dense: Option<&wgpu::Buffer>,
    ver_w: Option<&wgpu::Buffer>,
    temp: f32,
    scales: [f32; 3],
    part_cls: &wgpu::Buffer,
    part_dfl: &wgpu::Buffer,
    misc: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    total: &wgpu::Buffer,
) -> Result<()> {
    forward_scaled(
        ctx,
        d,
        student,
        teacher,
        gt_dense,
        1.0,
        ver_w,
        temp,
        scales,
        [part_cls, part_dfl, misc, stats, total],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_scaled(
    ctx: &GpuContext,
    d: &KdDesc,
    [s_box, s_cls]: [&wgpu::Buffer; 2],
    [t_box, t_cls]: [&wgpu::Buffer; 2],
    gt_dense: Option<&wgpu::Buffer>,
    background_cls_scale: f32,
    ver_w: Option<&wgpu::Buffer>,
    temp: f32,
    scales: [f32; 3],
    [part_cls, part_dfl, misc, stats, total]: [&wgpu::Buffer; 5],
) -> Result<()> {
    d.validate()?;
    let (dummy, chunks, groups) = (ctx.dummy().clone(), d.a.div_ceil(CLS_CHUNK), d.cls_partials());
    let k = ctx.kernel(&CLS_FWD, d.spec().bool("HAS_GT", gt_dense.is_some()))?;
    let p = Params::new()
        .uz(d.a)?
        .uz(chunks)?
        .uz(groups)?
        .uz(d.nc)?
        .uz(d.b * d.a)?
        .f(d.bckd_gamma)
        .f(background_cls_scale);
    ctx.dispatch(
        &k,
        &[s_cls, t_cls, part_cls, misc, gt_dense.unwrap_or(&dummy)],
        &p,
        ctx.grid_1d(groups as u64 * 256, 256)?,
    )?;
    dispatch_dfl(
        ctx,
        d,
        (0, temp, 0.0, ver_w.is_some()),
        [s_box, t_box, t_cls, part_dfl, misc, &dummy, ver_w.unwrap_or(&dummy)],
    )?;
    let k = ctx.kernel(&COMBINE, Spec::new())?;
    let p = Params::new().uz(groups)?.uz(d.dfl_partials(ctx)?)?.f(scales[0]).f(scales[1]).f(scales[2]);
    ctx.dispatch(&k, &[part_cls, part_dfl, misc, stats, total], &p, [1, 1, 1])
}

/// Positive-only GT-verified DFL KD weights (`ver_w [B·A]`, zeroed by caller).
#[allow(clippy::too_many_arguments)]
pub fn gt_verify_weights(
    ctx: &GpuContext,
    asg_desc: &DetectDesc,
    teacher_f16: bool,
    s_box: &wgpu::Buffer,
    t_box: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    ver_w: &wgpu::Buffer,
) -> Result<()> {
    if asg_desc.slots() == 0 {
        return Ok(());
    }
    let k = ctx.kernel(
        &GT_VERIFY,
        Spec::new().bool("TF16", teacher_f16).u32("R", asg_desc.reg_max as u32).u32("K", asg_desc.k as u32),
    )?;
    let p =
        Params::new().uz(asg_desc.slots())?.uz(asg_desc.a)?.uz(asg_desc.g)?.uz(asg_desc.gt_box_offset())?;
    ctx.dispatch(&k, &[s_box, t_box, meta, pick, slot, ver_w], &p, ctx.grid_1d(asg_desc.slots() as u64, 64)?)
}

/// Backward distillation: gradients with respect to student `box_raw`/`cls_raw` into `dbox`/`dcls`.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    ctx: &GpuContext,
    d: &KdDesc,
    student: [&wgpu::Buffer; 2],
    teacher: [&wgpu::Buffer; 2],
    gt_dense: Option<&wgpu::Buffer>,
    ver_w: Option<&wgpu::Buffer>,
    temp: f32,
    scales: [f32; 2],
    grad: &wgpu::Buffer,
    dbox: &wgpu::Buffer,
    dcls: &wgpu::Buffer,
) -> Result<()> {
    backward_scaled(ctx, d, student, teacher, gt_dense, 1.0, ver_w, temp, scales, [grad, dbox, dcls])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_scaled(
    ctx: &GpuContext,
    d: &KdDesc,
    [s_box, s_cls]: [&wgpu::Buffer; 2],
    [t_box, t_cls]: [&wgpu::Buffer; 2],
    gt_dense: Option<&wgpu::Buffer>,
    background_cls_scale: f32,
    ver_w: Option<&wgpu::Buffer>,
    temp: f32,
    scales: [f32; 2],
    [grad, dbox, dcls]: [&wgpu::Buffer; 3],
) -> Result<()> {
    d.validate()?;
    let (dummy, n) = (ctx.dummy().clone(), d.b * d.nc * d.a);
    let k = ctx.kernel(&CLS_BWD, d.spec().bool("HAS_GT", gt_dense.is_some()))?;
    let p = Params::new()
        .uz(n)?
        .f(scales[0])
        .uz(d.a)?
        .uz(d.nc)?
        .uz(d.b * d.a)?
        .f(d.bckd_gamma)
        .f(background_cls_scale);
    ctx.dispatch(
        &k,
        &[s_cls, t_cls, grad, dcls, gt_dense.unwrap_or(&dummy)],
        &p,
        ctx.grid_1d(n as u64, 256)?,
    )?;
    dispatch_dfl(
        ctx,
        d,
        (1, temp, scales[1], ver_w.is_some()),
        [s_box, t_box, t_cls, dbox, &dummy, grad, ver_w.unwrap_or(grad)],
    )
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&CLS_FWD, &CLS_BWD, &DFL, &GT_VERIFY, &COMBINE];

#[test]
fn kd_shaders_are_portable_with_and_without_assignment() {
    use crate::pipeline::portable_wgsl;

    for half in [false, true] {
        let spec = Spec::new().bool("TF16", half);
        for flag in [false, true] {
            portable_wgsl(&CLS_FWD, spec.clone().bool("HAS_GT", flag));
            portable_wgsl(&CLS_BWD, spec.clone().bool("HAS_GT", flag));
            for mode in [0, 1] {
                let dfl = spec.clone().u32("R", 16).u32("MODE", mode).bool("USE_VER_W", flag);
                portable_wgsl(&DFL, dfl);
            }
        }
        portable_wgsl(&GT_VERIFY, spec.u32("R", 16).u32("K", 10));
    }
    portable_wgsl(&COMBINE, Spec::new());
}
