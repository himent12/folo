//! Whether a device can run the tensor-core kernels: adapter checks, wgpu's experimental opt-in (with the
//! safety conditions FOLO keeps), and the start-up self-test against a CPU reference.

use super::CoopConfig;
use super::matmul::encode_gemm;
#[cfg(doc)]
use super::shader::gen_coop;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::{GemmBias, GemmDesc};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

pub(crate) fn adapter_supports(adapter: &wgpu::Adapter) -> bool {
    adapter.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && adapter.cooperative_matrix_properties().iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.ab_type == wgpu::CooperativeScalarType::F16
                && p.cr_type == wgpu::CooperativeScalarType::F32
        })
}

pub(crate) fn unavailable_reason(adapter: &wgpu::Adapter, features: wgpu::Features) -> Option<String> {
    let info = adapter.get_info();
    if !features.contains(wgpu::Features::SHADER_F16) {
        return Some("needs shader-f16 (missing, or FOLO_GPU_NO_F16 is set)".into());
    }
    if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        return Some(format!("{} ({:?}) has no cooperative matrices in wgpu", info.name, info.backend));
    }
    if !adapter_supports(adapter) {
        return Some(format!("{} has no 16x16x16 f16 -> f32 cooperative matrix configuration", info.name));
    }
    if !adapter.features().contains(wgpu::Features::SUBGROUP | wgpu::Features::SUBGROUP_BARRIER) {
        return Some(format!("{} has no subgroup barrier support", info.name));
    }
    if info.subgroup_min_size != 32 || info.subgroup_max_size != 32 {
        return Some(format!(
            "the kernels assume 32-wide subgroups; {} has {}..{}",
            info.name, info.subgroup_min_size, info.subgroup_max_size
        ));
    }
    None
}

/// Why the tensor-core kernels cannot run on `adapter` at all, or `None` when it qualifies.
pub fn adapter_unavailable_reason(adapter: &wgpu::Adapter) -> Option<String> {
    unavailable_reason(adapter, adapter.features() & wgpu::Features::SHADER_F16)
}

/// The oldest NVIDIA driver that ran FOLO's tensor-core kernels: 580.82.07 on a Tesla T4 (inference and AMP training,
/// `docs/notes/frontier-nano.md`). Newer ones were 595.112.07 on an RTX 4090 and 621.01 on an RTX 4080 SUPER.
const OLDEST_TESTED_DRIVER: u32 = 580;

/// Whether tensor cores run without being asked for on an adapter that qualifies ([`unavailable_reason`]).
///
/// A wrong result fails [`self_test`], but a driver bug in an experimental feature can also end the process. So by
/// default they run only on the driver they were tested on: NVIDIA's own for Vulkan. Versions in between and later ones
/// count as tested. Mesa's NVK drives the same GPUs under the same vendor id and names itself in `driver`.
pub(crate) fn tested_on(info: &wgpu::AdapterInfo) -> bool {
    let major = info.driver_info.split('.').next().and_then(|v| v.trim().parse::<u32>().ok());
    info.backend == wgpu::Backend::Vulkan
        && info.vendor == 0x10de
        && info.driver == "NVIDIA"
        && major.is_some_and(|v| v >= OLDEST_TESTED_DRIVER)
}

pub(crate) const FEATURES: wgpu::Features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
    .union(wgpu::Features::SUBGROUP)
    .union(wgpu::Features::SUBGROUP_BARRIER);

/// wgpu's opt-in for `EXPERIMENTAL_*` features. This is the one place FOLO enables them.
///
/// # Safety conditions (why this is sound for FOLO)
///
/// 1. Enabled only when the adapter reports 16×16×16 f16→f32 cooperative matrices with 32-wide subgroups
///    ([`unavailable_reason`]) and the driver is one FOLO was tested on ([`tested_on`]), or the user asked.
/// 2. Only this module's kernels (and [`PROBE`]) and `kernels::flash_attn::{fwd_coop, bwd_coop}` contain
///    `enable wgpu_cooperative_matrix;`, and they only `coopLoad`/`coopLoadT`/`coopStoreT` through
///    compile-time-sized workgroup arrays whose fragment bounds their generators ([`gen_coop`], and
///    `CoopTile::assert_bounds` in `flash_attn::coop_wgsl`) assert; global storage is touched only by ordinary
///    bounds-checked WGSL loads/stores. `f16` matrices are loaded from arrays of `f16` or `vec4<f16>`, and `f32`
///    matrices stored to arrays of `f32` or `vec4<f32>`, with strides and offsets in array elements: with other
///    element types the driver has been seen to skip elements along a row. [`self_test`] covers all four.
/// 3. Every cooperative op executes in workgroup-uniform control flow with 32/64/128/256 invocations (multiples of 32).
/// 4. Devices must pass [`self_test`] before use; otherwise the experimental device is dropped.
/// 5. No safe API exposes the raw experimental `wgpu::Device`.
pub(crate) fn experimental_opt_in() -> wgpu::ExperimentalFeatures {
    // SAFETY: `EXPERIMENTAL_COOPERATIVE_MATRIX` is used only by this module and
    // `kernels::flash_attn::{fwd_coop, bwd_coop}` under conditions 1-5 above.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

/// `A @ B` staged in arrays of scalars, and `A @ B^T` in padded arrays of `vec4`s (rows of 24 and 36 scalars).
pub(super) static PROBE: KernelDef = KernelDef {
    name: "coop_probe",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read> GA: array<f16>;\n\
         @group(0) @binding(2) var<storage, read> GB: array<f16>;\n\
         @group(0) @binding(3) var<storage, read_write> GC: array<f32>;\n\
         var<workgroup> sa: array<f16, 256>; var<workgroup> sb: array<f16, 256>; var<workgroup> sc: array<f32, 256>;\n\
         var<workgroup> vb: array<vec4<f16>, 96>; var<workgroup> vc: array<vec4<f32>, 144>;\n\
         @compute @workgroup_size(32)\n\
         fn main(@builtin(local_invocation_index) lid: u32) {\n\
         \x20 for (var i = lid; i < 256u; i += 32u) { sa[i] = GA[i]; sb[i] = GB[i]; }\n\
         \x20 for (var i = lid; i < 64u; i += 32u) {\n\
         \x20   let g = i * 4u; vb[(i / 4u) * 6u + (i & 3u)] = vec4<f16>(GB[g], GB[g + 1u], GB[g + 2u], GB[g + 3u]);\n\
         \x20 }\n\
         \x20 workgroupBarrier();\n\
         \x20 let a = coopLoadT<coop_mat16x16<f16, A>>(&sa[0], 16u);\n\
         \x20 let b = coopLoadT<coop_mat16x16<f16, B>>(&sb[0], 16u);\n\
         \x20 var c = coopMultiplyAdd(a, b, coop_mat16x16<f32, C>());\n\
         \x20 coopStoreT(c, &sc[0], 16u);\n\
         \x20 let bt = coopLoad<coop_mat16x16<f16, B>>(&vb[0], 6u);\n\
         \x20 var ct = coopMultiplyAdd(a, bt, coop_mat16x16<f32, C>());\n\
         \x20 coopStoreT(ct, &vc[0], 9u);\n  workgroupBarrier();\n\
         \x20 for (var i = lid; i < 256u; i += 32u) {\n\
         \x20   GC[i] = sc[i]; GC[256u + i] = vc[(i / 16u) * 9u + ((i / 4u) & 3u)][i & 3u];\n\
         \x20 }\n}\n",
    ),
};

fn to_f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect()
}

fn check_mat(
    got: &[f32],
    m: usize,
    n: usize,
    tol: f32,
    label: &str,
    want: impl Fn(usize, usize) -> f32,
) -> Result<()> {
    for i in 0..m {
        for j in 0..n {
            let (g, w) = (got[i * n + j], want(i, j));
            let close = (g - w).abs() <= tol * (1.0 + w.abs()); // false for NaN
            if !close {
                return Err(GpuError::Wgpu(format!("{label} C[{i}][{j}] = {g}, expected {w}")));
            }
        }
    }
    Ok(())
}

/// Runs start-up tensor-core self-tests against CPU references (16×16 scalar and `vec4` probes, ragged bias+SiLU GEMM in f32/f16,
/// transposed column-major `coopLoad` GEMM, and a two-step single-buffered GEMM staged as `vec4<f16>`).
pub(crate) fn self_test(ctx: &GpuContext) -> Result<()> {
    let a: Vec<f32> = (0..256).map(|i| ((i * 7 % 13) as f32 - 6.0) / 4.0).collect();
    let b: Vec<f32> = (0..256).map(|i| ((i * 5 % 11) as f32 - 5.0) / 8.0).collect();
    let (ga, gb, gc) = (ctx.upload(&to_f16_bytes(&a))?, ctx.upload(&to_f16_bytes(&b))?, ctx.alloc(512 * 4)?);
    let k = ctx.kernel(&PROBE, Spec::new().f16(true).coop(true))?;
    ctx.dispatch(&k, &[ga.raw(), gb.raw(), gc.raw()], &Params::new(), [1, 1, 1])?;
    let got: Vec<f32> = bytemuck::pod_collect_to_vec(&ctx.read(gc.raw(), 0, 512 * 4)?);
    check_mat(&got, 16, 16, 1e-3, "probe", |i, j| (0..16).map(|k| a[i * 16 + k] * b[k * 16 + j]).sum())?;
    check_mat(&got[256..], 16, 16, 1e-3, "vec4 probe", |i, j| {
        (0..16).map(|k| a[i * 16 + k] * b[j * 16 + k]).sum()
    })?;

    let (m, n, kd) = (70, 90, 75);
    let a: Vec<f32> = (0..m * kd).map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0).collect();
    let b: Vec<f32> = (0..kd * n).map(|i| ((i * 5 % 11) as f32 - 5.0) / 16.0).collect();
    let bias: Vec<f32> = (0..m).map(|i| (i % 5) as f32 / 4.0 - 0.5).collect();
    let mut d = GemmDesc::new(m, n, kd, false, false, 1);
    (d.dtype, d.bias, d.act) = (DType::F16, GemmBias::Row, crate::UnaryOp::Silu);
    let (ga, gb) = (ctx.upload(&to_f16_bytes(&a))?, ctx.upload(&to_f16_bytes(&b))?);
    for out in [DType::F32, DType::F16] {
        let gbias = if out == DType::F16 {
            ctx.upload(&to_f16_bytes(&bias))?
        } else {
            ctx.upload(bytemuck::cast_slice(&bias))?
        };
        let gc = ctx.alloc(out.bytes(m * n))?;
        if !encode_gemm(ctx, &d, out, ga.raw(), gb.raw(), gbias.raw(), gc.raw(), None)? {
            return Err(GpuError::Wgpu(ctx.tensor_cores_status()));
        }
        let bytes = ctx.read(gc.raw(), 0, out.bytes(m * n))?;
        let got: Vec<f32> = if out == DType::F16 {
            bytes.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect()
        } else {
            bytemuck::pod_collect_to_vec(&bytes)
        };
        let tol = if out == DType::F16 { 2e-3 } else { 1e-4 };
        check_mat(&got, m, n, tol, &format!("{out:?} GEMM"), |i, j| {
            let z: f32 = (0..kd).map(|k| a[i * kd + k] * b[k * n + j]).sum::<f32>() + bias[i];
            z / (1.0 + (-z).exp())
        })?;
    }

    let (mt, nt, kt) = (32, 32, 32);
    let at: Vec<f32> = (0..kt * mt).map(|i| ((i * 3 % 11) as f32 - 5.0) / 8.0).collect();
    let bt: Vec<f32> = (0..nt * kt).map(|i| ((i * 5 % 13) as f32 - 6.0) / 16.0).collect();
    let mut dt = GemmDesc::new(mt, nt, kt, true, true, 1);
    dt.dtype = DType::F16;
    let (gat, gbt, gct) = (
        ctx.upload(&to_f16_bytes(&at))?,
        ctx.upload(&to_f16_bytes(&bt))?,
        ctx.alloc(DType::F32.bytes(mt * nt))?,
    );
    if !encode_gemm(ctx, &dt, DType::F32, gat.raw(), gbt.raw(), ctx.dummy(), gct.raw(), None)? {
        return Err(GpuError::Wgpu(ctx.tensor_cores_status()));
    }
    let got_t: Vec<f32> = bytemuck::pod_collect_to_vec(&ctx.read(gct.raw(), 0, DType::F32.bytes(mt * nt))?);
    check_mat(&got_t, mt, nt, 1e-4, "transposed GEMM", |i, j| {
        (0..kt).map(|k| at[k * mt + i] * bt[j * kt + k]).sum()
    })?;

    let cfg = CoopConfig::C64X128_S4;
    if cfg.workgroup_bytes_for(false, false, false) > ctx.caps().max_workgroup_storage {
        return Ok(());
    }
    let (m, n, kd) = (64, 128, 48);
    let a: Vec<f32> = (0..m * kd).map(|i| ((i * 7 % 17) as f32 - 8.0) / 8.0).collect();
    let b: Vec<f32> = (0..n * kd).map(|i| ((i * 5 % 19) as f32 - 9.0) / 16.0).collect();
    let d = GemmDesc { dtype: DType::F16, ..GemmDesc::new(m, n, kd, false, true, 1) };
    let (ga, gb) = (ctx.upload(&to_f16_bytes(&a))?, ctx.upload(&to_f16_bytes(&b))?);
    let gc = ctx.alloc(DType::F32.bytes(m * n))?;
    if !encode_gemm(ctx, &d, DType::F32, ga.raw(), gb.raw(), ctx.dummy(), gc.raw(), Some(cfg))? {
        return Err(GpuError::Wgpu(ctx.tensor_cores_status()));
    }
    let got: Vec<f32> = bytemuck::pod_collect_to_vec(&ctx.read(gc.raw(), 0, DType::F32.bytes(m * n))?);
    check_mat(&got, m, n, 1e-4, "vec4-staged GEMM", |i, j| {
        (0..kd).map(|k| a[i * kd + k] * b[j * kd + k]).sum()
    })
}
