//! Direct 3×3 fused `Upsample2x + Conv3x3` (`stride=1, pad=1`) halo strip kernel (`conv_halo_up2x`).
//!
//! Each 256-thread workgroup loads a `4×16` coarse input tile plus its 1-pixel halo (`6×6` `vec4<f32>`
//! vectors per 4-channel packet) and a `32`-channel filter panel once into `6,912 B` of shared memory,
//! computes all 4 algebraically exact quadrant outputs (`2.25×` fewer MACs than upsampled `3×3`) in
//! registers with zero `UP2X_PACK` dispatch and zero temporary buffer allocation, and writes coalesced
//! `vec4<T>` output rows directly into `[B, C_out, 2*H, 2*W]`.

use std::fmt::Write as _;

use super::Up2xDesc;
use super::forward::ConvInput;
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::push_uz;
use crate::pipeline::{Access, KernelDef, Params, Spec};

const ROWS: usize = 4;
const COLS: usize = 16;
const VECTORS: usize = COLS / 4;
const CHANNELS: usize = 32;
const LANES: usize = 2;
const STEP: usize = CHANNELS / LANES;
const THREADS: usize = ROWS * VECTORS * STEP;
const PITCH: usize = VECTORS + 2;
const HEIGHT: usize = ROWS + 2;
const PLANE: usize = HEIGHT * PITCH;
const STRIP_LEN: usize = 4 * PLANE;
const PANEL_LEN: usize = CHANNELS * 9;
const SMEM_BYTES: u32 = ((STRIP_LEN + PANEL_LEN) * 16) as u32;
const MIN_WORKGROUPS: usize = 32;

const ST: &[Access] = &[Access::Read, Access::Read, Access::Read, Access::ReadWrite];

pub(super) static HALO_UP2X: KernelDef = KernelDef::generated("conv_halo_up2x", ST, |_| gen_halo_up2x());

fn emit_fetch(src: &mut String, size: usize, name: &str, args: &str) {
    for start in (0..size).step_by(THREADS) {
        let call = format!("{name}(lid + {start}u, {args});");
        let tail = size - start;
        if tail < THREADS {
            let _ = writeln!(src, "    if (lid < {tail}u) {{ {call} }}");
        } else {
            let _ = writeln!(src, "    {call}");
        }
    }
}

fn gen_halo_up2x() -> String {
    let area = ROWS * VECTORS;
    let mut src = format!(
        r#"@group(0) @binding(1) var<storage, read> X: array<vec4<T>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<T>>;
@group(0) @binding(3) var<storage, read> B: array<T>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4<T>>;
var<workgroup> filter_tile: array<vec4<f32>, {PANEL_LEN}>;
var<workgroup> strip: array<vec4<f32>, {STRIP_LEN}>;

fn load_filter(i: u32, m0: u32, packets: u32, p: u32) {{
    filter_tile[i] = vec4<f32>(W[((m0 + i / 9u) * packets + p) * 9u + i % 9u]);
}}

fn load_strip(i: u32, x0: u32, y0: u32, p: u32, h: u32, w4: u32, offset: u32) {{
    let y = y0 + (i / {PITCH}u) % {HEIGHT}u - 1u;
    let x = x0 + i % {PITCH}u - 1u;
    var v = vec4<f32>(0.);
    if (x < w4 && y < h) {{
        v = vec4<f32>(X[offset + ((4u * p + i / {PLANE}u) * h + y) * w4 + x]);
    }}
    strip[i] = v;
}}

@compute @workgroup_size({THREADS})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{
    let h = pu(0u); let w4 = pu(1u);
    let m_tiles = pu(4u);
    let b = group.z / m_tiles;
    let m0 = (group.z % m_tiles) * {CHANNELS}u;
    let offset = pu(2u) + b * pu(5u);
    let y_off = b * pu(6u);
    let packets = pu(3u);
    let x0 = group.x * {VECTORS}u; let y0 = group.y * {ROWS}u;
    let oc = lid / {area}u; let row = (lid / {VECTORS}u) % {ROWS}u; let col = lid % {VECTORS}u;
    let first = row * {PITCH}u + col;
"#
    );
    for l in 0..LANES {
        let _ = writeln!(
            src,
            "    var q00_{l} = vec4<f32>(0.); var q01_{l} = vec4<f32>(0.);\n\
             \x20   var q10_{l} = vec4<f32>(0.); var q11_{l} = vec4<f32>(0.);"
        );
    }
    src.push_str("    for (var p = 0u; p < packets; p++) {\n");
    emit_fetch(&mut src, PANEL_LEN, "load_filter", "m0, packets, p");
    emit_fetch(&mut src, STRIP_LEN, "load_strip", "x0, y0, p, h, w4, offset");
    src.push_str("        workgroupBarrier();\n");
    for ic in 0..4usize {
        let cbase = ic * PLANE;
        let _ = writeln!(
            src,
            "        {{\n\
             \x20           let b0 = first + {cbase}u; let b1 = b0 + {PITCH}u; let b2 = b0 + {}u;\n\
             \x20           let tm = strip[b0 + 1u]; let tl = vec4<f32>(strip[b0].w, tm.xyz); let tr = vec4<f32>(tm.yzw, strip[b0 + 2u].x);\n\
             \x20           let mm = strip[b1 + 1u]; let ml = vec4<f32>(strip[b1].w, mm.xyz); let mr = vec4<f32>(mm.yzw, strip[b1 + 2u].x);\n\
             \x20           let bm = strip[b2 + 1u]; let bl = vec4<f32>(strip[b2].w, bm.xyz); let br = vec4<f32>(bm.yzw, strip[b2 + 2u].x);",
            2 * PITCH
        );
        for l in 0..LANES {
            let fbase = l * STEP * 9;
            let tap = |t: usize| {
                let idx = ic * 9 + t;
                format!("filter_tile[oc * 9u + {}u][{}]", fbase + idx / 4, idx % 4)
            };
            let _ = writeln!(
                src,
                "            {{\n\
                 \x20               let w00 = {w00}; let w01 = {w01}; let w02 = {w02};\n\
                 \x20               let w10 = {w10}; let w11 = {w11}; let w12 = {w12};\n\
                 \x20               let w20 = {w20}; let w21 = {w21}; let w22 = {w22};\n\
                 \x20               let w01_02 = w01 + w02; let w00_01 = w00 + w01;\n\
                 \x20               let w10_20 = w10 + w20; let w12_22 = w12 + w22;\n\
                 \x20               let w11_12 = w11 + w12; let w21_22 = w21 + w22;\n\
                 \x20               let w10_11 = w10 + w11; let w20_21 = w20 + w21;\n\
                 \x20               let w00_10 = w00 + w10; let w02_12 = w02 + w12;\n\
                 \x20               q00_{l} = fma(vec4<f32>(w00), tl, fma(vec4<f32>(w01_02), tm, fma(vec4<f32>(w10_20), ml, fma(vec4<f32>(w11_12 + w21_22), mm, q00_{l}))));\n\
                 \x20               q01_{l} = fma(vec4<f32>(w00_01), tm, fma(vec4<f32>(w02), tr, fma(vec4<f32>(w10_11 + w20_21), mm, fma(vec4<f32>(w12_22), mr, q01_{l}))));\n\
                 \x20               q10_{l} = fma(vec4<f32>(w00_10), ml, fma(vec4<f32>(w01_02 + w11_12), mm, fma(vec4<f32>(w20), bl, fma(vec4<f32>(w21_22), bm, q10_{l}))));\n\
                 \x20               q11_{l} = fma(vec4<f32>(w00_01 + w10_11), mm, fma(vec4<f32>(w02_12), mr, fma(vec4<f32>(w20_21), bm, fma(vec4<f32>(w22), br, q11_{l}))));\n\
                 \x20           }}",
                w00 = tap(0),
                w01 = tap(1),
                w02 = tap(2),
                w10 = tap(3),
                w11 = tap(4),
                w12 = tap(5),
                w20 = tap(6),
                w21 = tap(7),
                w22 = tap(8),
            );
        }
        src.push_str("        }\n");
    }
    src.push_str("        workgroupBarrier();\n    }\n    let oh = h * 2u; let ow4 = w4 * 2u;\n");
    for l in 0..LANES {
        let ch_off = l * STEP;
        let _ = writeln!(
            src,
            "    {{\n\
             \x20       let m = m0 + oc + {ch_off}u;\n\
             \x20       if (HAS_BIAS) {{\n\
             \x20           let bv = vec4<f32>(f32(B[m]));\n\
             \x20           q00_{l} += bv; q01_{l} += bv; q10_{l} += bv; q11_{l} += bv;\n\
             \x20       }}\n\
             \x20       let j0 = y_off + (m * oh + (y0 + row) * 2u) * ow4 + (x0 + col) * 2u;\n\
             \x20       Y[j0]            = vec4<T>(vec4<f32>(q00_{l}.x, q01_{l}.x, q00_{l}.y, q01_{l}.y));\n\
             \x20       Y[j0 + 1u]       = vec4<T>(vec4<f32>(q00_{l}.z, q01_{l}.z, q00_{l}.w, q01_{l}.w));\n\
             \x20       Y[j0 + ow4]      = vec4<T>(vec4<f32>(q10_{l}.x, q11_{l}.x, q10_{l}.y, q11_{l}.y));\n\
             \x20       Y[j0 + ow4 + 1u] = vec4<T>(vec4<f32>(q10_{l}.z, q11_{l}.z, q10_{l}.w, q11_{l}.w));\n\
             \x20   }}"
        );
    }
    src.push_str("}\n");
    src
}

fn eligible(u: Up2xDesc, at: ConvInput) -> bool {
    if u.n == 0
        || u.c_in == 0
        || u.c_out == 0
        || !u.c_in.is_multiple_of(4)
        || !u.c_out.is_multiple_of(CHANNELS)
        || !(ROWS..=1024).contains(&u.h)
        || !(COLS..=1024).contains(&u.w)
        || !u.h.is_multiple_of(ROWS)
        || !u.w.is_multiple_of(COLS)
        || !at.offset.is_multiple_of(4)
        || (u.n > 1 && !at.n_stride.is_multiple_of(4))
    {
        return false;
    }
    let m_tiles = u.c_out / CHANNELS;
    let Some(z) = u.n.checked_mul(m_tiles).filter(|&z| z <= 65_535) else {
        return false;
    };
    let gx = u.w / COLS;
    let gy = u.h / ROWS;
    if gx.saturating_mul(gy).saturating_mul(z) < MIN_WORKGROUPS {
        return false;
    }
    let w4 = u.w / 4;
    let x_stride4 = if u.n > 1 { at.n_stride / 4 } else { 0 };
    let Some(x_plane4) = u.c_in.checked_mul(u.h).and_then(|v| v.checked_mul(w4)) else {
        return false;
    };
    let Some(y_stride4) = u.c_out.checked_mul(2 * u.h).and_then(|v| v.checked_mul(2 * w4)) else {
        return false;
    };
    let x_end4 = (u.n - 1)
        .checked_mul(x_stride4)
        .and_then(|s| s.checked_add(at.offset / 4))
        .and_then(|s| s.checked_add(x_plane4));
    let y_end4 = u.n.checked_mul(y_stride4);
    let w_end4 = (u.c_in / 4).checked_mul(9).and_then(|v| u.c_out.checked_mul(v));
    x_end4.is_some_and(|v| v <= u32::MAX as usize)
        && y_end4.is_some_and(|v| v <= u32::MAX as usize)
        && w_end4.is_some_and(|v| v <= u32::MAX as usize)
}

/// Dispatch `conv_halo_up2x` for eligible inference `conv2d_up2x` calls, returning `Ok(false)` to fall
/// back to the general `UP2X_PACK` + implicit-GEMM path.
pub(super) fn try_dispatch(
    ctx: &GpuContext,
    u: Up2xDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<bool> {
    if folo_core::is_grad_enabled()
        || (u.dtype == DType::F16 && ctx.tensor_cores())
        || !eligible(u, at)
        || SMEM_BYTES > ctx.caps().max_workgroup_storage
        || y == x
        || y == weight
        || bias.is_some_and(|b| y == b)
    {
        return Ok(false);
    }
    let w4 = u.w / 4;
    let packets = u.c_in / 4;
    let m_tiles = u.c_out / CHANNELS;
    let x_stride4 = if u.n > 1 { at.n_stride / 4 } else { 0 };
    let y_stride4 = u.c_out * (2 * u.h) * (2 * w4);
    let params = push_uz(Params::new(), &[u.h, w4, at.offset / 4, packets, m_tiles, x_stride4, y_stride4])?;
    let groups = [(u.w / COLS) as u32, (u.h / ROWS) as u32, (u.n * m_tiles) as u32];
    let spec = Spec::new().bool("HAS_BIAS", bias.is_some()).f16(u.dtype == DType::F16);
    let kernel = ctx.kernel(&HALO_UP2X, spec)?;
    ctx.dispatch(&kernel, &[x, weight, bias.unwrap_or(ctx.dummy()), y], &params, groups)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::conv::conv2d_up2x;
    use crate::tests::{Rng, draw, f16_dtypes, private_gpu, trace_names, upload_tensor};

    #[test]
    fn halo_up2x_eligibility_and_smem_bounds() {
        const { assert!(SMEM_BYTES <= 16_384) };
        let base = Up2xDesc { n: 1, c_in: 64, h: 128, w: 128, c_out: 32, dtype: DType::F32 };
        let dense = |u: Up2xDesc| ConvInput { offset: 0, n_stride: u.c_in * u.h * u.w };
        for ok in [
            base,
            Up2xDesc { c_in: 128, c_out: 64, h: 64, w: 64, ..base },
            Up2xDesc { c_in: 128, c_out: 128, h: 32, w: 32, ..base },
            Up2xDesc { n: 16, c_in: 128, c_out: 64, h: 16, w: 16, ..base },
            Up2xDesc { c_in: 64, c_out: 64, h: 32, w: 32, ..base },
            Up2xDesc { c_in: 64, c_out: 32, h: 192, w: 320, ..base },
        ] {
            assert!(eligible(ok, dense(ok)), "{ok:?}");
        }
        for bad in [
            Up2xDesc { n: 0, ..base },
            Up2xDesc { c_in: 0, ..base },
            Up2xDesc { c_in: 6, ..base },
            Up2xDesc { c_out: 16, ..base },
            Up2xDesc { h: 14, w: 16, ..base },
            Up2xDesc { h: 16, w: 12, ..base },
            Up2xDesc { n: 1, c_in: 128, c_out: 64, h: 16, w: 16, ..base }, // 8 WGs < MIN_WORKGROUPS
        ] {
            assert!(!eligible(bad, dense(bad)), "{bad:?}");
        }
        assert!(!eligible(base, ConvInput { offset: 2, n_stride: base.c_in * base.h * base.w }));
        let huge_ci = Up2xDesc { c_in: usize::MAX - 3, ..base };
        assert!(!eligible(huge_ci, ConvInput { offset: 0, n_stride: 0 }));
    }

    #[test]
    fn halo_up2x_matches_reference_up2x_f32_and_f16_including_strided_and_nobias() {
        let ctx = private_gpu!();
        ctx.set_tensor_cores(false);
        let mut rng = Rng::new(88213);
        for &dtype in f16_dtypes(&ctx) {
            let tol = if dtype == DType::F16 { 2e-3 } else { 2e-5 };
            for &(n, c_in, c_out, h, w, with_bias) in
                &[(1usize, 128, 128, 32, 32, true), (1, 64, 32, 32, 64, false), (2, 64, 32, 32, 32, true)]
            {
                let u = Up2xDesc { n, c_in, h, w, c_out, dtype };
                let per_img = c_in * h * w;
                let n_stride = per_img + 8;
                let at = ConvInput { offset: 4, n_stride };
                let mut x = vec![f32::NAN; 4 + n * n_stride + 4];
                for bi in 0..n {
                    let s = draw(&mut rng, per_img, 0.2, dtype);
                    x[4 + bi * n_stride..4 + bi * n_stride + per_img].copy_from_slice(&s);
                }
                let wt = draw(&mut rng, c_out * c_in * 9, 0.15, dtype);
                let bi = with_bias.then(|| draw(&mut rng, c_out, 0.2, dtype));
                let gx = upload_tensor(&ctx, &x, dtype);
                let gw = upload_tensor(&ctx, &wt, dtype);
                let gb = bi.as_ref().map(|v| upload_tensor(&ctx, v, dtype));
                let poison = vec![f32::NAN; n * c_out * 4 * h * w];
                let run = || {
                    let gy = upload_tensor(&ctx, &poison, dtype);
                    let names = trace_names(&ctx, || {
                        conv2d_up2x(
                            &ctx,
                            u,
                            (gx.raw(), at),
                            gw.raw(),
                            gb.as_ref().map(|b| b.raw()),
                            gy.raw(),
                        )
                        .unwrap();
                    });
                    (names, gy.to_vec().unwrap())
                };
                // Grad enabled -> general UP2X_PACK + GEMM reference.
                let (ref_names, ref_y) = run();
                assert!(ref_names.contains(&"conv2d_up2x_pack"), "{ref_names:?}");
                // no_grad -> HALO_UP2X single-dispatch.
                let (got_names, got_y) = folo_core::with_no_grad(run);
                assert_eq!(got_names, [HALO_UP2X.name]);
                assert_eq!(got_y.len(), ref_y.len());
                for (idx, (&a, &b)) in got_y.iter().zip(&ref_y).enumerate() {
                    assert!(
                        a.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()),
                        "{u:?} bias={with_bias} idx={idx}: got {a} vs ref {b}"
                    );
                }
                // Aliasing guard rejects in-place output.
                folo_core::with_no_grad(|| {
                    assert!(!try_dispatch(&ctx, u, (gx.raw(), at), gw.raw(), None, gx.raw()).unwrap());
                });
            }
        }
    }
}
