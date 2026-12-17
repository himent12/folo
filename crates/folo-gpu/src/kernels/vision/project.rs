//! Fused 2× nearest expansion and top-down 1×1 projection.
use super::{DType, GpuContext, KernelDef, Params, R, RW, Result, Source, Spec, check_buf, emit_binds};
use std::fmt::Write;

pub(super) static PROJECT: KernelDef = KernelDef {
    name: "project_upcat2x",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|_| source()),
};

/// Keep both halves of the dot product in channel order. Unroll the
/// shared-memory reads so register indices stay constant.
fn products(prefix: bool) -> String {
    let mut s = String::new();
    for i in 0..16 {
        s.push_str("{\n");
        if prefix {
            let _ = writeln!(s, "let x = tile[{i}u * TX + tx].xy;");
        } else {
            let _ =
                writeln!(s, "let x = tile[{}u * TX + tx]; let y = tile[{}u * TX + tx];", 2 * i, 2 * i + 1);
        }
        for j in 0..4 {
            let _ = writeln!(s, "let g{j} = wt[{i}u * (BM + 1u) + ty + {j}u * TY];");
            if prefix {
                let _ = writeln!(s, "v{j} = fma(vec2<f32>(g{j}), x, v{j});");
            } else {
                let _ = writeln!(
                    s,
                    "a{j} = fma(vec4<f32>(g{j}), x, a{j}); b{j} = fma(vec4<f32>(g{j}), y, b{j});"
                );
            }
        }
        s.push_str("}\n");
    }
    s
}

fn source() -> String {
    let mut store = String::new();
    for j in 0..4 {
        let _ = writeln!(
            store,
            r#"{{
  let c = row + ty + {j}u * TY;
  let off = c * area + fine_pos;
  let t = vec4<f32>(f32(bias[c]));
  let u = a{j} + t;
  let v = b{j} + t;
  dst[off] = vec4<T>(u / (vec4<f32>(1.) + exp(-u)));
  dst[off + pitch] = vec4<T>(v / (vec4<f32>(1.) + exp(-v)));
}}"#
        );
    }
    let mut s = emit_binds(
        &[
            ("coarse", "vec2<T>"),
            ("skip", "vec4<T>"),
            ("detail", "vec4<T>"),
            ("coeff", "vec4<T>"),
            ("bias", "T"),
        ],
        &[("dst", "vec4<T>")],
    );
    s.push_str(
        &include_str!("../../shaders/project_upcat2x.wgsl")
            .replace("// PREFIX", &products(true))
            .replace("// SUFFIX", &products(false))
            .replace("// STORES", &store),
    );
    s
}

pub(crate) struct Projection {
    lo: usize,
    hi: usize,
    detail: usize,
    pub out: usize,
    pub h: usize,
    pub w: usize,
}

impl Projection {
    // A row must contain whole pairs of coarse pixels. Match the two
    // measured neck entries of each family, including the extra P2 tap.
    pub(crate) fn new(
        low: &[usize],
        skip: &[usize],
        detail: Option<&[usize]>,
        weight: &[usize],
        bias: &[usize],
    ) -> Option<Self> {
        let &[1, lo, h, w] = low else {
            return None;
        };
        if !(1..=128).contains(&h)
            || !(2..=128).contains(&w)
            || !w.is_multiple_of(2)
            || !(128..=6400).contains(&(h * w))
        {
            return None;
        }
        let &[1, hi, sh, sw] = skip else {
            return None;
        };
        if (sh, sw) != (h * 2, w * 2) {
            return None;
        }
        let detail = match detail {
            None => 0,
            Some(&[1, 64, dh, dw]) if (dh, dw) == (sh, sw) => 64,
            _ => return None,
        };
        let out = match (lo, hi, detail) {
            (256, 128, 0) | (256, 256, 64) => 128,
            (128, 128, 0) => 64,
            (384, 256, 0) => 256,
            _ => return None,
        };
        if weight != [out, lo + hi + detail, 1, 1] || bias != [out] {
            return None;
        }
        Some(Self { lo, hi, detail, out, h, w })
    }

    pub(crate) fn run(&self, ctx: &GpuContext, bufs: [&wgpu::Buffer; 6], dt: DType) -> Result<()> {
        let Self { lo, hi, detail, out, h, w } = *self;
        let area = h * w;
        let len =
            [lo * area, hi * 4 * area, detail * 4 * area, (lo + hi + detail) * out, out, out * 4 * area];
        for (buf, len) in bufs.into_iter().zip(len) {
            check_buf(buf, len, dt, "project_upcat2x")?;
        }
        let k = ctx.kernel(&PROJECT, Spec::new().f16(dt == DType::F16))?;
        let params = Params::new().uz(lo)?.uz(area)?.uz(w / 2)?.uz(hi + detail)?.uz(hi)?;
        ctx.dispatch(&k, &bufs, &params, [area.div_ceil(16) as u32, (out / 64) as u32, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UnaryOp;
    use crate::kernels::gemm::{GemmBias, GemmDesc};
    use crate::kernels::gemm_cat::{CatPart, gemm_cat};
    use crate::kernels::layout::upsample_nearest2d;
    use crate::tests::{Rng, draw, f16_dtypes, private_gpu, upload_tensor};

    // Independent indexing check. Cross a coarse pixel boundary, the first
    // workgroup boundary and the final partial tile in both spatial axes.
    fn check_pixels(p: &Projection, inputs: [&[f32]; 5], y: &[f32], tol: f32) {
        let [x, skip, detail, weights, bias] = inputs;
        let a = p.h * p.w;
        let k = p.lo + p.hi + p.detail;
        for o in [0, 1, 63, p.out - 1] {
            for r in [0, 1, 2, 2 * p.h - 1] {
                for col in [0, 1, 2, 2 * p.w - 1] {
                    let coarse = (r / 2) * p.w + col / 2;
                    let fine = r * 2 * p.w + col;
                    let values = x[coarse..]
                        .iter()
                        .step_by(a)
                        .chain(skip[fine..].iter().step_by(4 * a))
                        .chain(detail.iter().skip(fine).step_by(4 * a));
                    let w = &weights[o * k..(o + 1) * k];
                    let z = values.zip(w).fold(0., |s, (v, t)| v.mul_add(*t, s)) + bias[o];
                    let want = z / (1. + (-z).exp());
                    let got = y[o * 4 * a + fine];
                    assert!((want - got).abs() <= tol, "channel {o}, ({r}, {col}): {got} != {want}");
                }
            }
        }
    }

    #[test]
    fn only_measured_neck_pairs() {
        let valid = |l, h, w| {
            Projection::new(&[1, l, h, w], &[1, 128, h * 2, w * 2], None, &[l / 2, l + 128, 1, 1], &[l / 2])
                .is_some()
        };
        assert!(valid(256, 20, 20) && valid(128, 24, 40));
        for (l, h, w) in [(64, 20, 20), (128, 8, 8), (128, 40, 39), (256, 12, 0), (128, 100, 100)] {
            assert!(!valid(l, h, w));
        }
        let check = |a: [usize; 4], b: [usize; 4], c: [usize; 4], d: [usize; 1]| {
            Projection::new(&a, &b, None, &c, &d).is_none()
        };
        let x = [1, 128, 40, 40];
        let skip = [1, 128, 80, 80];
        let w = [64, 256, 1, 1];
        assert!(check([2, 128, 40, 40], skip, w, [64]));
        assert!(check(x, [1, 128, 80, 78], w, [64]));
        assert!(check(x, skip, [64, 256, 3, 3], [64]));
        assert!(check(x, skip, w, [63]));
        let valid = |detail: Option<&[usize]>| {
            Projection::new(&[1, 256, 40, 40], &[1, 256, 80, 80], detail, &[128, 576, 1, 1], &[128]).is_some()
        };
        assert!(valid(Some(&[1, 64, 80, 80])));
        assert!(
            !valid(None)
                && !valid(Some(&[1, 64, 80, 78]))
                && !valid(Some(&[2, 64, 80, 80]))
                && !valid(Some(&[1, 0, 80, 80]))
        );
    }

    #[test]
    fn coarse_prefix_matches_full_gemm_on_rectangles_and_tail_groups() {
        let ctx = private_gpu!();
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        ctx.set_tensor_cores(false);
        let _g = folo_core::no_grad();
        let mut rng = Rng::new(534);
        for &dt in f16_dtypes(&ctx) {
            for (lo, hi, detail, out, h, w) in [
                (256, 128, 0, 128, 19, 18),
                (128, 128, 0, 64, 16, 24),
                (384, 256, 0, 256, 12, 14),
                (256, 256, 64, 128, 17, 18),
            ] {
                let k = lo + hi + detail;
                let a = h * w;
                let p = Projection::new(
                    &[1, lo, h, w],
                    &[1, hi, 2 * h, 2 * w],
                    (detail > 0).then_some(&[1, detail, 2 * h, 2 * w]),
                    &[out, k, 1, 1],
                    &[out],
                )
                .unwrap();
                let data = [lo * a, hi * 4 * a, detail * 4 * a, out * k, out]
                    .map(|n| draw(&mut rng, n, 0.15, dt));
                let input = |i: usize| upload_tensor(&ctx, &data[i], dt);
                let x = input(0);
                let skip = input(1);
                let extra = (detail > 0).then(|| input(2));
                let wt = input(3);
                let bias = input(4);
                let poison = vec![f32::NAN; out * 4 * a];
                let y = upload_tensor(&ctx, &poison, dt);
                p.run(
                    &ctx,
                    [
                        x.raw(),
                        skip.raw(),
                        extra.as_ref().map_or(ctx.dummy(), |v| v.raw()),
                        wt.raw(),
                        bias.raw(),
                        y.raw(),
                    ],
                    dt,
                )
                .unwrap();
                let actual = y.to_vec().unwrap();
                let up = upload_tensor(&ctx, &vec![f32::NAN; lo * 4 * a], dt);
                upsample_nearest2d(&ctx, x.raw(), up.raw(), lo, h, w, h * 2, w * 2, dt).unwrap();
                let z = upload_tensor(&ctx, &poison, dt);
                let d = GemmDesc {
                    dtype: dt,
                    act: UnaryOp::Silu,
                    bias: GemmBias::Row,
                    ..GemmDesc::new(out, 4 * a, k, false, false, 1)
                };
                let mut parts = vec![
                    CatPart { buf: up.raw(), rows: lo, offset: 0, outer: lo * 4 * a },
                    CatPart { buf: skip.raw(), rows: hi, offset: 0, outer: hi * 4 * a },
                ];
                if let Some(extra) = &extra {
                    parts.push(CatPart { buf: extra.raw(), rows: detail, offset: 0, outer: detail * 4 * a });
                }
                gemm_cat(&ctx, &d, wt.raw(), &parts, Some(bias.raw()), z.raw(), None).unwrap();
                let strict = ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan";
                let tol = if dt == DType::F16 { 0.001 } else { 2e-6 };
                check_pixels(&p, data.each_ref().map(Vec::as_slice), &actual, tol);
                for (r, s) in actual.into_iter().zip(z.to_vec().unwrap()) {
                    assert!(
                        (r - s).abs() <= tol && (!strict || r.to_bits() == s.to_bits()),
                        "{dt:?}: {r} != {s}"
                    );
                }
            }
        }
    }
}
