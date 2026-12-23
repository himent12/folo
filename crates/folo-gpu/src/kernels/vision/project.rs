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
  let off = (b * out_ch + c) * area + fine_pos;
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
    pub batch: usize,
    lo: usize,
    hi: usize,
    detail: usize,
    pub out: usize,
    pub h: usize,
    pub w: usize,
}

impl Projection {
    // A row must contain whole pairs of coarse pixels. Match the measured
    // neck entries of the v1 and v2 detector families (`folo-n/s`, `folo2-n/n-plus/s/s-plus`),
    // including the extra P2 detail tap, for any batch `1..=65535` whose buffer indices fit in u32.
    pub(crate) fn new(
        low: &[usize],
        skip: &[usize],
        detail: Option<&[usize]>,
        weight: &[usize],
        bias: &[usize],
    ) -> Option<Self> {
        let &[batch, lo, h, w] = low else {
            return None;
        };
        if !(1..=65535).contains(&batch)
            || !(1..=128).contains(&h)
            || !(2..=128).contains(&w)
            || !w.is_multiple_of(2)
            || !(128..=6400).contains(&(h * w))
        {
            return None;
        }
        let &[sb, hi, sh, sw] = skip else {
            return None;
        };
        if sb != batch || (sh, sw) != (h * 2, w * 2) {
            return None;
        }
        let detail = match detail {
            None => 0,
            Some(&[db, d, dh, dw]) if db == batch && matches!(d, 32 | 64) && (dh, dw) == (sh, sw) => d,
            _ => return None,
        };
        let out = match (lo, hi, detail) {
            (256, 128, 0) | (192, 128, 0) | (256, 256, 64) | (256, 256, 0) => 128,
            (128, 128, 0) | (128, 128, 32) => 64,
            (384, 256, 0) | (512, 256, 0) => 256,
            _ => return None,
        };
        if weight != [out, lo + hi + detail, 1, 1] || bias != [out] {
            return None;
        }
        let area = h * w;
        let max_fine_ch = hi.max(detail).max(out);
        let max_vec_idx = batch.checked_mul(max_fine_ch)?.checked_mul(area)?;
        let max_coarse_idx = batch.checked_mul(lo)?.checked_mul(area / 2)?;
        if max_vec_idx.max(max_coarse_idx) > u32::MAX as usize
            || batch.checked_mul(max_fine_ch)?.checked_mul(4 * area).is_none()
        {
            return None;
        }
        Some(Self { batch, lo, hi, detail, out, h, w })
    }

    /// Whether `project_upcat2x` is strictly faster than `upsample_nearest2d + coop_gemm_cat` under F16
    /// tensor cores (calibrated empirically on RTX 4080 SUPER via `cargo bench -p folo-gpu --bench project`).
    pub(crate) fn prefer_over_coop(&self) -> bool {
        false
    }

    pub(crate) fn run(&self, ctx: &GpuContext, bufs: [&wgpu::Buffer; 6], dt: DType) -> Result<()> {
        let Self { batch, lo, hi, detail, out, h, w } = *self;
        let area = h * w;
        let len = [
            batch * lo * area,
            batch * hi * 4 * area,
            batch * detail * 4 * area,
            (lo + hi + detail) * out,
            out,
            batch * out * 4 * area,
        ];
        for (buf, len) in bufs.into_iter().zip(len) {
            check_buf(buf, len, dt, "project_upcat2x")?;
        }
        let k = ctx.kernel(&PROJECT, Spec::new().f16(dt == DType::F16))?;
        let params = Params::new().uz(lo)?.uz(area)?.uz(w / 2)?.uz(hi + detail)?.uz(hi)?.uz(out)?;
        ctx.dispatch(&k, &bufs, &params, [area.div_ceil(16) as u32, (out / 64) as u32, batch as u32])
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
    // workgroup boundary, batch boundaries, and the final partial tile in both spatial axes.
    fn check_pixels(p: &Projection, inputs: [&[f32]; 5], y: &[f32], tol: f32) {
        let [x, skip, detail, weights, bias] = inputs;
        let a = p.h * p.w;
        let k = p.lo + p.hi + p.detail;
        for bi in 0..p.batch {
            let xb = &x[bi * p.lo * a..(bi + 1) * p.lo * a];
            let sb = &skip[bi * p.hi * 4 * a..(bi + 1) * p.hi * 4 * a];
            let db =
                if p.detail > 0 { &detail[bi * p.detail * 4 * a..(bi + 1) * p.detail * 4 * a] } else { &[] };
            let yb = &y[bi * p.out * 4 * a..(bi + 1) * p.out * 4 * a];
            for o in [0, 1, 63, p.out - 1] {
                for r in [0, 1, 2, 2 * p.h - 1] {
                    for col in [0, 1, 2, 2 * p.w - 1] {
                        let coarse = (r / 2) * p.w + col / 2;
                        let fine = r * 2 * p.w + col;
                        let values = xb[coarse..]
                            .iter()
                            .step_by(a)
                            .chain(sb[fine..].iter().step_by(4 * a))
                            .chain(db.iter().skip(fine).step_by(4 * a));
                        let w = &weights[o * k..(o + 1) * k];
                        let z = values.zip(w).fold(0., |s, (v, t)| v.mul_add(*t, s)) + bias[o];
                        let want = z / (1. + (-z).exp());
                        let got = yb[o * 4 * a + fine];
                        assert!(
                            (want - got).abs() <= tol,
                            "batch {bi} channel {o}, ({r}, {col}): {got} != {want}"
                        );
                    }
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
        // folo2-n / folo2-n-plus spec-3 neck entries (B=1 and B=16).
        for b in [1usize, 4, 16] {
            assert!(
                Projection::new(&[b, 192, 20, 20], &[b, 128, 40, 40], None, &[128, 320, 1, 1], &[128])
                    .is_some()
            );
            assert!(
                Projection::new(
                    &[b, 128, 40, 40],
                    &[b, 128, 80, 80],
                    Some(&[b, 32, 80, 80]),
                    &[64, 288, 1, 1],
                    &[64],
                )
                .is_some()
            );
            assert!(
                Projection::new(&[b, 512, 20, 20], &[b, 256, 40, 40], None, &[256, 768, 1, 1], &[256])
                    .is_some()
            );
            assert!(
                Projection::new(&[b, 256, 40, 40], &[b, 256, 80, 80], None, &[128, 512, 1, 1], &[128])
                    .is_some()
            );
        }
        for (l, h, w) in [(64, 20, 20), (128, 8, 8), (128, 40, 39), (256, 12, 0), (128, 100, 100)] {
            assert!(!valid(l, h, w));
        }
        let check = |a: [usize; 4], b: [usize; 4], c: [usize; 4], d: [usize; 1]| {
            Projection::new(&a, &b, None, &c, &d).is_none()
        };
        let x = [1, 128, 40, 40];
        let skip = [1, 128, 80, 80];
        let w = [64, 256, 1, 1];
        assert!(check([0, 128, 40, 40], [0, 128, 80, 80], w, [64]));
        assert!(check([65536, 128, 40, 40], [65536, 128, 80, 80], w, [64]));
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
            for (batch, lo, hi, detail, out, h, w) in [
                (1, 256, 128, 0, 128, 19, 18),
                (1, 128, 128, 0, 64, 16, 24),
                (1, 384, 256, 0, 256, 12, 14),
                (1, 256, 256, 64, 128, 17, 18),
                (4, 192, 128, 0, 128, 19, 18),
                (4, 128, 128, 32, 64, 17, 18),
                (3, 256, 256, 64, 128, 15, 16),
                (4, 512, 256, 0, 256, 12, 14),
            ] {
                let k = lo + hi + detail;
                let a = h * w;
                let p = Projection::new(
                    &[batch, lo, h, w],
                    &[batch, hi, 2 * h, 2 * w],
                    (detail > 0).then_some(&[batch, detail, 2 * h, 2 * w]),
                    &[out, k, 1, 1],
                    &[out],
                )
                .unwrap();
                let data = [batch * lo * a, batch * hi * 4 * a, batch * detail * 4 * a, out * k, out]
                    .map(|n| draw(&mut rng, n, 0.15, dt));
                let input = |i: usize| upload_tensor(&ctx, &data[i], dt);
                let x = input(0);
                let skip = input(1);
                let extra = (detail > 0).then(|| input(2));
                let wt = input(3);
                let bias = input(4);
                let poison = vec![f32::NAN; batch * out * 4 * a];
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
                let up = upload_tensor(&ctx, &vec![f32::NAN; batch * lo * 4 * a], dt);
                upsample_nearest2d(&ctx, x.raw(), up.raw(), batch * lo, h, w, h * 2, w * 2, dt).unwrap();
                let z = upload_tensor(&ctx, &poison, dt);
                let d = GemmDesc {
                    dtype: dt,
                    act: UnaryOp::Silu,
                    bias: GemmBias::Row,
                    a: crate::kernels::gemm::BatchStrides::default(),
                    ..GemmDesc::new(out, 4 * a, k, false, false, batch)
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
                        "b={batch} ({lo},{hi},{detail}->{out}) {dt:?}: {r} != {s}"
                    );
                }
            }
        }
    }
}
