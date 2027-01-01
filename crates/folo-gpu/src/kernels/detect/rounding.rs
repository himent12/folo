//! The detection shaders' exponential rounds to a whole number with plain arithmetic. A driver whose compiler cancels
//! that arithmetic returns wrong scores, boxes and losses. One test asks the driver in use, the other reads the shaders.

use super::{R, RW, lanes_prelude};
use crate::DType;
use crate::pipeline::{KernelDef, Params, Spec};
use crate::tests::{private_gpu, read_pod, upload_pod};

/// Writes `exp(X[i])` three times: from `fexp`, and from the first and the last lane of `fexp_v`.
const EXP_SRC: &str = r"@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 64u);
    if (i >= pu(0u)) { return; }
    let lanes = fexp_v(VF(X[i]));
    OUT[3u * i] = fexp(X[i]); OUT[3u * i + 1u] = LANE(lanes, 0u); OUT[3u * i + 2u] = LANE(lanes, LANES - 1u);
}
";

static EXP: KernelDef = KernelDef::generated("test_fexp", &[R, RW], |s| {
    format!("{}{}", lanes_prelude(s, "L", "L_LOAD", None, false), EXP_SRC)
});

/// `exp(x)` from `fexp` and from the first and the last lane of `fexp_v`, for every `x`.
fn on_gpu(ctx: &crate::GpuContext, xs: &[f32], vec4: bool) -> Vec<[f32; 3]> {
    let (input, out) = (upload_pod(ctx, xs), ctx.alloc(DType::F32.bytes(3 * xs.len())).unwrap());
    let kernel = ctx.kernel(&EXP, Spec::new().bool("VEC4", vec4)).unwrap();
    let groups = ctx.grid_1d(xs.len() as u64, 64).unwrap();
    ctx.dispatch(&kernel, &[input.raw(), out.raw()], &Params::new().uz(xs.len()).unwrap(), groups).unwrap();
    read_pod(ctx, out.raw(), xs.len())
}

#[test]
fn the_driver_keeps_the_rounding_step_of_fexp() {
    // Its own context: the shared one must only hold registered kernels (`assert_registered`).
    let ctx = private_gpu!();
    // Up to the largest finite result, and down to the smallest that isn't subnormal: drivers may flush those to zero.
    let xs: Vec<f32> = (0..=32_768).map(|i| -87.3 + i as f32 * (88.7 + 87.3) / 32_768.0).collect();
    for vec4 in [false, true] {
        let error = |x: f32, y: f32| (y as f64 / (x as f64).exp() - 1.0).abs();
        let (mut worst, mut at) = (0.0, (0.0, 1.0));
        for (&x, ys) in xs.iter().zip(on_gpu(&ctx, &xs, vec4)) {
            for y in ys {
                // `total_cmp` puts NaN above every number.
                if error(x, y).total_cmp(&worst).is_gt() {
                    (worst, at) = (error(x, y), (x, y));
                }
            }
        }
        let (x, y) = at;
        assert!(
            worst < 1e-3,
            "{}: this driver's compiler dropped the rounding step of `fexp` (detect_common.wgsl, detect_lanes.wgsl), so \
             detection scores, boxes and losses are wrong on it: exp({x}) is {y}, not {} ({:+.0}%)",
            ctx.summary().name,
            x.exp(),
            100.0 * (y as f64 / (x as f64).exp() - 1.0)
        );
        // Drivers without a fused `fma` may also merge the two steps of the range reduction. That costs 4e-6 at most.
        assert!(worst < 1e-5, "fexp({x}) is {y}, not {}: relative error {worst:e}", x.exp());
    }
}

/// A driver that keeps the subtraction passes the test above with the old form too, so this one reads the text.
#[test]
fn fexp_takes_its_whole_number_from_the_bits() {
    for (file, text, name, number) in [
        (
            "detect_common.wgsl",
            include_str!("../../shaders/detect_common.wgsl"),
            "fn fexp(",
            "let n = f32(ni);",
        ),
        (
            "detect_lanes.wgsl",
            include_str!("../../shaders/detect_lanes.wgsl"),
            "fn fexp_v(",
            "let n = VF(ni);",
        ),
    ] {
        // `ni` alone proves nothing: the exponent needs it in the old form too.
        let body = text.split_once(name).and_then(|(_, t)| t.split_once("\n}")).expect("the function").0;
        assert!(
            body.matches("12582912").count() == 1
                && body.matches("let n = ").count() == 1
                && body.contains(number),
            "{file}: `fexp` adds 12582912.0 once and takes the whole number from the bits of the sum (`{number}`). \
             Subtracting it again lets a compiler drop both steps, and then the scores are wrong"
        );
    }
}
