//! Some shaders need a step that a compiler may cancel, for example `(x + c) - c` to round, or `x - x` to get NaN from
//! infinity. They take the result from bits instead. Without the rounding step of the detection shaders' exponential,
//! scores, boxes and losses are wrong. Some tests ask the driver in use, the others read the shaders.

use super::{R, RW, lanes_prelude};
use crate::DType;
use crate::kernels::ew::LOG1P;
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

/// Writes `1 + E[i]` and `above_one` of it, from one value or from the last lane of four.
static ABOVE_ONE: KernelDef = KernelDef::generated("test_above_one", &[R, RW], |s| {
    let (v, uv, last) =
        if s.get_bool("VEC4") { ("vec4<f32>", "vec4<u32>", ".w") } else { ("f32", "u32", "") };
    format!(
        "alias V = {v};\nalias UV = {uv};\n{LOG1P}
@group(0) @binding(1) var<storage, read> E: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{
    let i = linear_id(wid, nwg, lid, 64u);
    if (i >= pu(0u)) {{ return; }}
    let u = V(1.0) + V(E[i]);
    OUT[2u * i] = u{last}; OUT[2u * i + 1u] = above_one(u){last};
}}
"
    )
});

#[test]
fn above_one_is_the_exact_distance_from_one() {
    let ctx = private_gpu!();
    // From 1, where `u` is 2, down to values that `u` rounds away.
    let es: Vec<f32> = (0..=4096).map(|i| (-i as f32 * (18.0 / 4096.0)).exp()).chain([0.0]).collect();
    for vec4 in [false, true] {
        let (input, out) = (upload_pod(&ctx, &es), ctx.alloc(DType::F32.bytes(2 * es.len())).unwrap());
        let kernel = ctx.kernel(&ABOVE_ONE, Spec::new().bool("VEC4", vec4)).unwrap();
        let groups = ctx.grid_1d(es.len() as u64, 64).unwrap();
        ctx.dispatch(&kernel, &[input.raw(), out.raw()], &Params::new().uz(es.len()).unwrap(), groups)
            .unwrap();
        for (&e, [u, above]) in es.iter().zip(read_pod::<[f32; 2]>(&ctx, out.raw(), es.len())) {
            assert!((1.0..=2.0).contains(&u), "1 + {e} is {u}");
            assert_eq!(above, u - 1.0, "above_one({u}) for e = {e}");
        }
    }
}

/// Drivers that keep the old forms compute the same with them, so this one reads the text too.
#[test]
fn log1p_and_the_nan_marks_come_from_bits() {
    let body = |text: &'static str, name: &str, end: &str| {
        text.split_once(name)
            .and_then(|(_, t)| t.split_once(end))
            .unwrap_or_else(|| panic!("{name} is missing"))
            .0
    };
    let above_one = body(LOG1P, "fn above_one(", "}");
    let cdn = body(include_str!("../vision/cdn_loss/shader.rs"), "fn log1p_f(", "}");
    for (place, text) in [("`above_one` in ew.rs", above_one), ("`log1p_f` in cdn_loss/shader.rs", cdn)] {
        assert!(
            text.contains("(u) - ") && text.contains("0x3f800000u)") && !text.contains("- 1.0"),
            "{place} takes `u - 1` from the bits of `u`. A plain subtraction lets a compiler cancel it against `1 + e`"
        );
    }
    let log1pv = body(LOG1P, "fn log1pv(", "}");
    assert!(
        log1pv.contains("let d = above_one(u);") && !log1pv.contains(" - "),
        "`log1pv` in ew.rs uses `above_one`"
    );

    for (file, text, name) in [
        ("adagn_act.wgsl", include_str!("../../shaders/adagn_act.wgsl"), "fn stats_finish_shifted("),
        (
            "group_norm_stats_part.wgsl",
            include_str!("../../shaders/group_norm_stats_part.wgsl"),
            "fn gn_welford_finish_shifted(",
        ),
    ] {
        let text = body(text, name, "\n}");
        let one_value = text.lines().find(|l| l.contains("if (!VEC)")).expect("the `!VEC` line");
        assert!(
            one_value.contains("select(q4.x, bitcast<f32>(nan_bits), !"),
            "{file}: the mark for a bad value is a NaN from bits. `x - x` lets a compiler make it 0"
        );
        assert!(
            text.contains("let nan_bits = 0x7fc00000u | min(pu(0u), 1u);"),
            "{file}: the NaN depends on a parameter. NVIDIA's compiler folds sums with a NaN that it knows"
        );
    }
}
