//! Split-K pointwise dW dispatch, shader validation and small-shape parity.

use std::cell::Cell;

use super::*;
use crate::tests::{CellGuard, Rng, conv_desc, empty, sq, upload_tensor};
use crate::{GpuOptions, GpuTensor, UnaryOp};

thread_local! {
    static FORCE_GENERIC: Cell<bool> = const { Cell::new(false) };
    static FORCE_SMALL: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn override_route(wide: bool) -> bool {
    !FORCE_GENERIC.get() && (wide || FORCE_SMALL.get())
}

// (plane side, input channels, output channels, splits, K chunk)
const CASES: [(usize, usize, usize, usize, usize); 4] =
    [(20, 960, 960, 5, 2560), (20, 1600, 960, 3, 4288), (20, 1920, 960, 3, 4288), (40, 1280, 640, 6, 8544)];

fn desc(n: usize, side: usize, ci: usize, co: usize) -> Conv2dDesc {
    conv_desc((n, ci, side, side, co, 1, sq(1, 1, 0)), UnaryOp::Identity, DType::F16)
}

#[test]
fn teacher_plans_and_shaders() {
    use crate::pipeline::render;
    use wgpu::naga::{front::wgsl, valid};

    for (side, ci, co, splits, chunk) in CASES {
        let d = desc(32, side, ci, co);
        assert!(wide_pointwise(&d));
        assert!(!wide_pointwise(&desc(16, side, ci, co)));
        assert!(!wide_pointwise(&desc(32, side, 512, co)));
        assert!(!wide_pointwise(&Conv2dDesc { groups: 2, ..d }));
        assert!(!wide_pointwise(&Conv2dDesc { win: sq(3, 1, 1), ..d }));
        let cfg =
            conv_tile(pick_config_weight_grad(co, ci), (co, ci), true, crowded(co, ci, 32).then_some(10));
        assert_eq!(cfg, CoopConfig::C128X64_S4);
        let tile = (cfg.bm, cfg.bn, cfg.bk);
        assert!(!conv::can_pointwise_wgrad(&d, cfg.bk as usize, ci * co));
        let mut g = GemmDesc::new(co, ci, d.n * side * side, false, false, 1);
        g.dtype = d.dtype;
        g.lda = side * side;
        let mut plan = conv::plan_wgrad_launch(
            &d,
            &g,
            (side, side),
            (cfg.bm, cfg.bn, cfg.bk, cfg.weight()),
            MAX_WG,
            false,
        )
        .unwrap();
        assert!(!plan.per_img);
        assert_eq!((plan.sp, plan.total_slabs), (splits, splits));
        assert_eq!(bytemuck::cast_slice::<_, u32>(plan.p.bytes())[29] as usize, chunk);
        for b_col in [true, false] {
            for vec_b in [true, false] {
                plan.vec_abc.1 = vec_b;
                let spec = plan
                    .spec(base_spec(&g, DType::F32, cfg, false), &d, tile, (side, side))
                    .bool("B_COL", b_col)
                    .u32("WG_RUN", 8);
                let src = render(&COOP, &spec);
                assert_eq!(src.contains("MB: array<vec4<f16>>"), vec_b);
                assert_eq!(src.contains("let wih0"), !vec_b);
                let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
                    .validate(&module)
                    .unwrap();
            }
        }
    }
}

fn run(ctx: &GpuContext, d: &Conv2dDesc, x: &GpuTensor, dy: &GpuTensor, dw: &GpuTensor, generic: bool) {
    let _guard = CellGuard::set(&FORCE_GENERIC, generic);
    conv::conv2d_backward_weight_as(ctx, d, x.raw(), dy.raw(), dw.raw(), dw.dtype()).unwrap();
}

// Trace outside the timer. A cooperative build failure must never be measured
// as a winner via the automatic fallback.
fn checked(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &GpuTensor,
    dy: &GpuTensor,
    out: DType,
    splits: usize,
) -> [GpuTensor; 2] {
    let outputs = [true, false].map(|generic| {
        let dw = empty(ctx, d.c_in * d.c_out, out);
        ctx.trace_begin();
        run(ctx, d, x, dy, &dw, generic);
        let ops = ctx.trace_end();
        assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
        assert_eq!(ops.len(), 2);
        assert_eq!((ops[0].name, ops[1].name), ("coop_gemm", "conv2d_wgrad_reduce"));
        assert_eq!(ops[0].groups[2] as usize, splits);
        let spec = &ops[0].spec;
        for key in ["CONV_MODE=3", "OUT_F16=0", if generic { "VEC_B=0" } else { "VEC_B=1" }] {
            assert!(spec.contains(key), "missing {key} in {spec}");
        }
        dw
    });
    let a = outputs[0].to_vec().unwrap();
    let b = outputs[1].to_vec().unwrap();
    let mut nonzero = 0;
    for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
        assert!(a.is_finite() && a.to_bits() == b.to_bits(), "dW[{i}] generic={a}, vector={b}");
        nonzero += usize::from(a != 0.0);
    }
    assert!(nonzero > 0);
    println!(
        "{}x{} {}->{} {out:?} splits={splits} bitwise equal, nonzero={nonzero}/{}",
        d.h,
        d.w,
        d.c_in,
        d.c_out,
        a.len()
    );
    outputs
}

#[test]
fn small_cross_image_split_and_channel_tail() {
    let Some(base) = crate::tests::ctx() else { return };
    if crate::kernels::coop::adapter_unavailable_reason(base.adapter()).is_some()
        || !GpuOptions::from_env().enable_f16
        || base.caps().max_workgroup_storage < CoopConfig::C64X128.workgroup_bytes()
    {
        return;
    }
    let ctx =
        GpuContext::with_options(&GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() }).unwrap();
    // 16 < BK skips the per-image route. Two images per K tile, one
    // half-tile at the end and a 32-column tail. Integers sum exactly.
    let d = desc(35, 4, 160, 64);
    let mut rng = Rng::new(871);
    let mut data = |c| (0..d.n * c * 16).map(|_| rng.range(-1.49, 1.49).round()).collect::<Vec<_>>();
    let (x, dy) = (data(d.c_in), data(d.c_out));
    let (gx, gy) = (upload_tensor(&ctx, &x, d.dtype), upload_tensor(&ctx, &dy, d.dtype));
    let _guard = CellGuard::set(&FORCE_SMALL, true);
    for out in [DType::F32, DType::F16] {
        let dw = checked(&ctx, &d, &gx, &gy, out, 2)[1].to_vec().unwrap();
        for (i, &got) in dw.iter().enumerate() {
            let (co, ci) = (i / d.c_in, i % d.c_in);
            let mut sum = 0.0;
            for n in 0..d.n {
                for p in 0..16 {
                    sum += x[(n * d.c_in + ci) * 16 + p] * dy[(n * d.c_out + co) * 16 + p];
                }
            }
            assert_eq!(got, sum, "dW[{co},{ci}]");
        }
    }
}
