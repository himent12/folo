use std::collections::BTreeMap;

use super::*;
use crate::model::blocks::Init;
use crate::model::quant::cache::BoundaryGrids;
use crate::model::quant::{Calibration, Method};
use folo_core::rng::Rng;

fn test_plan(
    ranges: BTreeMap<String, [f32; 2]>,
    channel_ranges: BTreeMap<String, Vec<[f32; 2]>>,
) -> Int8Plan {
    Int8Plan::new(Calibration {
        version: VERSION_V2,
        method: Method::MinMax,
        images: 1,
        ranges,
        channel_ranges,
        u8_stem: true,
        f32_convs: Vec::new(),
        weights: None,
    })
}

fn test_exec<'a>(plan: &'a Int8Plan, pool: &Rc<RefCell<ScratchPool>>) -> Int8<'a> {
    Int8 {
        plan,
        rgb0_input: None,
        pool: Rc::clone(pool),
        conv_step: Cell::new(0),
        boundary_step: Cell::new(0),
    }
}

fn fused_conv(rng: &mut Rng, ci: usize, co: usize, k: usize, s: usize) -> ConvBnAct {
    let mut conv = Init::new(rng).conv(ci, co, k, s);
    conv.fuse_().unwrap();
    conv
}

fn test_act<'a>(pool: &Rc<RefCell<ScratchPool>>, c: usize) -> QActU8<'a> {
    let bg = Arc::new(BoundaryGrids::new(vec![Grid::from_range(-1.0, 1.0); c]));
    let buf = pool.borrow_mut().take_buf(1, c, 16);
    QActU8::new(pool, buf, [1, c, 4, 4], GridOwner::Owned(bg))
}

/// Weight and bias views sharing the same underlying storage `RwLock` must never deadlock during `qconv` or
/// `qstem` packing (cache miss) or lookup (cache hit).
#[test]
fn aliased_weight_and_bias_storage_does_not_deadlock() {
    let mut rng = Rng::seed(99);
    let plan = test_plan(BTreeMap::new(), BTreeMap::new());
    let pool = Rc::new(RefCell::new(ScratchPool::default()));
    let exec = test_exec(&plan, &pool);

    // Aliased conv (`bias` is a view into `weight`'s own storage).
    let mut conv = fused_conv(&mut rng, 8, 8, 3, 1);
    conv.conv.bias = Some(conv.conv.weight.reshape([8 * 8 * 9]).unwrap().narrow(0, 0, 8).unwrap());
    let act = test_act(&pool, 8);
    let (first, second) = (exec.qconv(&conv, &[&act]).unwrap(), exec.qconv(&conv, &[&act]).unwrap());
    assert!(Arc::ptr_eq(&first, &second), "second qconv call must hit cache");

    // Aliased stem (`bias` is a view into `weight`'s own storage).
    let mut stem = fused_conv(&mut rng, 3, 16, 3, 2);
    stem.conv.bias = Some(stem.conv.weight.reshape([16 * 3 * 9]).unwrap().narrow(0, 0, 16).unwrap());
    let ((s1, l1), (s2, l2)) = (load_qstem(&stem).unwrap(), load_qstem(&stem).unwrap());
    assert!(Arc::ptr_eq(&s1, &s2) && l1.is_some() && l2.is_some(), "second qstem call must hit cache");
}

/// Simulates an overlapping write completing between weight packing and `ScratchPool` step-cache insertion:
/// because liveness tracks `Weak` refs to the derived cache entries owned by each tensor's storage lock,
/// storing a pre-write handle after a concurrent weight or bias write must immediately miss on lookup.
#[test]
fn scratch_pool_step_cache_rejects_overlapping_write_race() {
    let mut rng = Rng::seed(2025);
    let plan = test_plan(BTreeMap::new(), BTreeMap::new());
    let pool = Rc::new(RefCell::new(ScratchPool::default()));
    let exec = test_exec(&plan, &pool);

    // 1. Overlapping weight write and overlapping bias write for a conv entry.
    let (conv, act) = (fused_conv(&mut rng, 8, 8, 1, 1), test_act(&pool, 8));
    let (cv, parts) = (ConvView::from_cba(&conv), [&act]);
    let part_specs = [(&act.m.bg.as_ref().grids, act.m.grid_offset, act.m.dims[1])];
    for (target, val) in [
        (&conv.conv.weight, Tensor::full([8, 8, 1, 1], 0.25)),
        (conv.conv.bias.as_ref().unwrap(), Tensor::full([8], 1.5)),
    ] {
        let (qc, live) = exec.qconv_view(cv, &parts).unwrap();
        target.copy_from(&val).unwrap();
        pool.borrow_mut().store_conv(0, cv, &part_specs, true, live.unwrap(), qc);
        assert!(!pool.borrow().conv_hit(0, cv, &part_specs, true));
    }

    // 2. Overlapping weight write and overlapping bias write for a stem entry.
    let stem = fused_conv(&mut rng, 3, 16, 3, 2);
    for (target, val) in [
        (&stem.conv.weight, Tensor::full([16, 3, 3, 3], 0.125)),
        (stem.conv.bias.as_ref().unwrap(), Tensor::full([16], -0.5)),
    ] {
        let (qs, live) = load_qstem(&stem).unwrap();
        target.copy_from(&val).unwrap();
        pool.borrow_mut().store_stem(&stem, live.unwrap(), qs);
        assert!(!pool.borrow().stem_hit(&stem));
    }
}

/// Per-step `ScratchPool` conv and stem caches must invalidate immediately when a weight or bias tensor is
/// mutated in place, never returning stale packed outputs.
#[test]
fn scratch_pool_step_cache_invalidates_on_in_place_weight_mutation() {
    let (mut rng, plan, pool) = (
        Rng::seed(123),
        test_plan(BTreeMap::new(), BTreeMap::new()),
        Rc::new(RefCell::new(ScratchPool::default())),
    );
    let conv = fused_conv(&mut rng, 8, 8, 1, 1);
    let bg = Arc::new(BoundaryGrids::new(vec![Grid::from_range(-1.0, 1.0); 8]));
    let run_once = || -> Vec<f32> {
        let act = QActU8::from_f32(
            &pool,
            &Tensor::full([1, 8, 4, 4], 0.5),
            super::act::GridMeta::from_bg([1, 8, 4, 4], GridOwner::Owned(Arc::clone(&bg))),
        )
        .unwrap();
        let mut out = vec![0.0f32; 8 * 16];
        test_exec(&plan, &pool)
            .run_view("c", ConvView::from_cba(&conv), &[&act], None, QOut::F32 { data: &mut out })
            .unwrap();
        out
    };
    let y1 = run_once();
    assert_eq!(y1, run_once());
    conv.conv.weight.copy_from(&Tensor::full([8, 8, 1, 1], 0.0)).unwrap();
    let y3 = run_once();
    assert_ne!(y1, y3);
    if let Some(bias) = &conv.conv.bias {
        bias.copy_from(&Tensor::full([8], 2.0)).unwrap();
        assert_ne!(y3, run_once());
    }
}

/// When `attend_and_pe_q` or `hyper_attend_and_scene_q_impl` falls back from the fused C4 path to the tensor
/// path, `boundary_step` must increment strictly once (reusing the fetched `GridOwner` instead of calling
/// `boundary_for` a second time).
#[test]
fn boundary_step_increments_once_on_attend_and_hyper_fallback() {
    use crate::model::blocks::{Attention, Fuse};
    use crate::model::v2::HyperContext;

    let mut rng = Rng::seed(77);
    let plan = test_plan(
        BTreeMap::from([("attn.pin".into(), [-1.0, 1.0]), ("hyper.pin".into(), [-1.0, 1.0])]),
        BTreeMap::from([
            ("attn.pin".into(), vec![[-1.0, 1.0]; 16]),
            ("hyper.pin".into(), vec![[-1.0, 1.0]; 16]),
        ]),
    );
    let pool = Rc::new(RefCell::new(ScratchPool::default()));
    let mut exec = test_exec(&plan, &pool);

    let mut attn = Attention::new(16, 1, &mut Init::new(&mut rng)).unwrap();
    attn.fuse_().unwrap();
    let qkv =
        Tensor::rand_uniform([1, attn.heads * (2 * attn.key_dim + attn.head_dim), 4, 4], -0.5, 0.5, &mut rng);
    assert_eq!(exec.boundary_step.get(), 0);
    let _ = exec.attend_and_pe_q(&attn, &qkv, [1, 16, 4, 4], "attn.pin", false).unwrap();
    assert_eq!(exec.boundary_step.get(), 1);

    let mut h_ctx = HyperContext::new(32, 4, &mut Init::new(&mut rng));
    h_ctx.fuse_().unwrap();
    let av = Tensor::rand_uniform([1, h_ctx.m_edges + h_ctx.c_g, 4, 4], -0.5, 0.5, &mut rng);
    let _ = exec.hyper_attend_and_scene_q(&h_ctx, &av, [1, 32, 4, 4], "hyper.pin", false).unwrap();
    assert_eq!(exec.boundary_step.get(), 2);
}
