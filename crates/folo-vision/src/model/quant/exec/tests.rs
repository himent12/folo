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

/// Fused `stem_v2_impl` (`q8::stem_spd12_f32` and `q8::stem_spd12_u8`) must match the unpacked
/// `pack_*_to_spd12_c4` + `q8::conv` path bit-for-bit, share the `ScratchPool` step-cache slot across `f32`
/// and `rgb0_u8` calls, invalidate immediately on in-place weight or bias mutation, and fall back cleanly
/// when a `spd: true` stem is not `1×1 s1 p0`.
#[test]
fn stem_v2_fused_spd12_matches_pack_plus_conv_and_invalidates_on_mutation() {
    use crate::model::blocks::Fuse;
    use crate::model::v2::StemV2;

    let mut rng = Rng::seed(0x57E2_1201);
    let (n, h, w, o) = (2usize, 10usize, 50usize, 16usize);
    let (oh, ow) = (h / 2, w / 2);
    let mut stem = StemV2::new(3, o, true, &mut Init::new(&mut rng));
    stem.fuse_().unwrap();

    let ch_ranges: Vec<[f32; 2]> = (0..o).map(|i| [-1.5 - 0.05 * i as f32, 3.0 + 0.08 * i as f32]).collect();
    let plan = test_plan(
        BTreeMap::from([("stem".into(), [-2.0, 4.5])]),
        BTreeMap::from([("stem".into(), ch_ranges)]),
    );
    let pool = Rc::new(RefCell::new(ScratchPool::default()));

    let x_f32 = Tensor::rand_uniform([n, 3, h, w], -0.05, 1.05, &mut rng);
    let mut x_rgb0 = vec![0u32; n * h * w];
    x_f32.with_f32_slice(|v| q8::pack_f32_to_rgb0_u8(v, n, h, w, &mut x_rgb0)).unwrap();

    let run_stem = |rgb0: Option<&[u32]>| -> Vec<u32> {
        let mut exec = test_exec(&plan, &pool);
        exec.rgb0_input = rgb0.map(|buf| (buf, [n, h, w]));
        let act = exec.stem_v2_impl("stem", &stem, &x_f32).unwrap();
        assert_eq!(exec.conv_step.get(), 1);
        match act.repr {
            QActRepr::U8(u) => {
                assert_eq!(u.m.dims, [n, o, oh, ow]);
                pool.borrow().slice(u.buf.slot())[..n * (o / 4) * oh * ow].to_vec()
            }
            QActRepr::F32(_) => panic!("expected int8 U8 output from fused SPD12 stem"),
        }
    };

    // Bit-exact match between f32 fused path, rgb0_u8 fused path, and pack_f32_to_spd12_c4 + q8::conv.
    let got_f32 = run_stem(None);
    let got_u8 = run_stem(Some(&x_rgb0));
    assert_eq!(got_f32, got_u8, "stem_spd12_f32 and stem_spd12_u8 must produce identical C4 codes");

    let mut spd = vec![0u32; n * 3 * oh * ow + q8::SLACK];
    x_f32.with_f32_slice(|v| q8::pack_f32_to_spd12_c4(v, n, h, w, &mut spd[..n * 3 * oh * ow])).unwrap();
    let pixel_bg = BoundaryGrids::pixel_12();
    let (qc, _) = crate::model::quant::cache::load_qconv_view(
        ConvView::from_cba(&stem.conv),
        &[crate::model::quant::cache::PartKeyRef {
            grids_arc: &pixel_bg.grids,
            grid_offset: 0,
            channels: 12,
            grids_hash: pixel_bg.hash,
            max_scale: pixel_bg.max_scale,
        }],
        true,
    )
    .unwrap();
    let out_bg = test_exec(&plan, &pool).boundary_for("stem", o).unwrap().0;
    let mut ref_u8 = q8::alloc(n, o, oh * ow);
    q8::conv(
        &[q8::C4 { data: &spd, offset: 0, img_stride: 3 * oh * ow, c: 12, zero: 0 }],
        n,
        oh,
        ow,
        &qc,
        None,
        QOut::U8PerChannel { data: &mut ref_u8, grids: &out_bg.as_ref().grids },
    );
    assert_eq!(got_f32, ref_u8[..n * (o / 4) * oh * ow], "fused SPD12 stem must match pack + conv bit-exact");
    q8::recycle(ref_u8);

    // Non-contiguous (transposed) F32 input matches the contiguous path bit-for-bit.
    let x_strided = x_f32.transpose(2, 3).unwrap().contiguous().unwrap().transpose(2, 3).unwrap();
    assert!(x_strided.layout().contiguous_range().is_none());
    {
        let mut exec = test_exec(&plan, &pool);
        let act = exec.stem_v2_impl("stem", &stem, &x_strided).unwrap();
        match act.repr {
            QActRepr::U8(u) => {
                assert_eq!(pool.borrow().slice(u.buf.slot())[..n * (o / 4) * oh * ow], got_f32);
            }
            QActRepr::F32(_) => panic!("expected U8 output for non-contiguous F32 stem input"),
        }
    }

    // Non-F32 error path releases `ScratchPool` borrows cleanly before returning the pooled output buffer.
    let x_f16 = x_f32.to_dtype(folo_core::DType::F16).unwrap();
    assert!(test_exec(&plan, &pool).stem_v2_impl("stem", &stem, &x_f16).is_err());

    // Step-cache invalidation on in-place weight and bias mutation.
    stem.conv.conv.weight.copy_from(&Tensor::full([o, 12, 1, 1], 0.0)).unwrap();
    let after_w = run_stem(None);
    assert_ne!(after_w, got_f32, "weight mutation must invalidate cached SPD12 stem");
    assert_eq!(after_w, run_stem(Some(&x_rgb0)));
    if let Some(bias) = &stem.conv.conv.bias {
        bias.copy_from(&Tensor::full([o], 1.75)).unwrap();
        let after_b = run_stem(None);
        assert_ne!(after_b, after_w, "bias mutation must invalidate cached SPD12 stem");
        assert_eq!(after_b, run_stem(Some(&x_rgb0)));
    }

    // Non-1x1 SPD stem must fall back cleanly to the unpacked path without panicking.
    let mut k3_stem = StemV2 { conv: fused_conv(&mut rng, 12, o, 3, 1), spd: true };
    k3_stem.fuse_().unwrap();
    let mut exec = test_exec(&plan, &pool);
    let act = exec.stem_v2_impl("stem", &k3_stem, &x_f32).unwrap();
    assert_eq!(act.dims(), [n, o, oh, ow]);

    // Queued sibling writer in a genuine breadth-first 2-worker Rayon pool must never deadlock `stem_v2_impl`.
    #[cfg(not(target_arch = "wasm32"))]
    {
        struct ReleaseOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for ReleaseOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }

        let bf_pool = crate::test_util::breadth_first_pool(2);
        let x_race = Tensor::full([1, 3, 16, 16], 0.25);
        let plan_arc = Arc::new(plan);
        let stem_arc = Arc::new(stem);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let (b_spin, d_spin) = (Arc::clone(&barrier), Arc::clone(&done));
        bf_pool.spawn(move || {
            b_spin.wait();
            while !d_spin.load(std::sync::atomic::Ordering::Acquire) {
                std::hint::spin_loop();
            }
        });
        bf_pool.spawn(move || {
            barrier.wait();
            let _release = ReleaseOnDrop(&done);
            rayon::join(
                || {
                    let local_pool = Rc::new(RefCell::new(ScratchPool::default()));
                    let mut exec = test_exec(&plan_arc, &local_pool);
                    let act = exec.stem_v2_impl("stem", &stem_arc, &x_race).unwrap();
                    assert_eq!(act.dims(), [1, o, 8, 8]);
                },
                || {
                    x_race.fill_assign(0.75).unwrap();
                },
            );
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer in stem_v2_impl");
    }
}
