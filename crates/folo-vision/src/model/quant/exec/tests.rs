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

fn empty_plan() -> (Int8Plan, Rc<RefCell<ScratchPool>>) {
    (test_plan(BTreeMap::new(), BTreeMap::new()), Rc::new(RefCell::new(ScratchPool::default())))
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

#[test]
fn aliased_weight_and_bias_storage_does_not_deadlock() {
    let (mut rng, (plan, pool)) = (Rng::seed(99), empty_plan());
    let exec = test_exec(&plan, &pool);
    let mut conv = fused_conv(&mut rng, 8, 8, 3, 1);
    conv.conv.bias = Some(conv.conv.weight.reshape([8 * 8 * 9]).unwrap().narrow(0, 0, 8).unwrap());
    let act = test_act(&pool, 8);
    assert!(Arc::ptr_eq(&exec.qconv(&conv, &[&act]).unwrap(), &exec.qconv(&conv, &[&act]).unwrap()));

    let mut stem = fused_conv(&mut rng, 3, 16, 3, 2);
    stem.conv.bias = Some(stem.conv.weight.reshape([16 * 3 * 9]).unwrap().narrow(0, 0, 16).unwrap());
    let ((s1, l1), (s2, l2)) = (load_qstem(&stem).unwrap(), load_qstem(&stem).unwrap());
    assert!(Arc::ptr_eq(&s1, &s2) && l1.is_some() && l2.is_some());
}

#[test]
fn scratch_pool_step_cache_rejects_overlapping_write_race() {
    let (mut rng, (plan, pool)) = (Rng::seed(2025), empty_plan());
    let exec = test_exec(&plan, &pool);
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

#[test]
fn scratch_pool_step_cache_invalidates_on_in_place_weight_mutation() {
    let (mut rng, (plan, pool)) = (Rng::seed(123), empty_plan());
    let conv = fused_conv(&mut rng, 8, 8, 1, 1);
    let bg = Arc::new(BoundaryGrids::new(vec![Grid::from_range(-1.0, 1.0); 8]));
    let run_once = || -> Vec<f32> {
        let gm = super::act::GridMeta::from_bg([1, 8, 4, 4], GridOwner::Owned(Arc::clone(&bg)));
        let act = QActU8::from_f32(&pool, &Tensor::full([1, 8, 4, 4], 0.5), gm).unwrap();
        let mut out = vec![0.0f32; 8 * 16];
        let cv = ConvView::from_cba(&conv);
        test_exec(&plan, &pool).run_view("c", cv, &[&act], None, QOut::F32 { data: &mut out }).unwrap();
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
    let qkv_ch = attn.heads * (2 * attn.key_dim + attn.head_dim);
    let qkv = Tensor::rand_uniform([1, qkv_ch, 4, 4], -0.5, 0.5, &mut rng);
    assert_eq!(exec.boundary_step.get(), 0);
    let _ = exec.attend_and_pe_q(&attn, &qkv, [1, 16, 4, 4], "attn.pin", false).unwrap();
    assert_eq!(exec.boundary_step.get(), 1);
    let mut h_ctx = HyperContext::new(32, 4, &mut Init::new(&mut rng));
    h_ctx.fuse_().unwrap();
    let av = Tensor::rand_uniform([1, h_ctx.m_edges + h_ctx.c_g, 4, 4], -0.5, 0.5, &mut rng);
    let _ = exec.hyper_attend_and_scene_q(&h_ctx, &av, [1, 32, 4, 4], "hyper.pin", false).unwrap();
    assert_eq!(exec.boundary_step.get(), 2);
}

#[test]
fn stem_v2_fused_spd12_matches_pack_plus_conv_and_invalidates_on_mutation() {
    use crate::model::blocks::Fuse;
    use crate::model::v2::StemV2;
    let (mut rng, n, h, w, o) = (Rng::seed(0x57E2_1201), 2usize, 10usize, 50usize, 16usize);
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

    let run_stem = |x: &Tensor, rgb0: Option<&[u32]>| -> Vec<u32> {
        let mut exec = test_exec(&plan, &pool);
        exec.rgb0_input = rgb0.map(|buf| (buf, [n, h, w]));
        let act = exec.stem_v2_impl("stem", &stem, x).unwrap();
        assert_eq!(exec.conv_step.get(), 1);
        match act.repr {
            QActRepr::U8(u) => {
                assert_eq!(u.m.dims, [n, o, oh, ow]);
                pool.borrow().slice(u.buf.slot())[..n * (o / 4) * oh * ow].to_vec()
            }
            QActRepr::F32(_) => panic!("expected int8 U8 output from fused SPD12 stem"),
        }
    };
    let got_f32 = run_stem(&x_f32, None);
    assert_eq!(got_f32, run_stem(&x_f32, Some(&x_rgb0)));

    let mut spd = vec![0u32; n * 3 * oh * ow + q8::SLACK];
    x_f32.with_f32_slice(|v| q8::pack_f32_to_spd12_c4(v, n, h, w, &mut spd[..n * 3 * oh * ow])).unwrap();
    let pbg = BoundaryGrids::pixel_12();
    let pk = PartKeyRef {
        grids_arc: &pbg.grids,
        grid_offset: 0,
        channels: 12,
        grids_hash: pbg.hash,
        max_scale: pbg.max_scale,
    };
    let (qc, _) = load_qconv_view(ConvView::from_cba(&stem.conv), &[pk], true).unwrap();
    let out_bg = test_exec(&plan, &pool).boundary_for("stem", o).unwrap().0;
    let mut ref_u8 = q8::alloc(n, o, oh * ow);
    let inp = [q8::C4 { data: &spd, offset: 0, img_stride: 3 * oh * ow, c: 12, zero: 0 }];
    let qout = QOut::U8PerChannel { data: &mut ref_u8, grids: &out_bg.as_ref().grids };
    q8::conv(&inp, n, oh, ow, &qc, None, qout);
    assert_eq!(got_f32, ref_u8[..n * (o / 4) * oh * ow]);
    q8::recycle(ref_u8);

    let x_strided = x_f32.transpose(2, 3).unwrap().contiguous().unwrap().transpose(2, 3).unwrap();
    assert!(x_strided.layout().contiguous_range().is_none() && run_stem(&x_strided, None) == got_f32);
    let x16 = x_f32.to_dtype(folo_core::DType::F16).unwrap();
    assert!(test_exec(&plan, &pool).stem_v2_impl("stem", &stem, &x16).is_err());

    stem.conv.conv.weight.copy_from(&Tensor::full([o, 12, 1, 1], 0.0)).unwrap();
    let after_w = run_stem(&x_f32, None);
    assert!(after_w != got_f32 && after_w == run_stem(&x_f32, Some(&x_rgb0)));
    if let Some(bias) = &stem.conv.conv.bias {
        bias.copy_from(&Tensor::full([o], 1.75)).unwrap();
        let after_b = run_stem(&x_f32, None);
        assert!(after_b != after_w && after_b == run_stem(&x_f32, Some(&x_rgb0)));
    }
    let mut k3_stem = StemV2 { conv: fused_conv(&mut rng, 12, o, 3, 1), spd: true };
    k3_stem.fuse_().unwrap();
    assert_eq!(
        test_exec(&plan, &pool).stem_v2_impl("stem", &k3_stem, &x_f32).unwrap().dims(),
        [n, o, oh, ow]
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct ReleaseOnDrop<'a>(&'a AtomicBool);
        impl Drop for ReleaseOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let bf_pool = crate::test_util::breadth_first_pool(2);
        let (x_race, plan_arc, stem_arc) =
            (Tensor::full([1, 3, 16, 16], 0.25), Arc::new(plan), Arc::new(stem));
        let (barrier, done) = (Arc::new(std::sync::Barrier::new(2)), Arc::new(AtomicBool::new(false)));
        let (tx, rx) = std::sync::mpsc::channel();
        let (b_spin, d_spin) = (Arc::clone(&barrier), Arc::clone(&done));
        bf_pool.spawn(move || {
            b_spin.wait();
            while !d_spin.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
        });
        bf_pool.spawn(move || {
            barrier.wait();
            let _release = ReleaseOnDrop(&done);
            rayon::join(
                || {
                    let local_pool = Rc::new(RefCell::new(ScratchPool::default()));
                    let out =
                        test_exec(&plan_arc, &local_pool).stem_v2_impl("stem", &stem_arc, &x_race).unwrap();
                    assert_eq!(out.dims(), [1, o, 8, 8]);
                },
                || x_race.fill_assign(0.75).unwrap(),
            );
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer in stem_v2_impl");
    }
}
