//! End-to-end non-square aspect ratio (landscape `[96, 64]`, `[256, 128]` and portrait
//! `[64, 96]`, `[128, 256]`) integration tests for `folo-omni`.

use folo_nn::{MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};
use folo_world::{SpatialCodec, WorldVae, WorldVaeConfig};

use crate::common::{prelude::*, set_fields, *};

fn nonsquare_cfg(w: usize, h: usize, nc: usize) -> OmniModelConfig {
    tiny_disc_cfg([w, h], nc, 2, 4)
        .with_class_names((0..nc).map(|i| format!("cls{i}")).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(false)
}

#[test]
fn nonsquare_model_axes_rope_engines_and_folo_roundtrip() {
    let dir = TestDir::new("omni-nonsquare-io");
    let spec = OmniScale::TinyTest.spec();

    for (idx, [w, h]) in [[96usize, 64usize], [64, 96]].into_iter().enumerate() {
        let mut rng = Rng::seed(1601 + idx as u64 * 37);
        let cfg = nonsquare_cfg(w, h, 3);
        let model = new_perturbed_model(cfg.clone(), 1610 + idx as u64);

        // 1. Non-square forward + backward + .folo round-trip.
        let (x, ctx, t, tau, act, mem) = (
            Tensor::randn([2, 3, h, w], 0.0, 0.5, &mut rng).requires_grad_(),
            Tensor::randn([2, 6, h, w], 0.0, 0.5, &mut rng),
            t_f32(&[0.25, 0.75], [2]),
            t_f32(&[0.05, 0.10], [2]),
            t_u32(&[0, 1, 2, 3], [2, 2]),
            Tensor::randn([2, 8, h / 8, w / 8], 0.0, 0.3, &mut rng),
        );
        let (head, neck, _) =
            model.forward_vision_with_prior(&x, &make_future_pyramid(2, h, w, 0.4, &mut rng)).unwrap();
        let dyn_out = vel_step(&model, &x, &ctx, &t, &tau, &act, Some(&mem), None, true);
        let fp = dyn_out.future_pyramid.as_ref().unwrap();
        assert_eq!(
            (neck.n3.dims(), dyn_out.velocity.dims(), fp.f3.dims()),
            (&[2, spec.neck[0], h / 8, w / 8][..], &[2, 3, h, w][..], &[2, spec.neck[0], h / 8, w / 8][..])
        );
        let grads =
            sq_mean_sum(&[&head.box_raw, &head.cls_raw, &dyn_out.velocity, &fp.f3]).backward().unwrap();
        assert_all_finite(grads.get(&x).unwrap(), "dx");
        assert_grad_prefixes_nonzero(
            &model,
            &grads,
            &["encoder.", "neck.", "detect_head.", "dynamics.", "future_adapter."],
            "ns",
        );

        model.eval();
        let path = dir.path().join(format!("omni_{w}x{h}.folo"));
        save_omni_weights(
            &path,
            &model,
            &OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, Some(disc_space(4))).unwrap(),
            None,
        )
        .unwrap();
        let (reloaded, rmeta) = load_omni_weights(&path).unwrap();
        assert_eq!(rmeta.model.image_size, [w, h]);
        assert_bits_eq(
            &reloaded.forward_vision(&x.detach()).unwrap().0.cls_raw,
            &model.forward_vision(&x.detach()).unwrap().0.cls_raw,
            "ns io",
        );

        // 2. Explicit X-vs-Y anchor & asymmetric 4-side DFL box decoding check.
        {
            let _ng = no_grad();
            let (mut head, _, _) = model.forward_vision(&Tensor::zeros([1, 3, h, w])).unwrap();
            let (p3_h, p3_w, total_a, rm) = (h / 8, w / 8, head.anchors.len(), cfg.reg_max);
            let (tx, ty) = if w > h { (p3_w - 2, 2usize) } else { (2usize, p3_h - 2) };
            let tidx = ty * p3_w + tx;
            let mut cls_vals = vec![-12.0f32; 3 * total_a];
            cls_vals[tidx] = 8.0;
            head.cls_raw = Tensor::from_vec(cls_vals, [1, 3, total_a]).unwrap();
            let mut box_vals = vec![-30.0f32; 4 * rm * total_a];
            for (side, &bin) in [1usize, 2, 3, 0].iter().enumerate() {
                box_vals[(side * rm + bin) * total_a + tidx] = 30.0;
            }
            head.box_raw = Tensor::from_vec(box_vals, [1, 4 * rm, total_a]).unwrap();
            head.iou_raw = None;
            let dets = head.detections(&nms_conf(0.5), 0.0).unwrap().pop().unwrap();
            let (ax, ay) = ((tx as f32 + 0.5) * 8.0, (ty as f32 + 0.5) * 8.0);
            assert_eq!(dets.len(), 1);
            assert_box_close(dets[0].bbox, Xyxy::new(ax - 8.0, ay - 16.0, ax + 24.0, ay), 1e-2, "dfl box");
        }

        // 3. Rollout, Batched, Temporal, Reflex, and AlignAxis X/Y scorer.
        let (frames, transposed, nms) =
            (test_frames(w as u32, h as u32, 3), make_test_image(h as u32, w as u32, 9), nms_conf(0.25));
        assert_eq!(
            rollout_reset(clone_w(&model), &frames[..2], 1, true, 42).step(&act_d(1)).unwrap().frame.dims(),
            [1, 3, h, w]
        );
        let mut batched = batched_eng(clone_w(&model), 2, 1, true, 77);
        batched.reset_broadcast(&frames[..2], &[act_d(0)], Some(77)).unwrap();
        assert_eq!(batched.step_batch(&disc_acts(&[0, 1])).unwrap().frames.unwrap().dims(), [2, 3, h, w]);

        let mut temporal = td_default(clone_w(&model), &nms);
        assert!(
            temporal.reset(&transposed, 55).is_err() && !temporal.reset(&frames[0], 55).unwrap().used_prior
        );
        assert!(temporal.detect_next(&frames[1], Some(&act_d(1))).unwrap().used_prior);

        let ac = new_ac(small_sota_ac_cfg(&cfg, 24, 1, 2, 11), 3101);
        let mut reflex = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(reflex.step(&model, Some(&ac), &transposed).is_err());
        reflex
            .set_world_prior(temporal.rollout_state().last_future.clone(), temporal.latest_memory().cloned());
        assert!(reflex.step(&model, Some(&ac), &frames[1]).unwrap().used_prior);

        let (wf, hf) = (w as f32, h as f32);
        let scorer = ObjectAwareBranchScorer::for_model(
            vec![OmniPlanObjective::AlignAxis {
                actor_class: "cls0".into(),
                target_class: "cls1".into(),
                axis: if w > h { OmniAxis::X } else { OmniAxis::Y },
                weight: 1.0,
            }],
            &model,
        )
        .unwrap();
        let dets_align = if w > h {
            vec![
                det_center(0, 0.95, 0.25 * wf, 0.25 * hf, 2.0),
                det_center(1, 0.95, 0.75 * wf, 0.25 * hf, 2.0),
            ]
        } else {
            vec![
                det_center(0, 0.95, 0.25 * wf, 0.20 * hf, 2.0),
                det_center(1, 0.95, 0.25 * wf, 0.70 * hf, 2.0),
            ]
        };
        assert!((scorer.score_branch(&dets_align, [h, w], 0.0).unwrap() - 0.5).abs() < 1e-5);
    }

    // 4. Rectangular 2-D RoPE attention axis check.
    let _ng = no_grad();
    let mut rng = Rng::seed(2999);
    let (rope, attn, x_hw) = (
        RoPE2d::new(4, 8, 8).unwrap(),
        MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng),
        Tensor::randn([1, 8, 4, 6], 0.0, 0.5, &mut rng),
    );
    let y_2d = attn.forward_2d(&x_hw, Some(&rope)).unwrap();
    let toks = x_hw.reshape([1, 8, 24]).unwrap().transpose(1, 2).unwrap();
    let run_rope = |rh, rw| {
        attn.forward_with(&toks, None, Some((&rope, rh, rw)), None, None)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([1, 8, 4, 6])
            .unwrap()
    };
    assert_close(&y_2d, &run_rope(4, 6), 1e-5, 1e-5, "rope (4,6)");
    assert!(tensor_max_abs(&y_2d, &run_rope(6, 4)) > 1e-2);
}

#[test]
fn nonsquare_latent_corner_boxes_trainer_and_gpu_plans() {
    // 1. Latent non-square [256, 128] forward + rollout + temporal.
    let mut rng = Rng::seed(3200);
    let [lw, lh] = [256usize, 128usize];
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
    let lcfg = nonsquare_cfg(lw, lh, 3).with_latent(4, 4);
    let latent = LatentOmniModel::new(new_perturbed_model(lcfg, 3210), vae).unwrap();
    latent.eval();
    let lframes = test_frames(lw as u32, lh as u32, 3);
    let z = folo_core::with_no_grad(|| {
        latent.vae().encode(&Tensor::rand_uniform([1, 3, lh, lw], 0.0, 1.0, &mut rng)).unwrap()
    });
    assert_eq!(z.dims(), &[1, 4, lh / 4, lw / 4]);
    let mut lro = rollout_reset(latent, &lframes[..2], 1, true, 99);
    let lstep = lro.step(&act_d(2)).unwrap();
    assert_eq!(
        (lstep.raw_latent.dims(), lstep.frame.dims()),
        (&[1, 4, lh / 4, lw / 4][..], &[1, 3, lh, lw][..])
    );

    // 2. Non-square corner-box orientation (weight map, corruption, vision input grad, 1-epoch trainer).
    let [w, h] = [96usize, 64usize];
    let (cx, cy) = (0.90f32, 0.12f32);
    let corner = mk_box(0, cx, cy, 0.10, 0.12);
    let (true_py, true_px, swap_py, swap_px) = (
        ((cy * h as f32) as usize).min(h - 1),
        ((cx * w as f32) as usize).min(w - 1),
        ((cx * h as f32) as usize).min(h - 1),
        ((cy * w as f32) as usize).min(w - 1),
    );
    let wvals = to_cpu_f32(&build_object_weight_map(&[vec![corner]], h, w, 1.5, 3.0, Device::Cpu).unwrap());
    assert!(wvals[true_py * w + true_px] > wvals[swap_py * w + swap_px] * 2.5);

    let clean = Tensor::full_with([1, 3, h, w], 0.75, DType::F32, Device::Cpu).unwrap();
    assert!((0..16u64).any(|s| {
        let (c, did) = corrupt_target_frames_with_boxes_in_space(
            &clean,
            Some(&[vec![corner]]),
            1.0,
            true,
            &mut Rng::seed(4100 + s),
        )
        .unwrap();
        let cv = to_cpu_f32(&c);
        did && cv[true_py * w + true_px] <= 0.0 && (cv[swap_py * w + swap_px] - 0.75).abs() < 1e-4
    }));

    let cls = arena_classes();
    let mcfg = tiny_disc_cfg([w, h], cls.len(), 2, 9)
        .with_class_names(cls)
        .with_memory_channels(8)
        .with_reward_done(true);
    let model = new_perturbed_model(mcfg, 4200);
    let obj = OmniObjective::new(OmniObjectiveConfig::default()).unwrap();
    let x_var = Tensor::zeros([1, 3, h, w]).requires_grad_();
    let gxs = to_cpu_f32(
        obj.compute_vision_only_step(&model, &x_var, &[[0.0, 0.0, corner.cx, corner.cy, corner.w, corner.h]])
            .unwrap()
            .total
            .backward()
            .unwrap()
            .get(&x_var)
            .unwrap(),
    );
    let gxs_ref = &gxs;
    let patch_e = |cy_p: usize, cx_p: usize| -> f32 {
        (0..3)
            .flat_map(|c| {
                (cy_p.saturating_sub(8)..(cy_p + 9).min(h)).flat_map(move |y| {
                    (cx_p.saturating_sub(8)..(cx_p + 9).min(w))
                        .map(move |x| gxs_ref[(c * h + y) * w + x].abs())
                })
            })
            .sum()
    };
    assert!(patch_e(true_py, true_px) > patch_e(swap_py, swap_px) * 2.0);

    let (ds_dir, run_dir) = (TestDir::new("omni-ns-ds"), TestDir::new("omni-ns-run"));
    let split = write_arena(&ds_dir, 4, 0.25, [w as u32, h as u32], 5, true, 4400);
    let val_ds = (!split.val.is_empty()).then(|| Arc::new(split.val) as Arc<dyn WorldDataset>);
    let tcfg = set_fields!(joint_cfg(1, 2, 4500); val_every = 1, val_episodes = 1, val_horizon = 2, sample = sample_euler(1, true));
    let sum = OmniTrainer::new_world(
        model,
        Arc::new(split.train),
        val_ds,
        tcfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap()
    .run(None, None)
    .unwrap();
    assert!(sum.epochs_completed == 1 && sum.final_train_loss.is_finite());

    // 3. GPU non-square parity + ForwardPlans replay across detect, rollout, batched, temporal, reflex.
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let cfg = nonsquare_cfg(w, h, 3);
    let base_cpu = new_perturbed_model(cfg.clone(), 5200);
    boost_cls_bias(&base_cpu, 0.8);
    base_cpu.eval();
    let gpu_model = clone_eval_on(&base_cpu, dev, DType::F32);
    let (frames, nms) = (test_frames(w as u32, h as u32, 5), nms_conf(0.25));
    for f in &frames[..3] {
        assert_dets_close(
            &gpu_model.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
            &base_cpu.detect_image(f, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
            2e-2,
            0.5,
            "gpu 96x64",
        );
    }
    assert!(gpu_model.vision_plan_replays() >= 1);

    let mut ro = rollout_reset(clone_eval_on(&base_cpu, dev, DType::F32), &frames[..2], 1, true, 601);
    for a in disc_acts(&[0, 1, 2]) {
        assert_eq!(ro.step(&a).unwrap().frame.dims(), [1, 3, h, w]);
    }
    assert!(ro.plan_replays() >= 1);

    let mut td = td_default(clone_eval_on(&base_cpu, dev, DType::F32), &nms);
    td.reset(&frames[0], 602).unwrap();
    for f in &frames[1..5] {
        assert!(td.detect_next(f, Some(&act_d(1))).unwrap().used_prior);
    }
    assert!(td.plan_replays() >= 1);
}
