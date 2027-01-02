//! Tests for `OmniTrainer::into_best_model()`, crash-recovery `best.staging.folo` promotion,
//! damaged checkpoint CRC refusal, `val_det_loss` / `val_map50` / `JointComposite`,
//! non-finite rollout & partial-NaN isolation, and sparse/rectangular/O2O/sidecar edge cases.

use std::fs;

use folo_data::world::{WorldBoxSidecar, open_world, save_world_boxes, world_boxes_path};
use folo_vision::model::HeadMode;

use crate::prelude::*;
use crate::{common, set_fields, *};

fn degrading_vision_cfg(epochs: u32, use_ema: bool) -> OmniTrainConfig {
    set_fields!(vision_cfg(epochs, 4, 505); lr0 = 0.25, lr_min_ratio = 1.0, grad_clip = 5.0, use_ema = use_ema, val_every = 1)
}

fn joint_val_cfg(epochs: u32) -> OmniTrainConfig {
    set_fields!(joint_cfg(epochs, 4, 711);
        use_ema = true, val_every = 1, val_episodes = 2, val_horizon = 2,
        objective.t_zero_prob = 0.5, objective.context_noise_prob = 0.0,
        objective.cfg_drop_prob = 0.0, objective.temporal_corrupt_prob = 0.0,
    )
}

#[test]
fn into_best_model_peak_resume_staging_and_checksum_guards() {
    // 1. Peak restoration with & without run_dir / EMA + run_steps fallback.
    let ds_dir = TestDir::new("omni-best-peak-ds");
    let (tr_ds, va_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 501);
    for (with_run_dir, use_ema) in [(true, true), (false, false)] {
        let run_dir = with_run_dir.then(|| TestDir::new("omni-best-peak-run"));
        let mut tr = new_vision_tr(
            mcfg.clone(),
            502,
            tr_ds.clone(),
            Some(va_ds.clone()),
            degrading_vision_cfg(3, use_ema),
            run_dir.as_ref(),
        )
        .unwrap();
        assert!(run_epoch(&mut tr, 0).is_best);
        let mut peak = eval_snapshot(&tr);
        if run_epoch(&mut tr, 1).is_best {
            peak = eval_snapshot(&tr);
        }
        assert!(!run_epoch(&mut tr, 2).is_best && models_differ(&peak, &eval_snapshot(&tr)));
        let best = tr.into_best_model().unwrap();
        assert!(!best.is_training() && best.device() == Device::Cpu);
        assert_models_bit_identical(&best, &peak, "peak");
    }

    let mut tr_st =
        new_vision_tr(mcfg, 651, tr_ds, None, set_fields!(vision_cfg(2, 2, 652); use_ema = true), None)
            .unwrap();
    assert_eq!(tr_st.run_steps(1, None, None).unwrap().steps_taken, 1);
    let ema_exp = eval_snapshot(&tr_st);
    assert_models_bit_identical(&tr_st.into_best_model().unwrap(), &ema_exp, "run_steps fallback");

    // 2. Crash-recovery staging promotion + corrupt best.folo fallback + damaged checkpoint CRC refusal.
    let (ds9, run_a) = (TestDir::new("omni-crash-ds"), TestDir::new("omni-crash-a"));
    let (tr9, va9, mcfg9) = make_tiny_vision_ds(&ds9, 6, 32, 901);
    let cfg4 = degrading_vision_cfg(4, true);
    let mut tr =
        new_vision_tr(mcfg9, 902, tr9.clone(), Some(va9.clone()), cfg4.clone(), Some(&run_a)).unwrap();
    let wdir_a = run_a.join("weights");
    assert!(run_epoch(&mut tr, 0).is_best);
    let ep1_bytes = fs::read(wdir_a.join("best.folo")).unwrap();
    assert!(run_epoch(&mut tr, 1).is_best);
    let (ep2_exp, ep2_bytes, peak_ckpt) = (
        eval_snapshot(&tr),
        fs::read(wdir_a.join("best.folo")).unwrap(),
        fs::read(wdir_a.join("last.folo")).unwrap(),
    );
    drop(tr);

    fs::write(wdir_a.join("best.staging.folo"), &ep2_bytes).unwrap();
    fs::write(wdir_a.join("best.folo"), &ep1_bytes).unwrap();
    let mut rec = resume_vis(wdir_a.join("last.folo"), tr9.clone(), Some(va9.clone()), Some(&run_a));
    assert!(
        rec.has_best_weights()
            && !run_epoch(&mut rec, 2).is_best
            && !wdir_a.join("best.staging.folo").exists()
    );
    assert_models_bit_identical(&rec.into_best_model().unwrap(), &ep2_exp, "crash-recovered");

    let cdir = TestDir::new("omni-corrupt");
    fs::write(cdir.join("last.folo"), &peak_ckpt).unwrap();
    fs::write(cdir.join("best.folo"), b"TRUNCATED_GARBAGE").unwrap();
    let mut rc = resume_vis_cfg(
        cdir.join("last.folo"),
        set_fields!(cfg4; val_every = 0),
        tr9.clone(),
        Some(va9),
        None,
    );
    let _ = rc.train_epoch(2, None).unwrap();
    assert_models_bit_identical(&rc.into_best_model().unwrap(), &ep2_exp, "corrupt best fallback");

    let mut one_bit = peak_ckpt;
    *one_bit.last_mut().unwrap() ^= 1;
    let bad_ckpt = cdir.join("damaged.folo");
    fs::write(&bad_ckpt, &one_bit).unwrap();
    let msg = OmniTrainer::resume_vision(&bad_ckpt, tr9, None, None).err().unwrap().to_string();
    assert!(msg.contains("does not match its checksum"), "{msg}");
}

#[test]
fn joint_composite_metrics_nan_isolation_and_sparse_sidecar_guards() {
    // 1. JointComposite determinism & resume persistence + absent/empty val boxes.
    let (tr_dir, val_dir, run_dir) =
        (TestDir::new("omni-val-det-tr"), TestDir::new("omni-val-det-va"), TestDir::new("omni-val-det-run"));
    let (train_ds, val_ds) =
        (make_arena_world_ds(&tr_dir, 2, 4, true, 701), make_arena_world_ds(&val_dir, 2, 9, true, 703));
    let mcfg = tiny_arena_model_cfg(2, 0);
    let jcfg = set_fields!(joint_val_cfg(2); best_metric = OmniBestMetric::joint_balanced());
    let mut tr1 =
        new_world_tr(mcfg.clone(), 702, train_ds.clone(), Some(val_ds.clone()), jcfg.clone(), Some(&run_dir))
            .unwrap();
    let rep1 = run_epoch(&mut tr1, 0);
    let (psnr1, det1, m50_1) =
        (rep1.val_psnr_1step.unwrap(), rep1.val_det_loss.unwrap(), rep1.val_map50.unwrap());
    assert!(psnr1.is_finite() && det1 > 0.0 && (0.0..=1.0).contains(&m50_1));
    drop(tr1);
    let rsum = resume_world_cfg(
        run_dir.join("weights/last.folo"),
        set_fields!(jcfg; val_every = 0),
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(&run_dir),
    )
    .run(None, None)
    .unwrap();
    assert_eq!(
        [rsum.best_val_psnr, rsum.best_val_det_loss, rsum.best_val_map50].map(|v| v.map(f32::to_bits)),
        [Some(psnr1.to_bits()), Some(det1.to_bits()), Some(m50_1.to_bits())]
    );

    let nobox = TestDir::new("omni-nobox");
    let _ = write_arena(&nobox, 4, 0.5, [32, 32], 4, true, 721);
    fs::remove_file(world_boxes_path(nobox.path(), "val").unwrap()).unwrap();
    let l = open_world(nobox.path()).unwrap();
    let snb =
        new_world_tr(mcfg.clone(), 722, Arc::new(l.train), Some(Arc::new(l.val)), joint_val_cfg(1), None)
            .unwrap()
            .run(None, None)
            .unwrap();
    assert!(
        snb.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite)
            && snb.epoch_reports[0].val_det_loss.is_none()
    );

    // 2. NaN dynamics & partial NaN detect_head preserve best checkpoint and discard corrupt metrics.
    let nan_run = TestDir::new("omni-nan-run");
    let ncfg = set_fields!(joint_val_cfg(3); val_every = 2, val_episodes = 1);
    let mut ntr =
        new_world_tr(mcfg.clone(), 932, train_ds.clone(), Some(val_ds.clone()), ncfg, Some(&nan_run))
            .unwrap();
    assert!(run_epoch(&mut ntr, 0).is_best);
    let ep1_best = eval_snapshot(&ntr);
    corrupt_tensor_nan(ntr.ema_model().unwrap(), |n| n == "dynamics.out_conv.weight");
    let nrep2 = run_epoch(&mut ntr, 1);
    assert!(
        nrep2.val_psnr_1step.is_none()
            && !nrep2.is_best
            && nrep2.val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0)
    );
    assert_models_bit_identical(
        &load_omni_weights(nan_run.join("weights/best.folo")).unwrap().0,
        &ep1_best,
        "NaN dynamics",
    );

    let p_run = TestDir::new("omni-pnan-run");
    let mut ptr = new_world_tr(
        mcfg.with_reward_done(false),
        6303,
        train_ds,
        Some(val_ds),
        set_fields!(joint_val_cfg(2); best_metric = OmniBestMetric::joint_balanced(), val_episodes = 1),
        Some(&p_run),
    )
    .unwrap();
    assert!(run_epoch(&mut ptr, 0).is_best);
    let ep1_bytes = fs::read(p_run.join("weights/best.folo")).unwrap();
    corrupt_tensor_nan(ptr.ema_model().unwrap(), |n| n.starts_with("detect_head."));
    let prep2 = run_epoch(&mut ptr, 1);
    assert!(
        prep2.val_psnr_1step.is_some_and(f32::is_finite)
            && prep2.val_det_loss.is_none()
            && prep2.val_map50.is_none()
            && !prep2.is_best
    );
    assert_eq!(fs::read(p_run.join("weights/best.folo")).unwrap(), ep1_bytes);

    // 3. Sparse frame-7 rectangular O2O + mismatched val sidecar guards.
    let sp_dir = TestDir::new("omni-sparse-ds");
    let raw_sp = write_arena(&sp_dir, 4, 0.5, [32, 32], 8, true, 941);
    let mut sc: WorldBoxSidecar = raw_sp.val.load_boxes().unwrap().unwrap();
    sc.episodes.get_mut(raw_sp.val.episode_id(0)).unwrap().iter_mut().for_each(Vec::clear);
    for (fi, fb) in sc.episodes.get_mut(raw_sp.val.episode_id(1)).unwrap().iter_mut().enumerate() {
        fb.clear();
        if fi == 7 {
            fb.push(mk_box(0, 0.5, 0.5, 0.25, 0.25));
        }
    }
    save_world_boxes(sp_dir.path(), "val", &sc).unwrap();
    let l_sp = open_world(sp_dir.path()).unwrap();
    let classes = common::arena_classes();
    let ro2o_cfg = tiny_disc_cfg([64, 32], classes.len(), 2, 9)
        .with_class_names(classes)
        .with_o2o_head(true)
        .with_grad_checkpoint(true);
    let mut ro2o_m = new_model(ro2o_cfg.clone(), 942);
    ro2o_m.detect_head.o2o_detach = false;
    let sp_tcfg = set_fields!(joint_val_cfg(1); val_episodes = 1);
    let mut sp_tr =
        OmniTrainer::new_world(ro2o_m, Arc::new(l_sp.train), Some(Arc::new(l_sp.val)), sp_tcfg.clone(), None)
            .unwrap();
    assert!(
        sp_tr.run(None, None).unwrap().epoch_reports[0]
            .val_det_loss
            .is_some_and(|v| v.is_finite() && v > 0.0)
    );
    let best_ro = sp_tr.into_best_model().unwrap();
    assert!(
        best_ro.detect_head.head_mode() == HeadMode::O2o
            && !best_ro.detect_head.o2o_detach
            && best_ro.config().grad_checkpoint
    );

    sc.classes.reverse();
    save_world_boxes(sp_dir.path(), "val", &sc).unwrap();
    let bl = open_world(sp_dir.path()).unwrap();
    assert!(new_world_tr(ro2o_cfg, 944, Arc::new(bl.train), Some(Arc::new(bl.val)), sp_tcfg, None).is_err());
}
