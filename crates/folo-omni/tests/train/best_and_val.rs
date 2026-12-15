//! Tests for `OmniTrainer::into_best_model()`, crash-recovery `best.staging.folo` promotion,
//! standalone/corrupt/rev-2 resume guards, `val_det_loss` / `val_map50` / `JointComposite`,
//! non-finite rollout & partial-NaN isolation, and sparse/rectangular/O2O/sidecar edge cases.

use std::sync::Arc;

use folo_core::Device;
use folo_data::world::{
    FrameBox, WorldBoxSidecar, WorldDataset, WorldSynthConfig, open_world, save_world_boxes,
    world_boxes_path, write_world_synth,
};
use folo_nn::Module;
use folo_nn::io::{BestState, CheckpointParts, FileKind, FileMetadata, save_checkpoint_any};
use folo_omni::{
    OmniBestMetric, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer, OmniWeightsMeta, inspect_omni_meta,
    load_omni_weights, save_omni_weights,
};
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_world::OdeSolver;

use crate::{
    assert_models_bit_identical, common, corrupt_tensor_nan, joint_cfg, make_arena_train_val_ds,
    make_arena_world_ds, make_tiny_vision_ds, models_differ, new_model, new_vision_tr, new_world_tr,
    resume_vis_cfg, tiny_arena_model_cfg, tiny_disc_cfg, vision_cfg,
};

fn degrading_vision_cfg(epochs: u32, use_ema: bool) -> OmniTrainConfig {
    OmniTrainConfig {
        lr0: 0.25,
        lr_min_ratio: 1.0,
        grad_clip: 5.0,
        use_ema,
        val_every: 1,
        ..vision_cfg(epochs, 4, 505)
    }
}

fn joint_val_cfg(epochs: u32) -> OmniTrainConfig {
    OmniTrainConfig {
        use_ema: true,
        val_every: 1,
        val_episodes: 2,
        val_horizon: 2,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(epochs, 4, 711)
    }
}

#[test]
fn into_best_model_restores_peak_with_and_without_ema() {
    // Both run_dir = Some/None and use_ema = true/false return peak epoch weights (eval mode, CPU).
    for (with_run_dir, use_ema) in [(true, true), (true, false), (false, true), (false, false)] {
        let ds_dir = TestDir::new("omni-best-peak-ds");
        let run_dir = with_run_dir.then(|| TestDir::new("omni-best-peak-run"));
        let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 501);
        let mut tr = new_vision_tr(
            mcfg,
            502,
            train_ds,
            Some(val_ds),
            degrading_vision_cfg(3, use_ema),
            run_dir.as_ref(),
        )
        .unwrap();
        let rep1 = tr.train_epoch(0, None).unwrap().unwrap();
        assert!(rep1.is_best && rep1.val_det_loss.is_some_and(f32::is_finite));
        let mut peak = tr.ema_model().unwrap_or(tr.model()).clone_weights().unwrap();
        let rep2 = tr.train_epoch(1, None).unwrap().unwrap();
        if rep2.is_best {
            peak = tr.ema_model().unwrap_or(tr.model()).clone_weights().unwrap();
        }
        let rep3 = tr.train_epoch(2, None).unwrap().unwrap();
        assert!(!rep3.is_best);
        let final_eval = tr.ema_model().unwrap_or(tr.model()).clone_weights().unwrap();
        assert!(models_differ(&peak, &final_eval));
        let best = tr.into_best_model().unwrap();
        assert!(!best.is_training() && best.device() == Device::Cpu);
        assert_models_bit_identical(&best, &peak, &format!("peak(dir={with_run_dir},ema={use_ema})"));
    }
}

#[test]
fn resume_preserves_peak_in_same_ephemeral_and_new_directories() {
    let ds_dir = TestDir::new("omni-best-res-ds");
    let run_dir = TestDir::new("omni-best-res-run");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 601);
    let cfg = degrading_vision_cfg(3, true);
    let mut tr1 =
        new_vision_tr(mcfg, 602, train_ds.clone(), Some(val_ds.clone()), cfg.clone(), Some(&run_dir))
            .unwrap();
    assert!(tr1.train_epoch(0, None).unwrap().unwrap().is_best);
    let mut peak = tr1.ema_model().unwrap().clone_weights().unwrap();
    let mut peak_ep = 1u32;
    if tr1.train_epoch(1, None).unwrap().unwrap().is_best {
        peak = tr1.ema_model().unwrap().clone_weights().unwrap();
        peak_ep = 2;
    }
    drop(tr1);
    let (ckpt, best_p) = (run_dir.path().join("weights/last.folo"), run_dir.path().join("weights/best.folo"));
    assert_models_bit_identical(&load_omni_weights(&best_p).unwrap().0, &peak, "best.folo before resume");

    let mut r_same = OmniTrainer::resume_vision(
        &ckpt,
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let s_same = r_same.run(None, None).unwrap();
    assert_eq!(s_same.best_epoch, Some(peak_ep));
    assert!(!s_same.epoch_reports[0].is_best);
    assert_models_bit_identical(&r_same.into_best_model().unwrap(), &peak, "resume same dir");

    let ext_cfg = OmniTrainConfig { epochs: 4, val_every: 0, ..cfg };
    let mut r_mem = {
        let eph = TestDir::new("omni-best-eph");
        std::fs::create_dir_all(eph.path().join("weights")).unwrap();
        std::fs::copy(&ckpt, eph.path().join("weights/last.folo")).unwrap();
        std::fs::copy(&best_p, eph.path().join("weights/best.folo")).unwrap();
        resume_vis_cfg(
            eph.path().join("weights/last.folo"),
            ext_cfg.clone(),
            train_ds.clone(),
            Some(val_ds.clone()),
            None,
        )
    };
    assert_eq!(r_mem.run(None, None).unwrap().best_epoch, Some(peak_ep));
    assert_models_bit_identical(&r_mem.into_best_model().unwrap(), &peak, "resume run_dir=None");

    let new_dir = TestDir::new("omni-best-new-dir");
    let mut r_new = resume_vis_cfg(&ckpt, ext_cfg, train_ds, Some(val_ds), Some(&new_dir));
    assert_eq!(r_new.run(None, None).unwrap().best_epoch, Some(peak_ep));
    assert!(new_dir.path().join("weights/best.folo").is_file());
    assert_models_bit_identical(&r_new.into_best_model().unwrap(), &peak, "resume new dir");
}

#[test]
fn into_best_model_falls_back_to_eval_ema_after_run_steps() {
    let ds_dir = TestDir::new("omni-best-steps-ds");
    let (train_ds, _, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 601);
    let mut tr_st = new_vision_tr(
        mcfg,
        651,
        train_ds,
        None,
        OmniTrainConfig { use_ema: true, ..vision_cfg(2, 2, 652) },
        None,
    )
    .unwrap();
    assert_eq!(tr_st.run_steps(1, None, None).unwrap().steps_taken, 1);
    let ema_exp = tr_st.ema_model().unwrap().clone_weights().unwrap();
    let best_st = tr_st.into_best_model().unwrap();
    assert!(!best_st.is_training());
    assert_models_bit_identical(&best_st, &ema_exp, "run_steps fallback");
}

#[test]
fn recover_staged_stale_and_corrupt_best_weights() {
    // 1. Crash recovery promotes best.staging.folo -> best.folo (read-only during resume()) and rejects stale best.folo.
    let ds_dir = TestDir::new("omni-crash-ds");
    let run_a = TestDir::new("omni-crash-a");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 901);
    let mut tr = new_vision_tr(
        mcfg.clone(),
        902,
        train_ds.clone(),
        Some(val_ds.clone()),
        degrading_vision_cfg(4, true),
        Some(&run_a),
    )
    .unwrap();
    assert!(tr.train_epoch(0, None).unwrap().unwrap().is_best);
    let ep1_bytes = std::fs::read(run_a.path().join("weights/best.folo")).unwrap();
    assert!(tr.train_epoch(1, None).unwrap().unwrap().is_best);
    let ep2_exp = tr.ema_model().unwrap().clone_weights().unwrap();
    let ep2_bytes = std::fs::read(run_a.path().join("weights/best.folo")).unwrap();
    let peak_ckpt_bytes = std::fs::read(run_a.path().join("weights/last.folo")).unwrap();
    drop(tr);

    let wdir_a = run_a.path().join("weights");
    std::fs::write(wdir_a.join("best.staging.folo"), &ep2_bytes).unwrap();
    std::fs::write(wdir_a.join("best.folo"), &ep1_bytes).unwrap();
    let mut rec = OmniTrainer::resume_vision(
        wdir_a.join("last.folo"),
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(run_a.path().to_path_buf()),
    )
    .unwrap();
    assert!(wdir_a.join("best.staging.folo").is_file() && rec.has_best_weights());
    assert!(!rec.train_epoch(2, None).unwrap().unwrap().is_best);
    assert!(!wdir_a.join("best.staging.folo").exists());
    let degraded_ckpt_bytes = std::fs::read(wdir_a.join("last.folo")).unwrap();
    assert_models_bit_identical(&rec.into_best_model().unwrap(), &ep2_exp, "crash-recovered");

    let run_b = TestDir::new("omni-crash-b");
    std::fs::create_dir_all(run_b.path().join("weights")).unwrap();
    let meta = inspect_omni_meta(wdir_a.join("best.folo")).unwrap();
    save_omni_weights(run_b.path().join("weights/best.folo"), &new_model(mcfg, 12345), &meta, None).unwrap();
    let mut rb = resume_vis_cfg(
        wdir_a.join("last.folo"),
        OmniTrainConfig { val_every: 0, ..degrading_vision_cfg(4, true) },
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(&run_b),
    );
    assert_eq!(rb.run(None, None).unwrap().best_epoch, Some(2));
    assert_models_bit_identical(&rb.into_best_model().unwrap(), &ep2_exp, "stale best replaced");

    // 2. Corrupt best.folo never aborts: exact peak recovers from last.folo; degraded falls back to EMA (run_dir=None/Some).
    let cfg_nv = OmniTrainConfig { val_every: 0, ..degrading_vision_cfg(4, true) };
    for (label, ckpt_bytes, ep_idx, expect_peak) in
        [("exact", &peak_ckpt_bytes, 2, true), ("degraded", &degraded_ckpt_bytes, 3, false)]
    {
        let cdir = TestDir::new(&format!("omni-corrupt-{label}"));
        std::fs::write(cdir.path().join("last.folo"), ckpt_bytes).unwrap();
        std::fs::write(cdir.path().join("best.folo"), b"TRUNCATED_GARBAGE").unwrap();
        for with_out in [false, true] {
            let out_d = with_out.then(|| TestDir::new("omni-corrupt-out"));
            let mut r = resume_vis_cfg(
                cdir.path().join("last.folo"),
                cfg_nv.clone(),
                train_ds.clone(),
                Some(val_ds.clone()),
                out_d.as_ref(),
            );
            let _ = r.train_epoch(ep_idx, None).unwrap();
            let exp = if expect_peak {
                ep2_exp.clone_weights().unwrap()
            } else {
                r.ema_model().unwrap().clone_weights().unwrap()
            };
            assert_models_bit_identical(
                &r.into_best_model().unwrap(),
                &exp,
                &format!("corrupt-{label}-{with_out}"),
            );
        }
    }
}

#[test]
fn standalone_peak_survives_two_resumes_and_rejects_unverified_siblings() {
    let s_ds = TestDir::new("omni-standalone-ds");
    let (st_tr, st_va, st_mcfg) = make_tiny_vision_ds(&s_ds, 6, 32, 911);
    let r1 = TestDir::new("omni-st-r1");
    let mut tr_s = new_vision_tr(
        st_mcfg.clone(),
        912,
        st_tr.clone(),
        Some(st_va.clone()),
        degrading_vision_cfg(4, true),
        Some(&r1),
    )
    .unwrap();
    assert!(tr_s.train_epoch(0, None).unwrap().unwrap().is_best);
    let ep1_exp = tr_s.ema_model().unwrap().clone_weights().unwrap();
    let st_peak_dir = TestDir::new("omni-st-peak");
    let st_peak = st_peak_dir.path().join("last.folo");
    std::fs::copy(r1.path().join("weights/last.folo"), &st_peak).unwrap();
    tr_s.run_steps(1, None, None).unwrap();
    let mid_dir = TestDir::new("omni-st-mid");
    let mid_ckpt = mid_dir.path().join("last.folo");
    tr_s.save_checkpoint(&mid_ckpt, 1).unwrap();
    drop(tr_s);

    let dr1 = TestDir::new("omni-st-dr1");
    let mut res1 = resume_vis_cfg(
        &st_peak,
        degrading_vision_cfg(4, true),
        st_tr.clone(),
        Some(st_va.clone()),
        Some(&dr1),
    );
    assert!(!dr1.path().join("weights/best.folo").exists() && res1.has_best_weights());
    assert!(
        !res1.train_epoch(1, None).unwrap().unwrap().is_best
            && dr1.path().join("weights/best.folo").is_file()
    );
    drop(res1);
    let dr2 = TestDir::new("omni-st-dr2");
    let mut res2 = resume_vis_cfg(
        dr1.path().join("weights/last.folo"),
        OmniTrainConfig { val_every: 0, ..degrading_vision_cfg(4, true) },
        st_tr.clone(),
        Some(st_va.clone()),
        Some(&dr2),
    );
    assert_eq!(res2.run(None, None).unwrap().best_epoch, Some(1));
    assert_models_bit_identical(&res2.into_best_model().unwrap(), &ep1_exp, "two standalone resumes");

    let mid_out = TestDir::new("omni-mid-out");
    let res_mid = resume_vis_cfg(
        &mid_ckpt,
        OmniTrainConfig { val_every: 0, ..degrading_vision_cfg(4, true) },
        st_tr.clone(),
        Some(st_va.clone()),
        Some(&mid_out),
    );
    assert!(!res_mid.has_best_weights());

    let hdir = TestDir::new("omni-hashless");
    let mut mtr =
        new_vision_tr(st_mcfg, 912, st_tr.clone(), Some(st_va.clone()), degrading_vision_cfg(3, true), None)
            .unwrap();
    assert!(
        mtr.train_epoch(0, None).unwrap().unwrap().is_best
            && !mtr.train_epoch(1, None).unwrap().unwrap().is_best
    );
    mtr.save_checkpoint(hdir.path().join("last.folo"), 2).unwrap();
    std::fs::copy(r1.path().join("weights/best.folo"), hdir.path().join("best.staging.folo")).unwrap();
    std::fs::copy(r1.path().join("weights/best.folo"), hdir.path().join("best.folo")).unwrap();
    let rh = resume_vis_cfg(
        hdir.path().join("last.folo"),
        OmniTrainConfig { val_every: 0, ..degrading_vision_cfg(3, true) },
        st_tr,
        Some(st_va),
        Some(&hdir),
    );
    assert!(!rh.has_best_weights());
}

#[test]
fn rev2_o2o_resume_without_validation_clears_best_from_val() {
    let ds_dir = TestDir::new("omni-rev2-ds");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 6, 32, 901);
    let o2o_mcfg = mcfg.with_o2o_head(true);
    let o2o_cfg = OmniTrainConfig { val_every: 1, ..vision_cfg(2, 4, 953) };
    let mut otr =
        new_vision_tr(o2o_mcfg.clone(), 952, train_ds.clone(), Some(val_ds), o2o_cfg.clone(), None).unwrap();
    assert!(otr.train_epoch(0, None).unwrap().unwrap().is_best);
    let rev2_run = TestDir::new("omni-rev2-o2o");
    std::fs::create_dir_all(rev2_run.path().join("weights")).unwrap();
    let rev2_ckpt = rev2_run.path().join("weights/last.folo");
    otr.save_checkpoint(&rev2_ckpt, 1).unwrap();
    let mut opt = o2o_cfg.build_optimizer(otr.model()).unwrap();
    let raw =
        folo_nn::io::FoloFile::open(&rev2_ckpt).unwrap().resume(otr.model(), opt.as_mut(), None).unwrap();
    let mut cm = OmniWeightsMeta::new(o2o_mcfg, OdeSolver::Euler, 4, None)
        .unwrap()
        .to_custom_metadata(FileKind::Checkpoint, None)
        .unwrap();
    cm.extra.insert("folo.omni.best_from_val".into(), "true".into());
    cm.extra.insert("folo.omni.objective_rev".into(), "2".into());
    let tj = serde_json::to_value(&o2o_cfg).unwrap();
    save_checkpoint_any(
        &rev2_ckpt,
        &FileMetadata::from(cm),
        &CheckpointParts {
            model: otr.model(),
            ema: None,
            optimizer: opt.as_ref(),
            schedule: &raw.schedule,
            rng: &raw.rng,
            epoch: 1,
            best: BestState { epoch: 1, fitness: Some(-0.5) },
            train_config: &tj,
        },
    )
    .unwrap();
    drop(otr);
    let mut r_o2o = resume_vis_cfg(
        &rev2_ckpt,
        OmniTrainConfig { val_every: 0, ..o2o_cfg },
        train_ds,
        None,
        Some(&rev2_run),
    );
    let so2o = r_o2o.run(None, None).unwrap();
    assert!(
        so2o.epoch_reports[0].is_best
            && so2o.best_epoch == Some(2)
            && r_o2o.materialized_best_path().is_some()
    );
}

#[test]
fn best_metric_validation_and_serde() {
    assert!(
        OmniBestMetric::ValPsnr.validate().is_ok()
            && OmniBestMetric::ValDetLoss.validate().is_ok()
            && OmniBestMetric::joint_balanced().validate().is_ok()
    );
    assert!(OmniBestMetric::JointComposite { psnr_weight: 0.0, map50_weight: 0.0 }.validate().is_err());
    assert!(OmniBestMetric::JointComposite { psnr_weight: -1.0, map50_weight: 1.0 }.validate().is_err());
    let bm = OmniBestMetric::JointComposite { psnr_weight: 1.0, map50_weight: 25.0 };
    assert_eq!(serde_json::from_str::<OmniBestMetric>(&serde_json::to_string(&bm).unwrap()).unwrap(), bm);
}

#[test]
fn joint_composite_metrics_are_deterministic_and_survive_resume() {
    let tr_dir = TestDir::new("omni-val-det-tr");
    let val_dir = TestDir::new("omni-val-det-va");
    let run_dir = TestDir::new("omni-val-det-run");
    // Short train episodes keep setup fast while 10-frame validation episodes
    // exceed the 8-frame VAL_DET_MAX_FRAMES_PER_EPISODE subsampling cap.
    let train_ds = make_arena_world_ds(&tr_dir, 2, 4, true, 701);
    let val_ds = make_arena_world_ds(&val_dir, 2, 9, true, 703);
    let mcfg = tiny_arena_model_cfg(2, 0);
    let jcfg = OmniTrainConfig { best_metric: OmniBestMetric::joint_balanced(), ..joint_val_cfg(2) };
    let mut tr1 =
        new_world_tr(mcfg.clone(), 702, train_ds.clone(), Some(val_ds.clone()), jcfg.clone(), Some(&run_dir))
            .unwrap();
    let rep1 = tr1.train_epoch(0, None).unwrap().unwrap();
    let (psnr1, det1, m50_1) =
        (rep1.val_psnr_1step.unwrap(), rep1.val_det_loss.unwrap(), rep1.val_map50.unwrap());
    assert!(
        psnr1.is_finite()
            && det1.is_finite()
            && det1 > 0.0
            && m50_1.is_finite()
            && (0.0..=1.0).contains(&m50_1)
    );
    drop(tr1);

    let mut tr_det =
        new_world_tr(mcfg, 702, train_ds.clone(), Some(val_ds.clone()), jcfg.clone(), None).unwrap();
    assert_eq!(
        tr_det.train_epoch(0, None).unwrap().unwrap().val_det_loss.map(f32::to_bits),
        Some(det1.to_bits())
    );

    let mut res = OmniTrainer::resume_with_config(
        run_dir.path().join("weights/last.folo"),
        OmniTrainConfig { val_every: 0, ..jcfg },
        train_ds,
        Some(val_ds),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let rsum = res.run(None, None).unwrap();
    assert_eq!(rsum.best_val_psnr.map(f32::to_bits), Some(psnr1.to_bits()));
    assert_eq!(rsum.best_val_det_loss.map(f32::to_bits), Some(det1.to_bits()));
    assert_eq!(rsum.best_val_map50.map(f32::to_bits), Some(m50_1.to_bits()));
}

fn validation_arena(max_steps: u32, seed: u64) -> WorldSynthConfig {
    WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps,
        seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    }
}

#[test]
fn absent_or_empty_validation_boxes_only_report_psnr() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let synth = validation_arena(4, 721);
    for remove_file in [true, false] {
        let d = TestDir::new("omni-nobox");
        write_world_synth(&synth, d.path()).unwrap();
        if remove_file {
            std::fs::remove_file(world_boxes_path(d.path(), "val").unwrap()).unwrap();
        } else {
            let mut sc: WorldBoxSidecar = open_world(d.path()).unwrap().val.load_boxes().unwrap().unwrap();
            for fs in sc.episodes.values_mut() {
                fs.iter_mut().for_each(Vec::clear);
            }
            save_world_boxes(d.path(), "val", &sc).unwrap();
        }
        let l = open_world(d.path()).unwrap();
        let s =
            new_world_tr(mcfg.clone(), 722, Arc::new(l.train), Some(Arc::new(l.val)), joint_val_cfg(1), None)
                .unwrap()
                .run(None, None)
                .unwrap();
        assert!(
            s.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite)
                && s.epoch_reports[0].val_det_loss.is_none()
                && s.best_val_det_loss.is_none()
        );
    }
}

#[test]
fn nan_dynamics_rollout_preserves_best_checkpoint() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let nan_dir = TestDir::new("omni-nan-ds");
    let nan_run = TestDir::new("omni-nan-run");
    let (nt, nv) = make_arena_train_val_ds(&nan_dir, 4, 4, 931);
    let ncfg = OmniTrainConfig { val_every: 2, val_episodes: 1, ..joint_val_cfg(3) };
    let mut ntr =
        new_world_tr(mcfg, 932, nt.clone(), Some(nv.clone()), ncfg.clone(), Some(&nan_run)).unwrap();
    assert!(ntr.train_epoch(0, None).unwrap().unwrap().is_best);
    let ep1_best = ntr.ema_model().unwrap().clone_weights().unwrap();
    corrupt_tensor_nan(ntr.ema_model().unwrap(), |n| n == "dynamics.out_conv.weight");
    let nrep2 = ntr.train_epoch(1, None).unwrap().unwrap();
    assert!(
        nrep2.val_psnr_1step.is_none()
            && !nrep2.is_best
            && nrep2.val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0)
    );
    assert_models_bit_identical(
        &load_omni_weights(nan_run.path().join("weights/best.folo")).unwrap().0,
        &ep1_best,
        "NaN dynamics",
    );
    drop(ntr);
    let nr = OmniTrainer::resume_with_config(
        nan_run.path().join("weights/last.folo"),
        OmniTrainConfig { val_every: 0, ..ncfg },
        nt,
        Some(nv),
        Some(nan_run.path().to_path_buf()),
    )
    .unwrap()
    .run(None, None)
    .unwrap();
    assert_eq!(nr.best_val_psnr, None);
}

#[test]
fn partial_nan_joint_detection_preserves_best_checkpoint() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let p_run = TestDir::new("omni-pnan-run");
    let p_tr_dir = TestDir::new("omni-pnan-t");
    let p_va_dir = TestDir::new("omni-pnan-v");
    let p_tr_ds = make_arena_world_ds(&p_tr_dir, 1, 4, true, 6301);
    let p_va_ds = make_arena_world_ds(&p_va_dir, 1, 4, true, 6302);
    let mut ptr = new_world_tr(
        mcfg.with_reward_done(false),
        6303,
        p_tr_ds,
        Some(p_va_ds),
        OmniTrainConfig {
            best_metric: OmniBestMetric::joint_balanced(),
            val_episodes: 1,
            ..joint_val_cfg(2)
        },
        Some(&p_run),
    )
    .unwrap();
    assert!(ptr.train_epoch(0, None).unwrap().unwrap().is_best);
    let ep1_bytes = std::fs::read(p_run.path().join("weights/best.folo")).unwrap();
    corrupt_tensor_nan(ptr.ema_model().unwrap(), |n| n.starts_with("detect_head."));
    let prep2 = ptr.train_epoch(1, None).unwrap().unwrap();
    assert!(
        prep2.val_psnr_1step.is_some_and(f32::is_finite)
            && prep2.val_det_loss.is_none()
            && prep2.val_map50.is_none()
            && !prep2.is_best
    );
    assert_eq!(std::fs::read(p_run.path().join("weights/best.folo")).unwrap(), ep1_bytes);
}

#[test]
fn nan_vision_validation_discards_both_metrics() {
    let v_dir = TestDir::new("omni-vnan-ds");
    let (v_tr, _, v_mcfg) = make_tiny_vision_ds(&v_dir, 4, 32, 6305);
    let mut vtr = new_vision_tr(
        v_mcfg,
        6306,
        v_tr.clone(),
        Some(v_tr),
        OmniTrainConfig {
            use_ema: true,
            val_every: 1,
            best_metric: OmniBestMetric::joint_balanced(),
            ..vision_cfg(2, 2, 6307)
        },
        None,
    )
    .unwrap();
    let vr1 = vtr.train_epoch(0, None).unwrap().unwrap();
    assert!(
        vr1.is_best
            && vr1.val_det_loss.is_some_and(f32::is_finite)
            && vr1.val_map50.is_some_and(|v| (0.0..=1.0).contains(&v))
    );
    corrupt_tensor_nan(vtr.ema_model().unwrap(), |n| n.starts_with("detect_head."));
    let vr2 = vtr.train_epoch(1, None).unwrap().unwrap();
    assert!(vr2.val_det_loss.is_none() && vr2.val_map50.is_none() && !vr2.is_best);
}

#[test]
fn sparse_frame_seven_rectangular_o2o_and_sidecar_guards() {
    let sp_dir = TestDir::new("omni-sparse-ds");
    let sp_synth = validation_arena(8, 941);
    write_world_synth(&sp_synth, sp_dir.path()).unwrap();
    let raw_sp = open_world(sp_dir.path()).unwrap();
    let mut sc = raw_sp.val.load_boxes().unwrap().unwrap();
    sc.episodes.get_mut(raw_sp.val.episode_id(0)).unwrap().iter_mut().for_each(Vec::clear);
    for (fi, fb) in sc.episodes.get_mut(raw_sp.val.episode_id(1)).unwrap().iter_mut().enumerate() {
        fb.clear();
        if fi == 7 {
            fb.push(FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 });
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
    let sp_tcfg = OmniTrainConfig { val_episodes: 1, ..joint_val_cfg(1) };
    let mut sp_tr =
        OmniTrainer::new_world(ro2o_m, Arc::new(l_sp.train), Some(Arc::new(l_sp.val)), sp_tcfg.clone(), None)
            .unwrap();
    let sp_sum = sp_tr.run(None, None).unwrap();
    assert!(sp_sum.epoch_reports[0].val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0));
    let best_ro = sp_tr.into_best_model().unwrap();
    assert!(
        best_ro.detect_head.head_mode() == HeadMode::O2o
            && !best_ro.detect_head.o2o_detach
            && best_ro.config().grad_checkpoint
    );

    for bad_cls in [false, true] {
        let bd = TestDir::new("omni-bad-val-sc");
        write_world_synth(&sp_synth, bd.path()).unwrap();
        let mut bsc = open_world(bd.path()).unwrap().val.load_boxes().unwrap().unwrap();
        if bad_cls {
            bsc.classes.reverse();
        } else {
            bsc.episodes.values_mut().next().unwrap().pop();
        }
        save_world_boxes(bd.path(), "val", &bsc).unwrap();
        let bl = open_world(bd.path()).unwrap();
        assert!(
            new_world_tr(
                ro2o_cfg.clone(),
                944,
                Arc::new(bl.train),
                Some(Arc::new(bl.val)),
                sp_tcfg.clone(),
                None
            )
            .is_err()
        );
    }
}
