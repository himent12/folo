//! Unit tests of `folo train`: `--set`, `--resume`, run-folder reservation, `folo stop`, and server CLI parity.

use clap::{CommandFactory, Parser};
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use serde_json::json;

use super::RunClaim;
use super::config::{apply_sets, config_of};
use super::resume::{check_resume_flags, names_teacher, resume_distill, same};
use crate::cli::{Cli, Command, TrainArgs};
use crate::output::{ExitCode, Out};

mod repeat;

fn apply(cfg: TrainConfig, s: &[&str]) -> Result<TrainConfig, crate::output::CliError> {
    apply_sets(cfg, &s.iter().map(|s| (*s).to_string()).collect::<Vec<_>>())
}

fn wr(p: impl AsRef<std::path::Path>, data: impl AsRef<[u8]>) {
    std::fs::write(p, data).unwrap()
}

pub(super) fn parse_train(argv: &[&str]) -> TrainArgs {
    let Command::Train(mut args) = Cli::try_parse_from(argv).expect("parse").command else {
        panic!("not train")
    };
    if let Ok(matches) = Cli::command().try_get_matches_from(argv)
        && let Some(("train", m)) = matches.subcommand()
    {
        args.explicit = crate::explicit_args(m);
    }
    args
}

pub(super) fn parse_train_cmd(cmd: &str) -> TrainArgs {
    parse_train(&cmd.split_whitespace().collect::<Vec<_>>())
}

#[test]
fn set_overrides_and_object_merging() {
    let def = TrainConfig::default;
    let c =
        apply(def(), &["momentum=0.9", "loss.tal.topk = 13", "augment.degrees=5", "auto_rule=1", "head=o2o"])
            .unwrap();
    assert_eq!(
        (c.momentum, c.loss.tal.topk, c.augment.degrees, c.auto_rule, json!(c.head)),
        (0.9, 13, 5.0, 1, json!("o2o"))
    );
    assert_eq!(apply(def(), &[]).unwrap(), def());
    for bad in [
        "momentum",
        "nope=1",
        "loss.tal.nope=1",
        "momentum=fast",
        "loss.tal.topk=-1",
        r#"loss={"cls_gian":1.0}"#,
        r#"loss={"tal":{"topk":13,"nope":1}}"#,
        r#"augment={"degres":5}"#,
        r#"loss.tal={"top_k":13}"#,
    ] {
        assert_eq!(apply(def(), &[bad]).unwrap_err().code, "invalid_config", "{bad}");
    }
    let mut cfg = def();
    cfg.augment.mosaic = 0.0;
    let c = apply(cfg, &[r#"augment={"degrees":5}"#]).unwrap();
    assert_eq!((c.augment.mosaic, c.augment.degrees), (0.0, 5.0));
    let c = apply(def(), &[r#"loss={"cls_gain":1.0,"tal":{"topk":13}}"#]).unwrap();
    assert_eq!((c.loss.cls_gain, c.loss.tal.topk, c.loss.box_gain), (1.0, 13, 7.5));

    for (key, flag) in [
        ("name=x", "--name"),
        ("dataset=D:/elsewhere", "--data"),
        ("data_format=coco", "--format"),
        ("arch=folo-s", "--model"),
        ("device=gpu:0", "--device"),
        (" amp =true", "--amp"),
    ] {
        let e = apply(def(), &[key]).unwrap_err();
        assert_eq!((e.code.as_str(), e.exit), ("invalid_config", ExitCode::Usage), "{key}");
        assert!(e.message.contains(flag), "{key}: {}", e.message);
    }
    let e = apply(TrainConfig { amp: true, ..def() }, &["amp=false"]).unwrap_err();
    assert_eq!((e.code.as_str(), e.exit), ("invalid_config", ExitCode::Usage));
    assert!(e.message.contains("contradicts --amp"), "{}", e.message);
}

#[test]
fn resume_flag_and_value_checks() {
    let e = check_resume_flags(
        &parse_train_cmd("folo train --resume r/weights/last.folo --weights other.folo"),
        &TrainConfig::default(),
    )
    .unwrap_err();
    assert_eq!((e.code.as_str(), e.exit), ("invalid_config", ExitCode::Usage));
    assert!(e.message.contains("--weights"), "{}", e.message);

    for stored_auto in [false, true] {
        let stored = TrainConfig { auto_batch: stored_auto, ..TrainConfig::default() };
        for bad in ["NaN", "inf", "-inf", "0.99", "0.1"] {
            let args = parse_train_cmd(&format!(
                "folo train --resume r/weights/last.folo --auto-batch-target={bad}"
            ));
            let e = check_resume_flags(&args, &stored).unwrap_err();
            assert_eq!(
                (e.code.as_str(), e.exit),
                ("invalid_config", ExitCode::Usage),
                "auto={stored_auto} bad={bad}"
            );
        }
    }

    let f32s = |a, b| same(&a, &b, true);
    assert!(!f32s(json!(20_261_108u64), json!(20_261_109u64)) && !f32s(json!(u64::MAX), json!(u64::MAX - 1)));
    assert!(f32s(json!(16), json!(16u32)) && f32s(json!(0.015f32 as f64), json!(0.015f32)));
    assert!(f32s(json!([0.015f32 as f64, 0.7]), json!([0.015f32, 0.7f32])) && !f32s(json!(0.5), json!(0.6)));
    assert!(
        !f32s(json!(1e-7), json!(1e-6)) && f32s(json!(folo_vision::train::f32_decimal(1e-7)), json!(1e-7f32))
    );
    assert!(!same(&json!(1e-50), &json!(0.0), false) && same(&json!(0.01), &json!(0.01), false));
}

#[test]
fn teacher_flag_and_distill_keys() {
    use folo_vision::loss::{BoxLossKind, ClsLossKind};
    assert_eq!(parse_train_cmd("folo train --data d --teacher folo-s").teacher.as_deref(), Some("folo-s"));
    assert_eq!(parse_train_cmd("folo train --data d").teacher, None);
    assert_eq!(super::teacher_setting("folo-s"), "folo-s");
    let dir = TestDir::new("teacher-setting");
    wr(dir.join("t.folo"), b"x");
    let file = folo_api::json::path(dir.join("t.folo"));
    assert_eq!(super::teacher_setting(&file), file);

    let distilled =
        || TrainConfig { distill: Some(folo_vision::DistillConfig::new("folo-s")), ..Default::default() };
    let d = apply(distilled(), &["distill.temperature=2", "distill.cls_gain=0.25"]).unwrap().distill.unwrap();
    assert_eq!((d.temperature, d.cls_gain, d.dfl_gain), (2.0, 0.25, 1.5));

    let c = apply(
        distilled(),
        &[
            "wd_eff=0.004",
            "decoupled_wd=true",
            "cautious_wd=true",
            "gauge_norm=true",
            "bn_freeze_close_mosaic=true",
            "cls_lr_close_scale=0.333",
            "loss.mal_gamma=1.5",
            "loss.nwd_weight=0.5",
            "loss.tal.nwd_weight=0.5",
            "loss.tal.eps_free=true",
            "distill.bckd_gamma=1.5",
            "distill.background_cls_scale=0.375",
            "distill.gt_verify=true",
            "distill.cross_kd_gain=0.5",
            "distill.cwd_gain=0.75",
            "distill.cwd_temperature=3.0",
            "distill.iou_gain=1.0",
            "backbone_layer_decay=0.8",
            "distill.anneal=cosine",
            "distill.close_scale=0.25",
            "distill.teacher_weights=[0.6,0.4]",
        ],
    )
    .unwrap();
    assert!(
        c.wd_eff == Some(0.004)
            && c.decoupled_wd
            && c.cautious_wd
            && c.gauge_norm
            && c.bn_freeze_close_mosaic
            && (c.cls_lr_close_scale - 0.333).abs() < 1e-9
    );
    let d = c.distill.unwrap();
    assert_eq!(c.backbone_layer_decay, 0.8);
    assert_eq!(d.anneal, folo_vision::DistillAnneal::Cosine);
    assert_eq!(d.close_scale, 0.25);
    assert_eq!(d.background_cls_scale, 0.375);
    assert_eq!(
        (
            c.loss.mal_gamma,
            c.loss.nwd_weight,
            c.loss.tal.nwd_weight,
            c.loss.tal.eps_free,
            d.bckd_gamma,
            d.gt_verify,
            d.cross_kd_gain,
            d.cwd_gain,
            d.cwd_temperature,
            d.iou_gain,
            d.teacher_weights.as_deref(),
        ),
        (1.5, 0.5, 0.5, true, 1.5, true, 0.5, 0.75, 3.0, 1.0, Some(&[0.6f32, 0.4][..]))
    );
    assert_eq!(apply(TrainConfig::default(), &["distill.cls_gain=1"]).unwrap_err().code, "invalid_config");

    // Multi-teacher comma-separated resolution (and literal comma filename + empty entry error).
    wr(dir.join("t2.folo"), b"y");
    let file2 = folo_api::json::path(dir.join("t2.folo"));
    assert_eq!(
        super::resolve_teacher_setting(&format!("{file}, {file2}")).unwrap(),
        format!("{file},{file2}")
    );
    wr(dir.join("a,b.folo"), b"z");
    let comma_file = folo_api::json::path(dir.join("a,b.folo"));
    assert_eq!(super::resolve_teacher_setting(&comma_file).unwrap(), comma_file);
    assert_eq!(super::resolve_teacher_setting(&format!("{file},")).unwrap_err().code, "invalid_config");

    let w = apply(
        TrainConfig::default(),
        &[
            "musgd.ortho=polar3_cs9",
            "ema_mode=power",
            "loss.box_loss=saeiou",
            "loss.dfl_crps_weight=0.25",
            "loss.cls_loss=vfl",
        ],
    )
    .unwrap();
    assert_eq!(
        (w.musgd.ortho, w.ema_mode, w.loss.box_loss, w.loss.dfl_crps_weight, w.loss.cls_loss),
        (
            folo_nn::optim::MuonOrtho::Polar3Cs9,
            folo_nn::EmaMode::Power,
            BoxLossKind::Saeiou,
            0.25,
            ClsLossKind::Vfl
        )
    );
    assert!(w.loss.validate_params().is_ok());
    assert_eq!(
        apply(TrainConfig::default(), &["loss.cls_loss=qfl"]).unwrap().loss.cls_loss,
        ClsLossKind::Qfl
    );
}

fn resume_args(extra: &[&str]) -> TrainArgs {
    parse_train(&[&["folo", "train", "--resume", "r/weights/last.folo"][..], extra].concat())
}

fn res_distill(extra: &[&str], cfg: &TrainConfig) -> folo_vision::DistillConfig {
    resume_distill(&resume_args(extra), cfg).unwrap().unwrap()
}

#[test]
fn resume_overrides_the_teacher() {
    let dir = TestDir::new("resume-teacher");
    wr(dir.join("t.folo"), b"x");
    let file = folo_api::json::path(dir.join("t.folo"));
    let plain = TrainConfig::default();
    let mut tuned = folo_vision::DistillConfig::new("folo-s");
    tuned.temperature = 3.0;
    tuned.background_cls_scale = 0.25;
    let distilled = TrainConfig { distill: Some(tuned), ..Default::default() };

    assert_eq!(resume_distill(&resume_args(&[]), &distilled).unwrap(), None);
    for (extra, names) in [
        (&[][..], false),
        (&["--vfm-dir", "d"], false),
        (&["--set", "distill.teacher_weights=[1.0]", "--set", "distill.cls_gain=2"], false),
        (&["--teacher", "folo-s"], true),
        (&["--set", "distill.teacher=folo-s"], true),
    ] {
        assert_eq!(names_teacher(&resume_args(extra)), names, "{extra:?}");
    }
    let a = resume_args(&["--teacher", &file]);
    assert!(check_resume_flags(&a, &plain).is_ok());
    assert_eq!(resume_distill(&a, &plain).unwrap(), Some(folo_vision::DistillConfig::new(file.clone())));
    let d = res_distill(&["--teacher", &file, "--set", "distill.cls_gain=0.25"], &distilled);
    assert_eq!((d.teacher.as_str(), d.cls_gain, d.temperature), (file.as_str(), 0.25, 3.0));
    let d = res_distill(&["--set", "distill.dfl_gain=0"], &distilled);
    assert_eq!((d.teacher.as_str(), d.dfl_gain), ("folo-s", 0.0));
    assert_eq!(d.background_cls_scale, 0.25);
    let d = res_distill(&["--set", "distill.anneal=linear"], &distilled);
    assert_eq!(d.anneal, folo_vision::DistillAnneal::Linear);
    let d = res_distill(&["--set", "distill.background_cls_scale=0"], &distilled);
    assert_eq!(d.background_cls_scale, 0.0);
    wr(dir.join("t2.folo"), b"y");
    let file2 = folo_api::json::path(dir.join("t2.folo"));
    let ens = res_distill(
        &[
            "--teacher",
            &format!("{file},{file2}"),
            "--set",
            "distill.cwd_gain=0.5",
            "--set",
            "distill.iou_gain=1.0",
            "--set",
            "distill.teacher_weights=[0.6,0.4]",
        ],
        &plain,
    );
    assert_eq!(
        (ens.teacher.as_str(), ens.cwd_gain, ens.iou_gain, ens.teacher_weights.as_deref()),
        (format!("{file},{file2}").as_str(), 0.5, 1.0, Some(&[0.6f32, 0.4][..]))
    );
    let weighted_stored = TrainConfig { distill: Some(ens), ..Default::default() };
    assert_eq!(
        res_distill(&["--set", "distill.teacher_weights=null"], &weighted_stored).teacher_weights,
        None
    );
    let vfm_dir = dir.join("vfm_only");
    std::fs::create_dir_all(&vfm_dir).unwrap();
    let vfm_s = folo_api::json::path(&vfm_dir);
    for (extra, cfg, needle) in [
        (&["--set", "distill.dfl_gain=1"][..], &plain, "--teacher"),
        (&["--teacher", &file, "--set", "distill.temperature=0"], &plain, "distill.temperature"),
        (&["--teacher", "no/such/teacher.folo"], &plain, ""),
        (&["--set", "distill.background_cls_scale=1.01"], &distilled, "distill.background_cls_scale"),
        (
            &["--teacher", &format!("{file},{file2}"), "--set", "distill.teacher_weights=[1.0]"],
            &plain,
            "expected 2",
        ),
        (&["--teacher", &file], &weighted_stored, "expected 1"),
        (&["--vfm-dir", &vfm_s, "--set", "distill.teacher_weights=[1.0]"], &plain, "distill.teacher_weights"),
    ] {
        let msg = resume_distill(&resume_args(extra), cfg).unwrap_err().message;
        assert!(msg.contains(needle), "{extra:?}: {msg}");
    }
}

#[test]
fn vfm_flag_standalone_combined_and_resume_overrides() {
    let dir = TestDir::new("vfm-cli");
    let (v1, v2) = (dir.join("vfm_train"), dir.join("vfm_unlabeled"));
    std::fs::create_dir_all(&v1).unwrap();
    std::fs::create_dir_all(&v2).unwrap();
    let (v1_s, v2_s) = (folo_api::json::path(&v1), folo_api::json::path(&v2));
    wr(dir.join("t.folo"), b"x");
    let t_s = folo_api::json::path(dir.join("t.folo"));

    let parsed = parse_train(&["folo", "train", "--data", "d", "--vfm-dir", &format!("{v1_s},{v2_s}")]);
    assert_eq!(parsed.vfm_dir.as_deref(), Some(format!("{v1_s},{v2_s}").as_str()));
    assert_eq!(super::resolve_vfm_dir_setting(&v1_s).unwrap(), v1_s);
    assert_eq!(super::resolve_vfm_dir_setting(&format!("{v1_s}, {v2_s}")).unwrap(), format!("{v1_s},{v2_s}"));
    for bad in [format!("{v1_s},"), folo_api::json::path(dir.join("missing"))] {
        assert_eq!(super::resolve_vfm_dir_setting(&bad).unwrap_err().code, "invalid_config");
    }
    assert!(
        Cli::try_parse_from(["folo", "train", "--data", "d", "--cloud", "cc_1", "--vfm-dir", &v1_s]).is_err()
    );

    let standalone =
        apply(TrainConfig::default(), &[&format!("distill.vfm_dir={v1_s}"), "distill.vfm_gain=0.75"])
            .unwrap();
    let d = standalone.distill.as_ref().unwrap();
    assert!(!d.has_teacher() && d.has_vfm() && standalone.validate().is_ok());
    assert_eq!((d.vfm_dir.as_deref(), d.vfm_gain), (Some(v1_s.as_str()), 0.75));
    for bad in ["distill.vfm_gain=1", r#"distill={"teacher":"rel/t.folo"}"#, "distill.vfm_p4_gain=0.5"] {
        assert_eq!(apply(TrainConfig::default(), &[bad]).unwrap_err().code, "invalid_config");
    }

    let plain = TrainConfig::default();
    let distill_cfg = |d| TrainConfig { distill: Some(d), ..Default::default() };
    let vfm_cfg = |dir: &str, p5, p4| distill_cfg(folo_vision::DistillConfig::new_vfm_dual(dir, p5, p4));

    assert!(
        resume_distill(
            &resume_args(&["--vfm-dir", &v1_s, "--set", "distill.teacher=no/such/teacher.folo"]),
            &plain
        )
        .is_err()
    );
    let d_set_t = res_distill(&["--vfm-dir", &v1_s, "--set", &format!("distill.teacher={t_s}")], &plain);
    assert_eq!((d_set_t.teacher.as_str(), d_set_t.vfm_dir.as_deref()), (t_s.as_str(), Some(v1_s.as_str())));

    let v12 = format!("{v1_s},{v2_s}");
    let a_vfm = resume_args(&["--vfm-dir", &v12]);
    assert!(check_resume_flags(&a_vfm, &plain).is_ok());
    let d_vfm = resume_distill(&a_vfm, &plain).unwrap().unwrap();
    assert!(!d_vfm.has_teacher() && d_vfm.has_vfm());
    assert_eq!(
        (d_vfm.vfm_dir.as_deref(), d_vfm.vfm_gain),
        (Some(v12.as_str()), folo_vision::loss::DEFAULT_VFM_GAIN)
    );

    let d_both =
        res_distill(&["--teacher", &t_s, "--vfm-dir", &v1_s, "--set", "distill.vfm_gain=0.5"], &plain);
    assert!(d_both.has_teacher() && d_both.has_vfm());
    assert_eq!(
        (d_both.teacher.as_str(), d_both.vfm_dir.as_deref(), d_both.vfm_gain),
        (t_s.as_str(), Some(v1_s.as_str()), 0.5)
    );

    let d_set =
        res_distill(&["--set", &format!("distill.vfm_dir={v1_s}"), "--set", "distill.vfm_gain=1.25"], &plain);
    assert!(!d_set.has_teacher() && d_set.has_vfm());
    assert_eq!((d_set.vfm_dir.as_deref(), d_set.vfm_gain), (Some(v1_s.as_str()), 1.25));

    let fresh_dual = apply(
        distill_cfg(folo_vision::DistillConfig::new_vfm(v1_s.clone(), folo_vision::loss::DEFAULT_VFM_GAIN)),
        &["distill.vfm_p4_gain=0.5"],
    )
    .unwrap();
    let d_dual = fresh_dual.distill.as_ref().unwrap();
    assert_eq!((d_dual.vfm_gain, d_dual.vfm_p4_gain, fresh_dual.validate().is_ok()), (1.0, 0.5, true));

    let fresh_p4 =
        apply(TrainConfig::default(), &[&format!("distill.vfm_dir={v1_s}"), "distill.vfm_p4_gain=0.5"])
            .unwrap();
    let d_p4 = fresh_p4.distill.as_ref().unwrap();
    assert!(
        !d_p4.has_teacher()
            && d_p4.has_vfm()
            && !d_p4.has_vfm_p5()
            && d_p4.has_vfm_p4()
            && fresh_p4.validate().is_ok()
    );
    assert_eq!((d_p4.vfm_gain, d_p4.vfm_p4_gain), (0.0, 0.5));
    assert!(
        resume_distill(&resume_args(&["--teacher", &t_s, "--set", "distill.vfm_p4_gain=0.5"]), &plain)
            .is_err()
    );

    for (key, want) in [("vfm_p3_gain", (0.5, 0.0)), ("vfm_rel_gain", (0.0, 0.5))] {
        let cfg = apply(
            TrainConfig::default(),
            &[&format!("distill.vfm_dir={v1_s}"), &format!("distill.{key}=0.5")],
        )
        .unwrap();
        assert!(cfg.validate().is_ok());
        let d = res_distill(&["--vfm-dir", &v2_s], &cfg);
        assert!(!d.has_vfm_p5() && d.has_vfm());
        assert_eq!((d.vfm_p3_gain, d.vfm_rel_gain), want);
    }

    let vfm_stored = distill_cfg(folo_vision::DistillConfig::new_vfm(v1_s.clone(), 1.0));
    let (p4_stored, dual_stored) = (vfm_cfg(&v1_s, 0.0, 0.5), vfm_cfg(&v1_s, 1.0, 0.5));
    for (extra, cfg, want_dir, want_p5, want_p4) in [
        (&["--set", "distill.vfm_gain=0.25"][..], &vfm_stored, v1_s.as_str(), 0.25, 0.0),
        (&["--vfm-dir", &v1_s, "--set", "distill.vfm_p4_gain=0.5"], &plain, v1_s.as_str(), 1.0, 0.5),
        (
            &["--vfm-dir", &v1_s, "--set", "distill.vfm_gain=0", "--set", "distill.vfm_p4_gain=0.5"],
            &plain,
            v1_s.as_str(),
            0.0,
            0.5,
        ),
        (&["--vfm-dir", &v2_s], &p4_stored, v2_s.as_str(), 0.0, 0.5),
        (&["--set", "distill.vfm_p4_gain=0"], &dual_stored, v1_s.as_str(), 1.0, 0.0),
    ] {
        let d = res_distill(extra, cfg);
        assert_eq!((d.vfm_dir.as_deref(), d.vfm_gain, d.vfm_p4_gain), (Some(want_dir), want_p5, want_p4));
    }
}

#[test]
fn concurrent_runs_reserve_distinct_folders() {
    let project = TestDir::new("reserve");
    let mut dirs: Vec<_> = (0..8)
        .map(|_| {
            let p = project.to_path_buf();
            std::thread::spawn(move || super::reserve_dir(&p, "shapes-n").unwrap().0)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    dirs.sort();
    dirs.dedup();
    assert_eq!(dirs.len(), 8);
    assert!(dirs.contains(&project.join("shapes-n")) && dirs.contains(&project.join("shapes-n8")));
}

fn stop_code(dir: &std::path::Path) -> Option<String> {
    super::request_stop(dir, Out { json: false }).err().map(|e| e.code)
}

fn run_folder(root: &TestDir, name: &str, lines: &str) -> (std::path::PathBuf, RunClaim) {
    let (dir, claim) = super::reserve_dir(root, name).unwrap();
    std::fs::create_dir(dir.join("weights")).unwrap();
    wr(dir.join("metrics.jsonl"), lines);
    (dir, claim)
}

fn to_cfg_args(args: TrainArgs) -> TrainConfig {
    apply_sets(
        config_of(&args, "r".into(), "d".into(), args.model.clone(), folo_vision::model::HeadMode::O2m)
            .unwrap(),
        &args.set,
    )
    .unwrap()
}

fn to_cfg(cmd: &str) -> TrainConfig {
    to_cfg_args(parse_train_cmd(cmd))
}

const STEP: &str = "{\"event\":\"step\",\"step\":1,\"loss\":0.5}\n";
const COMPLETED: &str = "{\"event\":\"status\",\"status\":\"completed\",\"error\":null}\n";

#[test]
fn stop_and_claim_lifecycle_and_safety() {
    let stop = |p: &std::path::Path| p.join("stop");
    let root = TestDir::new("stop-lifecycle");
    let other = root.join("other");
    std::fs::create_dir_all(other.join("weights")).unwrap();
    wr(other.join("config.json"), r#"{"app":"unrelated settings"}"#);
    wr(other.join("metrics.jsonl"), "{\"step\":1,\"loss\":0.5}\n");
    wr(stop(&other), b"keep these bytes");
    assert_eq!(stop_code(&other).as_deref(), Some("run_not_found"));
    assert_eq!(std::fs::read(stop(&other)).unwrap(), b"keep these bytes");
    std::fs::remove_file(stop(&other)).unwrap();
    assert_eq!(stop_code(&other).as_deref(), Some("run_not_found"));
    assert_eq!(std::fs::read_dir(&other).unwrap().count(), 3);

    // Ended runs do not read their log (torn, big, or exclusively held on Windows).
    let big =
        format!("{{\"event\":\"status\",\"status\":\"completed\",\"error\":\"{}\"}}\n", "x".repeat(70_000));
    for (name, log) in
        [("torn", format!("{STEP}{COMPLETED}{{\"event\":\"st")), ("big", format!("{STEP}{big}"))]
    {
        let (dir, claim) = run_folder(&root, name, &log);
        drop(claim);
        assert!(stop_code(&dir).as_deref() == Some("run_not_active") && !stop(&dir).exists(), "{name}");
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let (dir, claim) = run_folder(&root, "held", &format!("{STEP}{COMPLETED}"));
        drop(claim);
        let _held =
            std::fs::OpenOptions::new().read(true).share_mode(0).open(dir.join("metrics.jsonl")).unwrap();
        assert!(stop_code(&dir).as_deref() == Some("run_not_active") && !stop(&dir).exists());
    }

    // Follows trainer process lifetime and idempotent double-stop.
    let (dir, claim) = super::reserve_dir(&root, "setup").unwrap();
    assert!(stop_code(&dir).is_none() && stop(&dir).is_file() && RunClaim::take(&dir).unwrap().is_none());
    wr(stop(&dir), b"pending");
    assert!(stop_code(&dir).is_none() && std::fs::read(stop(&dir)).unwrap() == b"pending");
    drop(claim);
    assert!(!stop(&dir).exists() && stop_code(&dir).as_deref() == Some("run_not_active"));
    assert!(!stop(&dir).exists());
    wr(stop(&dir), b"stop\n");
    assert!(stop_code(&dir).as_deref() == Some("run_not_active") && !stop(&dir).exists());
    wr(stop(&dir), b"stop\n");
    let resumed = RunClaim::take(&dir).unwrap().expect("free");
    assert!(!stop(&dir).exists() && stop_code(&dir).is_none());
    drop(resumed);

    // Late confirm_request retracts stale stop file; active claim keeps it.
    let (late, claim) = run_folder(&root, "late", STEP);
    drop(claim);
    super::stop::write_request(&late).unwrap();
    assert!(stop(&late).is_file());
    let confirm = || super::stop::confirm_request(&late, Out { json: false });
    assert!(confirm().unwrap_err().code == "run_not_active" && !stop(&late).exists());
    let claim = RunClaim::take(&late).unwrap().expect("free");
    super::stop::write_request(&late).unwrap();
    assert!(confirm().is_ok() && stop(&late).is_file());
    drop(claim);
}

#[test]
fn stop_server_runs_and_marker_preservation() {
    let root = TestDir::new("stop-server-marker");
    let srv = root.join("runs/run_a1");
    std::fs::create_dir_all(srv.join("weights")).unwrap();
    wr(srv.join("metrics.jsonl"), STEP);
    wr(srv.join("run.json"), r#"{"run":{"id":"run_a1","status":"running"},"dataset":{}}"#);
    let err = super::request_stop(&srv, Out { json: false }).unwrap_err();
    assert_eq!(err.code, "run_owned_by_server");
    assert!(
        err.hint.as_deref().is_some_and(|h| h.contains("/api/runs/run_a1/stop"))
            && !srv.join("stop").exists()
    );

    // A server run resumed by CLI is stoppable while CLI holds its claim, then reverts to server-owned.
    let claim = RunClaim::take(&srv).unwrap().expect("free");
    assert!(stop_code(&srv).is_none() && srv.join("stop").is_file());
    drop(claim);
    assert_eq!(stop_code(&srv).as_deref(), Some("run_owned_by_server"));

    // Claim preserves existing FOLO marker, creates marker for old runs, and refuses foreign markers.
    let ours = root.join("ours");
    std::fs::create_dir(&ours).unwrap();
    let kept = br#"{"owner":"folo train","note":"kept"}"#;
    wr(ours.join("folo-train.json"), kept);
    drop(RunClaim::take(&ours).unwrap().expect("free"));
    assert_eq!(std::fs::read(ours.join("folo-train.json")).unwrap(), kept);

    let old = root.join("old");
    std::fs::create_dir_all(old.join("weights")).unwrap();
    drop(RunClaim::take(&old).unwrap().expect("free"));
    assert_eq!(std::fs::read(old.join("folo-train.json")).unwrap(), b"{\"owner\":\"folo train\"}\n");

    let user = root.join("user");
    std::fs::create_dir(&user).unwrap();
    wr(user.join("folo-train.json"), b"{\"mine\":true}");
    wr(user.join("stop"), b"keep");
    assert_eq!(RunClaim::take(&user).err().expect("refused").kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(
        (std::fs::read(user.join("folo-train.json")).unwrap(), std::fs::read(user.join("stop")).unwrap()),
        (b"{\"mine\":true}".to_vec(), b"keep".to_vec())
    );
    assert_eq!(std::fs::read_dir(&user).unwrap().count(), 2);
}

#[test]
fn copied_run_command_preserves_distillation_for_teacher_bank_and_both() {
    use folo_server::cli::{recorded_distill, train_command, with_distill};
    use folo_vision::DistillConfig;

    let dir = TestDir::new("copy-distillation");
    let teacher_file = dir.join("test teacher.folo");
    wr(&teacher_file, b"fixture");
    let path = folo_api::json::path(&teacher_file);
    let vfm = dir.join("features");
    std::fs::create_dir(&vfm).unwrap();
    let bank = folo_api::json::path(&vfm);
    let api: folo_api::TrainConfig = serde_json::from_value(json!({"dataset_id": "ds_1"})).unwrap();
    let teacher = DistillConfig {
        bckd_gamma: 1.5,
        background_cls_scale: 0.5,
        gt_verify: true,
        iou_gain: 0.125,
        close_scale: 0.25,
        anneal: folo_vision::DistillAnneal::Cosine,
        ..DistillConfig::new(&path)
    };
    for expected in [
        DistillConfig::new(path),
        teacher.clone(),
        DistillConfig {
            close_scale: 0.0,
            anneal: folo_vision::DistillAnneal::Linear,
            vfm_p3_gain: 0.25,
            vfm_rel_gain: 0.75,
            ..DistillConfig::new_vfm(&bank, 1.0)
        },
        DistillConfig { vfm_dir: Some(bank.clone()), vfm_gain: 0.5, ..teacher },
    ] {
        wr(dir.join("config.json"), json!({"train":{"distill":expected}}).to_string());
        let cmd = with_distill(
            train_command(&api, "data", folo_api::DatasetFormat::Coco, None),
            recorded_distill(&dir),
        );
        let args = parse_train(&cmd.argv.iter().map(String::as_str).collect::<Vec<_>>());
        let mut base = TrainConfig::default();
        super::apply_distill_cli_flags(&mut base, args.teacher.as_deref(), args.vfm_dir.as_deref()).unwrap();
        let actual = apply_sets(base, &args.set).unwrap().distill.unwrap();
        assert_eq!(actual, expected, "{}", cmd.cli);
        assert_eq!(cmd.cli.matches("distill.close_scale=").count(), usize::from(expected.close_scale != 1.0));
    }
}

#[test]
fn server_cli_commands_train_the_servers_config() {
    use folo_vision::model::HeadMode;
    let base: folo_api::TrainConfig =
        serde_json::from_value(json!({ "dataset_id": "ds_1", "name": "fasteners-n" })).unwrap();
    let mut all = base.clone();
    (all.name, all.arch, all.epochs, all.batch, all.imgsz, all.seed) =
        ("my run 'two'".into(), folo_api::Arch::S, 37, 8, 320, 7);
    (all.device, all.optimizer, all.lr0, all.amp, all.head) =
        ("gpu:0".into(), folo_api::Optimizer::Sgd, 0.0123, true, folo_api::Head::O2o);
    all.augment = folo_api::Augment {
        mosaic: 0.5,
        mixup: 0.15,
        hsv: [0.0, 0.25, 0.333],
        fliplr: 0.0,
        scale: 0.9,
        translate: 0.05,
        close_mosaic: 3,
    };
    let adamw = folo_api::TrainConfig { optimizer: folo_api::Optimizer::Adamw, ..base.clone() };
    let flaglike = folo_api::TrainConfig { name: "--amp".into(), ..base.clone() };
    let (data, auto, coco) =
        ("C:/data sets/fasteners", folo_api::DatasetFormat::Auto, folo_api::DatasetFormat::Coco);
    for (api, arch_override, format, weights, file_head) in [
        (base.clone(), None, auto, None, HeadMode::O2m),
        (all.clone(), None, coco, None, HeadMode::O2m),
        (adamw.clone(), None, folo_api::DatasetFormat::Yolo, None, HeadMode::O2m),
        (flaglike, None, auto, None, HeadMode::O2m),
        (base.clone(), None, auto, Some("folo-n"), HeadMode::O2o),
        (all.clone(), None, coco, Some("D:/folo/runs/run_1a2b/weights/best.folo"), HeadMode::O2o),
        (base.clone(), Some("folo2-n"), auto, None, HeadMode::O2m),
        (adamw, Some("folo2-n"), auto, None, HeadMode::O2m),
        (all, Some("folo2-s"), coco, None, HeadMode::O2m),
        (base, Some("folo2-n"), auto, Some("D:/folo/runs/run_v2/weights/best.folo"), HeadMode::O2o),
    ] {
        let cmd = folo_server::cli::with_arch(
            folo_server::cli::train_command(&api, data, format, weights),
            arch_override,
        );
        let argv: Vec<&str> = cmd.argv.iter().map(String::as_str).collect();
        let args = parse_train(&argv);
        assert_eq!((args.data.as_deref(), args.weights.as_deref()), (Some(data), weights), "{}", cmd.cli);
        if let Some(name) = args.name.as_deref() {
            super::check_run_name(name).unwrap_or_else(|e| panic!("{}: {e:?}", cmd.cli));
        }
        let want_format = match format {
            folo_api::DatasetFormat::Auto => folo_data::Format::Auto,
            folo_api::DatasetFormat::Yolo => folo_data::Format::Yolo,
            folo_api::DatasetFormat::Coco => folo_data::Format::Coco,
        };
        assert_eq!(crate::dataset::format_of(args.format), want_format, "{}", cmd.cli);
        let arch = if weights.is_some() {
            arch_override.unwrap_or_else(|| api.arch.as_str()).into()
        } else {
            args.model.clone()
        };
        let got = config_of(&args, args.name.clone().unwrap(), data.into(), arch, file_head).unwrap();
        let mut want = folo_vision::TrainConfig::from_api_with_arch(&api, arch_override).unwrap();
        (want.dataset, want.data_format, want.workers) = (data.into(), want_format, got.workers);
        assert_eq!(got, want, "{}", cmd.cli);
    }
}

#[test]
fn folo2_cli_recipe_defaults_and_set_overrides() {
    use folo_nn::optim::MuonGeoMode;
    use folo_vision::loss::BoxLossKind;

    let v2 = |extra: &str| to_cfg(&format!("folo train --data d --model folo2-n {extra}"));

    let def = v2("");
    assert_eq!(
        (def.musgd.geo, def.loss.tal.eps_free, def.loss.box_loss, def.loss.box_gain),
        (MuonGeoMode::Geo, true, BoxLossKind::Rpiou, folo_vision::train::FOLO2_RPIOU_BOX_GAIN)
    );
    assert!(
        def.decoupled_wd
            && def.cautious_wd
            && def.weight_decay == folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY
    );

    let adam = v2("--optimizer adamw");
    assert!(!adam.cautious_wd && !adam.decoupled_wd && adam.weight_decay == 0.0005);

    let ov = v2(
        "--set loss.box_loss=ciou --set loss.box_gain=7.5 --set musgd.geo=legacy --set loss.tal.eps_free=false --set cautious_wd=false --set decoupled_wd=false --set weight_decay=0.0005",
    );
    assert_eq!(
        (ov.musgd.geo, ov.loss.tal.eps_free, ov.loss.box_loss, ov.loss.box_gain),
        (MuonGeoMode::Legacy, false, BoxLossKind::Ciou, 7.5)
    );
    assert!(!ov.decoupled_wd && !ov.cautious_wd && ov.weight_decay == 0.0005);

    let tiny = "--device cpu --epochs 1 --batch 2 --imgsz 64 --workers 1";
    let set_adam = v2(&format!("{tiny} --set optimizer=adamw"));
    assert!(!set_adam.decoupled_wd && !set_adam.cautious_wd && set_adam.weight_decay == 0.0005);
    let set_adam_wd = v2("--set optimizer=adamw --set weight_decay=0.001");
    assert!(!set_adam_wd.decoupled_wd && !set_adam_wd.cautious_wd && set_adam_wd.weight_decay == 0.001);
    assert!(v2("--set optimizer=adamw --set cautious_wd=true").cautious_wd);
    let set_musgd = v2("--optimizer adamw --set optimizer=musgd");
    assert!(
        set_musgd.decoupled_wd
            && set_musgd.cautious_wd
            && set_musgd.weight_decay == folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY
    );

    let set_r3 = v2(&format!("{tiny} --set auto_rule=3"));
    let synth = folo_data::synthetic::SyntheticConfig {
        images: 6,
        imgsz: 64,
        classes: vec!["circle".into(), "square".into()],
        seed: 7,
        val_fraction: 2.0 / 6.0,
        ..Default::default()
    };
    let train_ds: std::sync::Arc<dyn folo_data::Dataset> = std::sync::Arc::new(
        folo_data::synthetic::SyntheticDataset::new(synth.clone(), folo_data::Split::Train).unwrap(),
    );
    let val_ds: std::sync::Arc<dyn folo_data::Dataset> = std::sync::Arc::new(
        folo_data::synthetic::SyntheticDataset::new(synth, folo_data::Split::Val).unwrap(),
    );
    let v1_set_adam =
        to_cfg("folo train --data d --model folo-n --imgsz 64 --batch 2 --epochs 1 --set optimizer=adamw");
    assert!(
        !v1_set_adam.decoupled_wd
            && !v1_set_adam.cautious_wd
            && (v1_set_adam.weight_decay - 0.0005).abs() < 1e-12
    );
    for cfg in [set_adam, set_r3, v1_set_adam] {
        let data = folo_vision::TrainData {
            train: train_ds.clone(),
            val: val_ds.clone(),
            classes: vec!["circle".into(), "square".into()],
        };
        let trainer = folo_vision::Trainer::new(cfg, data, folo_vision::TrainOptions::default()).unwrap();
        assert_eq!(trainer.optimizer().kind, folo_nn::optim::OptimKind::AdamW);
    }
    let v1_set_musgd = to_cfg("folo train --data d --model folo-n --optimizer adamw --set optimizer=musgd");
    assert!(v1_set_musgd.decoupled_wd && v1_set_musgd.cautious_wd);

    let dir = TestDir::new("cli-v2-wd-eff");
    let mut rec = TrainConfig::for_arch("folo2-n");
    (rec.weight_decay, rec.wd_eff) = (0.0005, Some(0.006));
    wr(dir.join("config.json"), json!({ "train": rec }).to_string());
    let api: folo_api::TrainConfig = serde_json::from_value(json!({ "dataset_id": "ds_1" })).unwrap();
    let cmd = folo_server::cli::with_arch(
        folo_server::cli::train_command(&api, "d", folo_api::DatasetFormat::Auto, None),
        Some("folo2-n"),
    );
    let cmd = folo_server::cli::with_recorded_v2_recipe(cmd, &api, Some("folo2-n"), &dir);
    let argv: Vec<&str> = cmd.argv.iter().map(String::as_str).collect();
    let replayed = to_cfg_args(parse_train(&argv));
    assert_eq!(replayed.wd_eff, Some(0.006), "{}", cmd.cli);
    assert!((replayed.effective_wd(replayed.accumulate()) - 0.006).abs() < 1e-12, "{}", cmd.cli);
}

#[test]
fn check_run_name_blocks_traversal_and_blank_names() {
    for ok in ["shapes-n", " shapes-n", "my run 'two'", "--amp", "v1.0"] {
        assert_eq!(super::check_run_name(ok).unwrap(), ok, "{ok:?}");
    }
    #[cfg(unix)]
    {
        for ok in ["baseline:aug2", "baseline "] {
            assert_eq!(super::check_run_name(ok).unwrap(), ok);
        }
        let mut api: folo_api::TrainConfig = serde_json::from_value(json!({ "dataset_id": "ds_1" })).unwrap();
        api.name = "baseline:aug2".into();
        let cmd = folo_server::cli::train_command(&api, "/tmp/data", folo_api::DatasetFormat::Auto, None);
        let argv: Vec<&str> = cmd.argv.iter().map(String::as_str).collect();
        assert_eq!(
            super::check_run_name(parse_train(&argv).name.as_deref().unwrap()).unwrap(),
            "baseline:aug2"
        );
    }
    for bad in ["", "   ", ".", "..", "../escape", "sub/run", "a\nb", "a\0b"] {
        let err = super::check_run_name(bad).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{bad:?}");
    }
    #[cfg(windows)]
    for bad in [r"sub\run", "a:stream", "baseline:aug2", "baseline ", "bad<name>", "trailing.", "NUL"] {
        let err = super::check_run_name(bad).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{bad:?}");
    }
}

#[test]
fn lr_schedule_flag_and_train_recipe_set_keys() {
    use folo_vision::train::{LrScheduleKind, WsdTailKind};

    for (flag, want) in [
        ("linear", LrScheduleKind::Linear),
        ("cosine", LrScheduleKind::Cosine),
        ("wsd", LrScheduleKind::Wsd),
        ("one_cycle", LrScheduleKind::OneCycle),
        ("one-cycle", LrScheduleKind::OneCycle),
        ("cosine_restarts", LrScheduleKind::CosineRestarts),
        ("cosine-restarts", LrScheduleKind::CosineRestarts),
    ] {
        assert_eq!(
            to_cfg(&format!("folo train --data d --lr-schedule {flag}")).effective_lr_schedule(),
            want,
            "{flag}"
        );
    }
    assert!(
        Cli::try_parse_from(["folo", "train", "--data", "d", "--cos-lr", "--lr-schedule", "wsd"]).is_err()
    );
    let compact = to_cfg(
        "folo train --data d --model folo-n --set compact_box=true --set cls_channels=80 \
         --set augment.copy_paste=0.25 --set augment.copy_paste_min_weight=0.7",
    );
    assert_eq!(compact.compact_box, Some(true));
    assert_eq!(compact.cls_channels, Some(80));
    assert!((compact.augment.copy_paste - 0.25).abs() < 1e-6);
    assert!((compact.augment.copy_paste_min_weight - 0.7).abs() < 1e-6);
    compact.validate().unwrap();
    let aug_obj = to_cfg("folo train --data d --set augment={\"copy_paste_min_weight\":0.85}");
    assert!((aug_obj.augment.copy_paste_min_weight - 0.85).abs() < 1e-6);
    aug_obj.validate().unwrap();
    let bad_cp_w = to_cfg("folo train --data d --set augment.copy_paste_min_weight=1.5");
    assert!(bad_cp_w.validate().is_err());
    let reset = to_cfg("folo train --data d --cos-lr --set lr_schedule=linear");
    assert_eq!((reset.cos_lr, reset.effective_lr_schedule()), (false, LrScheduleKind::Linear));

    let c = to_cfg(
        "folo train --data d --model folo2-n \
             --set lr_schedule=wsd --set wsd_decay_fraction=0.25 --set wsd_tail=sqrt \
             --set restarts_cycles=3 --set v2_plus=true --set v2_iou_head=true \
             --set v2_spd_stem=false --set v2_fullpad=false --set iou_loss_gain=1.25 \
             --set transfer_load_ema=true --set transfer_match_classes=true --set transfer_bias_lr_cap=0.01 \
             --set ema_bn_recalibrate_batches=32",
    );
    assert_eq!((c.lr_schedule, c.wsd_tail, c.restarts_cycles), (LrScheduleKind::Wsd, WsdTailKind::Sqrt, 3));
    assert!((c.wsd_decay_fraction - 0.25).abs() < 1e-6 && (c.iou_loss_gain - 1.25).abs() < 1e-6);
    assert_eq!(
        (c.v2_plus, c.v2_iou_head, c.v2_spd_stem, c.v2_fullpad),
        (Some(true), Some(true), Some(false), Some(false))
    );
    assert_eq!(
        (c.transfer_load_ema, c.transfer_match_classes, c.transfer_bias_lr_cap, c.ema_bn_recalibrate_batches),
        (true, true, Some(0.01), 32)
    );
    c.validate().unwrap();

    let stored_wsd = TrainConfig { lr_schedule: LrScheduleKind::Wsd, ..TrainConfig::default() };
    let chk = |s: &str| {
        check_resume_flags(
            &parse_train_cmd(&format!("folo train --resume r/weights/last.folo --lr-schedule {s}")),
            &stored_wsd,
        )
    };
    assert!(chk("wsd").is_ok());
    assert_eq!(chk("cosine").unwrap_err().code, "invalid_config");
}

#[test]
fn discard_if_empty_preserves_step_and_last_snapshots_only() {
    let root = TestDir::new("discard-if-empty");
    for (name, rel, data, kept) in [
        ("empty-run", "metrics.jsonl", STEP.as_bytes(), false),
        ("step-run", "weights/step.folo", b"snapshot", true),
        ("last-run", "weights/last.folo", b"checkpoint", true),
    ] {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join("weights")).unwrap();
        wr(dir.join(rel), data);
        super::discard_if_empty(&dir, Out { json: true });
        assert_eq!(dir.join(rel).is_file(), kept, "{name}");
        assert_eq!(dir.exists(), kept, "{name}");
    }
}

#[test]
fn max_hours_limits_a_local_run_and_a_resume() {
    let of = |cmd: &str| {
        let args = parse_train_cmd(cmd);
        config_of(&args, "n".into(), "d".into(), "folo-n".into(), folo_vision::model::HeadMode::O2m)
    };
    assert_eq!(of("folo train --data d").unwrap().max_time_secs, None);
    assert_eq!(of("folo train --data d --max-hours 1.5").unwrap().max_time_secs, Some(5400.0));
    for bad in ["0", "-1", "NaN", "inf", "9000"] {
        let e = of(&format!("folo train --data d --max-hours={bad}")).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "invalid_config"), "{bad}");
    }
    let resumed = parse_train_cmd("folo train --resume r/weights/last.folo --max-hours 2");
    check_resume_flags(&resumed, &TrainConfig { max_time_secs: Some(60.0), ..TrainConfig::default() })
        .unwrap();
    assert_eq!(super::config::max_time_secs(&resumed).unwrap(), Some(7200.0));
    assert_eq!(apply(TrainConfig::default(), &["max_time_secs=30"]).unwrap().max_time_secs, Some(30.0));
}

#[test]
fn dataset_views_reach_the_config_and_stay_fixed_on_resume() {
    let of = |cmd: &str| {
        let args = parse_train_cmd(cmd);
        config_of(&args, "n".into(), "d".into(), "folo-n".into(), folo_vision::model::HeadMode::O2m).unwrap()
    };
    let plain = of("folo train --data d");
    assert_eq!((plain.classes, plain.single_cls, plain.fraction), (None, false, 1.0));
    let cfg = of("folo train --data d --classes person,2 --classes car --single-cls --fraction 0.1");
    let classes = ["person", "2", "car"].map(String::from).to_vec();
    assert_eq!((cfg.classes.clone(), cfg.single_cls, cfg.fraction), (Some(classes), true, 0.1));
    let set = apply(TrainConfig::default(), &["classes=[\"a\"]", "single_cls=true", "fraction=0.5"]).unwrap();
    assert_eq!((set.classes, set.single_cls, set.fraction), (Some(vec!["a".into()]), true, 0.5));

    let resume = |flags: &str| {
        check_resume_flags(
            &parse_train_cmd(&format!("folo train --resume r/weights/last.folo {flags}")),
            &cfg,
        )
    };
    resume("--classes person,2,car --single-cls --fraction 0.1").unwrap();
    for flags in ["--classes person", "--fraction 0.2"] {
        assert_eq!(resume(flags).unwrap_err().code, "invalid_config", "{flags}");
    }
}

#[test]
fn rect_and_class_weights_reach_the_config_and_stay_fixed_on_resume() {
    let of = |cmd: &str| {
        let args = parse_train_cmd(cmd);
        config_of(&args, "n".into(), "d".into(), "folo-n".into(), folo_vision::model::HeadMode::O2m).unwrap()
    };
    let settings = |c: &TrainConfig| (c.rect_train, c.cls_weights.clone(), c.auto_cls_weights);
    assert_eq!(settings(&of("folo train --data d")), (false, None, 0.0));
    let cfg = of("folo train --data d --rect --cls-weights 1,0.1,2");
    assert_eq!(settings(&cfg), (true, Some(vec![1.0, 0.1, 2.0]), 0.0));
    assert_eq!(of("folo train --data d --auto-cls-weights").auto_cls_weights, 1.0);
    assert_eq!(of("folo train --data d --auto-cls-weights=0.5").auto_cls_weights, 0.5);
    let set = ["rect_train=true", "cls_weights=[1,2]", "auto_cls_weights=0.25"];
    assert_eq!(settings(&apply(TrainConfig::default(), &set).unwrap()), (true, Some(vec![1.0, 2.0]), 0.25));

    let resume = |flags: &str| {
        check_resume_flags(
            &parse_train_cmd(&format!("folo train --resume r/weights/last.folo {flags}")),
            &cfg,
        )
    };
    resume("--rect --cls-weights 1,0.1,2").unwrap();
    for flags in ["--cls-weights 1,0.1,3", "--auto-cls-weights"] {
        assert_eq!(resume(flags).unwrap_err().code, "invalid_config", "{flags}");
    }
    let auto = TrainConfig { auto_cls_weights: 0.5, ..TrainConfig::default() };
    let resume = |power: &str| {
        let cmd = format!("folo train --resume r/weights/last.folo --auto-cls-weights={power}");
        check_resume_flags(&parse_train_cmd(&cmd), &auto)
    };
    assert!(resume("0.5").is_ok() && resume("0.50000001").is_err());
}
