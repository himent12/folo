//! `folo weights condense`: human + `--json` output, error codes, input-overwrite protection, and `folo describe`.

use std::path::Path;

use folo_core::rng::Rng;
use folo_nn::Module;
use folo_nn::io::{FloatDType, Metadata, ModelFile, Purpose, save_weights};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, HeadMode};
use folo_vision::{LoadedEdgeTable, LoadedRankTable, RankTable};
use serde_json::json;

use crate::common::{Cli, assert_contains_all, assert_no_temp_files, folo_cmd, save_tiny_model, varr, vu};

fn save_inflated_v2(path: &Path, with_tables: bool) {
    let cfg = FoloV2Config::new("n", 2)
        .unwrap()
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(2)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(13)).unwrap();
    m.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();
    let mut meta = m.metadata().unwrap();
    if with_tables {
        let rank = LoadedRankTable::Base(Box::new(RankTable {
            center: [0.0; 25],
            gain: [1.0; 25],
            bias: [0.0; 12],
            output: [0.0; 12],
            linear: [0.0; 25],
            shift: 0.8,
            input: [[0.0; 12]; 25],
        }));
        meta.extra.insert(Metadata::RANK_TABLE.into(), rank.to_compact_json_string().unwrap());
        meta.extra.insert(Metadata::EDGE_TABLE.into(), LoadedEdgeTable::builtin().to_json_string().unwrap());
    }
    save_weights(path, &meta, &m).unwrap();
}

#[test]
fn condense_json_human_overwrite_and_describe() {
    let t = Cli::new("cli-weights-condense");
    save_inflated_v2(&t.join("inflated.folo"), true);

    // 1. JSON mode with structural pruning + fuse + f16 + stale table stripping.
    let done = t.ok(
        "weights condense @inflated.folo -o @slim.folo --sparse-layers 1 --sparse-k 16 --fdr-loops 1 --drop-o2o --fuse-bn --dtype f16",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["arch"], "folo2-n");
    assert_eq!(done["fused"], true);
    assert_eq!(done["dtype"], "f16");
    assert!(vu(&done["after_params"]) < vu(&done["before_params"]));
    assert!(vu(&done["after_bytes"]) < vu(&done["before_bytes"]));
    assert_eq!(done["stripped_tables"], json!(["folo.rank_table", "folo.edge_table"]));
    assert_eq!(
        done["operations"],
        json!([
            "sparse_k:32->16",
            "sparse_layers:2->1",
            "fdr_loops:2->1",
            "drop_o2o",
            "fuse_bn",
            "dtype:f32->f16"
        ])
    );

    let slim_file = ModelFile::open(t.join("slim.folo")).unwrap();
    assert!(slim_file.metadata().fused);
    assert_eq!(slim_file.metadata().dtype, FloatDType::F16);
    assert_eq!(slim_file.metadata().config.sparse_refine_k, Some(16));
    assert_eq!(slim_file.metadata().config.sparse_refine_layers, Some(1));
    assert_eq!(slim_file.metadata().config.fdr_loops, Some(1));
    assert_eq!(slim_file.metadata().config.head, "o2m");
    assert!(slim_file.metadata().rank_table_json().is_none());
    assert!(slim_file.metadata().edge_table_json().is_none());
    let (det, _) = Detector::from_file(&slim_file, Purpose::Inference).unwrap();
    assert_eq!(det.num_parameters() as u64, vu(&done["after_params"]));

    // 2. Existing output refused without --overwrite, allowed with --overwrite.
    t.exists("weights condense @inflated.folo -o @slim.folo --sparse-k 0");
    let replaced =
        t.ok("weights condense @inflated.folo -o @slim.folo --sparse-k 0 --fdr-loops 0 --overwrite");
    assert!(vu(&replaced["after_params"]) < vu(&done["before_params"]));
    assert_eq!(replaced["fused"], false);
    assert_eq!(replaced["dtype"], "f32");

    // 3. Human output (no --json flag) prints readable summary on stdout.
    let human_out = folo_cmd()
        .args([
            "weights",
            "condense",
            t.join("inflated.folo").to_str().unwrap(),
            "-o",
            t.join("human.folo").to_str().unwrap(),
            "--drop-o2o",
            "--fuse-bn",
        ])
        .output()
        .unwrap();
    assert!(human_out.status.success(), "{}", String::from_utf8_lossy(&human_out.stderr));
    let stdout = String::from_utf8_lossy(&human_out.stdout);
    assert_contains_all(
        &stdout,
        &["Condensed folo2-n", "params", "fused", "f32", "drop_o2o", "fuse_bn", "stripped tables:"],
    );

    // 4. `folo describe weights condense --json` exposes group, enum, and bounds.
    let desc = t.ok("describe weights condense");
    assert_eq!(desc["path"], "folo weights condense");
    assert_eq!(
        desc["groups"],
        json!([{
            "name": "ops",
            "required": true,
            "exclusive": false,
            "args": ["--sparse-k", "--sparse-layers", "--fdr-loops", "--drop-o2o", "--fuse-bn", "--dtype"]
        }])
    );
    let find_arg = |name: &str| {
        varr(&desc["args"]).iter().find(|a| a["name"] == name).unwrap_or_else(|| panic!("missing {name}"))
    };
    assert_eq!(
        find_arg("sparse_k")["bounds"],
        json!({ "minimum": 16, "maximum": 512, "allowed_values": [0] })
    );
    assert_eq!(
        find_arg("sparse_k")["when_present"],
        json!({ "--sparse-layers>=1": { "bounds": { "minimum": 16, "maximum": 512 } } })
    );
    assert_eq!(find_arg("sparse_layers")["bounds"], json!({ "minimum": 0, "maximum": 4 }));
    assert_eq!(
        find_arg("sparse_layers")["when_present"],
        json!({ "--sparse-k=0": { "bounds": { "minimum": 0, "maximum": 0 } } })
    );
    assert_eq!(find_arg("fdr_loops")["bounds"], json!({ "minimum": 0, "maximum": 8 }));
    assert_eq!(find_arg("dtype")["type"], "enum");

    assert_no_temp_files(&t);
}

#[test]
fn condense_protects_inputs_and_reports_stable_error_codes() {
    let t = Cli::new("cli-weights-condense-errors");
    save_inflated_v2(&t.join("v2.folo"), false);
    save_tiny_model(&t.join("v1.folo"), &["a", "b"], Some(64), 3);
    let original_v2 = std::fs::read(t.join("v2.folo")).unwrap();

    // Missing ops (clap required group) -> usage (exit 2).
    t.usage("weights condense @v2.folo -o @out.folo");

    // Input overwrite protection (direct and via `missing/../v2.folo`, even with --overwrite).
    t.usage("weights condense @v2.folo -o @v2.folo --drop-o2o --overwrite");
    t.usage("weights condense @v2.folo -o @missing-dir/../v2.folo --drop-o2o --overwrite");
    assert_eq!(std::fs::read(t.join("v2.folo")).unwrap(), original_v2);

    // Output directory rejected -> usage (exit 2).
    std::fs::create_dir(t.join("outdir")).unwrap();
    t.usage("weights condense @v2.folo -o @outdir --drop-o2o");

    // Missing input -> model_not_found (exit 3).
    t.err(3, "model_not_found", "weights condense @nope.folo -o @out.folo --drop-o2o");

    // Invalid targets -> invalid_config (exit 2).
    t.bad("weights condense @v2.folo -o @out.folo --sparse-layers 3");
    t.bad("weights condense @v2.folo -o @out.folo --fdr-loops 5");
    t.bad("weights condense @v2.folo -o @out.folo --sparse-k 5");
    t.bad("weights condense @v2.folo -o @out.folo --sparse-k 0 --sparse-layers 1");
    t.bad("weights condense @v1.folo -o @out.folo --sparse-k 0");
    t.bad("weights condense @v1.folo -o @out.folo --fdr-loops 0");

    // Fused input rejects --fuse-bn -> invalid_config (exit 2), without creating missing parent dirs.
    t.ok("weights condense @v2.folo -o @fused.folo --fuse-bn");
    t.bad("weights condense @fused.folo -o @never-created-fused/sub/out.folo --fuse-bn");
    assert!(!t.join("never-created-fused").exists());
    t.bad("weights condense @v1.folo -o @never-created-v1/sub/out.folo --sparse-k 0");
    assert!(!t.join("never-created-v1").exists());

    // Non-finite weights -> invalid_weights (exit 1); F16 overflow -> invalid_config (exit 2);
    // neither clobbers an existing output even with --overwrite.
    let existing = t.join("keep-existing.folo");
    std::fs::write(&existing, b"keep-existing").unwrap();
    let cfg = FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o);
    let mut nan_m = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(71)).unwrap();
    nan_m.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
    nan_m.set_imgsz(64);
    folo_nn::init::constant_(nan_m.head.levels[0].box_branch.out.bias.as_ref().unwrap(), f32::NAN).unwrap();
    nan_m.save(t.join("nan.folo")).unwrap();
    t.err(1, "invalid_weights", "weights condense @nan.folo -o @keep-existing.folo --drop-o2o --overwrite");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing");

    let mut big_m = FoloV2Model::with_rng(cfg, &mut Rng::seed(72)).unwrap();
    big_m.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
    big_m.set_imgsz(64);
    folo_nn::init::constant_(big_m.head.levels[0].box_branch.out.bias.as_ref().unwrap(), 100_000.0).unwrap();
    big_m.save(t.join("big.folo")).unwrap();
    t.bad("weights condense @big.folo -o @keep-existing.folo --dtype f16 --overwrite");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing");

    assert_no_temp_files(&t);
}
