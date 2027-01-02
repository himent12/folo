//! `folo weights condense`: human + `--json` output, error codes, input-overwrite protection, and `folo describe`.

use std::path::Path;

use folo_core::rng::Rng;
use folo_nn::Module;
use folo_nn::io::{FloatDType, Metadata, ModelFile, Purpose, save_weights};
use folo_vision::LoadedEdgeTable;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, HeadMode};
use serde_json::json;

use crate::base_rank_table;
use crate::common::{
    Cli, assert_contains_all, assert_match, assert_no_temp_files, described_arg, save_tiny_model, vu,
};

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
        meta.extra.insert(Metadata::RANK_TABLE.into(), base_rank_table().to_compact_json_string().unwrap());
        meta.extra.insert(Metadata::EDGE_TABLE.into(), LoadedEdgeTable::builtin().to_json_string().unwrap());
    }
    save_weights(path, &meta, &m).unwrap();
}

#[test]
fn condense_json_human_overwrite_and_describe() {
    let t = Cli::new("cli-weights-condense");
    save_inflated_v2(&t.join("inflated.folo"), true);

    let c = t.sub("weights condense @inflated.folo -o");

    // 1. JSON mode with structural pruning + fuse + f16 + stale table stripping.
    let done =
        c.ok("@slim.folo --sparse-layers 1 --sparse-k 16 --fdr-loops 1 --drop-o2o --fuse-bn --dtype f16");
    assert_match(
        &done,
        json!({
            "event": "done", "arch": "folo2-n", "fused": true, "dtype": "f16",
            "stripped_tables": ["folo.rank_table", "folo.edge_table"],
            "operations": ["sparse_k:32->16", "sparse_layers:2->1", "fdr_loops:2->1", "drop_o2o", "fuse_bn", "dtype:f32->f16"],
        }),
    );
    assert!(
        vu(&done["after_params"]) < vu(&done["before_params"])
            && vu(&done["after_bytes"]) < vu(&done["before_bytes"])
    );

    let slim_file = ModelFile::open(t.join("slim.folo")).unwrap();
    let m = slim_file.metadata();
    assert_eq!(
        (
            m.fused,
            m.dtype,
            m.config.sparse_refine_k,
            m.config.sparse_refine_layers,
            m.config.fdr_loops,
            m.config.head.as_str()
        ),
        (true, FloatDType::F16, Some(16), Some(1), Some(1), "o2m")
    );
    assert!(m.rank_table_json().is_none() && m.edge_table_json().is_none());
    assert_eq!(
        Detector::from_file(&slim_file, Purpose::Inference).unwrap().0.num_parameters() as u64,
        vu(&done["after_params"])
    );

    // 2. Existing output refused without --overwrite, allowed with --overwrite.
    c.exists("@slim.folo --sparse-k 0");
    let replaced = c.ok("@slim.folo --sparse-k 0 --fdr-loops 0 --overwrite");
    assert!(vu(&replaced["after_params"]) < vu(&done["before_params"]));
    assert_match(&replaced, json!({"fused": false, "dtype": "f32"}));

    // 3. Human output (no --json flag) prints readable summary on stdout.
    assert_contains_all(
        &c.text("@human.folo --drop-o2o --fuse-bn"),
        &["Condensed folo2-n", "params", "fused", "f32", "drop_o2o", "fuse_bn", "stripped tables:"],
    );

    // 4. `folo describe weights condense --json` exposes group, enum, and bounds.
    let desc = t.ok("describe weights condense");
    assert_match(
        &desc,
        json!({
            "path": "folo weights condense",
            "groups": [{
                "name": "ops", "required": true, "exclusive": false,
                "args": ["--sparse-k", "--sparse-layers", "--fdr-loops", "--drop-o2o", "--fuse-bn", "--dtype"],
            }],
        }),
    );
    let sk = described_arg(&desc, "sparse_k");
    assert_eq!(sk["bounds"], json!({"minimum": 16, "maximum": 512, "allowed_values": [0]}));
    assert_eq!(
        sk["when_present"],
        json!({"--sparse-layers>=1": {"bounds": {"minimum": 16, "maximum": 512}}})
    );
    let sl = described_arg(&desc, "sparse_layers");
    assert_eq!(sl["bounds"], json!({"minimum": 0, "maximum": 4}));
    assert_eq!(sl["when_present"], json!({"--sparse-k=0": {"bounds": {"minimum": 0, "maximum": 0}}}));
    assert_eq!(described_arg(&desc, "fdr_loops")["bounds"], json!({"minimum": 0, "maximum": 8}));
    assert_eq!(described_arg(&desc, "dtype")["type"], "enum");

    assert_no_temp_files(&t);
}

#[test]
fn condense_protects_inputs_and_reports_stable_error_codes() {
    let t = Cli::new("cli-weights-condense-errors").prefix("weights condense");
    save_inflated_v2(&t.join("v2.folo"), false);
    save_tiny_model(&t.join("v1.folo"), &["a", "b"], Some(64), 3);
    let original_v2 = std::fs::read(t.join("v2.folo")).unwrap();
    std::fs::create_dir(t.join("outdir")).unwrap();

    t.usages(&[
        "@v2.folo -o @out.folo",
        "@v2.folo -o @v2.folo --drop-o2o --overwrite",
        "@v2.folo -o @missing-dir/../v2.folo --drop-o2o --overwrite",
        "@v2.folo -o @outdir --drop-o2o",
    ]);
    assert_eq!(std::fs::read(t.join("v2.folo")).unwrap(), original_v2);
    t.err(3, "model_not_found", "@nope.folo -o @out.folo --drop-o2o");
    t.bads(&[
        "@v2.folo -o @out.folo --sparse-layers 3",
        "@v2.folo -o @out.folo --fdr-loops 5",
        "@v2.folo -o @out.folo --sparse-k 5",
        "@v2.folo -o @out.folo --sparse-k 0 --sparse-layers 1",
        "@v1.folo -o @out.folo --sparse-k 0",
        "@v1.folo -o @out.folo --fdr-loops 0",
        "@v1.folo -o @never-created-v1/sub/out.folo --sparse-k 0",
    ]);
    assert!(!t.join("never-created-v1").exists());

    // Fused input rejects --fuse-bn -> invalid_config (exit 2), without creating missing parent dirs.
    t.ok("@v2.folo -o @fused.folo --fuse-bn");
    t.bad("@fused.folo -o @never-created-fused/sub/out.folo --fuse-bn");
    assert!(!t.join("never-created-fused").exists());

    // Non-finite weights -> invalid_weights (exit 1); F16 overflow -> invalid_config (exit 2);
    // neither clobbers an existing output even with --overwrite.
    let existing = t.join("keep-existing.folo");
    std::fs::write(&existing, b"keep-existing").unwrap();
    let cfg = FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o);
    let save_biased = |name: &str, seed: u64, val: f32| {
        let mut m = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(seed)).unwrap();
        m.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
        m.set_imgsz(64);
        folo_nn::init::constant_(m.head.levels[0].box_branch.out.bias.as_ref().unwrap(), val).unwrap();
        m.save(t.join(name)).unwrap();
    };
    save_biased("nan.folo", 71, f32::NAN);
    t.err(1, "invalid_weights", "@nan.folo -o @keep-existing.folo --drop-o2o --overwrite");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing");

    save_biased("big.folo", 72, 100_000.0);
    t.bad("@big.folo -o @keep-existing.folo --dtype f16 --overwrite");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing");

    assert_no_temp_files(&t);
}
