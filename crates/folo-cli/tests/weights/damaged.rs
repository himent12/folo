//! A checkpoint whose tensors changed after it was written. A command that writes its weights to a new file refuses it,
//! because nobody would see the damage in there, and so does a training run that starts from it.

use std::path::Path;

use folo_data::synthetic::polygons::write_seg_yolo;
use folo_data::{ImageFormat, synthetic::SyntheticConfig};
use folo_nn::io::{DATA_CRC_KEY, EMA_CRC_KEY, ModelFile};

use crate::common::{Cli, assert_no_temp_files, insert_meta_keys, tiny_model, write_synth_yolo};
use crate::soup::save_with_ema;

const BOTH: [&str; 2] = [DATA_CRC_KEY, EMA_CRC_KEY];
const AVERAGED: &str = "ema.backbone.stem.conv.weight";
const TRAINED: &str = "backbone.stem.conv.weight";

const READ_AVERAGED: [&str; 6] = [
    "export --model @m.folo --format folo-f16 --output @out.file",
    "export --model @m.folo --format weights --output @out.file",
    "export --model @m.folo --format onnx --output @out.file",
    "quantize --model @m.folo --data @data --images 2 --imgsz 64 --output @out.file",
    "weights condense @m.folo -o @out.file --fuse-bn",
    "weights soup @other.folo @m.folo -o @out.file",
];
const READ_MORE: [&str; 2] = [
    "weights soup @other.folo @m.folo -o @out.file --no-ema",
    "weights tables @m.folo -o @out.file --clear-rank-table",
];

fn checkpoint(path: &Path, keys: &[&str], damaged: Option<&str>) {
    let model = |seed| tiny_model(&["circle", "square"], Some(64), seed);
    save_with_ema(path, &model(1), &model(2), model(2));
    let (train, at) = {
        let file = ModelFile::open(path).unwrap();
        let mut train = file.checkpoint().unwrap().train.clone();
        assert!(BOTH.iter().all(|&key| train[key].is_u64()));
        train.as_object_mut().unwrap().retain(|key, _| !BOTH.contains(&&**key) || keys.contains(&&**key));
        (train.to_string(), damaged.map(|name| file.info(name).unwrap().offsets.0))
    };
    insert_meta_keys(path, &[("folo.train", train.as_str())]);
    if let Some(at) = at {
        let mut bytes = std::fs::read(path).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[data + at] ^= 1;
        std::fs::write(path, bytes).unwrap();
    }
}

#[track_caller]
fn works(t: &Cli, specs: &[&str]) {
    for spec in specs {
        t.ok(spec);
        std::fs::remove_file(t.join("out.file")).unwrap();
    }
}

#[track_caller]
fn refused(t: &Cli, specs: &[&str]) {
    for spec in specs {
        t.err_msg(1, "invalid_weights", "/m.folo does not match its checksum: it is damaged", spec);
        assert!(!t.join("out.file").exists(), "{spec}");
        assert_no_temp_files(t);
    }
}

#[test]
fn damaged_checkpoint_checksums_across_commands() {
    let t = Cli::new("cli-damaged-cmds");
    write_synth_yolo(&t.join("data"), 4, 64, &["circle", "square"], 3, 0.5);
    checkpoint(&t.join("other.folo"), &BOTH, None);

    // 1. Whole checkpoint accepted everywhere; `weights tables` preserves both checksums.
    checkpoint(&t.join("m.folo"), &BOTH, None);
    works(&t, &READ_AVERAGED);
    works(&t, &READ_MORE);
    t.ok("weights tables @m.folo -o @edited.folo --clear-rank-table");
    let edited = ModelFile::open(t.join("edited.folo")).unwrap();
    assert!(BOTH.iter().all(|key| edited.checkpoint().unwrap().train[key].is_u64()));
    works(
        &t,
        &[
            "export --model @edited.folo --output @out.file",
            "weights tables @edited.folo -o @out.file --clear-rank-table",
        ],
    );

    // 2. Damage in averaged weights refused everywhere (and before dataset lookup in soups).
    checkpoint(&t.join("m.folo"), &BOTH, Some(AVERAGED));
    refused(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);
    refused(
        &t,
        &[
            "weights soup @other.folo @m.folo -o @out.file --greedy-data @no-such-folder",
            "weights soup @other.folo @m.folo -o @out.file --recalibrate-data @no-such-folder",
        ],
    );

    // 3. Damage in trained weights only: averaged-only readers pass, trained-weight readers refuse.
    checkpoint(&t.join("m.folo"), &BOTH, Some(TRAINED));
    works(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);

    // 4. Single checksum (no EMA CRC) refuses everything; legacy checkpoint with no checksums passes.
    checkpoint(&t.join("m.folo"), &[DATA_CRC_KEY], Some(TRAINED));
    refused(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);
    checkpoint(&t.join("m.folo"), &[], Some(AVERAGED));
    works(&t, &["export --model @m.folo --output @out.file"]);
    works(&t, &READ_MORE);
}

#[test]
fn training_does_not_start_from_damaged_weights_and_its_advice_works() {
    let t = Cli::new("cli-damaged-start").cpu();
    checkpoint(&t.join("m.folo"), &BOTH, Some(TRAINED));
    let says = |way: &str| format!("here. Its averaged weights are whole: {way}");

    write_synth_yolo(&t.join("boxes"), 4, 64, &["circle", "square"], 3, 0.5);
    let boxes = "train --data @boxes --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 0";
    t.err_msg(
        1,
        "invalid_weights",
        &says("--set transfer_load_ema=true starts from those."),
        &format!("{boxes} --weights @m.folo"),
    );
    t.lines(&format!("{boxes} --weights @m.folo --set transfer_load_ema=true"));

    let cfg = SyntheticConfig {
        images: 3,
        imgsz: 64,
        classes: vec!["circle".into(), "square".into()],
        val_fraction: 0.0,
        ..Default::default()
    };
    write_seg_yolo(&cfg, &t.join("shapes"), ImageFormat::Png).unwrap();
    let shapes = "train --task segment --data @shapes --project @runs --imgsz 64 --batch 4 --epochs 1";
    t.err_msg(
        1,
        "invalid_weights",
        &says("folo export --format weights writes them to a new file that training can start from."),
        &format!("{shapes} --weights @m.folo"),
    );
    t.ok("export --model @m.folo --format weights --output @averaged.folo");
    t.lines(&format!("{shapes} --weights @averaged.folo"));

    checkpoint(&t.join("m.folo"), &BOTH, Some(AVERAGED));
    for run in [boxes, shapes] {
        let e = t.err(1, "invalid_weights", &format!("{run} --weights @m.folo"));
        let msg = e["message"].as_str().unwrap();
        assert!(msg.contains("does not match its checksum") && !msg.contains("averaged"), "{msg}");
    }
}
