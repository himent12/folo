//! A checkpoint whose tensors changed after it was written. A command that writes its weights to a new file refuses it,
//! because nobody would see the damage in there, and so does a training run that starts from it.

use std::path::Path;

use folo_data::synthetic::polygons::write_seg_yolo;
use folo_data::{ImageFormat, synthetic::SyntheticConfig};
use folo_nn::io::{DATA_CRC_KEY, EMA_CRC_KEY, ModelFile};

use crate::common::{Cli, assert_no_temp_files, insert_meta_keys, tiny_model, write_synth_yolo};
use crate::soup::save_with_ema;

const BOTH: [&str; 2] = [DATA_CRC_KEY, EMA_CRC_KEY];
/// The same tensor twice.
const AVERAGED: &str = "ema.backbone.stem.conv.weight";
const TRAINED: &str = "backbone.stem.conv.weight";

/// Commands that read only the averaged weights of `@m.folo`.
const READ_AVERAGED: [&str; 6] = [
    "export --model @m.folo --format folo-f16 --output @out.file",
    "export --model @m.folo --format weights --output @out.file",
    "export --model @m.folo --format onnx --output @out.file",
    "quantize --model @m.folo --data @data --images 2 --imgsz 64 --output @out.file",
    "weights condense @m.folo -o @out.file --fuse-bn",
    "weights soup @other.folo @m.folo -o @out.file",
];
/// Commands that read more of it.
const READ_MORE: [&str; 2] = [
    "weights soup @other.folo @m.folo -o @out.file --no-ema",
    "weights tables @m.folo -o @out.file --clear-rank-table",
];

/// Writes a checkpoint with averaged weights and only the checksums `keys`. Then one bit of the tensor `damaged` flips.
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

fn folder(tag: &str) -> Cli {
    let t = Cli::new(tag);
    checkpoint(&t.join("other.folo"), &BOTH, None);
    t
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
fn a_whole_checkpoint_is_accepted_everywhere() {
    let t = folder("cli-damaged-whole");
    write_synth_yolo(&t.join("data"), 4, 64, &["circle", "square"], 3, 0.5);
    checkpoint(&t.join("m.folo"), &BOTH, None);
    works(&t, &READ_AVERAGED);
    works(&t, &READ_MORE);

    // An edit of the tables copies the checksums, and they still match.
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
}

#[test]
fn damage_in_the_averaged_weights_is_refused_everywhere() {
    let t = folder("cli-damaged-averaged");
    checkpoint(&t.join("m.folo"), &BOTH, Some(AVERAGED));
    refused(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);
    // The soups that need a dataset find it before they look for the dataset.
    refused(
        &t,
        &[
            "weights soup @other.folo @m.folo -o @out.file --greedy-data @no-such-folder",
            "weights soup @other.folo @m.folo -o @out.file --recalibrate-data @no-such-folder",
        ],
    );
}

#[test]
fn damage_in_the_trained_weights_is_refused_where_they_are_read() {
    let t = folder("cli-damaged-trained");
    write_synth_yolo(&t.join("data"), 4, 64, &["circle", "square"], 3, 0.5);
    checkpoint(&t.join("m.folo"), &BOTH, Some(TRAINED));
    works(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);
}

#[test]
fn a_checkpoint_with_one_checksum_or_none() {
    let t = folder("cli-damaged-old");
    // Nothing says that the averaged weights are whole.
    checkpoint(&t.join("m.folo"), &[DATA_CRC_KEY], Some(TRAINED));
    refused(&t, &READ_AVERAGED);
    refused(&t, &READ_MORE);
    // A file of an older FOLO. Nobody can know.
    checkpoint(&t.join("m.folo"), &[], Some(AVERAGED));
    works(&t, &["export --model @m.folo --output @out.file"]);
    works(&t, &READ_MORE);
}

/// A run starts from the trained weights. If only those are damaged, the message says how to start from the averaged ones.
#[test]
fn training_does_not_start_from_damaged_weights_and_its_advice_works() {
    let t = folder("cli-damaged-start").cpu();
    checkpoint(&t.join("m.folo"), &BOTH, Some(TRAINED));
    let says = |way: &str| format!("here. Its averaged weights are whole: {way}");

    write_synth_yolo(&t.join("boxes"), 4, 64, &["circle", "square"], 3, 0.5);
    let boxes = "train --data @boxes --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 0";
    let advice = says("--set transfer_load_ema=true starts from those.");
    t.err_msg(1, "invalid_weights", &advice, &format!("{boxes} --weights @m.folo"));
    t.lines(&format!("{boxes} --weights @m.folo --set transfer_load_ema=true"));

    // Another task has no such setting.
    let classes = vec!["circle".into(), "square".into()];
    let cfg = SyntheticConfig { images: 3, imgsz: 64, classes, val_fraction: 0.0, ..Default::default() };
    write_seg_yolo(&cfg, &t.join("shapes"), ImageFormat::Png).unwrap();
    let shapes = "train --task segment --data @shapes --project @runs --imgsz 64 --batch 4 --epochs 1";
    let advice = says("folo export --format weights writes them to a new file that training can start from.");
    t.err_msg(1, "invalid_weights", &advice, &format!("{shapes} --weights @m.folo"));
    t.ok("export --model @m.folo --format weights --output @averaged.folo");
    t.lines(&format!("{shapes} --weights @averaged.folo"));

    checkpoint(&t.join("m.folo"), &BOTH, Some(AVERAGED));
    for run in [boxes, shapes] {
        let e = t.err(1, "invalid_weights", &format!("{run} --weights @m.folo"));
        let message = e["message"].as_str().unwrap();
        assert!(
            message.contains("does not match its checksum") && !message.contains("averaged"),
            "{message}"
        );
    }
}
