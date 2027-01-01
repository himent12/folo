//! What a command says when its output cannot be written to the end. The message has to name the file, and the folder
//! stays as it was.

use std::path::Path;

use folo_core::rng::Rng;
use folo_nn::io::{FileMetadata, save_weights_any};
use folo_vision::segment::{FoloSegmentModel, NUM_PROTOS};

use crate::common::{Cli, save_tiny_model, save_tiny_v2_model, tiny_model, vs, write_synth_yolo};

fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<_> =
        std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

/// `spec` writes `out`. Once the space ends in the middle of the file, and once in its last bytes, which a buffer may hold
/// until the end.
#[track_caller]
fn names_the_output(t: &Cli, spec: &str, out: &str, named: &str) {
    let out = t.join(out);
    let before = std::fs::read(&out).ok();
    t.ok(spec);
    let size = std::fs::metadata(&out).unwrap().len();
    assert!(size > 1 << 20, "{spec}: {size} bytes fit into the buffer");
    match &before {
        Some(old) => std::fs::write(&out, old).unwrap(),
        None => std::fs::remove_file(&out).unwrap(),
    }
    let folder = names(out.parent().unwrap());
    for limit in [1 << 16, size - 512] {
        let (code, lines, stderr) = t.run_with_file_limit(limit, spec);
        let error = &lines.last().expect("a JSON record")["error"];
        assert_eq!((code, error["code"].as_str()), (1, Some("io_error")), "{spec}: {stderr}");
        assert!(vs(&error["message"]).contains(&format!("{named}: File too large")), "{spec}: {error}");
        assert_eq!(names(out.parent().unwrap()), folder, "{spec}");
        assert!(std::fs::read(&out).ok() == before, "{spec} changed the old file");
    }
}

#[test]
fn a_soup_names_its_output() {
    let t = Cli::new("cli-full-disk-soup");
    save_tiny_model(&t.join("m1.folo"), &["cat", "dog"], Some(64), 1);
    save_tiny_model(&t.join("m2.folo"), &["cat", "dog"], Some(64), 2);
    std::fs::write(t.join("soup.folo"), "old").unwrap();
    names_the_output(&t, "weights soup @m1.folo @m2.folo -o @soup.folo", "soup.folo", "soup.folo");
}

#[test]
fn an_export_names_its_output() {
    let t = Cli::new("cli-full-disk-export");
    save_tiny_model(&t.join("v1.folo"), &["cat", "dog"], Some(64), 1);
    save_tiny_v2_model(&t.join("v2.folo"), &["cat", "dog"], 64, 1);
    let model = FoloSegmentModel::from_detector(
        tiny_model(&["cat"], Some(64), 1).into(),
        NUM_PROTOS,
        &mut Rng::seed(1),
    );
    let model = model.unwrap();
    let meta = FileMetadata::Custom(model.metadata().unwrap());
    save_weights_any(t.join("segment.folo"), &meta, &model).unwrap();

    for args in [
        "@v1.folo --format weights",
        "@v1.folo --format folo-f16",
        "@v1.folo --format onnx",
        "@v2.folo --format folo",
        "@segment.folo --format folo-f16",
    ] {
        names_the_output(&t, &format!("export --model {args} --output @out.file"), "out.file", "out.file");
    }
}

#[test]
fn an_export_to_a_free_name_does_not_blame_the_older_file() {
    let t = Cli::new("cli-full-disk-free-name");
    save_tiny_model(&t.join("m.folo"), &["cat", "dog"], Some(64), 1);
    let spec = "export --model @m.folo --format folo-f16";
    t.ok(spec);
    let older = std::fs::read(t.join("m-f16.folo")).unwrap();
    let named = format!("cannot create a new file in {}", folo_api::json::path(&*t));
    names_the_output(&t, spec, "m-f16-2.folo", &named);
    assert!(std::fs::read(t.join("m-f16.folo")).unwrap() == older);
}

#[test]
fn quantize_and_tables_name_their_output() {
    let t = Cli::new("cli-full-disk-rest");
    save_tiny_model(&t.join("m.folo"), &["circle", "square"], Some(64), 1);
    write_synth_yolo(&t.join("data"), 4, 64, &["circle", "square"], 3, 0.5);
    names_the_output(
        &t,
        "quantize --model @m.folo --data @data --images 2 --imgsz 64 --output @int8.folo",
        "int8.folo",
        "int8.folo",
    );
    std::fs::write(t.join("tables.folo"), "old").unwrap();
    names_the_output(
        &t,
        "weights tables @m.folo -o @tables.folo --clear-rank-table --overwrite",
        "tables.folo",
        "tables.folo",
    );
}
