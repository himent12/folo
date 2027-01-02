//! `folo train --set start_record=true`: what is written, which files name it, and when a resumed run stops.

use sha2::{Digest, Sha256};

use super::*;

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn entry(path: &Path) -> Option<String> {
    common::read_folo_meta(path).remove("folo.start_record")
}

#[test]
fn start_record_propagation_resume_integrity_and_path_redaction() {
    let t = Cli::new("cli-start-record").cpu().env("FOLO_NO_CACHE", "0");
    let cache = s(&t.join("cache")).to_string();
    let t = t.env("FOLO_CACHE_DIR", cache);
    write_synth_yolo(&t.join("somebody/shapes"), 8, 64, &["circle", "square"], 3, 0.25);

    t.ok("train --data @somebody/shapes --project @somebody/runs --name demo --model n --imgsz 64 --batch 4 --workers 1 --set keep_last_epochs=2 --epochs 2 --set start_record=true");
    let run = t.join("somebody/runs/demo");
    let record = std::fs::read(run.join("start/record.json")).unwrap();
    let digest = sha256(&record);
    let text = String::from_utf8(record).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    assert!(
        !text.contains("somebody")
            && json["program"]["sha256"] == sha256(&std::fs::read(env!("CARGO_BIN_EXE_folo")).unwrap())
    );

    t.ok("export --model @somebody/runs/demo/weights/best.folo --output @f16.folo --format folo-f16");
    t.ok("quantize --model @somebody/runs/demo/weights/best.folo --data @somebody/shapes --output @int8.folo --images 2");
    for file in [
        t.join("f16.folo"),
        t.join("int8.folo"),
        run.join("weights/last.folo"),
        run.join("weights/best.folo"),
    ] {
        assert_eq!(entry(&file).as_ref(), Some(&digest), "{}", file.display());
    }
    assert_eq!(t.ok("describe @f16.folo")["start_record"], json!(digest));

    t.ok("weights soup @somebody/runs/demo/weights/epoch_001.folo @somebody/runs/demo/weights/epoch_002.folo --output @soup.folo");
    assert!(
        entry(&t.join("soup.folo")).is_none() && t.ok("describe @soup.folo").get("start_record").is_none()
    );

    // Resume rejects --cache disk and tampered training images, then resumes cleanly when restored.
    t.ok("train --data @somebody/shapes --project @runs --name rdemo --model n --imgsz 64 --batch 4 --workers 1 --epochs 3 --max-hours 0.0000001 --set start_record=true");
    for cmd in [
        "train --data @none --cache disk --model n --set start_record=true",
        "train --data @none --cache disk --resume @runs/rdemo/weights/last.folo",
    ] {
        t.err_msg(2, "invalid_config", "start_record does not work with --cache disk", cmd);
    }
    let rec_path = t.join("runs/rdemo/start/record.json");
    let first_rec = std::fs::read(&rec_path).unwrap();
    let r_digest = entry(&t.join("runs/rdemo/weights/last.folo"));
    let pic = first_file(&t.join("somebody/shapes/images/train"));
    let old = std::fs::read(&pic).unwrap();
    std::fs::write(&pic, [&old[..], b"x"].concat()).unwrap();
    let (code, lines, _) = t.run("train --resume @runs/rdemo/weights/last.folo");
    assert!(
        code == 1
            && vs(&lines.last().unwrap()["error"]["message"])
                .contains(pic.file_name().unwrap().to_str().unwrap())
    );
    std::fs::write(&pic, old).unwrap();
    assert_eq!(t.ok("train --resume @runs/rdemo/weights/last.folo --max-hours 1")["epochs_completed"], 3);
    assert!(
        std::fs::read(&rec_path).unwrap() == first_rec
            && entry(&t.join("runs/rdemo/weights/last.folo")) == r_digest
    );

    // Missing picture from outside the dataset is recorded by its filename only (no private folder leak).
    let (home, data) = (t.join("private-folder"), t.join("private-folder/shapes"));
    write_synth_yolo(&data, 6, 64, &["circle", "square"], 3, 0.34);
    let yaml = std::fs::read_to_string(data.join("data.yaml"))
        .unwrap()
        .replace("train: images/train", "path: shapes\ntrain: [beside.txt, top.txt]");
    common::write_files(&home, &[("data.yaml", yaml.as_bytes())]);
    let pics: String = std::fs::read_dir(data.join("images/train"))
        .unwrap()
        .map(|f| format!("images/train/{}\n", f.unwrap().file_name().to_str().unwrap()))
        .collect();
    std::fs::write(home.join("beside.txt"), "C:\\Users\\private-folder\\b0.jpg\nb1.jpg\n").unwrap();
    std::fs::write(data.join("top.txt"), format!("{pics}..\\..\\private-folder\\t0.jpg\n")).unwrap();
    Cli::at(&*t).cpu().cwd(&*t).ok("train --data private-folder/data.yaml --project runs --name rel --model n --imgsz 64 --batch 2 --workers 1 --epochs 1 --set start_record=true");
    let rtxt = std::fs::read_to_string(t.join("runs/rel/start/record.json")).unwrap();
    let rjson: Value = serde_json::from_str(&rtxt).unwrap();
    assert!(!rtxt.contains("private-folder") && varr(&rjson["data"]["left_out"]).len() == 3);
}
