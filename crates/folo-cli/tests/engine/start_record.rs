//! `folo train --set start_record=true`: what is written, which files name it, and when a resumed run stops.

use sha2::{Digest, Sha256};

use super::*;

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The entry in the header of a `.folo` file.
fn entry(path: &Path) -> Option<String> {
    common::read_folo_meta(path).remove("folo.start_record")
}

#[test]
fn the_start_record_follows_the_weights_into_exported_files_and_a_resume() {
    let t = Cli::new("cli-start-record").cpu();
    write_synth_yolo(&t.join("somebody/shapes"), 8, 64, &["circle", "square"], 3, 0.25);
    let train = |name: &str, more: &str| {
        format!(
            "train --data @somebody/shapes --project @somebody/runs --name {name} --model n --imgsz 64 --batch 4 \
             --workers 1 --set keep_last_epochs=2 {more}"
        )
    };
    t.ok(&train("demo", "--epochs 2 --set start_record=true"));
    let run = t.join("somebody/runs/demo");
    let record = std::fs::read(run.join("start/record.json")).unwrap();
    let digest = sha256(&record);

    let text = String::from_utf8(record).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    assert!(!text.contains("somebody"), "{text}");
    // This version, and the program itself.
    let (_, version, _) = common::run_cmd(folo_cmd().arg("--version"));
    assert!(version.contains(vs(&json["program"]["version"])), "{version} {}", json["program"]);
    let program = std::fs::read(env!("CARGO_BIN_EXE_folo")).unwrap();
    assert_eq!(json["program"]["sha256"], sha256(&program));

    // Every file that is made from the weights alone keeps the entry.
    t.ok("export --model @somebody/runs/demo/weights/best.folo --output @f16.folo --format folo-f16");
    t.ok("export --model @somebody/runs/demo/weights/best.folo --output @fused.folo --format folo");
    t.ok("quantize --model @somebody/runs/demo/weights/best.folo --data @somebody/shapes --output @int8.folo --images 2");
    for file in ["f16.folo", "fused.folo", "int8.folo"].map(|f| t.join(f)).iter().chain(&[
        run.join("weights/last.folo"),
        run.join("weights/best.folo"),
        run.join("weights/epoch_001.folo"),
    ]) {
        assert_eq!(entry(file).as_ref(), Some(&digest), "{}", file.display());
    }
    for file in ["@f16.folo", "@somebody/runs/demo/weights/last.folo"] {
        assert_eq!(t.ok(&format!("describe {file}"))["start_record"], json!(digest));
    }
    // A blend of two states does not.
    t.ok(
        "weights soup @somebody/runs/demo/weights/epoch_001.folo @somebody/runs/demo/weights/epoch_002.folo \
         --output @soup.folo",
    );
    assert_eq!(entry(&t.join("soup.folo")), None);
    assert!(t.ok("describe @soup.folo").get("start_record").is_none());

    // A run without the setting has no trace of it.
    t.ok(&train("plain", "--epochs 1"));
    let plain = t.join("somebody/runs/plain");
    assert!(!plain.join("start").exists() && entry(&plain.join("weights/last.folo")).is_none());
    assert!(!std::fs::read_to_string(plain.join("config.json")).unwrap().contains("start_record"));
}

#[test]
fn a_resume_stops_while_a_picture_is_another_and_keeps_the_record() {
    let t = Cli::new("cli-start-record-resume").cpu().env("FOLO_NO_CACHE", "0");
    let cache = s(&t.join("cache")).to_string();
    let t = t.env("FOLO_CACHE_DIR", cache);
    let data = t.join("shapes");
    write_synth_yolo(&data, 8, 64, &["circle", "square"], 3, 0.25);
    // The time limit ends the run after its first epoch.
    t.ok("train --data @shapes --project @runs --name demo --model n --imgsz 64 --batch 4 --workers 1 --epochs 3 --max-hours 0.0000001 --set start_record=true");
    // A cache that cannot be used is refused before anything looks at the dataset.
    let none = "--data @no-such-dataset --cache disk";
    for run in [
        format!("train {none} --model n --set start_record=true"),
        format!("train {none} --resume @runs/demo/weights/last.folo"),
    ] {
        t.err_msg(2, "invalid_config", "start_record does not work with --cache disk", &run);
    }
    let (run, record) = (t.join("runs/demo"), t.join("runs/demo/start/record.json"));
    let first = std::fs::read(&record).unwrap();
    let digest = entry(&run.join("weights/last.folo"));

    let picture = first_file(&data.join("images/train"));
    let old = std::fs::read(&picture).unwrap();
    std::fs::write(&picture, [&old[..], b"x"].concat()).unwrap();
    let name = picture.file_name().unwrap().to_str().unwrap();
    let (code, lines, stderr) = t.run("train --resume @runs/demo/weights/last.folo");
    let e = &lines.last().unwrap()["error"];
    assert!(code == 1 && vs(&e["message"]).contains(name), "{code} {e} {stderr}");
    std::fs::write(&picture, old).unwrap();
    let done = t.ok("train --resume @runs/demo/weights/last.folo --max-hours 1");
    assert_eq!(done["epochs_completed"], 3);
    assert!(std::fs::read(&record).unwrap() == first && digest.is_some());
    assert_eq!(entry(&run.join("weights/last.folo")), digest);
}

/// A record names no folder outside of the dataset, however a list spells it: with relative paths, as somebody types them,
/// or with those of Windows, which Linux reads as names of files in the folder of the list.
#[test]
fn a_missing_picture_from_another_folder_is_recorded_by_its_name_only() {
    let t = Cli::new("cli-start-record-relative");
    let (home, data) = (t.join("private-folder"), t.join("private-folder/shapes"));
    write_synth_yolo(&data, 6, 64, &["circle", "square"], 3, 0.34);
    let yaml = std::fs::read_to_string(data.join("data.yaml")).unwrap();
    let lists = "path: shapes\ntrain: [beside.txt, top.txt, lists/nested.txt]";
    let listed = yaml.replace("train: images/train", lists);
    assert_ne!(listed, yaml);
    common::write_files(&home, &[("data.yaml", listed.as_bytes())]);
    let pictures: String = std::fs::read_dir(data.join("images/train"))
        .unwrap()
        .map(|f| format!("images/train/{}\n", f.unwrap().file_name().to_str().unwrap()))
        .collect();
    let mut want = Vec::new();
    std::fs::create_dir_all(data.join("lists")).unwrap();
    for (dir, list) in [(&home, "beside"), (&data, "top"), (&data, "lists/nested")] {
        let mut text = if list == "top" { pictures.clone() } else { String::new() };
        // A bare name is in the folder of the list, which is outside of the dataset only for the first one.
        let bare = if list == "beside" { &[""][..] } else { &[] };
        let folders = [r"C:\Users\private-folder\", r"..\..\private-folder\", "../../other/private-folder/"];
        for (i, folder) in folders.iter().chain(bare).enumerate() {
            let name = format!("{}{i}.jpg", list.trim_start_matches("lists/"));
            text += &format!("{folder}{name}\n");
            want.push(json!({"image": name, "file": name, "reason": "missing_image"}));
        }
        std::fs::write(dir.join(format!("{list}.txt")), text).unwrap();
    }

    let args = "train --data private-folder/data.yaml --project runs --name demo --model n --imgsz 64 --batch 2 \
                --workers 1 --epochs 1 --device cpu --set start_record=true --json";
    let (code, lines, stderr) =
        common::run_cmd_json(folo_cmd().current_dir(t.join(".")).args(args.split_whitespace()));
    assert_eq!(code, 0, "{stderr} {:?}", lines.last());
    let text = std::fs::read_to_string(t.join("runs/demo/start/record.json")).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    let mut left_out = json["data"]["left_out"].as_array().unwrap().clone();
    for list in [&mut left_out, &mut want] {
        list.sort_by_key(|l| l["image"].to_string());
    }
    assert_eq!(left_out, want);
    assert!(!text.contains("private-folder"), "{text}");
}
