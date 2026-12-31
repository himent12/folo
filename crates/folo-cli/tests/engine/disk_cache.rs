//! `folo train --cache disk`.

use super::*;
use folo_data::disk_cache::{DISK_CACHE_SPARE, free_space};
use std::time::SystemTime;

#[test]
fn train_keeps_its_images_for_the_next_run() {
    let dir = TestDir::new("cli-engine-disk-cache");
    let (data, cache) = (dir.join("shapes"), dir.join("cache"));
    write_synth_yolo(&data, 9, 96, &["circle", "square"], 5, 3.0 / 9.0);
    let images = data.join("images/train");
    let hour_ago = SystemTime::now() - Duration::from_secs(3600);
    for file in std::fs::read_dir(&images).unwrap() {
        // The cache does not store files that have just changed.
        std::fs::File::options()
            .write(true)
            .open(file.unwrap().path())
            .unwrap()
            .set_modified(hour_ago)
            .unwrap();
    }
    let train = |name: &str, flags: &str, no_cache: &str| {
        let project = dir.join("runs");
        let fixed = ["train", "--data", s(&data), "--project", s(&project), "--name", name, "--json"];
        let mut cmd = folo_cmd();
        cmd.args(argv(&fixed, "--imgsz 64 --batch 3 --epochs 1 --workers 2 --device cpu"))
            .args(argv(&[], flags))
            .env("FOLO_NO_CACHE", no_cache)
            .env("FOLO_CACHE_DIR", &cache);
        run_cmd_json(&mut cmd)
    };
    let losses = |lines: &[Value]| {
        let epoch = common::first_event(lines, "epoch");
        (epoch["train_loss"].clone(), epoch["val"].clone())
    };
    let logged = |lines: &[Value], text: &str| {
        events_of(lines, "log")
            .iter()
            .any(|l| vs(&l["message"]).starts_with("disk cache ") && vs(&l["message"]).contains(text))
    };

    let (code, plain, stderr) = train("plain", "", "0");
    assert!(code == 0 && !losses(&plain).0.is_null() && !logged(&plain, ""), "{stderr}");
    let (code, first, stderr) = train("first", "--cache disk", "0");
    assert!(code == 0 && losses(&first) == losses(&plain), "{stderr}");
    if free_space(&dir).is_none_or(|free| free > DISK_CACHE_SPARE + (1 << 30)) {
        assert!(logged(&first, "holds 0 of 6 training images at up to 64 px"), "{stderr}");
        assert_eq!(std::fs::read_dir(cache.join("images")).unwrap().count(), 6);
        let (code, later, stderr) = train("later", "--cache disk", "0");
        assert!(code == 0 && losses(&later) == losses(&plain), "{stderr}");
        assert!(logged(&later, "holds all 6 training images"), "{stderr}");
    }

    let (code, lines, _) = train("off", "--cache disk", "1");
    let error = &lines.last().unwrap()["error"];
    assert!(code == 2 && vs(&error["message"]).contains("FOLO_NO_CACHE"), "{error}");
    assert!(!dir.join("runs/off").exists());
}
