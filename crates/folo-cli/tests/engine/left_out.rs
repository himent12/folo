//! Images that `folo val` and `folo train` leave out of a dataset.

use super::*;

#[test]
fn images_left_out_are_counted_and_named() {
    let t = Cli::new("cli-engine-left-out").cpu();
    write_synth_yolo(&t.join("shapes"), 8, 32, &["circle", "square"], 3, 0.5);
    save_tiny_model(&t.join("m.folo"), &["circle", "square"], Some(32), 1);
    let warnings = |lines: &[Value]| -> Vec<String> {
        let warnings = events_of(lines, "log").into_iter().filter(|l| l["level"] == "warn");
        warnings.map(|l| vs(&l["message"]).to_string()).filter(|m| m.contains("left out")).collect()
    };
    let val = || t.run("val --model @m.folo --data @shapes --imgsz 32 --workers 1");
    let train = |name: &str| {
        t.run(&format!(
            "train --data @shapes --project @runs --name {name} --imgsz 32 --epochs 1 --workers 1"
        ))
    };

    let (code, lines, stderr) = val();
    assert_eq!(code, 0, "{stderr}");
    assert_match(&lines[0], json!({"images": 4, "skipped_images": 0}));
    assert!(!stderr.contains("left out"), "{stderr}");
    let (code, lines, stderr) = train("whole");
    assert_eq!((code, warnings(&lines)), (0, Vec::new()), "{stderr}");

    let label = first_file(&t.join("shapes/labels/val"));
    std::fs::write(&label, "0 0.5 abc 0.1 0.1\n").unwrap();
    std::fs::write(first_file(&t.join("shapes/images/train")), "no image").unwrap();
    let why = format!("{}: line 1: not a finite number: \"abc\"", label.file_name().unwrap().display());

    // Only the split that is evaluated counts.
    let (code, lines, stderr) = val();
    assert_eq!(code, 0, "{stderr}");
    assert_match(&lines[0], json!({"images": 3, "skipped_images": 1}));
    let warning = stderr.lines().find(|l| l.contains("left out")).unwrap_or_else(|| panic!("{stderr}"));
    assert!(
        warning.starts_with("warning: 1 image(s) are left out (1 with a broken label), for example ")
            && warning.ends_with(&why),
        "{warning}"
    );

    let (code, lines, stderr) = train("broken");
    assert_eq!(code, 0, "{stderr}");
    let warnings = warnings(&lines);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let want = "2 image(s) are left out (1 missing or unreadable, 1 with a broken label), for example ";
    assert!(warnings[0].starts_with(want), "{warnings:?}");
    let metrics = std::fs::read_to_string(t.join("runs/broken/metrics.jsonl")).unwrap();
    assert!(metrics.contains(want), "{metrics}");
}
