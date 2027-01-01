//! `folo train --resume` with the folder of a run, and with paths that do not name that folder.

use super::*;
use crate::common::parse_folo_header;

/// From the folder, from its checkpoint, and from inside either of them: the same run, with the same result.
#[test]
fn a_run_goes_on_from_its_folder_as_from_its_checkpoint() {
    let t = Cli::new("cli-resume-folder").cpu();
    write_synth_yolo(&t.join("shapes"), 8, 64, &["circle", "square"], 3, 0.25);
    // Its time is up at once, and the first epoch always ends.
    let first = t.ok(
        "train --data @shapes --project @runs --name first --imgsz 64 --batch 4 --epochs 2 --workers 1 --max-hours 1e-9",
    );
    assert_match(&first, json!({"status": "stopped", "epochs_completed": 1}));
    let saved = std::fs::read(t.join("runs/first/weights/last.folo")).unwrap();

    let go_on = |name: &str, from: &str, resume: &str| {
        let run = t.join(name);
        std::fs::create_dir_all(run.join("weights")).unwrap();
        std::fs::write(run.join("weights/last.folo"), &saved).unwrap();
        let mut folo = folo_cmd();
        folo.current_dir(t.join(from)).args(["train", "--json", "--resume", resume]);
        let (code, lines, stderr) = run_cmd_json(&mut folo);
        assert_eq!(code, 0, "{resume} in {from}: {stderr}");
        assert_match(lines.last().unwrap(), json!({"status": "completed", "epochs_completed": 2}));
        // A run that went on somewhere else would leave its own folder there, and the checkpoint here as it was.
        assert!(from == "." || !t.join(from).join("runs").exists(), "{resume} in {from} made another folder");
        let bytes = std::fs::read(run.join("weights/last.folo")).unwrap();
        bytes[parse_folo_header(&bytes).0..].to_vec()
    };
    let by_file = go_on("by-file", ".", "by-file/weights/last.folo");
    assert!(by_file != saved[parse_folo_header(&saved).0..], "the second epoch trained");
    for (name, from, resume) in [
        ("by-folder", ".", "by-folder"),
        ("slash", ".", "./slash/"),
        ("inside", "inside", "."),
        ("relative", "relative", "weights/last.folo"),
        ("weights-folder", "weights-folder/weights", "last.folo"),
    ] {
        assert!(go_on(name, from, resume) == by_file, "{resume} in {from} trained another model");
    }
}

#[test]
fn a_folder_that_cannot_be_resumed_says_why() {
    let t = Cli::new("cli-resume-no-run").cpu();
    std::fs::create_dir_all(t.join("empty/weights")).unwrap();
    for command in ["train", "world train --data @none", "omni train --dataset @none"] {
        let e = t.err_msg(
            3,
            "path_not_found",
            "empty has no weights/last.folo",
            &format!("{command} --resume @empty"),
        );
        assert!(vs(&e["hint"]).contains("the run folder"), "{command}: {e}");
    }
    let e = t.err_msg(3, "path_not_found", "missing does not exist", "train --resume @missing");
    assert!(vs(&e["hint"]).contains("the run folder"), "{e}");
}
