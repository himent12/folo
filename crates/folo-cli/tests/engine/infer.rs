//! Regression tests for `folo predict`, `folo val`, and `folo export`.

use std::path::Path;

use serde_json::{Value, json};

use super::common::{
    Cli, DirLink, assert_match, assert_omits, events_of, folo_cmd, insert_meta_keys, read_json, run_cmd_json,
    varr, vf, vs, vu, write_synth_yolo,
};
use super::{first_file, tiny_run};

#[test]
fn predict_keeps_errors_in_order_and_times_only_successful_images() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-predict-decode");
    let src = first_file(&tiny.images);
    std::fs::copy(&src, t.join("a.png")).unwrap();
    std::fs::copy(&src, t.join("z.png")).unwrap();
    std::fs::write(t.join("bad.jpg"), b"not an image").unwrap();
    let (code, lines, human) = t.run(
        "predict --model {0} @z.png @a.png @bad.jpg @a.png @a.png @bad.jpg @bad.jpg \
         --vid-stride 2 --max-frames 3 --track --save @saved",
    );
    assert_eq!(code, 0, "{human}");
    let [first, error, last, done] = lines.as_slice() else { panic!("{lines:?}") };
    for (p, file, i) in [(first, "z.png", 0), (last, "a.png", 1)] {
        assert_match(p, json!({"event": "prediction", "frame_index": i}));
        assert!(vs(&p["file"]).ends_with(file));
        assert_eq!(Path::new(vs(&p["saved"])), t.join("saved").join(file));
        assert!(Path::new(vs(&p["saved"])).is_file());
    }
    assert_match(error, json!({"event": "error", "error": {"code": "image_decode_failed"}}));
    assert!(vs(&error["file"]).ends_with("bad.jpg") && !t.join("saved/bad.jpg").exists());
    assert_match(
        done,
        json!({"event": "done", "images": 2, "failed": 1,
               "first_timing": first["timing"], "mean_timing": last["timing"]}),
    );
    assert!(vf(&done["seconds"]) > 0.0);
    assert!(human.contains("2 images, ") && human.contains("warm-up") && human.contains("annotated images"));

    let (code, lines, _) = t.run("predict --model {0} @bad.jpg @bad.jpg");
    assert_eq!(code, 1);
    assert_match(&lines[2], json!({"event": "done", "images": 0, "failed": 2, "first_timing": null}));
    assert_eq!(lines[3]["error"]["code"], "image_decode_failed");
}

#[test]
fn predict_skips_directory_link_cycles() {
    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = tiny.cli("cli-predict-cycle");
    std::fs::create_dir_all(t.join("input/run-3")).unwrap();
    std::fs::create_dir_all(t.join("external")).unwrap();
    for dst in ["input/a.png", "input/run-3/b.png", "external/c.png", "input/z.png"] {
        std::fs::copy(&src_img, t.join(dst)).unwrap();
    }
    let _links = (
        DirLink::new(&t.join("input"), t.join("input/loop")),
        DirLink::new(&t.join("input/run-3"), t.join("input/latest")),
        DirLink::new(&t.join("external"), t.join("input/extra.jpg")),
    );
    let lines = t.lines("predict --model {0} @input");
    let preds: Vec<&str> = events_of(&lines, "prediction").into_iter().map(|l| vs(&l["file"])).collect();
    let expected = ["/a.png", "/extra.jpg/c.png", "/latest/b.png", "/run-3/b.png", "/z.png"];
    assert_eq!(preds.len(), expected.len(), "{preds:?}");
    for (path, suffix) in preds.iter().zip(expected) {
        assert!(path.ends_with(suffix), "expected {suffix} in {preds:?}");
    }
    assert_match(lines.last().unwrap(), json!({"event": "done", "images": 5}));

    let lines = t.lines("predict --model {0} @input --vid-stride 2 --max-frames 2 --save @out");
    let selected = events_of(&lines, "prediction");
    assert_eq!(selected.len(), 2);
    for (record, index) in selected.iter().zip([0, 2]) {
        assert_eq!(record["file"], preds[index]);
        let saved = vs(&record["saved"]);
        assert!(saved.ends_with(expected[index]) && Path::new(saved).is_file(), "{saved}");
    }
}

#[test]
fn predict_protects_unselected_inputs_through_a_save_link() {
    let t = tiny_run().cli("cli-predict-skipped");
    std::fs::create_dir_all(t.join("input/sub")).unwrap();
    std::fs::create_dir(t.join("out")).unwrap();
    let _link = DirLink::new(&t.join("input/sub"), t.join("out/sub"));
    std::fs::write(t.join("input/sub/a.jpeg"), b"first").unwrap();
    std::fs::write(t.join("input/sub/a.jpg"), b"skipped").unwrap();
    t.err_msg(2, "usage", "would overwrite", "predict --model {0} @input --max-frames 1 --save @out");
    assert_eq!(std::fs::read(t.join("input/sub/a.jpg")).unwrap(), b"skipped");
}

fn save_fixture(tag: &str) -> Cli {
    let t = Cli::new(tag).cpu();
    super::common::save_tiny_model(&t.join("model.folo"), &["box"], Some(32), 3);
    for (dir, color) in [("a", [255u8, 0, 0]), ("b", [0u8, 0, 255])] {
        let parent = t.join("in").join(dir);
        std::fs::create_dir_all(&parent).unwrap();
        image::RgbImage::from_pixel(32, 32, image::Rgb(color)).save(parent.join("same.png")).unwrap();
    }
    std::fs::create_dir(t.join("out")).unwrap();
    t
}

#[test]
fn predict_save_overlaps_copies_and_keeps_records_in_order() {
    let t = save_fixture("cli-predict-save-order");
    std::fs::remove_dir_all(t.join("in")).unwrap();
    std::fs::create_dir_all(t.join("in/d")).unwrap();
    // Large images take longer to encode, so later copies are ready first.
    let names = ["a.png", "b.jpg", "bad.jpg", "c.png", "d/e.png", "d/f.jpg", "g.png", "h.jpg"];
    for (i, name) in names.iter().enumerate().filter(|(_, n)| **n != "bad.jpg") {
        let side = if i % 3 == 0 { 400 } else { 32 };
        let pixel = |x, y| image::Rgb([(x * 5) as u8, (y * 3) as u8, i as u8 * 20]);
        image::RgbImage::from_fn(side, side, pixel).save(t.join("in").join(name)).unwrap();
    }
    std::fs::write(t.join("in/bad.jpg"), b"not an image").unwrap();
    // A file already in the output folder makes every other name a checked one.
    std::fs::write(t.join("out/b.jpg"), b"replaced").unwrap();
    let options = "--conf 0 --max-det 3";
    for batch in [1, 3] {
        let (code, lines, human) =
            t.run(&format!("predict --model @model.folo @in {options} --batch {batch} --save @out"));
        assert_eq!(code, 0, "{human}");
        assert_eq!(lines.len(), names.len() + 1);
        for (line, name) in lines.iter().zip(names) {
            assert!(vs(&line["file"]).ends_with(name), "{name}: {line}");
            if name == "bad.jpg" {
                assert_eq!(line["error"]["code"], "image_decode_failed");
                continue;
            }
            // One image at a time is saved on the calling thread.
            let single = format!("predict --model @model.folo @in/{name} {options} --save @single");
            let saved = t.lines(&single)[0]["saved"].clone();
            assert_eq!(
                std::fs::read(vs(&line["saved"])).unwrap(),
                std::fs::read(vs(&saved)).unwrap(),
                "{name}"
            );
        }
        let left = std::fs::read_dir(t.join("out")).unwrap().map(|e| e.unwrap().file_name());
        assert!(left.into_iter().all(|n| !n.to_string_lossy().ends_with(".tmp")));
    }
}

#[test]
fn predict_save_reserves_both_annotations_through_linked_parents() {
    let t = save_fixture("cli-predict-save-linked");
    let shared = t.join("shared");
    std::fs::create_dir(&shared).unwrap();
    let _links = (DirLink::new(&shared, t.join("out/a")), DirLink::new(&shared, t.join("out/b")));
    let command = "predict --model @model.folo @in --conf 0 --max-det 1 --save";
    let before = ["a", "b"].map(|d| std::fs::read(t.join(format!("in/{d}/same.png"))).unwrap());
    t.ok(&format!("{command} @control"));
    let lines = t.lines(&format!("{command} @out"));
    let predictions = events_of(&lines, "prediction");
    assert_eq!(predictions.len(), 2);
    for (i, (dir, name)) in [("a", "same.png"), ("b", "same_2.png")].into_iter().enumerate() {
        let expected = std::fs::read(t.join(format!("control/{dir}/same.png"))).unwrap();
        assert_eq!(Path::new(vs(&predictions[i]["saved"])), t.join("out").join(dir).join(name));
        assert_eq!(std::fs::read(shared.join(name)).unwrap(), expected);
        assert_eq!(std::fs::read(t.join(format!("in/{dir}/same.png"))).unwrap(), before[i]);
    }
    assert_ne!(
        std::fs::read(shared.join("same.png")).unwrap(),
        std::fs::read(shared.join("same_2.png")).unwrap()
    );
}

#[test]
fn predict_save_protects_skipped_inputs_even_after_numbering() {
    let t = save_fixture("cli-predict-save-numbered");
    let target = t.join("in/c");
    std::fs::create_dir(&target).unwrap();
    let _links = (DirLink::new(&target, t.join("out/a")), DirLink::new(&target, t.join("out/b")));
    std::fs::write(target.join("same_2.png"), b"skipped original").unwrap();
    t.err_msg(2, "usage", "in/c/same_2.png", "predict --model @model.folo @in --max-frames 2 --save @out");
    assert_eq!(std::fs::read(target.join("same_2.png")).unwrap(), b"skipped original");
    assert!(!target.join("same.png").exists());
}

#[cfg(unix)]
#[test]
fn predict_save_respects_the_volume_spelling_of_a_skipped_input() {
    let t = save_fixture("cli-predict-save-casefold");
    let target = t.join("in/c");
    std::fs::create_dir(&target).unwrap();
    let _links = (DirLink::new(&target, t.join("out/a")), DirLink::new(&target, t.join("out/b")));
    let skipped = target.join("SAME_2.PNG");
    std::fs::write(&skipped, b"original").unwrap();
    let command = "predict --model @model.folo @in --max-frames 2 --save @out";
    if target.join("same_2.png").try_exists().unwrap() {
        t.err_msg(2, "usage", "in/c/SAME_2.PNG", command);
        assert!(!target.join("same.png").exists());
    } else {
        t.ok(command);
        assert!(target.join("same.png").is_file() && target.join("same_2.png").is_file());
    }
    assert_eq!(std::fs::read(skipped).unwrap(), b"original");
}

#[cfg(target_os = "linux")]
#[test]
fn predict_save_replaces_a_separate_hard_link_to_a_dangling_symlink() {
    let t = save_fixture("cli-predict-save-hard-linked-symlink");
    let input = t.join("in/b/same.png");
    let copy = t.join("out/a/same.png");
    std::fs::remove_file(&input).unwrap();
    std::os::unix::fs::symlink("missing.png", &input).unwrap();
    std::fs::create_dir(t.join("out/a")).unwrap();
    std::fs::hard_link(&input, &copy).unwrap();
    assert_eq!(std::fs::read_link(&copy).unwrap(), Path::new("missing.png"));
    t.ok("predict --model @model.folo @in --max-frames 1 --save @out");
    assert_eq!(std::fs::read_link(&input).unwrap(), Path::new("missing.png"));
    assert!(!copy.is_symlink() && image::open(copy).is_ok());
}

#[cfg(any(unix, windows))]
#[test]
fn predict_save_preserves_dangling_input_entries_and_names_the_threatened_source() {
    let t = save_fixture("cli-predict-save-dangling");
    let _redirect = DirLink::new(&t.join("in/b"), t.join("out/a"));
    let skipped = t.join("in/b/same.png");
    let bytes = std::fs::read(&skipped).unwrap();
    let command = "predict --model @model.folo @in --vid-stride 2 --save @out";
    t.err_msg(2, "usage", "in/b/same.png", command);
    assert_eq!(std::fs::read(&skipped).unwrap(), bytes);
    std::fs::remove_file(&skipped).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("missing.png", &skipped).unwrap();
    #[cfg(windows)]
    let _junction = {
        let tmp = t.join("gone");
        std::fs::create_dir(&tmp).unwrap();
        let link = DirLink::new(&tmp, t.join("in/b/SAME.PNG"));
        std::fs::remove_dir(tmp).unwrap();
        link
    };
    let before = std::fs::read_link(&skipped).unwrap();
    t.err_msg(2, "usage", "would overwrite", command);
    assert_eq!(std::fs::read_link(&skipped).unwrap(), before);
}

#[test]
fn predict_save_cannot_replace_an_input_directory_link() {
    let t = save_fixture("cli-predict-save-ancestor");
    let real = t.join("real");
    std::fs::create_dir(&real).unwrap();
    let link = t.join("in/b/same.png");
    let bytes = std::fs::read(&link).unwrap();
    std::fs::write(real.join("child.png"), &bytes).unwrap();
    std::fs::remove_file(&link).unwrap();
    let _links = (DirLink::new(&real, link.clone()), DirLink::new(&t.join("in/b"), t.join("out/a")));
    let before = std::fs::read_link(&link).unwrap();
    for flags in ["--batch 1", "--batch 2", "--max-frames 1"] {
        t.err_msg(
            2,
            "usage",
            "in/b/same.png/child.png",
            &format!("predict --model @model.folo @in --save @out {flags}"),
        );
        assert_eq!(std::fs::read_link(&link).unwrap(), before);
        assert_eq!(std::fs::read(link.join("child.png")).unwrap(), bytes);
        assert!(!t.join("out/b").exists());
    }
}

#[cfg(unix)]
#[test]
fn predict_save_cannot_feed_an_annotation_to_a_dangling_input() {
    let t = save_fixture("cli-predict-save-feedback");
    let link = t.join("in/b/same.png");
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink("../../new/a/same.png", &link).unwrap();
    for flags in ["--batch 1", "--batch 2", "--max-frames 1"] {
        t.err_msg(
            2,
            "usage",
            "in/b/same.png",
            &format!("predict --model @model.folo @in --save @new {flags}"),
        );
        assert_eq!(std::fs::read_link(&link).unwrap(), Path::new("../../new/a/same.png"));
        assert!(!t.join("new").exists());
    }
    // A different folder leaves the broken input as an ordinary per-image error.
    let lines = t.lines("predict --model @model.folo @in --save @out");
    assert_match(&lines[1], json!({"event":"error","error":{"code":"image_decode_failed"}}));
    assert!(t.join("out/a/same.png").is_file() && !link.exists());
}

#[test]
fn predict_save_checks_relative_directory_links_from_the_current_directory() {
    let t = save_fixture("cli-predict-save-relative");
    let cwd = t.join("cwd");
    std::fs::create_dir_all(cwd.join("out")).unwrap();
    std::fs::write(cwd.join("out/prior"), b"existing").unwrap();
    let _links =
        (DirLink::new(&t.join("in/a"), cwd.join("in")), DirLink::new(&t.join("in/a"), cwd.join("same.png")));
    let run = |src: &str, out: &str| {
        run_cmd_json(folo_cmd().current_dir(&cwd).args([
            "predict",
            "--model",
            "../model.folo",
            "--device",
            "cpu",
            "--json",
            src,
            "--save",
            out,
        ]))
    };
    for src in ["in", "in/same.png", "./in"] {
        let (code, lines, stderr) = run(src, "out");
        assert_eq!(code, 0, "{src}: {stderr}");
        assert_eq!(lines[0]["saved"], "out/same.png");
        assert!(cwd.join("out/same.png").is_file());
    }
    let link = cwd.join("same.png");
    let before = std::fs::read_link(&link).unwrap();
    let (code, lines, _) = run("same.png", ".");
    assert_eq!((code, lines.len()), (2, 1));
    assert_eq!(lines[0]["error"]["code"], "usage");
    assert_eq!(std::fs::read_link(&link).unwrap(), before);
    assert_eq!(std::fs::read(cwd.join("out/prior")).unwrap(), b"existing");
}

#[test]
fn predict_save_resolves_a_relative_dangling_target_from_its_linked_parent() {
    let t = save_fixture("cli-predict-save-relative-target");
    let sub = t.join("real/sub");
    std::fs::create_dir_all(&sub).unwrap();
    let _link = DirLink::new(&sub, t.join("in/b/linked"));
    let target = Path::new("..").join("new").join("a").join("same.png");
    let dangling = sub.join("same.png");
    if !super::common::try_file_symlink(&target, &dangling) {
        return;
    }
    let before = std::fs::read_link(&dangling).unwrap();
    t.err_msg(
        2,
        "usage",
        "in/b/linked/same.png",
        "predict --model @model.folo @in --max-frames 1 --save @real/new",
    );
    assert_eq!(std::fs::read_link(dangling).unwrap(), before);
    assert!(!t.join("real/new").exists());
}

#[test]
fn predict_save_keeps_directory_links_used_by_other_annotations_in_both_orders() {
    let t = save_fixture("cli-predict-save-shared-link");
    let shared = t.join("shared");
    std::fs::create_dir(&shared).unwrap();
    let link = t.join("out/same.png");
    let _redirect = DirLink::new(&shared, link.clone());
    let before = std::fs::read_link(&link).unwrap();
    std::fs::create_dir_all(t.join("nested/same.png")).unwrap();
    std::fs::copy(t.join("in/b/same.png"), t.join("nested/same.png/child.png")).unwrap();
    for sources in ["@nested @in/a/same.png", "@in/a/same.png @nested"] {
        t.err_msg(2, "usage", "out/same.png", &format!("predict --model @model.folo {sources} --save @out"));
        assert_eq!(std::fs::read_link(&link).unwrap(), before);
        assert!(!shared.join("child.png").exists());
    }
}

#[cfg(unix)]
#[test]
fn predict_save_preserves_a_directory_link_inside_a_skipped_symlink_target() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-indirect");
    let link = t.join("out/same.png");
    symlink("../in/b", &link).unwrap();
    let skipped = t.join("in/a/z.png");
    symlink("../../out/same.png/same.png", &skipped).unwrap();
    let original = std::fs::read(&skipped).unwrap();
    t.err_msg(2, "usage", "out/same.png", "predict --model @model.folo @in/a --max-frames 1 --save @out");
    assert_eq!(std::fs::read_link(&link).unwrap(), Path::new("../in/b"));
    assert_eq!(std::fs::read(&skipped).unwrap(), original);

    // A separate link to an unrelated regular file is still replaceable.
    std::fs::create_dir(t.join("other")).unwrap();
    symlink("../in/b/same.png", t.join("other/same.png")).unwrap();
    t.ok("predict --model @model.folo @in/a/same.png --save @other");
    assert!(!t.join("other/same.png").is_symlink());
    assert_eq!(std::fs::read(&skipped).unwrap(), original);
}

#[test]
fn predict_save_protects_an_existing_target_behind_a_missing_parent() {
    let t = save_fixture("cli-predict-save-projected");
    let dst = t.join("out/same.png");
    std::fs::copy(t.join("in/b/same.png"), &dst).unwrap();
    let original = std::fs::read(&dst).unwrap();
    std::fs::create_dir(t.join("in/a/t")).unwrap();
    std::fs::copy(t.join("in/b/same.png"), t.join("in/a/t/b.png")).unwrap();
    let input = t.join("in/a/z.png");
    let target = Path::new("..").join("..").join("out").join("t").join("..").join("same.png");
    if !super::common::try_file_symlink(&target, &input) {
        return;
    }
    for batch in [1, 3] {
        t.err_msg(
            2,
            "usage",
            "in/a/z.png",
            &format!("predict --model @model.folo @in/a --batch {batch} --save @out"),
        );
        assert_eq!(std::fs::read(&dst).unwrap(), original);
        assert!(!t.join("out/t").exists());
        #[cfg(unix)]
        assert!(!input.exists());
    }
    // Saving to an unrelated folder must still succeed (projection must not poison unknown).
    t.ok("predict --model @model.folo @in/a --save @other");
    assert!(t.join("other/same.png").is_file() && t.join("other/t/b.png").is_file());
}

#[cfg(unix)]
#[test]
fn predict_save_protects_projected_multihop_and_parent_activation() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-projected-chain");
    let real = t.join("out/real.png");
    std::fs::copy(t.join("in/b/same.png"), &real).unwrap();
    let original = std::fs::read(&real).unwrap();
    symlink("real.png", t.join("out/mid.png")).unwrap();
    std::fs::create_dir(t.join("in/a/t")).unwrap();
    std::fs::copy(t.join("in/b/same.png"), t.join("in/a/t/b.png")).unwrap();
    let input = t.join("in/a/z.png");
    symlink("../../out/t/../mid.png", &input).unwrap();
    // Creating out/t would activate in/a/z.png -> out/mid.png -> out/real.png even without replacing real.png.
    for batch in [1, 3] {
        t.err_msg(
            2,
            "usage",
            "in/a/z.png",
            &format!("predict --model @model.folo @in/a --batch {batch} --save @out"),
        );
        assert_eq!(std::fs::read(&real).unwrap(), original);
        assert!(!t.join("out/t").exists() && !input.exists());
    }
    // Multi-hop projection must not poison saves to unrelated folders.
    t.ok("predict --model @model.folo @in/a --save @other");
    assert!(t.join("other/same.png").is_file() && t.join("other/t/b.png").is_file());
}

#[cfg(unix)]
#[test]
fn predict_save_refuses_dangling_output_link_that_becomes_a_directory_link() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-dangling-dir-link");
    std::fs::create_dir_all(t.join("src/d")).unwrap();
    std::fs::copy(t.join("in/a/same.png"), t.join("src/d/child.png")).unwrap();
    std::fs::copy(t.join("in/b/same.png"), t.join("src/z.png")).unwrap();
    let link = t.join("out/z.png");
    symlink("d", &link).unwrap();
    t.err_msg(2, "usage", "out/z.png", "predict --model @model.folo @src --save @out");
    assert_eq!(std::fs::read_link(&link).unwrap(), Path::new("d"));
    assert!(!t.join("out/d").exists());

    // Even a single save creating its own missing barrier before '..' must not replace a link to it.
    let self_link = t.join("out/same.png");
    symlink("t", &self_link).unwrap();
    t.err_msg(2, "usage", "out/t/../same.png", "predict --model @model.folo @in/a/same.png --save @out/t/..");
    assert_eq!(std::fs::read_link(&self_link).unwrap(), Path::new("t"));
    assert!(!t.join("out/t").exists());
}

#[cfg(unix)]
#[test]
fn predict_save_expands_nested_missing_barriers_before_parent_activation() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-nested-barrier");
    let real = t.join("out/real.png");
    std::fs::copy(t.join("in/b/same.png"), &real).unwrap();
    let input = t.join("in/a/z.png");
    symlink("../../out/x/../real.png", &input).unwrap();
    t.err_msg(2, "usage", "in/a/z.png", "predict --model @model.folo @in/a --save @out/x/y/../..");
    assert!(!t.join("out/x").exists() && !input.exists());
}

#[cfg(unix)]
#[test]
fn predict_save_numbers_taken_case_alias_before_missing_target_check() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-used-before-missing");
    let shared = t.join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::write(shared.join("SAME.png"), b"old unrelated").unwrap();
    if shared.join("same.png").try_exists().unwrap() {
        // Case-insensitive volume: SAME.png already exists at same.png.
        return;
    }
    std::fs::rename(t.join("in/a/same.png"), t.join("in/a/SAME.png")).unwrap();
    std::fs::create_dir(t.join("in/c")).unwrap();
    symlink("../../shared/same.png", t.join("in/c/broken.png")).unwrap();
    let _links = (DirLink::new(&shared, t.join("out/a")), DirLink::new(&shared, t.join("out/b")));
    t.ok("predict --model @model.folo @in --max-frames 2 --save @out");
    assert!(shared.join("SAME.png").is_file());
    assert!(shared.join("same_2.png").is_file());
    assert!(!shared.join("same.png").exists());
}

#[cfg(target_os = "macos")]
#[test]
fn predict_save_protects_unicode_normalized_dangling_input_target() {
    use std::os::unix::fs::symlink;
    let t = save_fixture("cli-predict-save-apfs-unicode");
    std::fs::create_dir(t.join("src")).unwrap();
    std::fs::copy(t.join("in/a/same.png"), t.join("src/a\u{00e9}.png")).unwrap();
    let dangling = t.join("src/z.png");
    symlink("../out/ae\u{0301}.png", &dangling).unwrap();
    for batch in [1, 2] {
        t.err_msg(
            2,
            "usage",
            "src/z.png",
            &format!("predict --model @model.folo @src --batch {batch} --save @out"),
        );
        assert!(!t.join("out/a\u{00e9}.png").exists() && !dangling.exists());
    }
}

#[test]
fn predict_save_does_not_report_a_write_error_for_a_failed_decode() {
    let t = save_fixture("cli-predict-save-failed-decode");
    std::fs::write(t.join("in/a/same.png"), b"not an image").unwrap();
    let tmp = t.join("gone");
    std::fs::create_dir(&tmp).unwrap();
    let _link = DirLink::new(&tmp, t.join("out/a"));
    std::fs::remove_dir(tmp).unwrap();
    let lines = t.lines("predict --model @model.folo @in --save @out");
    assert_match(&lines[0], json!({"event":"error", "error":{"code":"image_decode_failed"}}));
    assert_eq!(lines[1]["event"], "prediction");
    assert_match(lines.last().unwrap(), json!({"event":"done","images":1,"failed":1}));
}

#[test]
fn export_weights_preserves_metadata() {
    let t = Cli::new("cli-export-weights-meta").cpu();
    std::fs::copy(&tiny_run().best, t.join("best.folo")).unwrap();
    insert_meta_keys(&t.join("best.folo"), &[("folo.custom", "keep-me"), ("folo.version", "0.0.1")]);
    let sm = folo_nn::io::ModelFile::open(t.join("best.folo")).unwrap().metadata().clone();
    assert!(sm.metrics.is_some() && sm.created.is_some() && sm.version.as_deref() == Some("0.0.1"));

    t.ok("export --model @best.folo --output @weights.folo --format weights");
    let m = folo_nn::io::ModelFile::open(t.join("weights.folo")).unwrap().metadata().clone();
    assert!(m.kind == folo_nn::io::FileKind::Weights && !m.fused);
    assert_eq!(m.version.as_deref(), Some(env!("CARGO_PKG_VERSION")));
    assert!(m.metrics == sm.metrics && m.created == sm.created);
    assert_eq!(m.extra.get("folo.custom").map(String::as_str), Some("keep-me"));
    for k in ["folo.train", "folo.optim", "folo.sched", "folo.ema", "folo.rng", "folo.epoch", "folo.best"] {
        assert!(!m.extra.contains_key(k), "checkpoint key `{k}` must be dropped");
    }
}

#[test]
fn export_strips_amp_and_keeps_nonfinite_streak() {
    let t = Cli::new("cli-strip-amp").cpu();
    std::fs::copy(&tiny_run().best, t.join("best.folo")).unwrap();
    let amp = r#"{"scale":16384.0,"growth_factor":2.0,"backoff_factor":0.5,"growth_interval":2000,"growth_tracker":0,"skipped_steps":0,"skip_streak":0}"#;
    let pairs = [("folo.amp", amp), ("folo.nonfinite_streak", "2"), ("folo.custom", "keep-me")];
    insert_meta_keys(&t.join("best.folo"), &pairs);

    t.ok("export --model @best.folo --output @a-fused.folo --format folo");
    let m = folo_nn::io::ModelFile::open(t.join("a-fused.folo")).unwrap().metadata().clone();
    assert!(!m.extra.contains_key("folo.amp"));
    assert_eq!(m.extra.get("folo.nonfinite_streak").map(String::as_str), Some("2"));
    assert_eq!(m.extra.get("folo.custom").map(String::as_str), Some("keep-me"));

    t.ok("export --model @best.folo --output @a.onnx --format onnx");
    let bytes = std::fs::read(t.join("a.onnx")).unwrap();
    let has = |n: &[u8]| bytes.windows(n.len()).any(|w| w == n);
    assert!(!has(b"folo.amp") && has(b"folo.nonfinite_streak") && has(b"folo.custom"));
}

#[test]
fn predict_val_and_export_reject_invalid_args_before_opening_model() {
    let t = Cli::new("cli-predict-save-file").cpu();
    let check = |prefix: &str, cmd: &str, cases: &[(&str, &str)]| {
        let hint = format!("folo describe {cmd} --json");
        for &(flags, flag) in cases {
            let e = t.err_msg(2, "invalid_config", flag, &format!("{prefix} {flags}"));
            assert!(vs(&e["hint"]).contains(&hint), "{flags}");
        }
    };
    check(
        "predict --model none.folo a.jpg",
        "predict",
        &[
            ("--conf=-0.1", "--conf"),
            ("--conf 1.5", "--conf"),
            ("--conf NaN", "--conf"),
            ("--iou=-0.1", "--iou"),
            ("--iou 1.5", "--iou"),
            ("--iou NaN", "--iou"),
            ("--max-det 0", "--max-det"),
            ("--imgsz 33", "--imgsz"),
            ("--imgsz 0", "--imgsz"),
            ("--imgsz 8224", "--imgsz"),
        ],
    );
    check(
        "val --model none.folo --data none",
        "val",
        &[
            ("--conf=-0.1", "--conf"),
            ("--conf 2", "--conf"),
            ("--iou 1.5", "--iou"),
            ("--max-det 0", "--max-det"),
            ("--batch 0", "--batch"),
            ("--imgsz 33", "--imgsz"),
            ("--fit-area --imgsz 8224", "--imgsz"),
        ],
    );
    t.err(3, "model_not_found", "val --model none.folo --data none --imgsz 8224");

    std::fs::write(t.join("existing.png"), b"x").unwrap();
    t.err_msg(2, "usage", "--save", "predict --model none.folo a.jpg --save @existing.png");
    super::run_err_msg(&["predict", "--model", "none.folo", "a.jpg", "--save", ""], "", 2, "usage", "--save");

    t.usages(&[
        "export --model none.folo --format onnx --project-neck --half",
        "export --model none.folo --format folo --project-neck",
    ]);
    for (flags, flag) in [("--max-det 0", "--max-det"), ("--batch 0", "--batch"), ("--imgsz 33", "--imgsz")] {
        t.err_msg(2, "usage", flag, &format!("export --model none.folo --format onnx {flags}"));
    }
}

#[test]
fn fit_area_checks_the_model_default_before_creating_outputs() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-fit-area-default");
    std::fs::copy(&tiny.best, t.join("large.folo")).unwrap();
    insert_meta_keys(&t.join("large.folo"), &[("folo.imgsz", "8224")]);
    let spec = "val --model @large.folo --data {1} --fit-area --save-thresholds @new-dir/thresholds.json";
    t.err_msg(2, "invalid_config", "--fit-area", spec);
    assert!(!t.join("new-dir").exists());
    let ok = t.ok("val --model @large.folo --data {1} --fit-area --imgsz 64 --workers 1");
    assert_eq!(ok["fit_area"], true);
}

#[test]
fn projected_onnx_preserves_the_standard_default_output() {
    let t = Cli::new("cli-export-projected").cpu();
    std::fs::copy(&tiny_run().best, t.join("model.folo")).unwrap();
    std::fs::write(t.join("model-decoded.onnx"), b"existing").unwrap();
    let r = t.ok("export --model @model.folo --format onnx --project-neck --dynamic --decode");
    assert_match(&r, json!({"project_neck": true, "dynamic": true}));
    assert!(t.join("model-decoded-projected.onnx").is_file());
    assert_eq!(std::fs::read(t.join("model-decoded.onnx")).unwrap(), b"existing");
}

#[test]
fn model_directory_reports_directory_not_missing() {
    let t = Cli::new("cli-model-is-dir").cpu();
    std::fs::create_dir_all(t.join("weights_folder")).unwrap();
    for spec in [
        "predict --model @weights_folder a.jpg",
        "val --model @weights_folder --data none",
        "export --model @weights_folder",
    ] {
        let e = t.err_msg(2, "usage", "directory", spec);
        assert!(!vs(&e["message"]).contains("does not exist"));
    }
}

#[test]
fn train_with_bare_data_yaml_derives_parent_folder_name() {
    let t = Cli::new("cli-bare-yaml-train");
    let (ds, project) = (t.join("pebbles"), t.join("runs"));
    write_synth_yolo(&ds, 4, 64, &["circle"], 7, 0.25);
    let args = t.args("train --project @runs --json --data data.yaml --imgsz 64 --batch 2 --epochs 1 --workers 1 --device cpu");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args(args).current_dir(&ds));
    let done = lines.last().unwrap();
    assert!(code == 0 && done["event"] == "done" && project.join("pebbles-n").is_dir(), "{stderr}\n{done}");
    assert!(done["run_dir"].as_str().is_some_and(|p| p.ends_with("/pebbles-n")));
}

#[test]
fn failed_export_leaves_no_partial_output_or_temp_files() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-export-clean-fail");
    std::fs::create_dir_all(t.join("out")).unwrap();

    t.bad("export --model {0} --output @out/bad-o2o.onnx --format onnx --head o2o");
    assert!(!t.join("out/bad-o2o.onnx").exists() && std::fs::read_dir(t.join("out")).unwrap().count() == 0);

    let mut bytes = std::fs::read(&tiny.best).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes.truncate(8 + header_len + 16);
    std::fs::write(t.join("corrupt.folo"), &bytes).unwrap();
    t.err(1, "invalid_weights", "export --model @corrupt.folo --output @out/from-corrupt.folo");
    assert!(
        !t.join("out/from-corrupt.folo").exists() && std::fs::read_dir(t.join("out")).unwrap().count() == 0
    );
}

#[test]
fn val_coco_subset_categories_and_fail_fast_validation() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-val-coco-failfast");
    let make_coco = |name: &str| {
        t.ok(&format!("dataset convert {{1}} @{name} --to coco"));
        t.join(name)
    };
    let edit_val = |dir: &Path, f: &mut dyn FnMut(&mut Value)| {
        let p = dir.join("annotations/instances_val.json");
        let mut doc: Value = read_json(&p);
        f(&mut doc);
        std::fs::write(&p, doc.to_string()).unwrap();
    };

    let (_coco, subset) = (make_coco("coco"), make_coco("coco_subset"));
    let mut square_id = 0;
    edit_val(&subset, &mut |doc| {
        square_id = vu(&varr(&doc["categories"]).iter().find(|c| c["name"] == "square").unwrap()["id"]);
        doc["categories"].as_array_mut().unwrap().retain(|c| c["id"].as_u64() == Some(square_id));
        doc["annotations"].as_array_mut().unwrap().retain(|a| a["category_id"].as_u64() == Some(square_id));
    });

    let r = t.ok("val --model {0} --data @coco_subset --save-json @subset_eval/dets.json --workers 1 --coco");
    assert!(r["coco"].is_object());
    assert!(
        read_json::<Vec<Value>>(&t.join("subset_eval/dets.json"))
            .iter()
            .all(|d| d["category_id"].as_u64() == Some(square_id))
    );

    std::fs::copy(&tiny.best, t.join("swapped.folo")).unwrap();
    insert_meta_keys(&t.join("swapped.folo"), &[("folo.classes", r#"["square","circle"]"#)]);

    let bad_empty = make_coco("coco_empty_cats");
    edit_val(&bad_empty, &mut |d| {
        d["categories"] = json!([]);
        d["annotations"] = json!([]);
    });

    let bad_undecl = make_coco("coco_undeclared_cat");
    edit_val(&bad_undecl, &mut |d| {
        d["categories"].as_array_mut().unwrap().retain(|c| c["id"].as_u64() == Some(square_id));
        let img_id = vu(&d["images"][0]["id"]);
        d["annotations"].as_array_mut().unwrap().push(json!({"id": 9999, "image_id": img_id, "category_id": 999, "bbox": [4, 4, 10, 10], "area": 100.0, "iscrowd": 0}));
    });

    let bad_conflict = make_coco("coco_cat_conflict");
    let train_p = bad_conflict.join("annotations/instances_train.json");
    std::fs::write(&train_p, std::fs::read_to_string(&train_p).unwrap().replace("\"circle\"", "\"ring\""))
        .unwrap();

    for (tag, model, data, extra) in [
        ("swap", "@swapped.folo", "@coco_subset", "--coco"),
        ("empty", "{0}", "@coco_empty_cats", "--coco"),
        ("undecl", "{0}", "@coco_undeclared_cat", "--coco"),
        ("conflict", "{0}", "@coco_cat_conflict", "--coco"),
        ("split", "{0}", "@coco", "--split test"),
    ] {
        let s = format!(
            "val --model {model} --data {data} --save-json @refused_{tag}/dets.json --workers 1 {extra}"
        );
        t.err(1, "invalid_dataset", &s);
        assert!(!t.join(format!("refused_{tag}")).exists(), "{tag}");
    }
}

#[test]
fn predict_sahi_tile_and_tta_validation_and_execution() {
    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = Cli::bare().cpu().with(&[&tiny.best, &src_img]);
    let p = "predict --model none.folo a.jpg";
    for (needle, flags) in [
        ("--tile", "--tile 0"),
        ("--tile-overlap", "--tile 64 --tile-overlap 1.0"),
        ("--tile-overlap", "--tile 64 --tile-overlap=-0.1"),
        ("--tile-batch", "--tile 64 --tile-batch 0"),
        ("tta scales", "--tta --tta-scales 0"),
        ("8192", "--imgsz 64 --tta --tta-scales 200"),
    ] {
        t.err_msg(2, "invalid_config", needle, &format!("{p} {flags}"));
    }
    for flags in ["--tile 64 --tta", "--tile-overlap 0.2", "--tta-scales 1.0", "--no-tta-hflip"] {
        t.usage(&format!("{p} {flags}"));
    }

    let l1 = t.lines("predict --model {0} {1} --conf 0.001 --tile 32 --tile-overlap 0.25 --tile-batch 2 --tile-merge iou --no-tile-full-image");
    assert!(l1[0]["event"] == "prediction" && l1.last().unwrap()["event"] == "done");
    // `--tta-scales` placed BEFORE positional `SOURCES` must not consume the image path.
    let l2 = t.lines("predict --model {0} --conf 0.001 --tta --tta-scales 1.0,1.5 --no-tta-hflip {1}");
    assert!(l2[0]["event"] == "prediction" && l2.last().unwrap()["event"] == "done");
}

#[test]
fn val_and_predict_propagate_iou_alpha_iou_rank_blend_and_batch() {
    use folo_core::{Tensor, no_grad};
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

    let tiny = tiny_run();
    let t = tiny.cli("cli-iou-alpha-batch");
    let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
    v2_cfg.iou_head = true;
    let mut model = FoloV2Model::new(v2_cfg).unwrap();
    model.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(bias) = lv.box_branch.iou_out.as_ref().and_then(|o| o.bias.as_ref()) {
                bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    model.save(t.join("folo2-iou.folo")).unwrap();

    let v0 = t.ok("val --model @folo2-iou.folo --data {1} --conf 0.001 --fusion sebf --score dfl-rank --iou-alpha 0.0 --iou-rank-blend 0.25");
    assert_match(&v0, json!({"iou_alpha": 0.0, "iou_rank_blend": 0.25}));

    let p_a0_b1 =
        t.lines("predict --model @folo2-iou.folo {2} --conf 0.0 --max-det 10 --iou-alpha 0.0 --batch 1");
    let p_a0_b2 =
        t.lines("predict --model @folo2-iou.folo {2} --conf 0.0 --max-det 10 --iou-alpha 0.0 --batch 2");
    let p_a5_b2 =
        t.lines("predict --model @folo2-iou.folo {2} --conf 0.0 --max-det 10 --iou-alpha 0.5 --batch 2");
    assert_eq!(p_a0_b1.len(), p_a0_b2.len());
    assert_match(p_a0_b2.last().unwrap(), json!({"batch": 2, "iou_alpha": 0.0}));
    assert_eq!(p_a5_b2.last().unwrap()["iou_alpha"], json!(0.5));
    for (r1, r2) in p_a0_b1[..p_a0_b1.len() - 1].iter().zip(&p_a0_b2[..p_a0_b2.len() - 1]) {
        assert_eq!((&r1["file"], &r1["boxes"]), (&r2["file"], &r2["boxes"]));
    }
    assert!(vf(&p_a0_b2[0]["boxes"][0]["score"]) < vf(&p_a5_b2[0]["boxes"][0]["score"]));

    let mut linear27 = [0.0f32; 27];
    (linear27[25], linear27[26]) = (0.3, 0.2);
    let table27 = folo_vision::LoadedRankTable::Iou(Box::new(folo_vision::RankTable {
        center: [0.0; 27],
        gain: [1.0; 27],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; 12]; 27],
    }));
    std::fs::write(t.join("rank27.json"), table27.to_json_string().unwrap()).unwrap();

    t.bad_msgs(&[
        ("--iou-alpha 0.0", "val --model @folo2-iou.folo --data {1} --score dfl-rank --rank-table @rank27.json --iou-alpha 0.5"),
        ("iou_head", "val --model {0} --data {1} --score dfl-rank --rank-table @rank27.json --iou-alpha 0.0"),
    ]);

    t.ok("weights tables @folo2-iou.folo -o @embedded.folo --rank-table @rank27.json");
    // Out-of-the-box: default `val` and `predict` auto-enable embedded 27-feature rank_table and auto-set iou_alpha=0.0.
    let oob_val = t.ok("val --model @embedded.folo --data {1}");
    assert_match(
        &oob_val,
        json!({"rank_table":"embedded","rank_table_features":27,"score":"dfl-rank","fusion":"sebf","iou_alpha":0.0}),
    );
    assert!(varr(&oob_val["effective"]["notes"]).iter().any(|n| vs(n).contains("iou_alpha=0.0")));
    let oob_pred = t.ok("predict --model @embedded.folo {2}");
    assert_match(&oob_pred, json!({"rank_table":"embedded","rank_table_features":27,"iou_alpha":0.0}));
    assert_eq!(
        (&oob_pred["effective"]["score"], &oob_pred["effective"]["fusion"]),
        (&json!("dfl-rank"), &json!("sebf"))
    );
    // Explicit conflicting `--iou-alpha 0.5` fails closed; `--preset fast` and `--no-embedded-tables` stay unforced.
    t.bad_msgs(&[
        ("iou_alpha == 0.0", "val --model @embedded.folo --data {1} --iou-alpha 0.5"),
        ("embedded 27-feature", "predict --model @embedded.folo {2} --score dfl-rank --iou-alpha 0.5"),
    ]);
    let fast_pred = t.ok("predict --model @embedded.folo {2} --preset fast");
    assert_omits(&fast_pred, &["rank_table", "rank_table_features"]);
    assert_eq!(
        (&fast_pred["effective"]["score"], &fast_pred["effective"]["fusion"]),
        (&json!("none"), &json!("none"))
    );
    let embedded = t.ok("val --model @embedded.folo --data {1} --score dfl-rank --iou-alpha 0 --save-thresholds @embedded.json");
    assert_match(&embedded, json!({"rank_table":"embedded","rank_table_features":27}));
    assert_eq!(
        read_json::<Value>(&t.join("embedded.json"))["calibration_settings"]["rank_table"],
        json!(table27.fingerprint())
    );
    let explicit_score = t.ok("predict --model @embedded.folo {2} --score dfl-rank --iou-alpha 0");
    assert_eq!(explicit_score["effective"]["iou"], json!(0.78));
    let flags = "--score dfl-rank --iou 0.78 --iou-alpha 0 --conf 0 --max-det 10";
    let auto = t.lines(&format!("predict --model @embedded.folo {{2}} {flags}"));
    let sidecar =
        t.lines(&format!("predict --model @folo2-iou.folo {{2}} {flags} --rank-table @rank27.json"));
    assert_eq!(auto[0]["boxes"], sidecar[0]["boxes"]);
    insert_meta_keys(&t.join("embedded.folo"), &[("folo.rank_table", "invalid")]);
    let overridden =
        t.lines(&format!("predict --model @embedded.folo {{2}} {flags} --rank-table @rank27.json"));
    assert_eq!(auto[0]["boxes"], overridden[0]["boxes"]);
    t.bad_msgs(&[("folo.rank_table", "val --model @embedded.folo --data {1} --score dfl-rank")]);
    t.ok("val --model @embedded.folo --data {1} --score none");
    let plain = t.ok("predict --model @embedded.folo {2} --score dfl-rank --no-embedded-tables");
    assert_omits(&plain, &["rank_table", "rank_table_features"]);

    let want_rt = json!({"rank_table_features": 27, "refine_edges": true, "edge_max_area_frac": 0.25});
    let v_rt = t.ok("val --model @folo2-iou.folo --data {1} --score dfl-rank --rank-table @rank27.json --save-thresholds @rank27-thresholds.json --conf 0.001 --fusion sebf --iou-alpha 0.0 --refine-edges --edge-max-area-frac 0.25");
    assert_match(&v_rt, want_rt.clone());
    assert!(v_rt["rank_table"].is_string());
    assert_eq!(
        read_json::<Value>(&t.join("rank27-thresholds.json"))["calibration_settings"]["rank_table"],
        json!(table27.fingerprint())
    );

    let done = t.ok("predict --model @folo2-iou.folo --score dfl-rank --rank-table @rank27.json --thresholds @rank27-thresholds.json {2} --max-det 10 --fusion sebf --iou-alpha 0.0 --refine-edges --edge-max-area-frac 0.25");
    assert_match(&done, want_rt);
    assert!(done["rank_table"].is_string() && done["thresholds"].get("mismatch").is_none());
    let mis = t.ok("predict --model @folo2-iou.folo --score dfl-rank --thresholds @rank27-thresholds.json {2} --max-det 10 --fusion sebf --iou-alpha 0.0");
    assert!(vs(&mis["thresholds"]["mismatch"]).contains("rank_table"));
}

#[test]
fn val_and_predict_runtime_edge_table_end_to_end() {
    use folo_core::{Tensor, no_grad};
    use folo_vision::model::{FoloModel, ModelConfig};

    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = Cli::new("cli-runtime-edge-table").cpu().with(&[&tiny.data, &src_img]);
    let mut model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    model.set_imgsz(64);
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(bias) = &lv.cls_branch.out.bias {
                bias.copy_from(&Tensor::from_vec(vec![0.5f32, 0.25], [2]).unwrap()).unwrap();
            }
        }
    }
    model.save(t.join("folo-n-edges.folo")).unwrap();

    let builtin = folo_vision::LoadedEdgeTable::builtin();
    let mut custom = folo_vision::LoadedEdgeTable::builtin();
    custom.out.iter_mut().for_each(|w| *w = -(*w) * 1.5);
    custom.offset += 1.25;
    std::fs::write(t.join("edges-builtin.json"), builtin.to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("edges-custom.json"), custom.to_json_string().unwrap()).unwrap();

    let v_cus = t.ok("val --model @folo-n-edges.folo --data {0} --refine-edges --edge-table @edges-custom.json --save-thresholds @edge-thresholds.json --conf 0.001 --workers 1");
    assert_match(&v_cus, json!({"refine_edges": true, "edge_table_fingerprint": custom.fingerprint()}));
    assert!(v_cus["edge_table"].is_string());
    let saved_et = read_json::<Value>(&t.join("edge-thresholds.json"));
    assert_eq!(saved_et["calibration_settings"]["edge_table"], json!(custom.fingerprint()));
    let v_def = t.ok("val --model @folo-n-edges.folo --data {0} --refine-edges --conf 0.001 --workers 1");
    assert_omits(&v_def, &["edge_table", "edge_table_fingerprint"]);

    let p_def = t.lines("predict --model @folo-n-edges.folo --refine-edges {1} --conf 0.0 --max-det 10");
    assert_omits(p_def.last().unwrap(), &["edge_table", "edge_table_fingerprint"]);

    let p_bi = t.lines("predict --model @folo-n-edges.folo --refine-edges --edge-table @edges-builtin.json {1} --conf 0.0 --max-det 10");
    assert_eq!(p_bi[0]["boxes"], p_def[0]["boxes"]);
    assert_eq!(p_bi.last().unwrap()["edge_table_fingerprint"], json!(builtin.fingerprint()));

    let dc = t.ok("predict --model @folo-n-edges.folo --refine-edges --edge-table @edges-custom.json --thresholds @edge-thresholds.json {1} --max-det 10");
    assert!(dc["edge_table"].is_string() && dc["edge_table_fingerprint"] == json!(custom.fingerprint()));
    assert!(dc["thresholds"].get("mismatch").is_none());

    let p_cus = t.lines("predict --model @folo-n-edges.folo --refine-edges --edge-table @edges-custom.json {1} --conf 0.0 --max-det 10");
    t.ok("weights tables @folo-n-edges.folo -o @embedded.folo --edge-table @edges-custom.json");
    // Out-of-the-box: default `predict` without `--refine-edges` auto-enables the embedded edge table.
    let oob_edge = t.lines("predict --model @embedded.folo {1} --conf 0 --max-det 10");
    assert_eq!(oob_edge[0]["boxes"], p_cus[0]["boxes"]);
    assert_match(oob_edge.last().unwrap(), json!({"refine_edges": true, "edge_table": "embedded"}));
    for off in ["--preset fast", "--no-refine-edges", "--no-embedded-tables"] {
        let skipped = t.ok(&format!("predict --model @embedded.folo {{1}} --conf 0 --max-det 10 {off}"));
        assert_eq!(skipped["effective"]["refine_edges"], json!(false), "{off}");
        assert_omits(&skipped, &["edge_table", "edge_table_fingerprint"]);
    }
    let flags = "predict --model @embedded.folo --refine-edges {1} --conf 0 --max-det 10";
    let auto = t.lines(flags);
    assert_eq!(auto[0]["boxes"], p_cus[0]["boxes"]);
    assert_eq!(auto.last().unwrap()["edge_table"], "embedded");
    for override_flag in ["--no-embedded-tables", "--edge-table @edges-builtin.json"] {
        assert_eq!(t.lines(&format!("{flags} {override_flag}"))[0]["boxes"], p_def[0]["boxes"]);
    }
    let (def_b, cus_b) = (varr(&p_def[0]["boxes"]), varr(&p_cus[0]["boxes"]));
    assert!(!def_b.is_empty() && def_b.len() == cus_b.len());
    assert!(def_b.iter().zip(cus_b).any(|(a, b)| {
        a["class"] == b["class"]
            && a["score"] == b["score"]
            && (a["x1"] != b["x1"] || a["y1"] != b["y1"] || a["x2"] != b["x2"] || a["y2"] != b["y2"])
    }));
    let mis = t.ok("predict --model @folo-n-edges.folo --refine-edges --thresholds @edge-thresholds.json {1} --max-det 10");
    assert!(vs(&mis["thresholds"]["mismatch"]).contains("edge_table"));
}
