//! Background copies of `folo predict --save` on image folders.

use super::common::{DirLink, assert_no_temp_files, vs};
use super::infer::save_fixture;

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
        assert_no_temp_files(&t.join("out"));
        assert_no_temp_files(&t.join("out/d"));
    }
}

#[test]
fn predict_save_keeps_earlier_copies_when_planning_rejected_a_later_name() {
    let t = save_fixture("cli-predict-save-rejected");
    let gone = t.join("gone");
    std::fs::create_dir(&gone).unwrap();
    let _link = DirLink::new(&gone, t.join("out/b"));
    std::fs::remove_dir(gone).unwrap();
    let (code, lines, human) = t.run("predict --model @model.folo @in --conf 0 --max-det 1 --save @out");
    assert_eq!(code, 1, "{human}");
    let [first, error] = lines.as_slice() else { panic!("{lines:?}") };
    assert!(
        vs(&first["file"]).ends_with("a/same.png") && std::path::Path::new(vs(&first["saved"])).is_file()
    );
    assert_eq!(error["error"]["code"], "io_error");
    assert!(vs(&error["error"]["message"]).contains("out/b/same.png"), "{error}");
    assert_no_temp_files(&t.join("out"));
    assert_no_temp_files(&t.join("out/a"));
}

#[cfg(unix)]
#[test]
fn predict_save_publishes_earlier_images_before_waiting_for_a_fifo() {
    use super::common::{JsonPipe, folo_cmd, s};

    let t = save_fixture("cli-predict-save-fifo");
    let image = std::fs::read(t.join("in/a/same.png")).unwrap();
    let input = t.join("frames");
    std::fs::create_dir(&input).unwrap();
    std::fs::write(input.join("a.png"), &image).unwrap();
    std::fs::write(input.join("c.png"), &image).unwrap();
    let fifo = input.join("b.png");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    for batch in ["1", "2"] {
        // In batches of two, the first batch holds the FIFO itself.
        let (model, out) = (t.join("model.folo"), t.join("out").join(batch));
        let run = JsonPipe::start(
            folo_cmd()
                .args(["predict", "--model", s(&model), s(&input), "--save", s(&out), "--batch", batch])
                .args(["--device", "cpu", "--conf", "0", "--max-det", "1", "--json"]),
        );
        if batch == "1" {
            // Nothing writes to the FIFO yet, so this record can only come before the wait for it.
            let first = run.next();
            assert!(
                vs(&first["file"]).ends_with("a.png") && std::path::Path::new(vs(&first["saved"])).is_file()
            );
        }
        // Blocks until the command opens the FIFO, so a command that never does must not hold up the test.
        let (writer, bytes) = (fifo.clone(), image.clone());
        std::thread::spawn(move || std::fs::write(writer, bytes));
        for name in ["a.png", "b.png", "c.png"].iter().skip(usize::from(batch == "1")) {
            assert!(vs(&run.next()["file"]).ends_with(name));
        }
        assert_eq!(run.next()["event"], "done");
        run.finish(0);
    }
}
