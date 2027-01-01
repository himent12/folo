//! What a command says when its output cannot be written to the end. The message has to name the file, and the folder
//! stays as it was.

use std::path::Path;

use crate::common::{Cli, save_tiny_model, vs};

fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<_> =
        std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

/// `spec` writes `out`. Once the space ends in the middle of the file, and once in its last bytes, which a buffer holds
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
