//! `folo describe folo-n`: the downloaded file of a published name, found as `--model folo-n` finds it.

use folo_api::json::path;
use serde_json::{Value, json};

use crate::common::{Cli, assert_match, s, save_tiny_model, vs};

#[test]
fn published_name_describe_resolution_and_missing_cache() {
    let t = Cli::new("cli-describe-name");
    let (cache, home, empty) = (t.join("cache"), t.join("home"), t.join("empty-cache"));
    let [cached, in_home] = [cache.join("folo-n.folo"), home.join("weights/folo-n.folo")];

    // Undownloaded published name reports `weights_not_found` without creating cache.
    let e = Cli::at(&*t).env("FOLO_WEIGHTS_DIR", s(&empty)).err(3, "weights_not_found", "describe folo-n");
    assert!(vs(&e["hint"]).contains("folo weights pull folo-n") && !empty.exists());

    // Downloaded name matches explicit path, pretty text, broken file, and empty FOLO_WEIGHTS_DIR fallback.
    save_tiny_model(&cached, &["cat", "dog"], Some(64), 7);
    save_tiny_model(&in_home, &["bird"], Some(96), 8);
    let tc = Cli::at(&*t).env("FOLO_HOME", s(&home)).env("FOLO_WEIGHTS_DIR", s(&cache));
    let rec = tc.one("describe folo-n");
    assert_match(
        &rec,
        json!({"path": path(&cached), "task": "detect", "arch": "folo-n", "imgsz": 64, "classes": ["cat", "dog"]}),
    );
    assert_eq!(rec, tc.ok("describe @cache/folo-n.folo"));
    let text = tc.text("describe folo-n");
    assert_eq!((text.lines().count() > 5, serde_json::from_str::<Value>(&text).unwrap()), (true, rec));

    std::fs::write(&cached, "not weights").unwrap();
    assert_eq!(
        tc.err(1, "invalid_weights", "describe folo-n"),
        tc.err(1, "invalid_weights", "describe @cache/folo-n.folo")
    );
    assert_match(
        &tc.sub("").env("FOLO_WEIGHTS_DIR", "").ok("describe folo-n"),
        json!({"path": path(&in_home), "imgsz": 96, "classes": ["bird"]}),
    );

    // Explicit paths and local filenames win over cache; non-published names stay command lookup errors.
    save_tiny_model(&cached, &["cached"], Some(64), 7);
    save_tiny_model(&t.join("folo-n"), &["local"], Some(64), 8);
    tc.usage("describe FOLO-N");
    tc.err(3, "model_not_found", "describe @elsewhere/folo-n.folo");
    let local = Cli::at(&*t).cwd(&*t).env("FOLO_WEIGHTS_DIR", s(&cache)).text("describe folo-n");
    assert_match(&serde_json::from_str(&local).unwrap(), json!({"path": "folo-n", "classes": ["local"]}));
}
