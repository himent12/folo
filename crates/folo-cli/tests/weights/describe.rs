//! `folo describe folo-n`: the downloaded file of a published name, found as `--model folo-n` finds it.

use folo_api::json::path;
use serde_json::{Value, json};

use crate::common::{Cli, assert_match, folo_cmd, run_cmd, s, save_tiny_model, varr, vs};

#[test]
fn a_published_name_shows_its_downloaded_file() {
    let t = Cli::new("cli-describe-name");
    let (cache, home) = (t.join("cache"), t.join("home"));
    let [cached, in_home] = [cache.join("folo-n.folo"), home.join("weights/folo-n.folo")];
    // Nothing like the release, so the output can only come from these files.
    save_tiny_model(&cached, &["cat", "dog"], Some(64), 7);
    save_tiny_model(&in_home, &["bird"], Some(96), 8);
    let t = t.env("FOLO_HOME", s(&home)).env("FOLO_WEIGHTS_DIR", s(&cache));

    let lines = t.lines("describe folo-n");
    assert_eq!(lines.len(), 1);
    let want = json!({"path": path(&cached), "task": "detect", "arch": "folo-n", "imgsz": 64, "classes": ["cat", "dog"]});
    assert_match(&lines[0], want);
    assert_eq!(lines[0], t.ok("describe @cache/folo-n.folo"));

    // Without --json: the same object, pretty-printed.
    let mut cmd = folo_cmd();
    let (code, text, stderr) = run_cmd(cmd.args(["describe", "folo-n"]).env("FOLO_WEIGHTS_DIR", &cache));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        (text.lines().count() > 5, serde_json::from_str::<Value>(&text).unwrap()),
        (true, lines[0].clone())
    );

    // A broken download is reported like the same file given by path.
    std::fs::write(&cached, "not weights").unwrap();
    let broken = t.err(1, "invalid_weights", "describe folo-n");
    assert_eq!(broken, t.err(1, "invalid_weights", "describe @cache/folo-n.folo"));

    // An empty FOLO_WEIGHTS_DIR counts as unset.
    let t = t.env("FOLO_WEIGHTS_DIR", "");
    assert_match(&t.ok("describe folo-n"), json!({"path": path(&in_home), "imgsz": 96, "classes": ["bird"]}));
}

#[test]
fn a_published_name_that_is_not_downloaded_says_how_to_get_it() {
    let t = Cli::new("cli-describe-missing");
    let cache = t.join("cache");
    let t = t.env("FOLO_WEIGHTS_DIR", s(&cache));
    let missing = path(cache.join("folo-n.folo"));
    let (code, lines, _) = t.run("describe folo-n");
    let want = json!({
        "code": "weights_not_found",
        "message": format!("weights `folo-n` are not downloaded ({missing} does not exist)"),
        "hint": "run `folo weights pull folo-n`, then this command again",
    });
    assert_eq!((code, lines), (3, vec![json!({ "error": want })]));
    assert!(!cache.exists(), "describe must not start a download");
}

#[test]
fn commands_and_explicit_files_are_looked_up_as_before() {
    let t = Cli::new("cli-describe-lookup");
    let cache = t.join("cache");
    save_tiny_model(&cache.join("folo-n.folo"), &["cached"], Some(64), 7);
    save_tiny_model(&t.join("folo-n"), &["local"], Some(64), 8);
    let t = t.env("FOLO_WEIGHTS_DIR", s(&cache));

    assert_eq!(t.ok("describe train")["path"], "folo train");
    assert_eq!(t.ok("describe weights pull")["path"], "folo weights pull");
    assert!(varr(&t.ok("describe --no-mcp-tools")["commands"]).len() >= 10);
    // Only the exact published name is a model: no other case, architecture or longer path.
    for (spec, name) in [("FOLO-N", "FOLO-N"), ("folo-x", "folo-x"), ("folo-n pull", "folo-n")] {
        let e = t.usage(&format!("describe {spec}"));
        assert_eq!(vs(&e["message"]), format!("`folo {name}` is not a command"));
        assert!(vs(&e["hint"]).starts_with("`folo` has: serve, describe"), "{e}");
    }

    // A .folo path is never looked up in the cache, and a file called like the model wins over it.
    let missing = t.err(3, "model_not_found", "describe @elsewhere/folo-n.folo");
    assert_eq!(vs(&missing["message"]), format!("{} does not exist", path(t.join("elsewhere/folo-n.folo"))));
    let mut cmd = folo_cmd();
    cmd.args(["describe", "folo-n"]).env("FOLO_WEIGHTS_DIR", &cache).current_dir(&*t);
    let (code, text, stderr) = run_cmd(&mut cmd);
    assert_eq!(code, 0, "{stderr}");
    assert_match(&serde_json::from_str(&text).unwrap(), json!({"path": "folo-n", "classes": ["local"]}));
}
