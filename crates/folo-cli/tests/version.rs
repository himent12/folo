//! The workspace version (`[workspace.package] version` in the root Cargo.toml) is the single source of truth:
//! everything else that carries a version must match it. The release workflow also checks the tag against it.

use std::path::Path;

#[path = "../../build_git.rs"]
pub mod build_git;

fn repo() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn first_version(text: &str) -> Option<&str> {
    text.lines().map(str::trim).find_map(|l| {
        let rest = l.strip_prefix("\"version\"").or_else(|| l.strip_prefix("version"))?;
        rest.trim_start()
            .strip_prefix([':', '='])?
            .trim_start()
            .strip_prefix('"')?
            .split_once('"')
            .map(|(v, _)| v)
    })
}

#[test]
fn versions_match_the_workspace() {
    let want = env!("CARGO_PKG_VERSION");
    for file in [
        "apps/studio/package.json",
        "apps/studio/package-lock.json",
        "site/package.json",
        "site/package-lock.json",
    ] {
        assert_eq!(first_version(&std::fs::read_to_string(repo().join(file)).unwrap()), Some(want), "{file}");
    }
    for (file, section) in [("apps/desktop/Cargo.toml", "[package]"), ("python/pyproject.toml", "[project]")]
    {
        if let Ok(text) = std::fs::read_to_string(repo().join(file)) {
            assert_eq!(first_version(text.split_once(section).expect(file).1), Some(want), "{file}");
        }
    }
    if let Ok(py_init) = std::fs::read_to_string(repo().join("python/folo/__init__.py")) {
        assert!(py_init.contains(&format!("__version__ = \"{want}\"")), "python/folo/__init__.py");
    }
}

#[test]
fn version_parser() {
    assert_eq!(first_version("{\n  \"name\": \"x\",\n  \"version\": \"1.2.3\",\n}"), Some("1.2.3"));
    assert_eq!(first_version("name = \"x\"\nversion = \"0.4.0\"\n"), Some("0.4.0"));
    assert_eq!(first_version("version.workspace = true\n"), None);
}
