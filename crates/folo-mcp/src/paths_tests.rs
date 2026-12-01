use super::*;
use folo_test_support::TestDir;

fn tmp(name: &str) -> TestDir {
    TestDir::new(&format!("mcp-paths-{name}"))
}
fn write_file(path: &Path, data: &[u8]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    std::fs::write(path, data).unwrap();
}
fn assert_outside(res: Result<impl std::fmt::Debug, Error>, label: &str) {
    assert_eq!(res.unwrap_err().body.code, "path_outside_data_dir", "{label}");
}

#[cfg(windows)]
fn make_junction(link: &Path, target: &Path) {
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("run mklink /J");
    assert!(status.success(), "mklink /J {} {} failed", link.display(), target.display());
}

#[test]
fn relative_paths_resolve_against_the_data_dir() {
    let d = tmp("rel");
    let p = PathPolicy { data_dir: d.to_path_buf(), confine: false };
    assert_eq!(p.resolve("a/b.jpg").unwrap(), d.join("a/b.jpg"));
    assert!(p.resolve("  ").is_err());
}

#[test]
fn confine_rejects_escapes() {
    let root = tmp("confine");
    let data = root.join("data");
    write_file(&data.join("in/x.jpg"), b"x");
    write_file(&root.join("secret.jpg"), b"s");
    let p = PathPolicy { data_dir: data, confine: true };
    assert!(p.resolve("in/x.jpg").is_ok());
    assert_outside(p.resolve("../secret.jpg"), "rel escape");
    assert_outside(p.resolve(root.join("secret.jpg").to_str().unwrap()), "abs escape");
    assert_eq!(p.resolve("missing.jpg").unwrap_err().body.code, "path_not_found");
    assert_outside(p.expand_glob("../*.jpg"), "glob escape");
    assert_eq!(p.expand_glob("in/*.jpg").unwrap().len(), 1);
}

#[cfg(unix)]
#[test]
fn confine_resolves_symlinks() {
    let root = tmp("link");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    write_file(&root.join("secret.jpg"), b"s");
    std::os::unix::fs::symlink(root.join("secret.jpg"), data.join("link.jpg")).unwrap();
    assert_outside(PathPolicy { data_dir: data, confine: true }.resolve("link.jpg"), "symlink");
}

#[test]
fn glob_limit() {
    let d = tmp("glob");
    for i in 0..=MAX_BATCH {
        write_file(&d.join(format!("{i:04}.jpg")), b"x");
    }
    let p = PathPolicy { data_dir: d.to_path_buf(), confine: false };
    assert_eq!(p.expand_glob("*.jpg").unwrap_err().body.code, "too_many_inputs");
    assert_eq!(p.expand_glob("000*.jpg").unwrap().len(), 10);
}

#[test]
fn relative_glob_escapes_metacharacters_in_data_dir() {
    let root = tmp("glob-meta");
    write_file(&root.join("data 2/secret.png"), b"s");
    for name in ["data [v2]", "data [1"] {
        let dir = root.join(name);
        write_file(&dir.join("a.png"), b"x");
        for confine in [false, true] {
            let matched = PathPolicy { data_dir: dir.clone(), confine }.expand_glob("*.png").unwrap();
            assert_eq!((matched.len(), matched[0].file_name().and_then(|s| s.to_str())), (1, Some("a.png")));
            assert_eq!(
                std::fs::canonicalize(&matched[0]).unwrap(),
                std::fs::canonicalize(dir.join("a.png")).unwrap()
            );
        }
    }
    let plain = root.join("plain");
    let target = plain.join("sub").join("a.png");
    write_file(&target, b"x");
    let matched = PathPolicy { data_dir: plain.clone(), confine: false }.expand_glob("sub/*.png").unwrap();
    assert_eq!(
        (&matched[..], matched[0].to_string_lossy()),
        (&[target.clone()][..], target.to_string_lossy())
    );

    #[cfg(windows)]
    {
        let canon_plain = std::fs::canonicalize(&plain).unwrap();
        assert!(canon_plain.to_string_lossy().starts_with(r"\\?\"));
        let want_plain = canon_plain.join("sub").join("a.png");
        let p = PathPolicy { data_dir: canon_plain.clone(), confine: false };
        let matched = p.expand_glob("sub/*.png").unwrap();
        assert_eq!(
            (&matched[..], matched[0].to_string_lossy()),
            (&[want_plain.clone()][..], want_plain.to_string_lossy())
        );

        write_file(&plain.join("top.png"), b"x");
        assert_eq!(p.expand_glob("sub/../top.png").unwrap(), vec![canon_plain.join("top.png")]);
        assert_outside(
            PathPolicy { data_dir: canon_plain, confine: true }.expand_glob("../*.png"),
            "verbatim escape",
        );

        let canon_meta = std::fs::canonicalize(root.join("data [v2]")).unwrap();
        assert!(canon_meta.to_string_lossy().starts_with(r"\\?\"));
        let want_meta = canon_meta.join("a.png");
        let matched = PathPolicy { data_dir: canon_meta, confine: false }.expand_glob("*.png").unwrap();
        assert_eq!(
            (&matched[..], matched[0].to_string_lossy()),
            (&[want_meta.clone()][..], want_meta.to_string_lossy())
        );

        write_file(&root.join("MixedCase [v3]/sub/pic.png"), b"x");
        let wrong_case = root.join("mixedcase [v3]");
        for confine in [false, true] {
            let p = PathPolicy { data_dir: wrong_case.clone(), confine };
            assert_eq!(
                (p.expand_glob("sub/*.png").unwrap().len(), p.expand_glob("**/*.png").unwrap().len()),
                (1, 1)
            );
        }
    }
}

#[test]
fn resolve_for_batch_records_missing_inside_and_rejects_missing_outside() {
    let root = tmp("batch-resolve");
    let data = root.join("data");
    std::fs::create_dir_all(data.join("sub")).unwrap();
    write_file(&data.join("ok.png"), b"x");
    let p = PathPolicy { data_dir: data.clone(), confine: true };

    assert!(matches!(p.resolve_for_batch("ok.png").unwrap(), BatchPath::Ready(_)));
    for missing in ["missing.png", "sub/deep/missing.png"] {
        assert!(
            matches!(p.resolve_for_batch(missing).unwrap(), BatchPath::Missing(e) if e.body.code == "path_not_found")
        );
    }
    for bad in ["../outside_missing.png", root.join("outside_missing.png").to_str().unwrap()] {
        assert_outside(p.resolve_for_batch(bad).map(|_| ()), bad);
    }
    assert_eq!(p.resolve_for_batch("  ").err().unwrap().body.code, "invalid_arguments");

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join("outside_missing.png"), data.join("broken_out.png")).unwrap();
        assert_outside(p.resolve_for_batch("broken_out.png").map(|_| ()), "broken_out");
        let canon_p = PathPolicy { data_dir: std::fs::canonicalize(&data).unwrap(), confine: true };
        std::os::unix::fs::symlink(data.join("loop_b"), data.join("loop_a")).unwrap();
        std::os::unix::fs::symlink(data.join("loop_a"), data.join("loop_b")).unwrap();
        assert_outside(canon_p.resolve_for_batch("loop_a").map(|_| ()), "symlink loop");
    }

    #[cfg(windows)]
    {
        let (cased, outside, gone) =
            (root.join("MixedData"), root.join("outside"), root.join("gone_outside"));
        for d in [cased.join("sub"), outside.clone(), gone.clone()] {
            std::fs::create_dir_all(&d).unwrap();
        }
        make_junction(&cased.join("escape"), &outside);
        make_junction(&cased.join("broken_escape"), &gone);
        std::fs::remove_dir(&gone).unwrap();

        let wp = PathPolicy { data_dir: cased.clone(), confine: true };
        assert!(matches!(wp.resolve_for_batch("../mixeddata/missing.png").unwrap(), BatchPath::Missing(_)));
        let verbatim_cased = std::fs::canonicalize(&cased).unwrap();
        let vp = PathPolicy { data_dir: verbatim_cased.clone(), confine: true };
        let verbatim_escape = format!(r"{}\..\outside_missing.png", verbatim_cased.display());
        let verbatim_dot_escape = format!(r"{}\.\escape\missing.png", verbatim_cased.display());
        for (pol, path) in [
            (&wp, "sub/../escape/missing.png"),
            (&wp, "broken_escape/missing.png"),
            (&vp, "../outside_missing.png"),
            (&vp, r"..\outside_missing.png"),
            (&wp, verbatim_escape.as_str()),
            (&wp, verbatim_dot_escape.as_str()),
        ] {
            assert_outside(pol.resolve_for_batch(path).map(|_| ()), path);
        }
        let _ = (std::fs::remove_dir(cased.join("escape")), std::fs::remove_dir(cased.join("broken_escape")));
    }
}

#[test]
fn confined_glob_enforces_boundaries_before_enumeration() {
    let root = tmp("glob-boundary");
    let (data, outside) = (root.join("data"), root.join("outside"));
    std::fs::create_dir_all(&outside).unwrap();
    write_file(&data.join("sub/a.png"), b"x");
    let p = PathPolicy { data_dir: data.clone(), confine: true };

    let abs_out = format!("{}/*.nope", folo_api::json::path(&outside));
    let abs_missing = format!("{}/nonexistent/*.png", folo_api::json::path(&outside));
    for pat in [
        "../*.nope",
        "../outside/*.nope",
        "../nonexistent/*.png",
        "sub/../../outside/*.nope",
        "*/../../outside/*.nope",
        abs_out.as_str(),
        abs_missing.as_str(),
    ] {
        assert_outside(p.expand_glob(pat), pat);
    }

    write_file(&data.join("a.png"), b"x");
    write_file(&data.join("b.png"), b"x");
    assert!(p.expand_glob("a.png/../b.png").unwrap().is_empty());
    assert_outside(p.expand_glob("a.png/../../outside/*.png"), "file parent escape");
    assert!(
        p.expand_glob("*/../**/*.png")
            .unwrap()
            .iter()
            .any(|x| x.file_name().and_then(|s| s.to_str()) == Some("a.png"))
    );

    let meta_dir = root.join("data [v2]");
    write_file(&meta_dir.join("m.png"), b"x");
    let escaped_abs = format!("{}/data [[]v2[]]/*.png", folo_api::json::path(root.path()));
    assert_eq!(PathPolicy { data_dir: meta_dir, confine: true }.expand_glob(&escaped_abs).unwrap().len(), 1);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, data.join("escape_dir")).unwrap();
        for pat in ["**/*.nope", "*/*.nope", "**/"] {
            assert_outside(p.expand_glob(pat), pat);
        }
        std::fs::remove_file(data.join("escape_dir")).unwrap();

        std::os::unix::fs::symlink(outside.join("gone"), data.join("dangling_escape")).unwrap();
        for pat in ["**/*.nope", "**/"] {
            assert_outside(p.expand_glob(pat), pat);
        }
        std::fs::remove_file(data.join("dangling_escape")).unwrap();

        let alias_parent = root.join("alias_parent");
        std::os::unix::fs::symlink(root.path(), &alias_parent).unwrap();
        assert_eq!(
            p.expand_glob(&format!("{}/data/sub/*.png", folo_api::json::path(&alias_parent))).unwrap().len(),
            1
        );
    }
    #[cfg(windows)]
    {
        make_junction(&data.join("escape_dir"), &outside);
        for pat in ["**/*.nope", "*/*.nope", "**/"] {
            assert_outside(p.expand_glob(pat), pat);
        }
        let _ = std::fs::remove_dir(data.join("escape_dir"));

        let gone = root.join("gone_dir");
        std::fs::create_dir_all(&gone).unwrap();
        make_junction(&data.join("dangling_escape"), &gone);
        std::fs::remove_dir(&gone).unwrap();
        for pat in ["**/*.nope", "**/"] {
            assert_outside(p.expand_glob(pat), pat);
        }
        let _ = std::fs::remove_dir(data.join("dangling_escape"));

        let alias_parent = root.join("alias_parent");
        make_junction(&alias_parent, &data);
        assert_eq!(
            p.expand_glob(&format!("{}/sub/*.png", folo_api::json::path(&alias_parent))).unwrap().len(),
            1
        );
        let _ = std::fs::remove_dir(&alias_parent);

        for pat in ["/sub/*.png", r"\sub\*.png"] {
            assert_outside(p.expand_glob(pat), pat);
        }
    }
}

#[test]
fn glob_rejects_over_deep_patterns_and_embedded_globstar() {
    let root = tmp("glob-limits");
    let p = PathPolicy { data_dir: root.to_path_buf(), confine: false };
    let deep_parent = format!("{}*.png", "../".repeat(MAX_GLOB_SEGMENTS + 10));
    let deep_sub = format!("{}*.png", "a/".repeat(MAX_GLOB_SEGMENTS + 10));
    for pat in [deep_parent.as_str(), deep_sub.as_str(), "**.png", "a**b/*.png"] {
        assert_eq!(p.expand_glob(pat).unwrap_err().body.code, "invalid_arguments", "{pat}");
    }
}

#[test]
fn terminal_globstar_matches_files_identically_for_relative_and_absolute() {
    let root = tmp("glob-star");
    write_file(&root.join("sub/a.png"), b"x");
    write_file(&root.join("sub/nested/b.png"), b"x");
    let abs_pat = format!("{}/sub/**", folo_api::json::path(root.path()));
    for confine in [false, true] {
        let p = PathPolicy { data_dir: root.to_path_buf(), confine };
        let (rel, abs) = (p.expand_glob("sub/**").unwrap(), p.expand_glob(&abs_pat).unwrap());
        let canon =
            |v: Vec<PathBuf>| v.into_iter().map(|x| std::fs::canonicalize(x).unwrap()).collect::<Vec<_>>();
        assert_eq!((rel.len(), abs.len(), canon(rel)), (2, 2, canon(abs)));
    }
}

#[cfg(unix)]
#[test]
fn glob_cycle_and_alias_semantics() {
    let root = tmp("glob-cycle-alias");
    std::fs::create_dir_all(root.join("a/sub")).unwrap();
    write_file(&root.join("a/x.png"), b"x");
    std::os::unix::fs::symlink(root.join("a"), root.join("a/sub/loop")).unwrap();
    assert_eq!(
        PathPolicy { data_dir: root.to_path_buf(), confine: false }.expand_glob("a/**/*.png").unwrap().len(),
        1
    );

    let alias_dir = root.join("aliases");
    write_file(&alias_dir.join("orig.png"), b"x");
    std::os::unix::fs::symlink(alias_dir.join("orig.png"), alias_dir.join("dup.png")).unwrap();
    for confine in [false, true] {
        assert_eq!(
            PathPolicy { data_dir: alias_dir.clone(), confine }.expand_glob("*.png").unwrap().len(),
            2
        );
    }
}

#[cfg(unix)]
#[test]
fn relative_glob_works_under_traverse_only_parent_folder() {
    use std::os::unix::fs::PermissionsExt;
    let root = tmp("traverse-only");
    let parent = root.join("no_list");
    let data = parent.join("data [v1]");
    write_file(&data.join("a.png"), b"x");
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o111)).unwrap();
    let res = PathPolicy { data_dir: data, confine: true }.expand_glob("*.png");
    let _ = std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755));
    let matched = res.unwrap();
    assert_eq!((matched.len(), matched[0].file_name().and_then(|s| s.to_str())), (1, Some("a.png")));
}
