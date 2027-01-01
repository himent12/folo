#[cfg(windows)]
use super::resolve::resolve_dir;
use super::resolve::{could_alias_unicode, walk_components};
use super::*;
use folo_test_support::TestDir;

fn test_root(t: &TestDir) -> PathBuf {
    // The test directory's own ancestors may be linked (e.g. /tmp on macOS).
    #[cfg(windows)]
    {
        PathBuf::from(json::path(t.canonicalize().unwrap()))
    }
    #[cfg(not(windows))]
    {
        t.canonicalize().unwrap()
    }
}

#[cfg(windows)]
#[test]
fn missing_child_of_drive_root_uses_the_canonical_prefix() {
    let t = TestDir::new("predict-save-drive-root");
    let root = test_root(&t);
    let drive = root.ancestors().last().unwrap();
    // Only look up the unique name at the volume root. Never create it there.
    let mut child = root.file_name().unwrap().to_os_string();
    child.push("-missing");
    let path = drive.join(&child);
    assert!(!path.try_exists().unwrap());
    assert_eq!(resolve_dir(&path).unwrap(), drive.canonicalize().unwrap().join(&child));
    let (walked, barriers) = walk_components(PathBuf::new(), &path, true).unwrap();
    assert_eq!(walked, drive.canonicalize().unwrap().join(child));
    assert!(barriers.is_empty());
}

#[test]
fn shortcut_needs_a_clean_tree_and_relative_names() {
    let t = TestDir::new("predict-empty-tree");
    let root = test_root(&t);
    let out = root.join("out");
    let nested = out.join("new");
    let ordinary_root = root.components().all(|c| match c {
        Component::Normal(s) => ordinary(s),
        _ => true,
    });
    if ordinary_root {
        assert!(empty_tree(&nested));
    }
    assert!(!out.exists());
    fs::create_dir(&out).unwrap();
    if ordinary_root {
        assert!(empty_tree(&out));
    }
    #[cfg(unix)]
    {
        let link = root.join("linked");
        std::os::unix::fs::symlink(&out, &link).unwrap();
        assert!(!empty_tree(&link));
        assert!(!empty_tree(&link.join("new")));
    }
    assert!(!empty_tree(&out.join("missing/../other")));
    fs::write(out.join("existing"), []).unwrap();
    assert!(!empty_tree(&out));
    assert!(!empty_tree(&out.join("existing/subdir")));
    assert!(!ordinary(OsStr::new("trailing.")));
    assert!(!ordinary(OsStr::new("trailing ")));
    assert!(!ordinary(OsStr::new("SHORT~1")));
    #[cfg(windows)]
    assert!(!ordinary(OsStr::new("NUL.jpg")));
}

#[test]
fn names_and_formats_follow_selection_on_both_paths() {
    let t = TestDir::new("predict-save-names");
    let out = test_root(&t).join("out");
    let all = ["B.JPEG", "skipped.jpg", "b_2.jpg", "b.png", "b.BMP", "b.jpg", "b.PNG", "B.jpg", "last.png"]
        .map(|name| (t.join(name), PathBuf::from(name)));
    for (file, _) in &all {
        fs::write(file, []).unwrap();
    }
    for kind in 0..3 {
        if kind == 1 {
            fs::create_dir(&out).unwrap();
        }
        if kind == 2 {
            fs::write(out.join("unrelated"), []).unwrap();
        }
        let planned = plan(&out, &all, 2, 4, false).unwrap();
        let names = ["B.jpg", "b_2.jpg", "b_3.jpg", "b.png"].map(|n| out.join(n));
        assert_eq!(planned.iter().map(|d| &d.path).collect::<Vec<_>>(), names.iter().collect::<Vec<_>>());
        assert!(matches!(copy_format(&planned[0].path), ImageFormat::Jpeg(92)));
        assert!(matches!(copy_format(&planned[3].path), ImageFormat::Png));
        assert_eq!(out.exists(), kind != 0);
    }
}

#[cfg(unix)]
#[test]
fn separate_hard_link_can_be_replaced_even_with_a_dangling_input() {
    let t = TestDir::new("predict-save-hard-link");
    let src = t.join("a.png");
    let dangling = t.join("z.png");
    let out = t.join("out");
    fs::write(&src, b"original").unwrap();
    fs::create_dir(&out).unwrap();
    let copy = out.join("a.png");
    fs::hard_link(&src, &copy).unwrap();
    std::os::unix::fs::symlink("missing.png", &dangling).unwrap();
    let all = [(src, "a.png".into()), (dangling, "z.png".into())];
    let planned = plan(&out, &all, 1, 1, true).unwrap();
    assert_eq!(planned[0].output().unwrap(), copy);
}

#[test]
fn unexpected_entry_after_planning_is_not_a_free_name() {
    let t = TestDir::new("predict-save-appeared");
    let src = t.join("frame.png");
    fs::write(&src, []).unwrap();
    let out = t.join("out");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("prior"), []).unwrap();
    let names = plan(&out, &[(src, "frame.png".into())], 1, 1, false).unwrap();
    fs::write(out.join("frame.png"), b"other annotation").unwrap();
    assert_eq!(names[0].output().unwrap_err().code, "io_error");
}

#[cfg(unix)]
#[test]
fn unix_entry_identity_uses_the_lookup_result_and_distinguishes_hard_links() {
    let t = TestDir::new("predict-save-unix-entries");
    let stored = t.join("SAME_2.PNG");
    let requested = t.join("same_2.png");
    fs::write(&stored, b"input").unwrap();
    // Supply the metadata a case-folded volume would return for both
    // spellings. This also exercises the alias on case-sensitive CI hosts.
    let meta = fs::symlink_metadata(&stored).unwrap();
    let mut entries = UnixEntries::default();
    assert_eq!(entries.file(stored.clone(), &meta).unwrap(), stored);
    assert_eq!(entries.file(requested.clone(), &meta).unwrap(), stored);

    let other = t.join("other.png");
    fs::hard_link(&stored, &other).unwrap();
    let meta = fs::symlink_metadata(&stored).unwrap();
    let mut entries = UnixEntries::default();
    assert_eq!(entries.file(stored.clone(), &meta).unwrap(), stored);
    assert_eq!(entries.file(other.clone(), &meta).unwrap(), other);
    // No exact match and two stored names for one inode. Do not guess.
    assert!(entries.file(requested, &meta).is_err());
}

#[cfg(unix)]
#[test]
fn missing_children_share_the_existing_ancestor_identity() {
    use std::os::unix::fs::MetadataExt;
    let t = TestDir::new("predict-save-existing-prefix");
    let a = t.join("a");
    let b = t.join("b");
    fs::create_dir(&a).unwrap();
    fs::create_dir(&b).unwrap();
    let mut checked = Checked::default();
    // Simulate a bind mount without requiring mount privileges. The inode
    // observed at b is already known under the canonical path of a.
    let meta = fs::metadata(&b).unwrap();
    checked.unix.directories.insert((meta.dev(), meta.ino()), a.canonicalize().unwrap());
    assert!(matches!(checked.reserve(&a.join("new/img.png")), Ok(Reservation::Free(Check::Absent))));
    assert!(matches!(checked.reserve(&b.join("new/img.png")), Ok(Reservation::Taken)));
    assert!(matches!(checked.reserve(&b.join("new/img_2.png")), Ok(Reservation::Free(Check::Absent))));
    assert!(!a.join("new").exists() && !b.join("new").exists());
}

#[cfg(unix)]
#[test]
fn linked_roots_share_missing_children_and_cannot_hide_skipped_inputs() {
    use std::os::unix::fs::symlink;
    let t = TestDir::new("predict-save-aliases");
    let out = t.join("out");
    let shared = t.join("shared");
    fs::create_dir(&out).unwrap();
    fs::create_dir(&shared).unwrap();
    for name in ["a", "b"] {
        symlink(&shared, out.join(name)).unwrap();
    }
    let src = t.join("src.png");
    fs::write(&src, []).unwrap();
    let mut all = ["a/new/img.png", "b/new/img.png"].map(|rel| (src.clone(), PathBuf::from(rel))).to_vec();
    let planned = plan(&out, &all, 1, 2, false).unwrap();
    assert_eq!(planned[1].path, out.join("b/new/img_2.png"));
    assert!(!shared.join("new").exists());
    fs::create_dir(shared.join("new")).unwrap();
    let skipped = shared.join("new/img.png");
    fs::write(&skipped, b"protected").unwrap();
    all.push((skipped, "img.png".into()));
    for root in [out.clone(), out.join("missing/..")] {
        assert_eq!(plan(&root, &all, 1, 1, false).unwrap_err().code, "usage");
    }
}

#[cfg(unix)]
#[test]
fn native_names_survive_suffixes_and_non_utf8_save_roots() {
    use std::os::unix::ffi::OsStrExt;
    let t = TestDir::new("predict-save-native");
    let name = Path::new(OsStr::from_bytes(b"\xff.png"));
    let root = t.join(OsStr::from_bytes(b"save-\xfe"));
    let src = t.join(name);
    if fs::write(&src, []).is_err() {
        return;
    }
    let all = vec![(src, name.to_owned()); 2];
    let names = plan(&root, &all, 1, 2, false).unwrap();
    assert_eq!(names[0].path, root.join(name));
    assert_eq!(names[1].path, root.join(OsStr::from_bytes(b"\xff_2.png")));
    assert!(!root.exists());
}

#[test]
fn walk_components_resolves_relative_parent_dirs_and_barriers_from_canonical_base() {
    let t = TestDir::new("predict-save-walk-relative");
    let root = t.canonicalize().unwrap();
    let src_dir = root.join("in/a");
    let out_dir = root.join("out");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let target = Path::new("../..").join("out").join("t").join("..").join("same.png");
    let (resolved, barriers) = walk_components(src_dir.canonicalize().unwrap(), &target, true).unwrap();
    assert_eq!(resolved, out_dir.canonicalize().unwrap().join("same.png"));
    assert_eq!(barriers, vec![out_dir.canonicalize().unwrap().join("t")]);
}

#[test]
fn unicode_alias_check_matches_nfc_nfd_and_ascii_boundary_without_false_ascii_hits() {
    let nfc = Path::new("/out/a\u{00e9}.png");
    let nfd = Path::new("/out/ae\u{0301}.png");
    assert!(could_alias_unicode(nfc, nfd));
    assert!(could_alias_unicode(
        Path::new("/out/caf\u{00e9}/same.png"),
        Path::new("/out/cafe\u{0301}/same.png")
    ));
    assert!(could_alias_unicode(Path::new("/out/\u{212a}.png"), Path::new("/out/k.png")));
    assert!(could_alias_unicode(Path::new("/out/\u{017f}.png"), Path::new("/out/s.png")));
    assert!(!could_alias_unicode(nfc, Path::new("/out/plain.png")));
    assert!(!could_alias_unicode(nfc, Path::new("/out/ae\u{0301}.jpg")));
    assert!(!could_alias_unicode(nfc, Path::new("/out/ae\u{0301}")));
    assert!(!could_alias_unicode(nfc, Path::new("/other/ae\u{0301}.png")));

    // Exercise MissingSet symmetrically in both insertion/query directions.
    let mut set = MissingSet::default();
    set.insert(PathBuf::from("/out/s.png"), "ascii-s");
    assert_eq!(set.get(Path::new("/out/\u{017f}.png")), Some("ascii-s"));
    set.insert(PathBuf::from("/out/\u{212a}.png"), "kelvin");
    assert_eq!(set.get(Path::new("/out/k.png")), Some("kelvin"));
    set.insert(nfc.to_path_buf(), "nfc");
    assert_eq!(set.get(nfd), Some("nfc"));
}

#[test]
fn label_files_are_numbered_and_never_replace_the_labels_of_an_input() {
    let t = TestDir::new("predict-save-labels");
    let root = test_root(&t);
    for name in ["images/a.jpg", "images/a.png", "labels/a.txt", "flat/b.jpg", "flat/b.txt"] {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"original").unwrap();
    }
    let images = |names: &[&str]| -> Vec<(PathBuf, PathBuf)> {
        names.iter().map(|n| (root.join(n), Path::new(n).file_name().unwrap().into())).collect()
    };
    let both = images(&["images/a.jpg", "images/a.png"]);
    let planned =
        |dir: &str, images: &[(PathBuf, PathBuf)]| plan_labels(&root.join(dir), images, 1, 9, false);
    let paths: Vec<_> = planned("out/labels", &both).unwrap().iter().map(|d| d.path().to_owned()).collect();
    assert_eq!(paths, [root.join("out/labels/a.txt"), root.join("out/labels/a_2.txt")]);

    // `labels/a.txt` belongs to `images/a.jpg`, and `flat/b.txt` lies next to its image.
    for (dir, images) in [("labels", both), ("flat", images(&["flat/b.jpg"]))] {
        let e = planned(dir, &images).unwrap_err();
        assert_eq!(e.code, "usage", "{dir}");
        assert!(
            e.message.starts_with("--save-txt would overwrite the label file of the input image"),
            "{}",
            e.message
        );
    }

    // The same for a label that is a link to a file elsewhere, which does not have to exist.
    for (image, target) in [("flat/c.jpg", "b.txt"), ("flat/d.jpg", "missing.txt")] {
        if link_file(target, &root.join(image).with_extension("txt")) {
            fs::write(root.join(image), b"original").unwrap();
            assert_eq!(planned("flat", &images(&[image])).unwrap_err().code, "usage", "{image}");
        }
    }

    // Any output can lead to any file of the dataset: here the mask is a link to a file with the name of a label, and then
    // that file is a link too. To replace it would change the mask.
    for name in ["masks/a.png", "old/labels/a.txt"] {
        fs::create_dir_all(root.join(name).parent().unwrap()).unwrap();
    }
    let label = root.join("old/labels/a.txt");
    fs::write(&label, b"original").unwrap();
    let image = images(&["images/a.png"]);
    planned("old/labels", &image).unwrap();
    let keeps_mask = || {
        let e = planned("old/labels", &image).unwrap_err();
        assert!(
            e.message.starts_with("--save-txt would overwrite the mask of the input image"),
            "{}",
            e.message
        );
    };
    if link_file(&label, &root.join("masks/a.png")) {
        keeps_mask();
        fs::rename(&label, root.join("old/labels/original.png")).unwrap();
        assert!(link_file("original.png", &label));
        keeps_mask();
    }
}

/// Makes `link` lead to the file `target`. `false` on Windows without the privilege for it.
fn link_file(target: impl AsRef<Path>, link: &Path) -> bool {
    #[cfg(unix)]
    use std::os::unix::fs::symlink as symlink_file;
    #[cfg(windows)]
    use std::os::windows::fs::symlink_file;
    symlink_file(target, link).is_ok()
}

#[test]
fn depth_maps_are_numbered_and_no_output_replaces_the_map_or_mask_of_an_input() {
    let t = TestDir::new("predict-save-maps");
    let root = test_root(&t);
    let files =
        ["images/val/a.jpg", "images/val/a.png", "depths/val/a.png", "masks/val/a.png", "labels/val/a.txt"];
    for name in files {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"original").unwrap();
    }
    let images = ["a.jpg", "a.png"].map(|n| (root.join("images/val").join(n), PathBuf::from("val").join(n)));
    let planned = |dir: &str| plan_maps(&root.join(dir), &images, 1, 9, false);
    let paths: Vec<_> = planned("out/depths").unwrap().iter().map(|d| d.path().to_owned()).collect();
    assert_eq!(paths, ["a.png", "a_2.png"].map(|n| root.join("out/depths/val").join(n)));
    let pictures = |dir: &str| plan(&root.join(dir), &images, 1, 9, false);
    let paths: Vec<_> = pictures("out").unwrap().iter().map(|d| d.path().to_owned()).collect();
    assert_eq!(paths, ["a.jpg", "a.png"].map(|n| root.join("out/val").join(n)));
    for (dir, file) in [("depths", "depth map"), ("masks", "mask")] {
        for (flag, planned) in [("--save-maps", planned(dir)), ("--save", pictures(dir))] {
            let e = planned.unwrap_err();
            assert!(
                e.message.starts_with(&format!("{flag} would overwrite the {file} of the input image")),
                "{}",
                e.message
            );
        }
    }
}

#[test]
fn windows_device_names_are_recognized_with_any_extension() {
    for name in ["con", "NUL.txt", "Aux .png", "COM1", "lpt9.a.b", "COM²"] {
        assert!(is_windows_device_name(name), "{name}");
    }
    for name in ["", "console", "com", "com10", "coma", "a.con", "né"] {
        assert!(!is_windows_device_name(name), "{name}");
    }
}
