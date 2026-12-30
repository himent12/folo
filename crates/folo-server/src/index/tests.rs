use std::fs::{create_dir_all, remove_dir, write};

use super::*;
use folo_test_support::TestDir;

crate::util::delegate_methods! {
    fn tmp(tag: &str) -> TestDir => TestDir::new(&format!("index-{tag}"));
    fn first_boxes(idx: &Index) -> usize => idx.list_images(&ImageQuery { limit: 1, ..Default::default() }).images[0].boxes.len();
    fn build_auto(path: &Path) -> Index => Index::build(path.to_str().unwrap(), DatasetFormat::Auto, &[]).unwrap();
}

fn write_birds_dataset(ds: &Path) {
    create_dir_all(ds.join("train")).unwrap();
    write(ds.join("data.yaml"), "train: train\nnames: [bird]\n").unwrap();
    image::RgbImage::new(8, 8).save(ds.join("train/a.png")).unwrap();
    write(ds.join("train/a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
}

#[test]
fn store_writes_wait_briefly_for_a_held_file() {
    assert_eq!(STORE_RETRY, folo_nn::io::RenameRetry::BRIEF);
    assert!(STORE_RETRY.budget <= std::time::Duration::from_millis(250), "{STORE_RETRY:?}");
}

#[cfg(windows)]
#[test]
fn a_store_write_gives_up_on_a_file_another_program_holds() {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = tmp("held");
    let path = dir.join("run.json");
    write_atomic(&path, b"old").unwrap();
    let held = std::fs::OpenOptions::new().read(true).share_mode(1 | 2).open(&path).unwrap();
    let (done, result) = std::sync::mpsc::channel();
    let p = path.clone();
    let _ = std::thread::spawn(move || done.send(write_atomic(&p, b"new").is_err()));
    assert!(result.recv_timeout(std::time::Duration::from_secs(60)).expect("gave up within 60 s"));
    drop(held);
    assert_eq!(std::fs::read(&path).unwrap(), b"old");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn default_names_come_from_the_folder_and_are_numbered_when_taken() {
    let dir = tmp("names");
    let bccd = dir.join("bccd");
    create_dir_all(bccd.join("annotations")).unwrap();
    for f in ["annotations/instances_test.json", "data.yaml", "loose.json"] {
        write(bccd.join(f), "{}").unwrap();
    }
    let free = |_: &str| false;
    assert_eq!(
        (
            default_name(&bccd, free).as_str(),
            default_name(&bccd.join("annotations/instances_test.json"), free).as_str(),
            default_name(&bccd.join("data.yaml"), free).as_str(),
            default_name(&bccd.join("loose.json"), free).as_str(),
            default_name(&bccd, |n| ["bccd", "bccd-2"].contains(&n.to_lowercase().as_str())).as_str(),
        ),
        ("bccd", "bccd", "bccd", "loose", "bccd-3")
    );
}

#[test]
fn diagnostics_of_a_non_dataset_read_a_bounded_number_of_entries() {
    let dir = tmp("diagnose");
    for i in 0..40 {
        create_dir_all(dir.join(format!("sub{i:02}"))).unwrap();
        write(dir.join(format!("{i:02}.jpg")), b"x").unwrap();
    }
    create_dir_all(dir.join("sub39/set/images")).unwrap();
    write(dir.join("sub39/set/data.yaml"), "names: [x]\n").unwrap();
    assert!(images_under(&dir, 1000) == 40 && images_under(&dir, 10) < 10);
    assert!(dataset_below(&dir, 1000).is_some() && dataset_below(&dir, 10).is_none());
}

#[test]
fn looking_inside_a_folder_below_counts_against_the_budget() {
    let dir = tmp("diagnose-inside");
    create_dir_all(dir.join("a-junk")).unwrap();
    for i in 0..3000 {
        write(dir.join(format!("a-junk/{i:04}.txt")), b"").unwrap();
    }
    let set = dir.join("b-set");
    create_dir_all(set.join("images")).unwrap();
    write(set.join("coco128.yaml"), "path: .\ntrain: images\nnames: [x]\n").unwrap();
    assert_eq!(dataset_below(&dir, DIAGNOSE_ENTRIES), Some(set.clone()));
    assert_eq!(dataset_below(&dir, 1000), None);
    let mut budget = 1000;
    assert!(!looks_like_dataset(&dir.join("a-junk"), &mut budget) && budget == 0);
    std::fs::remove_file(set.join("coco128.yaml")).unwrap();
    create_dir_all(set.join("labels")).unwrap();
    assert!(looks_like_dataset(&set, &mut 100));
    let coco = dir.join("c-coco/annotations");
    create_dir_all(&coco).unwrap();
    write(coco.join("captions_val.json"), "{}").unwrap();
    assert!(!looks_like_dataset(coco.parent().unwrap(), &mut 100));
    write(coco.join("instances_val.json"), "{}").unwrap();
    assert!(looks_like_dataset(coco.parent().unwrap(), &mut 100));
}

#[cfg(unix)]
#[test]
fn a_fifo_named_like_a_yaml_never_holds_the_diagnostics_up() {
    let dir = tmp("diagnose-fifo");
    create_dir_all(dir.join("child")).unwrap();
    let fifo = dir.join("child/probe.yaml");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().expect("mkfifo runs").success());
    let (tx, rx) = std::sync::mpsc::channel();
    let (root, pipe) = (dir.to_path_buf(), fifo.clone());
    std::thread::spawn(move || {
        let _ = tx.send((
            dataset_below(&root, DIAGNOSE_ENTRIES),
            yaml_has_train(&pipe),
            open_without_waiting(&pipe).is_ok(),
        ));
    });
    let res = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("the FIFO held the probe up");
    assert_eq!(res, (None, false, O_NONBLOCK.is_some()));
}

#[test]
fn requested_paths_lose_quotes_and_must_be_absolute() {
    let dir = tmp("requested");
    let p = dir.to_str().unwrap();
    for raw in [p.to_string(), format!("\"{p}\""), format!("  '{p}' "), format!("\" {p}\"\n")] {
        assert_eq!(requested_path(&raw).unwrap(), p, "{raw:?}");
    }
    for raw in ["bccd", "\"data/x\"", "  ", "\"\""] {
        let e = requested_path(raw).unwrap_err();
        assert_eq!((e.status, e.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"), "{raw:?}");
    }
    assert_eq!(requested_path("bccd").unwrap_err().body.message, "'bccd' is not a full path");
}

#[test]
fn build_list_and_fingerprint() {
    let dir = tmp("build");
    for s in ["train", "val"] {
        create_dir_all(dir.join("images").join(s)).unwrap();
        create_dir_all(dir.join("labels").join(s)).unwrap();
    }
    write(dir.join("data.yaml"), "train: images/train\nval: images/val\nnames: [cat, dog]\n").unwrap();
    let img = image::RgbImage::from_pixel(40, 20, image::Rgb([200, 10, 10]));
    img.save(dir.join("images/train/a.png")).unwrap();
    img.save(dir.join("images/val/b.png")).unwrap();
    write(dir.join("labels/train/a.txt"), "1 0.5 0.5 0.5 0.5\n0 0.995 0.5 0.02 0.2\n").unwrap();
    let idx = build_auto(&dir);
    assert_eq!(
        (idx.classes.as_slice(), idx.splits),
        (&["cat".into(), "dog".into()][..], Splits { train: 1, val: 1, test: 0 })
    );
    assert_eq!((idx.stats.class_counts.as_slice(), idx.stats.empty_images), ([1, 1].as_slice(), 1));
    let page = idx.list_images(&ImageQuery { limit: 10, ..Default::default() });
    assert_eq!(
        (page.total, page.images[0].file.as_str(), page.images[0].width, page.images[0].boxes[0].x1),
        (2, "images/train/a.png", 40, 10.0)
    );
    let edge = page.images[0].boxes[1];
    assert!(edge.x1 < edge.x2 && edge.x2 == 40.0, "{edge:?}");
    assert!(
        idx.list_images(&ImageQuery { limit: 10, class: Some(1), ..Default::default() }).total == 1
            && idx.is_fresh()
            && idx.at("01").is_err()
            && idx.at("2").is_err()
    );

    let cache = dir.join("cache");
    let path = idx.image_path("0").unwrap();
    let th = read_image(&path, Some(10), Some(&cache)).unwrap();
    let decoded = image::load_from_memory(&th.bytes).unwrap();
    assert_eq!((decoded.width(), decoded.height(), std::fs::read_dir(&cache).unwrap().count()), (10, 5, 1));
    assert_eq!(read_image(&path, Some(10), Some(&cache)).unwrap().bytes, th.bytes);
    assert!(!read_image(&path, Some(4096), None).unwrap().bytes.is_empty());

    write(dir.join("labels/train/a.txt"), "1 0.5 0.5 0.5 0.5\n").unwrap();
    assert!(!idx.is_fresh());
}

#[test]
fn label_mirror_creation_removal_and_dotdot_invalidate_the_index() {
    let dir = tmp("mirror");
    let ds = dir.join("images/birds");
    write_birds_dataset(&ds);
    create_dir_all(dir.join("labels/birds")).unwrap();
    let idx = build_auto(&ds);
    assert!(first_boxes(&idx) == 0 && idx.is_fresh());
    remove_dir(dir.join("labels/birds")).unwrap();
    assert!(!idx.is_fresh());

    let idx2 = build_auto(&ds);
    assert!(first_boxes(&idx2) == 1 && idx2.is_fresh());
    create_dir_all(dir.join("labels/birds")).unwrap();
    assert!(!idx2.is_fresh() && first_boxes(&build_auto(&ds)) == 0);

    remove_dir(dir.join("labels/birds")).unwrap();
    create_dir_all(dir.join("images/images")).unwrap();
    let spelled = dir.join("images").join("images").join("..").join("birds");
    let idx3 = build_auto(&spelled);
    assert!(first_boxes(&idx3) == 1 && idx3.image_path("0").unwrap().is_file() && idx3.is_fresh());
    create_dir_all(dir.join("labels/birds")).unwrap();
    assert!(!idx3.is_fresh() && first_boxes(&build_auto(&spelled)) == 0);
}

#[test]
fn resolve_dotdot_preserves_root_and_leading_relative_parents() {
    assert_eq!(resolve_dotdot(Path::new("../../a/b/../c")), PathBuf::from("../../a/c"));
    let (inp, exp) = if cfg!(windows) { (r"C:\..\a", r"C:\a") } else { ("/../a", "/a") };
    assert_eq!(resolve_dotdot(Path::new(inp)), PathBuf::from(exp));
}

#[cfg(unix)]
#[test]
fn symlinked_yaml_folder_tracks_label_mirror_and_resolves_images() {
    let dir = tmp("mirror-symlink-yaml");
    let release = dir.join("releases/v7");
    create_dir_all(release.join("images/birds/train")).unwrap();
    create_dir_all(release.join("meta")).unwrap();
    create_dir_all(dir.join("work")).unwrap();
    image::RgbImage::new(8, 8).save(release.join("images/birds/train/a.png")).unwrap();
    write(release.join("images/birds/train/a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    write(release.join("meta/data.yaml"), "path: ../images/birds\ntrain: train\nnames: [bird]\n").unwrap();
    std::os::unix::fs::symlink(release.join("meta"), dir.join("work/current")).unwrap();

    let yaml = dir.join("work/current/data.yaml");
    let idx = build_auto(&yaml);
    assert_eq!(first_boxes(&idx), 1);
    assert!(idx.image_path("0").unwrap().is_file() && idx.is_fresh());

    create_dir_all(release.join("labels/birds")).unwrap();
    assert!(!idx.is_fresh());
    let idx2 = build_auto(&yaml);
    assert_eq!(first_boxes(&idx2), 0);
    remove_dir(release.join("labels/birds")).unwrap();
    assert!(!idx2.is_fresh());

    let via_parent = dir.join("work/current").join("..").join("meta").join("data.yaml");
    preflight(via_parent.to_str().unwrap(), DatasetFormat::Auto).unwrap();
    assert!(!reads(via_parent.to_str().unwrap(), DatasetFormat::Auto).unwrap().is_empty());
    assert_eq!(build_auto(&via_parent).images.len(), 1);
}

#[test]
fn errors_map_to_api_codes() {
    let dir = tmp("errors");
    let code = |p: &Path| Index::build(p.to_str().unwrap(), DatasetFormat::Auto, &[]).unwrap_err().body.code;
    assert_eq!((code(&dir.join("nope")).as_str(), code(&dir).as_str()), ("path_not_found", "unknown_format"));
    write(dir.join("data.yaml"), "train: images\nnc: 2\nnames: [a]\n").unwrap();
    assert_eq!(code(&dir), "invalid_dataset");
}

#[test]
fn list_images_slices_splits_and_filters_in_a_single_pass() {
    let img = |file: &str, split: Split, classes: &[u32]| IndexImage {
        file: file.into(),
        split,
        width: 10,
        height: 10,
        boxes: classes.iter().map(|&c| BBox { class: c, x1: 0.0, y1: 0.0, x2: 5.0, y2: 5.0 }).collect(),
    };
    let make = |images: Vec<IndexImage>, splits: Splits| Index {
        version: INDEX_VERSION,
        fingerprint: Fingerprint::default(),
        watched: Vec::new(),
        excluded: Vec::new(),
        base: PathBuf::new(),
        root: PathBuf::new(),
        format: DatasetFormat::Yolo,
        classes: vec!["cat".into(), "dog".into()],
        splits,
        stats: DatasetStats {
            boxes: 0,
            empty_images: 0,
            broken_labels: 0,
            class_counts: vec![0, 0],
            box_size_hist: Histogram { edges: Vec::new(), counts: Vec::new() },
            boxes_per_image_hist: Histogram { edges: Vec::new(), counts: Vec::new() },
        },
        images,
        issues: Vec::new(),
    };
    fn ids(p: &ImagePage) -> Vec<&str> {
        p.images.iter().map(|i| i.id.as_str()).collect()
    }
    fn id_files(p: &ImagePage) -> Vec<(&str, &str)> {
        p.images.iter().map(|i| (i.id.as_str(), i.file.as_str())).collect()
    }

    let idx = make(
        vec![
            img("t0.jpg", Split::Train, &[0]),
            img("t1.jpg", Split::Train, &[1]),
            img("t2.jpg", Split::Train, &[0, 1]),
            img("v0.jpg", Split::Val, &[1]),
            img("v1.jpg", Split::Val, &[0]),
            img("x0.jpg", Split::Test, &[0]),
        ],
        Splits { train: 3, val: 2, test: 1 },
    );
    let val = idx.list_images(&ImageQuery { split: Some(Split::Val), limit: 10, ..Default::default() });
    assert_eq!((val.total, id_files(&val)), (2, vec![("3", "v0.jpg"), ("4", "v1.jpg")]));
    let test = idx.list_images(&ImageQuery { split: Some(Split::Test), limit: 10, ..Default::default() });
    assert_eq!((test.total, test.images[0].id.as_str()), (1, "5"));
    let mid = idx.list_images(&ImageQuery { offset: 2, limit: 2, ..Default::default() });
    assert_eq!((mid.total, ids(&mid)), (6, vec!["2", "3"]));
    let past = idx.list_images(&ImageQuery {
        split: Some(Split::Train),
        offset: u64::MAX,
        limit: u64::MAX,
        class: None,
    });
    assert_eq!((past.total, past.images.len()), (3, 0));
    let t0 = idx.list_images(&ImageQuery { split: Some(Split::Train), offset: 1, limit: 1, class: Some(0) });
    assert_eq!((t0.total, ids(&t0)), (2, vec!["2"]));
    let c1 = idx.list_images(&ImageQuery { limit: 2, class: Some(1), ..Default::default() });
    assert_eq!((c1.total, ids(&c1)), (3, vec!["1", "2"]));

    let interleaved = make(
        vec![
            img("v0.jpg", Split::Val, &[0]),
            img("t0.jpg", Split::Train, &[0]),
            img("v1.jpg", Split::Val, &[1]),
        ],
        Splits { train: 1, val: 2, test: 0 },
    );
    let page =
        interleaved.list_images(&ImageQuery { split: Some(Split::Val), limit: 10, ..Default::default() });
    assert_eq!((page.total, id_files(&page)), (2, vec![("0", "v0.jpg"), ("2", "v1.jpg")]));
}

/// The definition of [`Fingerprint`], one path at a time. Cached indexes hold these hashes, so the parallel walk must
/// give the same ones.
fn serial_fingerprint(dirs: &[PathBuf], exclude: &[PathBuf]) -> Fingerprint {
    fn walk(
        root: &Path,
        cur: &Path,
        ex: &[PathBuf],
        seen: &mut HashSet<PathBuf>,
        out: &mut (Vec<u8>, u64, u64),
    ) {
        if excluded(cur, ex) {
            return;
        }
        let rel = cur.strip_prefix(root).unwrap_or(cur).to_string_lossy().into_owned();
        match std::fs::metadata(cur) {
            Ok(md) if md.is_dir() => {
                out.0.extend_from_slice(rel.as_bytes());
                out.0.push(b'/');
                if !seen.insert(std::fs::canonicalize(cur).unwrap()) {
                    return;
                }
                let mut names: Vec<_> =
                    std::fs::read_dir(cur).unwrap().map(|e| e.unwrap().file_name()).collect();
                names.sort();
                for n in names {
                    walk(root, &cur.join(n), ex, seen, out);
                }
            }
            Ok(md) if md.is_file() => {
                out.0.extend_from_slice(rel.as_bytes());
                out.0.extend_from_slice(&md.len().to_le_bytes());
                out.0.extend_from_slice(&mtime_nanos(&md).to_le_bytes());
                (out.1, out.2) = (out.1 + 1, out.2 + md.len());
            }
            Ok(_) => {}
            Err(_) => {
                out.0.extend_from_slice(rel.as_bytes());
                out.0.push(b'!');
                out.0.push(u8::from(std::fs::symlink_metadata(cur).is_ok()));
                if let Ok(to) = std::fs::read_link(cur) {
                    out.0.extend_from_slice(to.to_string_lossy().as_bytes());
                }
                out.0.push(0);
            }
        }
    }
    let mut out = (Vec::new(), 0, 0);
    for dir in dirs {
        out.0.extend_from_slice(dir.to_string_lossy().as_bytes());
        out.0.push(u8::from(dir.exists()));
        walk(dir, dir, exclude, &mut HashSet::new(), &mut out);
    }
    Fingerprint { files: out.1, bytes: out.2, hash: format!("{:016x}", fnv1a(&out.0)) }
}

/// Folders below, at and above [`PROBE_PAR_MIN`], nested and empty ones, excluded files and (where the system lets
/// this user make them) a dangling link and a link back to the root.
fn fingerprint_tree(root: &Path) -> Vec<PathBuf> {
    for (dir, n) in [
        ("few", 3),
        ("edge-1", PROBE_PAR_MIN - 1),
        ("edge", PROBE_PAR_MIN),
        ("many", 5 * PROBE_PAR_MIN + 7),
        ("many/zz-nested", PROBE_PAR_MIN + 1),
        ("empty", 0),
    ] {
        create_dir_all(root.join(dir)).unwrap();
        for i in 0..n {
            write(root.join(dir).join(format!("{i:04} \u{e9}.txt")), "x".repeat(i % 13)).unwrap();
        }
    }
    write(root.join("many/cache.json"), "skipped").unwrap();
    write(root.join("many/.cache.json.17.tmp"), "skipped too").unwrap();
    #[cfg(unix)]
    use std::os::unix::fs::{symlink as symlink_dir, symlink as symlink_file};
    #[cfg(windows)]
    use std::os::windows::fs::{symlink_dir, symlink_file};
    for made in [
        symlink_file(root.join("nowhere"), root.join("many/0100-dangling")),
        symlink_dir(root, root.join("many/0101-loop")),
    ] {
        if let Err(e) = made {
            eprintln!("note: fingerprints are tested without a symlink, which this user cannot make: {e}");
        }
    }
    vec![root.join("many/cache.json"), root.join("edge")]
}

#[test]
fn parallel_fingerprints_equal_the_serial_definition() {
    let dir = tmp("fingerprint-parity");
    let root = dir.join("data");
    let exclude = fingerprint_tree(&root);
    let lists = [
        vec![root.clone()],
        vec![root.join("many"), root.join("few"), root.join("missing"), root.join("empty")],
        vec![root.join("few/0001 \u{e9}.txt")],
        vec![],
    ];
    let pools = [1, 2, 8].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    for dirs in &lists {
        for ex in [&[][..], &exclude] {
            let want = serial_fingerprint(dirs, ex);
            assert_eq!(Fingerprint::of(dirs, ex), want, "{dirs:?} without {ex:?}");
            for pool in &pools {
                // The last batch of a folder may be too small for the pool, or hold a single entry.
                for batch in [1, PROBE_PAR_MIN, 2 * PROBE_PAR_MIN + 3, PROBE_BATCH] {
                    let threads = pool.current_num_threads();
                    let got = Fingerprint::on(dirs, ex, Some(pool), batch);
                    assert_eq!(got, want, "{dirs:?} without {ex:?}: {threads} threads, batches of {batch}");
                }
            }
        }
    }
    assert_ne!(Fingerprint::of(&lists[0], &[]), Fingerprint::of(&lists[0], &exclude));

    // Many requests may be due at once, for this dataset and for others.
    let want = Fingerprint::of(&lists[0], &exclude);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| (0..5).for_each(|_| assert_eq!(Fingerprint::of(&lists[0], &exclude), want)));
        }
    });
}

#[test]
fn fingerprints_see_every_kind_of_change_in_a_large_folder() {
    let dir = tmp("fingerprint-changes");
    let root = dir.join("data");
    fingerprint_tree(&root);
    let of = || Fingerprint::of(std::slice::from_ref(&root), &[]);
    let file = root.join("many").join(format!("{:04} \u{e9}.txt", 4 * PROBE_PAR_MIN));
    let mut last = of();
    let mut changed = |what: &str| {
        let now = of();
        assert_ne!(now, last, "{what}");
        last = now;
    };
    write(&file, "a longer text than before").unwrap();
    changed("size");
    let past = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
    std::fs::File::options().write(true).open(&file).unwrap().set_modified(past).unwrap();
    changed("mtime");
    std::fs::rename(&file, root.join("many/renamed.txt")).unwrap();
    changed("name");
    std::fs::remove_file(root.join("many/renamed.txt")).unwrap();
    changed("removal");
    create_dir_all(root.join("many/new")).unwrap();
    changed("folder");
    assert_eq!(of(), last);
}
