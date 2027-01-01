//! `folo_data::disk_cache`: entries are used only when they are whole and up to date, and stay within the size limit.

use super::common::loader::{loader_cfg, permissive};
use super::common::{TempDir, write_yolo_encoded};
use folo_data::augment::resize_long_side;
use folo_data::disk_cache::{CachedDataset, DiskCacheOptions, DiskImageCache};
use folo_data::{
    AugmentConfig, DataLoader, Dataset, Image, ImageFormat, Rng, Sample, Split, encode, open, read_image,
};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

/// Bytes an entry takes besides its pixels.
const HEADER: u64 = 80;

fn noise(w: u32, h: u32, seed: u64) -> Image {
    let mut rng = Rng::new(seed);
    Image { width: w, height: h, data: (0..w * h * 3).map(|_| rng.below(256) as u8).collect() }
}

/// Sets the modification time to `hours` ago. The cache does not store files that have just changed.
fn age(path: &Path, hours: u64) {
    let time = SystemTime::now() - Duration::from_secs(3600 * hours);
    File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

/// Writes `count` random images of one size, last changed a day ago.
fn sources(dir: &TempDir, count: u64, (w, h): (u32, u32)) -> Vec<PathBuf> {
    let write = |i| {
        let path = dir.join(format!("{i}.png"));
        fs::write(&path, encode(&noise(w, h, i), ImageFormat::Png).unwrap()).unwrap();
        age(&path, 24);
        path
    };
    (0..count).map(write).collect()
}

fn cache(dir: &TempDir, max_side: Option<u32>, max_bytes: Option<u64>) -> DiskImageCache {
    let options = DiskCacheOptions { max_side, max_bytes, ..Default::default() };
    DiskImageCache::open(dir.join("cache"), options).unwrap()
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    files
}

/// Reads `path` through the cache, checks the pixels, and says whether it was a hit.
#[track_caller]
fn is_hit(cache: &DiskImageCache, path: &Path) -> bool {
    let before = cache.stats();
    let got = cache.get_or_decode(path).unwrap();
    let want = read_image(path).unwrap();
    assert_eq!(got.orig_size, [want.width, want.height]);
    assert!(got.image == want, "the pixels of {} differ", path.display());
    let after = cache.stats();
    assert_eq!(after.hits + after.misses, before.hits + before.misses + 1);
    after.hits > before.hits
}

#[test]
fn an_image_is_decoded_once_and_read_back_by_later_runs() {
    let dir = TempDir::new("disk-cache-hit");
    let paths = sources(&dir, 2, (31, 17));
    let first = cache(&dir, None, None);
    assert!(!is_hit(&first, &paths[0]) && is_hit(&first, &paths[0]));
    // Another spelling of the same path is the same image, and another image is not.
    assert!(is_hit(&first, &dir.join(".").join("0.png")));
    assert!(!is_hit(&first, &paths[1]));
    let stats = first.stats();
    assert_eq!((stats.hits, stats.misses, stats.stored, stats.entries), (2, 2, 2, 2));
    assert_eq!(stats.bytes, 2 * (HEADER + 31 * 17 * 3));
    assert_eq!(files(first.dir()).iter().map(|f| f.metadata().unwrap().len()).sum::<u64>(), stats.bytes);

    let later = cache(&dir, None, None);
    assert_eq!((later.stats().entries, later.stats().bytes), (2, stats.bytes));
    assert!(is_hit(&later, &paths[0]) && is_hit(&later, &paths[1]));
}

/// On Unix `link/../a.png` is next to the folder that `link` leads to, not next to `link`.
#[cfg(unix)]
#[test]
fn a_path_through_a_symlink_is_the_file_it_opens() {
    let dir = TempDir::new("disk-cache-symlink");
    fs::create_dir_all(dir.join("other/folder")).unwrap();
    std::os::unix::fs::symlink(dir.join("other/folder"), dir.join("link")).unwrap();
    let time = SystemTime::now() - Duration::from_secs(3600);
    // The same length and time, so that only the path tells them apart.
    for (seed, name) in ["a.png", "other/a.png"].into_iter().enumerate() {
        let mut png = encode(&noise(12, 12, seed as u64), ImageFormat::Png).unwrap();
        png.resize(2000, 0);
        fs::write(dir.join(name), png).unwrap();
        File::options().write(true).open(dir.join(name)).unwrap().set_modified(time).unwrap();
    }
    let cache = cache(&dir, None, None);
    let [near, far] = ["a.png", "link/../a.png"].map(|name| dir.join(name));
    assert_ne!(read_image(&near).unwrap(), read_image(&far).unwrap());
    assert!(!is_hit(&cache, &near) && !is_hit(&cache, &far));
    assert!(is_hit(&cache, &near) && is_hit(&cache, &far));
}

#[test]
fn large_images_are_shrunk_as_the_loader_shrinks_them() {
    let dir = TempDir::new("disk-cache-side");
    let paths = [sources(&dir, 1, (90, 41))[0].clone(), dir.join("small.png")];
    fs::write(&paths[1], encode(&noise(40, 25, 9), ImageFormat::Png).unwrap()).unwrap();
    age(&paths[1], 24);
    let cache = cache(&dir, Some(64), None);
    for _ in 0..2 {
        let large = cache.get_or_decode(&paths[0]).unwrap();
        let image = read_image(&paths[0]).unwrap();
        let want = resize_long_side(Sample { image, boxes: Vec::new(), weights: None }, 64).image;
        assert!((large.image.width, large.image.height) == (64, 29) && large.image == want);
        assert_eq!(large.orig_size, [90, 41]);
        let small = cache.get_or_decode(&paths[1]).unwrap();
        assert!(small.image == read_image(&paths[1]).unwrap() && small.orig_size == [40, 25]);
    }
    assert_eq!((cache.stats().hits, cache.stats().misses), (2, 2));
    let zero = DiskCacheOptions { max_side: Some(0), ..Default::default() };
    assert!(DiskImageCache::open(dir.join("zero"), zero).unwrap_err().to_string().contains("max_side"));
}

#[test]
fn a_changed_source_replaces_the_entry_and_each_side_has_its_own() {
    let dir = TempDir::new("disk-cache-stale");
    let path = dir.join("a.png");
    // Bytes after the end of a PNG do not matter, so a file can have any length.
    let write = |len, seed, hours| {
        let mut png = encode(&noise(20, 20, seed), ImageFormat::Png).unwrap();
        png.resize(len, 0);
        fs::write(&path, png).unwrap();
        age(&path, hours);
    };
    let full = cache(&dir, None, None);
    write(3000, 1, 48);
    assert!(!is_hit(&full, &path) && is_hit(&full, &path));
    // Only the time tells this one apart.
    write(3000, 2, 24);
    assert!(!is_hit(&full, &path) && is_hit(&full, &path));
    // And here only the length.
    let time = path.metadata().unwrap().modified().unwrap();
    write(3001, 3, 0);
    File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
    assert!(!is_hit(&full, &path) && is_hit(&full, &path));

    let small = cache(&dir, Some(12), None);
    assert_eq!(small.get_or_decode(&path).unwrap().image.width, 12);
    assert_eq!((small.stats().misses, small.stats().entries), (1, 2));
    assert!(is_hit(&full, &path));
    assert_eq!(small.get_or_decode(&path).unwrap().image.width, 12);
    let bytes = [HEADER + 20 * 20 * 3, HEADER + 12 * 12 * 3];
    assert_eq!((small.stats().hits, small.stats().bytes), (1, bytes[0] + bytes[1]));
    // Both are of the old file now.
    write(3002, 4, 12);
    assert!(!is_hit(&full, &path));
    assert_eq!(small.get_or_decode(&path).unwrap().image.width, 12);
    assert_eq!((small.stats().misses, small.stats().entries, files(small.dir()).len()), (2, 2, 2));
}

#[test]
fn a_damaged_entry_is_never_used() {
    let dir = TempDir::new("disk-cache-damage");
    let path = sources(&dir, 1, (23, 11))[0].clone();
    let cache = cache(&dir, None, None);
    assert!(!is_hit(&cache, &path));
    let entry = files(cache.dir())[0].clone();
    let good = fs::read(&entry).unwrap();
    // One flipped bit in each field, in the first and last pixel, and in between.
    let mut damaged: Vec<Vec<u8>> =
        [0, 8, 12, 16, 24, 32, 48, 51, 52, 56, 60, 64, 79, 80, 400, good.len() - 1]
            .map(|at| {
                let mut bytes = good.clone();
                bytes[at] ^= 0x80;
                bytes
            })
            .into();
    damaged.extend([0, 7, 79, 80, good.len() - 1].map(|len| good[..len].to_vec()));
    damaged.push([&good[..], &[0]].concat());
    // Width and height exchanged, and pixels lost to zeros, keep the length.
    damaged.push([&good[..48], &good[52..56], &good[48..52], &good[56..]].concat());
    damaged.push([&good[..200], &vec![0; good.len() - 200]].concat());
    for (i, bytes) in damaged.iter().enumerate() {
        fs::write(&entry, bytes).unwrap();
        assert!(!is_hit(&cache, &path), "damage {i}");
        assert!(fs::read(&entry).unwrap() == good, "damage {i} was not repaired");
        assert!(is_hit(&cache, &path));
    }
    fs::remove_file(&entry).unwrap();
    assert!(!is_hit(&cache, &path) && is_hit(&cache, &path));
    assert_eq!((cache.stats().entries, cache.stats().bytes), (1, good.len() as u64));
}

#[test]
fn what_cannot_be_stored_is_still_decoded() {
    let dir = TempDir::new("disk-cache-refuse");
    let paths = sources(&dir, 2, (8, 8));
    let cache = cache(&dir, None, None);
    // It may change again without another length or time.
    File::options().write(true).open(&paths[0]).unwrap().set_modified(SystemTime::now()).unwrap();
    assert!(!is_hit(&cache, &paths[0]) && !is_hit(&cache, &paths[0]));
    assert_eq!((cache.stats().entries, cache.stats().write_errors), (0, 0));

    fs::write(dir.join("broken.png"), b"not an image").unwrap();
    age(&dir.join("broken.png"), 24);
    assert!(cache.get_or_decode(&dir.join("broken.png")).is_err());
    assert!(cache.get_or_decode(&dir.join("absent.png")).is_err());
    assert_eq!((cache.stats().entries, cache.stats().stored), (0, 0));

    fs::remove_dir(cache.dir()).unwrap();
    assert!(!is_hit(&cache, &paths[1]));
    let stats = cache.stats();
    assert_eq!((stats.write_errors, stats.stored, stats.entries, stats.bytes), (1, 0, 0, 0));
}

#[test]
fn the_size_limit_holds_and_entries_in_use_stay() {
    let dir = TempDir::new("disk-cache-limit");
    let paths = sources(&dir, 6, (16, 16));
    let entry = HEADER + 16 * 16 * 3;
    let hits = |cache: &DiskImageCache, of: &[usize]| {
        of.iter().map(|&i| is_hit(cache, &paths[i])).collect::<Vec<_>>()
    };
    let first = cache(&dir, None, Some(3 * entry + 5));
    // Three fit. The others are decoded in every epoch, and do not push out what is there.
    assert_eq!(hits(&first, &[0, 1, 2, 3, 4]), [false; 5]);
    assert_eq!(hits(&first, &[0, 1, 2, 3, 4]), [true, true, true, false, false]);
    let stats = first.stats();
    assert_eq!((stats.stored, stats.evicted, stats.entries, stats.bytes), (3, 0, 3, 3 * entry));

    // A later run makes room with the oldest entry it has not used: 1, because 0 was read.
    for (i, file) in files(first.dir()).iter().enumerate() {
        let of = (0..3).find(|&k| read_image(&paths[k]).unwrap().data == fs::read(file).unwrap()[80..]);
        age(file, 10 - of.unwrap_or_else(|| panic!("entry {i} holds none of the images")) as u64);
    }
    let later = cache(&dir, None, Some(3 * entry));
    assert_eq!(hits(&later, &[0, 5]), [true, false]);
    assert_eq!(hits(&later, &[0, 5, 2, 1]), [true, true, true, false]);
    let stats = later.stats();
    assert_eq!((stats.stored, stats.evicted, stats.entries, stats.bytes), (1, 1, 3, 3 * entry));

    // A lower limit removes entries at once, and an image above it is not stored.
    assert_eq!(cache(&dir, None, Some(entry)).stats().bytes, entry);
    let tiny = cache(&dir, None, Some(entry - 1));
    assert_eq!((tiny.stats().entries, hits(&tiny, &[0, 0])), (0, vec![false, false]));
    assert!(files(tiny.dir()).is_empty());
}

#[test]
fn old_entries_are_deleted_when_the_cache_is_opened() {
    let dir = TempDir::new("disk-cache-age");
    let paths = sources(&dir, 2, (12, 12));
    let first = cache(&dir, None, None);
    paths.iter().for_each(|p| assert!(!is_hit(&first, p)));
    age(&files(first.dir())[0], 24 * 10 + 1);
    let open = |days| {
        let options = DiskCacheOptions { max_age_days: Some(days), ..Default::default() };
        DiskImageCache::open(first.dir(), options).unwrap()
    };
    assert_eq!(open(11).stats().entries, 2);
    let later = open(10);
    assert_eq!((later.stats().entries, files(later.dir()).len()), (1, 1));
    assert_eq!(paths.iter().filter(|p| is_hit(&later, p)).count(), 1);
    assert_eq!(later.stats().entries, 2);
}

#[test]
fn threads_and_caches_share_a_folder() {
    let dir = TempDir::new("disk-cache-shared");
    let paths = sources(&dir, 4, (40, 30));
    let want: Vec<Image> = paths.iter().map(|p| read_image(p).unwrap()).collect();
    let caches = [cache(&dir, None, None), cache(&dir, None, None)];
    std::thread::scope(|s| {
        for t in 0..8 {
            let (cache, paths, want) = (&caches[t % 2], &paths, &want);
            s.spawn(move || {
                for i in 0..40 {
                    let k = (i * (t + 1) + t) % paths.len();
                    assert!(cache.get_or_decode(&paths[k]).unwrap().image == want[k]);
                }
            });
        }
    });
    let entries = files(caches[0].dir());
    assert!(entries.len() == 4 && entries.iter().all(|f| f.extension().unwrap() == "fimg"), "{entries:?}");
    for cache in &caches {
        let stats = cache.stats();
        assert_eq!(stats.hits + stats.misses, 160);
        assert!(paths.iter().all(|p| is_hit(cache, p)));
        assert_eq!((cache.stats().entries, cache.stats().bytes), (4, 4 * (HEADER + 40 * 30 * 3)));
    }
}

/// Eviction, `clear` and rewrites while other threads read must not leave the count apart from the folder: an entry
/// that is counted but gone would take room for as long as the cache is open.
#[test]
fn the_count_matches_the_folder_after_threads_evict_and_clear() {
    let dir = TempDir::new("disk-cache-count");
    let paths = sources(&dir, 8, (64, 48));
    let entry = HEADER + 64 * 48 * 3;
    let fill = cache(&dir, None, None);
    for round in 0..12 {
        paths[..4].iter().for_each(|p| drop(fill.get_or_decode(p).unwrap()));
        // Room for the four entries that are there, so that each new one evicts one that others may be reading.
        let cache = cache(&dir, None, Some(4 * entry));
        std::thread::scope(|s| {
            for t in 0..8 {
                let (cache, paths) = (&cache, &paths);
                s.spawn(move || {
                    for i in 0..12 {
                        cache.get_or_decode(&paths[(i * 3 + t) % paths.len()]).unwrap();
                        if round % 2 == 1 && t == 0 && i % 4 == 3 {
                            cache.clear().unwrap();
                        }
                    }
                });
            }
        });
        let on_disk: Vec<u64> = files(cache.dir()).iter().map(|f| f.metadata().unwrap().len()).collect();
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.bytes),
            (on_disk.len() as u64, on_disk.iter().sum()),
            "round {round}"
        );
        assert!(stats.bytes <= 4 * entry && stats.write_errors == 0, "round {round}: {stats:?}");
        fill.clear().unwrap();
    }
}

#[test]
fn clearing_removes_only_files_of_the_cache() {
    let dir = TempDir::new("disk-cache-clear");
    let paths = sources(&dir, 2, (9, 9));
    let first = cache(&dir, None, None);
    paths.iter().for_each(|p| assert!(!is_hit(&first, p)));
    let entry = files(first.dir())[0].file_name().unwrap().to_str().unwrap().to_string();
    let [stopped, writing] = ["1-0", "2-0"].map(|id| first.dir().join(format!(".{entry}.{id}.tmp")));
    let notes = first.dir().join("notes.txt");
    // Names that look like the cache's, but that it never gives.
    let similar = ["backup", "1-", "1-0-0", "01-0"].map(|id| first.dir().join(format!(".{entry}.{id}.tmp")));
    let mut foreign = [&similar[..], &[notes]].concat();
    foreign.sort();
    for file in foreign.iter().chain([&stopped, &writing]) {
        fs::write(file, "x").unwrap();
        age(file, if *file == writing { 0 } else { 2 });
    }

    // Opening removes what a stopped run left, but not what another run may be writing.
    let cache = cache(&dir, None, None);
    assert!(!stopped.exists() && writing.exists() && foreign.iter().all(|f| f.exists()));
    assert!(is_hit(&cache, &paths[0]));
    cache.clear().unwrap();
    assert_eq!(files(cache.dir()), foreign);
    let stats = cache.stats();
    assert_eq!((stats.entries, stats.bytes, stats.hits), (0, 0, 1));
    assert!(!is_hit(&cache, &paths[0]) && is_hit(&cache, &paths[0]));
}

#[test]
fn the_loader_gives_the_same_batches_from_the_cache() {
    let dir = TempDir::new("disk-cache-loader");
    let jpegs: Vec<(String, Vec<u8>)> = (0..6)
        .map(|i| {
            let image = noise(70 + 9 * i, 64, i.into());
            (format!("{i}.jpg"), encode(&image, ImageFormat::Jpeg(90)).unwrap())
        })
        .collect();
    let items: Vec<_> = jpegs
        .iter()
        .map(|(name, bytes)| ("train", name.as_str(), bytes.as_slice(), Some("0 0.5 0.5 0.4 0.3\n")))
        .collect();
    write_yolo_encoded(&dir.join("set"), "path: .\ntrain: images/train\nnames: [thing]\n", &items);
    jpegs.iter().for_each(|(name, _)| age(&dir.join("set/images/train").join(name), 24));

    let plain: Arc<dyn Dataset> = Arc::new(open(dir.join("set")).unwrap().split(Split::Train).clone());
    let disk = Arc::new(cache(&dir, None, None));
    let cached = Arc::new(CachedDataset::new(plain.clone(), disk.clone()).unwrap());
    assert_eq!((cached.len(), cached.stats(), cached.image_path(2)), (6, plain.stats(), plain.image_path(2)));
    assert!(cached.get(6).is_err());
    for augment in [Some(permissive(AugmentConfig { mixup: 0.5, ..Default::default() })), None] {
        let epochs = |ds: Arc<dyn Dataset>, workers| {
            let loader = DataLoader::new(ds, loader_cfg(3, 64, workers, 5, augment)).unwrap();
            (0..2)
                .flat_map(|epoch| loader.epoch(epoch).map(|b| b.unwrap()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let want = epochs(plain.clone(), 0);
        for workers in [0, 3] {
            for (got, want) in epochs(cached.clone(), workers).iter().zip(&want) {
                assert!(got == want);
            }
        }
    }
    let stats = cached.cache().stats();
    assert!(stats.hits > 40 && stats.entries == 6 && stats.stored == 6, "{stats:?}");

    let shrunk = Arc::new(DiskImageCache::open(
        dir.join("shrunk"),
        DiskCacheOptions { max_side: Some(32), ..Default::default() },
    ));
    let refused = CachedDataset::new(plain, Arc::new(Arc::into_inner(shrunk).unwrap().unwrap()));
    assert!(refused.err().unwrap().to_string().contains("max_side"));
}
