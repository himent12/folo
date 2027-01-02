//! `folo_data::disk_cache`: entries are used only when whole and up to date, and stay within the size limit.

use super::common::loader::{collect_batches, loader_cfg, permissive};
use super::common::{
    TempDir, age_hours, assert_err_contains, noisy_img, sample, set_mtime, write_yolo_encoded,
};
use folo_data::augment::resize_long_side;
use folo_data::disk_cache::{CachedDataset, DiskCacheOptions, DiskImageCache};
use folo_data::{AugmentConfig, DataLoader, Dataset, ImageFormat, Split, encode, open, read_image};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

const HEADER: u64 = 80;

fn sources(dir: &TempDir, count: u64, (w, h): (u32, u32)) -> Vec<PathBuf> {
    (0..count)
        .map(|i| {
            let p = dir.join(format!("{i}.png"));
            fs::write(&p, encode(&noisy_img(w, h, i), ImageFormat::Png).unwrap()).unwrap();
            age_hours(&p, 24);
            p
        })
        .collect()
}

fn cache(dir: &TempDir, max_side: Option<u32>, max_bytes: Option<u64>) -> DiskImageCache {
    DiskImageCache::open(dir.join("cache"), DiskCacheOptions { max_side, max_bytes, ..Default::default() })
        .unwrap()
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut fs: Vec<_> = fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).collect();
    fs.sort();
    fs
}

#[track_caller]
fn is_hit(cache: &DiskImageCache, path: &Path) -> bool {
    let before = cache.stats();
    let (got, want) = (cache.get_or_decode(path).unwrap(), read_image(path).unwrap());
    assert!(got.orig_size == [want.width, want.height] && got.image == want);
    let after = cache.stats();
    assert_eq!(after.hits + after.misses, before.hits + before.misses + 1);
    after.hits > before.hits
}

#[test]
fn hits_resize_invalidation_damage_refusal_and_clear() {
    let dir = TempDir::new("dc-core");
    let paths = sources(&dir, 2, (31, 17));
    let first = cache(&dir, None, None);
    assert!(
        !is_hit(&first, &paths[0])
            && is_hit(&first, &paths[0])
            && is_hit(&first, &dir.join(".").join("0.png"))
            && !is_hit(&first, &paths[1])
    );
    let st = first.stats();
    assert_eq!(
        (st.hits, st.misses, st.stored, st.entries, st.bytes),
        (2, 2, 2, 2, 2 * (HEADER + 31 * 17 * 3))
    );
    let later = cache(&dir, None, None);
    assert!(later.stats().entries == 2 && is_hit(&later, &paths[0]) && is_hit(&later, &paths[1]));

    // Symlink resolution (Unix).
    #[cfg(unix)]
    {
        let ds = TempDir::new("dc-sym");
        fs::create_dir_all(ds.join("other/folder")).unwrap();
        std::os::unix::fs::symlink(ds.join("other/folder"), ds.join("link")).unwrap();
        let time = SystemTime::now() - std::time::Duration::from_secs(3600);
        for (seed, name) in ["a.png", "other/a.png"].into_iter().enumerate() {
            let mut png = encode(&noisy_img(12, 12, seed as u64), ImageFormat::Png).unwrap();
            png.resize(2000, 0);
            fs::write(ds.join(name), png).unwrap();
            set_mtime(&ds.join(name), time);
        }
        let c = cache(&ds, None, None);
        let [near, far] = ["a.png", "link/../a.png"].map(|n| ds.join(n));
        assert!(!is_hit(&c, &near) && !is_hit(&c, &far) && is_hit(&c, &near) && is_hit(&c, &far));
    }

    // max_side resizing & max_side == 0 error.
    let dside = TempDir::new("dc-side");
    let p_lg = sources(&dside, 1, (90, 41))[0].clone();
    let cs = cache(&dside, Some(64), None);
    let want_lg = resize_long_side(sample(read_image(&p_lg).unwrap(), vec![]), 64).image;
    for _ in 0..2 {
        let got = cs.get_or_decode(&p_lg).unwrap();
        assert!(got.image == want_lg && got.orig_size == [90, 41]);
    }
    assert_eq!((cs.stats().hits, cs.stats().misses), (1, 1));
    assert_err_contains(
        DiskImageCache::open(dside.join("z"), DiskCacheOptions { max_side: Some(0), ..Default::default() }),
        "max_side",
    );

    // Stale invalidation (mtime, size) & separate max_side entries.
    let dst = TempDir::new("dc-stale");
    let ap = dst.join("a.png");
    let w_png = |len, seed, hrs| {
        let mut png = encode(&noisy_img(20, 20, seed), ImageFormat::Png).unwrap();
        png.resize(len, 0);
        fs::write(&ap, png).unwrap();
        age_hours(&ap, hrs);
    };
    let full = cache(&dst, None, None);
    w_png(3000, 1, 48);
    assert!(!is_hit(&full, &ap) && is_hit(&full, &ap));
    w_png(3000, 2, 24);
    assert!(!is_hit(&full, &ap));
    let tm = ap.metadata().unwrap().modified().unwrap();
    w_png(3001, 3, 0);
    set_mtime(&ap, tm);
    assert!(!is_hit(&full, &ap));
    let small = cache(&dst, Some(12), None);
    assert_eq!((small.get_or_decode(&ap).unwrap().image.width, small.stats().entries), (12, 2));
    assert!(is_hit(&full, &ap));

    // Damaged entry detection & repair.
    let dd = TempDir::new("dc-dmg");
    let dp = sources(&dd, 1, (23, 11))[0].clone();
    let cd = cache(&dd, None, None);
    assert!(!is_hit(&cd, &dp));
    let entry = files(cd.dir())[0].clone();
    let good = fs::read(&entry).unwrap();
    let flip = |at: usize| {
        let mut b = good.clone();
        b[at] ^= 0x80;
        b
    };
    for bytes in [
        flip(0),
        flip(48),
        flip(good.len() - 1),
        good[..79].to_vec(),
        [&good[..], &[0]].concat(),
        [&good[..48], &good[52..56], &good[48..52], &good[56..]].concat(),
    ] {
        fs::write(&entry, bytes).unwrap();
        assert!(!is_hit(&cd, &dp) && fs::read(&entry).unwrap() == good && is_hit(&cd, &dp));
    }

    // Unstorable (fresh mtime, broken, removed dir) & clear only removes cache files.
    let dr = TempDir::new("dc-ref");
    let rp = sources(&dr, 2, (8, 8));
    let cr = cache(&dr, None, None);
    set_mtime(&rp[0], SystemTime::now());
    assert!(!is_hit(&cr, &rp[0]) && !is_hit(&cr, &rp[0]) && cr.stats().entries == 0);
    fs::write(dr.join("bad.png"), b"nope").unwrap();
    assert!(
        cr.get_or_decode(&dr.join("bad.png")).is_err() && cr.get_or_decode(&dr.join("none.png")).is_err()
    );
    fs::remove_dir(cr.dir()).unwrap();
    assert!(!is_hit(&cr, &rp[1]) && cr.stats().write_errors == 1);

    let dc = TempDir::new("dc-clr");
    let cp = sources(&dc, 2, (9, 9));
    let cc = cache(&dc, None, None);
    cp.iter().for_each(|p| assert!(!is_hit(&cc, p)));
    let ename = files(cc.dir())[0].file_name().unwrap().to_str().unwrap().to_string();
    let [stopped, writing] = ["1-0", "2-0"].map(|id| cc.dir().join(format!(".{ename}.{id}.tmp")));
    let foreign = [cc.dir().join("notes.txt"), cc.dir().join(format!(".{ename}.backup.tmp"))];
    for f in foreign.iter().chain([&stopped, &writing]) {
        fs::write(f, "x").unwrap();
        age_hours(f, if *f == writing { 0 } else { 2 });
    }
    let cc2 = cache(&dc, None, None);
    assert!(!stopped.exists() && writing.exists() && foreign.iter().all(|f| f.exists()));
    cc2.clear().unwrap();
    let mut want_f = foreign.to_vec();
    want_f.sort();
    assert_eq!((files(cc2.dir()), cc2.stats().entries, cc2.stats().bytes), (want_f, 0, 0));
}

#[test]
fn size_limit_age_eviction_concurrency_and_loader_parity() {
    let dir = TempDir::new("dc-lim");
    let paths = sources(&dir, 6, (16, 16));
    let entry = HEADER + 16 * 16 * 3;
    let hits =
        |c: &DiskImageCache, of: &[usize]| of.iter().map(|&i| is_hit(c, &paths[i])).collect::<Vec<_>>();
    let first = cache(&dir, None, Some(3 * entry + 5));
    assert_eq!(hits(&first, &[0, 1, 2, 3, 4]), [false; 5]);
    assert_eq!(hits(&first, &[0, 1, 2, 3, 4]), [true, true, true, false, false]);
    for file in files(first.dir()) {
        let of =
            (0..3).find(|&k| read_image(&paths[k]).unwrap().data == fs::read(&file).unwrap()[80..]).unwrap();
        age_hours(&file, 10 - of as u64);
    }
    let later = cache(&dir, None, Some(3 * entry));
    assert_eq!(hits(&later, &[0, 5]), [true, false]);
    assert_eq!(hits(&later, &[0, 5, 2, 1]), [true, true, true, false]);
    assert_eq!(later.stats().evicted, 1);
    let tiny = cache(&dir, None, Some(entry - 1));
    assert_eq!((tiny.stats().entries, hits(&tiny, &[0, 0])), (0, vec![false, false]));

    // Max age expiry on open.
    let da = TempDir::new("dc-age");
    let ap = sources(&da, 2, (12, 12));
    let ca = cache(&da, None, None);
    ap.iter().for_each(|p| assert!(!is_hit(&ca, p)));
    age_hours(&files(ca.dir())[0], 24 * 10 + 1);
    let ca2 =
        DiskImageCache::open(ca.dir(), DiskCacheOptions { max_age_days: Some(10), ..Default::default() })
            .unwrap();
    assert_eq!((ca2.stats().entries, ap.iter().filter(|p| is_hit(&ca2, p)).count()), (1, 1));

    // Concurrent eviction + clear count consistency.
    let dcon = TempDir::new("dc-con");
    let cp = sources(&dcon, 8, (64, 48));
    let e64 = HEADER + 64 * 48 * 3;
    let fill = cache(&dcon, None, None);
    for round in 0..6 {
        cp[..4].iter().for_each(|p| drop(fill.get_or_decode(p).unwrap()));
        let c = cache(&dcon, None, Some(4 * e64));
        std::thread::scope(|s| {
            for t in 0..6 {
                let (c, cp) = (&c, &cp);
                s.spawn(move || {
                    for i in 0..10 {
                        c.get_or_decode(&cp[(i * 3 + t) % cp.len()]).unwrap();
                        if round % 2 == 1 && t == 0 && i == 5 {
                            c.clear().unwrap();
                        }
                    }
                });
            }
        });
        let on_disk: Vec<u64> = files(c.dir()).iter().map(|f| f.metadata().unwrap().len()).collect();
        let st = c.stats();
        assert_eq!((st.entries, st.bytes, st.write_errors), (on_disk.len() as u64, on_disk.iter().sum(), 0));
        fill.clear().unwrap();
    }

    // DataLoader parity through CachedDataset.
    let dl = TempDir::new("dc-loader");
    let jpegs: Vec<(String, Vec<u8>)> = (0..6)
        .map(|i| {
            (format!("{i}.jpg"), encode(&noisy_img(70 + 9 * i, 64, i.into()), ImageFormat::Jpeg(90)).unwrap())
        })
        .collect();
    let items: Vec<_> =
        jpegs.iter().map(|(n, b)| ("train", n.as_str(), b.as_slice(), Some("0 0.5 0.5 0.4 0.3\n"))).collect();
    write_yolo_encoded(&dl.join("set"), "path: .\ntrain: images/train\nnames: [thing]\n", &items);
    jpegs.iter().for_each(|(n, _)| age_hours(&dl.join("set/images/train").join(n), 24));
    let plain: Arc<dyn Dataset> = Arc::new(open(dl.join("set")).unwrap().split(Split::Train).clone());
    let cached = Arc::new(CachedDataset::new(plain.clone(), Arc::new(cache(&dl, None, None))).unwrap());
    assert!(cached.len() == 6 && cached.get(6).is_err());
    for aug in [Some(permissive(AugmentConfig { mixup: 0.5, ..Default::default() })), None] {
        let eps = |ds: Arc<dyn Dataset>, w| {
            let l = DataLoader::new(ds, loader_cfg(3, 64, w, 5, aug)).unwrap();
            (0..2).flat_map(|e| collect_batches(&l, e)).collect::<Vec<_>>()
        };
        assert_eq!(eps(cached.clone(), 3), eps(plain.clone(), 0));
    }
    let shrunk = Arc::new(
        DiskImageCache::open(dl.join("sh"), DiskCacheOptions { max_side: Some(32), ..Default::default() })
            .unwrap(),
    );
    assert_err_contains(CachedDataset::new(plain, shrunk), "max_side");
}
