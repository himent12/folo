//! Dataset opening and conversion, `.fep` episode I/O, and world-environment stepping.
//!
//! `cargo bench -p folo-data --bench formats_world [-- --only TEXT --images 20000 --rounds 5 --coco PATH]`
//!
//! Each case prints one `case <TAB> milliseconds <TAB> unit` line: the fastest of `--rounds` runs. `--only TEXT` runs
//! the cases whose name contains `TEXT`. `--work DIR` keeps the generated datasets in `DIR`, in a folder per number of
//! images, and reuses them, which a comparison of two commits needs: build this bench at each, copy both executables
//! aside and alternate them over one work folder. `--coco PATH` also opens a real COCO dataset (labels and image
//! headers).

use folo_data::convert::convert;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    ALL_ENV_NAMES, Action, ActionSpace, DoneFlag, EnvConfig, Environment, EpisodeWrite, FepHeader, FepShard,
    FepWriter, FrameCodec, PolicyKind, ProceduralEnv, ProceduralEnvSpec, ProceduralShape, WorldCheckOptions,
    WorldDataset, WorldSynthConfig, check_world, create_env, encode_frame, open_world, pack_frames_to_fep,
    write_world_synth,
};
use folo_data::{
    CocoExportOptions, CocoImageMode, Dataset, Format, ImageFormat, OpenOptions, Rng, Split,
    VocExportOptions, VocImageMode, export_coco, export_voc, open_with, read_coco_ground_truth,
    set_scan_cache_dir,
};
use folo_test_support::TestDir;
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// The cases that need the generated datasets.
const DATASET_CASES: [&str; 10] = [
    "open yolo",
    "open yolo labels only",
    "open yolo scan cache",
    "open coco json",
    "coco ground truth",
    "open voc",
    "convert coco reference",
    "convert voc no images",
    "convert coco copy",
    "convert yolo copy",
];
/// The cases that need the generated shards.
const FEP_CASES: [&str; 11] = [
    "fep write raw",
    "fep open",
    "fep verify digest",
    "fep random frames",
    "fep transitions",
    "fep synth raw",
    "fep synth png",
    "fep decode png",
    "fep repack png to raw",
    "fep repack png to jpeg",
    "fep check png",
];

struct Args {
    only: Option<String>,
    rounds: usize,
    images: usize,
    work: Option<PathBuf>,
    coco: Option<PathBuf>,
}

impl Args {
    fn parse() -> Self {
        let argv: Vec<String> = std::env::args().collect();
        let val =
            |n: &str| argv.iter().position(|a| a == n).and_then(|i| argv.get(i + 1)).map(String::as_str);
        let num = |n: &str, d: usize| val(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        Args {
            only: val("--only").map(str::to_owned),
            rounds: num("--rounds", 5).max(1),
            images: num("--images", 20_000).max(16),
            work: val("--work").map(PathBuf::from),
            coco: val("--coco").map(PathBuf::from),
        }
    }

    fn wants(&self, name: &str) -> bool {
        self.only.as_deref().is_none_or(|o| name.contains(o))
    }

    fn wants_any(&self, names: &[&str]) -> bool {
        names.iter().any(|n| self.wants(n))
    }

    /// Prints the fastest of `rounds` runs of `f`; `setup` runs before each, untimed.
    fn case<S>(&self, name: &str, unit: &str, mut setup: impl FnMut() -> S, mut f: impl FnMut(S)) {
        if !self.wants(name) {
            return;
        }
        let mut best = f64::MAX;
        for _ in 0..self.rounds {
            let s = setup();
            let t = Instant::now();
            f(s);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name}\t{:.4}\t{unit}", best * 1e3);
    }
}

/// `images` JPEGs with YOLO labels, COCO JSON (with segmentation polygons, as in COCO) and VOC XML for the same boxes.
fn write_datasets(root: &Path, images: usize) {
    let marker = root.join("ready");
    if marker.is_file() {
        return;
    }
    let seeds = TestDir::new("formats-world-seed");
    let cfg = SyntheticConfig {
        images: 8,
        imgsz: 640,
        val_fraction: 0.0,
        vary_aspect: false,
        ..Default::default()
    };
    write_yolo(&cfg, seeds.path(), ImageFormat::Jpeg(60)).unwrap();
    let mut jpegs: Vec<Vec<u8>> = std::fs::read_dir(seeds.join("images/train"))
        .unwrap()
        .map(|e| std::fs::read(e.unwrap().path()).unwrap())
        .collect();
    jpegs.sort();
    let mkdir = |p: &str| {
        let d = root.join(p);
        std::fs::create_dir_all(&d).unwrap();
        d
    };
    let (img, lbl) = (mkdir("ds/images/train"), mkdir("ds/labels/train"));
    let ann = mkdir("ds/annotations");
    let (voc_xml, voc_img, voc_sets) =
        (mkdir("voc/Annotations"), mkdir("voc/JPEGImages"), mkdir("voc/ImageSets/Main"));
    let (mut rng, mut small) = (Rng::new(7), String::new());
    let (mut ji, mut ja, mut sets) = (String::new(), String::new(), [String::new(), String::new()]);
    for i in 0..images {
        let stem = format!("{:012}", (i as u64 * 7919) % 1_000_003);
        std::fs::write(img.join(format!("{stem}.jpg")), &jpegs[i % jpegs.len()]).unwrap();
        let _ = write!(
            ji,
            r#"{}{{"license": 4,"file_name": "{stem}.jpg","coco_url": "http://images.cocodataset.org/train2017/{stem}.jpg","height": 640,"width": 640,"date_captured": "2013-11-14 17:02:52","flickr_url": "http://farm7.staticflickr.com/6116/{stem}_z.jpg","id": {i}}}"#,
            if i == 0 { "" } else { "," }
        );
        let (mut txt, mut xml) = (
            String::new(),
            format!(
                "<annotation>\n  <folder>VOC2012</folder>\n  <filename>{stem}.jpg</filename>\n  <source>\n    <database>The VOC2007 Database</database>\n  </source>\n  <size>\n    <width>640</width>\n    <height>640</height>\n    <depth>3</depth>\n  </size>\n  <segmented>0</segmented>\n"
            ),
        );
        for _ in 0..rng.below(15) {
            let (class, w, h) = (rng.below(80), rng.uniform(0.02, 0.4), rng.uniform(0.02, 0.4));
            let (cx, cy) = (rng.uniform(w * 0.5, 1.0 - w * 0.5), rng.uniform(h * 0.5, 1.0 - h * 0.5));
            let (x, y) = ((cx - w * 0.5) * 640.0, (cy - h * 0.5) * 640.0);
            if rng.below(10) == 0 {
                let _ = write!(txt, "{class}");
                for _ in 0..12 {
                    let (px, py) = (cx + rng.uniform(-w, w) * 0.5, cy + rng.uniform(-h, h) * 0.5);
                    let _ = write!(txt, " {px:.6} {py:.6}");
                }
                txt.push('\n');
            } else {
                let _ = writeln!(txt, "{class} {cx:.6} {cy:.6} {w:.6} {h:.6}");
            }
            let sep = if ja.is_empty() { "" } else { "," };
            let _ = write!(ja, r#"{sep}{{"segmentation": [["#);
            for k in 0..20 {
                let _ = write!(ja, "{}{:.2}", if k == 0 { "" } else { "," }, rng.uniform(0.0, 640.0));
            }
            let _ = write!(
                ja,
                r#"]],"area": {:.4},"iscrowd": 0,"image_id": {i},"bbox": [{x:.2},{y:.2},{:.2},{:.2}],"category_id": {},"id": {}}}"#,
                w * h * 640.0 * 640.0,
                w * 640.0,
                h * 640.0,
                class + 1,
                ja.len()
            );
            let _ = write!(
                xml,
                "  <object>\n    <name>class{class}</name>\n    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n    <difficult>0</difficult>\n    <bndbox>\n      <xmin>{}</xmin>\n      <ymin>{}</ymin>\n      <xmax>{}</xmax>\n      <ymax>{}</ymax>\n    </bndbox>\n  </object>\n",
                x as u32 + 1,
                y as u32 + 1,
                (x + w * 640.0) as u32 + 1,
                (y + h * 640.0) as u32 + 1
            );
        }
        std::fs::write(lbl.join(format!("{stem}.txt")), txt).unwrap();
        if i < 2000 {
            let _ = writeln!(small, "./images/train/{stem}.jpg");
        }
        if i < images / 4 {
            xml.push_str("</annotation>\n");
            std::fs::write(voc_xml.join(format!("{stem}.xml")), xml).unwrap();
            std::fs::write(voc_img.join(format!("{stem}.jpg")), &jpegs[i % jpegs.len()]).unwrap();
            let _ = writeln!(sets[usize::from(i % 5 == 0)], "{stem}");
        }
    }
    let cats: Vec<String> = (0..80)
        .map(|c| format!(r#"{{"supercategory": "thing","id": {},"name": "class{c}"}}"#, c + 1))
        .collect();
    let json = format!(r#"{{"images": [{ji}],"annotations": [{ja}],"categories": [{}]}}"#, cats.join(","));
    std::fs::write(ann.join("instances_train.json"), json).unwrap();
    std::fs::write(voc_sets.join("train.txt"), &sets[0]).unwrap();
    std::fs::write(voc_sets.join("val.txt"), &sets[1]).unwrap();
    let names: String = (0..80).fold(String::new(), |mut s, c| {
        let _ = writeln!(s, "  {c}: class{c}");
        s
    });
    std::fs::write(
        root.join("ds/data.yaml"),
        format!("train: images/train\nval: images/train\nnames:\n{names}"),
    )
    .unwrap();
    std::fs::write(root.join("ds/small.txt"), small).unwrap();
    std::fs::write(root.join("ds/small.yaml"), format!("train: small.txt\nnames:\n{names}")).unwrap();
    std::fs::write(marker, "").unwrap();
}

fn bench_datasets(a: &Args, root: &Path) {
    if !a.wants_any(&DATASET_CASES) {
        return;
    }
    let root = &root.join(format!("{}-images", a.images));
    write_datasets(root, a.images);
    let (yaml, json, voc) =
        (root.join("ds/data.yaml"), root.join("ds/annotations/instances_train.json"), root.join("voc"));
    let opts = |verify_images| OpenOptions { verify_images, ..Default::default() };
    let train = |path: &Path, verify| {
        let d = folo_data::open_splits(path, &opts(verify), &[Split::Train]).unwrap();
        assert!(!d.train.is_empty());
        black_box(d);
    };
    a.case("open yolo", "images+labels", || (), |()| train(&yaml, true));
    a.case("open yolo labels only", "no header probe", || (), |()| train(&yaml, false));
    let cache = TestDir::new("formats-world-cache");
    if a.wants("open yolo scan cache") {
        set_scan_cache_dir(Some(cache.path().to_path_buf()));
        train(&yaml, true);
        a.case("open yolo scan cache", "warm cache", || (), |()| train(&yaml, true));
        set_scan_cache_dir(None);
    }
    a.case("open coco json", "no header probe", || (), |()| train(&json, false));
    a.case(
        "coco ground truth",
        "strict parse",
        || (),
        |()| {
            black_box(read_coco_ground_truth(&json).unwrap());
        },
    );
    a.case(
        "open voc",
        "xml+headers",
        || (),
        |()| {
            black_box(open_with(&voc, &opts(true)).unwrap());
        },
    );
    if a.wants_any(&DATASET_CASES[6..]) {
        let ds = folo_data::open_splits(&yaml, &opts(true), &[Split::Train]).unwrap();
        let small = open_with(root.join("ds/small.yaml"), &opts(true)).unwrap();
        let out = || TestDir::new("formats-world-convert");
        a.case("convert coco reference", "json only", out, |d| {
            let o = CocoExportOptions { images: CocoImageMode::Reference, ..Default::default() };
            black_box(export_coco(&ds, &d.join("o"), &o).unwrap());
        });
        a.case("convert voc no images", "2000 xml", out, |d| {
            let o = VocExportOptions { images: VocImageMode::None, ..Default::default() };
            black_box(export_voc(&small, &d.join("o"), &o).unwrap());
        });
        a.case("convert coco copy", "2000 images", out, |d| {
            black_box(convert(&small, &d.join("o"), Format::Coco).unwrap());
        });
        a.case("convert yolo copy", "2000 images", out, |d| {
            black_box(convert(&small, &d.join("o"), Format::Yolo).unwrap());
        });
    }
}

struct Episode {
    frames: Vec<Vec<u8>>,
    actions: Vec<u32>,
    rewards: Vec<f32>,
    dones: Vec<DoneFlag>,
}

impl Episode {
    fn rollout(codec: FrameCodec, n: usize) -> Self {
        let mut env = create_env("arena", EnvConfig { max_steps: 10_000, ..Default::default() }).unwrap();
        let mut frames = vec![encode_frame(&env.reset(3).frame, codec, 90).unwrap()];
        for i in 0..n - 1 {
            let o = env.step(&Action::Discrete(i as u32 / 7 % 5));
            frames.push(encode_frame(&o.frame, codec, 90).unwrap());
        }
        Episode {
            frames,
            actions: vec![1; n - 1],
            rewards: vec![0.5; n - 1],
            dones: vec![DoneFlag::Running; n - 1],
        }
    }

    fn write(&self, codec: FrameCodec, episodes: usize) -> Vec<u8> {
        let header = FepHeader {
            version: 1,
            has_rewards: true,
            has_dones: true,
            continuous_actions: false,
            codec,
            action_dim: 5,
            width: 128,
            height: 128,
            fps: 15.0,
            episode_count: 0,
            index_offset: 64,
            payload_hash: 0,
        };
        let mut out = Cursor::new(Vec::with_capacity(64 << 20));
        let mut w = FepWriter::new(&mut out, header).unwrap();
        for e in 0..episodes {
            w.write_episode(&EpisodeWrite {
                id: &format!("ep{e}"),
                width: 128,
                height: 128,
                frames: &self.frames,
                actions_discrete: &self.actions,
                actions_continuous: &[],
                rewards: Some(&self.rewards),
                dones: Some(&self.dones),
                meta_json: None,
            })
            .unwrap();
        }
        w.finish().unwrap();
        out.into_inner()
    }
}

fn bench_fep(a: &Args) {
    if !a.wants_any(&FEP_CASES) {
        return;
    }
    let dir = TestDir::new("formats-world-fep");
    let raw = Episode::rollout(FrameCodec::RawRgb24, 128);
    a.case(
        "fep write raw",
        "16x128 frames, memory",
        || (),
        |()| {
            black_box(raw.write(FrameCodec::RawRgb24, 16));
        },
    );
    let bytes: Arc<[u8]> = raw.write(FrameCodec::RawRgb24, 32).into();
    let path = dir.join("raw.fep");
    std::fs::write(&path, &bytes).unwrap();
    a.case(
        "fep open",
        "200 MB shard",
        || (),
        |()| {
            black_box(FepShard::open(&path).unwrap());
        },
    );
    let shard = FepShard::from_bytes(bytes).unwrap();
    a.case("fep verify digest", "200 MB shard", || (), |()| shard.verify_digest().unwrap());
    a.case(
        "fep random frames",
        "65536 zero-copy",
        || (),
        |()| {
            for i in 0..65_536usize {
                black_box(shard.frame_bytes(i * 7 % 32, i * 31 % 128).unwrap());
            }
        },
    );
    a.case(
        "fep transitions",
        "32768 reads",
        || (),
        |()| {
            for i in 0..8_192usize {
                let b = shard.episode(i % 32).unwrap();
                black_box((b.discrete_actions().unwrap(), b.rewards().unwrap(), b.dones().unwrap()));
            }
        },
    );
    let synth = |codec, environment: &str| WorldSynthConfig {
        environment: environment.into(),
        episodes: 24,
        max_steps: 96,
        codec,
        policy: PolicyKind::Random { sticky_prob: 0.25 },
        ..Default::default()
    };
    for (name, codec) in [("raw", FrameCodec::RawRgb24), ("png", FrameCodec::Png)] {
        a.case(
            &format!("fep synth {name}"),
            "24 arena episodes",
            || TestDir::new("fw-synth"),
            |d| {
                black_box(write_world_synth(&synth(codec, "arena"), &d.join("o")).unwrap());
            },
        );
    }
    let png = dir.join("png");
    write_world_synth(&synth(FrameCodec::Png, "arena"), &png).unwrap();
    let ds = open_world(&png).unwrap();
    a.case(
        "fep decode png",
        "sequential frames",
        || (),
        |()| {
            for ep in 0..ds.train.len() {
                for f in 0..ds.train.episode_len(ep) {
                    black_box(ds.train.get_frame(ep, f).unwrap());
                }
            }
        },
    );
    for (name, codec) in [("raw", FrameCodec::RawRgb24), ("jpeg", FrameCodec::Jpeg)] {
        a.case(
            &format!("fep repack png to {name}"),
            "24 episodes",
            || TestDir::new("fw-pack"),
            |d| {
                black_box(pack_frames_to_fep(&png, &d.join("o"), codec, 90, None).unwrap());
            },
        );
    }
    a.case(
        "fep check png",
        "digest+decode",
        || (),
        |()| {
            assert!(!check_world(&png, &WorldCheckOptions::default()).unwrap().has_errors());
        },
    );
}

fn procedural_spec(res: u32, domain_rand: bool) -> ProceduralEnvSpec {
    let names = ["stay", "up", "down", "left", "right", "fire"].map(String::from).to_vec();
    let classes = ["hero", "gem", "drone", "rock"].map(String::from);
    let space = ActionSpace::Discrete { names };
    let mut spec = ProceduralEnvSpec::default_demo("bench", &classes, space, [res, res]);
    let shapes =
        [ProceduralShape::Ship, ProceduralShape::Car, ProceduralShape::Ring, ProceduralShape::Triangle];
    for (e, s) in spec.entities.iter_mut().zip(shapes) {
        (e.shape, e.count) = (s, 4);
    }
    spec.player.hp = 20;
    if domain_rand {
        spec.domain_rand = Some(Default::default());
    }
    spec
}

fn bench_envs(a: &Args) {
    const STEPS: usize = 2000;
    let run = |env: &mut dyn Environment, steps: usize| {
        let (space, mut rng, mut seed) = (env.action_space(), Rng::new(11), 1);
        env.reset(seed);
        for _ in 0..steps {
            let act = match &space {
                ActionSpace::Discrete { names } => Action::Discrete(rng.below(names.len()) as u32),
                ActionSpace::Continuous { dim, .. } => {
                    Action::Continuous((0..*dim).map(|_| rng.uniform(-1.0, 1.0)).collect())
                }
            };
            if black_box(env.step(&act)).done.is_done() {
                seed += 1;
                env.reset(seed);
            }
        }
    };
    let env_of = |name: &str| create_env(name, EnvConfig { max_steps: 256, ..Default::default() }).unwrap();
    for name in ALL_ENV_NAMES {
        a.case(&format!("env {name}"), "2000 steps 128x128", || env_of(name), |mut e| run(&mut *e, STEPS));
    }
    for (label, res, dr) in [
        ("env procedural 64", 64, false),
        ("env procedural 128", 128, false),
        ("env procedural 256", 256, false),
    ] {
        a.case(
            label,
            "2000 steps",
            || ProceduralEnv::new(procedural_spec(res, dr)).unwrap(),
            |mut e| run(&mut e, STEPS),
        );
    }
    a.case(
        "env reset arena",
        "500 resets 128x128",
        || env_of("arena"),
        |mut e| {
            (0..500).for_each(|s| drop(black_box(e.reset(s))));
        },
    );
    a.case(
        "env reset procedural domain-rand",
        "500 resets 128x128",
        || ProceduralEnv::new(procedural_spec(128, true)).unwrap(),
        |mut e| (0..500).for_each(|s| drop(black_box(e.reset(s)))),
    );
}

fn main() {
    let a = Args::parse();
    let tmp = TestDir::new("formats-world");
    let root = a.work.clone().unwrap_or_else(|| tmp.path().to_path_buf());
    bench_datasets(&a, &root);
    if let Some(coco) = &a.coco {
        a.case(
            "real coco open",
            "all splits, headers",
            || (),
            |()| {
                black_box(open_with(coco, &OpenOptions::default()).unwrap());
            },
        );
        a.case(
            "real coco json",
            "all splits, no headers",
            || (),
            |()| {
                black_box(
                    open_with(coco, &OpenOptions { verify_images: false, ..Default::default() }).unwrap(),
                );
            },
        );
    }
    bench_fep(&a);
    bench_envs(&a);
}
