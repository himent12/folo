//! Deterministic app states for screenshots (`--scenario <name>`) and procedural `synth` scenes
//! backing the in-app mock backend.

mod episodes;

use folo_ui::{Context, Window};

use crate::app::{FoloApp, Route, RunFilter, SampleView};
use crate::store::Load;
use crate::theme::Mode;

pub mod synth {
    //! Procedural "shapes" scenes behind the in-app mock backend.

    use crate::api::BBox;

    /// SplitMix64 PRNG for deterministic fixtures.
    #[derive(Clone)]
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn f32(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
        }
        pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.f32()
        }
        pub fn below(&mut self, n: u32) -> u32 {
            (self.next_u64() % n.max(1) as u64) as u32
        }
        pub fn normal(&mut self) -> f32 {
            (0..4).map(|_| self.f32()).sum::<f32>() * 1.732 - 3.464
        }
    }

    /// Stable 64-bit FNV-1a hash for string-keyed seeds.
    pub fn hash(s: &str) -> u64 {
        s.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3))
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Kind {
        Circle,
        Square,
        Triangle,
        Star,
        Hexagon,
    }

    impl Kind {
        pub fn for_class(class: u32) -> Kind {
            [Kind::Circle, Kind::Square, Kind::Triangle, Kind::Star, Kind::Hexagon][(class % 5) as usize]
        }
    }

    #[derive(Clone, Debug)]
    pub struct Shape {
        pub class: u32,
        pub kind: Kind,
        pub cx: f32,
        pub cy: f32,
        pub r: f32,
        pub rot: f32,
        pub color: [f32; 3],
    }

    #[derive(Clone, Debug)]
    pub struct Scene {
        pub seed: u64,
        pub bg_a: [f32; 3],
        pub bg_b: [f32; 3],
        pub grain: f32,
        pub shapes: Vec<Shape>,
    }

    fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
        let h = h.rem_euclid(1.0) * 6.0;
        let i = h.floor();
        let f = h - i;
        let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
        match i as i32 {
            0 => [v, t, p],
            1 => [q, v, p],
            2 => [p, v, t],
            3 => [p, q, v],
            4 => [t, p, v],
            _ => [v, p, q],
        }
    }

    impl Scene {
        pub fn generate(seed: u64, classes: u32, max_objects: u32, small: bool) -> Scene {
            let mut rng = Rng::new(seed);
            let hue = rng.f32();
            let bg_a = hsv(hue, rng.range(0.15, 0.45), rng.range(0.18, 0.42));
            let bg_b = hsv(hue + rng.range(-0.08, 0.08), rng.range(0.1, 0.4), rng.range(0.30, 0.62));
            let n = if rng.f32() < 0.03 { 0 } else { 1 + rng.below(max_objects) };
            let shapes = (0..n)
                .map(|_| {
                    let class = rng.below(classes);
                    let r = if small { rng.range(0.03, 0.13) } else { rng.range(0.05, 0.2) };
                    Shape {
                        class,
                        kind: Kind::for_class(class),
                        cx: rng.range(r * 0.6, 1.0 - r * 0.6),
                        cy: rng.range(r * 0.6, 1.0 - r * 0.6),
                        r,
                        rot: rng.range(0.0, std::f32::consts::TAU),
                        color: hsv(rng.f32(), rng.range(0.45, 0.9), rng.range(0.65, 0.98)),
                    }
                })
                .collect();
            Scene { seed, bg_a, bg_b, grain: rng.range(0.02, 0.07), shapes }
        }

        pub fn boxes(&self, w: u32, h: u32) -> Vec<BBox> {
            let s = w.min(h) as f32;
            self.shapes
                .iter()
                .map(|sh| {
                    let (ex, ey) = extent_of(sh.kind, &outline(sh));
                    let (cx, cy) = (sh.cx * w as f32, sh.cy * h as f32);
                    BBox {
                        class: sh.class,
                        x1: (cx - ex * sh.r * s).max(0.0).round(),
                        y1: (cy - ey * sh.r * s).max(0.0).round(),
                        x2: (cx + ex * sh.r * s).min(w as f32).round(),
                        y2: (cy + ey * sh.r * s).min(h as f32).round(),
                    }
                })
                .collect()
        }

        pub fn render(&self, w: u32, h: u32) -> Vec<u8> {
            let (wf, hf, s, cells) = (w as f32, h as f32, w.min(h) as f32, 9usize);
            let mut px = vec![[0f32; 3]; (w * h) as usize];
            let mut noise_rng = Rng::new(self.seed ^ 0xA5A5);
            let lattice: Vec<f32> = (0..(cells + 1) * (cells + 1)).map(|_| noise_rng.f32()).collect();
            let l = |i: usize, j: usize| lattice[j * (cells + 1) + i];
            for y in 0..h {
                for x in 0..w {
                    let (u, v) = (x as f32 / wf, y as f32 / hf);
                    let t = (u * 0.6 + v * 0.4).clamp(0.0, 1.0);
                    let (gx, gy) = (u * cells as f32, v * cells as f32);
                    let (ix, iy) = ((gx as usize).min(cells - 1), (gy as usize).min(cells - 1));
                    let (fx, fy) = (gx - ix as f32, gy - iy as f32);
                    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
                    let n = (l(ix, iy) * (1.0 - sx) + l(ix + 1, iy) * sx) * (1.0 - sy)
                        + (l(ix, iy + 1) * (1.0 - sx) + l(ix + 1, iy + 1) * sx) * sy;
                    let g = (n - 0.5) * 0.16;
                    for ((v, a), b) in px[(y * w + x) as usize].iter_mut().zip(self.bg_a).zip(self.bg_b) {
                        *v = a + (b - a) * t + g;
                    }
                }
            }
            for sh in &self.shapes {
                let pts = outline(sh);
                let (ex, ey) = extent_of(sh.kind, &pts);
                let (cx, cy, r) = (sh.cx * wf, sh.cy * hf, sh.r * s);
                let (x0, x1) = (
                    ((cx - ex * r - 3.0).floor().max(0.0)) as u32,
                    ((cx + ex * r + 5.0).ceil().min(wf)) as u32,
                );
                let (y0, y1) = (
                    ((cy - ey * r - 3.0).floor().max(0.0)) as u32,
                    ((cy + ey * r + 5.0).ceil().min(hf)) as u32,
                );
                let shadow = (r * 0.06).max(1.0);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let (mut cover, mut shade) = (0.0, 0.0);
                        for (ox, oy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                            let (lx, ly) = ((x as f32 + ox - cx) / r, (y as f32 + oy - cy) / r);
                            if inside(sh.kind, &pts, lx, ly) {
                                cover += 0.25;
                            }
                            if inside(sh.kind, &pts, lx - shadow / r, ly - shadow / r) {
                                shade += 0.25;
                            }
                        }
                        let p = &mut px[(y * w + x) as usize];
                        if shade > 0.0 {
                            for v in p.iter_mut() {
                                *v *= 1.0 - 0.35 * shade;
                            }
                        }
                        if cover > 0.0 {
                            let lit = 1.0 + 0.12 * ((cx - x as f32) + (cy - y as f32)) / (2.0 * r);
                            for (v, c) in p.iter_mut().zip(sh.color) {
                                *v = *v * (1.0 - cover) + (c * lit) * cover;
                            }
                        }
                    }
                }
            }
            let mut grain = Rng::new(self.seed ^ 0x5EED);
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for p in px {
                let g = (grain.f32() - 0.5) * self.grain;
                for v in p {
                    out.push(((v + g).clamp(0.0, 1.0) * 255.0) as u8);
                }
                out.push(255);
            }
            out
        }
    }

    fn extent_of(kind: Kind, pts: &[(f32, f32)]) -> (f32, f32) {
        match kind {
            Kind::Circle => (1.0, 1.0),
            _ => (
                pts.iter().fold(0f32, |m, p| m.max(p.0.abs())),
                pts.iter().fold(0f32, |m, p| m.max(p.1.abs())),
            ),
        }
    }

    fn outline(sh: &Shape) -> Vec<(f32, f32)> {
        let poly = |n: usize, radius: &dyn Fn(usize) -> f32, phase: f32| -> Vec<(f32, f32)> {
            (0..n)
                .map(|i| {
                    let (a, rr) = (sh.rot + phase + i as f32 * std::f32::consts::TAU / n as f32, radius(i));
                    (a.cos() * rr, a.sin() * rr)
                })
                .collect()
        };
        match sh.kind {
            Kind::Circle => Vec::new(),
            Kind::Square => poly(4, &|_| 1.0, std::f32::consts::FRAC_PI_4),
            Kind::Triangle => poly(3, &|_| 1.0, -std::f32::consts::FRAC_PI_2),
            Kind::Star => poly(10, &|i| if i % 2 == 0 { 1.0 } else { 0.45 }, -std::f32::consts::FRAC_PI_2),
            Kind::Hexagon => poly(6, &|_| 1.0, 0.0),
        }
    }

    fn inside(kind: Kind, pts: &[(f32, f32)], x: f32, y: f32) -> bool {
        match kind {
            Kind::Circle => x * x + y * y <= 1.0,
            _ => {
                let (mut odd, mut j) = (false, pts.len() - 1);
                for i in 0..pts.len() {
                    let ((xi, yi), (xj, yj)) = (pts[i], pts[j]);
                    if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                        odd = !odd;
                    }
                    j = i;
                }
                odd
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn scenes_are_deterministic() {
            let (a, b) = (Scene::generate(42, 3, 6, false), Scene::generate(42, 3, 6, false));
            assert_eq!(a.render(32, 24), b.render(32, 24));
            assert_eq!(a.render(17, 9).len(), 17 * 9 * 4);
            assert_eq!(a.boxes(640, 480), b.boxes(640, 480));
        }

        #[test]
        fn boxes_stay_inside_the_image() {
            for seed in 0..50 {
                for b in Scene::generate(seed, 5, 8, seed % 2 == 0).boxes(640, 480) {
                    assert!(
                        b.x1 >= 0.0
                            && b.y1 >= 0.0
                            && b.x2 <= 640.0
                            && b.y2 <= 480.0
                            && b.x2 > b.x1
                            && b.y2 > b.y1
                    );
                }
            }
        }
    }
}

pub struct Spec {
    pub parts: Vec<String>,
    pub mode: Option<Mode>,
    pub live_step: u32,
    pub fail: bool,
    pub empty: bool,
    pub cloud_runs: bool,
}

/// Every scenario `tools/shoot-all.ps1` captures, in review order.
#[rustfmt::skip]
pub const ALL: &[&str] = &[
    "overview", "overview+light", "overview+loading", "overview+empty", "overview+error", "overview+lost",
    "palette", "palette+light", "datasets", "register", "synth", "synth+invalid", "dataset", "dataset+light",
    "dataset+filter", "dataset+stats", "inspector", "inspector+light", "inspector+sample", "runs",
    "runs-compare", "runs-compare+light", "run-live", "run-live+light", "run-live+hover",
    "run-live+charts-focus", "run-live+log-focus", "run-done", "run-done+bottom", "run-done+sample-focus",
    "run-failed", "run-done+no-history", "new-run", "new-run+amp", "new-run+light", "stop-confirm",
    "stop-confirm+light", "delete-confirm", "delete-confirm+dataset", "models", "model", "model+light",
    "model+table-focus", "model+pr-focus", "model+matrix-focus", "model+matrix-focus+many-classes",
    "model+bottom", "playground", "playground+compare", "playground+nms",
    "playground+empty", "playground+light", "playground+canvas-focus", "settings", "settings+reference",
    "settings+bottom", "settings+bottom+light", "benchmarks", "benchmarks+light", "benchmarks+empty",
    "bench-new", "bench", "bench+light", "bench+score-key", "bench-plan", "bench-design", "bench-design+proposal",
    "bench-loops", "bench-loop-new", "bench-entry", "bench-entry+light", "bench-entry+bottom",
    "bench-compare", "bench-compare+light", "bench-external", "labeling", "labeling+light", "label-job",
    "label-job+light", "label-job+edit", "label-job+review", "label-job+image-error", "world", "world+light", "world+empty", "world+episodes", "world+episodes+frame-error", "world+frame-error", "overview+cloud", "runs+cloud", "settings+cloud", "settings+cloud+light",
    "settings+cloud+empty", "settings+cloud+trouble", "settings+cloud+trouble+light", "cloud-connect",
    "cloud-connect+light", "cloud-connect+rejected", "cloud-connect+remote", "cloud-connect+remote+light",
    "cloud-connect+colab", "cloud-connect+colab+light",
    "cloud-disconnect", "cloud-disconnect+light", "cloud-terminate", "cloud-terminate+light",
    "new-run+cloud", "new-run+cloud+light", "run-cloud+syncing", "run-cloud+training",
    "run-cloud+training+light", "run-cloud+released", "run-cloud+silent", "run-cloud+preempted",
    "run-cloud+trouble", "toast", "kb-focus",
];

const GLOBAL_MODIFIERS: &[&str] = &["light", "dark", "loading", "error", "empty", "cloud", "lost"];
const CLOUD_MODIFIERS: &[&str] = &["trouble", "silent", "preempted"];
const SCREEN_MODIFIERS: &[(&str, &[&str])] = &[
    ("synth", &["invalid"]),
    ("dataset", &["filter", "stats"]),
    ("inspector", &["sample"]),
    ("run-live", &["hover", "charts-focus", "log-focus", "no-history"]),
    ("stop-confirm", &["hover", "charts-focus", "log-focus", "no-history"]),
    ("run-done", &["bottom", "sample-focus", "no-history"]),
    ("run-failed", &["no-history"]),
    ("delete-confirm", &["dataset"]),
    ("new-run", &["deleted", "amp"]),
    ("model", &["bottom", "table-focus", "matrix-focus", "many-classes", "pr-focus"]),
    ("playground", &["nms", "canvas-focus", "compare", "inspect-a", "inspect-b"]),
    ("settings", &["reference", "bottom"]),
    ("bench-design", &["proposal"]),
    ("bench-entry", &["bottom"]),
    ("bench-compare", &["bottom", "partial"]),
    ("bench", &["score-key"]),
    ("label-job", &["review", "image-error", "edit"]),
    ("world", &["frame-error", "episodes"]),
    ("cloud-connect", &["remote", "colab", "rejected"]),
    ("run-cloud", &["syncing", "training", "released", "no-history"]),
];

/// Validate `--scenario` screen name and `+`-separated modifiers.
pub fn validate(name: &str) -> Result<(), String> {
    let parts: Vec<&str> = name.split('+').map(str::trim).collect();
    let screen = parts.first().copied().unwrap_or("");
    if screen.is_empty() || !ALL.iter().any(|s| s.split('+').next() == Some(screen)) {
        return Err(format!("--scenario {name}: no such scenario (see --list-scenarios)"));
    }
    let allowed = SCREEN_MODIFIERS.iter().find(|(s, _)| *s == screen).map_or(&[][..], |(_, m)| *m);
    let has_cloud = screen == "run-cloud" || screen.starts_with("cloud-") || parts[1..].contains(&"cloud");
    let (mut saw_light, mut saw_dark) = (false, false);
    for &m in &parts[1..] {
        if m.is_empty() {
            return Err(format!("--scenario {name}: empty modifier (see --list-scenarios)"));
        }
        saw_light |= m == "light";
        saw_dark |= m == "dark";
        if GLOBAL_MODIFIERS.contains(&m) || allowed.contains(&m) {
            continue;
        }
        if CLOUD_MODIFIERS.contains(&m) {
            if has_cloud {
                continue;
            }
            return Err(format!(
                "--scenario {name}: modifier `{m}` requires `+cloud` or a cloud scenario (see --list-scenarios)"
            ));
        }
        if SCREEN_MODIFIERS.iter().any(|(_, ms)| ms.contains(&m)) {
            return Err(format!(
                "--scenario {name}: modifier `{m}` does not apply to `{screen}` (see --list-scenarios)"
            ));
        }
        return Err(format!("--scenario {name}: unknown modifier `{m}` (see --list-scenarios)"));
    }
    if saw_light && saw_dark {
        return Err(format!("--scenario {name}: conflicting modifiers `light` and `dark`"));
    }
    Ok(())
}

impl Spec {
    pub fn parse(name: &str) -> Spec {
        let parts: Vec<String> = name.split('+').map(|s| s.trim().to_string()).collect();
        let has = |p: &str| parts.iter().any(|x| x == p);
        let screen = parts.first().map_or("", String::as_str);
        Spec {
            cloud_runs: has("cloud") || screen == "run-cloud" || screen.starts_with("cloud-"),
            mode: if has("light") {
                Some(Mode::Light)
            } else if has("dark") {
                Some(Mode::Dark)
            } else {
                None
            },
            live_step: 4180,
            fail: has("error"),
            empty: has("empty"),
            parts,
        }
    }
    pub fn has(&self, p: &str) -> bool {
        self.parts.iter().any(|x| x == p)
    }
}

fn server_down() -> crate::api::ApiError {
    crate::api::ApiError::new("server_unreachable", "Could not reach folo serve at 127.0.0.1:7878")
}

pub fn apply(app: &mut FoloApp, s: &Spec, window: &mut Window, cx: &mut Context<FoloApp>) {
    app.hold_loading = s.has("loading");
    if s.fail {
        (app.store.health, app.store.runs, app.store.models, app.store.datasets) = (
            app.store.api.health().into(),
            app.store.api.runs().into(),
            app.store.api.models().into(),
            app.store.api.datasets().into(),
        );
    } else if !app.hold_loading {
        app.store.datasets = app.store.api.datasets().into();
    }
    let screen = s.parts.first().map(String::as_str).unwrap_or("overview");
    if !s.empty && !s.fail {
        app.store.gpu_util = (0..60)
            .map(|i| {
                let i = i as f32;
                (0.93 + 0.025 * (i * 0.7).sin() + 0.012 * (i * 2.3).cos()
                    - if i > 38.0 && i < 41.0 { 0.18 } else { 0.0 })
                .clamp(0.0, 1.0)
            })
            .collect();
    }
    match screen {
        "overview" | "toast" | "kb-focus" | "palette" => app.route = Route::Overview,
        "datasets" => app.route = Route::Datasets,
        "register" => {
            app.route = Route::Datasets;
            let mode = std::mem::replace(&mut app.server_mode, crate::app::ServerMode::Local);
            app.add_dataset_folder(window, cx);
            app.server_mode = mode;
            if let Some(f) = app.register.as_ref() {
                f.path.clone().update(cx, |i, cx| i.set_text("/srv/datasets/fasteners", cx));
            }
        }
        "synth" => {
            app.route = Route::Datasets;
            let mode = std::mem::replace(&mut app.server_mode, crate::app::ServerMode::Local);
            app.open_synth(window, cx);
            app.server_mode = mode;
            if s.has("invalid")
                && let Some(f) = app.synth.as_ref()
            {
                f.images.clone().update(cx, |i, cx| i.set_text("200000", cx));
            }
        }
        "dataset" => {
            app.route = Route::Dataset("ds_3b91".into());
            if s.has("filter") {
                (app.ds_split, app.ds_class) = (Some(crate::api::Split::Val), Some(("ds_3b91".into(), 3)));
            }
            if s.has("stats") {
                app.ds_tab = crate::app::DsTab::Statistics;
            }
        }
        "inspector" if s.has("sample") => {
            (app.route, app.sample_view) = (Route::Run("run_52e8".into()), SampleView::Both);
            if let Ok(smp) = app.store.api.samples("run_52e8", None)
                && let Some(x) = smp.samples.get(2).cloned()
            {
                app.store.samples.insert("run_52e8".into(), Load::Ready(smp));
                app.open_sample(x.dataset_id, x.image_id, "run_52e8".into(), window, cx);
            }
        }
        "inspector" => {
            app.route = Route::Dataset("ds_3b91".into());
            app.open_inspector("ds_3b91".into(), 6, window, cx);
            if let Some(i) = app.inspector.as_mut() {
                i.hover_box = Some(1);
            }
        }
        "runs" => app.route = Route::Runs,
        "runs-compare" => {
            app.route = Route::RunCompare;
            if !s.fail && !app.hold_loading {
                preload_run_compare(app);
            }
        }
        "run-live" | "stop-confirm" => {
            app.route = Route::Run("run_a19f".into());
            if s.has("hover") {
                app.chart_hover = Some(0.36);
            }
            if screen == "stop-confirm" {
                app.ask_stop("run_a19f".into(), window, cx);
            }
        }
        "run-done" => (app.route, app.sample_view) = (Route::Run("run_52e8".into()), SampleView::Both),
        "run-failed" => app.route = Route::Run("run_e4f0".into()),
        "delete-confirm" => {
            let target = if s.has("dataset") {
                app.route = Route::Dataset("ds_3b91".into());
                crate::app::DeleteTarget::Dataset("ds_3b91".into())
            } else {
                app.route = Route::Run("run_52e8".into());
                crate::app::DeleteTarget::Run("run_52e8".into())
            };
            app.store.models = app.store.api.models().into();
            app.ask_delete(target, window, cx);
        }
        "new-run" => (app.route, app.run_filter) = (Route::Runs, RunFilter::All),
        "models" => app.route = Route::Models,
        "model" => app.route = Route::Model("m_44c0".into()),
        "benchmarks" | "bench-new" => app.route = Route::Benches,
        "bench" | "bench-external" => app.route = Route::Bench("bn_3c90".into()),
        "bench-plan" => {
            (app.route, app.bench.tab) = (Route::Bench("bn_3c90".into()), crate::bench::BenchTab::Plan)
        }
        "bench-design" => {
            (app.route, app.bench.tab) = (Route::Bench("bn_7a04".into()), crate::bench::BenchTab::Plan)
        }
        "bench-loops" | "bench-loop-new" => {
            (app.route, app.bench.tab) = (Route::Bench("bn_5e12".into()), crate::bench::BenchTab::Loops)
        }
        "bench-entry" => app.route = Route::BenchEntry("bn_3c90".into(), "be_3c01".into()),
        "bench-compare" => app.route = Route::BenchCompare("bn_3c90".into()),
        "labeling" => app.route = Route::LabelJobs,
        "label-job" => app.route = Route::LabelJob("lb_4f10".into()),
        "world" => app.route = Route::World,
        "playground" => app.route = Route::Playground,
        "settings" | "cloud-connect" | "cloud-disconnect" | "cloud-terminate" => {
            (app.route, app.throughput) = (Route::Settings, app.store.api.throughput().into());
            if screen == "settings" && s.has("reference") {
                (app.tp_all, app.tp_view) = (true, 1);
            }
        }
        "run-cloud" => {
            let id = if s.has("syncing") {
                "run_c1d0"
            } else if s.has("released") {
                "run_c9f1"
            } else {
                "run_c2e1"
            };
            app.route = Route::Run(id.into());
        }
        _ => {}
    }
    if matches!(screen, "run-done" | "bench-entry" | "bench-compare" | "model" | "settings")
        && s.has("bottom")
    {
        app.scroll_end_pending = 60;
    }
    if (s.has("cloud") || screen.starts_with("cloud-") || screen == "run-cloud") && !s.fail {
        preload_cloud(app);
    }
    if !s.fail && !app.hold_loading {
        if screen.starts_with("bench") || screen == "benchmarks" {
            preload_bench(app, &app.route.clone(), s.has("partial"));
        } else if screen == "labeling" || screen == "label-job" {
            preload_label(app, &app.route.clone());
            if s.has("edit") {
                app.edit_label_job("lb_4f10", window, cx);
            }
            if (s.has("review") || s.has("image-error"))
                && let Route::LabelJob(id) = &app.route
            {
                app.label.selected_image = app
                    .label
                    .images
                    .get(id)
                    .and_then(Load::ready)
                    .and_then(|images| {
                        images
                            .iter()
                            .find(|im| !im.reviewed && im.status == crate::api::LabelImageStatus::Labeled)
                    })
                    .map(|im| im.id.clone());
                if s.has("image-error")
                    && let Some(image) = &app.label.selected_image
                {
                    use crate::store::ImgKind;
                    for kind in [ImgKind::Full, ImgKind::Thumb] {
                        let key = crate::label::label_img_key(id, image, kind);
                        app.store.images_px.begin(&key);
                        app.store.images_px.finish(key, None);
                    }
                }
            }
        } else if screen == "model" && s.has("many-classes") {
            preload_many_classes(app);
        } else if screen == "world" {
            preload_world(app, s.has("frame-error") && !s.has("episodes"));
            if s.has("episodes") {
                app.world.tab = crate::world::WorldTab::Datasets;
                app.scroll_end_pending = 60;
                if !s.empty {
                    episodes::preload(app, s.has("frame-error"));
                }
            }
        }
    }
    match screen {
        "cloud-connect" => {
            app.open_connect(window, cx);
            if let Some(provider) = ["remote", "colab"].into_iter().find(|name| s.has(name))
                && let Some(index) =
                    app.cloud.providers.ready().and_then(|ps| ps.iter().position(|p| p.id == provider))
            {
                app.set_connect_provider(index, cx);
            }
            if s.has("rejected") {
                if let Some(f) = app.cloud.connect.as_ref() {
                    f.fields[0].clone().update(cx, |i, cx| i.set_text("rpa_bad3kQ9xV2", cx));
                }
                let runpod = app.cloud.providers.ready().and_then(|p| p.first()).cloned();
                let req = crate::api::ConnectCloud {
                    provider: "runpod".into(),
                    name: String::new(),
                    values: [("api_key".into(), "rpa_bad3kQ9xV2".into())].into(),
                };
                if let (Some(p), Err(e)) = (runpod, app.store.api.connect_cloud(&req))
                    && let Some(f) = app.cloud.connect.as_mut()
                {
                    f.error = Some(crate::cloud::connect_error(&p, e));
                }
            }
        }
        "cloud-disconnect" => {
            app.ask_disconnect("cc_4d2a".into(), window, cx);
            if let Some(c) = app.cloud.disconnect.as_mut() {
                c.error = app.store.api.disconnect_cloud("cc_4d2a").err();
            }
        }
        "cloud-terminate" => {
            if let Some(i) =
                app.cloud.instances.ready().and_then(|l| l.iter().find(|i| i.status.is_alive()).cloned())
            {
                app.ask_terminate(i.id, window, cx);
            }
        }
        "bench-new" => app.open_new_bench(window, cx),
        "bench-loop-new" => app.open_new_loop(cx),
        "bench-external" => app.open_external_entry("bn_3c90", window, cx),
        "bench-design" => {
            app.open_design("bn_7a04", window, cx);
            if s.has("proposal") {
                let req = crate::api::DesignBench {
                    agent: crate::api::LabelAgentId::Claude,
                    model: None,
                    effort: None,
                    note: String::new(),
                };
                if let Some(f) = app.bench.design.as_mut() {
                    f.proposal = app.store.api.design_bench("bn_7a04", &req).ok();
                }
            }
        }
        "palette" => app.open_palette(window, cx),
        "new-run" => {
            app.store.datasets = app.store.api.datasets().into();
            app.open_new_run(Some("ds_3b91"), window, cx);
            if s.has("deleted")
                && let Some(list) = app.store.datasets.ready_mut()
            {
                list.retain(|d| d.id != "ds_3b91");
            }
            if s.has("cloud") {
                app.cloud
                    .offers
                    .insert("cc_4d2a".into(), app.store.api.cloud_offers("cc_4d2a", false).into());
                if let Some(f) = app.new_run.as_mut() {
                    (f.run_on, f.offer) =
                        (Some("cc_4d2a".into()), Some("NVIDIA GeForce RTX 4090@secure".into()));
                }
            }
            if s.has("amp") {
                if let Some(f) = app.new_run.as_mut() {
                    (f.amp, f.advanced) = (true, true);
                }
                app.dialog_scroll.set_offset(folo_ui::point(folo_ui::px(0.), folo_ui::px(-4000.)));
            }
        }
        "toast" => {
            let noop = || std::rc::Rc::new(|_: &mut FoloApp, _: &mut Window, _: &mut Context<FoloApp>| {});
            app.toast_with(
                crate::ui::Tone::Success,
                "Exported shapes-hard-s-best · 9.0 MiB",
                Some("…/models/shapes-hard-s-best.f16.folo".into()),
                Some(("Show in folder".into(), noop())),
                cx,
            );
            app.toast_with(
                crate::ui::Tone::Info,
                "Queued shapes-mini-s",
                Some("It starts when the current run finishes.".into()),
                Some(("View queue".into(), noop())),
                cx,
            );
        }
        "playground" if !s.has("empty") => {
            app.store.models = app.store.api.models().into();
            app.play_model = Some(if s.has("nms") { "m_31aa" } else { "m_44c0" }.into());
            (app.play_conf, app.play_hover) = (0.35, Some(0));
            let inspect = s.has("inspect-a") || s.has("inspect-b");
            if s.has("compare") || inspect {
                app.set_play_compare(true, cx);
            }
            app.play_dataset_image("ds_3b91", "img_03417", cx);
            if inspect {
                app.play_hover = None;
                app.reveal_play_detections(s.has("inspect-b"), window, cx);
                app.reveal_pending = 90;
            }
        }
        "kb-focus" => {
            app.kb = true;
            app.focus_key("ov-new", window, cx);
        }
        _ => {}
    }
    if let Some((_, key)) = [
        ("charts-focus", "run-charts"),
        ("sample-focus", "smp-2"),
        ("log-focus", "log-scroll"),
        ("table-focus", "pc-row-1"),
        ("pr-focus", "pr-chart"),
        ("matrix-focus", "cm-grid"),
        ("canvas-focus", "stage-canvas"),
        ("score-key", "bench-score-key"),
    ]
    .into_iter()
    .find(|(part, _)| s.has(part))
    {
        app.kb = true;
        app.focus_key(key, window, cx);
        app.reveal_pending = 90;
    }
    if s.has("no-history")
        && let Route::Run(id) = &app.route
    {
        app.store.run_data.insert(id.clone(), Load::Failed(server_down()));
    }
    if s.has("lost") {
        let down = server_down();
        (app.store.health, app.store.system) = (Load::Failed(down.clone()), Load::Failed(down));
    }
}

// A large vocabulary with an off-diagonal error, a miss and false positives on every page.
fn preload_many_classes(app: &mut FoloApp) {
    let Route::Model(id) = &app.route else { return };
    let (Ok(mut models), Ok(mut ev)) = (app.store.api.models(), app.store.api.model_eval(id)) else { return };
    let Some(m) = models.iter_mut().find(|m| m.id == *id) else { return };
    const N: usize = 80;
    m.classes = (1..=N).map(|i| format!("Part {i:02}")).collect();
    ev.per_class = ev.per_class.iter().cycle().take(N).cloned().collect();
    ev.pr = ev.pr.iter().cycle().take(N).cloned().collect();
    ev.confusion = vec![vec![0; N + 1]; N + 1];
    for i in 0..N {
        ev.per_class[i].class = i as u32;
        ev.pr[i].class = i as u32;
        ev.confusion[i][i] = 60 + (i % 15) as u32;
        ev.confusion[i][(i + 2) % N] = 2 + (i % 7) as u32;
        ev.confusion[i][N] = 5 + (i % 11) as u32;
        ev.confusion[N][i] = 1 + (i % 5) as u32;
    }
    app.store.models = Load::Ready(models);
    app.store.evals.insert(id.clone(), Load::Ready(ev));
    app.cm_anchor = (72, 74);
    app.cm_cell = Some(app.cm_anchor);
}

fn preload_system(app: &mut FoloApp) {
    if let Ok(s) = app.store.api.system() {
        (app.store.features, app.store.capabilities, app.store.system) =
            (s.features, s.capabilities, Load::Ready(s.system));
    }
}

fn preload_bench(app: &mut FoloApp, route: &Route, partial: bool) {
    preload_system(app);
    let api = app.store.api.clone();
    app.store.models = api
        .models()
        .map(|mut m| {
            m.sort_by(|a, b| b.created.cmp(&a.created));
            m
        })
        .into();
    (app.store.runs, app.bench.list, app.bench.catalog, app.bench.agents, app.bench.jobs) = (
        api.runs().into(),
        api.benches().into(),
        api.bench_catalog().into(),
        api.label_agents().into(),
        api.label_jobs().into(),
    );
    let (bench, entry, compare) = match route {
        Route::Bench(b) => (b.clone(), None, false),
        Route::BenchEntry(b, e) => (b.clone(), Some(e.clone()), false),
        Route::BenchCompare(b) => (b.clone(), None, true),
        _ => return,
    };
    let entries_res = api.bench_entries(&bench);
    let compare_ids = if compare && partial {
        ["be_3c01", "be_3c02", "be_3c03", "be_3c05"].map(String::from).to_vec()
    } else if compare {
        entries_res.as_ref().map(|l| crate::bench::default_compare_entries(l, None)).unwrap_or_default()
    } else {
        Vec::new()
    };
    app.bench.entries.insert(bench.clone(), entries_res.into());
    app.bench.loops.insert(bench.clone(), api.bench_loops(&bench).into());
    app.bench.previews.insert(bench.clone(), api.bench_images(&bench, 0, 1, None).into());
    if compare {
        for eid in &compare_ids {
            app.bench.results.insert((bench.clone(), eid.clone()), api.bench_result(&bench, eid).into());
        }
        app.bench.compare.insert(bench.clone(), compare_ids);
    }
    if let Some(e) = entry {
        let (key, sort) = ((bench.clone(), e.clone()), app.bench.image_sort);
        app.bench.results.insert(key.clone(), api.bench_result(&bench, &e).into());
        let page = api.bench_entry_images(&bench, &e, sort.as_str(), 0, crate::bench::ENTRY_IMAGES_PAGE);
        app.bench.entry_images.insert(
            key,
            crate::bench::EntryImages { sort, page: page.into(), more: false, more_error: None, seq: 0 },
        );
    }
}

fn preload_label(app: &mut FoloApp, route: &Route) {
    preload_system(app);
    let api = app.store.api.clone();
    app.label.jobs = api.label_jobs().into();
    let agents = api.label_agents();
    if let Ok(list) = &agents {
        app.sync_default_label_agent(list);
    }
    app.label.agents = agents.into();
    if let Route::LabelJob(id) = route {
        app.label.images.insert(id.clone(), api.label_images(id, 0, 500).map(|p| p.images).into());
        app.label.logs.insert(id.clone(), api.label_logs(id).map(|r| r.lines).into());
    }
}

fn preload_world(app: &mut FoloApp, fail_last_frame: bool) {
    use crate::api::*;
    preload_system(app);
    let api = app.store.api.clone();
    let envs = api.world_envs();
    let datasets = api.world_datasets();
    let runs = api.world_runs();
    let models = api.world_models();
    if let Ok(list) = &datasets
        && let Some(first) = list.datasets.first()
    {
        app.world.selected_dataset_id = Some(first.id.clone());
    }
    if let Ok(list) = &runs
        && let Some(first) = list.runs.first()
    {
        app.world.selected_run_id = Some(first.id.clone());
        app.world.run_metrics.insert(first.id.clone(), api.world_run_metrics(&first.id).into());
    }
    if let Ok(list) = &models
        && let Some(first) = list.models.first()
    {
        app.world.selected_model_id = Some(first.id.clone());
        app.world.selected_model_detail_id = Some(first.id.clone());
        app.world.selected_env = "arena".into();
        app.world.solver = first.solver;
        app.world.denoise_steps = first.denoise_steps.clamp(1, 4);
        let req = CreateWorldSession {
            model_id: first.id.clone(),
            run_id: None,
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: app.world.seed },
            denoise_steps: Some(app.world.denoise_steps),
            solver: Some(app.world.solver),
            seed: app.world.seed,
            format: WorldStepFormat::Url,
        };
        if let Ok(mut sess) = api.world_create_session(&req) {
            let mut previous = None;
            for act in [WorldAction::Discrete(1), WorldAction::Discrete(2), WorldAction::Discrete(1)] {
                let sreq = WorldStepRequest {
                    action: act,
                    steps: 1,
                    denoise_steps: Some(app.world.denoise_steps),
                    solver: Some(app.world.solver),
                    format: WorldStepFormat::Url,
                };
                if let Ok(res) = api.world_step_session(&sess.id, &sreq) {
                    if fail_last_frame {
                        previous = Some((sess.step, sess.frame.url.clone()));
                    }
                    sess.step = res.step;
                    sess.frame = res.frame;
                    app.world.last_reward = res.reward;
                    app.world.last_done = res.done;
                    app.world.last_latency_ms = Some(res.latency_ms);
                    app.world.push_latency(res.latency_ms);
                    if let Some(rw) = res.reward {
                        app.world.push_reward(rw);
                    }
                }
            }
            let (displayed, url) = if let Some(last) = previous {
                app.world.session_error =
                    Some(ApiError::new("bad_response", "Couldn’t display the current frame."));
                last
            } else {
                (sess.step, sess.frame.url.clone())
            };
            if let Some(key) = url.as_deref().and_then(crate::world::frame_key_from_url)
                && let Ok(img_data) = api.world_session_frame(&sess.id, &key)
                && let Some(image) = crate::store::world_frame_image(img_data)
            {
                app.world.set_session_frame(displayed, image);
            }
            app.world.session = Some(sess);
        }
    }
    (app.world.envs, app.world.datasets, app.world.runs, app.world.models) =
        (envs.into(), datasets.into(), runs.into(), models.into());
}

fn preload_run_compare(app: &mut FoloApp) {
    let api = app.store.api.clone();
    let runs_res = api.runs();
    if let Ok(runs) = &runs_res {
        let ids = crate::screens::runs::compare_data::default_compare_runs(runs, None);
        for id in &ids {
            let spe = runs.iter().find(|r| &r.id == id).map_or(100, |r| r.steps_per_epoch);
            app.store
                .run_data
                .insert(id.clone(), api.metrics(id).map(|m| crate::store::RunData::new(m, spe)).into());
        }
        (app.run_compare.ids, app.run_compare.seeded) = (ids, true);
    }
    (app.store.runs, app.store.models) = (runs_res.into(), api.models().into());
}

fn preload_cloud(app: &mut FoloApp) {
    preload_system(app);
    let api = app.store.api.clone();
    (app.store.runs, app.cloud.providers, app.cloud.connections, app.cloud.instances) = (
        api.runs().into(),
        api.cloud_providers().into(),
        api.cloud_connections().into(),
        api.cloud_instances().into(),
    );
    if let Route::Run(id) = &app.route {
        app.store.install_logs(id, api.logs(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_all_review_scenarios_and_supported_compositions() {
        for scenario in ALL.iter().copied().chain([
            "overview+dark",
            "new-run+deleted",
            "new-run+deleted+light",
            "run-live+no-history",
            "run-cloud+training+dark",
            "dataset+filter+light",
        ]) {
            assert!(validate(scenario).is_ok(), "{scenario}: {:?}", validate(scenario));
        }
    }

    #[test]
    fn rejects_unknown_empty_wrong_screen_and_conflicting_modifiers() {
        for (input, expect) in [
            ("", "no such scenario"),
            ("nope-not-real", "no such scenario"),
            ("overview+ligth", "unknown modifier `ligth`"),
            ("overview+", "empty modifier"),
            ("overview++light", "empty modifier"),
            ("overview+hover", "does not apply to `overview`"),
            ("overview+silent", "requires `+cloud`"),
            ("overview+trouble", "requires `+cloud`"),
            ("overview+light+dark", "conflicting modifiers"),
        ] {
            assert!(validate(input).unwrap_err().contains(expect), "{input}");
        }
        assert!(validate("overview+cloud+silent").is_ok());
    }
}
