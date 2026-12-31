//! Monocular depth against `FoloDepthModel::predict`, and pictures of depth maps against the native `colorize`.

use folo_data::dataset::depth::DepthMap;
use folo_nn::Module;
use folo_vision::depth::{Colormap, DepthRange, FoloDepthModel, colorize, depth_maps};
use folo_wasm::{DepthEstimator, DepthOptions, DepthPaintOptions, DepthPrediction, DepthResult};

use super::common::fill_named;
use super::*;

const RANGE: DepthRange = DepthRange { min_depth: 0.5, max_depth: 12.0 };

fn new_model(config: &ModelConfig, seed: u64) -> FoloDepthModel {
    let m = FoloDepthModel::new(config, RANGE, &mut Rng::seed(seed)).unwrap();
    randomize(&m, seed, m.detector().is_v2());
    // Logits with mean 0 and deviation 1, so that depths differ and stay away from the ends of the range.
    m.eval();
    let _g = no_grad();
    let logits = m.forward_logits(&Picture::new(90, 50).rect_input().0).unwrap().to_vec::<f32>().unwrap();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let center = mean(&logits);
    let scale = mean(&logits.iter().map(|v| (v - center).powi(2)).collect::<Vec<_>>()).sqrt().recip();
    let out = &m.decoder().out;
    out.weight.mul_scalar_assign(scale).unwrap();
    let bias = out.bias.as_ref().unwrap();
    bias.copy_from(&bias.add_scalar(-center).unwrap().mul_scalar(scale).unwrap()).unwrap();
    m
}

fn depth_file(config: &ModelConfig, seed: u64) -> Vec<u8> {
    let m = new_model(config, seed);
    save_to_bytes("wasm-depth", "m.folo", |p| m.save(p).unwrap())
}

cached_bytes!(pub(crate) depth_v1, depth_file(&v1(), 31));
cached_bytes!(depth_v2, depth_file(&ModelConfig::new_v2("n", 1).unwrap(), 32));

fn depth_estimator(bytes: Vec<u8>, backend: BackendChoice) -> DepthEstimator {
    block_on(DepthEstimator::load(bytes, load_options(backend))).unwrap()
}

fn native(bytes: Vec<u8>) -> FoloDepthModel {
    let mut m = FoloDepthModel::from_file(&FoloFile::from_bytes(bytes).unwrap(), Purpose::Inference).unwrap();
    m.fuse().unwrap();
    m
}

fn try_predict(picture: &Picture, m: &DepthEstimator, json: &str) -> Result<DepthResult, String> {
    block_on(m.predict(&picture.rgba, picture.w, picture.h, from_json(json)))
}

fn predict(picture: &Picture, m: &DepthEstimator, json: &str) -> DepthPrediction {
    try_predict(picture, m, json).unwrap().depth
}

fn size(map: &DepthMap) -> [u32; 2] {
    [map.width, map.height]
}

/// Largest difference between two maps, relative to the depth.
fn difference(a: &DepthMap, b: &DepthMap) -> f32 {
    assert_eq!(size(a), size(b));
    a.data.iter().zip(&b.data).map(|(a, b)| (a - b).abs() / b).fold(0.0, f32::max)
}

/// The summary is that of the map, whose depths differ and lie in the range of the model.
fn assert_summary(depth: &DepthPrediction, what: &str) {
    let DepthPrediction { map, min_depth, max_depth, mean_depth } = depth;
    assert!(map.data.iter().all(|&d| RANGE.contains(d)), "{what}");
    let mut sorted: Vec<_> = map.data.iter().map(|&d| f64::from(d)).collect();
    sorted.sort_by(f64::total_cmp);
    assert_eq!((*min_depth, *max_depth), (sorted[0], sorted[sorted.len() - 1]), "{what}");
    assert!((mean_depth - sorted.iter().sum::<f64>() / sorted.len() as f64).abs() < 1e-6, "{what}");
    assert!(max_depth - min_depth > 1.0, "{what}: needs depths that differ, {min_depth} to {max_depth}");
}

#[test]
fn depths_are_those_of_native_prediction() {
    // Wide, tall, and already as large as the network's input.
    let pictures = [(90, 50), (57, 130), (96, 96)].map(|(w, h)| Picture::new(w, h));
    for (bytes, name) in [(depth_v1(), "v1"), (depth_v2(), "v2")] {
        let model = depth_estimator(bytes.clone(), BackendChoice::Cpu);
        let reference = native(bytes);
        for picture in &pictures {
            let what = format!("{name} {}x{}", picture.w, picture.h);
            let square = predict(picture, &model, r#"{"rect":false}"#);
            let want = reference.predict(std::slice::from_ref(&picture.rgb), IMGSZ).unwrap().remove(0);
            assert_eq!(size(&square.map), [picture.w, picture.h], "{what}");
            assert!(square.map == want, "{what}: off by {}", difference(&square.map, &want));
            assert_summary(&square, &what);

            let _g = no_grad();
            let (input, lb) = picture.rect_input();
            let want = depth_maps(&reference.forward(&input).unwrap(), &[lb]).unwrap().remove(0);
            let rect = predict(picture, &model, "{}");
            assert!(rect.map == want, "{what} rect: off by {}", difference(&rect.map, &want));
            assert_eq!(rect.map == square.map, picture.w == picture.h, "{what}: `rect` is idle");
            assert_summary(&rect, &what);
        }
    }
}

#[test]
fn a_coarser_map_has_the_depths_at_the_centres_of_its_cells() {
    let model = depth_estimator(depth_v1(), BackendChoice::Cpu);
    let picture = Picture::new(288, 144);
    assert_eq!(predict(&picture, &model, r#"{"mapSize":288}"#), predict(&picture, &model, "{}"));
    for rect in [true, false] {
        let run = |size: u32| predict(&picture, &model, &format!(r#"{{"rect":{rect},"mapSize":{size}}}"#));
        let (full, coarse) = (run(288), run(96));
        assert_eq!([size(&full.map), size(&coarse.map)], [[288, 144], [96, 48]]);
        let centres = (0..48).flat_map(|y| (0..96).map(move |x| (3 * y + 1) * 288 + 3 * x + 1));
        let centres = centres.map(|i| full.map.data[i]).collect();
        let off = difference(&coarse.map, &DepthMap::new(96, 48, centres).unwrap());
        assert!(off < 1e-5, "rect {rect}: off by {off}");
        assert_summary(&coarse, "coarse");
    }

    let strip = Picture::new(2100, 4);
    let found = try_predict(&strip, &model, "{}").unwrap();
    assert_eq!((size(&found.depth.map), found.image.width, found.image.height), ([2048, 4], 2100, 4));
    for bad in [31, 8193] {
        let error = try_predict(&picture, &model, &format!(r#"{{"mapSize":{bad}}}"#)).unwrap_err();
        assert_eq!(error, format!("map_size must be in 32..=8192, got {bad}"));
    }
    for (w, h) in [(288, 143), (0, 144), (u32::MAX, u32::MAX)] {
        assert!(block_on(model.predict(&picture.rgba, w, h, DepthOptions::default())).is_err());
    }
}

#[test]
fn pictures_of_depth_maps_have_the_colours_of_the_native_ones() {
    // Depths, one twice, and values that are no depth.
    let none = [0.0, -1.0, f32::NAN, f32::INFINITY];
    let depths = [&[1.0, 2.5, 4.0, 4.0, 9.0, 0.3, 6.0, 7.5], &none[..]].concat();
    let map = DepthMap::new(4, 3, depths).unwrap();
    // As large as the map, larger by no whole number, and smaller.
    let pictures = [(4, 3), (11, 7), (3, 1)].map(|(w, h)| Picture::new(w, h));
    let mut seen = Vec::new();
    for (json, colormap, range, opacity) in [
        ("{}", Colormap::Turbo, None, None),
        (r#"{"colormap":"inferno"}"#, Colormap::Inferno, None, None),
        (r#"{"range":[2,5]}"#, Colormap::Turbo, Some([2.0, 5.0]), None),
        (r#"{"range":[0,20],"opacity":0.7}"#, Colormap::Turbo, Some([0.0, 20.0]), Some(0.7)),
        (r#"{"opacity":0}"#, Colormap::Turbo, None, Some(0.0)),
        (r#"{"opacity":1}"#, Colormap::Turbo, None, Some(1.0)),
        (r#"{"colormap":"turbo","range":null,"opacity":null,"unknown":1}"#, Colormap::Turbo, None, None),
    ] {
        let opts: DepthPaintOptions = from_json(json);
        let native = colorize(&map, colormap, range);
        let color = |i: usize| (i < 8).then(|| native.pixel(i as u32 % 4, i as u32 / 4));
        let layer = opts.colorize(&map).unwrap();
        assert_eq!(layer.len(), 4 * 12);
        let alpha = (opacity.unwrap_or(1.0) * 255.0f32).round() as u8;
        for (i, pixel) in layer.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(*pixel, color(i).map_or([0; 4], |[r, g, b]| [r, g, b, alpha]), "{json} {i}");
        }
        let opacity = opacity.unwrap_or(0.5);
        for picture in &pictures {
            let mut rgba = picture.rgba.clone();
            opts.overlay(&map, &mut rgba, picture.w, picture.h).unwrap();
            for (i, (got, before)) in
                rgba.as_chunks::<4>().0.iter().zip(picture.rgba.as_chunks::<4>().0).enumerate()
            {
                let cell = |v: usize, n: u32, cells: f32| ((v as f32 + 0.5) * cells / n as f32) as usize;
                let (x, y) = (i % picture.w as usize, i / picture.w as usize);
                let color = color(4 * cell(y, picture.h, 3.0) + cell(x, picture.w, 4.0));
                assert!(color.is_some() || got == before, "{json} {x} {y}: painted without a depth");
                assert_eq!(got[3], before[3], "{json} {x} {y}");
                for ((&got, &v), c) in got.iter().zip(before).zip(color.into_iter().flatten()) {
                    let want = f32::from(v) + (f32::from(c) - f32::from(v)) * opacity;
                    assert!((f32::from(got) - want).abs() <= 1.0, "{json} {x} {y}: {got}, not {want}");
                }
            }
        }
        seen.push(layer);
    }
    // Full opacity is the default of a picture on its own.
    assert_eq!((&seen[0], &seen[0]), (&seen[5], &seen[6]));
    seen.truncate(5);
    let distinct: std::collections::BTreeSet<_> = seen.iter().collect();
    assert_eq!(distinct.len(), seen.len(), "an option is idle");

    // One depth everywhere is all near, and a map without depths has no colours.
    let paint =
        |depth| DepthPaintOptions::default().colorize(&DepthMap::new(1, 1, vec![depth]).unwrap()).unwrap();
    let [r, g, b] = Colormap::Turbo.table()[255];
    assert_eq!((paint(3.0), paint(0.0)), (vec![r, g, b, 255], vec![0; 4]));

    // This depth is as close to the middle between the first two colours as an `f32` can be.
    let map = DepthMap::new(1, 1, vec![0.248_039_22]).unwrap();
    let opts = DepthPaintOptions { range: Some([-0.75, 0.25]), ..Default::default() };
    assert_eq!(opts.colorize(&map).unwrap()[..3], colorize(&map, Colormap::Turbo, opts.range).data[..]);
}

#[test]
fn painting_rejects_what_it_cannot_paint() {
    let picture = Picture::new(4, 2);
    let map = DepthMap::new(2, 1, vec![1.0, 2.0]).unwrap();
    let overlay = |map: &DepthMap, json: &str, h: u32| {
        from_json::<DepthPaintOptions>(json).overlay(map, &mut picture.rgba.clone(), 4, h).unwrap_err()
    };
    for (json, message) in [
        (r#"{"opacity":1.5}"#, "opacity must be in 0..=1, got 1.5"),
        (r#"{"range":[5,2]}"#, "range must be [near, far] with near < far and a finite span, got [5, 2]"),
        (r#"{"range":[2,2]}"#, "range must be [near, far] with near < far and a finite span, got [2, 2]"),
        (
            r#"{"range":[-3,-3.5]}"#,
            "range must be [near, far] with near < far and a finite span, got [-3, -3.5]",
        ),
    ] {
        assert_eq!(from_json::<DepthPaintOptions>(json).colorize(&map).unwrap_err(), message);
        assert_eq!(overlay(&map, json, 2), message);
    }
    // The last one has finite ends, but the distance between them is not.
    for range in [[0.0, f32::INFINITY], [f32::NEG_INFINITY, 1.0], [f32::NAN, 1.0], [f32::MIN, f32::MAX]] {
        let opts = DepthPaintOptions { range: Some(range), ..Default::default() };
        assert!(opts.colorize(&map).unwrap_err().contains("and a finite span, got ["), "{range:?}");
    }
    assert!(overlay(&map, "{}", 3).contains("RGBA bytes for a 4x3 image"));
    let empty = DepthMap::new(0, 3, Vec::new()).unwrap();
    assert_eq!(overlay(&empty, "{}", 2), "the depth map is empty (0x3)");
    for (width, height, values) in [(0, 1, 1), (2, 1, 1), (2, 2, 6)] {
        let odd = DepthMap { width, height, data: vec![1.0; values] };
        let message = format!("a {width}x{height} depth map cannot have {values} values");
        assert_eq!(overlay(&odd, "{}", 2), message);
        assert_eq!(DepthPaintOptions::default().colorize(&odd).unwrap_err(), message);
    }
    assert_json_err_all::<DepthPaintOptions>(&[
        r#"{"colormap":"jet"}"#,
        r#"{"range":[1]}"#,
        r#"{"range":[1,2,3]}"#,
        r#"{"range":"auto"}"#,
        r#"{"opacity":"half"}"#,
    ]);
}

#[test]
fn json_of_results_and_of_the_model() {
    let model = depth_estimator(depth_v1(), BackendChoice::Cpu);
    let found = try_predict(&Picture::new(40, 30), &model, r#"{"rect":null,"mapSize":null,"unknown":1}"#);
    let found = found.unwrap();
    assert_eq!(sorted_json_keys(&found), ["backend", "depth", "device", "image", "model_id", "timing"]);
    // JS adds the depths as a `Float32Array`, whose values the summary has to match exactly.
    let DepthPrediction { min_depth, max_depth, mean_depth, .. } = found.depth;
    assert_eq!(
        serde_json::to_value(&found.depth).unwrap(),
        serde_json::json!({
            "width": 40, "height": 30,
            "minDepth": min_depth, "maxDepth": max_depth, "meanDepth": mean_depth,
        })
    );
    assert_eq!((found.model_id.as_str(), found.backend, found.image.width), ("m_1", Backend::Cpu, 40));

    let info = model.info();
    assert_eq!((info.task.as_str(), info.arch.as_str(), info.imgsz), ("depth", "folo-n", IMGSZ));
    let json = serde_json::to_value(info).unwrap();
    assert_eq!(
        (&json["depthRange"], &json["classes"]),
        (&serde_json::json!([0.5, 12.0]), &serde_json::json!([]))
    );
    assert!(json.get("colors").is_none() && json.get("numProtos").is_none());
    assert_json_err_all::<DepthOptions>(&[r#"{"rect":1}"#, r#"{"mapSize":-1}"#, r#"{"mapSize":99.5}"#]);
}

#[test]
fn depths_that_are_no_numbers_are_an_error() {
    let m = new_model(&v1(), 33);
    assert_eq!(fill_named(&m, f32::NAN, |name| name == "depth.out.bias"), 1);
    let model =
        depth_estimator(save_to_bytes("wasm-depth", "nan.folo", |p| m.save(p).unwrap()), BackendChoice::Cpu);
    let error = try_predict(&Picture::new(40, 30), &model, "{}").unwrap_err();
    assert_eq!(error, "the network's depths are not finite numbers");
}

#[test]
fn webgpu_gives_the_depths_of_the_cpu() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(130, 100);
    for (bytes, precision, tolerance) in [
        (depth_v1(), Precision::F32, 1e-3),
        (depth_v2(), Precision::F32, 1e-3),
        (depth_v2(), Precision::F16, 0.03),
    ] {
        let want = predict(&picture, &depth_estimator(bytes.clone(), BackendChoice::Cpu), "{}");
        let load = LoadOptions { precision: Some(precision), ..load_options(BackendChoice::Webgpu) };
        let model = block_on(DepthEstimator::load(bytes, load)).unwrap();
        assert_eq!(model.info().precision == precision, model.info().precision_fallback.is_none());
        let got = try_predict(&picture, &model, "{}").unwrap();
        assert_eq!(got.backend, Backend::Webgpu);
        let off = difference(&got.depth.map, &want.map);
        assert!(off < tolerance, "{precision:?}: off by {off}");
        assert_summary(&got.depth, "WebGPU");
    }
}
