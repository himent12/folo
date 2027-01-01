//! Semantic segmentation and depth, compared with the engine's own models.

use std::cmp::Reverse;
use std::ffi::{CStr, c_char};
use std::path::Path;
use std::{ptr, slice};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::depth::DepthMap;
use folo_data::{Image, ImageFormat, write_image};
use folo_ffi::{
    FoloDepthModel, FoloDepthResult, FoloImageView, FoloPixelFormat, FoloSemsegModel, FoloSemsegResult,
    FoloStatus, folo_depth_free, folo_depth_info_json, folo_depth_load, folo_depth_predict_file,
    folo_depth_predict_image, folo_depth_result_free, folo_semseg_free, folo_semseg_info_json,
    folo_semseg_load, folo_semseg_predict_file, folo_semseg_predict_image, folo_semseg_result_free,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::ModelConfig;
use folo_vision::depth::{self, DepthRange};
use folo_vision::semseg::{ClassMask, FoloSemSegModel};

use crate::classify_obb::{test_images, warm_up_on_images};
use crate::real_models::has_gpu;
use crate::tasks::{CPU, IMGSZ, array, config, read, swapped};
use crate::{
    OwnedPtr, assert_fields, borrow_json, caller_frame, frame_kinds, last_err, output, path_cstr,
    synthetic_rgb_image, take_json,
};

/// One name needs escaping in JSON.
const GROUND: [&str; 6] = ["road", "\"sky\"", "tree é", "car", "wall", "water"];
const RANGE: DepthRange = DepthRange { min_depth: 0.25, max_depth: 40.0 };

pub(crate) fn save_semseg(path: &Path, is_v2: bool) {
    let config = ModelConfig { num_classes: GROUND.len(), ..config(is_v2) };
    let mut model = FoloSemSegModel::new(&config, &mut Rng::seed(59)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    model.detector.set_classes(GROUND.map(String::from).to_vec()).unwrap();
    model.detector.set_imgsz(IMGSZ);
    model.eval();
    model.save(path).unwrap();
}

pub(crate) fn save_depth(path: &Path, is_v2: bool) {
    let mut model = depth::FoloDepthModel::new(&config(is_v2), RANGE, &mut Rng::seed(61)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    model.set_imgsz(IMGSZ);
    model.eval();
    model.save(path).unwrap();
}

/// Replaces every value of the parameter `name`.
fn damage(model: &impl Module, name: &str, value: f32) {
    let params = model.named_parameters();
    let (_, param) = params.iter().find(|(n, _)| n == name).unwrap();
    let _guard = no_grad();
    let values = vec![value; param.dims().iter().product()];
    param.copy_from(&Tensor::from_vec(values, param.dims()).unwrap()).unwrap();
}

/// The sizes of [`test_images`], and images so thin that the network sees less than one cell of them.
fn pictures() -> Vec<Image> {
    let wide = synthetic_rgb_image(401, 40);
    let thin = Image { data: wide.data[..401 * 3 * 2].to_vec(), width: 401, height: 2 };
    let tall = synthetic_rgb_image(40, 300);
    let column = tall.data.chunks(120).flat_map(|row| &row[60..63]).copied().collect();
    let more = [thin, Image { data: column, width: 1, height: 300 }];
    test_images().into_iter().chain(more).collect()
}

pub(crate) fn open_semseg(path: &Path, opts: &CStr) -> OwnedPtr<FoloSemsegModel> {
    let path = path_cstr(path);
    OwnedPtr::new(
        output(|out| unsafe { folo_semseg_load(path.as_ptr(), opts.as_ptr(), out) }),
        folo_semseg_free,
    )
}

pub(crate) fn open_depth(path: &Path, opts: &CStr) -> OwnedPtr<FoloDepthModel> {
    let path = path_cstr(path);
    OwnedPtr::new(
        output(|out| unsafe { folo_depth_load(path.as_ptr(), opts.as_ptr(), out) }),
        folo_depth_free,
    )
}

#[track_caller]
pub(crate) fn segment(
    model: &OwnedPtr<FoloSemsegModel>,
    view: &FoloImageView,
    opts: &CStr,
) -> OwnedPtr<FoloSemsegResult> {
    OwnedPtr::new(
        output(|out| unsafe { folo_semseg_predict_image(model.as_ptr(), view, opts.as_ptr(), out) }),
        folo_semseg_result_free,
    )
}

#[track_caller]
pub(crate) fn measure(
    model: &OwnedPtr<FoloDepthModel>,
    view: &FoloImageView,
    opts: &CStr,
) -> OwnedPtr<FoloDepthResult> {
    OwnedPtr::new(
        output(|out| unsafe { folo_depth_predict_image(model.as_ptr(), view, opts.as_ptr(), out) }),
        folo_depth_result_free,
    )
}

fn class_map(result: &FoloSemsegResult) -> &[u8] {
    // SAFETY: The result owns this array until it is freed.
    unsafe { array(result.class_map, result.class_map_len) }
}

fn depths(result: &FoloDepthResult) -> &[f32] {
    // SAFETY: The result owns this array until it is freed.
    unsafe { array(result.depth, result.depth_len) }
}

/// Compares bits, and names the first difference instead of printing two maps.
#[track_caller]
fn assert_same_depths(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let differs = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(differs.map(|i| (i, got[i], want[i])), None);
}

#[track_caller]
pub(crate) fn assert_classes(result: &FoloSemsegResult, want: &ClassMask) -> serde_json::Value {
    let size = [result.width, result.height].map(|v| v as usize);
    assert_eq!((size, result.class_map_len), ([want.width(), want.height()], want.data().len()));
    assert!(class_map(result) == want.data(), "another class map");

    let count = |id: usize| want.data().iter().filter(|&&class| usize::from(class) == id).count();
    let mut sizes: Vec<_> = (0..GROUND.len()).map(|id| (id, count(id))).filter(|&(_, n)| n > 0).collect();
    sizes.sort_by_key(|&(id, n)| (Reverse(n), id));
    // SAFETY: As in `class_map`.
    let shares = unsafe { array(result.shares, result.num_shares) };
    let json = borrow_json(result.json);
    let listed = json["classes"].as_array().unwrap();
    assert_eq!((shares.len(), listed.len()), (sizes.len(), sizes.len()));
    for ((share, entry), (id, n)) in shares.iter().zip(listed).zip(sizes) {
        let fraction = n as f64 / want.data().len() as f64;
        assert_eq!((share.class_id as usize, share.pixels, share.fraction), (id, n as u64, fraction));
        // SAFETY: As above, for a NUL-terminated string.
        assert_eq!(unsafe { CStr::from_ptr(share.name) }.to_str().unwrap(), GROUND[id]);
        assert_fields!(entry; "class" => id, "name" => GROUND[id], "pixels" => n, "fraction" => fraction);
    }
    json
}

#[track_caller]
pub(crate) fn assert_depths(result: &FoloDepthResult, want: &DepthMap) -> serde_json::Value {
    assert_eq!((result.width, result.height), (want.width, want.height));
    assert_same_depths(depths(result), &want.data);

    let near = want.data.iter().copied().fold(f32::INFINITY, f32::min);
    let far = want.data.iter().copied().fold(0.0, f32::max);
    let mean = want.data.iter().map(|&d| f64::from(d)).sum::<f64>() / want.data.len() as f64;
    let stats = [result.min_depth, result.max_depth, result.mean_depth];
    assert_eq!(stats[..2], [near, far]);
    assert!((f64::from(stats[2]) - mean).abs() < 1e-6 * mean, "{stats:?} {mean}");
    assert!(RANGE.min_depth <= near && far <= RANGE.max_depth, "{stats:?}");
    let json = borrow_json(result.json);
    assert_eq!(["min", "max", "mean"].map(|k| read::<f32>(&json["depth"][k])), stats);
    json
}

#[test]
fn class_maps_match_the_engine_in_every_pixel_format() {
    let dir = TestDir::new("ffi-semseg");
    for is_v2 in [false, true] {
        let weights = dir.join(format!("semseg-{is_v2}.folo"));
        save_semseg(&weights, is_v2);
        let mut rust = FoloSemSegModel::open(&weights).unwrap();
        rust.fuse().unwrap();
        let predict = |img: &Image, size| rust.predict(slice::from_ref(img), size).unwrap().remove(0);
        let model = open_semseg(&weights, CPU);
        let info = take_json(output(|out| unsafe { folo_semseg_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "semseg", "family" => "folo-semseg", "arch" => rust.metadata().unwrap().arch, "device" => "cpu", "precision" => "f32", "imgsz" => IMGSZ, "in_channels" => 3, "num_classes" => 6, "classes" => GROUND, "ignore_index" => 255);

        let (mut most, mut order_matters) = (0, false);
        for (i, img) in pictures().into_iter().enumerate() {
            let want = predict(&img, IMGSZ);
            order_matters |= predict(&swapped(&img), IMGSZ) != want;
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let result = segment(&model, &view, c"");
                let json = assert_classes(result.get(), &want);
                most = most.max(result.get().num_shares);
                assert_fields!(json; "device" => "cpu", "precision" => "f32", "effective" => serde_json::json!({ "imgsz": IMGSZ, "rect": false }));
                assert_fields!(json["image"]; "width" => img.width, "height" => img.height);
                let t = result.get().timing;
                assert!(t.inference_ms > 0.0 && t.total_ms >= t.inference_ms);
                assert!((json["timing"]["total_ms"].as_f64().unwrap() - t.total_ms).abs() < 1e-3);
            }
        }
        assert!(most > 2, "too few classes to compare their order: {most}");
        assert!(order_matters, "a format that is read in the wrong order would pass too");

        // A file at another input size.
        let (img, file) = (&test_images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        let want = predict(img, 96);
        assert!(want != predict(img, IMGSZ), "`imgsz` changes nothing");
        let (path, opts) = (path_cstr(&file), cr#"{"imgsz":96,"detailed_timing":true}"#);
        let result = OwnedPtr::new(
            output(|out| unsafe {
                folo_semseg_predict_file(model.as_ptr(), path.as_ptr(), opts.as_ptr(), out)
            }),
            folo_semseg_result_free,
        );
        assert_eq!(assert_classes(result.get(), &want)["effective"]["imgsz"], 96);
    }
}

#[test]
fn depths_match_the_engine_in_every_pixel_format() {
    let dir = TestDir::new("ffi-depth");
    for is_v2 in [false, true] {
        let weights = dir.join(format!("depth-{is_v2}.folo"));
        save_depth(&weights, is_v2);
        let mut rust = depth::FoloDepthModel::open(&weights).unwrap();
        rust.fuse().unwrap();
        let predict = |img: &Image, size| rust.predict(slice::from_ref(img), size).unwrap().remove(0);
        let model = open_depth(&weights, CPU);
        let info = take_json(output(|out| unsafe { folo_depth_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "depth", "family" => "folo-depth", "arch" => rust.arch(), "device" => "cpu", "precision" => "f32", "imgsz" => IMGSZ, "in_channels" => 3, "num_classes" => 0, "classes" => serde_json::json!([]), "min_depth" => 0.25, "max_depth" => 40.0);

        for (i, img) in pictures().into_iter().enumerate() {
            let want = predict(&img, IMGSZ);
            assert!(want.data.iter().any(|d| *d != want.data[0]), "the same depth everywhere");
            assert!(predict(&swapped(&img), IMGSZ) != want);
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let result = measure(&model, &view, c"");
                let json = assert_depths(result.get(), &want);
                assert_fields!(json; "device" => "cpu", "precision" => "f32", "effective" => serde_json::json!({ "imgsz": IMGSZ, "rect": false }));
                assert_fields!(json["image"]; "width" => img.width, "height" => img.height);
                let t = result.get().timing;
                assert!(t.inference_ms > 0.0 && t.total_ms >= t.inference_ms);
            }
        }

        // A file at another input size.
        let (img, file) = (&test_images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        let (path, opts) = (path_cstr(&file), cr#"{"imgsz":96,"detailed_timing":true}"#);
        let result = OwnedPtr::new(
            output(|out| unsafe {
                folo_depth_predict_file(model.as_ptr(), path.as_ptr(), opts.as_ptr(), out)
            }),
            folo_depth_result_free,
        );
        assert_eq!(assert_depths(result.get(), &predict(img, 96))["effective"]["imgsz"], 96);
    }
}

/// Without a check, a class map would be class 0 everywhere and a depth map NaN.
#[test]
fn a_model_whose_outputs_are_not_finite_gives_an_error() {
    let dir = TestDir::new("ffi-semseg-depth-nan");
    let (_pixels, view) = caller_frame(&synthetic_rgb_image(64, 64), FoloPixelFormat::Rgb24, 0);
    #[track_caller]
    fn check(status: i32, is_null: bool, needle: &str) {
        assert_eq!((status, is_null), (FoloStatus::Internal.code(), true));
        let (message, code) = last_err();
        assert!(message.unwrap().contains(needle), "{:?}", last_err());
        assert_eq!(code.as_deref(), Some("internal"));
    }

    // The weights of the second file are finite. Their products are not.
    for (i, (name, value)) in
        [("decoder.out.bias", f32::NAN), ("decoder.out.weight", f32::MAX)].into_iter().enumerate()
    {
        let weights = dir.join(format!("semseg-{i}.folo"));
        save_semseg(&weights, false);
        let model = FoloSemSegModel::open(&weights).unwrap();
        damage(&model, name, value);
        model.save(&weights).unwrap();
        let model = open_semseg(&weights, CPU);
        let mut out = ptr::dangling_mut();
        let status = unsafe { folo_semseg_predict_image(model.as_ptr(), &view, ptr::null(), &mut out) };
        check(status, out.is_null(), "scores of the model are not finite numbers");
    }

    let weights = dir.join("depth.folo");
    save_depth(&weights, false);
    let model = depth::FoloDepthModel::open(&weights).unwrap();
    damage(&model, "depth.out.bias", f32::NAN);
    model.save(&weights).unwrap();
    let model = open_depth(&weights, CPU);
    let mut out = ptr::dangling_mut();
    let status = unsafe { folo_depth_predict_image(model.as_ptr(), &view, ptr::null(), &mut out) };
    check(status, out.is_null(), "depths of the model are not finite numbers");
}

#[test]
fn semantic_segmentation_and_depth_check_handles_pointers_images_and_options() {
    let dir = TestDir::new("ffi-semseg-depth-errors");
    let paths = [dir.join("semseg.folo"), dir.join("depth.folo")];
    save_semseg(&paths[0], false);
    save_depth(&paths[1], false);
    let (seg, dep) = (open_semseg(&paths[0], CPU), open_depth(&paths[1], CPU));
    let img = synthetic_rgb_image(20, 10);
    let (_pixels, good) = caller_frame(&img, FoloPixelFormat::Bgr24, 0);

    // The same call on both kinds of model.
    let call = |view: *const FoloImageView, opts: &CStr, want: FoloStatus| {
        let (mut s, mut d) = (ptr::dangling_mut(), ptr::dangling_mut());
        let status =
            [unsafe { folo_semseg_predict_image(seg.as_ptr(), view, opts.as_ptr(), &mut s) }, unsafe {
                folo_depth_predict_image(dep.as_ptr(), view, opts.as_ptr(), &mut d)
            }];
        assert_eq!(status, [want.code(); 2], "{opts:?}: {:?}", last_err());
        assert!(s.is_null() && d.is_null());
    };
    call(ptr::null(), c"", FoloStatus::NullPointer);
    for view in [
        FoloImageView { data: ptr::null(), ..good },
        FoloImageView { width: 0, ..good },
        FoloImageView { channels: 2, ..good },
        FoloImageView { data_len: good.data_len - 1, ..good },
        FoloImageView { stride_bytes: 59, ..good },
        FoloImageView { channels: FoloPixelFormat::Bgra32.code(), ..good },
    ] {
        let want = if view.data.is_null() { FoloStatus::NullPointer } else { FoloStatus::InvalidImage };
        call(&view, c"", want);
    }
    for opts in [c"[", cr#"{"imgsz":50}"#, cr#"{"conf":0.5}"#, cr#"{"top_k":1}"#] {
        call(&good, opts, FoloStatus::InvalidConfig);
    }

    // Options are checked before the file is opened.
    let missing = path_cstr(&dir.join("missing.png"));
    let (mut s, mut d) = (ptr::null_mut(), ptr::null_mut());
    for (opts, want) in [(cr#"{"imgsz":0}"#, FoloStatus::InvalidConfig), (c"", FoloStatus::Io)] {
        let (path, opts) = (missing.as_ptr(), opts.as_ptr());
        assert_eq!(unsafe { folo_semseg_predict_file(seg.as_ptr(), path, opts, &mut s) }, want.code());
        assert_eq!(unsafe { folo_depth_predict_file(dep.as_ptr(), path, opts, &mut d) }, want.code());
    }
    let null = FoloStatus::NullPointer.code();
    assert_eq!(unsafe { folo_semseg_predict_file(seg.as_ptr(), ptr::null(), ptr::null(), &mut s) }, null);
    assert_eq!(unsafe { folo_depth_predict_image(dep.as_ptr(), &good, ptr::null(), ptr::null_mut()) }, null);

    // int8 is for detectors.
    let int8 = cr#"{"precision":"int8"}"#;
    let (a, b) = (path_cstr(&paths[0]), path_cstr(&paths[1]));
    let (mut s, mut d) = (ptr::dangling_mut(), ptr::dangling_mut());
    let status = [unsafe { folo_semseg_load(a.as_ptr(), int8.as_ptr(), &mut s) }, unsafe {
        folo_depth_load(b.as_ptr(), int8.as_ptr(), &mut d)
    }];
    assert_eq!((status, s.is_null(), d.is_null()), ([FoloStatus::NotSupported.code(); 2], true, true));

    // Handles of another kind, freed handles and NULL.
    let mut json: *mut c_char = ptr::null_mut();
    let invalid = FoloStatus::InvalidHandle.code();
    let (seg_raw, depth_raw) = (seg.as_mut_ptr(), dep.as_mut_ptr());
    assert_eq!(unsafe { folo_semseg_info_json(depth_raw.cast(), &mut json) }, invalid);
    assert_eq!(unsafe { folo_depth_info_json(seg_raw.cast(), &mut json) }, invalid);
    unsafe {
        folo_semseg_free(seg_raw);
        folo_semseg_free(seg_raw);
        folo_depth_free(depth_raw);
        folo_semseg_free(ptr::null_mut());
        folo_depth_free(ptr::null_mut());
        folo_semseg_result_free(ptr::null_mut());
        folo_depth_result_free(ptr::null_mut());
    }
    call(&good, c"", FoloStatus::InvalidHandle);
}

#[test]
fn maps_match_the_engine_on_a_gpu_in_every_pixel_format() {
    if !has_gpu() {
        eprintln!("skipped: no GPU");
        return;
    }
    let dir = TestDir::new("ffi-semseg-depth-gpu");
    let paths = [dir.join("semseg.folo"), dir.join("depth.folo")];
    save_semseg(&paths[0], true);
    save_depth(&paths[1], true);
    let (seg_cpu, depth_cpu) = (open_semseg(&paths[0], CPU), open_depth(&paths[1], CPU));
    for (load, dtype) in
        [(cr#"{"device":"gpu:0"}"#, DType::F32), (cr#"{"device":"gpu:0","precision":"f16"}"#, DType::F16)]
    {
        let (seg, dep) = (open_semseg(&paths[0], load), open_depth(&paths[1], load));
        let info = take_json(output(|out| unsafe { folo_semseg_info_json(seg.as_ptr(), out) }));
        assert_eq!(info["device"], "gpu:0");
        // A GPU without f16 runs in f32, and then so does the engine here.
        let dtype = if info["precision"] == "f16" { dtype } else { DType::F32 };
        let mut rust_seg = FoloSemSegModel::open(&paths[0]).unwrap();
        let mut rust_depth = depth::FoloDepthModel::open(&paths[1]).unwrap();
        rust_seg.fuse().unwrap();
        rust_seg.to_device(Device::Gpu(0)).unwrap();
        rust_seg.to_dtype(dtype).unwrap();
        rust_depth.fuse().unwrap();
        rust_depth.to_device(Device::Gpu(0)).unwrap();
        rust_depth.to_dtype(dtype).unwrap();

        for (i, img) in pictures().into_iter().enumerate() {
            let classes = rust_seg.predict(slice::from_ref(&img), IMGSZ).unwrap().remove(0);
            let map = rust_depth.predict(slice::from_ref(&img), IMGSZ).unwrap().remove(0);
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                assert_classes(segment(&seg, &view, c"").get(), &classes);
                assert_depths(measure(&dep, &view, c"").get(), &map);
            }

            // The CPU says nearly the same. In f16, rounding moves a few pixels by more than the rest.
            let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Rgb24, 0);
            let (a, b) = (segment(&seg_cpu, &view, c""), measure(&depth_cpu, &view, c""));
            let same = class_map(a.get()).iter().zip(classes.data()).filter(|(a, b)| a == b).count();
            let pixels = map.data.len();
            assert!(same as f64 > 0.97 * pixels as f64, "{dtype} {}x{}: {same}", img.width, img.height);
            let (tolerance, enough) = if dtype == DType::F16 { (0.02, 0.97) } else { (0.001, 1.0) };
            let near = |(a, b): &(&f32, &f32)| f32::abs(*a - *b) <= tolerance * *b;
            let near = depths(b.get()).iter().zip(&map.data).filter(near).count();
            assert!(near as f64 >= enough * pixels as f64, "{dtype} {}x{}: {near}", img.width, img.height);
        }
    }
}
