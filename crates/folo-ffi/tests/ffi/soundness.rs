//! Soundness, pointer validation, UTF-8, overflow, handle-safety, and thread-isolation tests.

use std::ffi::{CStr, c_char};
use std::ptr;

use folo_ffi::{
    FOLO_ABI_VERSION, FoloBatchPrediction, FoloDetection, FoloDetector, FoloImageView, FoloPrediction,
    FoloStatus, FoloTrackList, FoloTracker, folo_abi_version, folo_batch_prediction_free, folo_clear_error,
    folo_detector_free, folo_detector_info_json, folo_detector_load, folo_detector_predict_batch_files,
    folo_detector_predict_batch_rgb, folo_detector_predict_file, folo_detector_predict_image,
    folo_detector_predict_rgb, folo_detector_predict_rgba, folo_detector_profile_file,
    folo_detector_profile_rgb, folo_devices_json, folo_export, folo_prediction_free, folo_string_free,
    folo_track_list_free, folo_tracker_free, folo_tracker_new, folo_tracker_reset, folo_tracker_skip_frames,
    folo_tracker_update, folo_version,
};
use folo_test_support::TestDir;

use crate::{OwnedPtr, cstr, last_err, path_cstr, save_tiny_v1, take_json};

macro_rules! rc {
    ($call:expr, $st:ident) => {
        assert_eq!(unsafe { $call }, FoloStatus::$st.code());
    };
    ($call:expr, $st:ident, null $out:expr) => {
        rc!($call, $st);
        assert!($out.is_null());
    };
    ($call:expr, $st:ident, $code:literal) => {
        rc!($call, $st);
        assert_eq!(last_err().1.as_deref(), Some($code));
    };
}

#[test]
fn abi_version_library_version_and_devices_json() {
    assert_eq!(folo_abi_version(), FOLO_ABI_VERSION);
    let ver = unsafe { CStr::from_ptr(folo_version()) }.to_str().unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    let mut json_ptr: *mut c_char = ptr::null_mut();
    rc!(folo_devices_json(&mut json_ptr), Ok);
    assert_eq!(last_err(), (None, None));
    let val = take_json(json_ptr);
    let devices = val["devices"].as_array().unwrap();
    assert!(devices.iter().any(|d| d["id"] == "cpu" && d["kind"] == "cpu"));
    assert!(val["default_device"].as_str().is_some());
}

#[test]
fn batch_files_validate_up_front_then_report_the_first_error_without_output() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(check_batch_errors);
}

fn check_batch_errors() {
    let dir = TestDir::new("ffi-batch-errors");
    let weights = dir.join("tiny.folo");
    save_tiny_v1(&weights, vec!["object".into()], 64, false);
    let det = crate::load(&weights, cr#"{"device":"cpu"}"#);
    let missing = dir.join("missing.png");
    let bad = dir.join("first.png");
    let later = dir.join("later.png");
    let mut png =
        folo_data::encode(&folo_data::Image::new(32, 32, [7; 3]), folo_data::ImageFormat::Png).unwrap();
    // Corrupt IDAT, leaving dimensions intact so both files reach the parallel decoder.
    let data = png.windows(4).position(|w| w == b"IDAT").unwrap() + 4;
    png[data] ^= 0xff;
    std::fs::write(&bad, &png).unwrap();
    std::fs::write(&later, &png).unwrap();
    let (a, b, m) = (path_cstr(&bad), path_cstr(&later), path_cstr(&missing));
    let check = |paths: [&CStr; 3], opts: &CStr, status: FoloStatus| {
        let ptrs = paths.map(CStr::as_ptr);
        let mut out = ptr::dangling_mut();
        let rc = unsafe {
            folo_detector_predict_batch_files(
                det.as_ptr(),
                ptrs.as_ptr(),
                ptrs.len(),
                opts.as_ptr(),
                &mut out,
            )
        };
        assert!(out.is_null());
        assert_eq!(rc, status.code());
        last_err().0.unwrap()
    };
    let invalid = cr#"{"nms_sigma":0.2}"#;
    assert!(check([&m, &a, c""], invalid, FoloStatus::InvalidConfig).contains("image_paths entry"));
    assert!(check([&m, &a, &b], invalid, FoloStatus::InvalidConfig).contains("nms_sigma"));
    for (paths, path, status) in [
        ([&*a, &*b, &*a], &bad, FoloStatus::InvalidImage),
        ([&*b, &*a, &*m], &later, FoloStatus::InvalidImage),
        ([&*m, &*a, &*b], &missing, FoloStatus::Io),
    ] {
        assert_eq!(check(paths, c"{}", status), folo_data::read_image(path).unwrap_err().to_string());
    }
    // Metadata succeeds but opening the regular file for reading fails.
    #[cfg(any(unix, windows))]
    let check_unreadable = || {
        assert_eq!(
            check([&a, &b, &m], c"{}", FoloStatus::InvalidImage),
            folo_data::read_image(&bad).unwrap_err().to_string()
        );
        assert_eq!(
            check([&b, &a, &m], c"{}", FoloStatus::Io),
            folo_data::read_image(&later).unwrap_err().to_string()
        );
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let _locked = std::fs::File::options().read(true).share_mode(0).open(&later).unwrap();
        check_unreadable();
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let original = later.metadata().unwrap().permissions();
        std::fs::set_permissions(&later, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Privileged test runners can still read files with mode 000.
        if std::fs::File::open(&later).is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied) {
            check_unreadable();
        }
        std::fs::set_permissions(&later, original).unwrap();
    }
}

#[test]
fn null_pointers_invalid_utf8_and_invalid_handles() {
    let dir = TestDir::new("ffi-soundness-nulls");
    let model_path = dir.join("tiny.folo");
    save_tiny_v1(&model_path, vec!["a".into(), "b".into()], 64, false);
    let model_c = path_cstr(&model_path);
    let cpu_opts = cstr(r#"{"device":"cpu"}"#);

    // Null out pointers
    rc!(folo_devices_json(ptr::null_mut()), NullPointer, "null_pointer");
    rc!(folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), ptr::null_mut()), NullPointer);
    rc!(folo_tracker_new(ptr::null(), ptr::null_mut()), NullPointer);

    // Null required string arguments (and out pointer is zeroed even if pre-filled with sentinel!)
    let mut det: *mut FoloDetector = ptr::without_provenance_mut(0xDEAD_BEE8);
    rc!(folo_detector_load(ptr::null(), cpu_opts.as_ptr(), &mut det), NullPointer);
    assert!(det.is_null(), "out_detector must be cleared to NULL on error");

    // Invalid UTF-8
    let bad_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    rc!(folo_detector_load(bad_utf8.as_ptr().cast(), ptr::null(), &mut det), InvalidUtf8, "invalid_utf8");
    rc!(folo_detector_load(model_c.as_ptr(), bad_utf8.as_ptr().cast(), &mut det), InvalidUtf8);

    // Invalid / forged handles
    let bogus_det: *const FoloDetector = ptr::without_provenance(0xBAD0_0008);
    let mut json_ptr: *mut c_char = ptr::null_mut();
    rc!(folo_detector_info_json(bogus_det, &mut json_ptr), InvalidHandle, "invalid_handle");

    let mut pred_ptr: *mut FoloPrediction = ptr::null_mut();
    rc!(folo_detector_predict_file(ptr::null(), model_c.as_ptr(), ptr::null(), &mut pred_ptr), InvalidHandle);

    // Cross-type handle confusion: tracker handle passed to detector API and detector handle passed to tracker API.
    let mut trk: *mut FoloTracker = ptr::null_mut();
    rc!(folo_tracker_new(ptr::null(), &mut trk), Ok);
    rc!(folo_detector_info_json(trk.cast::<FoloDetector>(), &mut json_ptr), InvalidHandle);

    // Tracker update must validate the tracker handle BEFORE inspecting detections pointer.
    let mut list: *mut FoloTrackList = ptr::null_mut();
    rc!(folo_tracker_update(ptr::null_mut(), ptr::null(), 1, &mut list), InvalidHandle);
    assert!(list.is_null());

    // Load a real detector and verify cross-type detector -> tracker rejection too.
    rc!(folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), &mut det), Ok);
    assert!(!det.is_null());
    // A malformed path must win over malformed profile options.
    let bad_options = cstr("{");
    rc!(
        folo_detector_profile_file(det, bad_utf8.as_ptr().cast(), bad_options.as_ptr(), &mut json_ptr),
        InvalidUtf8,
        "invalid_utf8"
    );
    assert!(json_ptr.is_null());
    rc!(folo_tracker_reset(det.cast::<FoloTracker>()), InvalidHandle);
    rc!(folo_tracker_skip_frames(det.cast::<FoloTracker>(), 1), InvalidHandle);
    rc!(folo_tracker_update(det.cast::<FoloTracker>(), ptr::null(), 0, &mut list), InvalidHandle);

    // Freeing detector and tracker twice and using after free, plus NULL frees on all result/string types.
    unsafe {
        folo_detector_free(det);
        folo_detector_free(det); // double-free safe
        folo_detector_free(ptr::null_mut());
        folo_tracker_free(trk);
        folo_tracker_free(trk);
        folo_tracker_free(ptr::null_mut());
        folo_prediction_free(ptr::null_mut());
        folo_batch_prediction_free(ptr::null_mut());
        folo_track_list_free(ptr::null_mut());
        folo_string_free(ptr::null_mut());
    }
    rc!(folo_detector_info_json(det, &mut json_ptr), InvalidHandle);
    rc!(folo_tracker_reset(trk), InvalidHandle);
    rc!(folo_tracker_skip_frames(trk, 1), InvalidHandle);
    folo_clear_error();
    assert_eq!(last_err(), (None, None));
}

#[test]
fn buffer_overflow_bad_options_and_export_null_validation() {
    let dir = TestDir::new("ffi-soundness-buffers");
    let model_path = dir.join("tiny.folo");
    save_tiny_v1(&model_path, vec!["box".into()], 64, false);
    let model_c = path_cstr(&model_path);
    let cpu_opts = cstr(r#"{"device":"cpu"}"#);

    let mut raw_det: *mut FoloDetector = ptr::null_mut();
    rc!(folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), &mut raw_det), Ok);
    let det = OwnedPtr::new(raw_det, folo_detector_free);
    let d = det.as_ptr();

    let sample = [1u8; 16];
    let mut pred: *mut FoloPrediction = ptr::null_mut();

    // Overflowing dimensions & mismatched RGB / RGBA byte length
    rc!(folo_detector_predict_rgb(d, sample.as_ptr(), sample.len(), u32::MAX, u32::MAX, ptr::null(), &mut pred), InvalidImage, null pred);
    rc!(folo_detector_predict_rgb(d, sample.as_ptr(), 10, 2, 2, ptr::null(), &mut pred), InvalidImage);
    rc!(folo_detector_predict_rgba(d, sample.as_ptr(), 12, 2, 2, ptr::null(), &mut pred), InvalidImage);

    // Null image view & bad stride
    rc!(folo_detector_predict_image(d, ptr::null(), ptr::null(), &mut pred), NullPointer);
    let bad_view = FoloImageView {
        data: sample.as_ptr(),
        data_len: sample.len(),
        width: 2,
        height: 2,
        channels: 3,
        stride_bytes: 4,
    };
    rc!(folo_detector_predict_image(d, &bad_view, ptr::null(), &mut pred), InvalidImage);

    // Invalid JSON / unknown field / bad preset
    for bad in [
        "{not json",
        r#"{"unknown_option":true}"#,
        r#"{"preset":"ultra"}"#,
        r#"{"conf":1.5}"#,
        r#"{"imgsz":65}"#,
    ] {
        let c = cstr(bad);
        assert_eq!(
            unsafe { folo_detector_predict_rgb(d, sample.as_ptr(), 12, 2, 2, c.as_ptr(), &mut pred) },
            FoloStatus::InvalidConfig.code(),
            "expected invalid_config for {bad}"
        );
    }

    // Batch NULL array with small, huge (1 << 40), and usize::MAX counts must never OOM-abort or panic!
    let mut batch: *mut FoloBatchPrediction = ptr::null_mut();
    let huge_counts: &[usize] =
        if usize::BITS >= 64 { &[1, 1usize << 40, usize::MAX] } else { &[1, usize::MAX] };
    for &cnt in huge_counts {
        rc!(folo_detector_predict_batch_files(d, ptr::null(), cnt, ptr::null(), &mut batch), NullPointer, null batch);
        rc!(folo_detector_predict_batch_rgb(d, ptr::null(), cnt, ptr::null(), &mut batch), NullPointer, null batch);
    }
    // Non-NULL array with overflowing count must return InvalidConfig (never panic or abort).
    let dummy_path_ptr: *const c_char = model_c.as_ptr();
    rc!(folo_detector_predict_batch_files(d, &dummy_path_ptr, usize::MAX, ptr::null(), &mut batch), InvalidConfig, null batch);
    rc!(folo_detector_predict_batch_rgb(d, &bad_view, usize::MAX, ptr::null(), &mut batch), InvalidConfig, null batch);

    // Profile bad options must fail BEFORE touching disk (even when image_path does not exist).
    let mut prof: *mut c_char = ptr::null_mut();
    let bad_budget = cstr(r#"{"budget_ms":-1.0}"#);
    let missing_path = path_cstr(&dir.join("does-not-exist.png"));
    rc!(folo_detector_profile_file(d, missing_path.as_ptr(), bad_budget.as_ptr(), &mut prof), InvalidConfig, null prof);
    rc!(folo_detector_profile_rgb(d, ptr::null(), 3, 1, 1, ptr::null(), &mut prof), NullPointer);

    // Tracker update NULL with num > 0
    let mut raw_trk: *mut FoloTracker = ptr::null_mut();
    rc!(folo_tracker_new(ptr::null(), &mut raw_trk), Ok);
    let trk = OwnedPtr::new(raw_trk, folo_tracker_free);
    let mut list: *mut FoloTrackList = ptr::null_mut();
    rc!(folo_tracker_update(trk.as_mut_ptr(), ptr::null::<FoloDetection>(), 2, &mut list), NullPointer);

    // Export null arguments
    let fmt = cstr("folo");
    let out = path_cstr(&dir.join("out.folo"));
    for (m, f, o) in [
        (ptr::null(), fmt.as_ptr(), out.as_ptr()),
        (model_c.as_ptr(), ptr::null(), out.as_ptr()),
        (model_c.as_ptr(), fmt.as_ptr(), ptr::null()),
    ] {
        rc!(folo_export(m, f, o, ptr::null(), ptr::null_mut()), NullPointer);
    }
}

#[test]
fn thread_local_last_error_is_isolated_across_threads() {
    let _ = unsafe { folo_devices_json(ptr::null_mut()) };
    assert_eq!(last_err().1.as_deref(), Some("null_pointer"));

    let handle = std::thread::spawn(|| {
        // Fresh thread has no error set.
        assert_eq!(last_err(), (None, None));
        let bad = cstr("invalid");
        let mut trk: *mut FoloTracker = ptr::null_mut();
        rc!(folo_tracker_new(bad.as_ptr(), &mut trk), InvalidConfig, "invalid_config");
    });
    handle.join().unwrap();

    // Parent thread still holds its own error untouched.
    assert_eq!(last_err().1.as_deref(), Some("null_pointer"));
    folo_clear_error();
}
