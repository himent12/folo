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
    folo_track_list_free, folo_tracker_free, folo_tracker_new, folo_tracker_reset, folo_tracker_update,
    folo_version,
};
use folo_test_support::TestDir;

use crate::{cstr, last_err, path_cstr, save_tiny_v1, take_json};

#[test]
fn abi_version_library_version_and_devices_json() {
    assert_eq!(folo_abi_version(), FOLO_ABI_VERSION);
    let ver = unsafe { CStr::from_ptr(folo_version()) }.to_str().unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    let mut json_ptr: *mut c_char = ptr::null_mut();
    let rc = unsafe { folo_devices_json(&mut json_ptr) };
    assert_eq!(rc, FoloStatus::Ok.code());
    assert_eq!(last_err(), (None, None));
    let val = take_json(json_ptr);
    let devices = val["devices"].as_array().unwrap();
    assert!(devices.iter().any(|d| d["id"] == "cpu" && d["kind"] == "cpu"));
    assert!(val["default_device"].as_str().is_some());
}

#[test]
fn null_pointers_invalid_utf8_and_invalid_handles() {
    let dir = TestDir::new("ffi-soundness-nulls");
    let model_path = dir.join("tiny.folo");
    save_tiny_v1(&model_path, vec!["a".into(), "b".into()], 64, false);
    let model_c = path_cstr(&model_path);
    let cpu_opts = cstr(r#"{"device":"cpu"}"#);

    // Null out pointers
    assert_eq!(unsafe { folo_devices_json(ptr::null_mut()) }, FoloStatus::NullPointer.code());
    assert_eq!(last_err().1.as_deref(), Some("null_pointer"));
    assert_eq!(
        unsafe { folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );
    assert_eq!(unsafe { folo_tracker_new(ptr::null(), ptr::null_mut()) }, FoloStatus::NullPointer.code());

    // Null required string arguments (and out pointer is zeroed even if pre-filled with sentinel!)
    let mut det: *mut FoloDetector = ptr::without_provenance_mut(0xDEAD_BEE8);
    assert_eq!(
        unsafe { folo_detector_load(ptr::null(), cpu_opts.as_ptr(), &mut det) },
        FoloStatus::NullPointer.code()
    );
    assert!(det.is_null(), "out_detector must be cleared to NULL on error");

    // Invalid UTF-8
    let bad_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    assert_eq!(
        unsafe { folo_detector_load(bad_utf8.as_ptr().cast(), ptr::null(), &mut det) },
        FoloStatus::InvalidUtf8.code()
    );
    assert_eq!(last_err().1.as_deref(), Some("invalid_utf8"));
    assert_eq!(
        unsafe { folo_detector_load(model_c.as_ptr(), bad_utf8.as_ptr().cast(), &mut det) },
        FoloStatus::InvalidUtf8.code()
    );

    // Invalid / forged handles
    let bogus_det: *const FoloDetector = ptr::without_provenance(0xBAD0_0008);
    let mut json_ptr: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_info_json(bogus_det, &mut json_ptr) },
        FoloStatus::InvalidHandle.code()
    );
    assert_eq!(last_err().1.as_deref(), Some("invalid_handle"));

    let mut pred_ptr: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_predict_file(ptr::null(), model_c.as_ptr(), ptr::null(), &mut pred_ptr) },
        FoloStatus::InvalidHandle.code()
    );

    // Cross-type handle confusion: tracker handle passed to detector API and detector handle passed to tracker API.
    let mut trk: *mut FoloTracker = ptr::null_mut();
    assert_eq!(unsafe { folo_tracker_new(ptr::null(), &mut trk) }, FoloStatus::Ok.code());
    assert_eq!(
        unsafe { folo_detector_info_json(trk.cast::<FoloDetector>(), &mut json_ptr) },
        FoloStatus::InvalidHandle.code()
    );

    // Tracker update must validate the tracker handle BEFORE inspecting detections pointer.
    let mut list: *mut FoloTrackList = ptr::null_mut();
    assert_eq!(
        unsafe { folo_tracker_update(ptr::null_mut(), ptr::null(), 1, &mut list) },
        FoloStatus::InvalidHandle.code()
    );
    assert!(list.is_null());

    // Load a real detector and verify cross-type detector -> tracker rejection too.
    assert_eq!(
        unsafe { folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), &mut det) },
        FoloStatus::Ok.code()
    );
    assert!(!det.is_null());
    assert_eq!(unsafe { folo_tracker_reset(det.cast::<FoloTracker>()) }, FoloStatus::InvalidHandle.code());
    assert_eq!(
        unsafe { folo_tracker_update(det.cast::<FoloTracker>(), ptr::null(), 0, &mut list) },
        FoloStatus::InvalidHandle.code()
    );

    // Freeing a detector handle twice and using after free
    unsafe {
        folo_detector_free(det);
        folo_detector_free(det); // double-free safe
        folo_detector_free(ptr::null_mut());
    }
    assert_eq!(unsafe { folo_detector_info_json(det, &mut json_ptr) }, FoloStatus::InvalidHandle.code());

    // Freeing tracker twice and using after free
    unsafe {
        folo_tracker_free(trk);
        folo_tracker_free(trk);
        folo_tracker_free(ptr::null_mut());
    }
    assert_eq!(unsafe { folo_tracker_reset(trk) }, FoloStatus::InvalidHandle.code());

    // NULL frees on all result/string types are safe no-ops
    unsafe {
        folo_prediction_free(ptr::null_mut());
        folo_batch_prediction_free(ptr::null_mut());
        folo_track_list_free(ptr::null_mut());
        folo_string_free(ptr::null_mut());
    }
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

    let mut det: *mut FoloDetector = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_load(model_c.as_ptr(), cpu_opts.as_ptr(), &mut det) },
        FoloStatus::Ok.code()
    );

    let sample = [1u8; 16];
    let mut pred: *mut FoloPrediction = ptr::null_mut();

    // Overflowing dimensions
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                sample.as_ptr(),
                sample.len(),
                u32::MAX,
                u32::MAX,
                ptr::null(),
                &mut pred,
            )
        },
        FoloStatus::InvalidImage.code()
    );
    assert!(pred.is_null());

    // Mismatched RGB / RGBA byte length
    assert_eq!(
        unsafe { folo_detector_predict_rgb(det, sample.as_ptr(), 10, 2, 2, ptr::null(), &mut pred) },
        FoloStatus::InvalidImage.code()
    );
    assert_eq!(
        unsafe { folo_detector_predict_rgba(det, sample.as_ptr(), 12, 2, 2, ptr::null(), &mut pred) },
        FoloStatus::InvalidImage.code()
    );

    // Null image view & bad stride
    assert_eq!(
        unsafe { folo_detector_predict_image(det, ptr::null(), ptr::null(), &mut pred) },
        FoloStatus::NullPointer.code()
    );
    let bad_view = FoloImageView {
        data: sample.as_ptr(),
        data_len: sample.len(),
        width: 2,
        height: 2,
        channels: 3,
        stride_bytes: 4, // smaller than 2 * 3 = 6
    };
    assert_eq!(
        unsafe { folo_detector_predict_image(det, &bad_view, ptr::null(), &mut pred) },
        FoloStatus::InvalidImage.code()
    );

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
            unsafe { folo_detector_predict_rgb(det, sample.as_ptr(), 12, 2, 2, c.as_ptr(), &mut pred) },
            FoloStatus::InvalidConfig.code(),
            "expected invalid_config for {bad}"
        );
    }

    // Batch NULL array with small, huge (1 << 40), and usize::MAX counts must never OOM-abort or panic!
    let mut batch: *mut FoloBatchPrediction = ptr::null_mut();
    let huge_counts: &[usize] =
        if usize::BITS >= 64 { &[1, 1usize << 40, usize::MAX] } else { &[1, usize::MAX] };
    for &cnt in huge_counts {
        assert_eq!(
            unsafe { folo_detector_predict_batch_files(det, ptr::null(), cnt, ptr::null(), &mut batch) },
            FoloStatus::NullPointer.code(),
            "batch_files(NULL, {cnt}) must return NullPointer"
        );
        assert!(batch.is_null());
        assert_eq!(
            unsafe { folo_detector_predict_batch_rgb(det, ptr::null(), cnt, ptr::null(), &mut batch) },
            FoloStatus::NullPointer.code(),
            "batch_rgb(NULL, {cnt}) must return NullPointer"
        );
        assert!(batch.is_null());
    }
    // Non-NULL array with overflowing count must return InvalidConfig (never panic or abort).
    let dummy_path_ptr: *const c_char = model_c.as_ptr();
    assert_eq!(
        unsafe {
            folo_detector_predict_batch_files(det, &dummy_path_ptr, usize::MAX, ptr::null(), &mut batch)
        },
        FoloStatus::InvalidConfig.code()
    );
    assert!(batch.is_null());
    assert_eq!(
        unsafe { folo_detector_predict_batch_rgb(det, &bad_view, usize::MAX, ptr::null(), &mut batch) },
        FoloStatus::InvalidConfig.code()
    );
    assert!(batch.is_null());

    // Profile bad options must fail BEFORE touching disk (even when image_path does not exist).
    let mut prof: *mut c_char = ptr::null_mut();
    let bad_budget = cstr(r#"{"budget_ms":-1.0}"#);
    let missing_path = path_cstr(&dir.join("does-not-exist.png"));
    assert_eq!(
        unsafe { folo_detector_profile_file(det, missing_path.as_ptr(), bad_budget.as_ptr(), &mut prof) },
        FoloStatus::InvalidConfig.code()
    );
    assert!(prof.is_null());
    assert_eq!(
        unsafe { folo_detector_profile_rgb(det, ptr::null(), 3, 1, 1, ptr::null(), &mut prof) },
        FoloStatus::NullPointer.code()
    );

    // Tracker update NULL with num > 0
    let mut trk: *mut FoloTracker = ptr::null_mut();
    assert_eq!(unsafe { folo_tracker_new(ptr::null(), &mut trk) }, FoloStatus::Ok.code());
    let mut list: *mut FoloTrackList = ptr::null_mut();
    assert_eq!(
        unsafe { folo_tracker_update(trk, ptr::null::<FoloDetection>(), 2, &mut list) },
        FoloStatus::NullPointer.code()
    );

    // Export null arguments
    let fmt = cstr("folo");
    let out = path_cstr(&dir.join("out.folo"));
    assert_eq!(
        unsafe { folo_export(ptr::null(), fmt.as_ptr(), out.as_ptr(), ptr::null(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );
    assert_eq!(
        unsafe { folo_export(model_c.as_ptr(), ptr::null(), out.as_ptr(), ptr::null(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );
    assert_eq!(
        unsafe { folo_export(model_c.as_ptr(), fmt.as_ptr(), ptr::null(), ptr::null(), ptr::null_mut()) },
        FoloStatus::NullPointer.code()
    );

    unsafe {
        folo_tracker_free(trk);
        folo_detector_free(det);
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
        let rc = unsafe { folo_tracker_new(bad.as_ptr(), &mut trk) };
        assert_eq!(rc, FoloStatus::InvalidConfig.code());
        assert_eq!(last_err().1.as_deref(), Some("invalid_config"));
    });
    handle.join().unwrap();

    // Parent thread still holds its own error untouched.
    assert_eq!(last_err().1.as_deref(), Some("null_pointer"));
    folo_clear_error();
}
