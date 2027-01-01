//! The real store's `/api/system` `capabilities` agree with what a run would get: the trainer's own `amp_support`
//! for the device `auto` resolves to, the GPU context's tensor-core status (what `folo doctor` prints) and f16.
//!
//! Its own test binary: it asks for tensor cores before the shared GPU context exists, which would change every
//! other test in a shared process.

mod common;

use common::Http;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::Value;

#[tokio::test(flavor = "multi_thread")]
async fn real_capabilities_match_the_trainer() {
    folo_gpu::context::request_tensor_cores();
    let home = TestDir::new("real-system");
    let (app, _) = Http::real(home.to_path_buf());
    let read = || async {
        let raw: Value = app.get("/api/system").await;
        let c: Capabilities = serde_json::from_value(raw["capabilities"].clone()).expect("capabilities");
        (raw, c)
    };
    let (raw, c) = read().await;
    eprintln!("capabilities: {c:?}");
    for k in ["device", "shader_f16", "tensor_cores", "amp"] {
        assert!(raw["capabilities"].get(k).is_some(), "{k} missing: {raw}");
    }

    let device = folo_vision::train::resolve_device("auto").unwrap();
    assert_eq!(c.device, device.to_string());
    assert_eq!(folo_vision::train::resolve_devices("auto").unwrap(), [device], "training picks the same");
    // `gpu` is the adapter in any case, `auto` a software one only when somebody asks for it.
    if let Ok(ctx) = folo_gpu::GpuContext::shared() {
        assert_eq!(folo_vision::train::resolve_device("gpu").unwrap().to_string(), "gpu:0");
        let asked = folo_gpu::GpuOptions::from_env().adapter.is_some();
        let on_cpu = ctx.summary().is_software() && !asked;
        assert_eq!(device.is_cpu(), on_cpu, "{}", ctx.summary());
        assert!(!on_cpu || raw["gpus"].as_array().unwrap().is_empty(), "{raw}");
        assert_eq!(raw.get("gpu_pool").is_none(), on_cpu, "nothing ran on the software adapter: {raw}");
    }
    match folo_vision::train::amp_support(device) {
        Ok(()) => assert_eq!(c.amp, AmpSupport { available: true, reason: None }),
        Err(e) => assert_eq!(c.amp, AmpSupport { available: false, reason: Some(e.to_string()) }),
    }
    assert_eq!(c.shader_f16, folo_vision::predict::f16_unavailable(device).is_none());
    assert_eq!(c.tensor_cores.enabled, c.tensor_cores.reason.is_none(), "{c:?}");
    assert!(!c.tensor_cores.enabled || c.tensor_cores.available, "{c:?}");

    match folo_gpu::context_for(device) {
        None => {
            assert_eq!(c.device, "cpu");
            assert!(!c.tensor_cores.available && !c.amp.available && !c.shader_f16, "{c:?}");
            assert!(c.tensor_cores.reason.unwrap().starts_with("off"));
            assert!(c.amp.reason.unwrap().contains("the run is on the CPU"));
        }
        Some(ctx) => {
            assert_eq!(c.tensor_cores.available, ctx.summary().tensor_cores);
            assert_eq!(c.tensor_cores.enabled, ctx.tensor_cores());
            if let Some(why) = &c.tensor_cores.reason {
                assert_eq!(why, &ctx.tensor_cores_status(), "the status `folo doctor` prints");
            }
            let qualifies = folo_gpu::kernels::coop::adapter_unavailable_reason(ctx.adapter()).is_none();
            let no_f16 = std::env::var("FOLO_GPU_NO_F16").is_ok_and(|v| v != "0" && !v.is_empty());
            if qualifies && !no_f16 {
                assert!(c.tensor_cores.enabled && c.amp.available, "{c:?}");
                ctx.set_tensor_cores(false);
                let (_, off) = read().await;
                assert!(!ctx.tensor_cores(), "a GET switched the tensor cores back on");
                assert!(
                    !off.tensor_cores.enabled && off.tensor_cores.available && off.amp.available,
                    "{off:?}"
                );
                assert_eq!(off.tensor_cores.reason.as_deref(), Some("off (switched off at run time)"));
                folo_vision::train::amp_support(device).unwrap();
                assert!(ctx.tensor_cores(), "an amp run switches them on");
            } else {
                assert!(
                    !c.amp.available && c.amp.reason.as_deref().unwrap().contains("tensor cores"),
                    "{c:?}"
                );
            }
        }
    }
}
