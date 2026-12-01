//! System endpoints and the mock's capabilities.

use std::sync::Arc;

use folo_server::api::*;
use folo_server::{MockStore, Options, Server};
use serde_json::Value;

use super::common::{Http, empty_req};

#[tokio::test]
async fn mock_system_capabilities_in_every_state() {
    use folo_server::mock::MockTensorCores as Tc;
    assert_eq!(
        ["", "on", "OFF", " none ", "0", "false", "bogus"].map(Tc::parse),
        [Tc::On, Tc::On, Tc::Off, Tc::None, Tc::None, Tc::None, Tc::On]
    );
    let system = |tc: Tc| async move {
        let c =
            Http(Server::new(Arc::new(MockStore::new().with_tensor_cores(tc)), Options::default()).router());
        let raw: Value = c.get("/api/system").await;
        let s: SystemResponse = serde_json::from_value(raw.clone()).unwrap();
        (raw, s)
    };

    let (raw, s) = system(Tc::On).await;
    let c = s.capabilities.expect("capabilities");
    assert_eq!((&*c.device, c.shader_f16, s.system.gpus[0].backend), ("gpu:0", true, GpuBackend::Vulkan));
    assert!(c.tensor_cores.available && c.tensor_cores.enabled && c.amp.available);
    assert!(
        raw["capabilities"]["tensor_cores"]["reason"].is_null()
            && raw["capabilities"]["amp"]["reason"].is_null()
    );

    let (_, s) = system(Tc::Off).await;
    let c = s.capabilities.unwrap();
    assert!(c.tensor_cores.available && !c.tensor_cores.enabled && !c.amp.available);
    let why = c.tensor_cores.reason.unwrap();
    assert!(why.starts_with("off (not requested"), "{why}");
    let amp = c.amp.reason.unwrap();
    assert!(amp.starts_with("mixed-precision training (amp) needs") && amp.contains(&why), "{amp}");

    let (_, s) = system(Tc::None).await;
    let c = s.capabilities.unwrap();
    assert!(!c.tensor_cores.available && !c.tensor_cores.enabled && !c.amp.available && c.shader_f16);
    assert!(c.tensor_cores.reason.unwrap().contains("no cooperative matrices"));
    assert!(c.amp.reason.unwrap().contains("tensor cores"));
    assert_eq!(s.system.gpus[0].backend, GpuBackend::Dx12);
}

#[tokio::test]
async fn system_endpoints() {
    let c = Http::mock_app();
    let h: Health = c.get("/api/health").await;
    assert_eq!((&*h.status, h.mock, &*h.api), ("ok", true, "v1"));
    let s: SystemInfo = c.get("/api/system").await;
    assert!(s.cpu.threads >= 1 && s.memory.total_bytes > 0 && s.gpus.len() == 1);
    assert_eq!(c.err_get("/api/nope", 404, "route_not_found").await.message, "no route for GET /api/nope");
    let e = c.err(empty_req("PUT", "/api/health"), 405, "method_not_allowed").await;
    assert_eq!(e.message, "PUT is not allowed on /api/health");
}
