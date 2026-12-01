//! Inference endpoints: ETag-revalidated model weights and JSON/multipart `/api/predict`.

use std::time::Duration;

use crate::api::*;

use super::HttpBackend;
use super::transport::seg;

impl HttpBackend {
    pub(super) fn model_weights_for(&self, id: &str, etag: Option<&str>) -> ApiResult<Option<Weights>> {
        let url = self.url(&format!("/models/{}/weights?format=f16", seg(id)));
        // Initial export may take minutes; revalidations fail fast so a loaded copy can run.
        let headers = if etag.is_some() { 15 } else { 300 };
        let mut req = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(2)))
            .timeout_recv_response(Some(Duration::from_secs(headers)))
            .timeout_global(Some(Duration::from_secs(600)))
            .build()
            .new_agent()
            .get(&url);
        if let Some(e) = etag {
            req = req.header("If-None-Match", e);
        }
        let resp = req.call().map_err(|e| self.unreachable(&e))?;
        if resp.status().as_u16() == 304 {
            return Ok(None);
        }
        let mut resp = self.check_status(resp)?;
        let etag = resp.headers().get("etag").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(2 << 30)
            .read_to_vec()
            .map_err(|e| self.body_failed(e, ""))?;
        Ok(Some(Weights { bytes, etag }))
    }

    pub(super) fn predict_for(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        let per_class = req.per_class_conf.as_ref().filter(|m| !m.is_empty());
        match &req.input {
            PredictInput::Dataset { dataset_id, image_id } => {
                #[derive(serde::Serialize)]
                struct JsonPredictBody<'a> {
                    #[serde(flatten)]
                    base: folo_api::PredictRequest,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    per_class_conf: Option<&'a std::collections::BTreeMap<u32, f32>>,
                    #[serde(skip_serializing_if = "std::ops::Not::not")]
                    conf_inclusive: bool,
                }
                self.post(
                    "/predict",
                    &JsonPredictBody {
                        base: folo_api::PredictRequest {
                            model_id: req.model_id.clone(),
                            dataset_id: dataset_id.clone(),
                            image_id: image_id.clone(),
                            conf: req.conf,
                            iou: req.iou,
                            max_det: req.max_det,
                        },
                        per_class_conf: per_class,
                        conf_inclusive: req.conf_inclusive,
                    },
                )
            }
            PredictInput::File { name, bytes } => {
                let boundary = format!("folo-{:016x}", crate::synth::hash(name) ^ bytes.len() as u64);
                let mut body = Vec::with_capacity(bytes.len() + 1024);
                let mut field = |k: &str, v: &str| {
                    body.extend_from_slice(
                        format!(
                            "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                        )
                        .as_bytes(),
                    );
                };
                field("model_id", &req.model_id);
                field("conf", &req.conf.to_string());
                field("iou", &req.iou.to_string());
                field("max_det", &req.max_det.to_string());
                if let Some(encoded) = per_class.and_then(|m| serde_json::to_string(m).ok()) {
                    field("per_class_conf", &encoded);
                }
                if req.conf_inclusive {
                    field("conf_inclusive", "true");
                }
                let safe_name = name.replace(['"', '\r', '\n'], "_");
                body.extend_from_slice(
                    format!(
                        "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{safe_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                    )
                    .as_bytes(),
                );
                body.extend_from_slice(bytes);
                body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                let resp = self
                    .agent
                    .post(&self.url("/predict"))
                    .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
                    .send(&body[..])
                    .map_err(|e| self.unreachable(&e))?;
                self.decode(resp)
            }
        }
    }
}
