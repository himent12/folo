//! Google Colab GPU offer discovery via `GET /v1beta/runtimespecs`.

use folo_api::{CloudAvailability, CloudOffer};
use serde::Deserialize;

use super::Colab;
use crate::{Error, ErrorKind, Result};

const GIB: u64 = 1 << 30;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ListRuntimeSpecsResponse {
    #[serde(default)]
    runtime_specs: Vec<RuntimeSpec>,
}

#[derive(Deserialize)]
struct RuntimeSpec {
    key: Option<RuntimeSpecKey>,
    #[serde(default)]
    eligible: bool,
}

#[derive(Deserialize)]
struct RuntimeSpecKey {
    #[serde(default)]
    variant: String,
    #[serde(default)]
    accelerator: String,
    #[serde(default)]
    shape: String,
}

/// Parses an offer id `<accelerator>` or `<accelerator>@<shape>` back into `(accelerator, shape)`.
pub(crate) fn parse_offer(offer_id: &str) -> Option<(&str, &str)> {
    let trimmed = offer_id.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
        return None;
    }
    match trimmed.split_once('@') {
        Some((acc, shape)) if !acc.is_empty() && !shape.is_empty() => Some((acc, shape)),
        Some(_) => None,
        None => Some((trimmed, "SHAPE_UNSPECIFIED")),
    }
}

/// Known Colab NVIDIA GPU display names, VRAM sizes (GiB), and sort ranks (cheapest / smallest CU burn first).
fn gpu_meta(accelerator: &str) -> (String, u64, u32) {
    match accelerator.to_ascii_uppercase().as_str() {
        "T4" => ("Tesla T4".into(), 16, 10),
        "L4" => ("L4".into(), 24, 20),
        "V100" => ("Tesla V100".into(), 16, 30),
        "A100" => ("A100".into(), 40, 40),
        "A100_80GB" | "A100-80GB" => ("A100 80GB".into(), 80, 50),
        "H100" => ("H100".into(), 80, 60),
        "G4" | "RTX_PRO_6000" | "RTX_PRO_6000_BLACKWELL" | "BLACKWELL" => {
            ("RTX PRO 6000 Blackwell".into(), 96, 70)
        }
        "B100" => ("B100 Blackwell".into(), 180, 75),
        "B200" | "NVIDIA_B200" => ("B200 Blackwell".into(), 180, 80),
        "GB200" => ("GB200 Blackwell".into(), 192, 85),
        other => (other.replace('_', " "), 0, 100),
    }
}

fn shape_label(shape: &str) -> Option<&'static str> {
    match shape {
        "SHAPE_HIGHMEM" => Some("High-RAM"),
        "SHAPE_STANDARD" => Some("Standard RAM"),
        _ => None,
    }
}

impl Colab {
    pub(crate) fn catalog(
        &self,
        token: &str,
        creds: &crate::google_auth::Credentials,
        quota_project: Option<&str>,
    ) -> Result<Vec<CloudOffer>> {
        let url = format!("{}/v1beta/runtimespecs", self.api_base);
        let headers = super::quota_headers(quota_project);
        let reply = self.api.get_with_headers(&url, token, &headers, &creds.secrets())?;
        if !reply.is_success() {
            return Err(self.failure(&reply, creds));
        }
        let body: ListRuntimeSpecsResponse = reply.json()?;
        let mut ranked: Vec<(u32, CloudOffer)> = Vec::new();
        for spec in body.runtime_specs {
            if !spec.eligible {
                continue;
            }
            let Some(key) = spec.key else { continue };
            if key.variant != "VARIANT_GPU"
                || key.accelerator.is_empty()
                || key.accelerator.eq_ignore_ascii_case("NONE")
            {
                continue;
            }
            let (gpu, vram_gib, rank) = gpu_meta(&key.accelerator);
            let id = if key.shape.is_empty() || key.shape == "SHAPE_UNSPECIFIED" {
                key.accelerator.clone()
            } else {
                format!("{}@{}", key.accelerator, key.shape)
            };
            let detail = match shape_label(&key.shape) {
                Some(s) => format!("Colab Compute Units · {s}"),
                None => "Colab Compute Units".into(),
            };
            let shape_rank = if key.shape == "SHAPE_HIGHMEM" { 1 } else { 0 };
            ranked.push((
                rank * 10 + shape_rank,
                CloudOffer {
                    id,
                    gpu: reply.scrub(&gpu),
                    gpu_count: 1,
                    vram_bytes: vram_gib * GIB,
                    price_per_hour: None,
                    region: None,
                    detail: Some(detail),
                    availability: CloudAvailability::High,
                },
            ));
        }
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
        let offers: Vec<CloudOffer> = ranked.into_iter().map(|(_, o)| o).collect();
        if offers.is_empty() {
            return Err(Error::new(
                ErrorKind::NoOffer,
                "Google Colab reported no eligible GPU runtime specs for this account",
            ));
        }
        Ok(offers)
    }
}
