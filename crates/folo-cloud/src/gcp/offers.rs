//! Google Cloud Compute Engine GPU catalog and offer mapping (`<accelerator>@spot` / `<accelerator>@standard`).

use folo_api::{CloudAvailability, CloudOffer};
use serde::Deserialize;

use super::{Gcp, IMAGE, IMAGE_G2};
use crate::{Error, ErrorKind, Result};

const GIB: u64 = 1 << 30;

/// GCE provisioning tier for an offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    Standard,
    Spot,
}

impl Tier {
    pub fn suffix(self) -> &'static str {
        match self {
            Tier::Standard => "standard",
            Tier::Spot => "spot",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Tier::Standard => "Standard",
            Tier::Spot => "Spot (preemptible)",
        }
    }

    pub fn provisioning_model(self) -> &'static str {
        match self {
            Tier::Standard => "STANDARD",
            Tier::Spot => "SPOT",
        }
    }
}

/// Static hardware profile for one supported NVIDIA GPU accelerator type on Compute Engine.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuProfile {
    pub accelerator: &'static str,
    pub display_name: &'static str,
    pub machine_type: &'static str,
    /// True for N1-attached GPUs (`guestAccelerators` required); false for G2/A2/A3 where the machine type embeds the GPU.
    pub attach_accelerator: bool,
    /// Default GCP boot image family compatible with this machine series (overridable via `FOLO_CLOUD_GCP_IMAGE`).
    pub default_image: &'static str,
    /// Whether this machine type supports `STANDARD` on-demand provisioning without a reservation (false for `a3-highgpu-1g`).
    pub supports_standard: bool,
    pub vram_gib: u64,
    /// Reference US on-demand hourly price (USD, GPU + host VM combined).
    pub standard_usd_hr: f64,
    /// Reference US Spot hourly price (USD, GPU + host VM combined).
    pub spot_usd_hr: f64,
}

/// NVIDIA GPU profiles FOLO knows how to launch on Compute Engine.
pub(crate) const PROFILES: &[GpuProfile] = &[
    GpuProfile {
        accelerator: "nvidia-tesla-t4",
        display_name: "Tesla T4",
        machine_type: "n1-standard-4",
        attach_accelerator: true,
        default_image: IMAGE,
        supports_standard: true,
        vram_gib: 16,
        standard_usd_hr: 0.54,
        spot_usd_hr: 0.16,
    },
    GpuProfile {
        accelerator: "nvidia-l4",
        display_name: "L4",
        machine_type: "g2-standard-4",
        attach_accelerator: false,
        default_image: IMAGE_G2,
        supports_standard: true,
        vram_gib: 24,
        standard_usd_hr: 0.71,
        spot_usd_hr: 0.28,
    },
    GpuProfile {
        accelerator: "nvidia-tesla-v100",
        display_name: "Tesla V100",
        machine_type: "n1-standard-8",
        attach_accelerator: true,
        default_image: IMAGE,
        supports_standard: true,
        vram_gib: 16,
        standard_usd_hr: 2.86,
        spot_usd_hr: 0.86,
    },
    GpuProfile {
        accelerator: "nvidia-tesla-a100",
        display_name: "A100 40GB",
        machine_type: "a2-highgpu-1g",
        attach_accelerator: false,
        default_image: IMAGE,
        supports_standard: true,
        vram_gib: 40,
        standard_usd_hr: 3.67,
        spot_usd_hr: 1.10,
    },
    GpuProfile {
        accelerator: "nvidia-a100-80gb",
        display_name: "A100 80GB",
        machine_type: "a2-ultragpu-1g",
        attach_accelerator: false,
        default_image: IMAGE,
        supports_standard: true,
        vram_gib: 80,
        standard_usd_hr: 5.03,
        spot_usd_hr: 1.51,
    },
    GpuProfile {
        accelerator: "nvidia-h100-80gb",
        display_name: "H100 80GB",
        machine_type: "a3-highgpu-1g",
        attach_accelerator: false,
        default_image: IMAGE,
        supports_standard: false,
        vram_gib: 80,
        standard_usd_hr: 11.06,
        spot_usd_hr: 3.32,
    },
];

pub(crate) fn profile_of(accelerator: &str) -> Option<&'static GpuProfile> {
    PROFILES.iter().find(|p| p.accelerator == accelerator)
}

/// Parses an offer id `<accelerator>@spot` or `<accelerator>@standard`.
pub(crate) fn parse_offer(offer_id: &str) -> Option<(&'static GpuProfile, Tier)> {
    let (accel, tier) = offer_id.rsplit_once('@')?;
    let tier = match tier {
        "standard" => Tier::Standard,
        "spot" => Tier::Spot,
        _ => return None,
    };
    let profile = profile_of(accel)?;
    if tier == Tier::Standard && !profile.supports_standard {
        return None;
    }
    Some((profile, tier))
}

#[derive(Deserialize)]
struct AcceleratorList {
    #[serde(default)]
    items: Vec<AcceleratorItem>,
}

#[derive(Deserialize)]
struct AcceleratorItem {
    name: String,
    #[serde(default)]
    deprecated: Option<serde_json::Value>,
}

impl Gcp {
    pub(crate) fn catalog(
        &self,
        token: &str,
        creds: &crate::google_auth::Credentials,
        project: &str,
        zone: &str,
    ) -> Result<Vec<CloudOffer>> {
        let url = format!("{}/projects/{project}/zones/{zone}/acceleratorTypes", self.compute_base);
        let reply = self.api.get_with_headers(&url, token, &[], &creds.secrets())?;
        if !reply.is_success() {
            return Err(self.failure(&reply, creds));
        }
        let list: AcceleratorList = reply.json()?;
        let mut offers = Vec::new();
        for item in list.items {
            if item.deprecated.is_some() {
                continue;
            }
            let Some(profile) = profile_of(&item.name) else {
                continue;
            };
            for tier in [Tier::Spot, Tier::Standard] {
                if tier == Tier::Standard && !profile.supports_standard {
                    continue;
                }
                let price = match tier {
                    Tier::Spot => profile.spot_usd_hr,
                    Tier::Standard => profile.standard_usd_hr,
                };
                offers.push(CloudOffer {
                    id: format!("{}@{}", profile.accelerator, tier.suffix()),
                    gpu: profile.display_name.into(),
                    gpu_count: 1,
                    vram_bytes: profile.vram_gib * GIB,
                    price_per_hour: Some(price),
                    region: Some(zone.into()),
                    detail: Some(format!("{} · {}", tier.label(), profile.machine_type)),
                    availability: CloudAvailability::High,
                });
            }
        }
        offers.sort_by(|a, b| {
            let price = |o: &CloudOffer| o.price_per_hour.unwrap_or(0.0);
            price(a).total_cmp(&price(b)).then_with(|| a.gpu.cmp(&b.gpu)).then_with(|| a.id.cmp(&b.id))
        });
        if offers.is_empty() {
            return Err(Error::new(
                ErrorKind::NoOffer,
                format!("Google Cloud zone `{zone}` has no supported NVIDIA GPU accelerator types"),
            ));
        }
        Ok(offers)
    }
}
