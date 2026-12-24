//! Google Cloud Compute Engine GPU catalog and offer mapping (`<accelerator>@spot` / `<accelerator>@standard`).

use folo_api::{CloudAvailability, CloudOffer};
use serde::Deserialize;

use super::{Gcp, IMAGE, IMAGE_G2};
use crate::{Error, ErrorKind, Result};

const GIB: u64 = 1 << 30;
const DISK_PD_BALANCED: &str = "pd-balanced";
const DISK_HYPERDISK_BALANCED: &str = "hyperdisk-balanced";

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
    /// True for N1-attached GPUs (`guestAccelerators` required); false for G2/G4/A2/A3 where the machine type embeds the GPU.
    pub attach_accelerator: bool,
    /// Default GCP boot image family compatible with this machine series (overridable via `FOLO_CLOUD_GCP_IMAGE`).
    pub default_image: &'static str,
    /// GCE boot disk type supported by this machine series (`hyperdisk-balanced` for G4, `pd-balanced` for N1/G2/A2/A3).
    pub boot_disk_type: &'static str,
    /// Explicit GCE network interface type when required by the machine series (`Some("GVNIC")` for G4).
    pub nic_type: Option<&'static str>,
    /// Whether this machine type supports `STANDARD` on-demand provisioning without a reservation (false for `a3-highgpu-1g`).
    pub supports_standard: bool,
    pub vram_gib: u64,
    /// Reference US on-demand hourly price (USD, GPU + host VM combined).
    pub standard_usd_hr: f64,
    /// Reference US Spot hourly price (USD, GPU + host VM combined).
    pub spot_usd_hr: f64,
}

macro_rules! gpu_profiles {
    ($(($accel:expr, $name:expr, $mach:expr, $attach:expr, $img:expr, $disk:expr, $nic:expr, $std:expr, $vram:expr, $std_p:expr, $spot_p:expr)),* $(,)?) => {
        &[$(GpuProfile {
            accelerator: $accel, display_name: $name, machine_type: $mach, attach_accelerator: $attach,
            default_image: $img, boot_disk_type: $disk, nic_type: $nic, supports_standard: $std, vram_gib: $vram,
            standard_usd_hr: $std_p, spot_usd_hr: $spot_p,
        }),*]
    };
}

/// NVIDIA GPU profiles FOLO knows how to launch on Compute Engine.
///
/// Compute Engine's A4 B200 series only ships as an 8-GPU host (`a4-highgpu-8g`), so `nvidia-b200` is
/// intentionally omitted until multi-GPU worker offers are modelled.
pub(crate) const PROFILES: &[GpuProfile] = gpu_profiles![
    (
        "nvidia-tesla-t4",
        "Tesla T4",
        "n1-standard-4",
        true,
        IMAGE,
        DISK_PD_BALANCED,
        None,
        true,
        16,
        0.54,
        0.16
    ),
    ("nvidia-l4", "L4", "g2-standard-4", false, IMAGE_G2, DISK_PD_BALANCED, None, true, 24, 0.71, 0.28),
    (
        "nvidia-tesla-v100",
        "Tesla V100",
        "n1-standard-8",
        true,
        IMAGE,
        DISK_PD_BALANCED,
        None,
        true,
        16,
        2.86,
        0.86
    ),
    (
        "nvidia-tesla-a100",
        "A100 40GB",
        "a2-highgpu-1g",
        false,
        IMAGE,
        DISK_PD_BALANCED,
        None,
        true,
        40,
        3.67,
        1.10
    ),
    (
        "nvidia-a100-80gb",
        "A100 80GB",
        "a2-ultragpu-1g",
        false,
        IMAGE,
        DISK_PD_BALANCED,
        None,
        true,
        80,
        5.03,
        1.51
    ),
    (
        "nvidia-h100-80gb",
        "H100 80GB",
        "a3-highgpu-1g",
        false,
        IMAGE,
        DISK_PD_BALANCED,
        None,
        false,
        80,
        11.06,
        3.32
    ),
    (
        "nvidia-rtx-pro-6000",
        "RTX PRO 6000 Blackwell",
        "g4-standard-48",
        false,
        IMAGE_G2,
        DISK_HYPERDISK_BALANCED,
        Some("GVNIC"),
        true,
        96,
        4.50,
        1.74
    ),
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
        crate::sort_offers(&mut offers);
        if offers.is_empty() {
            return Err(Error::new(
                ErrorKind::NoOffer,
                format!("Google Cloud zone `{zone}` has no supported NVIDIA GPU accelerator types"),
            ));
        }
        Ok(offers)
    }
}
