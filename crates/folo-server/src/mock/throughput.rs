//! The mock's throughput table: measured rows for the sizes its finished runs trained and for folo-n predictions.

use folo_api::{Arch, InferPrecision};

use crate::throughput::{
    DeviceId, InferKey, InferRecord, Series, TableFile, TrainKey, TrainRecord, reference,
};
use crate::util::noise;

pub fn gpu() -> DeviceId {
    DeviceId { device: "gpu:0".into(), device_name: super::MOCK_GPU.into() }
}

pub fn cpu() -> DeviceId {
    DeviceId { device: "cpu".into(), device_name: reference::CPU_NAME.into() }
}

fn series(seed: u64, base: f64, spread: f64, count: u64) -> Series {
    let mut s = Series::default();
    for i in 0..count {
        s.push((base * (1.0 + spread * noise(&[seed, i]) as f64) * 10.0).round() / 10.0);
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn row(
    seed: u64,
    arch: Arch,
    imgsz: u32,
    amp: bool,
    m: (f64, u64),
    c: (f64, u64),
    v: (f64, u64),
    mem: u64,
    probes: u64,
    updated: &str,
) -> TrainRecord {
    TrainRecord {
        key: TrainKey { device: gpu(), arch, imgsz, batch: 16, amp },
        mosaic: series(seed, m.0, 0.04, m.1),
        close_mosaic: series(seed + 1, c.0, 0.03, c.1),
        val: series(seed + 2, v.0, 0.05, v.1),
        startup: series(seed + 3, 5.4, 0.2, v.1.min(3)),
        peak_vram_bytes: Some(mem),
        probes,
        updated: updated.into(),
    }
}

pub fn table() -> TableFile {
    use Arch::{N, S};
    TableFile {
        version: 1,
        training: vec![
            row(
                0x7c01,
                N,
                640,
                false,
                (212., 81),
                (219., 18),
                (281., 99),
                3_652_000_000,
                0,
                "2026-11-07T21:14:09Z",
            ),
            row(
                0x3c01,
                S,
                640,
                false,
                (108., 54),
                (0., 0),
                (146., 54),
                6_871_000_000,
                0,
                "2026-11-06T17:40:51Z",
            ),
            row(0x5a03, N, 320, true, (415., 1), (0., 0), (0., 0), 1_103_000_000, 1, "2026-11-08T04:02:33Z"),
        ],
        inference: vec![InferRecord {
            key: InferKey {
                device: gpu(),
                arch: N,
                imgsz: 640,
                precision: InferPrecision::F32,
                tensor_cores: false,
            },
            total: series(0x31aa, 6.1, 0.12, 214),
            inference: series(0x31ab, 3.1, 0.1, 214),
            updated: "2026-11-08T05:51:12Z".into(),
        }],
    }
}
