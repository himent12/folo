//! Estimating a run's wall time and peak GPU memory from the throughput table.

use folo_api::{Arch, Confidence, EstimateBasis, EstimatePhase, PhaseKind, RunEstimate, ThroughputSource};

use super::{DeviceId, Series, TrainRecord, r1, r2, reference};

/// Inputs needed by [`estimate`].
#[derive(Clone, Debug)]
pub struct EstimateInput {
    pub device: DeviceId,
    pub arch: Arch,
    pub imgsz: u32,
    pub amp: bool,
    pub batch: u32,
    pub epochs: u32,
    pub mosaic: bool,
    pub close_mosaic_epochs: u32,
    pub train_images: u64,
    pub val_images: u64,
}

crate::util::delegate_methods! {
    pub(super) fn compute(arch: Arch, imgsz: u32) -> f64 => crate::models::gflops_640(arch) * (imgsz as f64 / 640.0).powi(2);
    /// Batch-1 latency growth factor for a model of `q` times the compute.
    pub fn latency_growth(q: f64) -> f64 => if q >= 1.0 { q.min(4.0).powf(0.35) * (q / 4.0).max(1.0).powf(0.8) } else { q.powf(0.1) };
    /// Scales a rate measured at `from` `(arch, imgsz)` to `to` by [`slowdown`].
    pub fn scale_rate(rate: f64, from: (Arch, u32), to: (Arch, u32)) -> f64 => rate / slowdown(compute(to.0, to.1) / compute(from.0, from.1));
}

/// Slowdown factor for a model of `q` times the compute (`q < 1`: faster).
pub fn slowdown(q: f64) -> f64 {
    if q >= 1.0 {
        q.min(4.0).powf(0.55) * (q / 4.0).max(1.0).powf(0.8)
    } else {
        let p = 1.0 / q;
        1.0 / (p.min(4.0).powf(0.55) * (p / 4.0).max(1.0).powf(0.25))
    }
}

fn peak_vram(records: &[TrainRecord], input: &EstimateInput) -> (Option<u64>, Option<ThroughputSource>) {
    let ref_mem = |batch| reference::memory(input.arch, input.imgsz, batch, input.amp) as f64;
    match records
        .iter()
        .filter(|r| {
            r.key.device == input.device
                && (r.key.arch, r.key.imgsz, r.key.amp) == (input.arch, input.imgsz, input.amp)
        })
        .filter_map(|r| Some((r.key.batch, r.peak_vram_bytes?)))
        .min_by_key(|(b, _)| (*b as i64 - input.batch as i64).unsigned_abs())
    {
        Some((batch, bytes)) => (
            Some((bytes as f64 * ref_mem(input.batch) / ref_mem(batch)) as u64),
            Some(ThroughputSource::Measured),
        ),
        None => (Some(ref_mem(input.batch) as u64), Some(ThroughputSource::Reference)),
    }
}

struct BasisRates {
    mosaic: f64,
    close: f64,
    val: f64,
    val_source: ThroughputSource,
    startup_s: f64,
    confidence: Confidence,
    band: (f64, f64),
    basis: EstimateBasis,
}

fn resolve_basis(records: &[TrainRecord], input: &EstimateInput, gpu: bool, amp: bool) -> BasisRates {
    let d = &input.device;
    let rt = reference::train(gpu, input.arch, input.imgsz, amp);
    let c = compute(input.arch, input.imgsz);
    let dist = |r: &TrainRecord| {
        (compute(r.key.arch, r.key.imgsz) / c).ln().abs()
            + 0.5 * (r.key.batch.max(1) as f64 / input.batch.max(1) as f64).ln().abs()
            + if r.key.amp == amp { 0.0 } else { 1.5 }
    };
    let Some(m) = records
        .iter()
        .filter(|r| r.key.device == *d && !(r.mosaic.is_empty() && r.close_mosaic.is_empty()))
        .min_by(|a, b| dist(a).total_cmp(&dist(b)))
    else {
        let elsewhere =
            if reference::same_hardware(d) { "" } else { "; not measured on this device, which differs" };
        return BasisRates {
            mosaic: rt.mosaic,
            close: rt.close_mosaic,
            val: rt.val,
            val_source: ThroughputSource::Reference,
            startup_s: rt.startup_s,
            confidence: Confidence::Low,
            band: reference::band(d),
            basis: EstimateBasis {
                source: ThroughputSource::Reference,
                arch: input.arch,
                imgsz: input.imgsz,
                batch: input.batch,
                amp,
                measured_on: (if gpu { reference::GPU_NAME } else { reference::CPU_NAME }).to_string(),
                samples: 0,
                updated: None,
                exact: true,
                note: format!("{}{elsewhere}", rt.note),
            },
        };
    };

    let exact =
        (m.key.arch, m.key.imgsz, m.key.batch, m.key.amp) == (input.arch, input.imgsz, input.batch, amp);
    let rm = reference::train(gpu, m.key.arch, m.key.imgsz, m.key.amp);
    let carry = |s: &Series, ref_m: f64, ref_t: f64| s.median().map(|v| v * ref_t / ref_m);
    let mosaic = carry(&m.mosaic, rm.mosaic, rt.mosaic)
        .or_else(|| carry(&m.close_mosaic, rm.close_mosaic, rt.mosaic))
        .expect("a basis has a rate");
    let close = carry(&m.close_mosaic, rm.close_mosaic, rt.close_mosaic)
        .or_else(|| carry(&m.mosaic, rm.mosaic, rt.close_mosaic))
        .expect("a basis has a rate");
    let (val, val_source) = carry(&m.val, rm.val, rt.val)
        .map_or((rt.val, ThroughputSource::Reference), |v| (v, ThroughputSource::Measured));
    let startup_s = m.startup.median().filter(|_| exact).unwrap_or(rt.startup_s);
    let main = if input.mosaic && input.close_mosaic_epochs * 2 < input.epochs && !m.mosaic.is_empty() {
        &m.mosaic
    } else if !m.close_mosaic.is_empty() {
        &m.close_mosaic
    } else {
        &m.mosaic
    };
    let samples = m.mosaic.count + m.close_mosaic.count;
    let far = m.key.amp != amp || dist(m) > 4f64.ln() + 1e-9;
    let (confidence, band) = if exact {
        let med = main.median().unwrap_or(1.0);
        let (slow, fast) = main.spread().unwrap_or((med, med));
        let (conf, min_lo, min_hi) =
            if samples >= 3 { (Confidence::High, 0.9, 1.1) } else { (Confidence::Medium, 0.8, 1.3) };
        (conf, ((med / fast).min(min_lo), (med / slow).max(min_hi)))
    } else if far {
        (Confidence::Low, (0.6, 1.8))
    } else {
        (Confidence::Medium, (0.75, 1.4))
    };
    let probes = m.probes.min(samples);
    let what = match (samples - probes, probes) {
        (e, 0) => format!("{e} epochs of runs"),
        (0, p) => format!("{p} benchmark probes"),
        (e, p) => format!("{e} epochs of runs and {p} benchmark probes"),
    };
    let amp_s = |on| if on { " amp" } else { "" };
    let note = if exact {
        format!("measured on this device with these settings: {what}")
    } else {
        format!(
            "measured on this device for {} {} px batch {}{} ({what}), carried to {} {} px batch {}{} by \
             the reference's ratio between the two",
            m.key.arch.as_str(),
            m.key.imgsz,
            m.key.batch,
            amp_s(m.key.amp),
            input.arch.as_str(),
            input.imgsz,
            input.batch,
            amp_s(amp),
        )
    };
    BasisRates {
        mosaic,
        close,
        val,
        val_source,
        startup_s,
        confidence,
        band,
        basis: EstimateBasis {
            source: ThroughputSource::Measured,
            arch: m.key.arch,
            imgsz: m.key.imgsz,
            batch: m.key.batch,
            amp: m.key.amp,
            measured_on: m.key.device.device_name.clone(),
            samples,
            updated: Some(m.updated.clone()),
            exact,
            note,
        },
    }
}

/// Estimates a run's wall time and peak GPU memory from `records` (falling back to [`reference`]).
pub fn estimate(records: &[TrainRecord], input: &EstimateInput) -> RunEstimate {
    let d = &input.device;
    let gpu = d.is_gpu();
    let b = resolve_basis(records, input, gpu, input.amp && gpu);
    let close_epochs = if input.mosaic { input.close_mosaic_epochs.min(input.epochs) } else { input.epochs };
    let (train_n, val_s) = (input.train_images as f64, input.val_images as f64 / b.val);
    let mut phases = Vec::new();
    let mut run_s = 0.0;
    for (phase, epochs, rate) in [
        (PhaseKind::Mosaic, input.epochs - close_epochs, b.mosaic),
        (PhaseKind::CloseMosaic, close_epochs, b.close),
    ] {
        if epochs > 0 {
            let epoch_s = train_n / rate + val_s;
            run_s += epochs as f64 * epoch_s;
            phases.push(EstimatePhase {
                phase,
                epochs,
                train_imgs_per_s: r1(rate),
                train_s: r2(train_n / rate),
                val_s: r2(val_s),
                epoch_s: r2(epoch_s),
            });
        }
    }
    let total = b.startup_s + run_s;
    let (est_peak_vram_bytes, vram_source) = if gpu { peak_vram(records, input) } else { (None, None) };
    RunEstimate {
        device: d.device.clone(),
        device_name: d.device_name.clone(),
        train_images: input.train_images,
        val_images: input.val_images,
        batches_per_epoch: input.train_images.div_ceil(input.batch.max(1) as u64),
        epochs: input.epochs,
        phases,
        val_imgs_per_s: r1(b.val),
        startup_s: r1(b.startup_s),
        est_epoch_s: r1(run_s / input.epochs.max(1) as f64),
        est_total_s: r1(total),
        est_total_s_low: r1(total * b.band.0),
        est_total_s_high: r1(total * b.band.1),
        source: b.basis.source,
        confidence: b.confidence,
        basis: b.basis,
        val_source: b.val_source,
        est_peak_vram_bytes,
        vram_source,
        close_mosaic: input.close_mosaic_epochs,
        cli: None,
        cost: None,
    }
}
