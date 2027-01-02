//! Host CPU, memory, SIMD, and device information (shared with `folo doctor`).

use std::sync::Mutex;
use std::time::{Duration, Instant};

use folo_api::{CpuInfo, MemoryInfo};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Static host facts.
#[derive(Clone, Debug, serde::Serialize)]
pub struct HostInfo {
    /// OS name and version.
    pub os: String,
    /// CPU architecture.
    pub arch: String,
    /// CPU brand name.
    pub cpu_name: String,
    /// Logical threads.
    pub cpu_threads: u32,
    /// Total physical memory in bytes.
    pub memory_total_bytes: u64,
    /// Available memory in bytes.
    pub memory_available_bytes: u64,
}

/// CPU SIMD ISA availability and active CPU int8 (`q8`) micro-kernel tier.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CpuSimd {
    /// x86-64 AVX2 detected.
    pub avx2: bool,
    /// x86-64 AVX-VNNI detected.
    pub avx_vnni: bool,
    /// x86-64 AVX-512 VNNI detected.
    pub avx512_vnni: bool,
    /// ARM64 NEON detected.
    pub neon: bool,
    /// True when the active int8 micro-kernel uses hardware VNNI.
    pub int8_fast: bool,
    /// Active CPU int8 micro-kernel tier name.
    pub int8_kernel: String,
}

/// Detects CPU SIMD capabilities and the active `folo_core::cpu::q8` kernel tier.
pub fn cpu_simd() -> CpuSimd {
    #[cfg(target_arch = "x86_64")]
    let (avx2, avx_vnni, avx512_vnni, neon) = (
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("avxvnni"),
        std::is_x86_feature_detected!("avx512vnni"),
        false,
    );
    #[cfg(target_arch = "aarch64")]
    let (avx2, avx_vnni, avx512_vnni, neon) =
        (false, false, false, std::arch::is_aarch64_feature_detected!("neon"));
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (avx2, avx_vnni, avx512_vnni, neon) = (false, false, false, false);
    CpuSimd {
        avx2,
        avx_vnni,
        avx512_vnni,
        neon,
        int8_fast: folo_core::cpu::q8::uses_vnni(),
        int8_kernel: folo_core::cpu::q8::kernel_name().into(),
    }
}

crate::util::delegate_methods! {
    /// Device capabilities for `device: auto` (f16, tensor cores, `amp`).
    pub fn capabilities() -> folo_api::Capabilities => crate::engine::capabilities();
    fn ready(pair: (System, Instant)) -> Probe => Probe::Ready { sys: Box::new(pair.0), measured_from: pair.1, last: None };
}

fn cpu_name(sys: &System) -> String {
    sys.cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn new_system() -> (System, Instant) {
    (
        System::new_with_specifics(
            RefreshKind::nothing()
                .with_cpu(CpuRefreshKind::nothing().with_cpu_usage())
                .with_memory(MemoryRefreshKind::nothing().with_ram()),
        ),
        Instant::now(),
    )
}

/// Comma-separated list of available FOLO devices for error hints.
pub fn available_devices() -> String {
    let gpus = crate::engine::gpus();
    folo_core::backend::available_devices()
        .into_iter()
        .map(|d| match d {
            folo_core::Device::Gpu(i) => gpus.iter().find(|g| g.ordinal as usize == i).map_or_else(
                || d.to_string(),
                |g| {
                    let b = serde_json::to_value(g.backend)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_default();
                    format!("{d} ({}, {b})", g.name)
                },
            ),
            d => d.to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// One-shot host information.
pub fn host_info() -> HostInfo {
    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::nothing())
            .with_memory(MemoryRefreshKind::everything()),
    );
    let os = match (System::long_os_version(), System::kernel_version()) {
        (Some(v), Some(k)) => format!("{v} (kernel {k})"),
        (Some(v), None) => v,
        _ => std::env::consts::OS.into(),
    };
    HostInfo {
        os,
        arch: std::env::consts::ARCH.into(),
        cpu_name: cpu_name(&sys),
        cpu_threads: sys.cpus().len().max(1) as u32,
        memory_total_bytes: sys.total_memory(),
        memory_available_bytes: sys.available_memory(),
    }
}

/// Stateful host CPU and memory sampler initialized off-thread to avoid startup stalls.
pub struct SystemProbe {
    sys: Mutex<Probe>,
    setup: fn() -> (System, Instant),
    #[cfg(test)]
    pub(crate) warm_ups: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    waits: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) gate: Gate,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct Gate {
    closed: Mutex<bool>,
    opened: std::sync::Condvar,
}

#[cfg(test)]
impl Gate {
    pub(crate) fn close(&self) -> impl Drop + '_ {
        struct Open<'a>(&'a Gate);
        impl Drop for Open<'_> {
            fn drop(&mut self) {
                *self.0.closed.lock().unwrap_or_else(|e| e.into_inner()) = false;
                self.0.opened.notify_all();
            }
        }
        *self.closed.lock().unwrap() = true;
        Open(self)
    }

    fn pass(&self) {
        let mut closed = self.closed.lock().unwrap_or_else(|e| e.into_inner());
        while *closed {
            closed = self.opened.wait(closed).unwrap_or_else(|e| e.into_inner());
        }
    }
}

enum Probe {
    Unset,
    Starting(std::thread::JoinHandle<(System, Instant)>),
    Ready { sys: Box<System>, measured_from: Instant, last: Option<(f32, Duration)> },
}

impl Default for SystemProbe {
    fn default() -> Self {
        SystemProbe::with_setup(new_system)
    }
}

impl SystemProbe {
    fn with_setup(setup: fn() -> (System, Instant)) -> Self {
        let probe = std::thread::Builder::new()
            .name("folo-system-probe".into())
            .spawn(setup)
            .map_or_else(|_| ready(setup()), Probe::Starting);
        SystemProbe {
            sys: Mutex::new(probe),
            setup,
            #[cfg(test)]
            warm_ups: Default::default(),
            #[cfg(test)]
            waits: Default::default(),
            #[cfg(test)]
            gate: Default::default(),
        }
    }

    /// Blocks until CPU counters are initialized and ready for a valid reading.
    pub fn warm_up(&self) {
        #[cfg(test)]
        {
            self.warm_ups.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.gate.pass();
        }
        let mut probe = self.sys.lock().unwrap_or_else(|e| e.into_inner());
        self.ready_to_read(&mut probe);
    }

    crate::util::delegate_methods! {
        /// Samples current CPU and memory usage.
        pub fn sample(&self) -> (CpuInfo, MemoryInfo) => self.sample_over().0;
    }

    fn sample_over(&self) -> ((CpuInfo, MemoryInfo), Duration) {
        let mut probe = self.sys.lock().unwrap_or_else(|e| e.into_inner());
        self.ready_to_read(&mut probe);
        let Probe::Ready { sys, measured_from, last } = &mut *probe else { unreachable!("made ready above") };
        let since = measured_from.elapsed();
        let (util, interval) = match *last {
            Some(prev) if since < sysinfo::MINIMUM_CPU_UPDATE_INTERVAL => prev,
            _ => {
                sys.refresh_cpu_usage();
                *measured_from = Instant::now();
                *last.insert(((sys.global_cpu_usage() / 100.0).clamp(0.0, 1.0), since))
            }
        };
        sys.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        let cpu = CpuInfo {
            name: cpu_name(sys),
            threads: sys.cpus().len().max(1) as u32,
            util: (util * 100.0).round() / 100.0,
        };
        let total = sys.total_memory();
        (
            (
                cpu,
                MemoryInfo { used_bytes: total.saturating_sub(sys.available_memory()), total_bytes: total },
            ),
            interval,
        )
    }

    fn ready_to_read(&self, probe: &mut Probe) {
        *probe = match std::mem::replace(probe, Probe::Unset) {
            Probe::Starting(thread) => ready(thread.join().unwrap_or_else(|_| (self.setup)())),
            Probe::Unset => ready((self.setup)()),
            set_up => set_up,
        };
        if let Probe::Ready { measured_from, last: None, .. } = probe {
            let left = sysinfo::MINIMUM_CPU_UPDATE_INTERVAL.saturating_sub(measured_from.elapsed());
            if !left.is_zero() {
                #[cfg(test)]
                self.waits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                std::thread::sleep(left);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn the_probe_samples_once_its_counters_are_set_up_off_the_caller() {
        let probe = SystemProbe::default();
        for _ in 0..2 {
            let (cpu, mem) = probe.sample();
            assert!(cpu.threads >= 1 && (0.0..=1.0).contains(&cpu.util));
            assert!(mem.total_bytes > 0 && mem.used_bytes <= mem.total_bytes);
        }
    }

    #[test]
    fn the_first_reading_is_measured_over_sysinfos_minimum_interval() {
        let (_, first) = SystemProbe::default().sample_over();
        assert!(first >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL, "{first:?}");
        let probe = SystemProbe::default();
        probe.warm_up();
        let waited = probe.waits.load(Ordering::Relaxed);
        let (_, first) = probe.sample_over();
        assert!(first >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL, "{first:?}");
        assert_eq!(probe.waits.load(Ordering::Relaxed), waited);
    }

    #[test]
    fn readings_closer_than_sysinfos_interval_give_the_last_one_again() {
        let probe = SystemProbe::default();
        let ((first, _), first_over) = probe.sample_over();
        for _ in 0..10 {
            let ((cpu, mem), over) = probe.sample_over();
            assert!(over >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL && mem.total_bytes > 0);
            if over == first_over {
                assert_eq!(cpu.util, first.util);
            }
        }
    }

    #[test]
    fn a_set_up_that_panicked_twice_is_done_again_by_the_next_call() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        fn fails_twice() -> (System, Instant) {
            if CALLS.fetch_add(1, Ordering::SeqCst) < 2 {
                panic!("set-up failed (on purpose)");
            }
            new_system()
        }
        let probe = SystemProbe::with_setup(fails_twice);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe.sample())).is_err());
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);
        let (cpu, mem) = probe.sample();
        assert!(CALLS.load(Ordering::SeqCst) == 3 && cpu.threads >= 1 && mem.total_bytes > 0);
    }
}
