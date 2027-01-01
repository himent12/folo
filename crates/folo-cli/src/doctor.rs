//! `folo doctor`: host environment, GPU adapters and selected device, and Studio web/WASM build status.

use std::path::PathBuf;

use folo_cli::VERSION;
use folo_gpu::AdapterSummary;
use folo_server::WebSource;
use folo_server::system::CpuSimd;
use serde_json::{Value, json};

use crate::cli::DoctorArgs;
use crate::output::{CliError, Out, fmt_gib, record_path};
use crate::serve::{DEFAULT_WEB_DIR, resolve_web};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SimdOverrides {
    pub(crate) scalar: bool,
    pub(crate) no_vnni: bool,
    pub(crate) no_avx512: bool,
}

impl SimdOverrides {
    pub(crate) fn from_env() -> Self {
        Self {
            scalar: std::env::var_os("FOLO_Q8_SCALAR").is_some(),
            no_vnni: std::env::var_os("FOLO_Q8_NO_VNNI").is_some(),
            no_avx512: std::env::var_os("FOLO_Q8_NO_AVX512").is_some(),
        }
    }

    pub(crate) fn active_names(self) -> Vec<&'static str> {
        [
            (self.scalar, "FOLO_Q8_SCALAR"),
            (self.no_vnni, "FOLO_Q8_NO_VNNI"),
            (self.no_avx512, "FOLO_Q8_NO_AVX512"),
        ]
        .into_iter()
        .filter_map(|(on, n)| on.then_some(n))
        .collect()
    }
}

fn format_simd(simd: &CpuSimd, overrides: SimdOverrides) -> String {
    let isas: Vec<&str> = [
        (simd.avx2, "avx2"),
        (simd.avx_vnni, "avx-vnni"),
        (simd.avx512_vnni, "avx512-vnni"),
        (simd.neon, "neon"),
    ]
    .into_iter()
    .filter_map(|(on, n)| on.then_some(n))
    .collect();
    let isa = if isas.is_empty() { "none".to_string() } else { isas.join(", ") };
    let mut notes = vec![format!("int8: {}", simd.int8_kernel)];
    let active = overrides.active_names();
    if !active.is_empty() {
        let verb = if simd.int8_kernel == "portable" && (simd.avx2 || simd.avx_vnni || simd.avx512_vnni) {
            "disabled by"
        } else {
            "override:"
        };
        notes.push(format!("{verb} {}", active.join(", ")));
    }
    format!("{isa} ({})", notes.join("; "))
}

fn abs_path(p: PathBuf) -> PathBuf {
    std::path::absolute(&p).unwrap_or(p)
}

fn non_empty_env(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn resolved_home_dir() -> PathBuf {
    non_empty_env("FOLO_HOME").unwrap_or_else(|| {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map_or_else(|| PathBuf::from(".folo"), |h| PathBuf::from(h).join(".folo"))
    })
}

/// `gpu_selected`: the adapter of `--device gpu`, and of `auto` unless it is a software one that nobody asked for.
fn selected_record(s: &AdapterSummary, tensor_cores: &str) -> Value {
    json!({
        "index": s.index, "name": s.name, "backend": s.backend.to_ascii_lowercase(), "software": s.is_software(),
        "tensor_cores": tensor_cores,
    })
}

/// What FOLO does with the selected adapter, where `auto` is the device that `--device auto` resolves to.
fn selected_line(s: &AdapterSummary, auto: &str) -> String {
    let (adapter, pick) =
        (format!("[{}] {} ({})", s.index, s.name, s.backend), folo_gpu::context::ENV_ADAPTER);
    if s.is_software() && auto == "cpu" {
        format!(
            "{adapter} is a software adapter, so --device auto uses the CPU; --device gpu or {pick}={} uses the adapter",
            s.index
        )
    } else {
        format!("FOLO uses {adapter}; set {pick} to pick another")
    }
}

pub(crate) fn doctor(args: DoctorArgs, out: Out) -> Result<(), CliError> {
    let host = folo_server::system::host_info();
    let simd = folo_server::system::cpu_simd();
    let simd_overrides = SimdOverrides::from_env();
    let home = resolved_home_dir();
    let data_dir = abs_path(non_empty_env("FOLO_DATA_DIR").unwrap_or_else(|| home.clone()));
    let weights_dir = abs_path(non_empty_env("FOLO_WEIGHTS_DIR").unwrap_or_else(|| home.join("weights")));
    let cache_dir = abs_path(non_empty_env("FOLO_CACHE_DIR").unwrap_or_else(|| home.join("cache")));
    let cache_disabled = std::env::var_os("FOLO_NO_CACHE").is_some_and(|v| !v.is_empty() && v != "0");
    let web_dir = args.web_dir.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_WEB_DIR));
    let (web_exists, web_ready, web_wasm) = (
        web_dir.is_dir(),
        folo_server::web_dir_ready(&web_dir),
        folo_server::web::dir_has_folo_wasm(&web_dir),
    );
    let embedded = folo_server::web::embedded();
    let embedded_wasm = embedded.is_some_and(folo_server::web::has_folo_wasm);
    let embedded_files = embedded.map(<[_]>::len);
    let web_source = match resolve_web(args.web_dir.clone()) {
        WebSource::Embedded => "embedded",
        _ => "dir",
    };
    let served_wasm = if web_source == "embedded" { embedded_wasm } else { web_ready && web_wasm };
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let adapters = folo_gpu::GpuContext::enumerate(&folo_gpu::GpuOptions::from_env());
    let capabilities = folo_server::system::capabilities();
    let selected = folo_gpu::GpuContext::shared().map(|c| (c.summary().clone(), c.tensor_cores_status()));
    let gpus: Vec<_> = adapters
        .iter()
        .map(|a| {
            json!({
                "index": a.index, "name": a.name, "backend": a.backend.to_ascii_lowercase(),
                "device_type": a.device_type, "vendor": a.vendor, "device": a.device,
                "driver": a.driver, "driver_info": a.driver_info,
                "shader_f16": a.shader_f16, "tensor_cores": a.tensor_cores,
                "memory_bytes": a.memory_bytes, "max_buffer_bytes": a.max_buffer_size,
                "max_storage_binding_bytes": a.max_storage_buffer_binding_size,
                "workgroup_storage_bytes": a.max_compute_workgroup_storage_size,
                "max_invocations_per_workgroup": a.max_compute_invocations_per_workgroup,
                "subgroup_size": [a.subgroup_size.0, a.subgroup_size.1],
            })
        })
        .collect();
    let selected_json = match &selected {
        Ok((s, tc)) => selected_record(s, tc),
        Err(e) => json!({ "error": e.to_string() }),
    };
    out.record(&json!({
        "version": env!("CARGO_PKG_VERSION"), "git_sha": env!("FOLO_GIT_SHA"), "build_date": env!("FOLO_BUILD_DATE"),
        "os": host.os, "arch": host.arch,
        "cpu": {
            "name": host.cpu_name, "threads": host.cpu_threads,
            "simd": {
                "avx2": simd.avx2, "avx_vnni": simd.avx_vnni, "avx512_vnni": simd.avx512_vnni,
                "neon": simd.neon, "int8_fast": simd.int8_fast, "int8_kernel": simd.int8_kernel,
            },
        },
        "memory": { "total_bytes": host.memory_total_bytes, "available_bytes": host.memory_available_bytes },
        "paths": {
            "data_dir": record_path(&data_dir), "weights_dir": record_path(&weights_dir),
            "cache_dir": record_path(&cache_dir), "cache_enabled": !cache_disabled,
        },
        "gpus": gpus, "gpu_detection": "wgpu", "gpu_selected": selected_json, "capabilities": capabilities,
        "web_dist": { "path": record_path(&web_dir), "exists": web_exists, "index_html": web_ready, "folo_wasm": web_wasm },
        "web_embedded": { "present": embedded_files.is_some(), "files": embedded_files.unwrap_or(0), "folo_wasm": embedded_wasm },
        "web_source": web_source, "web_folo_wasm": served_wasm,
    }));

    let cache_line = if cache_disabled {
        format!("cache     {} (disabled by FOLO_NO_CACHE)", record_path(&cache_dir))
    } else {
        format!("cache     {}", record_path(&cache_dir))
    };
    out.human_lines([
        format!("folo      {VERSION}"),
        format!("os        {} ({})", host.os, host.arch),
        format!("cpu       {} ({} threads)", host.cpu_name, host.cpu_threads),
        format!("simd      {}", format_simd(&simd, simd_overrides)),
        format!(
            "memory    {} total, {} available",
            fmt_gib(host.memory_total_bytes),
            fmt_gib(host.memory_available_bytes)
        ),
        format!("data      {}", record_path(&data_dir)),
        format!("weights   {}", record_path(&weights_dir)),
        cache_line,
    ]);
    if adapters.is_empty() {
        out.human("gpu       no adapters found (Vulkan / DX12 / Metal); FOLO runs on the CPU");
    }
    out.human_lines(adapters.iter().map(|a| format!("gpu       {a}")));
    match &selected {
        Ok((s, tc)) => out.human_lines([
            format!("gpu       {}", selected_line(s, &capabilities.device)),
            format!("gpu       tensor cores (f16): {tc}"),
        ]),
        Err(e) => out.human(format!("gpu       no usable adapter: {e}")),
    }
    let tc = &capabilities.tensor_cores;
    let amp = match &capabilities.amp.reason {
        None => format!("mixed-precision training (amp) available on {}", capabilities.device),
        Some(_)
            if tc.available
                && matches!(
                    tc.reason.as_deref(),
                    Some(
                        folo_gpu::context::TENSOR_CORES_NOT_REQUESTED
                            | folo_gpu::context::TENSOR_CORES_TURNED_OFF
                    )
                ) =>
        {
            format!(
                "available on {}: `folo train --amp` asks for tensor cores itself; `folo serve` and `folo mcp` need \
             `--tensor-cores` for amp runs",
                capabilities.device
            )
        }
        Some(why) => format!("not available: {why}"),
    };
    let web = if web_ready {
        "built"
    } else if web_exists {
        "folder exists but has no index.html"
    } else {
        "not built (run `npm ci && npm run build` in apps/studio/)"
    };
    let studio = match embedded_files {
        Some(n) if web_source == "embedded" => format!("embedded ({n} files); `folo serve` uses it"),
        Some(n) => format!("embedded ({n} files); `folo serve --web-dir` overrides it"),
        None => "not embedded (build with --features embed-web)".into(),
    };
    let source =
        if web_source == "embedded" { "the embedded Studio".into() } else { folo_api::json::path(&web_dir) };
    let browser = if served_wasm {
        format!(
            "browser   folo-wasm in {source}; the Playground can run models in the browser (WebGPU or CPU)"
        )
    } else {
        format!(
            "browser   no folo-wasm in {source}; the Playground runs models on the \
             server only (build it with scripts/build-wasm before `npm run build`)"
        )
    };
    out.human_lines([
        format!("amp       {amp}"),
        format!("web dist  {} — {web}", folo_api::json::path(&web_dir)),
        format!("studio    {studio}"),
        browser,
    ]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_software_adapter_is_named_as_such() {
        let mut a = AdapterSummary {
            index: 2,
            name: "llvmpipe".into(),
            vendor: 0x10005,
            device: 0,
            device_type: "Cpu".into(),
            backend: "Vulkan".into(),
            driver: "llvmpipe".into(),
            driver_info: "Mesa 26.2.4".into(),
            shader_f16: true,
            tensor_cores: false,
            memory_bytes: 0,
            max_buffer_size: 1 << 31,
            max_storage_buffer_binding_size: 1 << 27,
            max_compute_workgroup_storage_size: 32_768,
            max_compute_invocations_per_workgroup: 1024,
            subgroup_size: (8, 8),
        };
        let line = selected_line(&a, "cpu");
        assert!(line.contains("software adapter") && line.contains("FOLO_GPU_ADAPTER=2"), "{line}");
        // Somebody asked for it.
        let used = "FOLO uses [2] llvmpipe (Vulkan); set FOLO_GPU_ADAPTER to pick another";
        assert_eq!(selected_line(&a, "gpu:0"), used);
        let record = |software: bool| json!({ "index": 2, "name": "llvmpipe", "backend": "vulkan", "software": software, "tensor_cores": "off" });
        assert_eq!(selected_record(&a, "off"), record(true));
        a.device_type = "IntegratedGpu".into();
        assert_eq!((selected_record(&a, "off"), selected_line(&a, "gpu:0")), (record(false), used.into()));
    }

    #[test]
    fn format_simd_describes_isa_and_int8_status() {
        let none = SimdOverrides::default();
        for (flags, kernel, overrides, want) in [
            (
                [true, true, true, false, true],
                "AVX-512 VNNI (512-bit)",
                none,
                "avx2, avx-vnni, avx512-vnni (int8: AVX-512 VNNI (512-bit))",
            ),
            (
                [true, true, true, false, true],
                "AVX-VNNI",
                SimdOverrides { no_avx512: true, ..none },
                "avx2, avx-vnni, avx512-vnni (int8: AVX-VNNI; override: FOLO_Q8_NO_AVX512)",
            ),
            (
                [true, true, false, false, false],
                "portable",
                SimdOverrides { scalar: true, ..none },
                "avx2, avx-vnni (int8: portable; disabled by FOLO_Q8_SCALAR)",
            ),
            (
                [true, false, false, false, false],
                "AVX2",
                SimdOverrides { no_vnni: true, ..none },
                "avx2 (int8: AVX2; override: FOLO_Q8_NO_VNNI)",
            ),
            ([false, false, false, true, false], "portable", none, "neon (int8: portable)"),
            ([false, false, false, false, false], "portable", none, "none (int8: portable)"),
        ] {
            let [avx2, avx_vnni, avx512_vnni, neon, int8_fast] = flags;
            let simd = CpuSimd { avx2, avx_vnni, avx512_vnni, neon, int8_fast, int8_kernel: kernel.into() };
            assert_eq!(format_simd(&simd, overrides), want);
        }
    }
}
