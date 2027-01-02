//! Kernel definitions, specialisation constants ([`Spec`]), parameter blocks ([`Params`]), and pipeline compilation.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{GpuError, Result};

/// Bytes in one parameter block (64 words).
pub(crate) const UNIFORM_SLOT: u64 = 256;
const PARAM_WORDS: usize = (UNIFORM_SLOT / 4) as usize;

/// Shared WGSL prelude prepended to every kernel.
pub(crate) const PRELUDE: &str = r#"
struct Params { v: array<vec4<u32>, 16> }
@group(0) @binding(0) var<uniform> P: Params;
fn pu(i: u32) -> u32 { return P.v[i / 4u][i % 4u]; }
fn pi(i: u32) -> i32 { return bitcast<i32>(P.v[i / 4u][i % 4u]); }
fn pf(i: u32) -> f32 { return bitcast<f32>(P.v[i / 4u][i % 4u]); }
// Linear invocation id for a 1-D launch folded into x/y (see GpuContext::grid_1d).
fn linear_id(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, wg: u32) -> u32 {
    return (wid.y * nwg.x + wid.x) * wg + lid;
}
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    ReadWrite,
}

pub(crate) enum Source {
    Static(&'static str),
    Generated(fn(&Spec) -> String),
}

pub(crate) struct KernelDef {
    pub name: &'static str,
    pub storage: &'static [Access],
    pub source: Source,
}

impl KernelDef {
    /// A kernel that generates its WGSL from a specialization.
    pub(crate) const fn generated(
        name: &'static str,
        storage: &'static [Access],
        generate: fn(&Spec) -> String,
    ) -> Self {
        Self { name, storage, source: Source::Generated(generate) }
    }

    /// A kernel backed by a fixed WGSL source string.
    pub(crate) const fn fixed(name: &'static str, storage: &'static [Access], wgsl: &'static str) -> Self {
        Self { name, storage, source: Source::Static(wgsl) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpecVal {
    U32(u32),
    I32(i32),
    Bool(bool),
    F32(u32),
}

const INLINE_SPECS: usize = 24;

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum SpecVals {
    Inline { buf: [(&'static str, SpecVal); INLINE_SPECS], len: u8 },
    Heap(Vec<(&'static str, SpecVal)>),
}

impl Default for SpecVals {
    fn default() -> Self {
        Self::Inline { buf: [("", SpecVal::U32(0)); INLINE_SPECS], len: 0 }
    }
}

impl SpecVals {
    fn as_slice(&self) -> &[(&'static str, SpecVal)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn push(&mut self, item: (&'static str, SpecVal)) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < INLINE_SPECS {
                    buf[n] = item;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_SPECS + 8);
                    v.extend_from_slice(&buf[..n]);
                    v.push(item);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(item),
        }
    }
}

impl PartialEq for SpecVals {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl Eq for SpecVals {}
impl std::hash::Hash for SpecVals {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spec {
    vals: SpecVals,
    f16: bool,
    coop: bool,
    subgroups: bool,
}

impl std::hash::Hash for Spec {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let flags = (self.f16 as u64) | ((self.coop as u64) << 1) | ((self.subgroups as u64) << 2);
        let slice = self.vals.as_slice();
        state.write_u64(((slice.len() as u64) << 3) | flags);
        for &(name, val) in slice {
            let bytes = name.as_bytes();
            if bytes.len() <= 8 {
                let mut w = [0u8; 8];
                w[..bytes.len()].copy_from_slice(bytes);
                state.write_u64(u64::from_le_bytes(w) ^ ((bytes.len() as u64) << 56));
            } else {
                state.write_usize(bytes.len());
                state.write(bytes);
            }
            state.write_u64(match val {
                SpecVal::U32(x) => x as u64,
                SpecVal::I32(x) => (1u64 << 32) | (x as u32 as u64),
                SpecVal::Bool(x) => (2u64 << 32) | (x as u64),
                SpecVal::F32(b) => (3u64 << 32) | (b as u64),
            });
        }
    }
}

impl Spec {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn u32(mut self, name: &'static str, v: u32) -> Self {
        self.vals.push((name, SpecVal::U32(v)));
        self
    }

    pub fn i32(mut self, name: &'static str, v: i32) -> Self {
        self.vals.push((name, SpecVal::I32(v)));
        self
    }

    pub fn bool(mut self, name: &'static str, v: bool) -> Self {
        self.vals.push((name, SpecVal::Bool(v)));
        self
    }

    /// Apply a group of boolean test parameters in the given order.
    #[cfg(test)]
    pub(crate) fn flags(mut self, names: &[&'static str], value: bool) -> Self {
        for name in names {
            self = self.bool(name, value);
        }
        self
    }

    #[cfg(test)]
    pub fn f32(mut self, name: &'static str, v: f32) -> Self {
        self.vals.push((name, SpecVal::F32(v.to_bits())));
        self
    }

    /// Set or replace a test specialization constant by name.
    #[cfg(test)]
    pub(crate) fn set(mut self, name: &'static str, v: SpecVal) -> Self {
        let slice = match &mut self.vals {
            SpecVals::Inline { buf, len } => &mut buf[..*len as usize],
            SpecVals::Heap(vec) => vec.as_mut_slice(),
        };
        if let Some(slot) = slice.iter_mut().find(|(n, _)| *n == name) {
            slot.1 = v;
        } else {
            self.vals.push((name, v));
        }
        self
    }

    pub fn f16(mut self, on: bool) -> Self {
        self.f16 = on;
        self
    }

    pub fn coop(mut self, on: bool) -> Self {
        self.coop = on;
        self
    }

    pub fn subgroups(mut self, on: bool) -> Self {
        self.subgroups = on;
        self
    }

    pub fn get(&self, name: &str) -> Option<SpecVal> {
        self.vals.as_slice().iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
    }

    pub fn get_u32(&self, name: &str, default: u32) -> u32 {
        match self.get(name) {
            Some(SpecVal::U32(v)) => v,
            Some(SpecVal::I32(v)) => v as u32,
            _ => default,
        }
    }

    pub fn get_bool(&self, name: &str) -> bool {
        matches!(self.get(name), Some(SpecVal::Bool(true)))
    }

    pub fn is_f16(&self) -> bool {
        self.f16
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn is_coop(&self) -> bool {
        self.coop
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn is_subgroups(&self) -> bool {
        self.subgroups
    }

    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = self
            .vals
            .as_slice()
            .iter()
            .map(|(name, v)| match v {
                SpecVal::U32(x) => format!("{name}={x}"),
                SpecVal::I32(x) => format!("{name}={x}"),
                SpecVal::Bool(x) => format!("{name}={}", u8::from(*x)),
                SpecVal::F32(b) => format!("{name}={}", f32::from_bits(*b)),
            })
            .collect();
        for (on, tag) in [(self.f16, "f16"), (self.coop, "coop"), (self.subgroups, "subgroups")] {
            if on {
                parts.push(tag.into());
            }
        }
        parts.join(" ")
    }

    pub(crate) fn encode_fields(&self, out: &mut String) {
        if !self.f16 && !self.coop && !self.subgroups {
            out.push('-');
        } else {
            for (on, ch) in [(self.f16, 'h'), (self.coop, 'c'), (self.subgroups, 's')] {
                if on {
                    out.push(ch);
                }
            }
        }
        for (name, v) in self.vals.as_slice() {
            let _ = match v {
                SpecVal::U32(x) => write!(out, " {name}=u{x}"),
                SpecVal::I32(x) => write!(out, " {name}=i{x}"),
                SpecVal::Bool(x) => write!(out, " {name}=b{}", u8::from(*x)),
                SpecVal::F32(b) => write!(out, " {name}=f{b}"),
            };
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn decode_fields<'a>(
        mut fields: impl Iterator<Item = &'a str>,
        max_int: u32,
        mut intern: impl FnMut(&str) -> Option<&'static str>,
    ) -> Option<Self> {
        let flag_str = fields.next()?;
        let (mut f16, mut coop, mut subgroups) = (false, false, false);
        if flag_str != "-" {
            if flag_str.is_empty() {
                return None;
            }
            for b in flag_str.bytes() {
                match b {
                    b'h' if !f16 => f16 = true,
                    b'c' if !coop => coop = true,
                    b's' if !subgroups => subgroups = true,
                    _ => return None,
                }
            }
        }
        let mut vals = SpecVals::default();
        for f in fields {
            let (name, v) = f.split_once('=')?;
            if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            {
                return None;
            }
            let (t, x) = v.split_at_checked(1)?;
            let val = match t {
                "u" => SpecVal::U32(x.parse().ok().filter(|&v: &u32| v <= max_int)?),
                "i" => SpecVal::I32(x.parse().ok().filter(|&v: &i32| v.unsigned_abs() <= max_int)?),
                "b" => SpecVal::Bool(match x {
                    "0" => false,
                    "1" => true,
                    _ => return None,
                }),
                "f" => SpecVal::F32(x.parse().ok()?),
                _ => return None,
            };
            vals.push((intern(name)?, val));
        }
        Some(Self { vals, f16, coop, subgroups })
    }

    fn header(&self) -> String {
        let mut s = String::new();
        if self.coop {
            s.push_str("enable wgpu_cooperative_matrix;\n");
        }
        s.push_str(if self.f16 { "enable f16;\nalias T = f16;\n" } else { "alias T = f32;\n" });
        for (name, v) in self.vals.as_slice() {
            let _ = match v {
                SpecVal::U32(x) => writeln!(s, "const {name}: u32 = {x}u;"),
                SpecVal::I32(x) => writeln!(s, "const {name}: i32 = {x}i;"),
                SpecVal::Bool(x) => writeln!(s, "const {name}: bool = {x};"),
                SpecVal::F32(b) => writeln!(s, "const {name}: f32 = bitcast<f32>({b}u);"),
            };
        }
        s
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KernelKey {
    pub name: &'static str,
    pub spec: Spec,
}

impl std::hash::Hash for KernelKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.name.len());
        state.write(self.name.as_bytes());
        self.spec.hash(state);
    }
}

static NEXT_PIPELINE_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Kernel {
    pub name: &'static str,
    pub spec: String,
    pub pipeline_id: u64,
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
    pub storage: &'static [Access],
    pub recorded: AtomicU64,
}

impl Clone for Kernel {
    fn clone(&self) -> Self {
        Self {
            name: self.name,
            spec: self.spec.clone(),
            pipeline_id: self.pipeline_id,
            pipeline: self.pipeline.clone(),
            layout: self.layout.clone(),
            storage: self.storage,
            recorded: AtomicU64::new(self.recorded.load(Ordering::Relaxed)),
        }
    }
}

pub(crate) fn render(def: &KernelDef, spec: &Spec) -> String {
    let body = match &def.source {
        Source::Static(s) => (*s).to_string(),
        Source::Generated(g) => g(spec),
    };
    format!("{}{}{}", spec.header(), PRELUDE, body)
}

/// Render a portable shader and check that it works without subgroup support and in a browser.
#[cfg(test)]
#[track_caller]
pub(crate) fn portable_wgsl(def: &KernelDef, spec: Spec) -> String {
    let spec = spec.subgroups(false);
    let wgsl = render(def, &spec);
    assert!(
        !wgsl.contains("subgroup"),
        "portable {} ({}) emitted a subgroup token:\n{wgsl}",
        def.name,
        spec.describe()
    );
    check_browser(def.name, &spec, &wgsl)
        .unwrap_or_else(|e| panic!("portable {} ({}): naga refuses it:\n{e}", def.name, spec.describe()));
    wgsl
}

/// Holds a shader of a test to the browser rules, or returns naga's error if it is not valid WGSL to begin with.
/// `FOLO_GPU_TEST_WGSL_DIR` keeps the valid ones for `tests/tint.mjs`.
#[cfg(test)]
#[track_caller]
pub(crate) fn check_browser(name: &str, spec: &Spec, src: &str) -> std::result::Result<(), String> {
    let broken = crate::wgsl_strict::check(src)?;
    let what = format!("{name} ({})", spec.describe());
    assert!(broken.is_empty(), "{what}: Chrome would refuse this shader:\n{}", broken.join("\n"));
    if let Some(dir) = std::env::var_os("FOLO_GPU_TEST_WGSL_DIR") {
        let file = format!("{name}-{:016x}.wgsl", crate::pipeline_cache::checksum(src.as_bytes()));
        std::fs::write(std::path::Path::new(&dir).join(file), src).expect("write the shader");
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod trace {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    pub const ENV: &str = "FOLO_GPU_TRACE_COMPILE";
    pub const EVERY: u64 = 25;
    static ON: OnceLock<bool> = OnceLock::new();
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static MODULE_NS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    static FIRST_READY: AtomicU64 = AtomicU64::new(0);
    static FIRST_WAITED: AtomicU64 = AtomicU64::new(0);
    static FIRST_COMPILED: AtomicU64 = AtomicU64::new(0);
    static FIRST_NS: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum FirstUse {
        Ready,
        Waited,
        Compiled,
    }

    pub fn start() -> Option<Instant> {
        ON.get_or_init(|| std::env::var(ENV).is_ok_and(|v| v == "1")).then(Instant::now)
    }

    pub fn add(t0: Instant, module: Duration) {
        MODULE_NS.fetch_add(module.as_nanos() as u64, Ordering::Relaxed);
        TOTAL_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if (COUNT.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(EVERY) {
            report();
        }
    }

    pub fn first_use(t0: Instant, how: FirstUse) {
        FIRST_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        match how {
            FirstUse::Ready => &FIRST_READY,
            FirstUse::Waited => &FIRST_WAITED,
            FirstUse::Compiled => &FIRST_COMPILED,
        }
        .fetch_add(1, Ordering::Relaxed);
    }

    pub fn report() {
        let n = COUNT.load(Ordering::Relaxed);
        if ON.get().copied().unwrap_or(false) && n > 0 {
            let s = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 * 1e-9;
            let c = |a: &AtomicU64| a.load(Ordering::Relaxed);
            eprintln!(
                "folo-gpu: compiled {n} pipelines, module {:.3} s, total {:.3} s",
                s(&MODULE_NS),
                s(&TOTAL_NS)
            );
            let (r, w, d) = (c(&FIRST_READY), c(&FIRST_WAITED), c(&FIRST_COMPILED));
            eprintln!(
                "folo-gpu: {} first uses, {:.3} s on the requesting threads ({r} precompiled, {w} waited for a \
                 precompile worker, {d} compiled on demand)",
                r + w + d,
                s(&FIRST_NS)
            );
        }
    }
}

impl Kernel {
    pub fn compile(
        device: &wgpu::Device,
        def: &'static KernelDef,
        spec: &Spec,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = trace::start();
        let src = render(def, spec);
        // A shader that naga refuses is the device's to report.
        #[cfg(test)]
        let _ = check_browser(def.name, spec, &src);
        #[cfg(not(target_arch = "wasm32"))]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(def.name),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        #[cfg(not(target_arch = "wasm32"))]
        let module_time = t0.map(|t| t.elapsed());
        let mut entries = Vec::with_capacity(def.storage.len() + 1);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(UNIFORM_SLOT),
            },
            count: None,
        });
        for (i, a) in def.storage.iter().enumerate() {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: i as u32 + 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: *a == Access::Read },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(def.name),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(def.name),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(def.name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[],
                zero_initialize_workgroup_memory: false,
            },
            cache,
        });
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Wgpu(format!("compiling kernel {} ({spec:?}): {err}", def.name)));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(t0), Some(m)) = (t0, module_time) {
            trace::add(t0, m);
        }
        Ok(Self {
            name: def.name,
            spec: spec.describe(),
            pipeline_id: NEXT_PIPELINE_ID.fetch_add(1, Ordering::Relaxed),
            pipeline,
            layout,
            storage: def.storage,
            recorded: Default::default(),
        })
    }
}

#[derive(Clone)]
pub(crate) struct Params {
    words: [u32; PARAM_WORDS],
    len: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self { words: [0; PARAM_WORDS], len: 0 }
    }
}

impl Params {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn u(mut self, v: u32) -> Self {
        self.words[self.len] = v;
        self.len += 1;
        self
    }

    pub fn uz(self, v: usize) -> Result<Self> {
        let v = u32::try_from(v)
            .map_err(|_| GpuError::Limit(format!("{v} does not fit in a u32 kernel parameter")))?;
        Ok(self.u(v))
    }

    pub fn f(self, v: f32) -> Self {
        self.u(v.to_bits())
    }

    pub fn at(mut self, at: usize) -> Self {
        assert!(at >= self.len && at <= PARAM_WORDS);
        self.len = at;
        self
    }

    pub fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.words)
    }
}

#[cfg(test)]
mod tests {
    use super::{INLINE_SPECS, Spec, SpecVal, SpecVals};
    use crate::context::binds::id_of;

    #[test]
    fn spec_inline_and_heap_storage_compare_and_hash_identically() {
        let mut inline = Spec::new().f16(true).subgroups(true);
        for i in 0..INLINE_SPECS as u32 {
            inline = inline.u32("C", i);
        }
        assert!(matches!(inline.vals, SpecVals::Inline { len, .. } if len as usize == INLINE_SPECS));

        let heap = Spec {
            vals: SpecVals::Heap(inline.vals.as_slice().to_vec()),
            f16: true,
            coop: false,
            subgroups: true,
        };
        assert_eq!(inline, heap);
        assert_eq!(id_of(&inline), id_of(&heap));
        assert_eq!(inline.header(), heap.header());
        assert_eq!(inline.describe(), heap.describe());

        let spilled = inline.clone().bool("TAIL", true).i32("NEG", -7);
        assert!(matches!(spilled.vals, SpecVals::Heap(ref v) if v.len() == INLINE_SPECS + 2));
        assert_eq!(spilled.get("C"), Some(SpecVal::U32(0)));
        assert!(spilled.get_bool("TAIL"));
        assert_eq!(spilled.get("NEG"), Some(SpecVal::I32(-7)));
        let mut encoded = String::new();
        spilled.encode_fields(&mut encoded);
        let decoded = Spec::decode_fields(encoded.split_whitespace(), 1024, |n| match n {
            "C" => Some("C"),
            "TAIL" => Some("TAIL"),
            "NEG" => Some("NEG"),
            _ => None,
        })
        .expect("round trip spilled spec");
        assert_eq!(decoded, spilled);
    }
}
