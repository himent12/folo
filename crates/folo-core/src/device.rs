//! Devices a tensor can live on.

/// Where a tensor's storage lives (`Cpu` is built in; `Gpu(ordinal)` requires a registered backend).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host memory, computed by the built-in CPU backend.
    #[default]
    Cpu,
    /// GPU adapter by ordinal, computed by a registered backend.
    Gpu(usize),
}

impl Device {
    /// True for [`Device::Cpu`].
    pub fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
    /// True for any [`Device::Gpu`].
    pub fn is_gpu(self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Gpu(i) => write!(f, "gpu:{i}"),
        }
    }
}
