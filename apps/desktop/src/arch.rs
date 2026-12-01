//! Canonical model architectures across FOLO v1 (`folo-n..x`) and FOLO v2 (`folo2-n..x`).

use crate::api::Arch;

/// Feature flag advertised on `/api/system` when `folo2-*` training & inference are supported.
pub const FEATURE_FOLO2_ARCH: &str = "folo2_arch";

/// Model architecture family: FOLO v1 (`folo-*`) or FOLO v2-Iso (`folo2-*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArchFamily {
    #[default]
    Folo,
    Folo2,
}

impl ArchFamily {
    pub const fn label(self) -> &'static str {
        match self {
            ArchFamily::Folo => "FOLO v1",
            ArchFamily::Folo2 => "FOLO v2",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            ArchFamily::Folo => "v1",
            ArchFamily::Folo2 => "v2",
        }
    }

    pub const fn is_v2(self) -> bool {
        matches!(self, ArchFamily::Folo2)
    }
}

/// Full architecture identity (`folo-n..x` or `folo2-n..x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelArch {
    pub family: ArchFamily,
    pub scale: Arch,
}

impl Default for ModelArch {
    fn default() -> Self {
        Self::v1(Arch::default())
    }
}

/// `(name, suffix, fused_params, gflops_640, act_mib_640)` per family and scale.
struct ArchSpec(&'static str, &'static str, f64, f64, f64);

const SPECS: [[ArchSpec; 5]; 2] = [
    [
        ArchSpec("folo-n", "n", 2.62e6, 6.54, 210.0),
        ArchSpec("folo-s", "s", 9.46e6, 21.59, 390.0),
        ArchSpec("folo-m", "m", 20.1e6, 68.10, 740.0),
        ArchSpec("folo-l", "l", 25.4e6, 87.15, 960.0),
        ArchSpec("folo-x", "x", 57.0e6, 195.27, 1650.0),
    ],
    [
        ArchSpec("folo2-n", "folo2-n", 1.98e6, 5.43, 180.0),
        ArchSpec("folo2-s", "folo2-s", 7.18e6, 18.20, 330.0),
        ArchSpec("folo2-m", "folo2-m", 18.2e6, 48.46, 620.0),
        ArchSpec("folo2-l", "folo2-l", 25.1e6, 83.32, 840.0),
        ArchSpec("folo2-x", "folo2-x", 47.2e6, 135.57, 1350.0),
    ],
];

/// Unfused v2 trainable parameter counts (multi-branch `WS-QARepConv3x3` folds at export).
const V2_TRAIN_PARAMS: [f64; 5] = [2.58e6, 9.05e6, 23.9e6, 33.3e6, 63.4e6];

impl ModelArch {
    #[cfg(test)]
    pub const ALL_V1: [ModelArch; 5] =
        [Self::v1(Arch::N), Self::v1(Arch::S), Self::v1(Arch::M), Self::v1(Arch::L), Self::v1(Arch::X)];

    #[cfg(test)]
    pub const ALL_V2: [ModelArch; 5] =
        [Self::v2(Arch::N), Self::v2(Arch::S), Self::v2(Arch::M), Self::v2(Arch::L), Self::v2(Arch::X)];

    pub const fn new(family: ArchFamily, scale: Arch) -> Self {
        Self { family, scale }
    }

    pub const fn v1(scale: Arch) -> Self {
        Self::new(ArchFamily::Folo, scale)
    }

    pub const fn v2(scale: Arch) -> Self {
        Self::new(ArchFamily::Folo2, scale)
    }

    pub const fn is_v2(self) -> bool {
        self.family.is_v2()
    }

    const fn scale_idx(self) -> usize {
        match self.scale {
            Arch::N => 0,
            Arch::S => 1,
            Arch::M => 2,
            Arch::L => 3,
            Arch::X => 4,
        }
    }

    const fn spec(self) -> &'static ArchSpec {
        &SPECS[self.is_v2() as usize][self.scale_idx()]
    }

    pub const fn as_str(self) -> &'static str {
        self.spec().0
    }

    /// Parse `"folo-n"`..`"folo-x"` or `"folo2-n"`..`"folo2-x"` (case-insensitive, trimmed).
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        let (family, rest) = match s.strip_prefix("folo2-") {
            Some(r) => (ArchFamily::Folo2, r),
            None => (ArchFamily::Folo, s.strip_prefix("folo-")?),
        };
        let scale = match rest {
            "n" => Arch::N,
            "s" => Arch::S,
            "m" => Arch::M,
            "l" => Arch::L,
            "x" => Arch::X,
            _ => return None,
        };
        Some(Self { family, scale })
    }

    pub const fn name_suffix(self) -> &'static str {
        self.spec().1
    }

    pub const fn wire_override(self) -> Option<&'static str> {
        if self.is_v2() { Some(self.as_str()) } else { None }
    }

    pub const fn params_f64(self) -> f64 {
        self.spec().2
    }

    pub const fn train_params_f64(self) -> f64 {
        if self.is_v2() { V2_TRAIN_PARAMS[self.scale_idx()] } else { self.params_f64() }
    }

    pub const fn gflops_640(self) -> f64 {
        self.spec().3
    }

    pub const fn act_mib_640(self) -> f64 {
        self.spec().4
    }

    /// Extract `--model` / `--arch` from a `folo train` CLI argv slice.
    pub fn from_cli_argv(argv: &[String]) -> Option<Self> {
        let mut iter = argv.iter();
        while let Some(arg) = iter.next() {
            if arg == "--model" || arg == "--arch" {
                return iter.next().and_then(|v| Self::parse(v));
            }
            if let Some(rest) = arg.strip_prefix("--model=").or_else(|| arg.strip_prefix("--arch=")) {
                return Self::parse(rest);
            }
        }
        None
    }

    pub fn matches_query(self, q_lower: &str) -> bool {
        self.as_str().contains(q_lower)
            || self.family.short_label() == q_lower
            || self.family.label().to_ascii_lowercase().contains(q_lower)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format_round_trip_for_v1_and_v2() {
        for arch in ModelArch::ALL_V1.into_iter().chain(ModelArch::ALL_V2) {
            assert_eq!(ModelArch::parse(arch.as_str()), Some(arch));
            assert_eq!(ModelArch::parse(&arch.as_str().to_uppercase()), Some(arch));
            assert_eq!(arch.is_v2(), arch.as_str().starts_with("folo2-"));
            assert_eq!(arch.wire_override().is_some(), arch.is_v2());
        }
        assert_eq!(ModelArch::parse("folo3-n"), None);
        assert_eq!(ModelArch::parse("yolo26n"), None);
        assert_eq!(
            (ModelArch::v1(Arch::S).name_suffix(), ModelArch::v2(Arch::S).name_suffix()),
            ("s", "folo2-s")
        );
    }

    #[test]
    fn from_cli_argv_reads_both_flag_forms() {
        let argv = |a: &[&str]| a.iter().map(|s| (*s).into()).collect::<Vec<String>>();
        assert_eq!(
            ModelArch::from_cli_argv(&argv(&["folo", "train", "--model", "folo2-m", "--epochs", "50"])),
            Some(ModelArch::v2(Arch::M))
        );
        assert_eq!(
            ModelArch::from_cli_argv(&argv(&["folo", "train", "--model=folo2-x"])),
            Some(ModelArch::v2(Arch::X))
        );
        assert_eq!(ModelArch::from_cli_argv(&argv(&["folo", "train", "--weights", "a.folo"])), None);
    }

    #[test]
    fn v2_specs_scale_monotonically_and_are_more_compact_than_v1() {
        let mut prev = (0.0, 0.0, 0.0);
        for (v1, v2) in ModelArch::ALL_V1.into_iter().zip(ModelArch::ALL_V2) {
            assert!(v2.params_f64() > prev.0 && v2.gflops_640() > prev.1 && v2.act_mib_640() > prev.2);
            prev = (v2.params_f64(), v2.gflops_640(), v2.act_mib_640());
            assert!(
                v2.params_f64() < v1.params_f64()
                    && v2.gflops_640() < v1.gflops_640()
                    && v2.act_mib_640() < v1.act_mib_640()
            );
        }
    }
}
