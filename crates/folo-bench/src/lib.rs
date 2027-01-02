//! Vision benchmarks (docs/BENCH.md): the engine behind `/api/bench`.
//!
//! A benchmark is a frozen set of labeled images, a plan of stress conditions and a seed; an entry is one
//! contestant's detections on it. This crate is everything about that which is not storage or scheduling:
//!
//! - [`conditions`]: the twelve stress conditions ([`Condition`]), each a deterministic change to an image that
//!   keeps its size, at severities 1 to [`folo_api::BENCH_SEVERITIES`]; [`conditions::render`] turns an image
//!   file into the canonical JPEG every contestant is graded on.
//! - [`plan`]: the catalog, the default plan and plan validation.
//! - [`score`]: every number of docs/BENCH.md's *Definitions*: accuracy with its bootstrap interval, robustness,
//!   self-labeling, calibration, localization and the total, returned as the [`folo_api`] wire types.
//! - [`source`]: deterministic generated-image benchmark scenes built on `folo-data`'s procedural shapes generator.
//! - [`world`]: deterministic 4-axis world-model benchmark suite (horizon decay & motion fidelity, counterfactual
//!   action sensitivity, entity tracking & object permanence, reward & done calibration).
//! - [`omni`]: deterministic 6-axis unified Vision-World benchmark suite (clean detection, temporal stress &
//!   occlusion recovery, anticipatory future detection, world fidelity + pixel/object ACS, speed, closed-loop MPC).
//! - `pixels.rs` (private): the pixel kernels behind the conditions (sRGB tables, seeded noise, convolution,
//!   resampling).
//!
//! It is a pure library: no files, no threads of its own (rayon data parallelism only), no server types. AP comes
//! from [`folo_vision::Evaluator`] and [`folo_vision::cocoeval::CocoEval`]; there is no second AP here. Every
//! result is a function of its inputs alone: the same bytes and numbers on every run, machine and thread count.

pub mod conditions;
pub mod omni;
mod pixels;
pub mod plan;
pub mod score;
pub mod source;
pub mod world;

pub use conditions::{Condition, Rendered};
pub use source::{
    DEFAULT_CLASSES, DEFAULT_IMAGES, DEFAULT_IMGSZ, GeneratedImage, GeneratedSource, GeneratedSourceSpec,
    MAX_IMGSZ, MIN_IMGSZ, generate_images,
};

/// The version of what this crate computes: the pixels of every condition and every definition of the score.
/// Bump it when a condition's pixels or a definition of the score changes: it goes into every benchmark's
/// fingerprint, so entries graded by different engines never compare as equals. `tests/golden.rs` pins the
/// pixels, the canonical JPEG and a score, and fails on any change that is not marked by a bump here.
pub const ENGINE_VERSION: u32 = 1;
pub use plan::{catalog, check_plan, default_plan, variants};
pub use score::{Evaluation, Map, Outcome, Sample};

/// Returns `Err($err)` early when `!$cond`.
macro_rules! ensure {
    ($cond:expr, $err:expr $(,)?) => {
        if !($cond) {
            return Err($err);
        }
    };
}
pub(crate) use ensure;

/// Generates `Default`, `pub fn new()`, and `pub fn named(...)` for named benchmark reference entries,
/// preserving per-method doc comments without repeating constructor boilerplate.
macro_rules! impl_named_default {
    ($ty:ty, $default_name:expr, $new_doc:expr, $named_doc:expr, |$name:ident| $init:expr) => {
        impl Default for $ty {
            fn default() -> Self {
                Self::new()
            }
        }
        impl $ty {
            #[doc = $new_doc]
            pub fn new() -> Self {
                Self::named($default_name)
            }
            #[doc = $named_doc]
            pub fn named($name: impl Into<String>) -> Self {
                $init
            }
        }
    };
}
pub(crate) use impl_named_default;

/// Defines a 3-variant (`Config`, `Env`, `Entry`) benchmark error enum with `Display` and `Error` impls.
macro_rules! define_bench_error {
    ($(#[$meta:meta])* pub enum $name:ident ($label:literal) { Config => $c:literal, Env => $e:literal, Entry => $n:literal, }) => {
        $(#[$meta])* #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum $name { #[doc = $c] Config(String), #[doc = $e] Env(String), #[doc = $n] Entry(String) }
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    Self::Config(m) => write!(f, "invalid {} benchmark config: {m}", $label),
                    Self::Env(m) => write!(f, "{} benchmark environment error: {m}", $label),
                    Self::Entry(m) => write!(f, "{} benchmark entry error: {m}", $label),
                }
            }
        }
        impl std::error::Error for $name {}
    };
}
pub(crate) use define_bench_error;

/// Compact `Default` implementation macro.
macro_rules! impl_default {
    ($ty:ident { $($f:ident: $v:expr),* $(,)? }) => {
        impl Default for $ty {
            fn default() -> Self { Self { $($f: $v),* } }
        }
    };
}
pub(crate) use impl_default;

/// Compact public struct definitions preserving every field doc comment.
/// Prefix with `@plain` (no serde) or `@plain_dbg` (`Clone, Debug` only, no `PartialEq`/serde).
macro_rules! bench_structs {
    ($($(#[$meta:meta])* $(@$plain:ident)? $([$($extra:ident),*])? $name:ident { $($body:tt)* })*) => {$(
        crate::bench_structs!(@s [$($plain)?] [$(#[$meta])*] [$($($extra,)*)?] $name [] $($body)*);
    )*};
    (@s [plain_dbg] [$($meta:tt)*] [$($extra:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive(Clone, Debug, $($extra)*)] $($meta)* pub struct $name { $($out)* }
    };
    (@s [plain] [$($meta:tt)*] [$($extra:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive(Clone, Debug, PartialEq, $($extra)*)] $($meta)* pub struct $name { $($out)* }
    };
    (@s [] [$($meta:tt)*] [$($extra:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive(Clone, Debug, PartialEq, $($extra)* serde::Serialize, serde::Deserialize)] $($meta)* pub struct $name { $($out)* }
    };
    (@s $p:tt $m:tt $e:tt $n:ident [$($o:tt)*] @opt $(#[$fm:meta])* pub $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::bench_structs!(@s $p $m $e $n [$($o)* #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* #[doc = $d] pub $f: $t,] $($($r)*)?);
    };
    (@s $p:tt $m:tt $e:tt $n:ident [$($o:tt)*] @flag $(#[$fm:meta])* pub $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::bench_structs!(@s $p $m $e $n [$($o)* #[serde(default, skip_serializing_if = "crate::world::config::is_false")] $(#[$fm])* #[doc = $d] pub $f: $t,] $($($r)*)?);
    };
    (@s $p:tt $m:tt $e:tt $n:ident [$($o:tt)*] @def $(#[$fm:meta])* pub $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::bench_structs!(@s $p $m $e $n [$($o)* #[serde(default)] $(#[$fm])* #[doc = $d] pub $f: $t,] $($($r)*)?);
    };
    (@s $p:tt $m:tt $e:tt $n:ident [$($o:tt)*] $(#[$fm:meta])* pub $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::bench_structs!(@s $p $m $e $n [$($o)* $(#[$fm])* #[doc = $d] pub $f: $t,] $($($r)*)?);
    };
}
pub(crate) use bench_structs;

/// Compact struct definitions preserving every struct and field doc comment, derive list, and attribute.
macro_rules! pub_structs {
    () => {};
    ($(#[$meta:meta])* $svis:vis struct $name:ident { $($body:tt)* } $($rest:tt)*) => {
        crate::pub_structs!(@fields [$(#[$meta])*] $svis $name [] [] $($body)*);
        crate::pub_structs!($($rest)*);
    };
    ($(#[$meta:meta])* $svis:vis struct $name:ident < $($rest:tt)*) => {
        crate::pub_structs!(@sgen [$(#[$meta])*] [$svis] [$name] [] $($rest)*);
    };
    (@sgen $m:tt [$sv:vis] [$n:ident] [$($g:tt)*] > { $($body:tt)* } $($rest:tt)*) => {
        crate::pub_structs!(@fields $m $sv $n [<$($g)*>] [] $($body)*);
        crate::pub_structs!($($rest)*);
    };
    (@sgen $m:tt $sv:tt $n:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        crate::pub_structs!(@sgen $m $sv $n [$($g)* $t] $($rest)*);
    };
    (@fields [$($meta:tt)*] $svis:vis $name:ident [$($g:tt)*] [$($out:tt)*]) => {
        $($meta)*
        $svis struct $name $($g)* { $($out)* }
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @skip($s:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default, skip_serializing_if = $s)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(, $($r:tt)*)?) => {
        crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
}
pub(crate) use pub_structs;

/// Compact enum definitions preserving every enum and variant doc comment, derive list, and attribute.
macro_rules! pub_enums {
    ($($(#[$meta:meta])* $svis:vis enum $name:ident { $($(#[$vm:meta])* $v:ident $(($($t:ty),* $(,)?))? $(= $disc:expr)? => $d:literal),* $(,)? })*) => {$(
        $(#[$meta])*
        $svis enum $name {
            $(#[doc = $d] $(#[$vm])* $v $(($($t),*))? $(= $disc)?,)*
        }
    )*};
}
pub(crate) use pub_enums;

/// Declarative validation helper: runs each `$cond => $err` guard in order.
macro_rules! check_all {
    ($err_ctor:path; $($cond:expr => $msg:expr;)*) => {
        $(if !($cond) { return Err($err_ctor(($msg).into())); })*
    };
}
pub(crate) use check_all;

/// Compact one-line function/method definitions preserving doc comments, attributes, generics, and `const`.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        crate::short_fns!($($rest)*);
    };
    (@gen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        crate::short_fns!(@gen $m $vis $name [$($g)* $t] $($rest)*);
    };
}
pub(crate) use short_fns;

/// What can go wrong when making a variant of an image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A severity outside `1..=BENCH_SEVERITIES`.
    Severity(u8),
    /// The image file could not be decoded (the decoder's message).
    Decode(String),
    /// The image could not be encoded as JPEG (the encoder's message; e.g. a side over 65,535 px).
    Encode(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Severity(s) => {
                write!(f, "severity {s} is outside 1..={}", folo_api::BENCH_SEVERITIES)
            }
            Error::Decode(m) => write!(f, "cannot decode the image: {m}"),
            Error::Encode(m) => write!(f, "cannot encode the image: {m}"),
        }
    }
}

impl std::error::Error for Error {}
