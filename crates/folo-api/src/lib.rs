//! FOLO HTTP API types: the serde request and response bodies of `docs/API.md`.
//!
//! This crate holds data types only (no IO, no async), so it can be shared by `folo-server`, the CLI, `folo-client`,
//! the MCP server (`folo-mcp`, with the `schema` feature), `folo-cloud`, folo-vision's trainer (its config and
//! events), `folo-world`, `folo-omni`, `folo-bench`, `folo-wasm` and FOLO Desktop (`apps/desktop`, a separate cargo
//! workspace that depends on this crate by path). Field names and enum spellings are the wire format; keep them in
//! sync with `docs/API.md` and `web/src/lib/api/types.ts`.
//!
//! Conventions: times are RFC 3339 strings, durations are seconds (`*_s`) or milliseconds (`*_ms`), boxes are pixel
//! `xyxy` in the original image, ids are opaque strings.
//!
//! The `schema` feature derives `schemars::JsonSchema` for the wire types (off by default; `folo-mcp` turns it on).

macro_rules! api_structs {
    ($(
        $(#[$meta:meta])*
        $([$($extra:ident),*])?
        $name:ident { $($body:tt)* }
    )*) => {$(
        api_structs!(@s [$(#[$meta])*] [$($($extra,)*)?] $name [] $($body)*);
    )*};
    (@s [$($meta:tt)*] [$($extra:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive(Clone, Debug, PartialEq, $($extra)* Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        $($meta)*
        pub struct $name { $($out)* }
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @opt $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @vec $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "Vec::is_empty")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @flag $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "std::ops::Not::not")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def($fn:literal) $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default = $fn)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(serialize_with = "finite_f64::serialize", deserialize_with = "finite_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def_fin $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "finite_f64::serialize", deserialize_with = "finite_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin_opt $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "finite_opt_f64::serialize", deserialize_with = "finite_opt_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin_opt32 $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "finite_opt_f32::serialize", deserialize_with = "finite_opt_f32::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def_ser($ser:literal, $de:literal) $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = $ser, deserialize_with = $de)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        api_structs!(@s $m $e $n [$($o)* $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?);
    };
}

// A wire name beside each variant generates its serde rename and the string
// accessors. A trailing @other variant decodes future values but stays out of ALL and parse.
macro_rules! api_enums {
    ($(
        $(#[$meta:meta])*
        $([$($extra:ident),*])?
        $name:ident $(($($flag:ident),*))? {
            $($(#[$vmeta:meta])* $v:ident $(= $wire:literal)? $(=> $doc:literal)?),* $(,)?
            $(@other $(#[$ometa:meta])* $other:ident = $fallback:literal $(=> $odesc:literal)? $(,)?)?
        }
    )*) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq, $($($extra,)*)? Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        $(#[$meta])*
        pub enum $name {
            $($(#[$vmeta])* $(#[serde(rename = $wire)])? $(#[doc = $doc])? $v,)*
            $(#[serde(other, rename = $fallback)] $(#[$ometa])* $(#[doc = $odesc])? $other,)?
        }
        api_enums!(@names $name [$($($flag),*)?] { $($v $(=> $wire)?),* } $(extra { $other => $fallback })?);
    )*};
    (@names $ty:ident [] { $($v:ident),* }) => {};
    (@names $ty:ident [$($flag:ident),*] { $($v:ident => $s:literal),* }
        $(extra { $ev:ident => $es:literal })?
    ) => {
        impl $ty {
            api_enums!(@flags [$($flag),*] $ty { $($v),* });
            /// The wire / serialised name.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$v => $s,)*
                    $(Self::$ev => $es,)?
                }
            }
        }
    };
    (@flags [] $ty:ident { $($v:ident),* }) => {};
    (@flags [ALL $(, $rest:ident)*] $ty:ident { $($v:ident),* }) => {
        /// Every known variant, in order.
        pub const ALL: [$ty; 0 $(+ { let _ = stringify!($v); 1 })*] = [$($ty::$v),*];
        api_enums!(@flags [$($rest),*] $ty { $($v),* });
    };
    (@flags [parse $(, $rest:ident)*] $ty:ident { $($v:ident),* }) => {
        /// Parses a wire name.
        pub fn parse(s: &str) -> Option<Self> {
            [$(Self::$v),*].into_iter().find(|v| v.as_str() == s)
        }
        api_enums!(@flags [$($rest),*] $ty { $($v),* });
    };
}

macro_rules! sse_event {
    ($ty:ident { $($v:ident $(($p:ident))? => $name:literal),* $(,)? }) => {
        impl $ty {
            /// The SSE event name.
            pub fn name(&self) -> &'static str {
                match self {
                    $(Self::$v $(($p))? => { $(let _ = $p;)? $name },)*
                }
            }

            /// The JSON `data:` payload.
            pub fn data_json(&self) -> String {
                let r = match self {
                    $(Self::$v $(($p))? => sse_event!(@ser $($p)?),)*
                };
                r.expect("event payloads always serialize")
            }

            /// Parses an SSE event from its `event:` name and `data:` JSON. Returns `None` for unknown event
            /// names (new event types may be added; clients should skip them) and an error for malformed data.
            pub fn from_sse(name: &str, data: &str) -> Option<Result<$ty, serde_json::Error>> {
                Some(match name {
                    $($name => sse_event!(@de $ty $v data $($p)?),)*
                    _ => return None,
                })
            }
        }
    };
    (@ser $p:ident) => { serde_json::to_string($p) };
    (@ser) => { Ok("{}".to_string()) };
    (@de $ty:ident $v:ident $d:ident $p:ident) => { serde_json::from_str($d).map($ty::$v) };
    (@de $ty:ident $v:ident $d:ident) => { Ok($ty::$v) };
}

macro_rules! defaults {
    ($($(#[$meta:meta])* $vis:vis fn $name:ident() -> $ty:ty = $val:expr;)*) => {
        $($(#[$meta])* $vis fn $name() -> $ty { $val })*
    };
}

defaults! {
    pub(crate) fn default_true() -> bool = true;
    pub(crate) fn default_imgsz() -> u32 = 640;
    pub(crate) fn default_one_u32() -> u32 = 1;
    pub(crate) fn default_one_f32() -> f32 = 1.0;
}

pub(crate) fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

pub(crate) fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

mod bench;
mod cloud;
pub mod codes;
mod datasets;
mod errors;
mod inference;
pub mod json;
mod label;
mod models;
pub mod omni;
pub mod omni_readiness;
mod presets;
pub mod rl;
mod run_events;
mod runs;
mod system;
mod throughput;
mod validation;
pub mod weights;
pub mod world;

pub use bench::*;
pub use cloud::*;
pub use datasets::*;
pub use errors::*;
pub use inference::*;
pub use label::*;
pub use models::*;
pub use omni::*;
pub use omni_readiness::*;
pub use presets::*;
pub use rl::*;
pub use run_events::*;
pub use runs::*;
pub use system::*;
pub use throughput::*;
pub use validation::*;
pub use world::*;

#[cfg(test)]
pub(crate) mod test_util {
    use std::fmt::Debug;

    use serde::{Serialize, de::DeserializeOwned};
    use serde_json::json;

    pub(crate) fn assert_wire_enum<T>(
        pairs: &[(T, &str)],
        all: &[T],
        as_str: fn(T) -> &'static str,
        parse: fn(&str) -> Option<T>,
    ) where
        T: Copy + Debug + PartialEq + Serialize + DeserializeOwned,
    {
        assert_eq!(pairs.len(), all.len());
        for &(v, wire) in pairs {
            assert_eq!((as_str(v), parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<T>(json!(wire)).unwrap(), v);
        }
    }

    pub(crate) fn assert_roundtrip<T: Debug + PartialEq + Serialize + DeserializeOwned>(v: &T) -> T {
        let back: T = serde_json::from_str(&serde_json::to_string(v).unwrap()).unwrap();
        assert_eq!(&back, v);
        back
    }

    pub(crate) fn assert_json_rt<T: Debug + PartialEq + Serialize + DeserializeOwned>(
        val: serde_json::Value,
    ) -> T {
        let parsed: T = serde_json::from_value(val).unwrap();
        assert_roundtrip(&parsed)
    }

    macro_rules! check_wire_enums {
        ($($ty:ty => [$(($v:ident, $s:literal)),* $(,)?]);* $(;)?) => {$(
            crate::test_util::assert_wire_enum(&[$( (<$ty>::$v, $s) ),*], &<$ty>::ALL, <$ty>::as_str, <$ty>::parse);
        )*};
    }
    pub(crate) use check_wire_enums;

    #[cfg(feature = "schema")]
    pub(crate) fn schema_json<T: schemars::JsonSchema>() -> String {
        serde_json::to_value(schemars::schema_for!(T)).unwrap().to_string()
    }

    #[cfg(feature = "schema")]
    macro_rules! check_schemas {
        ($($ty:ty),* $(,)?) => { $(let _ = crate::test_util::schema_json::<$ty>();)* };
    }
    #[cfg(feature = "schema")]
    pub(crate) use check_schemas;
}

#[cfg(test)]
mod tests;
