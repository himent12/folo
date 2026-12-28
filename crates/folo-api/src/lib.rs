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

macro_rules! impl_default {
    ($ty:ident { $($f:ident: $v:expr),* $(,)? }) => {
        impl Default for $ty {
            fn default() -> Self { Self { $($f: $v),* } }
        }
    };
}

macro_rules! api_structs {
    ($($(#[$meta:meta])* $([$($extra:ident),*])? $name:ident { $($body:tt)* })*) => {$(
        api_structs!(@s [$(#[$meta])*] [$($($extra,)*)?] $name [] $($body)*);
    )*};
    (@s [$($meta:tt)*] [$($extra:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive(Clone, Debug, PartialEq, $($extra)* Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        $($meta)* pub struct $name { $($out)* }
    };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @opt $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @vec $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "Vec::is_empty")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @flag $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, skip_serializing_if = "std::ops::Not::not")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def($fn:literal) $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default = $fn)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(serialize_with = "crate::serde_finite::strict_f64::serialize", deserialize_with = "crate::serde_finite::strict_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def_fin $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "crate::serde_finite::strict_f64::serialize", deserialize_with = "crate::serde_finite::strict_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin_opt_strict $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "crate::serde_finite::strict_opt_f64::serialize", deserialize_with = "crate::serde_finite::strict_opt_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin_opt $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "crate::serde_finite::lenient_opt_f64::serialize", deserialize_with = "crate::serde_finite::lenient_opt_f64::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @fin_opt32 $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = "crate::serde_finite::lenient_opt_f32::serialize", deserialize_with = "crate::serde_finite::lenient_opt_f32::deserialize")] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] @def_ser($ser:literal, $de:literal) $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* #[serde(default, serialize_with = $ser, deserialize_with = $de)] $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
    (@s $m:tt $e:tt $n:ident [$($o:tt)*] $(#[$fm:meta])* pub $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => { api_structs!(@s $m $e $n [$($o)* $(#[$fm])* $(#[doc = $d])? pub $f: $t,] $($($r)*)?); };
}

// A wire name beside each variant generates its serde rename and the string
// accessors. A trailing @other variant decodes future values but stays out of ALL and parse.
macro_rules! api_enums {
    ($($(#[$meta:meta])* $([$($extra:ident),*])? $name:ident $(($($flag:ident),*))? {
        $($(#[$vmeta:meta])* $v:ident $(= $wire:literal)? $(=> $doc:literal)?),* $(,)?
        $(@other $(#[$ometa:meta])* $other:ident = $fallback:literal $(=> $odesc:literal)? $(,)?)?
    })*) => {$(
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
    (@names $ty:ident [$($flag:ident),*] { $($v:ident => $s:literal),* } $(extra { $ev:ident => $es:literal })?) => {
        impl $ty {
            api_enums!(@flags [$($flag),*] $ty { $($v),* });
            /// The wire / serialised name.
            pub fn as_str(self) -> &'static str { match self { $(Self::$v => $s,)* $(Self::$ev => $es,)? } }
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
        pub fn parse(s: &str) -> Option<Self> { [$(Self::$v),*].into_iter().find(|v| v.as_str() == s) }
        api_enums!(@flags [$($rest),*] $ty { $($v),* });
    };
}

macro_rules! api_tagged_enums {
    ($($(#[$meta:meta])* $([$($extra:ident),*])? $name:ident { $($body:tt)* })*) => {$(
        api_tagged_enums!(@e [$(#[$meta])*] [$($($extra,)*)?] $name [] $($body)*);
    )*};
    (@e [$($m:tt)*] [$($e:tt)*] $n:ident [$($v:tt)*]) => {
        #[derive(Clone, Debug, PartialEq, $($e)* Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        #[serde(tag = "kind", rename_all = "snake_case")]
        $($m)* pub enum $n { $($v)* }
    };
    (@e $m:tt $e:tt $n:ident [$($v:tt)*] $(#[$vm:meta])* $vn:ident { $($fb:tt)* } $(=> $vd:literal)? $(, $($r:tt)*)?) => { api_tagged_enums!(@f $m $e $n [$($v)*] [$(#[$vm])* $(#[doc = $vd])?] $vn [] [$($($r)*)?] $($fb)*); };
    (@e $m:tt $e:tt $n:ident [$($v:tt)*] @other $(#[$vm:meta])* $vn:ident $(=> $vd:literal)? $(, $($r:tt)*)?) => { api_tagged_enums!(@e $m $e $n [$($v)* #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] $(#[$vm])* $(#[doc = $vd])? $vn,] $($($r)*)?); };
    (@e $m:tt $e:tt $n:ident [$($v:tt)*] $(#[$vm:meta])* $vn:ident $(=> $vd:literal)? $(, $($r:tt)*)?) => { api_tagged_enums!(@e $m $e $n [$($v)* $(#[$vm])* $(#[doc = $vd])? $vn,] $($($r)*)?); };
    (@f $m:tt $e:tt $n:ident [$($v:tt)*] [$($vm:tt)*] $vn:ident [$($fo:tt)*] [$($r:tt)*]) => { api_tagged_enums!(@e $m $e $n [$($v)* $($vm)* $vn { $($fo)* },] $($r)*); };
    (@f $m:tt $e:tt $n:ident $v:tt $vm:tt $vn:ident [$($fo:tt)*] $r:tt @def($fn:literal) $(#[$fm:meta])* $f:ident: $t:ty $(=> $fd:literal)? $(, $($fr:tt)*)?) => { api_tagged_enums!(@f $m $e $n $v $vm $vn [$($fo)* #[serde(default = $fn)] $(#[$fm])* $(#[doc = $fd])? $f: $t,] $r $($($fr)*)?); };
    (@f $m:tt $e:tt $n:ident $v:tt $vm:tt $vn:ident [$($fo:tt)*] $r:tt @def $(#[$fm:meta])* $f:ident: $t:ty $(=> $fd:literal)? $(, $($fr:tt)*)?) => { api_tagged_enums!(@f $m $e $n $v $vm $vn [$($fo)* #[serde(default)] $(#[$fm])* $(#[doc = $fd])? $f: $t,] $r $($($fr)*)?); };
    (@f $m:tt $e:tt $n:ident $v:tt $vm:tt $vn:ident [$($fo:tt)*] $r:tt $(#[$fm:meta])* $f:ident: $t:ty $(=> $fd:literal)? $(, $($fr:tt)*)?) => { api_tagged_enums!(@f $m $e $n $v $vm $vn [$($fo)* $(#[$fm])* $(#[doc = $fd])? $f: $t,] $r $($($fr)*)?); };
}

macro_rules! api_sse_enum {
    ($(#[$meta:meta])* pub enum $ty:ident { $($(#[$vm:meta])* $v:ident $(($payload:ty))? = $name:literal $(=> $doc:literal)?),* $(,)? }) => {
        $(#[$meta])* #[derive(Clone, Debug, PartialEq)]
        pub enum $ty { $($(#[$vm])* $(#[doc = $doc])? $v $(($payload))?,)* }
        impl $ty {
            /// The SSE event name.
            pub fn name(&self) -> &'static str { match self { $(api_sse_enum!(@pat Self::$v $($payload)?) => $name,)* } }
            /// The JSON `data:` payload.
            pub fn data_json(&self) -> String {
                match self { $(api_sse_enum!(@pat Self::$v $($payload)?, p) => api_sse_enum!(@ser p $($payload)?),)* }
                    .expect("event payloads always serialize")
            }
            /// Parses an SSE event from its `event:` name and `data:` JSON. Returns `None` for unknown event
            /// names (new event types may be added; clients should skip them) and an error for malformed data.
            pub fn from_sse(name: &str, data: &str) -> Option<Result<$ty, serde_json::Error>> {
                Some(match name { $($name => api_sse_enum!(@de $ty $v data $($payload)?),)* _ => return None })
            }
        }
    };
    (@pat Self::$v:ident $t:ty) => { Self::$v(_) };
    (@pat Self::$v:ident) => { Self::$v };
    (@pat Self::$v:ident $t:ty, $p:ident) => { Self::$v($p) };
    (@pat Self::$v:ident, $p:ident) => { Self::$v };
    (@ser $p:ident $t:ty) => { serde_json::to_string($p) };
    (@ser $p:ident) => { Ok("{}".to_string()) };
    (@de $ty:ident $v:ident $d:ident $t:ty) => { serde_json::from_str($d).map($ty::$v) };
    (@de $ty:ident $v:ident $d:ident) => { Ok($ty::$v) };
}

pub(crate) mod serde_finite {
    use serde::{Deserialize, Deserializer, Serializer, de, ser, ser::SerializeSeq};

    #[inline]
    pub(crate) fn canonical_finite(v: f64, label: &str) -> Result<f64, String> {
        if v.is_finite() {
            Ok(if v == 0.0 { 0.0 } else { v })
        } else {
            Err(format!("{label} must be finite, got {v}"))
        }
    }

    fn to_finite_f32(v: Option<f64>) -> Option<f32> {
        v.map(|x| x as f32).filter(|f| f.is_finite())
    }

    macro_rules! serde_mod {
        ($($name:ident($st:ty => $dt:ty): |$v:ident, $s:ident| $ser:expr; |$d:ident| $de:expr;)*) => {$(
            pub(crate) mod $name {
                use super::*;
                pub fn serialize<S: Serializer>($v: &$st, $s: S) -> Result<S::Ok, S::Error> { $ser }
                pub fn deserialize<'de, D: Deserializer<'de>>($d: D) -> Result<$dt, D::Error> { $de }
            }
        )*};
    }

    serde_mod! {
        strict_f64(f64 => f64):
            |v, s| s.serialize_f64(canonical_finite(*v, "metric").map_err(ser::Error::custom)?);
            |d| canonical_finite(f64::deserialize(d)?, "metric").map_err(de::Error::custom);
        strict_opt_f64(Option<f64> => Option<f64>):
            |v, s| match v {
                Some(x) => s.serialize_some(&canonical_finite(*x, "optional metric").map_err(ser::Error::custom)?),
                None => s.serialize_none(),
            };
            |d| Option::<f64>::deserialize(d)?.map(|x| canonical_finite(x, "optional metric").map_err(de::Error::custom)).transpose();
        lenient_opt_f64(Option<f64> => Option<f64>):
            |v, s| match v.filter(|x| x.is_finite()) { Some(x) => s.serialize_f64(x), None => s.serialize_none() };
            |d| Ok(Option::<f64>::deserialize(d)?.filter(|x| x.is_finite()));
        lenient_opt_f32(Option<f32> => Option<f32>):
            |v, s| match v.filter(|x| x.is_finite()) { Some(x) => s.serialize_f32(x), None => s.serialize_none() };
            |d| Ok(to_finite_f32(Option::<f64>::deserialize(d)?));
        lenient_opt_f32_vec([Option<f32>] => Vec<Option<f32>>):
            |values, s| {
                let mut seq = s.serialize_seq(Some(values.len()))?;
                for v in values { seq.serialize_element(&v.filter(|x| x.is_finite()))?; }
                seq.end()
            };
            |d| Ok(Vec::<Option<f64>>::deserialize(d)?.into_iter().map(to_finite_f32).collect());
    }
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

    pub(crate) fn assert_omits_keys<T: Serialize>(v: &T, keys: &[&str]) -> serde_json::Value {
        let val = serde_json::to_value(v).unwrap();
        let obj = val.as_object().unwrap();
        for &k in keys {
            assert!(!obj.contains_key(k), "key `{k}` must be omitted");
        }
        val
    }

    pub(crate) fn assert_sse_events<T: Debug + PartialEq>(
        from_sse: fn(&str, &str) -> Option<Result<T, serde_json::Error>>,
        name_of: fn(&T) -> &'static str,
        data_of: fn(&T) -> String,
        cases: &[(&str, &str)],
        bad_name: &str,
    ) {
        for &(name, data) in cases {
            let ev = from_sse(name, data).unwrap().unwrap();
            assert_eq!(name_of(&ev), name);
            assert_eq!(from_sse(name, &data_of(&ev)).unwrap().unwrap(), ev);
        }
        assert!(from_sse("future_event", "{}").is_none() && from_sse(bad_name, "{").unwrap().is_err());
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
        ($($($ty:ty),+ $(,)?);* $(;)?) => { $($(let _ = crate::test_util::schema_json::<$ty>();)+)* };
    }
    #[cfg(feature = "schema")]
    pub(crate) use check_schemas;
}

#[cfg(test)]
mod tests;
