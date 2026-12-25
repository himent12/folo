//! Single-pass streaming JSON parser and field deserializers for COCO instances files.

use serde::de::{
    self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use serde_json::value::RawValue;
use serde_json::{Map, Number, Value};
use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum IdKey {
    Int(i64),
    Str(String),
}

fn parse_canonical_i64(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 20 {
        return None;
    }
    if b == b"0" {
        return Some(0);
    }
    let digits = if b[0] == b'-' { &b[1..] } else { b };
    (!digits.is_empty() && matches!(digits[0], b'1'..=b'9') && digits[1..].iter().all(|c| c.is_ascii_digit()))
        .then(|| s.parse::<i64>().ok())
        .flatten()
}

impl IdKey {
    #[inline]
    pub(super) fn from_str_id(s: &str) -> Self {
        parse_canonical_i64(s).map_or_else(|| IdKey::Str(s.to_string()), IdKey::Int)
    }

    #[inline]
    fn from_string_id(s: String) -> Self {
        parse_canonical_i64(&s).map_or(IdKey::Str(s), IdKey::Int)
    }

    #[inline]
    pub(super) fn from_u64(n: u64) -> Self {
        i64::try_from(n).map_or_else(|_| IdKey::Str(n.to_string()), IdKey::Int)
    }

    #[inline]
    pub(super) fn from_f64(f: f64) -> Self {
        if f.fract() == 0.0 && f.abs() < (1u64 << 53) as f64 {
            IdKey::Int(f as i64)
        } else {
            IdKey::Str(Number::from_f64(f).map_or_else(|| f.to_string(), |n| n.to_string()))
        }
    }

    #[cfg(test)]
    pub(super) fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::Number(n) => Some(
                n.as_i64()
                    .map(IdKey::Int)
                    .or_else(|| n.as_u64().map(IdKey::from_u64))
                    .or_else(|| n.as_f64().map(IdKey::from_f64))
                    .unwrap_or_else(|| IdKey::Str(n.to_string())),
            ),
            Value::String(s) => Some(IdKey::from_str_id(s)),
            _ => None,
        }
    }
}

impl fmt::Display for IdKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IdKey::Int(n) => write!(f, "{n}"),
            IdKey::Str(s) => f.write_str(s),
        }
    }
}

#[inline]
pub(super) fn whole_number_value(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        let f = v.as_f64()?;
        (f.fract() == 0.0 && (0.0..(1u64 << 53) as f64).contains(&f)).then_some(f as u64)
    })
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) enum ParsedBbox {
    #[default]
    Missing,
    Valid([f64; 4]),
    Invalid(Value),
}

#[derive(Debug, PartialEq)]
pub(super) enum ParsedImage {
    Valid { id: IdKey, file_name: String, declared: Option<(u32, u32)> },
    Bad(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) enum ParsedScore {
    #[default]
    Missing,
    Valid(f64),
    Invalid(String),
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct AnnFields {
    pub(super) image_id: Option<IdKey>,
    pub(super) category_id: Option<u64>,
    pub(super) bbox: ParsedBbox,
    pub(super) iscrowd: bool,
    pub(super) score: ParsedScore,
    pub(super) text: String,
}

#[derive(Debug, PartialEq)]
pub(super) struct Sections {
    pub(super) images: Option<Vec<ParsedImage>>,
    pub(super) categories: Option<Value>,
    pub(super) annotations: Vec<AnnFields>,
}

impl Sections {
    pub(super) fn parse(bytes: &[u8]) -> serde_json::Result<Self> {
        Self::parse_inner(bytes, true)
    }
    pub(super) fn parse_categories(bytes: &[u8]) -> serde_json::Result<Self> {
        Self::parse_inner(bytes, false)
    }

    fn parse_inner(bytes: &[u8], read_full: bool) -> serde_json::Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(de::Error::custom)?;
        let mut de = serde_json::Deserializer::from_str(text);
        match (TopSeed { read_full }).deserialize(&mut de).and_then(|out| de.end().map(|()| out)) {
            Ok(out) => Ok(out),
            Err(err) => parse_tolerant(text, read_full).or(Err(err)),
        }
    }

    #[cfg(test)]
    pub(super) fn parse_value(v: Value) -> serde_json::Result<Self> {
        let images = v.get("images").and_then(Value::as_array).map(|arr| {
            arr.iter()
                .map(|im| {
                    match (
                        im.get("id").and_then(IdKey::from_value),
                        im.get("file_name").and_then(Value::as_str),
                    ) {
                        (Some(id), Some(file)) => {
                            let dim = |k| {
                                im.get(k).and_then(Value::as_u64).filter(|&d| d > 0 && d <= u32::MAX as u64)
                            };
                            ParsedImage::Valid {
                                id,
                                file_name: file.to_string(),
                                declared: dim("width").zip(dim("height")).map(|(w, h)| (w as u32, h as u32)),
                            }
                        }
                        _ => ParsedImage::Bad(im.to_string()),
                    }
                })
                .collect()
        });
        let annotations = v
            .get("annotations")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|a| {
                let bbox = match a.get("bbox").filter(|v| !v.is_null()) {
                    None => ParsedBbox::Missing,
                    Some(v) => v
                        .as_array()
                        .filter(|arr| arr.len() == 4)
                        .and_then(|arr| {
                            Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?, arr[3].as_f64()?])
                        })
                        .map_or_else(|| ParsedBbox::Invalid(v.clone()), ParsedBbox::Valid),
                };
                let score = match a.get("score") {
                    None => ParsedScore::Missing,
                    Some(v) => match v {
                        Value::Number(n) => {
                            n.as_f64().map_or_else(|| ParsedScore::Invalid(n.to_string()), ParsedScore::Valid)
                        }
                        Value::Null => ParsedScore::Invalid("null".into()),
                        Value::Bool(b) => ParsedScore::Invalid(b.to_string()),
                        Value::String(s) => ParsedScore::Invalid(format!("{s:?}")),
                        Value::Array(_) => ParsedScore::Invalid("array".into()),
                        Value::Object(_) => ParsedScore::Invalid("object".into()),
                    },
                };
                AnnFields {
                    image_id: a.get("image_id").and_then(IdKey::from_value),
                    category_id: a.get("category_id").and_then(whole_number_value),
                    bbox,
                    iscrowd: a
                        .get("iscrowd")
                        .is_some_and(|v| v.as_bool() == Some(true) || whole_number_value(v) == Some(1)),
                    score,
                    text: String::new(),
                }
            })
            .collect();
        Ok(Sections { images, categories: v.get("categories").cloned(), annotations })
    }
}

fn parse_tolerant(text: &str, read_full: bool) -> serde_json::Result<Sections> {
    let raw: RawSections<'_> = serde_json::from_str(text)?;
    if !read_full {
        return Ok(Sections {
            images: raw.images.map(|_| Vec::new()),
            categories: raw.categories,
            annotations: Vec::new(),
        });
    }
    let images = raw.images.map(|arr| {
        arr.into_iter()
            .map(|r| serde_json::from_str(r.get()).unwrap_or_else(|_| ParsedImage::Bad(r.get().to_string())))
            .collect()
    });
    let annotations = raw
        .annotations
        .into_iter()
        .map(|r| {
            serde_json::from_str(r.get()).unwrap_or_else(|_| {
                let mut score = ParsedScore::Missing;
                if let Ok(fields) =
                    serde_json::from_str::<std::collections::HashMap<Cow<'_, str>, &RawValue>>(r.get())
                    && let Some(raw_s) = fields.get("score")
                {
                    score = serde_json::from_str::<ParsedScore>(raw_s.get())
                        .unwrap_or_else(|_| ParsedScore::Invalid(raw_s.get().to_string()));
                }
                AnnFields { score, text: r.get().to_string(), ..Default::default() }
            })
        })
        .collect();
    Ok(Sections { images, categories: raw.categories, annotations })
}

fn drain_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
    while seq.next_element::<IgnoredAny>()?.is_some() {}
    Ok(())
}
fn drain_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
    while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
    Ok(())
}
fn collect_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<Map<String, Value>, A::Error> {
    let mut m = Map::new();
    while let Some((k, v)) = map.next_entry::<String, Value>()? {
        m.insert(k, v);
    }
    Ok(m)
}

macro_rules! ignore_visits {
    ($ty:ty, $val:expr; $($kind:ident),* $(,)?) => {
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("any JSON value") }
        $(ignore_visits!(@one $ty, $val, $kind);)*
    };
    (@one $ty:ty, $val:expr, bool) => { fn visit_bool<E>(self, _: bool) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, i64) => { fn visit_i64<E>(self, _: i64) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, u64) => { fn visit_u64<E>(self, _: u64) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, f64) => { fn visit_f64<E>(self, _: f64) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, str) => { fn visit_str<E>(self, _: &str) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, unit) => { fn visit_unit<E>(self) -> Result<$ty, E> { Ok($val) } };
    (@one $ty:ty, $val:expr, seq) => { fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<$ty, A::Error> { drain_seq(s)?; Ok($val) } };
    (@one $ty:ty, $val:expr, map) => { fn visit_map<A: MapAccess<'de>>(self, m: A) -> Result<$ty, A::Error> { drain_map(m)?; Ok($val) } };
}

macro_rules! any_deser {
    ($ty:ty, ignore($def:expr; $($ig:ident),* $(,)?); $($arms:tt)*) => {
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = $ty;
                    ignore_visits!($ty, $def; $($ig),*);
                    any_deser!(@arms $ty; $($arms)*);
                }
                d.deserialize_any(V)
            }
        }
    };
    ($ty:ty, non_object($wrap:expr); map($m:ident) => $body:block) => {
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = $ty;
                    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("any JSON value") }
                    fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<$ty, A::Error> { drain_seq(s)?; Ok(($wrap)("expected JSON object, got array".into())) }
                    fn visit_bool<E>(self, v: bool) -> Result<$ty, E> { Ok(($wrap)(format!("expected JSON object, got {v}"))) }
                    fn visit_i64<E>(self, v: i64) -> Result<$ty, E> { Ok(($wrap)(format!("expected JSON object, got {v}"))) }
                    fn visit_u64<E>(self, v: u64) -> Result<$ty, E> { Ok(($wrap)(format!("expected JSON object, got {v}"))) }
                    fn visit_f64<E>(self, v: f64) -> Result<$ty, E> { Ok(($wrap)(format!("expected JSON object, got {v}"))) }
                    fn visit_str<E>(self, v: &str) -> Result<$ty, E> { Ok(($wrap)(format!("expected JSON object, got {v:?}"))) }
                    fn visit_unit<E>(self) -> Result<$ty, E> { Ok(($wrap)("expected JSON object, got null".into())) }
                    fn visit_map<A: MapAccess<'de>>(self, mut $m: A) -> Result<$ty, A::Error> $body
                }
                d.deserialize_any(V)
            }
        }
    };
    (@arms $ty:ty;) => {};
    (@arms $ty:ty; bool($v:ident) => $e:expr; $($r:tt)*) => { fn visit_bool<E>(self, $v: bool) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; i64($v:ident) => $e:expr; $($r:tt)*) => { fn visit_i64<E>(self, $v: i64) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; u64($v:ident) => $e:expr; $($r:tt)*) => { fn visit_u64<E>(self, $v: u64) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; f64($v:ident) => $e:expr; $($r:tt)*) => { fn visit_f64<E>(self, $v: f64) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; str($v:ident) => $e:expr; $($r:tt)*) => { fn visit_str<E>(self, $v: &str) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; string($v:ident) => $e:expr; $($r:tt)*) => { fn visit_string<E>(self, $v: String) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; unit => $e:expr; $($r:tt)*) => { fn visit_unit<E>(self) -> Result<$ty, E> { Ok($e) } any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; seq($s:ident) => $b:block $($r:tt)*) => { #[allow(unused_mut)] fn visit_seq<A: SeqAccess<'de>>(self, mut $s: A) -> Result<$ty, A::Error> $b any_deser!(@arms $ty; $($r)*); };
    (@arms $ty:ty; map($m:ident) => $b:block $($r:tt)*) => { #[allow(unused_mut)] fn visit_map<A: MapAccess<'de>>(self, mut $m: A) -> Result<$ty, A::Error> $b any_deser!(@arms $ty; $($r)*); };
}

struct OptSeq<T>(Option<Vec<T>>);
impl<'de, T: Deserialize<'de>> Deserialize<'de> for OptSeq<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
            type Value = OptSeq<T>;
            ignore_visits!(OptSeq<T>, OptSeq(None); map, bool, i64, u64, f64, str, unit);
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<OptSeq<T>, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element::<T>()? {
                    out.push(item);
                }
                Ok(OptSeq(Some(out)))
            }
        }
        d.deserialize_any(V(PhantomData))
    }
}

struct IsArray(bool);
any_deser!(IsArray, ignore(IsArray(false); map, bool, i64, u64, f64, str, unit);
    seq(seq) => { drain_seq(seq)?; Ok(IsArray(true)) }
);

#[derive(Default)]
struct RawSections<'a> {
    images: Option<Vec<&'a RawValue>>,
    categories: Option<Value>,
    annotations: Vec<&'a RawValue>,
}
any_deser!(RawSections<'de>, ignore(RawSections::default(); seq, bool, i64, u64, f64, str, unit);
    map(map) => {
        let mut out = RawSections::default();
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match key.as_ref() {
                "images" => out.images = map.next_value::<OptSeq<&'de RawValue>>()?.0,
                "categories" => out.categories = map.next_value::<Option<Value>>()?,
                "annotations" => out.annotations = map.next_value::<OptSeq<&'de RawValue>>()?.0.unwrap_or_default(),
                _ => { let _ = map.next_value::<IgnoredAny>()?; }
            }
        }
        Ok(out)
    }
);

struct TopSeed {
    read_full: bool,
}
impl<'de> DeserializeSeed<'de> for TopSeed {
    type Value = Sections;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Sections, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for TopSeed {
    type Value = Sections;
    ignore_visits!(Sections, Sections { images: None, categories: None, annotations: Vec::new() }; seq, bool, i64, u64, f64, str, unit);
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Sections, A::Error> {
        let (mut images, mut categories, mut annotations) = (None, None, Vec::new());
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match key.as_ref() {
                "images" => {
                    images = if self.read_full {
                        map.next_value::<OptSeq<ParsedImage>>()?.0
                    } else {
                        map.next_value::<IsArray>()?.0.then(Vec::new)
                    }
                }
                "categories" => categories = map.next_value::<Option<Value>>()?,
                "annotations" if self.read_full => {
                    annotations = map.next_value::<OptSeq<AnnFields>>()?.0.unwrap_or_default()
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(Sections { images, categories, annotations })
    }
}

any_deser!(ParsedImage, non_object(ParsedImage::Bad); map(map) => {
    let (mut id, mut file_name, mut width, mut height) = (None, None, None, None);
    while let Some(key) = map.next_key::<Cow<'de, str>>()? {
        match key.as_ref() {
            "id" => id = map.next_value::<OptIdKey>()?.0,
            "file_name" => file_name = map.next_value::<OptString>()?.0,
            "width" => width = map.next_value::<OptPosU32>()?.0,
            "height" => height = map.next_value::<OptPosU32>()?.0,
            _ => { let _ = map.next_value::<IgnoredAny>()?; }
        }
    }
    Ok(match (id, file_name) {
        (Some(id), Some(file_name)) => ParsedImage::Valid { id, file_name, declared: width.zip(height) },
        (Some(id), None) => ParsedImage::Bad(format!("id={id}, missing or invalid `file_name`")),
        (None, Some(file_name)) => ParsedImage::Bad(format!("file_name={file_name:?}, missing or invalid `id`")),
        (None, None) => ParsedImage::Bad("missing or invalid `id` and `file_name`".into()),
    })
});

any_deser!(AnnFields, non_object(|text| AnnFields { text, ..Default::default() }); map(map) => {
    let mut a = AnnFields::default();
    while let Some(key) = map.next_key::<Cow<'de, str>>()? {
        match key.as_ref() {
            "image_id" => a.image_id = map.next_value::<OptIdKey>()?.0,
            "category_id" => a.category_id = map.next_value::<OptWholeNumber>()?.0,
            "bbox" => a.bbox = map.next_value::<ParsedBbox>()?,
            "iscrowd" => a.iscrowd = map.next_value::<IsCrowd>()?.0,
            "score" => a.score = map.next_value::<ParsedScore>()?,
            _ => { let _ = map.next_value::<IgnoredAny>()?; }
        }
    }
    if a.image_id.is_none() {
        a.text = match a.category_id {
            Some(cat) => format!("missing or invalid `image_id` (category_id={cat})"),
            None => "missing or invalid `image_id`".into(),
        };
    }
    Ok(a)
});

struct OptIdKey(Option<IdKey>);
any_deser!(OptIdKey, ignore(OptIdKey(None); bool, unit, seq, map);
    i64(v) => OptIdKey(Some(IdKey::Int(v)));
    u64(v) => OptIdKey(Some(IdKey::from_u64(v)));
    f64(v) => OptIdKey(Some(IdKey::from_f64(v)));
    str(v) => OptIdKey(Some(IdKey::from_str_id(v)));
    string(v) => OptIdKey(Some(IdKey::from_string_id(v)));
);

struct OptString(Option<String>);
any_deser!(OptString, ignore(OptString(None); bool, i64, u64, f64, unit, seq, map);
    str(v) => OptString(Some(v.to_string()));
    string(v) => OptString(Some(v));
);

struct OptPosU32(Option<u32>);
any_deser!(OptPosU32, ignore(OptPosU32(None); f64, bool, str, unit, seq, map);
    u64(v) => OptPosU32((v > 0 && v <= u32::MAX as u64).then_some(v as u32));
    i64(v) => OptPosU32((v > 0 && v <= u32::MAX as i64).then_some(v as u32));
);

struct OptWholeNumber(Option<u64>);
any_deser!(OptWholeNumber, ignore(OptWholeNumber(None); bool, str, unit, seq, map);
    u64(v) => OptWholeNumber(Some(v));
    i64(v) => OptWholeNumber((v >= 0).then_some(v as u64));
    f64(f) => OptWholeNumber((f.fract() == 0.0 && (0.0..(1u64 << 53) as f64).contains(&f)).then_some(f as u64));
);

#[derive(Default)]
pub(super) struct IsCrowd(pub(super) bool);
any_deser!(IsCrowd, ignore(IsCrowd(false); str, unit, seq, map);
    bool(b) => IsCrowd(b);
    u64(v) => IsCrowd(v == 1);
    i64(v) => IsCrowd(v == 1);
    f64(f) => IsCrowd(f == 1.0);
);

any_deser!(ParsedScore, ignore(ParsedScore::Missing;);
    i64(v) => ParsedScore::Valid(v as f64);
    u64(v) => ParsedScore::Valid(v as f64);
    f64(v) => ParsedScore::Valid(v);
    bool(v) => ParsedScore::Invalid(v.to_string());
    str(v) => ParsedScore::Invalid(format!("{v:?}"));
    string(v) => ParsedScore::Invalid(format!("{v:?}"));
    unit => ParsedScore::Invalid("null".into());
    seq(s) => { drain_seq(s)?; Ok(ParsedScore::Invalid("array".into())) }
    map(m) => { drain_map(m)?; Ok(ParsedScore::Invalid("object".into())) }
);

enum BboxElem {
    Int(i64),
    Uint(u64),
    Float(f64),
    Other(Value),
}

impl BboxElem {
    #[inline]
    fn as_f64(&self) -> Option<f64> {
        match *self {
            BboxElem::Int(n) => Some(n as f64),
            BboxElem::Uint(n) => Some(n as f64),
            BboxElem::Float(f) => Some(f),
            BboxElem::Other(_) => None,
        }
    }

    fn into_value(self) -> Value {
        match self {
            BboxElem::Int(n) => Value::Number(n.into()),
            BboxElem::Uint(n) => Value::Number(n.into()),
            BboxElem::Float(f) => Number::from_f64(f).map_or(Value::Null, Value::Number),
            BboxElem::Other(v) => v,
        }
    }
}

any_deser!(BboxElem, ignore(BboxElem::Other(Value::Null););
    i64(v) => BboxElem::Int(v);
    u64(v) => BboxElem::Uint(v);
    f64(v) => BboxElem::Float(v);
    bool(v) => BboxElem::Other(Value::Bool(v));
    str(v) => BboxElem::Other(Value::String(v.to_string()));
    string(v) => BboxElem::Other(Value::String(v));
    unit => BboxElem::Other(Value::Null);
    seq(s) => {
        let mut v = Vec::with_capacity(s.size_hint().unwrap_or(0));
        while let Some(elem) = s.next_element::<Value>()? {
            v.push(elem);
        }
        Ok(BboxElem::Other(Value::Array(v)))
    }
    map(m) => { Ok(BboxElem::Other(Value::Object(collect_map(m)?))) }
);

any_deser!(ParsedBbox, ignore(ParsedBbox::Missing;);
    unit => ParsedBbox::Missing;
    bool(v) => ParsedBbox::Invalid(Value::Bool(v));
    i64(v) => ParsedBbox::Invalid(Value::Number(v.into()));
    u64(v) => ParsedBbox::Invalid(Value::Number(v.into()));
    f64(v) => ParsedBbox::Invalid(Number::from_f64(v).map_or(Value::Null, Value::Number));
    str(v) => ParsedBbox::Invalid(Value::String(v.to_string()));
    string(v) => ParsedBbox::Invalid(Value::String(v));
    map(m) => { Ok(ParsedBbox::Invalid(Value::Object(collect_map(m)?))) }
    seq(seq) => {
        let mut head: [Option<BboxElem>; 4] = [None, None, None, None];
        let (mut count, mut all_num) = (0usize, true);
        while count < 4 {
            match seq.next_element::<BboxElem>()? {
                Some(elem) => { all_num &= elem.as_f64().is_some(); head[count] = Some(elem); count += 1; }
                None => break,
            }
        }
        let extra = if count == 4 && all_num {
            match seq.next_element::<Value>()? {
                None => return Ok(ParsedBbox::Valid(head.map(|e| e.unwrap().as_f64().unwrap()))),
                Some(v) => Some(v),
            }
        } else {
            None
        };
        let mut vals: Vec<Value> = head.into_iter().flatten().map(BboxElem::into_value).collect();
        vals.extend(extra);
        while let Some(rest) = seq.next_element::<Value>()? { vals.push(rest); }
        Ok(ParsedBbox::Invalid(Value::Array(vals)))
    }
);
