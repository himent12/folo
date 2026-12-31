//! Detection boxes from JS into [`TrackInputBox`]es.
//!
//! A plain `{ class, name, score, x1, y1, x2, y2 }` object (what `detect(...)` returns) is read straight into its
//! struct; every other element goes through the general JSON conversion, without the masks and keypoints of
//! segmentation and pose results, which can be long and which no tracker reads. The choice is made per element, and the
//! `toJSON`, keys and properties of an element are read once each, in the order of that conversion, so getters,
//! aliases, wrappers and error messages behave as if the whole array had been converted.

use js_sys::{Array, JsString, Object, Reflect};
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

use super::{
    ParsedBox, finish_track_boxes, for_each_prop, insert_json_prop, is_boxed_primitive, is_int_in_range,
    is_js_array, js_content_to_json, js_err, maybe_to_json, own_keys, parse_track_boxes_json,
    read_js_array_len, reject_omitted_js_field, unreadable_prop,
};
use crate::tracker::TrackInputBox;

#[wasm_bindgen]
extern "C" {
    /// A JS object read as a detection box.
    type JsBox;
    #[wasm_bindgen(method, getter, catch)]
    fn class(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn name(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn score(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn x1(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn y1(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn x2(this: &JsBox) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(method, getter, catch)]
    fn y2(this: &JsBox) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(js_namespace = Object, js_name = getPrototypeOf, catch)]
    fn prototype_of(v: &JsValue) -> Result<JsValue, JsValue>;
}

/// Parse the argument of `FoloTracker.update`.
pub(crate) fn parse_track_boxes(v: &JsValue) -> Result<Vec<TrackInputBox>, JsValue> {
    let not_boxes = || js_err("update: expected an array of detection boxes");
    if !v.is_object() || !is_js_array(v)? {
        return Err(not_boxes());
    }
    let replaced = maybe_to_json(v)?;
    if replaced.is_some() || is_boxed_primitive(v) {
        let cur = replaced.as_ref().unwrap_or(v);
        let Some(Value::Array(items)) = js_content_to_json(cur, "boxes", 0, reject_omitted_js_field)? else {
            return Err(not_boxes());
        };
        return parse_track_boxes_json(items).map_err(js_err);
    }
    let len =
        read_js_array_len(v, "invalid options", "boxes", 0.0, 10_000.0, "invalid array length for boxes")?;
    let mut reader = BoxReader { plain: prototype_of(&Object::new())?, layout: None };
    let mut boxes = Vec::with_capacity(len as usize);
    for i in 0..len {
        let item =
            Reflect::get_u32(v, i).map_err(|_| js_err(format!("invalid options: cannot read boxes[{i}]")))?;
        boxes.push(reader.read(&item, i)?);
    }
    finish_track_boxes(boxes).map_err(js_err)
}

/// Properties of segmentation and pose results that are left out.
const UNUSED: [&str; 3] = ["polygons", "rle", "keypoints"];

/// Reads the elements of one array.
struct BoxReader {
    /// `Object.prototype`.
    plain: JsValue,
    /// The last plain key set seen, as its key count and joined keys, with its fields in key order. The count
    /// belongs to the comparison because a key can hold the separator: `{ "class,name": .. }` has one key fewer.
    layout: Option<((u32, JsString), Vec<Field>)>,
}

impl BoxReader {
    fn read(&mut self, item: &JsValue, i: u32) -> Result<ParsedBox, JsValue> {
        let path = || format!("boxes[{i}]");
        let convert = |v: &JsValue| -> Result<ParsedBox, JsValue> {
            let json = js_content_to_json(v, &path(), 1, reject_omitted_js_field)?;
            Ok(ParsedBox::Json(json.unwrap_or(Value::Null)))
        };
        if let Some(replaced) = maybe_to_json(item)? {
            return convert(&replaced);
        }
        let plain = item.is_object() && prototype_of(item).is_ok_and(|p| p == self.plain);
        if !plain || is_js_array(item)? {
            return convert(item);
        }

        let keys = own_keys(item)?;
        let fields = self.fields(&keys).unwrap_or_default();
        let js_box: &JsBox = item.unchecked_ref();
        let mut out = TrackInputBox { class: 0, name: None, score: 0.0, x1: 0.0, y1: 0.0, x2: 0.0, y2: 0.0 };
        let mut unusual = None;
        for (k, field) in fields.iter().enumerate() {
            let value = field.get(js_box).map_err(|_| unreadable_prop(field.key()))?;
            if !field.store(&value, &mut out) {
                unusual = Some((k, value));
                break;
            }
        }
        if unusual.is_none() && !fields.is_empty() {
            return Ok(ParsedBox::Ready(out));
        }

        // Not a plain valid box after all: go on in JSON form from the values already read.
        let (path, mut map, mut next) = (path(), Map::new(), 0);
        if let Some((k, value)) = unusual {
            map.extend(fields[..k].iter().map(|f| (f.key().to_string(), f.load(&out))));
            insert_json_prop(&mut map, fields[k].key().into(), &value, &path, 1, reject_omitted_js_field)?;
            next = k as u32 + 1;
        }
        for_each_prop(item, &keys, next, |name, prop| {
            if UNUSED.contains(&name.as_str()) {
                return Ok(());
            }
            insert_json_prop(&mut map, name, &prop, &path, 1, reject_omitted_js_field)
        })?;
        Ok(ParsedBox::Json(Value::Object(map)))
    }

    /// The fields behind `keys`, or `None` when they are not exactly a plain box's.
    fn fields(&mut self, keys: &Array) -> Option<&[Field]> {
        let count = keys.length();
        if !matches!(count, 6 | 7) {
            return None;
        }
        let found = (count, keys.join(","));
        if self.layout.as_ref().is_none_or(|(known, _)| *known != found) {
            self.layout = Some((found, plain_fields(keys.iter().map(|k| k.as_string()))?));
        }
        self.layout.as_ref().map(|(_, fields)| fields.as_slice())
    }
}

/// A property of a plain box.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    Class,
    Name,
    Score,
    X1,
    Y1,
    X2,
    Y2,
}

impl Field {
    const ALL: [Field; 7] =
        [Field::Class, Field::Name, Field::Score, Field::X1, Field::Y1, Field::X2, Field::Y2];

    fn key(self) -> &'static str {
        match self {
            Field::Class => "class",
            Field::Name => "name",
            Field::Score => "score",
            Field::X1 => "x1",
            Field::Y1 => "y1",
            Field::X2 => "x2",
            Field::Y2 => "y2",
        }
    }

    fn get(self, b: &JsBox) -> Result<JsValue, JsValue> {
        match self {
            Field::Class => b.class(),
            Field::Name => b.name(),
            Field::Score => b.score(),
            Field::X1 => b.x1(),
            Field::Y1 => b.y1(),
            Field::X2 => b.x2(),
            Field::Y2 => b.y2(),
        }
    }

    fn number(self, b: &mut TrackInputBox) -> Option<&mut f32> {
        match self {
            Field::Class | Field::Name => None,
            Field::Score => Some(&mut b.score),
            Field::X1 => Some(&mut b.x1),
            Field::Y1 => Some(&mut b.y1),
            Field::X2 => Some(&mut b.x2),
            Field::Y2 => Some(&mut b.y2),
        }
    }

    /// Set this field of `out`, or return `false` when `value` is not a valid primitive for it.
    fn store(self, value: &JsValue, out: &mut TrackInputBox) -> bool {
        if self == Field::Name {
            out.name = value.as_string();
            return out.name.is_some() || value.is_null();
        }
        let Some(f) = value.as_f64() else { return false };
        match self.number(out) {
            Some(slot) => {
                *slot = narrow(f);
                slot.is_finite()
            }
            None => {
                out.class = f as u32;
                is_int_in_range(f, 0.0, f64::from(u32::MAX), true)
            }
        }
    }

    /// This field of `b` in JSON form.
    fn load(self, b: &TrackInputBox) -> Value {
        match self {
            Field::Class => b.class.into(),
            Field::Name => b.name.clone().into(),
            Field::Score => b.score.into(),
            Field::X1 => b.x1.into(),
            Field::Y1 => b.y1.into(),
            Field::X2 => b.x2.into(),
            Field::Y2 => b.y2.into(),
        }
    }
}

/// The fields named by `keys`, in order, if they are a plain box's: each once, `name` optional, and nothing else.
fn plain_fields(keys: impl Iterator<Item = Option<String>>) -> Option<Vec<Field>> {
    let fields = keys
        .map(|key| {
            let key = key?;
            Field::ALL.into_iter().find(|f| f.key() == key)
        })
        .collect::<Option<Vec<_>>>()?;
    let missing: Vec<Field> = Field::ALL.into_iter().filter(|f| !fields.contains(f)).collect();
    let complete = missing.is_empty() || missing == [Field::Name];
    (complete && fields.len() + missing.len() == Field::ALL.len()).then_some(fields)
}

/// `f` as the JSON conversion narrows it: `-0` reads as `0`, but a negative value too small for `f32` keeps its
/// sign, which orders equal scores.
fn narrow(f: f64) -> f32 {
    if f == 0.0 { 0.0 } else { f as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js_util::json_number_from_f64;

    #[test]
    fn plain_key_sets_are_exact_and_keep_their_order() {
        let fields = |s: &str| plain_fields(s.split(' ').map(|k| Some(k.to_string())));
        assert_eq!(fields("class name score x1 y1 x2 y2"), Some(Field::ALL.to_vec()));
        assert_eq!(
            fields("y2 x2 y1 x1 score class"),
            Some(vec![Field::Y2, Field::X2, Field::Y1, Field::X1, Field::Score, Field::Class])
        );
        for bad in [
            "",
            "class_id name score x1 y1 x2 y2",
            "class,name score x1 y1 x2 y2",
            "class name score x1 y1 x2",
            "class name score x1 y1 x2 y2 track_id",
            "class name score x1 y1 x2 x2",
            "class score x1 y1 x2 y2 y2",
        ] {
            assert_eq!(fields(bad), None, "{bad}");
        }
        assert_eq!(plain_fields([None].into_iter()), None);
    }

    #[test]
    fn narrowing_and_json_form_match_the_json_conversion() {
        let mut b = TrackInputBox { class: 7, name: None, score: 0.0, x1: 0.0, y1: 0.0, x2: 0.0, y2: 0.0 };
        for f in [0.0, -0.0, 1e-50, -1e-50, 5e-324, -5e-324, 0.1, -0.1, 3.0, -3.0, 16_777_217.0] {
            let json = json_number_from_f64(f, "x").unwrap();
            let want: f32 = serde_json::from_value(json).unwrap();
            assert_eq!(narrow(f).to_bits(), want.to_bits(), "{f:e}");
            *Field::Score.number(&mut b).unwrap() = want;
            let back: f32 = serde_json::from_value(Field::Score.load(&b)).unwrap();
            assert_eq!(back.to_bits(), want.to_bits(), "{f:e} through its JSON form");
        }
        assert_eq!((Field::Class.load(&b), Field::Name.load(&b)), (Value::from(7), Value::Null));
    }
}
