//! Detection boxes from JS into [`TrackInputBox`]es: a direct read of plain `{ class, name, score, x1, y1, x2, y2 }`
//! objects (what `detect(...)` returns), and the general JSON traversal for everything else.

use js_sys::{JsString, Object, Reflect};
use serde_json::Value;
use wasm_bindgen::prelude::*;

use super::{
    is_int_in_range, is_js_array, js_err, js_to_json_value, object_keys, parse_track_boxes_json,
    read_js_array_len,
};
use crate::tracker::TrackInputBox;

/// The keys of a plain box, sorted; `name` is optional.
const BOX_KEYS: [&str; 7] = ["class", "name", "score", "x1", "x2", "y1", "y2"];

#[wasm_bindgen]
extern "C" {
    /// A JS value read as a detection box.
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
    #[wasm_bindgen(method, getter, catch, js_name = toJSON)]
    fn to_json(this: &JsBox) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(js_namespace = Object, js_name = getPrototypeOf, catch)]
    fn prototype_of(v: &JsValue) -> Result<JsValue, JsValue>;
}

/// Parse the argument of `FoloTracker.update`.
pub(crate) fn parse_track_boxes(v: &JsValue) -> Result<Vec<TrackInputBox>, JsValue> {
    if !v.is_object() || !is_js_array(v)? {
        return Err(js_err("update: expected an array of detection boxes"));
    }
    if let Some(boxes) = read_plain_boxes(v) {
        return Ok(boxes);
    }
    let Some(Value::Array(items)) = js_to_json_value(v, "boxes", 0)? else {
        return Err(js_err("update: expected an array of detection boxes"));
    };
    parse_track_boxes_json(items).map_err(js_err)
}

/// Read every box property by property, or `None` as soon as anything is not a plain, valid box: the general path
/// then handles the whole array, so aliases, wrappers, `toJSON` and every error message keep one implementation.
fn read_plain_boxes(boxes: &JsValue) -> Option<Vec<TrackInputBox>> {
    let undefined = |v: Result<JsValue, JsValue>| v.is_ok_and(|v| v.is_undefined());
    let len = read_js_array_len(boxes, "", "boxes", 0.0, 10_000.0, "").ok()?;
    if !undefined(boxes.unchecked_ref::<JsBox>().to_json()) {
        return None;
    }
    let plain = prototype_of(&Object::new()).ok()?;
    let mut keys: Option<JsString> = None;
    (0..len)
        .map(|i| {
            let item = Reflect::get_u32(boxes, i).ok()?;
            if !item.is_object() || prototype_of(&item).ok()? != plain {
                return None;
            }
            let own = object_keys(&item).ok()?;
            let joined = own.join(",");
            if keys.as_ref() != Some(&joined) {
                if !is_plain_key_set(own.iter().map(|k| k.as_string())) {
                    return None;
                }
                keys = Some(joined);
            }
            read_box(item.unchecked_ref(), own.length() == 7)
        })
        .collect()
}

fn is_plain_key_set(keys: impl Iterator<Item = Option<String>>) -> bool {
    let Some(mut keys) = keys.collect::<Option<Vec<_>>>() else { return false };
    keys.sort_unstable();
    keys == BOX_KEYS || keys.iter().eq(BOX_KEYS.iter().filter(|k| **k != "name"))
}

fn read_box(b: &JsBox, named: bool) -> Option<TrackInputBox> {
    let class = b.class().ok()?.as_f64().filter(|&c| is_int_in_range(c, 0.0, f64::from(u32::MAX), true))?;
    let name = match named.then(|| b.name()) {
        Some(name) => {
            let name = name.ok()?;
            if name.is_null() { None } else { Some(name.as_string()?) }
        }
        None => None,
    };
    Some(TrackInputBox {
        class: class as u32,
        name,
        score: finite_f32(b.score())?,
        x1: finite_f32(b.x1())?,
        y1: finite_f32(b.y1())?,
        x2: finite_f32(b.x2())?,
        y2: finite_f32(b.y2())?,
    })
}

/// A primitive number that is a finite `f32`, with `-0` read as `0` like the JSON path does.
fn finite_f32(v: Result<JsValue, JsValue>) -> Option<f32> {
    let x = v.ok()?.as_f64()? as f32 + 0.0;
    x.is_finite().then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_key_sets_are_exact() {
        let check = |s: &str| is_plain_key_set(s.split(' ').map(|k| Some(k.to_string())));
        assert!(check("class name score x1 y1 x2 y2"));
        assert!(check("y2 x2 y1 x1 score class"));
        for bad in [
            "",
            "class_id name score x1 y1 x2 y2",
            "class name score x1 y1 x2",
            "class name score x1 y1 x2 y2 track_id",
            "class name score x1 y1 x2 x2",
        ] {
            assert!(!check(bad), "{bad}");
        }
        assert!(!is_plain_key_set([None].into_iter()));
    }
}
