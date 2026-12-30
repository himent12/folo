//! Parsing a large COCO file on several threads.
//!
//! `images` and `annotations` are cut where an element seems to start, and the pieces are parsed at the same time.
//! A cut only counts when the piece before it, parsed element by element from a certain start, ends exactly there, so
//! every accepted piece starts where a parse from the beginning would have been. Anything else, such as malformed
//! JSON, makes the functions here return `None`: the caller then parses the file on one thread, errors included.

use super::gt;
use super::parse::{AnnFields, Key, ParsedBbox, ParsedImage, Sections};
use rayon::prelude::*;
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;

/// Bytes of JSON per piece (about a millisecond's work).
const PIECE: usize = 256 << 10;
/// Files smaller than this are not worth cutting.
const MIN_BYTES: usize = 4 * PIECE;
/// Nested deeper than this, a value might exceed the nesting limit of a parse from the beginning, which starts lower.
const MAX_NESTING: usize = 64;

/// [`Sections`] of a large file; `None` when it is small, unusual or broken.
pub(super) fn sections(text: &str, read_full: bool) -> Option<Sections> {
    worthwhile(text).then(|| sections_in(text, read_full, PIECE)).flatten()
}

/// [`gt::File`] of a large file; `None` when it is small, unusual or broken.
pub(super) fn ground_truth(text: &str) -> Option<gt::File> {
    worthwhile(text).then(|| ground_truth_in(text, PIECE)).flatten()
}

fn worthwhile(text: &str) -> bool {
    text.len() >= MIN_BYTES && !crate::par::is_serial() && rayon::current_num_threads() > 1
}

fn sections_in(text: &str, read_full: bool, piece: usize) -> Option<Sections> {
    let mut out = Sections { images: None, categories: None, annotations: Vec::new() };
    members(text, |key, at| {
        let is_array = text.as_bytes().get(at) == Some(&b'[');
        // The whole parse looks at a value of another kind more closely than `skip` does.
        if matches!(key, "images" | "annotations") && !is_array && !text[at..].starts_with("null") {
            return None;
        }
        match key {
            "images" => {
                out.images = is_array.then(Vec::new);
                if is_array && read_full {
                    let (images, end) = array::<ParsedImage>(text, at, piece, |_| true)?;
                    out.images = Some(images.into_iter().flatten().collect());
                    return Some(end);
                }
            }
            "annotations" if read_full => {
                out.annotations = Vec::new();
                if is_array {
                    let shallow = |a: &AnnFields| !matches!(&a.bbox, ParsedBbox::Invalid(v) if is_deep(v, 0));
                    let (annotations, end) = array(text, at, piece, shallow)?;
                    out.annotations = annotations;
                    return Some(end);
                }
            }
            "categories" => {
                let (categories, end) = value::<Option<Value>>(text, at)?;
                if is_deep_text(&text[at..end]) {
                    return None;
                }
                out.categories = categories;
                return Some(end);
            }
            _ => {}
        }
        if is_array { Some(array::<IgnoredAny>(text, at, piece, |_| true)?.1) } else { skip(text, at) }
    })?;
    Some(out)
}

fn ground_truth_in(text: &str, piece: usize) -> Option<gt::File> {
    let (mut images, mut annotations, mut categories) = (None, None, None);
    members(text, |key, at| {
        let (end, repeated);
        match key {
            "images" => (repeated, end) = store(&mut images, array(text, at, piece, |_| true)?),
            "annotations" => (repeated, end) = store(&mut annotations, array(text, at, piece, |_| true)?),
            "categories" => (repeated, end) = store(&mut categories, value(text, at)?),
            _ => (repeated, end) = (false, skip(text, at)?),
        }
        // Which is an error in a struct.
        (!repeated).then_some(end)
    })?;
    Some(gt::File {
        images: images?.into_iter().flatten().collect(),
        annotations: annotations.unwrap_or_default().into_iter().flatten().collect(),
        categories: categories.unwrap_or_default(),
    })
}

/// Whether `slot` was already filled, and where the value ended.
fn store<T>(slot: &mut Option<T>, (v, end): (T, usize)) -> (bool, usize) {
    (slot.replace(v).is_some(), end)
}

fn is_deep(v: &Value, depth: usize) -> bool {
    depth > MAX_NESTING
        || match v {
            Value::Array(a) => a.iter().any(|v| is_deep(v, depth + 1)),
            Value::Object(o) => o.values().any(|v| is_deep(v, depth + 1)),
            _ => false,
        }
}

/// [`is_deep`] for the text of a valid value. A parsed one has lost what a repeated key replaced, which the whole parse
/// reads all the same.
fn is_deep_text(json: &str) -> bool {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    json.bytes().any(|b| {
        match b {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => in_string = !in_string,
            b'[' | b'{' if !in_string => depth += 1,
            b']' | b'}' if !in_string => depth -= 1,
            _ => {}
        }
        depth > MAX_NESTING
    })
}

fn skip_ws(text: &str, mut at: usize) -> usize {
    while matches!(text.as_bytes().get(at), Some(b' ' | b'\n' | b'\t' | b'\r')) {
        at += 1;
    }
    at
}

/// The value that starts at `at`, and where it ends.
fn value<'a, T: Deserialize<'a>>(text: &'a str, at: usize) -> Option<(T, usize)> {
    let mut de = serde_json::Deserializer::from_str(text.get(at..)?);
    let v = T::deserialize(&mut de).ok()?;
    Some((v, at + de.into_iter::<IgnoredAny>().byte_offset()))
}

fn skip(text: &str, at: usize) -> Option<usize> {
    value::<IgnoredAny>(text, at).map(|(_, end)| end)
}

/// Calls `member(key, start of value)`, which returns the value's end, for the members of the object `text` holds.
fn members(text: &str, mut member: impl FnMut(&str, usize) -> Option<usize>) -> Option<()> {
    let byte = |at: usize| text.as_bytes().get(at).copied();
    let mut at = skip_ws(text, 0);
    if byte(at) != Some(b'{') {
        return None;
    }
    loop {
        at = skip_ws(text, at + 1);
        if byte(at) != Some(b'"') {
            return None;
        }
        let (key, end) = value::<Key>(text, at)?;
        at = skip_ws(text, end);
        if byte(at) != Some(b':') {
            return None;
        }
        at = skip_ws(text, member(&key.0, skip_ws(text, at + 1))?);
        match byte(at)? {
            b',' => {}
            b'}' => return (skip_ws(text, at + 1) == text.len()).then_some(()),
            _ => return None,
        }
    }
}

enum End {
    /// At the limit, which is the start of an element.
    Limit,
    /// After the array's `]`.
    Closed(usize),
}

/// The elements of an array from the one that starts at `at` up to `limit`, or to the array's end.
fn elements<'a, T: Deserialize<'a>>(
    text: &'a str,
    mut at: usize,
    limit: Option<usize>,
    accept: impl Fn(&T) -> bool,
) -> Option<(Vec<T>, End)> {
    let mut out = Vec::new();
    loop {
        let (v, end) = value(text, at)?;
        if !accept(&v) {
            return None;
        }
        out.push(v);
        at = skip_ws(text, end);
        match text.as_bytes().get(at)? {
            b',' => at = skip_ws(text, at + 1),
            b']' => return Some((out, End::Closed(at + 1))),
            _ => return None,
        }
        if limit.is_some_and(|l| at >= l) {
            return (limit == Some(at)).then_some((out, End::Limit));
        }
    }
}

/// The elements of the array that opens at `open`, in order, and where it ends.
fn array<'a, T: Deserialize<'a> + Send>(
    text: &'a str,
    open: usize,
    piece: usize,
    accept: impl Fn(&T) -> bool + Sync,
) -> Option<(Vec<Vec<T>>, usize)> {
    if text.as_bytes().get(open) != Some(&b'[') {
        return None;
    }
    let mut start = skip_ws(text, open + 1);
    if text.as_bytes().get(start) == Some(&b']') {
        return Some((Vec::new(), start + 1));
    }
    let first = first_key(text, start);
    let mut out = Vec::new();
    loop {
        // A few pieces per thread at a time: where the array ends is not known, and pieces after it are wasted.
        let ahead = 1..=4 * rayon::current_num_threads();
        let mut cuts: Vec<usize> = match first {
            Some(first) => {
                let cut_ahead = |k: usize| cut(text, start.checked_add(k.checked_mul(piece)?)?, piece, first);
                ahead.into_par_iter().filter_map(cut_ahead).collect()
            }
            None => Vec::new(),
        };
        cuts.dedup();
        cuts.insert(0, start);
        let ends = cuts[1..].iter().copied().map(Some).chain((cuts.len() == 1).then_some(None));
        let pieces: Vec<(usize, Option<usize>)> = cuts.iter().copied().zip(ends).collect();
        let parsed: Vec<_> =
            pieces.into_par_iter().map(|(at, limit)| elements(text, at, limit, &accept)).collect();
        for p in parsed {
            let (elements, end) = p?;
            out.push(elements);
            if let End::Closed(end) = end {
                return Some((out, end));
            }
        }
        start = *cuts.last()?;
    }
}

/// The object that starts at `at` up to and including its first `:`. Its neighbours usually start the same way.
fn first_key(text: &str, at: usize) -> Option<&[u8]> {
    let head = &text.as_bytes()[at..text.len().min(at + 256)];
    let quote = skip_ws(text, at + 1) - at;
    let colon = head.iter().position(|&b| b == b':')?;
    (head[0] == b'{' && head.get(quote) == Some(&b'"')).then_some(&head[..=colon])
}

/// Where an element that starts with `first` follows another object, in the `window` bytes from `from`.
fn cut(text: &str, from: usize, window: usize, first: &[u8]) -> Option<usize> {
    let b = text.as_bytes();
    let before = |mut at: usize, want: u8| {
        while at > 0 && matches!(b[at - 1], b' ' | b'\n' | b'\t' | b'\r') {
            at -= 1;
        }
        (at > 0 && b[at - 1] == want).then(|| at - 1)
    };
    let mut at = from;
    let end = b.len().min(from.checked_add(window)?);
    while at < end {
        at += b[at..end].iter().position(|&c| c == b'{')?;
        if b[at..].starts_with(first) && before(at, b',').and_then(|comma| before(comma, b'}')).is_some() {
            return Some(at);
        }
        at += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(images: usize, anns: usize, sep: &str) -> String {
        let image = |i| {
            format!(
                r#"{{"license": {i},{sep}"file_name":"{i} é.jpg","height":{},"width":9,"id":{i}}}"#,
                i % 3
            )
        };
        let ann = |i: usize| {
            let segmentation = match i % 4 {
                0 => r#"{"counts":[1,2,3],"size":[4,5]}"#.to_string(),
                1 => format!("[[{i}.5,2,3],[]]"),
                2 => r#"[{"segmentation":1},{"segmentation":2}]"#.to_string(),
                _ => r#""},{\"segmentation\": ]""#.to_string(),
            };
            let bbox = ["[1,2,3,4.25]", "[1,2,3]", "null", r#"[1,"x",{},4]"#][i % 7 % 4];
            format!(
                r#"{{"segmentation":{segmentation},{sep}"image_id":{},"bbox":{bbox},"category_id":{}}}"#,
                i % 5,
                i % 3
            )
        };
        let join = |v: Vec<String>| v.join(&format!(",{sep}"));
        format!(
            r#"{{"info":{{"a":[1,{{}}]}},{sep}"images":[{sep}{}{sep}],"annotations":[{}],"categories":[{{"id":1,"name":"c"}}]}}"#,
            join((0..images).map(image).collect()),
            join((0..anns).map(ann).collect())
        ) + sep
    }

    #[test]
    fn pieces_parse_like_the_whole_file() {
        for (images, anns, sep) in
            [(0, 0, ""), (1, 1, " "), (60, 300, ""), (60, 300, "\n  "), (300, 7, "\r\n\t")]
        {
            let text = file(images, anns, sep);
            for read_full in [true, false] {
                let whole = Sections::parse_whole(&text, read_full).unwrap();
                for piece in [50, 97, 1000, 1 << 20] {
                    // Guessed cuts may land inside an element; then there must be no result rather than a wrong one.
                    if let Some(got) = sections_in(&text, read_full, piece) {
                        assert_eq!((&got.images, &got.categories), (&whole.images, &whole.categories));
                        assert!(got.annotations.iter().flatten().eq(whole.annotations.iter().flatten()));
                    } else {
                        assert!(piece <= 1000 && anns > 2, "{images} {anns} {sep:?} {piece}");
                    }
                }
            }
        }
        let plain = |n: usize| {
            let anns: Vec<_> = (0..n)
                .map(|i| format!(r#"{{"image_id":{i},"bbox":[1,2,3,{i}],"category_id":1,"id":{i}}}"#))
                .collect();
            let images: Vec<_> = (0..n).map(|i| format!(r#"{{"id":{i},"file_name":"{i}.jpg"}}"#)).collect();
            format!(r#"{{"annotations":[{}], "images": [{}]}}"#, anns.join(","), images.join(", "))
        };
        for n in [1, 5, 2000] {
            let (text, piece) = (plain(n), 300);
            let whole = Sections::parse_whole(&text, true).unwrap();
            let got = sections_in(&text, true, piece).unwrap();
            assert!(got.annotations.iter().flatten().eq(whole.annotations.iter().flatten()));
            assert!(got.images == whole.images && (n < 2000 || got.annotations.len() > 100));
            let (a, b) =
                (ground_truth_in(&text, piece).unwrap(), serde_json::from_str::<gt::File>(&text).unwrap());
            let key = |f: &gt::File| {
                let anns: Vec<_> =
                    f.annotations.iter().map(|a| (a.image_id, a.category_id, a.bbox)).collect();
                (f.images.iter().map(|i| (i.id, i.file_name.clone())).collect::<Vec<_>>(), anns)
            };
            assert_eq!(key(&a), key(&b));
        }
    }

    #[test]
    fn unusual_files_are_left_to_the_whole_parse() {
        let deep = format!("{}1{}", "[".repeat(100), "]".repeat(100));
        for text in [
            r#"[1]"#.to_string(),
            r#"{"images":[{"id":1}]"#.into(),
            r#"{"images":[{"id":1},]}"#.into(),
            r#"{"images":[{"id":1} {"id":2}]}"#.into(),
            r#"{"images":[]} x"#.into(),
            r#"{"images":[],}"#.into(),
            r#"{"images":[], images:1}"#.into(),
            r#"{"images":[{"id":1e999}]}"#.into(),
            r#"{"images":[],"annotations":1e999}"#.into(),
            r#"{"images":[],"annotations":"\ud800"}"#.into(),
            r#"{"images":{"a":"\ud800"},"annotations":[]}"#.into(),
            r#"{"images":[],"annotations":3}"#.into(),
            r#"{"images":[],"annotations":nullx}"#.into(),
            format!(r#"{{"images":[],"annotations":[{{"image_id":1,"bbox":{deep}}}]}}"#),
            format!(r#"{{"images":[],"categories":{deep}}}"#),
        ] {
            assert!(sections_in(&text, true, 10).is_none(), "{text}");
        }
        for text in [r#"{"annotations":[]}"#, r#"{"images":[],"images":[]}"#, r#"{"images":null}"#] {
            assert!(ground_truth_in(text, 10).is_none(), "{text}");
        }
        let odd = r#"{"images":null,"annotations":[{"image_id":1}],"annotations":null,"categories":null}"#;
        let (got, whole) = (sections_in(odd, true, 10).unwrap(), Sections::parse_whole(odd, true).unwrap());
        assert_eq!((got.images, got.categories), (whole.images, whole.categories));
        assert!(got.annotations.iter().chain(&whole.annotations).all(Vec::is_empty));
    }

    #[test]
    fn nesting_that_a_repeated_key_hides_is_as_deep_as_in_the_whole_parse() {
        let nested = |n: usize| format!("{}0{}", "[".repeat(n), "]".repeat(n));
        let pad = " ".repeat(MIN_BYTES);
        let pools = [1, 2].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
        for n in [1, 61, 62, 63, 64, 65, 122, 123, 124, 125, 126, 127, 128, 129] {
            let deep = nested(n);
            let head = r#"{"images":[{"id":1,"file_name":"x.png"}]"#;
            for text in [
                format!(r#"{head},"categories":[{{"id":1,"name":"x","extra":{deep},"extra":0}}]}}{pad}"#),
                format!(r#"{head},"categories":{deep},"categories":[{{"id":1,"name":"x"}}]}}{pad}"#),
                format!(r#"{head},"annotations":[{{"image_id":1,"bbox":{deep},"bbox":[1,2,3,4]}}]}}{pad}"#),
                format!(r#"{head},"annotations":[{{"image_id":1,"bbox":[{{"a":{deep},"a":0}}]}}]}}{pad}"#),
            ] {
                // In one piece or several.
                let flat = |r: serde_json::Result<Sections>| {
                    r.map(|s| {
                        (s.images, s.categories, s.annotations.into_iter().flatten().collect::<Vec<_>>())
                    })
                    .map_err(|e| e.to_string())
                };
                let whole = [true, false].map(|full| flat(Sections::parse_whole(&text, full)));
                for pool in &pools {
                    let got = pool.install(|| {
                        [Sections::parse(text.as_bytes()), Sections::parse_categories(text.as_bytes())]
                    });
                    let threads = pool.current_num_threads();
                    assert!(got.map(flat) == whole, "{n} on {threads}: {}", text.trim_end());
                }
            }
        }
        let long = format!(r#"[{{"a[{{":"{}\\\"{}"}},[]]"#, "[".repeat(100), "{".repeat(100));
        assert!(serde_json::from_str::<Value>(&long).is_ok() && !is_deep_text(&long));
        assert!(!is_deep_text(&nested(MAX_NESTING)) && is_deep_text(&nested(MAX_NESTING + 1)));
    }

    #[test]
    fn large_files_get_the_errors_of_the_whole_parse() {
        let anns = |tail: &str| {
            let ann = r#"{"image_id":1,"bbox":[1,2,3,4],"category_id":1}"#;
            format!(r#"{{"images":[],"annotations":[{}]{tail}}}"#, vec![ann; MIN_BYTES / 40].join(","))
        };
        assert!(Sections::parse(anns("").as_bytes()).is_ok());
        for tail in [r#","annotations":1e999"#, r#","annotations":"\ud800""#, r#","images":"\ud800""#] {
            let text = anns(tail);
            let whole = Sections::parse_whole(&text, true).unwrap_err().to_string();
            assert_eq!(Sections::parse(text.as_bytes()).unwrap_err().to_string(), whole, "{tail}");
        }
    }
}
