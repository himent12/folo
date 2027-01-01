//! Safetensors container: reader acceptance rules (docs/FORMAT.md) and FOLO's writer layout.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use folo_core::{DType, Tensor};
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};

use super::payload::Entry;
pub(super) use super::payload::Sink;
use super::{ensure_err, to_json};
use crate::{Error, Result};

/// Largest accepted header (`N`), in bytes.
pub const MAX_HEADER: u64 = 100_000_000;

macro_rules! file_dtypes {
    ($($var:ident => ($name:literal, $size:literal)),+ $(,)?) => {
        /// Safetensors element type (`FileDType::to_core` maps the five FOLO supports).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[allow(missing_docs)]
        pub enum FileDType { $($var),+ }

        impl FileDType {
            /// Header spelling (`"F32"`, `"BF16"`, ...).
            pub fn as_str(self) -> &'static str {
                match self { $(Self::$var => $name),+ }
            }

            /// Parse a header spelling.
            pub fn parse(s: &str) -> Option<Self> {
                match s { $($name => Some(Self::$var)),+, _ => None }
            }

            /// Bytes per element.
            pub fn size(self) -> usize {
                match self { $(Self::$var => $size),+ }
            }

            /// The folo-core dtype (`F32`, `F16`, `I64`, `U8`, `U32`).
            pub fn to_core(self) -> Option<DType> {
                Some(match self {
                    Self::F32 => DType::F32,
                    Self::F16 => DType::F16,
                    Self::I64 => DType::I64,
                    Self::U8 => DType::U8,
                    Self::U32 => DType::U32,
                    _ => return None,
                })
            }

            /// The file dtype of a folo-core dtype.
            pub fn from_core(d: DType) -> Self {
                match d {
                    DType::F32 => Self::F32,
                    DType::F16 => Self::F16,
                    DType::I64 => Self::I64,
                    DType::U8 => Self::U8,
                    DType::U32 => Self::U32,
                }
            }
        }
    };
}

file_dtypes! {
    Bool => ("BOOL", 1), U8 => ("U8", 1), I8 => ("I8", 1), F8E5M2 => ("F8_E5M2", 1), F8E4M3 => ("F8_E4M3", 1),
    I16 => ("I16", 2), U16 => ("U16", 2), F16 => ("F16", 2), BF16 => ("BF16", 2),
    I32 => ("I32", 4), U32 => ("U32", 4), F32 => ("F32", 4),
    F64 => ("F64", 8), I64 => ("I64", 8), U64 => ("U64", 8),
}

/// One tensor entry of a parsed header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The key.
    pub name: String,
    /// Element type.
    pub dtype: FileDType,
    /// Dimensions (`[]` for a scalar).
    pub shape: Vec<usize>,
    /// `[begin, end)` relative to the start of the data section.
    pub offsets: (usize, usize),
}

impl TensorInfo {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed container: metadata and tensor entries in header order.
#[derive(Debug, Clone)]
pub struct Container {
    /// `__metadata__`, if present.
    pub metadata: Option<BTreeMap<String, String>>,
    /// Tensor entries, in header order.
    pub tensors: Vec<TensorInfo>,
    data_start: usize,
}

impl Container {
    /// Parse and validate `bytes` (the whole file) under docs/FORMAT.md's reader acceptance rules.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_header(bytes, bytes.len() as u64)
    }

    /// Everything after the header of `bytes`, the file this was parsed from.
    pub(super) fn data_section<'a>(&self, bytes: &'a [u8]) -> &'a [u8] {
        &bytes[self.data_start..]
    }

    /// CRC-32 of the data section of `path`, the file whose header this is. For a file with metadata that this version
    /// cannot read. An open one has [`ModelFile::data_crc32`](super::ModelFile::data_crc32).
    pub fn read_data_crc32(&self, path: &Path) -> Result<u32> {
        let mut f = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
        f.seek(SeekFrom::Start(self.data_start as u64)).map_err(|e| Error::io(path, e))?;
        let (mut crc, mut part) = (crc32fast::Hasher::new(), vec![0; 1 << 20]);
        loop {
            match f.read(&mut part).map_err(|e| Error::io(path, e))? {
                0 => return Ok(crc.finalize()),
                n => crc.update(&part[..n]),
            }
        }
    }

    /// Read and validate only the header of `path` (`8 + N` bytes) without reading tensor payloads.
    pub fn read_header(path: &Path) -> Result<Self> {
        let f = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
        Self::read_header_from_file(f, path)
    }

    /// Read and validate only the header (`8 + N` bytes) from an already-opened [`std::fs::File`],
    /// avoiding pathname re-opens after caller-side confinement checks.
    pub fn read_header_from_file(mut f: std::fs::File, path: &Path) -> Result<Self> {
        f.seek(SeekFrom::Start(0)).map_err(|e| Error::io(path, e))?;
        let file_len = f.metadata().map_err(|e| Error::io(path, e))?.len();
        let (mut prefix, mut f) = (Vec::with_capacity(8), f.take(8));
        f.read_to_end(&mut prefix).map_err(|e| Error::io(path, e))?;
        if let Ok(len) = <[u8; 8]>::try_from(prefix.as_slice()) {
            let n = u64::from_le_bytes(len);
            if n <= MAX_HEADER && n <= file_len.saturating_sub(8) {
                f.set_limit(n);
                prefix.reserve(n as usize);
                f.read_to_end(&mut prefix).map_err(|e| Error::io(path, e))?;
            }
        }
        Self::parse_header(&prefix, file_len)
    }

    fn parse_header(prefix: &[u8], file_len: u64) -> Result<Self> {
        ensure_err!(
            file_len >= 8 && prefix.len() >= 8,
            Format,
            "{file_len} bytes is too short for the 8-byte header length"
        );
        let n = u64::from_le_bytes(prefix[..8].try_into().expect("8 bytes"));
        ensure_err!(n <= MAX_HEADER, Format, "header length {n} exceeds the {MAX_HEADER}-byte limit");
        ensure_err!(
            8 + n <= file_len,
            Format,
            "header length {n} runs past the end of the {file_len}-byte file"
        );
        let data_start = 8 + n as usize;
        ensure_err!(
            data_start <= prefix.len(),
            Format,
            "header length {n} runs past the end of the {}-byte file",
            prefix.len()
        );
        let header = &prefix[8..data_start];
        ensure_err!(
            header.first() == Some(&b'{'),
            Format,
            "the header must start with `{{` (no leading whitespace or BOM)"
        );
        let end = header.iter().rposition(|&b| b != b' ').expect("starts with `{`") + 1;
        ensure_err!(header[end - 1] == b'}', Format, "the header JSON object may only be followed by spaces");
        let raw: RawHeader =
            serde_json::from_slice(&header[..end]).map_err(|e| Error::Format(format!("header JSON: {e}")))?;

        let data_len = file_len - data_start as u64;
        let mut tensors = Vec::with_capacity(raw.entries.len());
        for (name, r) in raw.entries {
            let err = |msg: String| Error::Format(format!("tensor `{name}`: {msg}"));
            let dtype =
                FileDType::parse(&r.dtype).ok_or_else(|| err(format!("unknown dtype `{}`", r.dtype)))?;
            let (mut numel, mut extent, mut shape) = (1usize, 1usize, Vec::with_capacity(r.shape.len()));
            for &d in &r.shape {
                let d = usize::try_from(d).map_err(|_| err(format!("dimension {d} is too large")))?;
                let ov = || err("shape overflows".into());
                numel = numel.checked_mul(d).ok_or_else(ov)?;
                extent = extent.checked_mul(d.max(1)).ok_or_else(ov)?;
                shape.push(d);
            }
            let nbytes = numel.checked_mul(dtype.size()).ok_or_else(|| err("size overflows".into()))?;
            let [b, e] = r.data_offsets;
            let (Ok(b), Ok(e)) = (usize::try_from(b), usize::try_from(e)) else {
                return Err(err(format!("invalid data_offsets [{b}, {e}]")));
            };
            ensure_err!(b <= e, Format, "tensor `{name}`: invalid data_offsets [{b}, {e}]");
            ensure_err!(
                e - b == nbytes,
                Format,
                "tensor `{name}`: data_offsets [{b}, {e}] hold {} bytes, but {} {:?} needs {nbytes}",
                e - b,
                dtype.as_str(),
                shape
            );
            tensors.push(TensorInfo { name, dtype, shape, offsets: (b, e) });
        }
        let mut order: Vec<&TensorInfo> = tensors.iter().collect();
        order.sort_by_key(|t| t.offsets);
        let mut cursor = 0usize;
        for t in order {
            ensure_err!(
                t.offsets.0 == cursor,
                Format,
                "tensor `{}` starts at {} but the previous tensor ends at {cursor} (overlap or hole)",
                t.name,
                t.offsets.0
            );
            cursor = t.offsets.1;
        }
        ensure_err!(
            cursor as u64 == data_len,
            Format,
            "the tensors cover {cursor} bytes but the data section has {data_len}"
        );
        Ok(Container { metadata: raw.metadata, tensors, data_start })
    }

    pub(super) fn write_with_metadata_edits(
        &self,
        bytes: &[u8],
        writer: &mut dyn Write,
        fallback: &super::Metadata,
        edit: impl FnOnce(&mut BTreeMap<String, String>),
    ) -> Result<()> {
        // Re-read the physical header in order. The logical container has consumed
        // folo.packing and replaced packed blocks' U8 descriptors with decoded shapes.
        let raw: RawHeader = serde_json::from_slice(&bytes[8..self.data_start])
            .map_err(|e| Error::Format(format!("header JSON: {e}")))?;
        let mut meta = raw.metadata.unwrap_or_default();
        if !meta.contains_key("folo.format") {
            meta.extend(fallback.to_map());
        }
        edit(&mut meta);
        let mut header = format!("{{\"__metadata__\":{}", to_json(&meta));
        for (name, info) in raw.entries {
            let _ = write!(header, ",{}:{}", to_json(&name), to_json(&info));
        }
        header.push('}');
        write_header(writer, header)?;
        writer
            .write_all(&bytes[self.data_start..])
            .map_err(|source| Error::Io { path: "<writer>".into(), source })
    }

    /// Raw little-endian bytes of `info` within `bytes`.
    pub fn data<'a>(&self, bytes: &'a [u8], info: &TensorInfo) -> &'a [u8] {
        &bytes[self.data_start + info.offsets.0..self.data_start + info.offsets.1]
    }
}

/// Decode a tensor's bytes into a CPU tensor.
pub fn decode(info: &TensorInfo, data: &[u8]) -> Result<Tensor> {
    let dtype = info.dtype.to_core().ok_or_else(|| {
        Error::Load(format!(
            "tensor `{}` has dtype {}, which FOLO does not support",
            info.name,
            info.dtype.as_str()
        ))
    })?;
    Ok(Tensor::from_bytes(&swap_le(data, info.dtype.size()), dtype, info.shape.as_slice())?)
}

pub(super) fn swap_le(b: &[u8], _size: usize) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(b)
    }
    #[cfg(target_endian = "big")]
    {
        let mut v = b.to_vec();
        v.chunks_exact_mut(_size).for_each(<[u8]>::reverse);
        Cow::Owned(v)
    }
}

/// Write a safetensors file in FOLO's layout (descending dtype size, then name, 8-aligned data).
///
/// No tensor is locked while `w` runs, so `w` may use them. Each tensor is written as it is when its turn comes; one
/// that another handle converts to a different dtype meanwhile is an error.
pub fn write(
    w: &mut dyn Write,
    metadata: Option<&BTreeMap<String, String>>,
    tensors: &[(String, Tensor)],
) -> Result<()> {
    write_to(w, metadata, tensors, Sink::Caller)
}

/// [`write()`] for a `w` of the given kind.
pub(super) fn write_to(
    w: &mut dyn Write,
    metadata: Option<&BTreeMap<String, String>>,
    tensors: &[(String, Tensor)],
    sink: Sink,
) -> Result<()> {
    let mut seen = HashSet::with_capacity(tensors.len());
    for (n, _) in tensors {
        ensure_err!(
            n != "__metadata__" && seen.insert(n.as_str()),
            Invalid,
            "safetensors writer: duplicate or reserved tensor name `{n}`"
        );
    }
    let entries = entries(tensors);
    let (mut header, mut first, mut offset) = (String::from("{"), true, 0usize);
    if let Some(m) = metadata {
        let _ = write!(header, "\"__metadata__\":{}", to_json(m));
        first = false;
    }
    for e in &entries {
        let nbytes = e.tensor.numel() * e.dtype.size_in_bytes();
        if !first {
            header.push(',');
        }
        first = false;
        let _ = write!(
            header,
            "{}:{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
            to_json(e.name),
            FileDType::from_core(e.dtype).as_str(),
            to_json(e.tensor.dims()),
            offset,
            offset + nbytes
        );
        offset += nbytes;
    }
    header.push('}');
    write_header(w, header)?;
    super::payload::write_all(w, &entries, sink)
}

/// The tensors in the order of the file.
fn entries(tensors: &[(String, Tensor)]) -> Vec<Entry<'_>> {
    let mut entries: Vec<Entry<'_>> =
        tensors.iter().map(|(name, tensor)| Entry { name, tensor, dtype: tensor.dtype() }).collect();
    entries.sort_by_key(|e| (std::cmp::Reverse(e.dtype.size_in_bytes()), e.name));
    entries
}

/// CRC-32 (the one of zip and PNG) of the data section that [`write_file`] gives a file with these tensors. A file's own
/// is [`ModelFile::data_crc32`](super::ModelFile::data_crc32). With the `ema.*` tensors only it is
/// [`ModelFile::ema_crc32`](super::ModelFile::ema_crc32), because other tensors between them do not change their order.
pub fn data_crc32(tensors: &[(String, Tensor)]) -> Result<u32> {
    struct Crc(crc32fast::Hasher);
    impl Write for Crc {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut crc = Crc(crc32fast::Hasher::new());
    super::payload::write_all(&mut crc, &entries(tensors), Sink::Own)?;
    Ok(crc.0.finalize())
}

fn write_header(w: &mut dyn Write, mut header: String) -> Result<()> {
    while !(8 + header.len()).is_multiple_of(8) {
        header.push(' ');
    }
    let io = |e| Error::Io { path: "<writer>".into(), source: e };
    ensure_err!(header.len() as u64 <= MAX_HEADER, Format, "header exceeds the {MAX_HEADER}-byte limit");
    w.write_all(&(header.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(header.as_bytes()).map_err(io)
}

/// Create a uniquely named temp file next to `path` (`<path>.<pid>.<n>.tmp`, `create_new`).
pub fn create_temp_beside(path: &Path) -> Result<(PathBuf, std::fs::File)> {
    let mut last = PathBuf::new();
    super::create_unique_temp(|n| {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.{n}.tmp", std::process::id()));
        last = PathBuf::from(name);
        last.clone()
    })
    .map_err(|e| Error::io(&last, e))
}

/// [`write()`] to `path` atomically via [`create_temp_beside`] and [`rename_over`](super::rename_over).
pub fn write_file(
    path: &Path,
    metadata: Option<&BTreeMap<String, String>>,
    tensors: &[(String, Tensor)],
) -> Result<()> {
    write_file_with(path, metadata, tensors, super::RenameRetry::DEFAULT)
}

pub(crate) fn write_file_with(
    path: &Path,
    metadata: Option<&BTreeMap<String, String>>,
    tensors: &[(String, Tensor)],
    retry: super::RenameRetry,
) -> Result<()> {
    let (tmp, f) = create_temp_beside(path)?;
    let res = (|| {
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        write_to(&mut w, metadata, tensors, Sink::Own)?;
        w.into_inner()
            .map_err(|e| Error::io(&tmp, e.into_error()))?
            .sync_all()
            .map_err(|e| Error::io(&tmp, e))?;
        super::rename_over_with(&tmp, path, retry).map(drop).map_err(|e| Error::io(path, e))
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

struct RawHeader {
    metadata: Option<BTreeMap<String, String>>,
    entries: Vec<(String, RawInfo)>,
}

#[derive(Deserialize, serde::Serialize)]
struct RawInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct StringMap(BTreeMap<String, String>);

macro_rules! impl_map_de {
    ($ty:ty, $expect:literal, |$map:ident| $body:block) => {
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = $ty;
                    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                        f.write_str($expect)
                    }
                    fn visit_map<A: MapAccess<'de>>(self, mut $map: A) -> std::result::Result<$ty, A::Error> {
                        $body
                    }
                }
                d.deserialize_map(V)
            }
        }
    };
}

impl_map_de!(RawHeader, "a JSON object", |map| {
    let (mut seen, mut out) = (HashSet::new(), RawHeader { metadata: None, entries: Vec::new() });
    while let Some(key) = map.next_key::<String>()? {
        if !seen.insert(key.clone()) {
            return Err(de::Error::custom(format!("duplicate key `{key}`")));
        }
        if key == "__metadata__" {
            out.metadata = Some(map.next_value::<StringMap>()?.0);
        } else {
            out.entries.push((key, map.next_value()?));
        }
    }
    Ok(out)
});

impl_map_de!(StringMap, "an object mapping strings to strings", |map| {
    let mut out = BTreeMap::new();
    while let Some((k, v)) = map.next_entry::<String, String>()? {
        if out.insert(k.clone(), v).is_some() {
            return Err(de::Error::custom(format!("duplicate __metadata__ key `{k}`")));
        }
    }
    Ok(StringMap(out))
});

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn the_checksum_of_tensors_is_the_one_of_their_data_section() {
        let bytes =
            |name: &str, b: &[u8]| (name.to_string(), Tensor::from_bytes(b, DType::U8, [b.len()]).unwrap());
        // The check value that every description of CRC-32 gives.
        assert_eq!(data_crc32(&[bytes("a", b"123456789")]).unwrap(), 0xCBF4_3926);

        let wide = Tensor::from_bytes(&[7u8; 24], DType::F32, [2, 3]).unwrap();
        let tensors = [bytes("a", b"xyz"), ("b".into(), wide.transpose(0, 1).unwrap()), ("c".into(), wide)];
        let mut out = Vec::new();
        write(&mut out, None, &tensors).unwrap();
        let section = Container::parse(&out).unwrap().data_section(&out).to_vec();
        assert_eq!((section.len(), crc32fast::hash(&section)), (51, data_crc32(&tensors).unwrap()));
    }

    #[test]
    fn acceptance_rules() {
        assert!(
            Container::parse(&file(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}  "#, &[0; 4]))
                .is_ok()
        );
        for (h, d) in [
            (r#" {"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, &[0; 4][..]),
            (r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, &[0; 5]),
            (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, &[0; 4]),
            (
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &[0; 4],
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#,
                &[0; 3],
            ),
            (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#, &[0; 2]),
            (r#"{"__metadata__":{"k":1}}"#, &[]),
            (r#"{"__metadata__":{"k":"a","k":"b"}}"#, &[]),
            (r#"{"a":{"dtype":"Q8","shape":[1],"data_offsets":[0,1]}}"#, &[0; 1]),
            ("{}\n", &[]),
        ] {
            assert!(Container::parse(&file(h, d)).is_err(), "accepted {h}");
        }
        assert!(Container::parse(&[(MAX_HEADER + 1).to_le_bytes().as_slice(), b"{"].concat()).is_err());

        let z = file(
            r#"{"s":{"dtype":"I64","shape":[],"data_offsets":[0,8]},"z":{"dtype":"F32","shape":[0,3],"data_offsets":[8,8]}}"#,
            &[1, 0, 0, 0, 0, 0, 0, 0],
        );
        let c = Container::parse(&z).unwrap();
        let s = c.tensors.iter().find(|t| t.name == "s").unwrap();
        assert_eq!(decode(s, c.data(&z, s)).unwrap().item::<i64>().unwrap(), 1);
        let bf = file(r#"{"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, &[0; 2]);
        let c = Container::parse(&bf).unwrap();
        let e = decode(&c.tensors[0], c.data(&bf, &c.tensors[0])).unwrap_err().to_string();
        assert!(e.contains("BF16") && e.contains("not support"), "{e}");
    }

    #[test]
    fn zero_sized_tensor_with_overflowing_dims_is_refused() {
        let f = file(r#"{"z":{"dtype":"F32","shape":[0,4294967296,4294967296],"data_offsets":[0,0]}}"#, &[]);
        assert!(Container::parse(&f).unwrap_err().to_string().contains("shape overflows"));
        let ok = file(r#"{"z":{"dtype":"F32","shape":[0,65536,65536],"data_offsets":[0,0]}}"#, &[]);
        let c = Container::parse(&ok).unwrap();
        assert_eq!(decode(&c.tensors[0], c.data(&ok, &c.tensors[0])).unwrap().dims(), &[0, 65536, 65536]);
    }

    #[test]
    fn read_header_applies_the_same_rules_from_disk() {
        let dir = TestDir::new("nn-header");
        let path = dir.join("f.safetensors");
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Container::read_header(&path)
        };
        let ok = file(
            r#"{"__metadata__":{"folo.dtype":"F16"},"b":{"dtype":"F16","shape":[2],"data_offsets":[4,8]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}  "#,
            &[0; 8],
        );
        let (whole, header) = (Container::parse(&ok).unwrap(), read(&ok).unwrap());
        assert_eq!(header.read_data_crc32(&path).unwrap(), crc32fast::hash(&[0; 8]));
        assert_eq!((header.metadata, header.tensors), (whole.metadata, whole.tensors));
        let long = [ok.as_slice(), &[0]].concat();
        for bad in [&long[..], &ok[..ok.len() - 1]] {
            assert!(read(bad).unwrap_err().to_string().contains("data section"));
        }
        assert!(read(&[1, 0, 0]).is_err());
        assert!(read(&file("{}", &[])[..9]).unwrap_err().to_string().contains("runs past the end"));
        assert!(
            read(&[(MAX_HEADER + 1).to_le_bytes().as_slice(), b"{"].concat())
                .unwrap_err()
                .to_string()
                .contains("limit")
        );
        assert!(Container::read_header(&dir.join("missing")).is_err());
    }
}
