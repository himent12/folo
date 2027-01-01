//! What a run reads from its dataset, as the files of the start record.

use std::collections::BTreeMap;
use std::path::Path;

use folo_data::{Dataset, FileLog, FileRole, IssueKind};
use serde_json::{Value, json};

use super::{INPUTS, Named, TRAIN, VAL, file_name, hex};
use crate::error::{Error, Result};
use crate::preset::coco::sha256_hex;
use crate::train::TrainData;

/// The dataset files of a run.
pub(super) struct Inputs {
    /// `inputs.sha256`: every file, like `sha256sum` writes it.
    list: String,
    /// `train.txt` and `val.txt`: the images in the order of the dataset.
    splits: [String; 2],
    /// The number of lines and the digest of the lines of `list` with images, and of those with labels.
    images: (usize, String),
    labels: (usize, String),
    /// The files about the whole dataset. Those outside of its folder are only here.
    about: Vec<(Named, bool)>,
    left_out: Vec<Value>,
}

impl Inputs {
    pub(super) fn of(data: &TrainData) -> Result<Self> {
        let log = data.train.file_log().expect("checked at setup");
        let mut lines = Vec::new();
        let mut about = Vec::new();
        for f in log.files() {
            let (name, sha256) = (name_of(log, &f.path), hex(&f.sha256));
            if f.role == FileRole::Description {
                let outside = name.is_err();
                let file = name.as_ref().map_or_else(|_| file_name(&f.path), Clone::clone);
                about.push((Named { file, sha256: sha256.clone() }, outside));
                if outside {
                    continue;
                }
            }
            let name = name?;
            let line = format!("{sha256}  {name}\n");
            lines.push((name, f.role, line));
        }
        lines.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        about.sort_by(|a, b| (&a.0.file, &a.0.sha256).cmp(&(&b.0.file, &b.0.sha256)));
        let all = |role: Option<FileRole>| -> (usize, String) {
            let of_role = lines.iter().filter(|l| role.is_none_or(|r| l.1 == r));
            of_role.fold((0, String::new()), |(n, text), l| (n + 1, text + &l.2))
        };
        let digest = |(n, text): (usize, String)| (n, sha256_hex(text.as_bytes()));
        let members = |d: &dyn Dataset| -> Result<String> {
            let paths = (0..d.len()).map(|i| {
                d.image_path(i)
                    .ok_or_else(|| Error::Config("start_record needs images that are files".into()))
            });
            paths.map(|p| Ok(name_of(log, p?)? + "\n")).collect()
        };
        let left_out = log.left_out().into_iter().map(|l| {
            let (image, file) = (name_of_left_out(log, &l.image), name_of_left_out(log, &l.file));
            json!({ "image": image, "file": file, "reason": reason(l.kind) })
        });
        Ok(Self {
            splits: [members(&*data.train)?, members(&*data.val)?],
            images: digest(all(Some(FileRole::Image))),
            labels: digest(all(Some(FileRole::Label))),
            left_out: left_out.collect(),
            list: all(None).1,
            about,
        })
    }

    /// The name, the content and the place of the digest in `record.json` of each file.
    pub(super) fn files(&self) -> [(&'static str, &str, &'static str); 3] {
        [
            (INPUTS, &self.list, "/data/inputs_sha256"),
            (TRAIN, &self.splits[0], "/data/train/sha256"),
            (VAL, &self.splits[1], "/data/val/sha256"),
        ]
    }

    /// `data` in `record.json`.
    pub(super) fn summary(&self) -> Value {
        let split =
            |text: &String| json!({ "images": text.lines().count(), "sha256": sha256_hex(text.as_bytes()) });
        let lines = |(files, sha256): &(usize, String)| json!({ "files": files, "sha256": sha256 });
        json!({
            "files": self.list.lines().count(),
            "inputs_sha256": sha256_hex(self.list.as_bytes()),
            "images": lines(&self.images),
            "labels": lines(&self.labels),
            "about": self.about_json(),
            "train": split(&self.splits[0]),
            "val": split(&self.splits[1]),
            "left_out": self.left_out,
        })
    }

    fn about_json(&self) -> Vec<Value> {
        let file = |(f, outside): &(Named, bool)| {
            let mut v = json!(f);
            if *outside {
                v["outside"] = json!(true);
            }
            v
        };
        self.about.iter().map(file).collect()
    }

    /// The first file about the whole dataset that is not in `then`, or is only there.
    pub(super) fn other_description(&self, then: &Value) -> Option<String> {
        let (now, then) = (self.about_json(), then.as_array().map_or(&[][..], |a| a));
        let only = |a: &[Value], b: &[Value]| a.iter().find(|f| !b.contains(f)).cloned();
        let other = only(&now, then).or_else(|| only(then, &now))?;
        Some(other["file"].as_str().unwrap_or_default().to_string())
    }

    /// For the log.
    pub(super) fn count(&self) -> String {
        format!("{} images and {} label files", self.images.0, self.labels.0)
    }
}

/// `path` as the lists name it.
fn name_of(log: &FileLog, path: &Path) -> Result<String> {
    let refuse =
        |why: &str| Error::Config(format!("start_record cannot list {}: {why}", folo_api::json::path(path)));
    let name = log.relative(path).ok_or_else(|| {
        refuse("it is outside of the dataset folder, or its name is not Unicode. All images and labels have to be inside")
    })?;
    if name.contains(['\n', '\r', '\\']) {
        return Err(refuse("its name has a line break or a backslash"));
    }
    Ok(name)
}

/// How the record names `path`, an image that is not part of the dataset or the file that is the reason. A COCO file and a
/// list of Pascal VOC give names and not paths.
fn name_of_left_out(log: &FileLog, path: &Path) -> String {
    let inside = Some(path).filter(|p| p.is_absolute()).and_then(|p| log.relative(p));
    without_outside(&inside.unwrap_or_else(|| folo_api::json::path(path))).to_string()
}

/// `name`, or only its last part if it leads out of the dataset folder, up or from the root of a drive. That can start
/// anywhere in it: for Linux, `C:\Users\a.jpg` in a list from Windows is a file in the folder of the list. The last part is
/// never a drive, since no folder follows it: `a:b.jpg` is the name of a file there.
fn without_outside(name: &str) -> &str {
    let parts: Vec<&str> = name.split(['/', '\\']).collect();
    let outside = parts.iter().enumerate().any(|(i, p)| match p.as_bytes() {
        [] | [b'.', b'.'] => true,
        [letter, b':', ..] => letter.is_ascii_alphabetic() && i + 1 < parts.len(),
        _ => false,
    });
    if outside { parts.into_iter().rfind(|p| !p.is_empty()).unwrap_or("?") } else { name }
}

fn reason(kind: IssueKind) -> &'static str {
    match kind {
        IssueKind::CorruptImage => "unreadable_image",
        IssueKind::MissingImage => "missing_image",
        IssueKind::BrokenLabel | IssueKind::LabelWarning => "broken_label",
        IssueKind::Other => "repeated_image_id",
    }
}

/// Says where two lists differ first: the files of `inputs.sha256` (`hashed`), or the images of a split.
pub(super) fn first_difference(hashed: bool, then: &str, now: &str) -> String {
    if !hashed {
        let line =
            then.lines().zip(now.lines()).find(|(a, b)| a != b).map(|(a, b)| format!("{b} instead of {a}"));
        let line = line
            .unwrap_or_else(|| format!("{} images instead of {}", now.lines().count(), then.lines().count()));
        return format!("it gives {line}");
    }
    let files = |text| -> BTreeMap<&str, &str> {
        str::lines(text).filter_map(|l| l.split_once("  ")).map(|(hash, name)| (name, hash)).collect()
    };
    let (then, now) = (files(then), files(now));
    let other = then.iter().find_map(|(name, hash)| match now.get(name) {
        None => Some(format!("{name} is missing")),
        Some(h) if h != hash => Some(format!("{name} has other content")),
        Some(_) => None,
    });
    other
        .or_else(|| now.keys().find(|name| !then.contains_key(*name)).map(|name| format!("{name} is new")))
        .unwrap_or_else(|| "its files are in another order".into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_name_that_leads_out_of_the_dataset_loses_its_folders() {
        for (name, want) in [
            ("gone.jpg", "gone.jpg"),
            ("train2017/sub/gone.jpg", "train2017/sub/gone.jpg"),
            ("entry 3 of `images`", "entry 3 of `images`"),
            ("../other/private/gone.jpg", "gone.jpg"),
            ("train/../../private/gone.jpg", "gone.jpg"),
            (r"..\private\gone.jpg", "gone.jpg"),
            ("/home/somebody/gone.jpg", "gone.jpg"),
            ("C:/Users/somebody/gone.jpg", "gone.jpg"),
            (r"C:\Users\somebody\gone.jpg", "gone.jpg"),
            (r"\\server\private\gone.jpg", "gone.jpg"),
            // Below a folder of the dataset, as Linux reads the paths of Windows.
            (r"images/train/C:\Users\somebody\gone.jpg", "gone.jpg"),
            (r"lists/..\private\gone.jpg", "gone.jpg"),
            (r"lists/\Users\somebody\gone.jpg", "gone.jpg"),
            (r"images/\\server\private\gone.jpg", "gone.jpg"),
            (r"C:\Users\somebody\", "somebody"),
            ("images/run 3: cats/gone.jpg", "images/run 3: cats/gone.jpg"),
            (r"images/cats\gone.jpg", r"images/cats\gone.jpg"),
            ("images/train/a:b.png", "images/train/a:b.png"),
            ("a:b.png", "a:b.png"),
            (r"lists/C:private\gone.jpg", "gone.jpg"),
            ("/", "?"),
        ] {
            assert_eq!(super::without_outside(name), want, "{name}");
        }
    }
}
