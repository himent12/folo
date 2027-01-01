//! A part of a dataset without copying it: some of its classes, all classes as one, or a share of its images.
//!
//! [`DatasetView`] wraps any [`Dataset`]. Images stay where they are and are decoded by the dataset itself; only the
//! labels are copied, and only when the classes change.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use super::{Dataset, FileLog, Split};
use crate::bbox::BBox;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::Sample;
use crate::rng::Rng;

/// Name of the class that `single_cls` puts every box in.
pub const SINGLE_CLASS_NAME: &str = "object";

/// RNG stream of [`DatasetView::with_fraction`].
const FRACTION_STREAM: u64 = 0x6672_6163_7469_6f6e;

/// Longer class tables are cut short in messages.
const SHOWN_CLASSES: usize = 20;

/// Which classes of a dataset stay, and what they become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassMap {
    to: Vec<Option<u32>>,
    names: Vec<String>,
}

impl ClassMap {
    /// Keeps the classes of `names` listed in `keep` (all of them for `None`), numbered from 0 in the order of
    /// `names`. With `single_cls`, they all become class 0, called [`SINGLE_CLASS_NAME`] unless only one is left.
    ///
    /// An entry of `keep` is a name in any letter case, an id, `name:NAME` or `id:N`.
    pub fn new(names: &[String], keep: Option<&[String]>, single_cls: bool) -> Result<Self> {
        let kept: BTreeSet<usize> = match keep {
            Some([]) => bail_cfg!("the list of classes is empty"),
            Some(list) => list.iter().map(|entry| find_class(entry.trim(), names)).collect::<Result<_>>()?,
            None => (0..names.len()).collect(),
        };
        let mut to = vec![None; names.len()];
        for (new, &old) in kept.iter().enumerate() {
            to[old] = Some(if single_cls { 0 } else { new as u32 });
        }
        let names = if single_cls && kept.len() > 1 {
            vec![SINGLE_CLASS_NAME.into()]
        } else {
            kept.iter().map(|&old| names[old].clone()).collect()
        };
        Ok(ClassMap { to, names })
    }

    /// The names of the new classes.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The new id of class `old`; `None` when it is left out or unknown.
    pub fn get(&self, old: u32) -> Option<u32> {
        self.to.get(old as usize).copied().flatten()
    }

    /// This map and then `next`.
    fn then(self, next: &ClassMap) -> ClassMap {
        let to = self.to.into_iter().map(|new| new.and_then(|class| next.get(class))).collect();
        ClassMap { to, names: next.names.clone() }
    }

    /// The boxes of `image` that stay, with their new classes and their weights.
    fn relabel(&self, image: usize, boxes: &[BBox], weights: Option<&[f32]>) -> Result<Labels> {
        if let Some(b) = boxes.iter().find(|b| b.class as usize >= self.to.len()) {
            return Err(DataError::Format(format!(
                "image {image} has a box of class {}, but the dataset names {} classes",
                b.class,
                self.to.len()
            )));
        }
        let stays = |b: &BBox| self.get(b.class).is_some();
        Ok(Labels {
            boxes: boxes.iter().filter_map(|b| self.get(b.class).map(|class| BBox { class, ..*b })).collect(),
            weights: weights
                .map(|w| boxes.iter().zip(w).filter(|(b, _)| stays(b)).map(|(_, &w)| w).collect()),
        })
    }

    fn is_identity(&self) -> bool {
        self.to.iter().enumerate().all(|(old, new)| *new == Some(old as u32))
    }
}

fn find_class(entry: &str, names: &[String]) -> Result<usize> {
    let by_name = |name: &str| {
        let exact = names.iter().position(|n| n == name);
        exact.or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name)))
    };
    let by_id = |id: &str| id.parse::<usize>().ok().filter(|&id| id < names.len());
    let (name, id) = match entry.split_once(':').map(|(kind, value)| (kind.trim(), value.trim())) {
        Some(("name", name)) => (by_name(name), None),
        Some(("id", id)) => (None, by_id(id)),
        _ => (by_name(entry), by_id(entry)),
    };
    match (name, id) {
        (Some(name), Some(id)) if name != id => bail_cfg!(
            "class `{entry}` is both the id of `{}` and the name of class {name}; write `id:{id}` or `id:{name}`",
            names[id]
        ),
        (Some(class), _) | (None, Some(class)) => Ok(class),
        (None, None) => {
            let shown: Vec<String> =
                names.iter().take(SHOWN_CLASSES).enumerate().map(|(i, n)| format!("{i} {n}")).collect();
            let more = names.len().saturating_sub(SHOWN_CLASSES);
            let more = if more > 0 { format!(", and {more} more") } else { String::new() };
            bail_cfg!("`{entry}` is not a class of the dataset; its classes: {}{more}", shown.join(", "))
        }
    }
}

struct Labels {
    boxes: Vec<BBox>,
    weights: Option<Vec<f32>>,
}

/// A part of a [`Dataset`]. See the module docs.
pub struct DatasetView {
    base: Arc<dyn Dataset>,
    /// Images of `base` in the view; `None` for all of them.
    images: Option<Vec<u32>>,
    classes: Vec<String>,
    /// From the classes of `base`, when they change.
    map: Option<ClassMap>,
    /// The labels of each image in the view, when they differ from those of `base`.
    labels: Option<Vec<Labels>>,
}

impl DatasetView {
    /// All of `base`.
    pub fn new(base: Arc<dyn Dataset>) -> Self {
        let classes = base.class_names().to_vec();
        DatasetView { base, images: None, classes, map: None, labels: None }
    }

    /// Keeps `fraction` of the images (rounded, at least one), in their order. `seed` alone chooses them, and a smaller
    /// fraction keeps a subset of what a larger one keeps.
    pub fn with_fraction(mut self, fraction: f64, seed: u64) -> Result<Self> {
        if !(fraction > 0.0 && fraction <= 1.0) {
            bail_cfg!("fraction must be above 0 and at most 1, got {fraction}");
        }
        let n = self.len();
        let kept = ((n as f64 * fraction).round() as usize).clamp(n.min(1), n);
        if kept == n {
            return Ok(self);
        }
        let mut order: Vec<usize> = (0..n).collect();
        Rng::derive(&[seed, FRACTION_STREAM]).shuffle(&mut order);
        order.truncate(kept);
        order.sort_unstable();
        if let Some(labels) = self.labels.take() {
            let mut labels: Vec<Option<Labels>> = labels.into_iter().map(Some).collect();
            self.labels = Some(order.iter().filter_map(|&i| labels[i].take()).collect());
        }
        self.images = Some(order.into_iter().map(|i| self.base_index(i) as u32).collect());
        Ok(self)
    }

    /// Changes the classes as `map` says. Boxes of a class that is left out are dropped; their images stay, as
    /// background when no box is left. `map` has to know all classes of the dataset.
    pub fn with_classes(mut self, map: &ClassMap) -> Result<Self> {
        if map.to.len() < self.classes.len() {
            bail_cfg!(
                "the class map is for {} classes, but the dataset has {}",
                map.to.len(),
                self.classes.len()
            );
        }
        self.classes = map.names.clone();
        if map.is_identity() {
            return Ok(self);
        }
        let labels =
            (0..self.len()).map(|i| map.relabel(i, self.boxes(i), self.weights(i))).collect::<Result<_>>()?;
        self.map = Some(self.map.map_or_else(|| map.clone(), |first| first.then(map)));
        self.labels = Some(labels);
        Ok(self)
    }

    fn base_index(&self, index: usize) -> usize {
        self.images.as_ref().map_or(index, |images| images[index] as usize)
    }

    fn known(&self, index: usize) -> Option<usize> {
        (index < self.len()).then(|| self.base_index(index))
    }
}

impl Dataset for DatasetView {
    fn len(&self) -> usize {
        self.images.as_ref().map_or_else(|| self.base.len(), Vec::len)
    }
    fn get(&self, index: usize) -> Result<Sample> {
        let base = self.known(index).ok_or(DataError::OutOfRange { index, len: self.len() })?;
        let mut sample = self.base.get(base)?;
        // Not `self.labels`: a dataset may give scores here that `Dataset::weights` does not know.
        if let Some(map) = &self.map {
            let labels = map.relabel(index, &sample.boxes, sample.weights.as_deref())?;
            (sample.boxes, sample.weights) = (labels.boxes, labels.weights);
        }
        Ok(sample)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        match &self.labels {
            Some(labels) => &labels[index].boxes,
            None => self.base.boxes(self.base_index(index)),
        }
    }
    fn weights(&self, index: usize) -> Option<&[f32]> {
        match &self.labels {
            Some(labels) => labels[index].weights.as_deref(),
            None => self.base.weights(self.base_index(index)),
        }
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn split(&self) -> Split {
        self.base.split()
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.base.image_size(self.known(index)?)
    }
    fn image_path(&self, index: usize) -> Option<&Path> {
        self.base.image_path(self.known(index)?)
    }
    fn encoded_image(&self, index: usize) -> Option<&Path> {
        self.base.encoded_image(self.known(index)?)
    }
    fn file_log(&self) -> Option<&Arc<FileLog>> {
        self.base.file_log()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::InMemoryDataset;
    use crate::synthetic::{SyntheticConfig, write_yolo};
    use crate::test_util::noisy_image;
    use crate::{Batch, CacheMode, DataLoader, ImageFormat, LoaderConfig, open};
    use folo_test_support::TestDir;

    fn strings(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    /// Image `i` is `16 + i` pixels wide and has the classes `i % 3` and `(i + 1) % 3`, weighted when `i` is even.
    fn base(images: usize) -> Arc<InMemoryDataset> {
        let sample = |i: usize| Sample {
            image: noisy_image(i as u64, 16 + i as u32, 16),
            boxes: [i, i + 1].map(|c| BBox::new(c as u32 % 3, 0.5, 0.5, 0.25, 0.5)).to_vec(),
            weights: i.is_multiple_of(2).then(|| vec![0.25, 0.75]),
        };
        Arc::new(InMemoryDataset {
            samples: (0..images).map(sample).collect(),
            classes: strings(&["cat", "dog", "bird"]),
            split: Split::Train,
        })
    }

    fn widths(ds: &dyn Dataset) -> Vec<u32> {
        (0..ds.len()).map(|i| ds.image_size(i).unwrap().0 - 16).collect()
    }

    #[test]
    fn classes_are_kept_by_name_or_id_and_numbered_from_zero() {
        let names = strings(&["cat", "dog", "bird", "Dog"]);
        let map = |keep: &[&str]| ClassMap::new(&names, Some(&strings(keep)), false);
        let m = map(&["2", "CAT"]).unwrap();
        assert_eq!(
            (m.names(), [0, 1, 2, 3, 9].map(|c| m.get(c))),
            (&strings(&["cat", "bird"])[..], [Some(0), None, Some(1), None, None])
        );
        assert_eq!(map(&["Dog", "name:dog", "id:1"]).unwrap().names(), ["dog", "Dog"]);
        for (keep, message) in [
            (&[][..], "empty"),
            (&["cow"], "0 cat, 1 dog"),
            (&["4"], "`4` is not a class"),
            (&["id:cat"], "not a class"),
            (&[""], "not a class"),
        ] {
            let e = map(keep).unwrap_err().to_string();
            assert!(e.contains(message), "{e}");
        }
        let e = ClassMap::new(&strings(&["a", "0"]), Some(&strings(&["0"])), false).unwrap_err().to_string();
        assert!(e.contains("`id:0` or `id:1`"), "{e}");
    }

    #[test]
    fn a_class_view_drops_boxes_and_their_weights_but_no_image() {
        let ds = base(4);
        let map = ClassMap::new(&ds.classes, Some(&strings(&["bird"])), false).unwrap();
        let view = DatasetView::new(ds.clone()).with_classes(&map).unwrap();
        assert_eq!((view.len(), view.class_names()), (4, &strings(&["bird"])[..]));
        // Image 0 has cat and dog, 1 dog and bird, 2 bird and cat, 3 cat and dog.
        assert_eq!([0, 1, 2, 3].map(|i| view.boxes(i).len()), [0, 1, 1, 0]);
        assert_eq!([0, 1, 2, 3].map(|i| view.weights(i)), [Some(&[][..]), None, Some(&[0.25][..]), None]);
        for (i, whole) in ds.samples.iter().enumerate() {
            let s = view.get(i).unwrap();
            assert_eq!((&s.boxes[..], s.weights.as_deref()), (view.boxes(i), view.weights(i)));
            assert!(s.boxes.iter().all(|b| b.class == 0));
            assert_eq!(s.image, whole.image);
        }
        assert_eq!(view.stats().boxes, 2);
        assert!(matches!(view.get(4), Err(DataError::OutOfRange { index: 4, len: 4 })));
    }

    #[test]
    fn single_cls_puts_every_box_in_one_class() {
        let ds = base(3);
        let one = |keep: Option<&[String]>| {
            let map = ClassMap::new(&ds.classes, keep, true).unwrap();
            DatasetView::new(ds.clone()).with_classes(&map).unwrap()
        };
        let all = one(None);
        assert_eq!(all.class_names(), [SINGLE_CLASS_NAME]);
        assert!((0..3).all(|i| all.boxes(i).len() == 2 && all.boxes(i).iter().all(|b| b.class == 0)));
        assert_eq!(all.weights(0), ds.weights(0));
        let two = one(Some(&strings(&["dog", "bird"])));
        assert_eq!([0, 1, 2].map(|i| two.boxes(i).len()), [1, 2, 1]);
        assert_eq!(one(Some(&strings(&["dog"]))).class_names(), ["dog"]);
    }

    #[test]
    fn a_fraction_is_seeded_nested_and_in_order() {
        let ds = base(40);
        let part =
            |fraction, seed| widths(&DatasetView::new(ds.clone()).with_fraction(fraction, seed).unwrap());
        let quarter = part(0.25, 7);
        assert_eq!(quarter.len(), 10);
        assert!(quarter.is_sorted());
        assert_eq!(quarter, part(0.25, 7));
        assert_ne!(quarter, part(0.25, 8));
        assert_ne!(quarter, (0..10).collect::<Vec<_>>());
        let half = part(0.5, 7);
        assert!(quarter.iter().all(|i| half.contains(i)));
        assert_eq!(part(1.0, 7), (0..40).collect::<Vec<_>>());
        assert_eq!(part(1e-9, 7).len(), 1);
        for bad in [0.0, -0.5, 1.01, f64::NAN] {
            assert!(DatasetView::new(ds.clone()).with_fraction(bad, 0).is_err(), "{bad}");
        }
    }

    #[test]
    fn views_combine_in_any_order() {
        let ds = base(30);
        let map = ClassMap::new(&ds.classes, Some(&strings(&["dog", "cat"])), false).unwrap();
        let a = DatasetView::new(ds.clone()).with_classes(&map).unwrap().with_fraction(0.3, 1).unwrap();
        let b = DatasetView::new(ds).with_fraction(0.3, 1).unwrap().with_classes(&map).unwrap();
        assert_eq!((a.len(), widths(&a)), (9, widths(&b)));
        for i in 0..9 {
            assert_eq!((a.boxes(i), a.weights(i)), (b.boxes(i), b.weights(i)));
        }
        let nested = DatasetView::new(Arc::new(a)).with_fraction(0.5, 2).unwrap();
        assert!(widths(&nested).iter().all(|w| widths(&b).contains(w)));
    }

    #[test]
    fn a_view_refuses_a_box_of_an_unnamed_class() {
        let mut ds = InMemoryDataset::clone(&base(2));
        ds.samples[1].boxes[0].class = 3;
        let map = ClassMap::new(&ds.classes, None, true).unwrap();
        let e = DatasetView::new(Arc::new(ds)).with_classes(&map).err().unwrap().to_string();
        assert!(e.contains("image 1 has a box of class 3"), "{e}");
    }

    #[test]
    fn a_view_keeps_scores_that_only_get_knows_and_maps_classes_twice() {
        struct Late(Arc<InMemoryDataset>);
        impl Dataset for Late {
            fn len(&self) -> usize {
                self.0.len()
            }
            fn get(&self, index: usize) -> Result<Sample> {
                self.0.get(index)
            }
            fn boxes(&self, index: usize) -> &[BBox] {
                self.0.boxes(index)
            }
            fn class_names(&self) -> &[String] {
                self.0.class_names()
            }
            fn split(&self) -> Split {
                Split::Train
            }
        }
        let ds = base(3);
        let keep =
            |names: &[String], keep: &[&str]| ClassMap::new(names, Some(&strings(keep)), false).unwrap();
        let late = DatasetView::new(Arc::new(Late(ds.clone())));
        let two = late.with_classes(&keep(&ds.classes, &["cat", "bird"])).unwrap();
        let one = keep(two.class_names(), &["bird"]);
        // Image 2 has bird (score 0.25) and cat.
        let s = two.get(2).unwrap();
        assert_eq!(
            (s.boxes.iter().map(|b| b.class).collect::<Vec<_>>(), s.weights),
            (vec![1, 0], Some(vec![0.25, 0.75]))
        );
        assert!(two.weights(2).is_none());
        let s = two.with_classes(&one).unwrap().get(2).unwrap();
        assert_eq!((s.boxes[0].class, s.boxes.len(), s.weights), (0, 1, Some(vec![0.25])));
    }

    #[test]
    fn a_view_refuses_a_map_that_misses_classes() {
        let map = |names: &[&str]| ClassMap::new(&strings(names), None, false).unwrap();
        let view = |map| DatasetView::new(base(3)).with_classes(&map);
        let e = view(map(&["a", "b"])).err().unwrap().to_string();
        assert!(e.contains("for 2 classes, but the dataset has 3"), "{e}");
        assert_eq!(view(map(&["a", "b", "c", "d"])).unwrap().class_names().len(), 4);
    }

    /// The loader reads files itself, or from the RAM cache; both must see the labels of the view.
    #[test]
    fn the_loader_gives_the_labels_of_the_view() {
        let dir = TestDir::new("view-loader");
        write_yolo(&SyntheticConfig { images: 12, imgsz: 64, ..Default::default() }, &dir, ImageFormat::Png)
            .unwrap();
        let loaded = open(&*dir).unwrap();
        let map = ClassMap::new(&loaded.classes, Some(&strings(&["1"])), false).unwrap();
        let base: Arc<dyn Dataset> = Arc::new(loaded.train);
        let view = DatasetView::new(base).with_fraction(0.8, 3).unwrap().with_classes(&map).unwrap();
        let view: Arc<dyn Dataset> = Arc::new(view);
        assert!(view.encoded_image(0).is_some());
        let run = |cfg: LoaderConfig| {
            let cfg = LoaderConfig { batch_size: 2, imgsz: 64, workers: 2, ..cfg };
            let loader = DataLoader::new(view.clone(), cfg).unwrap();
            loader.epoch(0).map(|b| b.unwrap()).collect::<Vec<_>>()
        };
        let boxes = |batches: &[Batch]| -> Vec<usize> {
            assert!(batches.iter().flat_map(|b| &b.targets).all(|t| t[1] == 0.0));
            let of = |b: &Batch, i| b.targets.iter().filter(|t| t[0] == i as f32).count();
            batches.iter().flat_map(|b| (0..b.len()).map(move |i| of(b, i))).collect()
        };
        let want: Vec<usize> = (0..view.len()).map(|i| view.boxes(i).len()).collect();
        assert_eq!(boxes(&run(LoaderConfig::val(2, 64))), want);
        let plain = run(LoaderConfig::default());
        assert!(boxes(&plain).iter().sum::<usize>() > 0);
        assert!(plain == run(LoaderConfig { cache: CacheMode::Ram, ..Default::default() }));
    }
}
