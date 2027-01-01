//! The images of `folo predict` and their annotated copies, for models that are not detectors (`crate::task`): the
//! same sources, order, names and `--save` checks.

use std::ops::Range;
use std::path::{Path, PathBuf};

use folo_api::json;
use folo_data::Image;
use serde_json::Value;

use super::images::{DecodedChunk, collect_images, decode_chunk};
use super::input::{PredictInput, classify_input, expand_globs, image_record_path};
use super::save::{self, Destination, copy_format};
use super::sidecar::{ImageFiles, MapFiles, folders, folders_note, mixes_with, report_folders};
use super::{check_pos, check_save_dir, check_save_outside, save_error, save_frame};
use crate::bench::usage_err;
use crate::cli::PredictArgs;
use crate::output::{CliError, record_path};
use crate::output_file::ensure_parent;

pub(crate) struct Inputs {
    images: Vec<(PathBuf, PathBuf)>,
    copies: Option<Vec<Destination>>,
    /// The label files or the maps. No model has both.
    sides: Option<Vec<Destination>>,
    /// With `--save-maps`: what is written, and its folder.
    maps: Option<(&'static MapFiles, PathBuf)>,
}

/// The content of the file that goes with the annotated copy of an image.
pub(crate) enum SideFile {
    /// The text for `--save-txt`.
    Labels(String),
    /// The PNG for `--save-maps`.
    Map(&'static MapFiles, Vec<u8>),
}

/// The files written for an image.
pub(crate) struct Saved<'a> {
    copy: &'a Path,
    files: ImageFiles,
}

impl Saved<'_> {
    /// The annotated copy.
    pub(crate) fn copy(&self) -> &Path {
        self.copy
    }

    /// Adds the path of the label file or the map to the record of the image.
    pub(crate) fn record_files(&self, record: &mut Value) {
        self.files.record(record);
    }
}

impl Inputs {
    /// Finds the images of `args.sources`, and names their copies for `--save`, and their label files for `--save-txt` or
    /// their maps for `--save-maps`. `task` is the model's, and `maps` are those that it can write.
    pub(crate) fn open(
        args: &mut PredictArgs,
        task: &str,
        maps: Option<&'static MapFiles>,
    ) -> Result<Inputs, CliError> {
        check_pos("predict", "--vid-stride", args.vid_stride as u64)?;
        let limit = args.max_frames.unwrap_or(usize::MAX);
        check_pos("predict", "--max-frames", limit as u64)?;
        check_save_dir(args.save.as_deref())?;
        args.sources = expand_globs(std::mem::take(&mut args.sources))?;
        if !matches!(classify_input(args)?, PredictInput::Images) {
            return Err(usage_err(format!(
                "{task} models read images only, not videos, webcams or streams: those need a detector"
            ))
            .hint("write the frames to image files, or pass images, folders or glob patterns"));
        }
        check_save_outside(args.save.as_deref(), &args.sources)?;
        let found = collect_images(&args.sources)?;
        let (stride, dangling) = (args.vid_stride, found.may_have_dangling_links);
        let copies = args.save.as_deref().map(|dir| save::plan(dir, &found.paths, stride, limit, dangling));
        let [labels, _] = folders(args);
        let maps = maps.filter(|_| args.save_maps).zip(args.save.as_deref());
        let maps = maps.map(|(kind, dir)| (kind, dir.join(kind.folder)));
        if let Some((kind, dir)) = &maps {
            mixes_with(&found.paths, dir, "--save-maps", &format!("{}s", kind.name))?;
        }
        let labels = labels.map(|dir| save::plan_labels(&dir, &found.paths, stride, limit, dangling));
        let files = maps.as_ref().map(|(_, dir)| save::plan_maps(dir, &found.paths, stride, limit, dangling));
        let (copies, labels, files) = (copies.transpose()?, labels.transpose()?, files.transpose()?);
        if let (Some(copies), Some(files), Some((kind, _))) = (&copies, &files, &maps) {
            save::check_apart(copies, files, kind.name)?;
        }
        let images = found.paths.into_iter().step_by(stride).take(limit).collect();
        Ok(Inputs { images, copies, sides: labels.or(files), maps })
    }

    pub(crate) fn len(&self) -> usize {
        self.images.len()
    }

    /// Reads some of the images, and says how many milliseconds that took.
    pub(crate) fn decode(&self, range: Range<usize>) -> DecodedChunk {
        decode_chunk(&self.images[range])
    }

    /// Image `i` as records and messages name it.
    pub(crate) fn record_path(&self, i: usize) -> String {
        image_record_path(&self.images[i].0)
    }

    /// With `--save`: draws on image `i` and writes the copy, and `side` with `--save-txt` or `--save-maps`.
    pub(crate) fn save(
        &self,
        i: usize,
        mut image: Image,
        side: Option<SideFile>,
        draw: impl FnOnce(&mut Image),
    ) -> Result<Option<Saved<'_>>, CliError> {
        let Some(copies) = &self.copies else { return Ok(None) };
        let copy = copies[i].output()?;
        let files = match (&self.sides, side) {
            (Some(paths), Some(side)) => {
                let path = paths[i].output()?;
                ensure_parent(path).map_err(|e| save_error(path, e))?;
                match side {
                    SideFile::Labels(text) => ImageFiles::label(path, text),
                    SideFile::Map(kind, png) => ImageFiles::map(path, kind, png),
                }
            }
            _ => ImageFiles::default(),
        };
        draw(&mut image);
        save_frame(&mut image, None, &[], Some((copy, copy_format(copy))), &files, None)?;
        Ok(Some(Saved { copy, files }))
    }

    /// Adds the folder of the label files or the maps to the last record.
    pub(crate) fn report_folders(&self, args: &PredictArgs, record: &mut Value) {
        report_folders(args, record);
        if let Some((kind, dir)) = &self.maps {
            record[kind.saved_to] = record_path(dir).into();
        }
    }

    /// The end of the closing line for people that names this folder.
    pub(crate) fn folders_note(&self, args: &PredictArgs) -> String {
        let maps = self.maps.as_ref().map(|(kind, dir)| format!(", {}s in {}", kind.name, json::path(dir)));
        folders_note(args) + &maps.unwrap_or_default()
    }
}
