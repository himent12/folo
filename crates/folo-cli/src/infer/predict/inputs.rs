//! The images of `folo predict` and their annotated copies, for models that are not detectors (`crate::task`): the
//! same sources, order, names and `--save` checks.

use std::ops::Range;
use std::path::{Path, PathBuf};

use folo_data::Image;
use serde_json::Value;

use super::images::{DecodedChunk, collect_images, decode_chunk};
use super::input::{PredictInput, classify_input, expand_globs, image_record_path};
use super::save::{self, Destination, copy_format};
use super::sidecar::{ImageFiles, folders, folders_note, mixes_with, report_folders};
use super::{check_pos, check_save_dir, check_save_outside, save_error, save_frame};
use crate::bench::usage_err;
use crate::cli::PredictArgs;
use crate::output::CliError;
use crate::output_file::ensure_parent;

pub(crate) struct Inputs {
    images: Vec<(PathBuf, PathBuf)>,
    copies: Option<Vec<Destination>>,
    /// The label files or the maps. No model has both.
    sides: Option<Vec<Destination>>,
}

/// The content of the file that goes with the annotated copy of an image.
pub(crate) enum SideFile {
    /// The text for `--save-txt`.
    Labels(String),
    /// The PNG for `--save-maps`.
    Map(Vec<u8>),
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
    /// their maps for `--save-maps`. `task` is the model's, and `depths` says whether it predicts them.
    pub(crate) fn open(args: &mut PredictArgs, task: &str, depths: bool) -> Result<Inputs, CliError> {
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
        let plan = if depths { save::plan_depth_pictures } else { save::plan };
        let copies = args.save.as_deref().map(|dir| plan(dir, &found.paths, stride, limit, dangling));
        let [labels, _, maps] = folders(args);
        if let Some(maps) = &maps {
            mixes_with(&found.paths, maps, "--save-maps", "depth maps")?;
        }
        let labels = labels.map(|dir| save::plan_labels(&dir, &found.paths, stride, limit, dangling));
        let maps = maps.map(|dir| save::plan_maps(&dir, &found.paths, stride, limit, dangling));
        let (copies, labels, maps) = (copies.transpose()?, labels.transpose()?, maps.transpose()?);
        if let (Some(copies), Some(maps)) = (&copies, &maps) {
            save::check_apart(copies, maps)?;
        }
        let images = found.paths.into_iter().step_by(stride).take(limit).collect();
        Ok(Inputs { images, copies, sides: labels.or(maps) })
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
                    SideFile::Map(png) => ImageFiles::map(path, png),
                }
            }
            _ => ImageFiles::default(),
        };
        draw(&mut image);
        save_frame(&mut image, None, &[], Some((copy, copy_format(copy))), &files, None)?;
        Ok(Some(Saved { copy, files }))
    }

    /// Adds the folder of the label files or the maps to the last record.
    pub(crate) fn report_folders(args: &PredictArgs, record: &mut Value) {
        report_folders(args, record);
    }

    /// The end of the closing line for people that names this folder.
    pub(crate) fn folders_note(args: &PredictArgs) -> String {
        folders_note(args)
    }
}
