//! `folo predict` of a file of any [`Task`]. Every task goes through the same images with the same records, and adds what
//! it found in an image or the map of it.

use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_data::Image;
use folo_vision::{InputSize, NmsConfig, Precision};
use serde_json::{Value, json};

use super::infer::load;
use super::{FindTask, LISTED, MapTask, RANKED, Task, TaskFile, check_flags, given};
use crate::bench::rt_err;
use crate::cli::{PredictArgs, bounds};
use crate::engine::engine_error;
use crate::infer::{
    Inputs, MapFiles, Saved, SideFile, check_infer_args, class_name, cut_off_warning, image_line,
    problem_files, resolve_classes,
};
use crate::output::{CliError, Out, record_path};

/// The flags of every task.
const FLAGS: [&str; 12] = [
    "model",
    "sources",
    "batch",
    "imgsz",
    // What every task does without `--rect`.
    "square",
    "device",
    "half",
    "precision",
    "tensor_cores",
    "save",
    "vid_stride",
    "max_frames",
];
/// The flag of a task that sees the whole image, with padding around it.
const RECT_FLAG: &str = "rect";
/// The flags of a task that finds objects.
const OBJECT_FLAGS: [&str; 6] = [RECT_FLAG, "conf", "iou", "agnostic_nms", "classes", "multi_label"];
/// The flags of a task with label files.
const LABEL_FLAGS: [&str; 2] = ["save_txt", "save_conf"];

/// Milliseconds to read an image, and to predict it.
type Timing = [f64; 2];

/// An image that was read, as its record describes it.
struct Shot {
    /// Its place in the inputs.
    i: usize,
    size: (u32, u32),
    /// The file ends too early, so the lower part may be missing.
    cut_off: bool,
    time: Timing,
}

/// What became of the images of a run.
#[derive(Default)]
struct Tally {
    /// Of every image that was read.
    times: Vec<Timing>,
    unreadable: usize,
    cut_off: usize,
}

pub(super) fn objects<T: FindTask>(file: &TaskFile, args: PredictArgs, out: Out) -> Result<(), CliError> {
    let object_flags = if T::RANKS { &[][..] } else { &OBJECT_FLAGS };
    let label_flags = if T::LABELS.is_some() { &LABEL_FLAGS[..] } else { &[] };
    let used = [&FLAGS, &["max_det"][..], object_flags, label_flags, T::FLAGS].concat();
    check_flags("predict", T::NAME, &args.explicit, &used)?;
    let iou = args.iou.unwrap_or(T::IOU);
    let max_det = if T::RANKS && !given(&args.explicit, "max_det") { RANKED } else { args.max_det };
    check_infer_args("predict", args.conf, iou, max_det, args.imgsz, bounds::INFER_IMGSZ, Some(args.batch))?;
    let classes = file.classes();
    let nms = NmsConfig {
        conf: args.conf,
        iou,
        max_det: max_det as usize,
        classes: resolve_classes(&args.classes, &classes)?,
        agnostic: args.agnostic_nms,
        multi_label: args.multi_label,
        ..Default::default()
    };
    let run = Run::<T>::open(file, args, None, out)?;

    let mut total = 0;
    let tally = run.images(
        |run, images| T::predict(&run.model, images, run.size, &nms),
        |run, shot, image, found: Vec<T::Found>| {
            let labels = T::LABELS.filter(|_| run.args.save_txt);
            let labels = labels.map(|labels| SideFile::Labels(labels(&found, shot.size, run.args.save_conf)));
            let saved =
                run.inputs.save(shot.i, image, labels, |canvas| T::draw(&run.model, canvas, &found))?;
            total += found.len();
            if out.json {
                let mut record = run.record(shot, saved.as_ref());
                record[T::FOUND] = found.iter().map(|f| object::<T>(f, &classes)).collect();
                out.record(&record);
            }
            let listed = found.iter().take(LISTED).map(|f| {
                let (class, score) = T::label(f);
                format!("{} {score:.2}", class_name(&classes, class))
            });
            let (name, listed) = (run.inputs.record_path(shot.i), listed.collect::<Vec<_>>());
            let ms = shot.time.iter().sum();
            out.human(if T::RANKS {
                format!("{name}: {} {ms:.1} ms", listed.join(", "))
            } else {
                image_line(&name, found.len(), &listed, ms)
            });
            Ok(())
        },
    )?;
    // A ranking is as long for every image.
    run.finish(&tally, (!T::RANKS).then_some((T::FOUND, total)), |record| {
        if !T::RANKS {
            record[RECT_FLAG] = json!(run.size.rect);
        }
    })
}

pub(super) fn maps<T: MapTask>(file: &TaskFile, args: PredictArgs, out: Out) -> Result<(), CliError> {
    check_flags("predict", T::NAME, &args.explicit, &[&FLAGS, &[RECT_FLAG][..], T::FLAGS].concat())?;
    let nms = NmsConfig::default();
    let batch = Some(args.batch);
    check_infer_args("predict", nms.conf, nms.iou, args.max_det, args.imgsz, bounds::INFER_IMGSZ, batch)?;
    let run = Run::<T>::open(file, args, Some(T::FILES), out)?;
    if run.args.save_maps {
        T::check_files(&run.model, &run.args)?;
    }

    let tally = run.images(
        |run, images| T::predict(&run.model, images, run.size),
        |run, shot, image, map: T::Map| {
            T::check_map(&run.model, &map)?;
            let encoded = run.args.save_maps.then(|| T::encode(&map, &run.args)).transpose()?;
            let encoded = encoded.map(|png| SideFile::Map(T::FILES, png));
            let saved =
                run.inputs.save(shot.i, image, encoded, |canvas| T::draw(&run.model, canvas, &map))?;
            let (summary, line) = T::summary(&run.model, &map);
            let mut record = run.record(shot, saved.as_ref());
            record[T::NAME] = summary;
            out.record(&record);
            let (name, ms) = (run.inputs.record_path(shot.i), shot.time.iter().sum::<f64>());
            out.human(format!("{name}: {} {line} {ms:.1} ms", T::NAME));
            Ok(())
        },
    )?;
    let maps = run.args.save_maps;
    run.finish(&tally, None, |record| {
        record[RECT_FLAG] = json!(run.size.rect);
        if maps {
            T::report_files(&run.args, record);
        }
    })
}

/// A model and the images to run it on.
struct Run<T: Task> {
    args: PredictArgs,
    inputs: Inputs,
    model: T::Model,
    device: Device,
    precision: Precision,
    size: InputSize,
    out: Out,
    started: Instant,
}

impl<T: Task> Run<T> {
    /// `maps` are those that the task can write.
    fn open(
        file: &TaskFile,
        mut args: PredictArgs,
        maps: Option<&'static MapFiles>,
        out: Out,
    ) -> Result<Self, CliError> {
        let inputs = Inputs::open(&mut args, T::NAME, maps)?;
        let (model, device, precision) = load::<T>("predict", file, &args.runtime)?;
        let size = InputSize { imgsz: args.imgsz.unwrap_or(file.imgsz()), rect: args.rect };
        Ok(Run { args, inputs, model, device, precision, size, out, started: Instant::now() })
    }

    /// Predicts the images batch by batch, and gives each that could be read to `done` with its result.
    fn images<R>(
        &self,
        predict: impl Fn(&Self, &[Image]) -> folo_vision::Result<Vec<R>>,
        mut done: impl FnMut(&Self, &Shot, Image, R) -> Result<(), CliError>,
    ) -> Result<Tally, CliError> {
        let (inputs, batch) = (&self.inputs, self.args.batch as usize);
        let mut tally = Tally::default();
        for first in (0..inputs.len()).step_by(batch) {
            let (decoded, decode_ms) = inputs.decode(first..(first + batch).min(inputs.len()));
            let mut images = Vec::with_capacity(decoded.len());
            // Unreadable images are reported in their place, and are not in the batch.
            let mut keep = |(image, cut_off)| {
                images.push(image);
                cut_off
            };
            let slots: Vec<_> = decoded.into_iter().map(|r| r.map(&mut keep)).collect();
            let t = Instant::now();
            let found = predict(self, &images).map_err(|e| engine_error("predict", e))?;
            let time = [decode_ms, t.elapsed().as_secs_f64() * 1e3].map(|ms| ms / images.len().max(1) as f64);
            let mut results = images.into_iter().zip(found);
            for (i, slot) in (first..).zip(slots) {
                let file = inputs.record_path(i);
                let cut_off: bool = match slot {
                    Ok(cut_off) => cut_off,
                    Err(e) => {
                        tally.unreadable += 1;
                        let error = json!({ "code": e.code, "message": e.message });
                        let record =
                            json!({ "event": "error", "file": inputs.record_path(i), "error": error });
                        self.out.record(&record);
                        self.out.human(format!("{file}: {}", e.message));
                        continue;
                    }
                };
                let (image, result) = results.next().expect("every read image has its result");
                tally.times.push(time);
                let shot = Shot { i, size: (image.width, image.height), cut_off, time };
                done(self, &shot, image, result)?;
                if cut_off {
                    tally.cut_off += 1;
                    self.out.human(cut_off_warning(&file));
                }
            }
        }
        Ok(tally)
    }

    /// The record of an image, without what the model says about it.
    fn record(&self, shot: &Shot, saved: Option<&Saved<'_>>) -> Value {
        let (w, h) = shot.size;
        let mut record = json!({
            "event": "prediction", "task": T::NAME, "file": self.inputs.record_path(shot.i),
            "image": { "width": w, "height": h }, "timing": timing(shot.time), "device": self.device.to_string(),
            "dtype": self.precision.as_str(), "saved": saved.map(|saved| record_path(saved.copy())),
        });
        if shot.cut_off {
            record["truncated"] = json!(true);
        }
        saved.iter().for_each(|saved| saved.record_files(&mut record));
        record
    }

    /// Ends the run with the last record, to which `report` adds, and the closing line. `total` names and counts what was
    /// found.
    fn finish(
        &self,
        tally: &Tally,
        total: Option<(&str, usize)>,
        report: impl FnOnce(&mut Value),
    ) -> Result<(), CliError> {
        let Tally { times, unreadable, cut_off } = tally;
        // The first image includes the warm-up.
        let counted = if times.len() > 1 { &times[1..] } else { &times[..] };
        let mean = [0, 1].map(|k| counted.iter().map(|t| t[k]).sum::<f64>() / counted.len().max(1) as f64);
        let (args, done) = (&self.args, times.len());
        let mut record = json!({
            "event": "done", "task": T::NAME, "images": done, "failed": unreadable, "imgsz": self.size.imgsz,
            "mean_timing": timing(mean), "seconds": self.started.elapsed().as_secs_f64(),
            "saved_to": args.save.as_ref().map(record_path),
        });
        if let Some((name, count)) = total {
            record[name] = json!(count);
        }
        if *cut_off > 0 {
            record["truncated"] = json!(cut_off);
        }
        self.inputs.report_folders(args, &mut record);
        report(&mut record);
        self.out.record(&record);
        let total = total.map_or(String::new(), |(name, count)| format!(", {count} {name}"));
        let copies = args.save.as_ref().map_or(String::new(), |d| {
            format!("; annotated images in {}{}", json::path(d), self.inputs.folders_note(args))
        });
        let warm = if done > 1 { ", the first image, with warm-up, left out" } else { "" };
        self.out.human(format!(
            "{done} images{total}{}; mean {:.1} ms (decode {:.1}, predict {:.1}{warm}){copies}",
            problem_files(*unreadable, *cut_off),
            mean[0] + mean[1],
            mean[0],
            mean[1],
        ));
        if done == 0 {
            return Err(rt_err("image_decode_failed", "no image could be decoded"));
        }
        Ok(())
    }
}

fn timing([decode, predict]: Timing) -> Value {
    let [decode_ms, predict_ms, total_ms] = [decode, predict, decode + predict].map(json::round_ms);
    json!({ "decode_ms": decode_ms, "predict_ms": predict_ms, "total_ms": total_ms })
}

fn object<T: FindTask>(found: &T::Found, classes: &[String]) -> Value {
    let (class, score) = T::label(found);
    let mut object = T::place(found);
    object["class"] = json!(class);
    object["name"] = json!(class_name(classes, class));
    object["score"] = json!(score);
    object
}
