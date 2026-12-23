//! `folo omni diagnose`: run single-pass tiny-object evaluation metrics (`TinyEvaluator`) and
//! task-aligned assignment / geometry-ceiling / IoU-target / pre-NMS diagnostics
//! (`AssignDiagAccumulator`) on a box-annotated world dataset or static vision dataset.

use std::path::Path;
use std::sync::Arc;

use folo_api::json;
use folo_data::world::WorldDataset;
use folo_data::{Dataset, Format};
use folo_omni::{
    OmniDiagnoseConfig, OmniDiagnoseReport, OmniObjectiveConfig, diagnose_omni_vision_dataset,
    diagnose_omni_world_split,
};
use folo_vision::eval::{AssignDiagReport, TinyEvalConfig};
use folo_vision::nms::NmsConfig;

use crate::bench::rt_err;
use crate::cli::bounds::POSITIVE_FLOAT;
use crate::cli::{OmniDiagnoseArgs, SplitArg};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;
use crate::world::{
    check_bound_f64, check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32, ensure_parent_dir,
    invalid_config, open_world_dataset, resolve_world_device, world_data_error,
};

use super::{LoadedOmniModel, load_omni_model, omni_error};

pub(super) fn diagnose(args: OmniDiagnoseArgs, out: Out) -> Result<(), CliError> {
    check_non_empty_path("--model", &args.model)?;
    check_non_empty_path("--dataset", &args.dataset)?;
    if let Some(ref vae) = args.vae {
        check_non_empty_path("--vae", vae)?;
    }
    check_unit_f32("--conf", args.conf)?;
    check_unit_f32("--nms-conf", args.nms_conf)?;
    check_unit_f32("--iou", args.iou)?;
    check_pos("--max-det", args.max_det as u64)?;
    check_non_neg_f32("--center-radius", args.center_radius)?;
    check_bound_f64("--nwd-scale", f64::from(args.nwd_scale), POSITIVE_FLOAT, "> 0")?;
    if let Some(a) = args.iou_alpha {
        check_unit_f32("--iou-alpha", a)?;
    }
    check_non_neg_f32("--stal-min-px", args.stal_min_px)?;
    check_non_neg_f32("--min-box-size", args.min_box_size)?;
    check_unit_f32("--nwd-weight", args.nwd_weight)?;
    check_pos("--batch", args.batch as u64)?;
    if let Some(m) = args.max_images {
        check_pos("--max-images", m as u64)?;
    }
    if let Some(ref out_path) = args.out {
        check_non_empty_path("--out", out_path)?;
        if std::fs::symlink_metadata(out_path).is_ok() {
            return Err(rt_err("output_exists", format!("{} already exists", json::path(out_path)))
                .hint("pick a new --out JSON path, or delete the existing file first"));
        }
    }

    let device = resolve_world_device("omni diagnose", &args.device)?;
    let (loaded, _meta) = load_omni_model(&args.model, args.vae.as_deref(), device, "omni diagnose")?;

    let mut tal = OmniObjectiveConfig::default().loss_cfg.tal;
    tal.stal_min_px = args.stal_min_px;
    tal.min_box_size = args.min_box_size;
    tal.nwd_weight = args.nwd_weight;

    let diag_cfg = OmniDiagnoseConfig {
        tiny: TinyEvalConfig {
            conf_thresh: args.conf,
            center_radius_px: args.center_radius,
            nwd_scale_c: args.nwd_scale,
            ..TinyEvalConfig::default()
        },
        tal,
        nms: NmsConfig { conf: args.nms_conf, iou: args.iou, max_det: args.max_det, ..NmsConfig::val() },
        iou_alpha: args.iou_alpha,
        batch_size: args.batch,
        max_images: args.max_images,
        device,
    };

    let split_name = match args.split {
        SplitArg::Train => "train",
        SplitArg::Val => "val",
        SplitArg::Test => "test",
    };

    let is_world = is_world_dataset_path(&args.dataset);
    let report = if is_world {
        let world_ds = open_world_dataset(&args.dataset)?;
        let split_ds: &dyn WorldDataset = match args.split {
            SplitArg::Train => &world_ds.train,
            SplitArg::Val => &world_ds.val,
            SplitArg::Test => &world_ds.test,
        };
        if split_ds.is_empty() {
            return Err(rt_err(
                "invalid_dataset",
                format!("world dataset {} has an empty `{split_name}` split", json::path(&args.dataset)),
            ));
        }
        let sidecar = split_ds
            .load_boxes()
            .map_err(|e| world_data_error(e, &args.dataset))?
            .ok_or_else(|| {
                rt_err(
                    "invalid_dataset",
                    format!(
                        "world dataset {} split `{split_name}` has no `{split_name}_boxes.json` sidecar",
                        json::path(&args.dataset)
                    ),
                )
                .hint("diagnose requires ground-truth bounding boxes (`<split>_boxes.json` or a YOLO/COCO/VOC dataset)")
            })?;
        match &loaded {
            LoadedOmniModel::Pixel(model) => {
                diagnose_omni_world_split(model, None, split_ds, &sidecar, split_name, &diag_cfg)
            }
            LoadedOmniModel::Latent(model) => diagnose_omni_world_split(
                model.omni(),
                Some(model.vae()),
                split_ds,
                &sidecar,
                split_name,
                &diag_cfg,
            ),
        }
        .map_err(|e| omni_error("omni diagnose", e))?
    } else {
        let ds_str = args.dataset.to_string_lossy();
        let (loaded_ds, _name) = crate::engine::open_dataset(&ds_str, Format::Auto)?;
        let split_ds: Arc<dyn Dataset> = match args.split {
            SplitArg::Train => Arc::new(loaded_ds.train),
            SplitArg::Val => Arc::new(loaded_ds.val),
            SplitArg::Test => Arc::new(loaded_ds.test),
        };
        if split_ds.is_empty() {
            return Err(rt_err(
                "invalid_dataset",
                format!("vision dataset {} has an empty `{split_name}` split", json::path(&args.dataset)),
            ));
        }
        let model = match &loaded {
            LoadedOmniModel::Pixel(m) => m,
            LoadedOmniModel::Latent(m) => {
                if !m.omni().config().pixel_perception {
                    return Err(invalid_config(
                        "diagnosing a static vision dataset requires a pixel-perception omni model",
                    ));
                }
                m.omni()
            }
        };
        diagnose_omni_vision_dataset(model, split_ds, split_name, &diag_cfg)
            .map_err(|e| omni_error("omni diagnose", e))?
    };

    if let Some(ref out_path) = args.out {
        write_json_file(out_path, &report)?;
    }

    out.record(&report);
    print_report(out, &report, args.out.as_deref());
    Ok(())
}

fn is_world_dataset_path(path: &Path) -> bool {
    if path.is_file() {
        return path.file_name().and_then(|n| n.to_str()) == Some("world.yaml");
    }
    path.join("world.yaml").is_file()
}

fn write_json_file(path: &Path, report: &OmniDiagnoseReport) -> Result<(), CliError> {
    ensure_parent_dir(path)?;
    let mut bytes = serde_json::to_vec_pretty(report)
        .map_err(|e| rt_err("internal", format!("failed to serialize diagnose report: {e}")))?;
    bytes.push(b'\n');
    let mut output = OutputFile::new_explicit("omni diagnose", path.to_path_buf())?;
    output.write_bytes(&bytes)?;
    output.publish()?;
    Ok(())
}

fn print_report(out: Out, r: &OmniDiagnoseReport, saved: Option<&Path>) {
    out.human(format!(
        "omni diagnose ({}, split={}, {} images, {}x{}, strides={:?}, dfl_margin={}, head={}, iou_alpha={:.2}, {:.2} ms/img)",
        r.source,
        r.split,
        r.num_images,
        r.image_size[0],
        r.image_size[1],
        r.strides,
        r.dfl_margin,
        r.active_head,
        r.iou_alpha,
        r.latency_ms_per_image,
    ));
    out.human(format!(
        "tiny eval  mAP50={:.4}  NWD-mAP50={:.4}  NWD-mAP50:95={:.4}  ctr_hits={}/{} ({:.1}%)  ctr_FP={}  mean_err={:.2}px  (conf={:.2}, r={:.1}px)",
        r.tiny.map50,
        r.tiny.nwd_map50,
        r.tiny.nwd_map50_95,
        r.tiny.center_hits,
        r.tiny.num_truths,
        r.tiny.center_recall * 100.0,
        r.tiny.center_fp,
        r.tiny.mean_center_error_px,
        r.tiny.config.conf_thresh,
        r.tiny.config.center_radius_px,
    ));
    for c in &r.tiny.per_class {
        let cname = r.class_names.get(c.class as usize).map(String::as_str).unwrap_or("?");
        out.human(format!(
            "  class {:>2} ({:<10})  gt={:<5} AP50={:.4}  NWD50={:.4}  ctr={}/{} ({:.1}%) FP={:<4} any_ctr={}/{}  peak={:.3}  gt_near_p50/p90/max={:.3}/{:.3}/{:.3}",
            c.class,
            cname,
            c.truths,
            c.ap50,
            c.nwd_ap50,
            c.center_hits,
            c.truths,
            c.center_recall * 100.0,
            c.center_fp,
            c.any_conf_center_hits,
            c.truths,
            c.peak_pred_score,
            c.gt_near_peak_score.p50,
            c.gt_near_peak_score.p90,
            c.gt_near_peak_score.max,
        ));
    }
    print_assign_summary(out, "o2m", &r.class_names, &r.o2m_assign);
    if let Some(ref o2o) = r.o2o_assign {
        print_assign_summary(out, "o2o", &r.class_names, o2o);
    }
    if let Some(p) = saved {
        out.human(format!("wrote {}", json::path(p)));
    }
}

fn print_assign_summary(out: Out, tag: &str, class_names: &[String], diag: &AssignDiagReport) {
    let o = &diag.overall;
    out.human(format!(
        "{tag} assign  gts={}  pos={} (mean {:.2}/gt)  starved={}  stolen={}  stal_rescued={}  no_in_anc={}  ceil_iou_mean={:.3}  tss={:.1}",
        o.gt_count,
        o.total_positives,
        o.positives_per_gt.mean,
        o.gt_starved,
        o.gt_conflict_stolen,
        o.gt_stal_rescued,
        o.gt_without_inside_anchor,
        o.dfl_ceiling_iou.mean,
        o.target_score_sum,
    ));
    for cd in &diag.per_class {
        let a = &cd.assign;
        let pre = &cd.pre_nms;
        let cname = class_names.get(cd.class as usize).map(String::as_str).unwrap_or("?");
        out.human(format!(
            "  [{tag}] {:<10} gt={:<4} pos/gt={:.2} starved={} stolen={} no_in_anc={} ceil={:.3} pos_iou={:.3} tal_u={:.3} t_soft={:.3} p_cls={:.3} p_iou={:.3} local>=conf cls/fused={}/{} pre_max_cls/fused={:.3}/{:.3}",
            cname,
            a.gt_count,
            a.positives_per_gt.mean,
            a.gt_starved,
            a.gt_conflict_stolen,
            a.gt_without_inside_anchor,
            a.dfl_ceiling_iou.mean,
            a.pos_plain_iou.mean,
            a.pos_tal_u.mean,
            a.pos_soft_target.mean,
            a.pos_p_cls.mean,
            a.pos_p_iou.mean,
            a.gt_local_cls_above_conf,
            a.gt_local_fused_above_conf,
            pre.global_max_p_cls,
            pre.global_max_fused,
        ));
    }
}
