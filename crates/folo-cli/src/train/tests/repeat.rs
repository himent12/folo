//! The command the server shows for a run (`GET /api/runs/{id}/cli`) brings back every setting the run recorded.

use folo_api::{CliCommand, DatasetFormat};
use folo_server::cli::run_command;
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use folo_vision::train::OptimizerChoice;
use serde::de::{DeserializeOwned, Deserializer, Error, Visitor, value};
use serde_json::{Value, json};

use super::{parse_train, to_cfg_args, wr};

/// Settings that this test does not change.
const ELSEWHERE: [&str; 12] = [
    // The run's own.
    "name",
    "dataset",
    "data_format",
    "device",
    "workers",
    "trackers",
    // What the trainer notes about the run.
    "transfer",
    "weight_decay_explicit",
    "backbone_lr_explicit",
    // Other tests cover these flags.
    "distill",
    "auto_batch",
    "auto_batch_target",
];

/// The API config of a run that continued a checkpoint: nothing in it has to match what the run trained with.
fn other_api_config() -> folo_api::TrainConfig {
    serde_json::from_value(json!({
        "dataset_id": "ds_1", "arch": "folo-m", "epochs": 7, "batch": 12, "imgsz": 416, "optimizer": "adamw", "lr0": 0.3,
        "seed": 9, "amp": true, "head": "o2o", "cos_lr": true, "patience": 4, "lrf": 0.5, "warmup_epochs": 1.0,
        "augment": {
            "mosaic": 0.1, "mixup": 0.2, "hsv": [0.3, 0.4, 0.5], "fliplr": 0.6, "scale": 0.7, "translate": 0.8,
            "close_mosaic": 3
        }
    }))
    .unwrap()
}

/// The repeat command of a run that recorded `train`, and the config that it trains with.
fn repeat(
    dir: &TestDir,
    train: &TrainConfig,
    api: &folo_api::TrainConfig,
    weights: Option<&str>,
) -> (CliCommand, TrainConfig) {
    wr(dir.join("config.json"), json!({ "train": train }).to_string());
    let cmd = run_command(api, dir, "d", DatasetFormat::Auto, weights, Some(&train.arch), None).unwrap();
    let got = to_cfg_args(parse_train(&cmd.argv.iter().map(String::as_str).collect::<Vec<_>>()));
    (cmd, got)
}

/// Collects the field names of a struct, also of fields its JSON leaves out at their default.
struct Names<'a>(&'a mut Vec<&'static str>);

impl<'de> Deserializer<'de> for Names<'_> {
    type Error = value::Error;
    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
        Err(Error::custom("not a struct"))
    }
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.extend(fields);
        Err(Error::custom("names only"))
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map enum identifier ignored_any
    }
}

fn field_names<T: DeserializeOwned>(_: &T) -> Vec<&'static str> {
    let mut names = Vec::new();
    assert!(T::deserialize(Names(&mut names)).is_err() && !names.is_empty());
    names
}

/// Other values for the settings that a number or a switch cannot be derived for.
const OTHER_VALUES: &str = r#"{
    "arch": "folo-s", "imgsz": 320, "optimizer": "sgd", "head": "o2o", "auto_rule": 3,
    "lr_schedule": "wsd", "wsd_tail": "sqrt", "ema_mode": "power", "wd_eff": 0.006, "dfl_margin": 1,
    "compact_box": true, "cls_channels": 80, "backbone_layer_decay": 0.85, "aux_head_gain": 0.3,
    "v2_plus": true, "v2_iou_head": true, "v2_spd_stem": true, "v2_fullpad": true, "v2_fdr_loops": 2,
    "v2_mhc_neck": true, "v2_wide_p5": true, "v2_spatial_pe": true, "v2_area_attn": true, "v2_aifi_layers": 2,
    "v2_fdr_cls_ctx": true, "v2_fdr_edge_sample": true, "v2_vit_backbone": "dinov2_s_reg4",
    "v2_convnext_backbone": "convnext_t", "v2_sta_rich": true,
    "v2_sparse_refine_k": 300, "v2_sparse_refine_layers": 2, "v2_sparse_refine_iter": true,
    "sparse_aux_gain": 0.5, "sparse_cdn_gain": 0.75, "sparse_cdn_groups": 3, "transfer_match_classes": true,
    "transfer_bias_lr_cap": 0.05, "save_every_steps": 50, "keep_last_epochs": 5, "repeat_factor_t": 0.01,
    "grad_checkpoint": true, "lora_rank": 8, "lora_alpha": 4.0, "lora_target": "all_conv1x1",
    "lora_train_bn": true, "lora_save_adapter": false,
    "max_time_secs": 5400.0, "classes": ["car", "id:3"], "single_cls": true, "fraction": 0.5, "rect_train": true,
    "cls_weights": [0.5, 1.25], "auto_cls_weights": 0.5, "plots": true, "start_record": true,
    "augment.hsv": [0.1, 0.2, 0.3], "augment.copy_paste_min_weight": 0.7, "augment.scale_min": 0.25,
    "augment.scale_max": 1.75, "augment.decay_epochs": 20,
    "loss.cls_loss": "vfl", "loss.box_loss": "ciou", "loss.golsd_weight": 0.5, "loss.golsd_temp": 2.5,
    "loss.pseudo_weight_gamma": 0.5, "loss.pseudo_ignore_below": 0.3,
    "loss.tal.topk2": 5, "loss.tal.stal_min_px": 16.0,
    "musgd.ortho": "ns5", "musgd.geo": "legacy", "musgd.normuon_beta2": 0.95, "musgd.cautious": true
}"#;

#[test]
fn server_cli_commands_repeat_every_recorded_setting() {
    let dir = TestDir::new("cli-repeat-settings");
    let api = other_api_config();
    // A named optimizer uses the `musgd.*` keys, which `auto` replaces when training from scratch.
    let base = TrainConfig::for_arch_and_optimizer("folo-n", OptimizerChoice::Musgd);
    let base_json = serde_json::to_value(&base).unwrap();
    let others: Value = serde_json::from_str(OTHER_VALUES).unwrap();

    let mut lost = Vec::new();
    for (parent, names) in [
        ("", field_names(&base)),
        ("augment.", field_names(&base.augment)),
        ("loss.", field_names(&base.loss)),
        ("loss.tal.", field_names(&base.loss.tal)),
        ("musgd.", field_names(&base.musgd)),
    ] {
        for name in names {
            let key = format!("{parent}{name}");
            if ELSEWHERE.contains(&key.as_str())
                || ["augment", "loss", "loss.tal", "musgd"].contains(&key.as_str())
            {
                continue;
            }
            let pointer = format!("/{}", key.replace('.', "/"));
            let other = others.get(&key).cloned().unwrap_or_else(|| match base_json.pointer(&pointer) {
                Some(Value::Bool(b)) => json!(!b),
                Some(Value::Number(n)) if n.is_f64() => json!(n.as_f64().unwrap() + 0.25),
                Some(Value::Number(n)) => json!(n.as_u64().unwrap() + 1),
                v => panic!("new training setting `{key}` ({v:?}): give it a value in `OTHER_VALUES`"),
            });
            let mut recorded = base_json.clone();
            let parent = recorded.pointer_mut(pointer.rsplit_once('/').unwrap().0).unwrap();
            parent[name] = other;
            if key.starts_with("lora_") {
                recorded["lora_rank"] = json!(8);
            }
            if key == "auto_rule" {
                recorded["optimizer"] = json!("auto");
            }
            let mut want: TrainConfig = serde_json::from_value(recorded).unwrap();
            assert_ne!(want, base, "`{key}` has its default value in this test");

            // These act on the weights that a run starts from.
            let weights = ["lora_", "transfer_", "ema_run_fraction"].iter().any(|k| key.starts_with(k));
            let (_, got) = repeat(&dir, &want, &api, weights.then_some("folo-n"));
            let resolved = |c: &TrainConfig| (c.resolved_train(1000, 3), c.resolved_backbone_lr());
            let same = resolved(&got) == resolved(&want);
            (want.name, want.dataset, want.workers) = (got.name.clone(), got.dataset.clone(), got.workers);
            want.device = got.device.clone();
            // `--set weight_decay` and `--set backbone_l*` also note that the value was chosen.
            want.weight_decay_explicit = got.weight_decay_explicit;
            want.backbone_lr_explicit = got.backbone_lr_explicit;
            if got != want || !same {
                lost.push(key);
            }
        }
    }
    assert!(lost.is_empty(), "the repeat command loses {} settings: {lost:?}", lost.len());
}

/// Class names can hold anything that a dataset names a class.
#[test]
fn server_cli_commands_repeat_unusual_class_names() {
    let dir = TestDir::new("cli-repeat-classes");
    for names in [["-1", "car"], ["traffic light", "O'Brien"], ["car", "a,b"], ["12\" wheel", "id:3"]] {
        let classes = Some(names.map(String::from).to_vec());
        let want = TrainConfig { classes, ..TrainConfig::for_arch("folo-n") };
        let (cmd, got) = repeat(&dir, &want, &other_api_config(), None);
        assert_eq!(got.classes, want.classes, "{}", cmd.cli);
    }
}

/// The two recipes of docs/DATA.md. A run continued from a checkpoint can have them without a trace in its API config.
#[test]
fn server_cli_commands_repeat_the_documented_recipes() {
    let dir = TestDir::new("cli-repeat-recipes");
    let tail = "--close-mosaic 20 --translate 0 --set augment.decay_epochs=20";
    for (flags, augment) in [
        ("--batch 16 --set nbs=16", json!({})),
        (tail, json!({ "close_mosaic": 20, "translate": 0.0 })),
        (tail, json!({})),
    ] {
        let mut want = super::to_cfg(&format!("folo train --data d --model folo-n {flags}"));
        let api = serde_json::from_value(json!({ "dataset_id": "ds_1", "augment": augment })).unwrap();
        let (cmd, got) = repeat(&dir, &want, &api, None);
        want.workers = got.workers;
        assert!(got == want, "{flags}: {}", cmd.cli);
    }
}

/// `auto` rule 7 replaces untouched defaults for a ViT or ConvNeXt backbone, so a pin must not turn one into a choice.
#[test]
fn server_cli_commands_keep_what_auto_chooses_for_a_pretrained_backbone() {
    let dir = TestDir::new("cli-repeat-backbone");
    let mut vit = TrainConfig::for_arch("folo2-n");
    let mut convnext = vit.clone();
    vit.v2_vit_backbone = Some("dinov2_s_reg4".into());
    convnext.v2_convnext_backbone = Some("convnext_t".into());
    // The default decay of folo2 runs was 0.0005 once.
    for (weight_decay, chosen, effective) in
        [(0.004, false, 0.05), (0.0005, false, 0.05), (0.01, false, 0.01), (0.0005, true, 0.0005)]
    {
        for (base, lr) in [&vit, &convnext]
            .into_iter()
            .flat_map(|b| [(1.0, 1.0, false), (1.0, 1.0, true), (0.7, 1.0, false)].map(|lr| (b, lr)))
        {
            let mut want = TrainConfig { weight_decay, weight_decay_explicit: chosen, ..base.clone() };
            (want.backbone_lr_scale, want.backbone_layer_decay, want.backbone_lr_explicit) = lr;
            let (cmd, got) = repeat(&dir, &want, &other_api_config(), None);
            let resolved = want.resolved_train(1000, 3);
            assert!((resolved.weight_decay - effective).abs() < 1e-12, "{}", resolved.weight_decay);
            assert_eq!(got.resolved_train(1000, 3), resolved, "{}", cmd.cli);
            assert_eq!(got.resolved_backbone_lr(), want.resolved_backbone_lr(), "{}", cmd.cli);
        }
    }
}
