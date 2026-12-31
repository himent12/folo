//! The command the server shows for a run (`GET /api/runs/{id}/cli`) brings back every setting the run recorded.

use folo_api::{DatasetFormat, Optimizer};
use folo_server::cli::{train_command, with_recorded_v2_recipe};
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use folo_vision::train::OptimizerChoice;
use serde::de::{DeserializeOwned, Deserializer, Error, Visitor, value};
use serde_json::{Value, json};

use super::{parse_train, to_cfg_args, wr};

/// Settings that this test does not change: flags repeat them, or other `with_*` functions with their own tests. The
/// last line belongs to the machine and is not repeated, or notes how another setting was chosen.
const ELSEWHERE: [&str; 24] = [
    "name",
    "dataset",
    "data_format",
    "arch",
    "epochs",
    "batch",
    "imgsz",
    "device",
    "optimizer",
    "lr0",
    "amp",
    "head",
    "seed", //
    "auto_rule",
    "transfer",
    "warmup_floor",
    "ema_run_fraction",
    "distill",
    "auto_batch",
    "auto_batch_target", //
    "workers",
    "trackers",
    "weight_decay_explicit",
    "backbone_lr_explicit",
];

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
    "lr_schedule": "wsd", "wsd_tail": "sqrt", "ema_mode": "power", "wd_eff": 0.006, "dfl_margin": 1,
    "compact_box": true, "cls_channels": 80, "backbone_layer_decay": 0.85, "aux_head_gain": 0.3,
    "v2_plus": true, "v2_iou_head": true, "v2_spd_stem": true, "v2_fullpad": true, "v2_fdr_loops": 2,
    "v2_mhc_neck": true, "v2_wide_p5": true, "v2_spatial_pe": true, "v2_area_attn": true, "v2_aifi_layers": 2,
    "v2_fdr_cls_ctx": true, "v2_fdr_edge_sample": true, "v2_vit_backbone": "dinov2_s_reg4",
    "v2_sparse_refine_k": 300, "v2_sparse_refine_layers": 2, "v2_sparse_refine_iter": true,
    "sparse_aux_gain": 0.5, "sparse_cdn_gain": 0.75, "sparse_cdn_groups": 3, "transfer_match_classes": true,
    "transfer_bias_lr_cap": 0.05, "save_every_steps": 50, "keep_last_epochs": 5, "repeat_factor_t": 0.01,
    "grad_checkpoint": true, "lora_rank": 8, "lora_alpha": 4.0, "lora_target": "all_conv1x1",
    "lora_train_bn": true, "lora_save_adapter": false,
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
    let api: folo_api::TrainConfig =
        serde_json::from_value(json!({ "dataset_id": "ds_1", "optimizer": Optimizer::Musgd })).unwrap();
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
            let mut want: TrainConfig = serde_json::from_value(recorded).unwrap();
            assert_ne!(want, base, "`{key}` has its default value in this test");
            wr(dir.join("config.json"), json!({ "train": want }).to_string());

            let cmd = train_command(&api, "d", DatasetFormat::Auto, None);
            let cmd = with_recorded_v2_recipe(cmd, &api, None, &dir);
            let got = to_cfg_args(parse_train(&cmd.argv.iter().map(String::as_str).collect::<Vec<_>>()));
            (want.name, want.dataset, want.workers) = (got.name.clone(), got.dataset.clone(), got.workers);
            // `--set weight_decay` and `--set backbone_l*` also note that the value was chosen.
            want.weight_decay_explicit = got.weight_decay_explicit;
            want.backbone_lr_explicit = got.backbone_lr_explicit;
            if got != want {
                lost.push(key);
            }
        }
    }
    assert!(lost.is_empty(), "the repeat command loses {} settings: {lost:?}", lost.len());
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
        wr(dir.join("config.json"), json!({ "train": want }).to_string());
        let api = serde_json::from_value(json!({ "dataset_id": "ds_1", "augment": augment })).unwrap();
        let cmd = train_command(&api, "d", DatasetFormat::Auto, None);
        let cmd = with_recorded_v2_recipe(cmd, &api, None, &dir);
        let got = to_cfg_args(parse_train(&cmd.argv.iter().map(String::as_str).collect::<Vec<_>>()));
        want.workers = got.workers;
        assert!(got == want, "{flags}: {}", cmd.cli);
    }
}
