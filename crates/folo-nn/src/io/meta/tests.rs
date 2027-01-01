use super::*;

#[test]
fn config_v1_v2_and_metadata_rules() {
    let rt = |cfg: &ModelConfig| {
        let s = serde_json::to_string(cfg).unwrap();
        assert_eq!(serde_json::from_str::<ModelConfig>(&s).unwrap(), *cfg);
        s
    };
    let c = ModelConfig::new("n", 80).unwrap();
    let s = rt(&c);
    for k in [
        "iou_head",
        "spd_stem",
        "fullpad",
        "wide_p5",
        "spatial_pe",
        "area_attn",
        "aifi_layers",
        "fdr_cls_ctx",
        "fdr_edge_sample",
        "vit_backbone",
        "convnext_backbone",
        "sta_rich",
        "sparse_refine_k",
        "sparse_refine_layers",
        "sparse_refine_iter",
    ] {
        assert!(!s.contains(k), "v1 json must omit `{k}`");
    }
    let mut bad = ModelConfig { head: "dual".into(), ..c.clone() };
    assert!(bad.validate().unwrap_err().to_string().contains("unknown head `dual`"));
    bad.head = "o2o".into();
    assert!(bad.validate().is_ok() && bad.has_o2o() && !c.has_o2o());
    for bad_v1 in [
        ModelConfig { width: 0.5, ..c.clone() },
        ModelConfig { iou_head: Some(true), ..c.clone() },
        ModelConfig { fdr_loops: Some(1), ..c.clone() },
        ModelConfig { mhc_neck: Some(true), ..c.clone() },
        ModelConfig { wide_p5: Some(true), ..c.clone() },
        ModelConfig { spatial_pe: Some(true), ..c.clone() },
        ModelConfig { area_attn: Some(true), ..c.clone() },
        ModelConfig { aifi_layers: Some(1), ..c.clone() },
        ModelConfig { fdr_cls_ctx: Some(true), ..c.clone() },
        ModelConfig { fdr_edge_sample: Some(true), ..c.clone() },
        ModelConfig { vit_backbone: Some("dinov2_s".into()), ..c.clone() },
        ModelConfig { convnext_backbone: Some("convnext_t".into()), ..c.clone() },
        ModelConfig { sta_rich: Some(true), ..c.clone() },
        ModelConfig { sparse_refine_k: Some(300), ..c.clone() },
        ModelConfig { sparse_refine_layers: Some(2), ..c.clone() },
        ModelConfig { sparse_refine_iter: Some(true), ..c.clone() },
    ] {
        assert!(bad_v1.validate().is_err());
    }
    assert!(serde_json::from_str::<ModelConfig>(&s.replace("\"family\"", "\"x\":1,\"family\"")).is_err());
    assert!(Metadata::new(FileKind::Weights, c, vec!["a".into()], 640).is_err());

    let m = Metadata::new(
        FileKind::Weights,
        ModelConfig::new("s", 2).unwrap(),
        vec!["a".into(), "b".into()],
        320,
    )
    .unwrap();
    let mut map = m.to_map();
    map.insert("folo.future".into(), "x".into());
    let back = Metadata::from_map(&map).unwrap();
    assert_eq!((back.extra.get("folo.future").map(String::as_str), back.to_map()), (Some("x"), map.clone()));
    map.insert("folo.format".into(), "2".into());
    assert!(Metadata::from_map(&map).unwrap_err().to_string().contains("not supported"));
    assert!(Metadata::from_map(&BTreeMap::new()).unwrap_err().to_string().contains("import"));

    for scale in ["n", "s", "m", "l", "x"] {
        let mut v2 = ModelConfig::new_v2(scale, 10).unwrap();
        assert!(v2.is_v2() && v2.family == "folo2" && v2.spec == FOLO2_SPEC);
        v2.head = "o2o".into();
        (v2.iou_head, v2.plus, v2.spd_stem, v2.fullpad, v2.mal_bias_prior) =
            (Some(true), Some(false), Some(true), Some(true), Some(true));
        v2.validate().unwrap();
        rt(&v2);
        let meta =
            Metadata::new(FileKind::Weights, v2, (0..10).map(|i| format!("c{i}")).collect(), 640).unwrap();
        assert_eq!(meta.arch, format!("folo2-{scale}"));
        assert_eq!(Metadata::from_map(&meta.to_map()).unwrap(), meta);
        assert_eq!(ModelConfig::new_v2_spec(scale, 10, FOLO2_SPEC_LEGACY).unwrap().spec, FOLO2_SPEC_LEGACY);
    }
    for spec in [1, 4, FOLO2_SPEC_LEGACY] {
        assert!(ModelConfig { spec, ..ModelConfig::new_v2("n", 4).unwrap() }.validate().is_err());
    }
    let v2_default_json = serde_json::to_string(&ModelConfig::new_v2("n", 80).unwrap()).unwrap();
    for k in [
        "wide_p5",
        "spatial_pe",
        "area_attn",
        "aifi_layers",
        "fdr_cls_ctx",
        "fdr_edge_sample",
        "vit_backbone",
        "convnext_backbone",
        "sta_rich",
        "sparse_refine_k",
        "sparse_refine_layers",
        "sparse_refine_iter",
    ] {
        assert!(!v2_default_json.contains(k), "default v2 json must omit `{k}`");
    }
    for vit in VALID_VIT_BACKBONES {
        let v2_vit = ModelConfig { vit_backbone: Some(vit.into()), ..ModelConfig::new_v2("l", 80).unwrap() };
        v2_vit.validate().unwrap();
        assert!(rt(&v2_vit).contains(vit));
    }
    for cnx in VALID_CONVNEXT_BACKBONES {
        let v2_cnx =
            ModelConfig { convnext_backbone: Some(cnx.into()), ..ModelConfig::new_v2("l", 80).unwrap() };
        v2_cnx.validate().unwrap();
        assert!(rt(&v2_cnx).contains(cnx));
    }
    let rich = ModelConfig {
        vit_backbone: Some("vit_t".into()),
        sta_rich: Some(true),
        ..ModelConfig::new_v2("s", 80).unwrap()
    };
    rich.validate().unwrap();
    assert!(rt(&rich).contains("\"sta_rich\":true"));
    let cnx = |s: &str| Some(s.to_string());
    for (bad_cnx, why) in [
        (
            ModelConfig { convnext_backbone: cnx("convnext_xl"), ..ModelConfig::new_v2("l", 4).unwrap() },
            "unknown convnext_backbone",
        ),
        (
            ModelConfig {
                convnext_backbone: cnx("convnext_t"),
                vit_backbone: cnx("vit_t"),
                ..ModelConfig::new_v2("l", 4).unwrap()
            },
            "cannot be combined",
        ),
        (
            ModelConfig {
                convnext_backbone: cnx("convnext_t"),
                ..ModelConfig::new_v2_spec("l", 4, FOLO2_SPEC_LEGACY).unwrap()
            },
            "requires spec",
        ),
        (
            ModelConfig {
                convnext_backbone: cnx("convnext_t"),
                area_attn: Some(true),
                ..ModelConfig::new_v2("l", 4).unwrap()
            },
            "CNN backbone extensions",
        ),
        (
            ModelConfig { sta_rich: Some(true), ..ModelConfig::new_v2("l", 4).unwrap() },
            "sta_rich requires vit_backbone",
        ),
    ] {
        let err = bad_cnx.validate().unwrap_err().to_string();
        assert!(err.contains(why), "{err}");
    }
    for bad_vit in [
        ModelConfig { vit_backbone: Some("vit_huge".into()), ..ModelConfig::new_v2("l", 4).unwrap() },
        ModelConfig {
            vit_backbone: Some("dinov2_s".into()),
            ..ModelConfig::new_v2_spec("l", 4, FOLO2_SPEC_LEGACY).unwrap()
        },
        ModelConfig {
            vit_backbone: Some("dinov2_s".into()),
            aifi_layers: Some(1),
            ..ModelConfig::new_v2("l", 4).unwrap()
        },
    ] {
        assert!(bad_vit.validate().is_err());
    }
    for (scale, wide_max) in [("n", 1024), ("s", 1024), ("m", 896), ("l", 512), ("x", 768)] {
        let v2w = ModelConfig {
            wide_p5: Some(true),
            max_channels: wide_max,
            spatial_pe: Some(true),
            area_attn: Some(true),
            aifi_layers: Some(2),
            fdr_loops: Some(1),
            fdr_cls_ctx: Some(true),
            fdr_edge_sample: Some(true),
            sparse_refine_k: Some(300),
            sparse_refine_layers: Some(2),
            sparse_refine_iter: Some(true),
            ..ModelConfig::new_v2(scale, 80).unwrap()
        };
        v2w.validate().unwrap();
        rt(&v2w);
    }
    assert!(
        ModelConfig { fdr_edge_sample: Some(true), ..ModelConfig::new_v2("n", 4).unwrap() }
            .validate()
            .is_err()
    );
    assert!(
        ModelConfig {
            fdr_loops: Some(0),
            fdr_edge_sample: Some(true),
            ..ModelConfig::new_v2("n", 4).unwrap()
        }
        .validate()
        .is_err()
    );
    assert!(
        ModelConfig { fdr_edge_sample: Some(false), ..ModelConfig::new_v2("n", 4).unwrap() }
            .validate()
            .is_ok()
    );
    assert!(ModelConfig { aifi_layers: Some(5), ..ModelConfig::new_v2("n", 4).unwrap() }.validate().is_err());
    for bad_sr in [
        ModelConfig { sparse_refine_k: Some(15), ..ModelConfig::new_v2("n", 4).unwrap() },
        ModelConfig { sparse_refine_k: Some(513), ..ModelConfig::new_v2("n", 4).unwrap() },
        ModelConfig {
            sparse_refine_k: Some(32),
            sparse_refine_layers: Some(5),
            ..ModelConfig::new_v2("n", 4).unwrap()
        },
        ModelConfig { sparse_refine_layers: Some(1), ..ModelConfig::new_v2("n", 4).unwrap() },
        ModelConfig {
            sparse_refine_k: Some(0),
            sparse_refine_layers: Some(2),
            ..ModelConfig::new_v2("n", 4).unwrap()
        },
        ModelConfig { sparse_refine_iter: Some(true), ..ModelConfig::new_v2("n", 4).unwrap() },
        ModelConfig {
            sparse_refine_k: Some(32),
            sparse_refine_iter: Some(true),
            ..ModelConfig::new_v2("n", 4).unwrap()
        },
        ModelConfig {
            sparse_refine_k: Some(32),
            sparse_refine_layers: Some(1),
            sparse_refine_iter: Some(true),
            ..ModelConfig::new_v2("n", 4).unwrap()
        },
    ] {
        assert!(bad_sr.validate().is_err());
    }
    assert!(
        ModelConfig { sparse_refine_iter: Some(false), ..ModelConfig::new_v2("n", 4).unwrap() }
            .validate()
            .is_ok()
    );
    assert!(
        ModelConfig { wide_p5: Some(true), ..ModelConfig::new_v2_spec("n", 4, FOLO2_SPEC_LEGACY).unwrap() }
            .validate()
            .is_err()
    );

    let mut ckpt = Metadata::new(
        FileKind::Checkpoint,
        ModelConfig::new("n", 2).unwrap(),
        vec!["a".into(), "b".into()],
        64,
    )
    .unwrap();
    (ckpt.created, ckpt.version) = (Some("2026-11-21T00:00:00Z".into()), Some("0.0.1".into()));
    ckpt.extra.extend(CHECKPOINT_KEYS.into_iter().map(|k| (k.into(), "1".into())));
    ckpt.extra.extend([("folo.nonfinite_streak".into(), "2".into()), ("folo.custom".into(), "keep".into())]);
    let w = ckpt.for_weights();
    assert_eq!(
        (w.kind, w.version.as_deref(), w.created.as_deref()),
        (FileKind::Weights, Some(env!("CARGO_PKG_VERSION")), Some("2026-11-21T00:00:00Z"))
    );
    assert_eq!(
        (
            w.extra.get("folo.nonfinite_streak").map(String::as_str),
            w.extra.get("folo.custom").map(String::as_str)
        ),
        (Some("2"), Some("keep"))
    );
    assert!(CHECKPOINT_KEYS.iter().all(|k| !w.extra.contains_key(*k)));

    let mut custom = super::super::CustomMetadata::new(
        super::super::TaskKind::World,
        FileKind::Checkpoint,
        "folo-world-n",
        serde_json::json!({ "family": "folo-world", "spec": 1 }),
    )
    .unwrap();
    custom.extra.extend(CHECKPOINT_KEYS.into_iter().map(|k| (k.into(), "1".into())));
    custom.extra.insert("folo.custom".into(), "keep".into());
    let cw = custom.for_weights();
    assert_eq!(cw.extra.get("folo.custom").map(String::as_str), Some("keep"));
    assert!(CHECKPOINT_KEYS.iter().all(|k| !cw.extra.contains_key(*k)));
}

#[test]
fn an_unknown_setting_names_it_and_compares_the_versions() {
    use super::super::{CustomMetadata, TaskKind, UNKNOWN_SETTING, unknown_setting};

    // Reads `config` with one more setting from a file that `version` wrote, as a detector and inside a task's config.
    let own = env!("CARGO_PKG_VERSION");
    let meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["a".into()], 64).unwrap();
    let mut config = serde_json::to_value(&meta.config).unwrap();
    config["light_cls"] = 80.into();
    let read = |version: Option<&str>| {
        let mut map = meta.to_map();
        map.insert("folo.config".into(), config.to_string());
        map.remove("folo.version");
        if let Some(v) = version {
            map.insert("folo.version".into(), v.into());
        }
        let detector = Metadata::from_map(&map).unwrap_err().to_string();

        #[derive(Debug, serde::Deserialize)]
        struct Task {
            #[serde(rename = "detector")]
            _detector: ModelConfig,
        }
        let task = serde_json::json!({ "family": "folo-pose", "spec": 1, "detector": config });
        let mut task =
            CustomMetadata::new(TaskKind::parse("pose").unwrap(), FileKind::Weights, "x", task).unwrap();
        task.version = version.map(Into::into);
        assert_eq!(task.parse_config::<Task>().unwrap_err().to_string(), detector);
        detector
    };
    let newer = read(Some("999.0.0"));
    assert!(
        newer.contains(&format!("{UNKNOWN_SETTING} `light_cls`. FOLO 999.0.0 wrote this file")),
        "{newer}"
    );
    assert!(newer.ends_with(&format!("this is FOLO {own}: update to 999.0.0 or newer")), "{newer}");
    let older = read(Some("0.0.1"));
    assert!(older.contains("`light_cls`. An older FOLO (0.0.1) wrote this file"), "{older}");
    for version in [Some(own), None, Some("next"), Some("999.0"), Some("999.0.0\u{1b}[2J")] {
        let text = read(version);
        assert!(
            text.contains("`light_cls`. The file probably comes from a newer build"),
            "{version:?}: {text}"
        );
    }
    for text in [&newer, &older] {
        assert!(!text.contains("expected one of"), "{text}");
    }

    // In the order of SemVer, where numbers are not compared as text.
    for (file, own, want) in [
        ("0.2.0", "0.2.0-dev", "update to 0.2.0 or newer"),
        ("0.10.0", "0.9.1", "update to 0.10.0 or newer"),
        ("0.2.0-dev", "0.2.0", "An older FOLO (0.2.0-dev)"),
        ("0.2.0-dev+abc", "0.2.0-dev", "probably comes from a newer build"),
        ("0.2.0-rc.1", "0.2.0-dev", "update to 0.2.0-rc.1 or newer"),
        ("0.2.0-rc.10", "0.2.0-rc.9", "update to 0.2.0-rc.10 or newer"),
        ("0.2.0", "0.2.0-rc.2", "update to 0.2.0 or newer"),
        ("0.2.0-dev", "0.2.0-rc.1", "An older FOLO (0.2.0-dev)"),
        ("0.2.0-rc.1", "0.2.0-rc.1.1", "An older FOLO (0.2.0-rc.1)"),
        ("0.2.0-1", "0.2.0-dev", "An older FOLO (0.2.0-1)"),
        ("0.3.0+build.01", "0.2.0-dev", "update to 0.3.0+build.01 or newer"),
    ] {
        let text = unknown_setting("x", Some(file), own);
        assert!(text.contains(want), "{file} read by {own}: {text}");
    }
    // No promise for a version that is damaged itself.
    for file in [
        "0.3.0+",
        "0.3.0-",
        "0.3.0-+a",
        "0.3.0+a+b",
        "0.3.0-rc..1",
        "0.3.0-rc.01",
        "0.3.0-rc_1",
        "0.03.0",
        "0.3.0.",
        "+0.3.0",
        "",
    ] {
        let text = unknown_setting("x", Some(file), "0.2.0-dev");
        assert!(text.contains("probably comes from a newer build"), "{file:?}: {text}");
    }
    assert!(!unknown_setting("\u{1b}[2J", None, own).contains('\u{1b}'));

    let mut map = meta.to_map();
    config.as_object_mut().unwrap().remove("light_cls");
    let mut odd = config.clone();
    odd["a`b"] = 1.into();
    map.insert("folo.config".into(), odd.to_string());
    let text = Metadata::from_map(&map).unwrap_err().to_string();
    assert!(text.contains(&format!("{UNKNOWN_SETTING} `a`b`. ")), "{text}");

    // A wrong value in a known setting is another mistake.
    config["spec"] = "one".into();
    map.insert("folo.config".into(), config.to_string());
    let text = Metadata::from_map(&map).unwrap_err().to_string();
    assert!(text.contains("folo.config: invalid type") && !text.contains(UNKNOWN_SETTING), "{text}");
}
