//! Sprint 17 end-to-end Desktop tests: FOLO v2 (`folo2-n..x`) parity across New Run, Runs & Models
//! filters/badges, INT8 PTQ CLI parity, and Models Compare (`Route::ModelCompare`) navigation.

use std::sync::Arc;

use super::test_helpers::AppHarness;
use super::{DsTab, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{Arch, Backend, Head, ThroughputSource};
use crate::arch::{ArchFamily, ModelArch};
use crate::screens::datasets::DatasetCliMode;
use crate::screens::models::export_builder::{
    CliExportFormat, ModelCliMode, ModelCliState, QuantF32Policy, build_model_cli_with_arch,
};

fn drawn_keys(h: &mut AppHarness) -> Vec<String> {
    h.frame();
    h.app.run_until_idle();
    h.frame();
    h.focus_keys()
}

#[test]
fn new_run_supports_folo2_selection_name_suggestion_cloud_guard_and_submit() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        assert!(t.store.supports_folo2());
        t.open_new_run(Some("ds_8f2c"), w, cx);
    });
    assert!(drawn_keys(&mut h).iter().any(|k| k == "nr-arch-fam"));

    h.drive(|t, _, cx| {
        t.nr_set_arch_family(ArchFamily::Folo2, cx);
        t.nr_set_arch(2, cx);
        let f = t.new_run.as_ref().unwrap();
        assert_eq!(f.model_arch(), ModelArch::v2(Arch::M));
        assert!(f.name.read(cx).text().starts_with("shapes-folo2-m-") && t.nr_folo2_blocked().is_none());

        t.new_run.as_mut().unwrap().run_on = Some("conn_runpod".into());
        assert!(t.nr_folo2_blocked().is_some_and(|m| m.contains("local-only")));
        t.new_run.as_mut().unwrap().run_on = None;
    });

    h.drive(|t, w, cx| t.submit_new_run(w, cx));
    h.frame();
    h.drive(|t, w, cx| {
        assert!(t.new_run.is_none());
        assert_eq!(t.new_run_last.map(|x| (x.0, x.1)), Some((ArchFamily::Folo2, 2)));
        let created = t.store.runs.ready().unwrap()[0].clone();
        assert_eq!(t.store.run_arch(&created), ModelArch::v2(Arch::M));
        assert!(t.store.api.run_cli(&created.id).unwrap().cli.contains("folo2-m"));

        let arch = t.store.run_arch(&created);
        t.open_new_run_from_arch(&created.config, arch, None, w, cx);
        assert_eq!(t.new_run.as_ref().unwrap().model_arch(), ModelArch::v2(Arch::M));
    });
}

#[test]
fn runs_and_models_lists_filter_v1_and_v2_families_and_search_folo2() {
    let mut h = AppHarness::open();
    let rows = |h: &mut AppHarness, prefix: &str| -> Vec<String> {
        drawn_keys(h).into_iter().filter(|k| k.starts_with(prefix)).collect()
    };

    h.nav(Route::Runs);
    assert!(drawn_keys(&mut h).iter().any(|k| k == "runs-family-filter"));
    h.notify(|t, _| {
        t.focus.borrow_mut().clear();
        t.run_family_filter = Some(ArchFamily::Folo2);
    });
    assert_eq!(rows(&mut h, "run-row-"), vec!["run-row-run_d204"]);

    h.notify(|t, cx| {
        t.focus.borrow_mut().clear();
        t.run_family_filter = None;
        t.run_search.update(cx, |i, cx| i.set_text("folo2", cx));
    });
    assert_eq!(rows(&mut h, "run-row-"), vec!["run-row-run_d204"]);

    h.nav(Route::Models);
    let m_keys = drawn_keys(&mut h);
    assert!(
        m_keys.iter().any(|k| k == "models-family-filter") && m_keys.iter().any(|k| k == "models-compare")
    );
    h.notify(|t, _| {
        t.focus.borrow_mut().clear();
        t.models_family_filter = Some(ArchFamily::Folo2);
    });
    assert_eq!(rows(&mut h, "model-row-"), vec!["model-row-m_7c12"]);

    h.drive(|t, _, cx| {
        t.run_family_filter = Some(ArchFamily::Folo2);
        t.models_family_filter = Some(ArchFamily::Folo2);
        t.model_compare.ids = vec!["m_7c12".into(), "m_44c0".into()];
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Mock, cx);
    });
    assert!(h.read(|t| t.run_family_filter.is_none()
        && t.models_family_filter.is_none()
        && t.model_compare.ids.is_empty()));
}

#[test]
fn folo2_int8_quantize_cli_builder_emits_selective_f32_flags_and_v2_hints() {
    let mut m =
        MockBackend::new(4200, true).models().unwrap().into_iter().find(|m| m.id == "m_7c12").unwrap();
    m.path = Some("/weights/shapes-folo2-n.folo".into());
    for (policy, prefix, cmd_has, hint_has) in [
        (
            QuantF32Policy::Auto,
            true,
            "folo quantize --model /weights/shapes-folo2-n.folo --data /data/shapes",
            "FOLO v2 selective-f32",
        ),
        (QuantF32Policy::P5Tail, false, "--f32-policy p5-tail", "FOLO v2 P5 neck tail"),
    ] {
        let st = ModelCliState {
            mode: ModelCliMode::Export,
            export_format: CliExportFormat::Int8Quantize,
            quant_f32_policy: policy,
            ..Default::default()
        };
        let built = build_model_cli_with_arch(&m, ModelArch::v2(Arch::N), Some("/data/shapes"), &st);
        let cmd_ok =
            if prefix { built.command.starts_with(cmd_has) } else { built.command.contains(cmd_has) };
        assert!(cmd_ok && built.hint.as_deref().is_some_and(|s| s.contains(hint_has)));
    }
}

#[test]
fn review_fixes_arch_caches_probe_sync_and_finetune_resolution() {
    let mut h = AppHarness::open();
    h.read(|t| {
        let mut fake = t.store.runs.ready().unwrap()[0].clone();
        (fake.id, fake.model_id, fake.config.arch, fake.config.weights) =
            ("run_ft_v2".into(), None, Arch::N, Some("m_7c12".into()));
        assert_eq!(t.store.run_arch(&fake), ModelArch::v2(Arch::N));
    });

    let mock = MockBackend::new(4200, true);
    let mut cfg = mock.runs().unwrap()[0].config.clone();
    (cfg.name, cfg.arch, cfg.weights, cfg.compute) =
        ("ft-from-v2-weights".into(), Arch::N, Some("m_7c12".into()), None);
    let created = mock.create_run(cfg).unwrap();
    assert!(mock.known_archs().0.iter().any(|(id, a)| id == &created.id && a == "folo2-n"));

    h.drive(|t, w, cx| {
        t.open_new_run(Some("ds_8f2c"), w, cx);
        let f = t.new_run.as_mut().unwrap();
        (f.arch_family, f.arch, f.weights) = (ArchFamily::Folo, 0, Some("m_late_v2".into()));
        t.store.probing_model_archs.insert("m_late_v2".into());
        assert!(t.nr_arch_probe_pending() && t.nr_folo2_blocked().is_none());

        t.store.probing_model_archs.remove("m_late_v2");
        t.store.probed_model_archs.insert("m_late_v2".into());
        t.store.note_model_arch("m_late_v2", ModelArch::v2(Arch::L));
        t.sync_new_run_arch_after_probe(cx);
        assert!(
            !t.nr_arch_probe_pending() && t.new_run.as_ref().unwrap().model_arch() == ModelArch::v2(Arch::L)
        );

        let run_v2 = t.store.run("run_d204").unwrap().id.clone();
        let f = t.new_run.as_mut().unwrap();
        (f.arch_family, f.arch, f.weights, f.source_run_id, f.arch_touched) =
            (ArchFamily::Folo, 0, Some("runs/prev/weights/best.folo".into()), Some(run_v2), false);
        t.close_new_run(w, cx);
        t.open_new_run(None, w, cx);
        assert_eq!(t.new_run.as_ref().unwrap().model_arch(), ModelArch::v2(Arch::N));
        t.close_new_run(w, cx);

        (t.hold_loading, t.server_mode) = (true, ServerMode::Local);
        t.probe_model_arch("m_hold_test", cx);
        t.probe_run_arch("run_d204", cx);
        assert!(
            !t.store.probing_model_archs.contains("m_hold_test")
                && !t.store.probing_run_archs.contains("run_d204")
        );
        (t.hold_loading, t.server_mode) = (false, ServerMode::Mock);

        let gen_before = t.store.arch_probe_gen;
        t.store.probed_model_archs.insert("stale_m".into());
        t.store.probed_run_archs.insert("stale_r".into());
        t.store.run_archs.insert("stale_r".into(), ModelArch::v2(Arch::X));
        t.new_run_last = Some((ArchFamily::Folo2, 3, 2, 100.0));
        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Mock, cx);
        assert_ne!(t.store.arch_probe_gen, gen_before);
        assert!(
            !t.store.probed_model_archs.contains("stale_m") && !t.store.probed_run_archs.contains("stale_r")
        );
        assert!(!t.store.run_archs.contains_key("stale_r") && t.new_run_last.is_none());

        t.open_model_compare(Some("m_7c12".into()), w, cx);
        assert_eq!(t.model_compare.ids, vec!["m_7c12"]);
    });
}

#[test]
fn playtest_r17_fixes_short_run_clone_mock_v2_metadata_and_estimate_basis() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        let mut r = t.store.run("run_d204").unwrap().clone();
        (r.config.epochs, r.config.augment.close_mosaic, r.config.head) = (1, 10, Head::O2o);
        t.open_new_run_from_run(&r, &r.config, None, w, cx);
        let f = t.new_run.as_ref().unwrap();
        assert!(
            !f.close_invalid
                && f.close_mosaic.round() as u32 == 0
                && f.model_arch() == ModelArch::v2(Arch::N)
                && f.e2e
        );
    });
    h.frame();
    h.app.run_until_idle();
    h.drive(|t, w, cx| {
        assert!(!t.new_run.as_ref().unwrap().close_invalid);
        t.submit_new_run(w, cx);
    });
    h.frame();
    h.read(|t| {
        assert!(t.new_run.is_none());
        let created = &t.store.runs.ready().unwrap()[0];
        assert_eq!(t.store.run_arch(created), ModelArch::v2(Arch::N));
        let logs = t.store.api.logs(&created.id).unwrap();
        assert!(logs.lines.iter().any(|l| l.message.contains("folo train folo2-n")));
        assert!(logs.lines.iter().any(|l| l.message.contains("model: folo2-n · 2.58 M params")));
    });

    let mock = MockBackend::new(4200, true);
    assert_eq!(mock.models().unwrap().into_iter().find(|m| m.id == "m_7c12").unwrap().params, 1_980_992);
    let logs = mock.logs("run_d204").unwrap();
    assert!(logs.lines.iter().any(|l| l.message.contains("folo train folo2-n")));
    assert!(logs.lines.iter().any(|l| l.message.contains("model: folo2-n · 2.58 M params")));

    let mut cfg = mock.runs().unwrap()[0].config.clone();
    (cfg.arch, cfg.batch, cfg.imgsz, cfg.amp, cfg.compute) = (Arch::S, 16, 640, false, None);
    assert_eq!(
        mock.estimate_run_with_arch(&cfg, Some("folo2-s")).unwrap().basis.source,
        ThroughputSource::Reference
    );
}

#[test]
fn playtest_r17_fixes_compare_fourth_model_focus_and_reconnected_arch_cache() {
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.open_model_compare(Some("m_7c12".into()), w, cx));
    drawn_keys(&mut h);

    h.drive(|t, _, cx| {
        let next = t
            .store
            .models
            .ready()
            .unwrap()
            .iter()
            .find(|m| !t.model_compare.ids.contains(&m.id))
            .unwrap()
            .id
            .clone();
        t.model_compare_add(next, cx);
    });
    drawn_keys(&mut h);

    let requested = h.drive(|t, w, cx| {
        let fourth = t
            .store
            .models
            .ready()
            .unwrap()
            .iter()
            .find(|m| !t.model_compare.ids.contains(&m.id))
            .unwrap()
            .id
            .clone();
        assert_eq!(t.model_compare.ids.len(), 3);
        t.model_compare_add(fourth.clone(), cx);
        assert_eq!(t.model_compare.ids.len(), 4);
        assert_eq!(t.model_compare.ids[3], fourth);
        w.focus(&t.fh(format!("model-cmp-open-{fourth}"), cx));
        fourth
    });
    h.frame();
    let fourth = h.read(|t| {
        assert_eq!(t.model_compare.ids.len(), 4);
        assert_eq!(t.model_compare.ids[3], requested);
        t.model_compare.ids[3].clone()
    });
    let key = format!("model-cmp-open-{fourth}");
    assert!(h.is_mounted(&key) && h.is_focused(&key) && !h.is_mounted("model-cmp-add"));
    h.drive(|t, _, cx| {
        let gen_before = t.store.arch_probe_gen;
        t.store.probed_model_archs.insert("stale_after_outage".into());
        t.reconnected(cx);
        assert_ne!(t.store.arch_probe_gen, gen_before);
        assert!(!t.store.probed_model_archs.contains("stale_after_outage"));
    });

    h.drive(|t, w, cx| {
        t.navigate(Route::Dataset("ds_3b91".into()), w, cx);
        (t.ds_tab, t.ds_cli.mode) = (DsTab::Statistics, DatasetCliMode::ExportCoco);
        cx.notify();
    });
    drawn_keys(&mut h);
    assert!(h.read(|t| f32::from(t.page_scroll.max_offset().height) > 0.0));
}
