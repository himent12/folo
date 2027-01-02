//! Benchmark agent entries (labeling policy, confidences/calibration, plan design) and restarts/shutdown.

use folo_server::Store;
use folo_server::api::*;
use serde_json::{Value, json};

use crate::{
    Fixture, Step, TIMEOUT, axis, b_uri, claude_req, ds_src, e_uri, model_req, paid, patch_json, read_json,
    setup, small_plan, wait_async, write_files,
};

#[tokio::test(flavor = "multi_thread")]
async fn agent_entries_policy_transient_and_design() {
    let (_t, f, ds, b, entries) = setup("bench-agent", 20, small_plan()).await;
    let c = &f.c;
    let claude = claude_req();

    let e: BenchEntry = c.post(&entries, claude.clone()).await;
    assert_eq!((&*e.name, e.images, e.conditions, e.scored), ("Claude Code (small)", 4, false, true));
    let done = f.ended(&b.id, &e.id).await;
    let (u, sc) = (done.usage.unwrap(), done.score.unwrap());
    assert_eq!(
        (done.status, done.scored, u.calls, u.input_tokens, u.output_tokens),
        (BenchEntryStatus::Done, false, 2, 2000, 100)
    );
    assert!(
        sc.partial
            && axis(&sc, BenchAxis::Calibration).is_none()
            && axis(&sc, BenchAxis::Robustness).is_none()
    );

    let asked = f.agent.asked.lock().unwrap().clone();
    assert_eq!(
        (asked.len(), asked[0].images, asked[0].system.as_str()),
        (2, 2, folo_server::label::prompt::BENCH_SYSTEM)
    );
    assert_eq!(
        asked[0].schema["properties"]["images"]["items"]["properties"]["boxes"]["items"]["minItems"],
        json!(6)
    );
    assert!(
        f.gallery(&b.id, &e.id, "")
            .await
            .images
            .iter()
            .all(|i| i.detections.len() == 1 && i.detections[0].score == 1.0)
    );

    let n = f.agent.calls();
    let cd = f.run_agent(&b.id, json!({ "contestant": { "kind": "agent", "agent": "claude" }, "conditions": true, "max_images": 2 }), vec![]).await;
    assert_eq!((cd.status, cd.progress.total, f.agent.calls() - n), (BenchEntryStatus::Done, 8, 4));

    let two = json!({ "contestant": { "kind": "agent", "agent": "claude" }, "max_images": 2 });
    for (body, steps, st, err, hint) in [
        (
            claude.clone(),
            vec![Step::Fail("not signed in: run /login")],
            BenchEntryStatus::Failed,
            Some("not signed in"),
            Some("sign in first"),
        ),
        (
            two,
            vec![Step::Reply("no".into()), Step::Reply("still no".into())],
            BenchEntryStatus::Failed,
            Some("2 of 2 images got no usable answer"),
            None,
        ),
    ] {
        let r = f.run_agent(&b.id, body, steps).await;
        assert_eq!(r.status, st);
        if let Some(h) = hint {
            assert_eq!(r.hint.as_deref(), Some(h));
        }
        if let Some(w) = err {
            assert!(r.error.as_deref().unwrap().starts_with(w), "{:?}", r.error);
        }
    }

    // Transient retry once + consecutive soft-failure cap.
    let before_tr = f.agent.calls();
    let done = f.run_agent(&b.id, claude.clone(), vec![Step::FailPaid("API Error: 529 Overloaded")]).await;
    let u = done.usage.unwrap();
    assert_eq!(
        (done.status, f.agent.calls() - before_tr, u.calls, u.input_tokens),
        (BenchEntryStatus::Done, 3, 3, 2000 + paid().input_tokens)
    );
    let fl = f
        .run_agent(&b.id, claude.clone(), (0..4).map(|_| Step::Fail("API Error: 529 Overloaded")).collect())
        .await;
    assert_eq!((fl.status, f.agent.calls() - before_tr), (BenchEntryStatus::Failed, 7));

    // Active entry guards, stop, delete, and input validation.
    f.agent.script(vec![Step::Hold, Step::Hold]);
    let h: BenchEntry = c.post(&entries, claude).await;
    assert!(h.status == BenchEntryStatus::Running && f.bench_get(&b.id).await.active);
    c.err_dels(&[(&e_uri(&b.id, &h.id), 409, "bench_entry_active"), (&b_uri(&b.id), 409, "bench_active")])
        .await;
    c.err_get(&format!("{}/result", e_uri(&b.id, &h.id)), 409, "bench_entry_not_done").await;
    assert_eq!(f.stop_entry(&b.id, &h.id).await.status, BenchEntryStatus::Stopping);
    assert_eq!(f.ended(&b.id, &h.id).await.status, BenchEntryStatus::Stopped);
    c.del(&e_uri(&b.id, &h.id)).await;
    c.err_posts(
        &entries,
        &[
            (json!({ "contestant": { "kind": "agent", "agent": "codex" } }), 501, "not_supported", ""),
            (
                json!({ "contestant": { "kind": "agent", "agent": "claude", "model": "a b" } }),
                400,
                "invalid_body",
                "",
            ),
            (
                json!({ "contestant": { "kind": "agent", "agent": "claude" }, "max_images": 0 }),
                400,
                "invalid_body",
                "",
            ),
        ],
    )
    .await;

    // Plan design endpoint on a fresh benchmark in the same fixture.
    let bd = f.bench(json!({ "name": "pond", "description": "A camera under murky water.", "source": ds_src(&ds.id, None) })).await;
    let (d_buri, d_uri) = (b_uri(&bd.id), format!("{}/design", b_uri(&bd.id)));
    let answer = json!({ "rationale": "Murky water scatters light.", "conditions": [
        { "condition": "haze", "severities": [2, 4], "weight": 3, "why": "turbidity" },
        { "condition": "color_cast", "severities": [1, 3, 5], "weight": 2, "why": "green water" }
    ] });
    f.agent.script(vec![Step::Reply(format!("Here it is:\n```json\n{answer}\n```"))]);
    let d: BenchDesign = c.post(&d_uri, json!({ "agent": "claude", "note": "mostly at dusk" })).await;
    assert_eq!(
        (d.plan.designed_by.clone(), d.plan.rationale.as_deref(), d.usage.calls),
        (
            Some(BenchDesigner { agent: LabelAgentId::Claude, model: Some("small".into()) }),
            Some("Murky water scatters light."),
            1
        )
    );
    assert_eq!(
        c.put::<Bench>(&d_buri, json!({ "plan": d.plan })).await.plan.designed_by.unwrap().agent,
        LabelAgentId::Claude
    );

    f.agent.script(vec![Step::Reply(r#"{"rationale":"x","conditions":[{"condition":"fog"},{"condition":"Haze","severities":[9,1,1],"weight":40},{"condition":"jpeg","weight":0}]}"#.into())]);
    let d: BenchDesign = c.post(&d_uri, json!({ "agent": "claude", "model": "big", "effort": "high" })).await;
    let conds: Vec<_> =
        d.plan.conditions.iter().map(|x| (&*x.condition, x.severities.clone(), x.weight)).collect();
    assert_eq!(
        (conds, d.plan.designed_by.unwrap().model.as_deref()),
        (vec![("haze", vec![1, 5], 10.0), ("jpeg", vec![1, 3, 5], 0.1)], Some("big"))
    );

    f.agent.script(vec![Step::Reply("no".into()), Step::Reply("{\"conditions\":[]}".into())]);
    assert!(
        c.err_post(&d_uri, json!({ "agent": "claude" }), 502, "agent_failed")
            .await
            .message
            .contains("not a plan")
    );
    c.err_posts(
        &d_uri,
        &[
            (json!({ "agent": "codex" }), 501, "not_supported", ""),
            (json!({ "agent": "robot" }), 422, "invalid_body", ""),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn agent_entries_score_confidences_and_calibration_with_fallbacks() {
    let (_t, f, _, b, entries) = setup("bench-agent-conf", 20, json!({ "conditions": [] })).await;
    let imgs = f.page(&b.id, "").await.images;
    let cls = |k: u32| b.classes[k as usize].clone();
    let two = json!({ "contestant": { "kind": "agent", "agent": "claude" }, "max_images": 2 });

    let mut img1: Vec<Value> =
        imgs[0].boxes.iter().map(|bx| json!([cls(bx.class), bx.x1, bx.y1, bx.x2, bx.y2, 0.9])).collect();
    let wrong = (0..62)
        .find_map(|y| {
            let p = (0.0f32, y as f32, 2.0f32, (y + 2) as f32);
            (!imgs[0]
                .boxes
                .iter()
                .any(|bx| bx.class == 0 && p.0 < bx.x2 && p.2 > bx.x1 && p.1 < bx.y2 && p.3 > bx.y1))
            .then_some(p)
        })
        .unwrap();
    img1.push(json!([cls(0), wrong.0, wrong.1, wrong.2, wrong.3, 0.4]));
    let obj2: Vec<Value> = imgs[1]
        .boxes
        .iter()
        .map(|bx| json!({ "label": cls(bx.class), "box": [bx.x1, bx.y1, bx.x2, bx.y2], "confidence": 0.9 }))
        .collect();
    let n_right = (imgs[0].boxes.len() + imgs[1].boxes.len()) as f64;
    let rep = json!({ "images": [{ "image": 1, "boxes": img1 }, { "image": 2, "boxes": obj2 }] });
    f.agent.script(vec![Step::Reply(rep.to_string())]);
    let e: BenchEntry = f.c.post(&entries, two.clone()).await;
    let done = f.ended(&b.id, &e.id).await;
    let res = f.result(&b.id, &done.id).await;
    let cal = res.calibration.as_ref().unwrap();
    let ece = (n_right * 0.1 + 0.4) / (n_right + 1.0);
    assert_eq!(
        (done.status, done.scored, cal.detections as usize, res.self_labeling.curve.len()),
        (BenchEntryStatus::Done, true, imgs[0].boxes.len() + imgs[1].boxes.len() + 1, 101)
    );
    assert!((cal.ece as f64 - ece).abs() < 1e-5 && (res.accuracy.map50_95 - 1.0).abs() < 1e-5);
    assert!(
        (axis(done.score.as_ref().unwrap(), BenchAxis::Calibration).unwrap() as f64 - (1.0 - ece)).abs()
            < 1e-5
    );

    let r_mix = json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 0.85], ["square", 28, 28, 56, 56]] }, { "image": 2, "boxes": [["circle", 4, 4, 24, 24, 0.75]] }] });
    let r_bad = json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 1.5], ["circle", 4, 4, 24, 24, "high"], ["circle", 4, 4, 24, 24, 0.7]] }, { "image": 2, "boxes": [["square", 4, 4, 24, 24, 0.8]] }] });
    for (rep, scored, cal_dets, curve) in [(r_mix, false, None, 1usize), (r_bad, true, Some(2u64), 101)] {
        let done = f.run_agent(&b.id, two.clone(), vec![Step::Reply(rep.to_string())]).await;
        let res = f.result(&b.id, &done.id).await;
        assert_eq!(
            (
                done.status,
                done.scored,
                res.calibration.as_ref().map(|x| x.detections),
                res.self_labeling.curve.len()
            ),
            (BenchEntryStatus::Done, scored, cal_dets, curve)
        );
        if !scored {
            let gal = f.gallery(&b.id, &done.id, "").await;
            assert!(gal.images.iter().flat_map(|i| &i.detections).all(|d| d.score == 1.0));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn restart_recovery_stopping_order_and_backup_copies() {
    // 1. Active entries & loops fail on restart; unfinished bench dir removed; backup fallback works.
    let (t, f, _, b, entries) = setup("bench-restart", 10, small_plan()).await;
    let home = t.join("home");
    f.agent.script(vec![Step::Hold]);
    let e: BenchEntry = f.c.post(&entries, claude_req()).await;
    f.store.shutdown();
    assert_eq!(
        (f.entry(&b.id, &e.id).await.status, f.entry(&b.id, &e.id).await.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    drop(f);

    let dir = home.join("bench").join(&b.id);
    patch_json(&dir.join("entries").join(format!("{}.json", e.id)), |v| {
        (v["entry"]["status"], v["entry"]["error"], v["entry"]["finished"]) =
            (json!("running"), Value::Null, Value::Null);
    });
    let lp = json!({ "version": 1, "loop": {
        "id": "bl_1", "bench_id": b.id, "name": "l", "status": "running", "phase": "training",
        "created": "2026-11-09T00:00:00Z", "finished": null,
        "config": { "teacher": "m_1", "pool": { "kind": "label_job", "job_id": "lb_1" } },
        "generations": [{ "generation": 0, "labels": null, "run_id": null, "model_id": "m_1", "model_name": "t", "entry_id": e.id, "score": 40.0, "map50_95": 0.3, "ci95": [0.2, 0.4] }],
        "verdict": null, "error": null } });
    write_files(&dir, &[("loops/bl_1.json", lp.to_string().as_str()), ("loops/broken.json", "{")]);
    let unf = home.join("bench/bn_unfinished");
    write_files(&unf, &[("images/a.jpg", "x")]);

    let f = Fixture::new(&home);
    assert!(!unf.exists());
    let ge = f.entry(&b.id, &e.id).await;
    let l = f.loop_get(&b.id, "bl_1").await;
    assert_eq!(
        (ge.status, l.status, l.error.as_deref(), f.loops(&b.id).await.len()),
        (BenchEntryStatus::Failed, BenchLoopStatus::Failed, Some("the server stopped"), 1)
    );
    assert!(
        dir.join("loops/broken.json").is_file()
            && read_json(&dir.join("loops/bl_1.json"))["loop"]["status"] == "failed"
    );
    f.store.shutdown();
    drop(f);

    let saved = read_json(&dir.join("bench.json"));
    write_files(&home.join("bench").join(format!("{} - Copy", b.id)), &[("bench.json", &saved.to_string())]);
    let mut newer = saved;
    newer["version"] = json!(999);
    for damaged in [newer, json!({ "id": b.id })] {
        std::fs::write(dir.join("bench.json"), damaged.to_string()).unwrap();
        let f = Fixture::new(&home);
        assert_eq!((f.benches().await.len(), f.bench_get(&b.id).await.name.as_str()), (1, "b"));
        f.store.shutdown();
    }

    // 2. Accepted stop survives shutdown and restart for both entries and loops.
    let (t2, f, ds, b2, _) = setup("bench-stopping", 20, small_plan()).await;
    let home2 = t2.join("home");
    let teacher = f.model(&home2, "teacher", &["circle", "square"], 7, false).await;
    f.store.hold_bench_entries(true);
    let e = f.post_entry(&b2.id, model_req(&teacher)).await;
    f.held(&b2.id, &e.id).await;
    assert_eq!(f.stop_entry(&b2.id, &e.id).await.status, BenchEntryStatus::Stopping);
    f.store.shutdown();
    assert_eq!(f.entry(&b2.id, &e.id).await.status, BenchEntryStatus::Stopped);
    drop(f);

    let dir2 = home2.join("bench").join(&b2.id);
    patch_json(&dir2.join("entries").join(format!("{}.json", e.id)), |v| {
        (v["entry"]["status"], v["entry"]["finished"]) = (json!("stopping"), Value::Null);
    });
    let loop_id = {
        let f = Fixture::new(&home2);
        assert_eq!(f.entry(&b2.id, &e.id).await.status, BenchEntryStatus::Stopped);
        f.store.hold_bench_entries(true);
        let l = f.post_loop(&b2.id, json!({ "teacher": teacher, "pool": ds_src(&ds.id, Some("train")), "student": { "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" } })).await;
        let gen0 = wait_async("gen0", TIMEOUT, || async {
            f.loop_get(&b2.id, &l.id).await.generations.first().and_then(|g| g.entry_id.clone())
        })
        .await;
        f.held(&b2.id, &gen0).await;
        assert_eq!(f.stop_loop(&b2.id, &l.id).await.status, BenchLoopStatus::Stopping);
        f.store.shutdown();
        assert_eq!(f.loop_get(&b2.id, &l.id).await.status, BenchLoopStatus::Stopped);
        l.id
    };
    patch_json(&dir2.join("loops").join(format!("{loop_id}.json")), |v| {
        (v["loop"]["status"], v["loop"]["finished"]) = (json!("stopping"), Value::Null);
    });
    let f = Fixture::new(&home2);
    assert_eq!(f.loop_get(&b2.id, &loop_id).await.status, BenchLoopStatus::Stopped);
}
