//! Benchmark agent entries (labeling policy, confidences/calibration, plan design) and restarts/shutdown.

use std::time::Duration;

use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::{Fixture, Step, TIMEOUT, axis, paid, patch_json, read_json, setup, small_plan, wait_async};

#[tokio::test(flavor = "multi_thread")]
async fn agent_entries_follow_the_labeling_policy() {
    let (_t, f, _, b, entries) = setup("bench-agent", 20, small_plan()).await;
    let c = &f.c;
    let claude = json!({ "contestant": { "kind": "agent", "agent": "claude" } });

    let e: BenchEntry = c.post(&entries, claude.clone()).await;
    assert_eq!((&*e.name, e.images, e.conditions, e.scored), ("Claude Code (small)", 4, false, true));
    assert!(
        matches!(&e.contestant, BenchContestant::Agent { agent: LabelAgentId::Claude, model: Some(m), effort: LabelEffort::Medium } if m == "small")
    );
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
    assert_eq!(asked.len(), 2);
    assert_eq!(
        (asked[0].prompt.as_str(), asked[0].images),
        (
            "Classes: circle, square\nInstructions: Count the shapes.\n2 images follow, in order: image 1 (64 x 64 pixels), image 2 (64 x 64 pixels).",
            2
        )
    );
    assert_eq!(asked[0].system, folo_server::label::prompt::BENCH_SYSTEM);
    assert_eq!(
        asked[0].schema["properties"]["images"]["items"]["properties"]["boxes"]["items"]["minItems"],
        json!(6)
    );
    let gal = f.gallery(&b.id, &e.id, "").await;
    assert!(gal.images.iter().all(|i| i.detections.len() == 1 && i.detections[0].score == 1.0));

    let n = f.agent.calls();
    let cond =
        json!({ "contestant": { "kind": "agent", "agent": "claude" }, "conditions": true, "max_images": 2 });
    let cd = f.run_agent(&b.id, cond, vec![]).await;
    assert_eq!((cd.status, cd.progress.total, f.agent.calls() - n), (BenchEntryStatus::Done, 8, 4));
    assert!(cd.score.unwrap().partial);

    let two = json!({ "contestant": { "kind": "agent", "agent": "claude" }, "max_images": 2 });
    let omit = Step::Reply(json!({ "images": [{ "image": 1, "boxes": [] }] }).to_string());
    for (body, steps, st, err_check, hint) in [
        (
            claude.clone(),
            vec![Step::Fail("not signed in: run /login")],
            BenchEntryStatus::Failed,
            Some(("not signed in: run /login", true)),
            Some(Some("sign in first")),
        ),
        (
            claude.clone(),
            vec![Step::FailStatus("API Error: 503 Service Unavailable", 400)],
            BenchEntryStatus::Failed,
            Some(("API Error: 503 Service Unavailable", true)),
            Some(None),
        ),
        (claude.clone(), vec![omit], BenchEntryStatus::Done, None, None),
        (
            two,
            vec![Step::Reply("no".into()), Step::Reply("still no".into())],
            BenchEntryStatus::Failed,
            Some(("2 of 2 images got no usable answer", false)),
            None,
        ),
    ] {
        let r = f.run_agent(&b.id, body, steps).await;
        assert_eq!(r.status, st);
        if let Some(h) = hint {
            assert_eq!(r.hint.as_deref(), h);
        }
        if let Some((want, exact)) = err_check {
            if exact {
                assert_eq!(r.error.as_deref(), Some(want));
            } else {
                assert!(r.error.as_deref().unwrap().starts_with(want), "{:?}", r.error);
            }
        }
    }

    f.agent.script(vec![Step::Hold, Step::Hold]);
    let h: BenchEntry = c.post(&entries, claude).await;
    let buri = format!("/api/bench/benchmarks/{}", b.id);
    assert!(h.status == BenchEntryStatus::Running && c.get::<Bench>(&buri).await.active);
    c.err_del(&format!("{entries}/{}", h.id), 409, "bench_entry_active").await;
    c.err_del(&buri, 409, "bench_active").await;
    c.err_get(&format!("{entries}/{}/result", h.id), 409, "bench_entry_not_done").await;
    assert_eq!(f.stop_entry(&b.id, &h.id).await.status, BenchEntryStatus::Stopping);
    let s = f.ended(&b.id, &h.id).await;
    assert_eq!((s.status, s.score), (BenchEntryStatus::Stopped, None));
    c.err_post(&format!("{entries}/{}/stop", h.id), json!({}), 409, "bench_entry_not_active").await;
    assert!(!c.get::<Bench>(&buri).await.active);
    c.del(&format!("{entries}/{}", h.id)).await;
    c.err_get(&format!("{entries}/{}", h.id), 404, "bench_entry_not_found").await;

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
}

#[tokio::test(flavor = "multi_thread")]
async fn a_passing_fault_in_an_agent_entry_is_asked_again_once() {
    let (_t, f, _, b, _) = setup("bench-agent-transient", 20, small_plan()).await;
    let claude = json!({ "contestant": { "kind": "agent", "agent": "claude" } });
    let done = f.run_agent(&b.id, claude.clone(), vec![Step::FailPaid("API Error: 529 Overloaded")]).await;
    let u = done.usage.unwrap();
    assert_eq!(
        (done.status, f.agent.calls(), u.calls, u.input_tokens),
        (BenchEntryStatus::Done, 3, 3, 2000 + paid().input_tokens)
    );
    let fl =
        f.run_agent(&b.id, claude, (0..4).map(|_| Step::Fail("API Error: 529 Overloaded")).collect()).await;
    assert_eq!((fl.status, f.agent.calls()), (BenchEntryStatus::Failed, 7));
}

#[tokio::test(flavor = "multi_thread")]
async fn designing_a_plan_with_an_agent() {
    let t = TestDir::new("bench-design");
    let f = Fixture::new(&t.join("home"));
    let c = &f.c;
    let ds = f.ds("shapes", 20).await;
    let b = f.bench(json!({ "name": "pond", "description": "A camera under murky water.", "source": { "kind": "dataset", "dataset_id": ds.id } })).await;
    let (buri, uri) =
        (format!("/api/bench/benchmarks/{}", b.id), format!("/api/bench/benchmarks/{}/design", b.id));

    let answer = json!({ "rationale": "Murky water scatters light.", "conditions": [
        { "condition": "haze", "severities": [2, 4], "weight": 3, "why": "turbidity" },
        { "condition": "color_cast", "severities": [1, 3, 5], "weight": 2, "why": "green water" }
    ] });
    f.agent.script(vec![Step::Reply(format!("Here it is:\n```json\n{answer}\n```"))]);
    let d: BenchDesign = c.post(&uri, json!({ "agent": "claude", "note": "mostly at dusk" })).await;
    assert_eq!(
        d.plan.designed_by,
        Some(BenchDesigner { agent: LabelAgentId::Claude, model: Some("small".into()) })
    );
    assert_eq!(d.plan.rationale.as_deref(), Some("Murky water scatters light."));
    let conds: Vec<_> = d.plan.conditions.iter().map(|x| (&*x.condition, x.weight)).collect();
    assert_eq!((conds, d.usage.calls), (vec![("haze", 3.0), ("color_cast", 2.0)], 1));
    let last = f.agent.asked.lock().unwrap().last().cloned().unwrap();
    assert!(last.images == 4 && last.prompt.starts_with("About this camera: A camera under murky water.\nFor this request: mostly at dusk\nClasses to find: circle ("));
    assert_eq!(c.get::<Bench>(&buri).await.plan, b.plan);
    assert_eq!(
        c.put::<Bench>(&buri, json!({ "plan": d.plan })).await.plan.designed_by.unwrap().agent,
        LabelAgentId::Claude
    );

    let messy = r#"{"rationale":"x","conditions":[{"condition":"fog"},{"condition":"Haze","severities":[9,1,1],"weight":40},{"condition":"jpeg","weight":0}]}"#;
    f.agent.script(vec![Step::Reply(messy.into())]);
    let d: BenchDesign = c.post(&uri, json!({ "agent": "claude", "model": "big", "effort": "high" })).await;
    let got: Vec<_> =
        d.plan.conditions.iter().map(|x| (&*x.condition, x.severities.clone(), x.weight)).collect();
    assert_eq!(
        (got, d.plan.designed_by.unwrap().model.as_deref()),
        (vec![("haze", vec![1, 5], 10.0), ("jpeg", vec![1, 3, 5], 0.1)], Some("big"))
    );

    f.agent.script(vec![Step::Reply("I would rather not.".into()), Step::Reply(answer.to_string())]);
    assert_eq!(c.post::<BenchDesign>(&uri, json!({ "agent": "claude" })).await.usage.calls, 2);

    let calls = f.agent.calls();
    f.agent.script(vec![Step::Reply("no".into()), Step::Reply("{\"conditions\":[]}".into())]);
    let e = c.err_post(&uri, json!({ "agent": "claude" }), 502, "agent_failed").await;
    assert!(e.message.contains("not a plan") && e.hint.is_some() && f.agent.calls() - calls == 2);
    f.agent.script(vec![Step::Fail("rate limited; /login again")]);
    let e = c.err_post(&uri, json!({ "agent": "claude" }), 502, "agent_failed").await;
    assert_eq!((&*e.message, e.hint.as_deref()), ("rate limited; /login again", Some("sign in first")));
    c.err_posts(
        &uri,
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
    assert_eq!(imgs.len(), 4);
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
    assert!(e.scored);
    let done = f.ended(&b.id, &e.id).await;
    assert_eq!((done.status, done.scored), (BenchEntryStatus::Done, true));
    let res = f.result(&b.id, &done.id).await;
    let cal = res.calibration.as_ref().unwrap();
    let ece = (n_right * 0.1 + 0.4) / (n_right + 1.0);
    assert_eq!(
        (cal.detections as usize, res.self_labeling.curve.len()),
        (imgs[0].boxes.len() + imgs[1].boxes.len() + 1, 101)
    );
    assert!((cal.ece as f64 - ece).abs() < 1e-5 && (res.accuracy.map50_95 - 1.0).abs() < 1e-5);
    assert!(
        (axis(done.score.as_ref().unwrap(), BenchAxis::Calibration).unwrap() as f64 - (1.0 - ece)).abs()
            < 1e-5
    );
    assert!(
        f.gallery(&b.id, &done.id, "").await.images[0]
            .detections
            .iter()
            .all(|d| (d.score - 0.9).abs() < 1e-5)
    );

    let uni = json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 0.8]] }, { "image": 2, "boxes": [["square", 4, 4, 24, 24, 0.6]] }] }).to_string();
    let done = f
        .run_agent(
            &b.id,
            json!({ "contestant": { "kind": "agent", "agent": "claude" } }),
            vec![Step::Reply(uni.clone()), Step::Reply(uni)],
        )
        .await;
    let sc = done.score.as_ref().unwrap();
    assert!(
        done.status == BenchEntryStatus::Done
            && done.scored
            && !sc.partial
            && axis(sc, BenchAxis::Calibration).is_some()
    );

    for (rep, scored, cal_dets, curve) in [
        (
            json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 0.85], ["square", 28, 28, 56, 56]] }, { "image": 2, "boxes": [["circle", 4, 4, 24, 24, 0.75]] }] }),
            false,
            None,
            1usize,
        ),
        (
            json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 1.5], ["circle", 4, 4, 24, 24, -0.2], ["circle", 4, 4, 24, 24, "high"], ["circle", 4, 4, 24, 24, 0.7]] }, { "image": 2, "boxes": [["square", 4, 4, 24, 24, 0.8]] }] }),
            true,
            Some(2u64),
            101,
        ),
        (
            json!({ "images": [{ "image": 1, "boxes": [["circle", 4, 4, 24, 24, 0.05]] }, { "image": 2, "boxes": [["square", 4, 4, 24, 24, 0.0]] }] }),
            true,
            None,
            101,
        ),
        (json!({ "images": [{ "image": 1, "boxes": [] }, { "image": 2, "boxes": [] }] }), true, None, 101),
    ] {
        let done = f.run_agent(&b.id, two.clone(), vec![Step::Reply(rep.to_string())]).await;
        assert_eq!(
            (done.status, done.scored, done.score.as_ref().unwrap().partial),
            (BenchEntryStatus::Done, scored, true)
        );
        let res = f.result(&b.id, &done.id).await;
        assert_eq!(
            (res.calibration.as_ref().map(|x| x.detections), res.self_labeling.curve.len()),
            (cal_dets, curve)
        );
        if !scored {
            assert!(
                f.gallery(&b.id, &done.id, "")
                    .await
                    .images
                    .iter()
                    .flat_map(|i| &i.detections)
                    .all(|d| d.score == 1.0)
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn entries_and_loops_left_active_fail_at_the_next_start() {
    let (t, f, _, b, entries) = setup("bench-restart", 10, small_plan()).await;
    let home = t.join("home");
    f.agent.script(vec![Step::Hold]);
    let e: BenchEntry =
        f.c.post(&entries, json!({ "contestant": { "kind": "agent", "agent": "claude" } })).await;
    f.store.shutdown();
    let s = f.entry(&b.id, &e.id).await;
    assert_eq!(
        (s.status, s.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    drop(f);

    let dir = home.join("bench").join(&b.id);
    patch_json(&dir.join("entries").join(format!("{}.json", e.id)), |v| {
        v["entry"]["status"] = json!("running");
        v["entry"]["error"] = Value::Null;
        v["entry"]["finished"] = Value::Null;
    });
    let lp = json!({ "version": 1, "loop": {
        "id": "bl_1", "bench_id": b.id, "name": "l", "status": "running", "phase": "training",
        "created": "2026-11-09T00:00:00Z", "finished": null,
        "config": { "teacher": "m_1", "pool": { "kind": "label_job", "job_id": "lb_1" } },
        "generations": [{ "generation": 0, "labels": null, "run_id": null, "model_id": "m_1", "model_name": "t",
                          "entry_id": e.id, "score": 40.0, "map50_95": 0.3, "ci95": [0.2, 0.4] }],
        "verdict": null, "error": null } });
    std::fs::create_dir_all(dir.join("loops")).unwrap();
    std::fs::write(dir.join("loops/bl_1.json"), lp.to_string()).unwrap();
    std::fs::write(dir.join("loops/broken.json"), "{").unwrap();
    let unf = home.join("bench/bn_unfinished");
    std::fs::create_dir_all(unf.join("images")).unwrap();
    std::fs::write(unf.join("images/a.jpg"), b"x").unwrap();

    let f = Fixture::new(&home);
    assert!(!unf.exists());
    let ge = f.entry(&b.id, &e.id).await;
    assert_eq!(
        (ge.status, ge.error.as_deref()),
        (BenchEntryStatus::Failed, Some("the server stopped before the entry finished"))
    );
    assert!(ge.hint.is_some() && ge.finished.is_some());
    let l: BenchLoop = f.c.get(&format!("/api/bench/benchmarks/{}/loops/bl_1", b.id)).await;
    assert_eq!(
        (l.status, l.phase, l.error.as_deref(), l.generations.len()),
        (BenchLoopStatus::Failed, None, Some("the server stopped"), 1)
    );
    assert_eq!(
        f.c.get::<BenchLoopList>(&format!("/api/bench/benchmarks/{}/loops", b.id)).await.loops.len(),
        1
    );
    assert!(
        dir.join("loops/broken.json").is_file()
            && read_json(&dir.join("loops/bl_1.json"))["loop"]["status"] == "failed"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_that_was_accepted_survives_the_server_stopping() {
    let (t, f, ds, b, entries) = setup("bench-stopping", 20, small_plan()).await;
    let home = t.join("home");
    let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
    f.store.hold_bench_entries(true);
    let e: BenchEntry =
        f.c.post(&entries, json!({ "contestant": { "kind": "model", "model_id": teacher } })).await;
    f.held(&b.id, &e.id).await;
    assert_eq!(f.stop_entry(&b.id, &e.id).await.status, BenchEntryStatus::Stopping);
    f.store.shutdown();
    let s = f.entry(&b.id, &e.id).await;
    assert_eq!((s.status, s.error.as_deref()), (BenchEntryStatus::Stopped, None));
    drop(f);

    let dir = home.join("bench").join(&b.id);
    patch_json(&dir.join("entries").join(format!("{}.json", e.id)), |v| {
        v["entry"]["status"] = json!("stopping");
        v["entry"]["finished"] = Value::Null;
    });
    let loop_id = {
        let f = Fixture::new(&home);
        let got = f.entry(&b.id, &e.id).await;
        assert_eq!(
            (got.status, got.error.as_deref(), got.finished.is_some()),
            (BenchEntryStatus::Stopped, None, true)
        );

        f.store.hold_bench_entries(true);
        let loops = format!("/api/bench/benchmarks/{}/loops", b.id);
        let l: BenchLoop = f.c.post(&loops, json!({ "teacher": teacher, "pool": { "kind": "dataset", "dataset_id": ds.id, "split": "train" }, "student": { "epochs": 1, "imgsz": 64, "batch": 4, "device": "cpu" } })).await;
        let gen0 = wait_async("gen0", TIMEOUT, || async {
            f.c.get::<BenchLoop>(&format!("{loops}/{}", l.id))
                .await
                .generations
                .first()
                .and_then(|g| g.entry_id.clone())
        })
        .await;
        f.held(&b.id, &gen0).await;
        assert_eq!(
            f.c.post::<BenchLoop>(&format!("{loops}/{}/stop", l.id), json!({})).await.status,
            BenchLoopStatus::Stopping
        );
        f.store.shutdown();
        let s: BenchLoop = f.c.get(&format!("{loops}/{}", l.id)).await;
        assert_eq!((s.status, s.error.as_deref()), (BenchLoopStatus::Stopped, None));
        l.id
    };
    patch_json(&dir.join("loops").join(format!("{loop_id}.json")), |v| {
        v["loop"]["status"] = json!("stopping");
        v["loop"]["finished"] = Value::Null;
    });
    let f = Fixture::new(&home);
    let l: BenchLoop = f.c.get(&format!("/api/bench/benchmarks/{}/loops/{loop_id}", b.id)).await;
    assert_eq!((l.status, l.error.as_deref(), l.finished.is_some()), (BenchLoopStatus::Stopped, None, true));
}

#[tokio::test(flavor = "multi_thread")]
async fn benchmarks_and_loops_keep_their_order_after_a_restart() {
    let t = TestDir::new("bench-order");
    let home = t.join("home");
    let (benches, bid, loops) = {
        let f = Fixture::new(&home);
        let ds = f.ds("shapes", 20).await;
        let src = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "val" });
        let mut made: Vec<Bench> = Vec::new();
        for i in 0..12 {
            let b = f.bench(json!({ "name": format!("b{i}"), "source": src, "max_images": 1, "plan": { "conditions": [] } })).await;
            if let Some(prev) = made.last() {
                assert!(b.created > prev.created);
            }
            made.push(b);
        }
        let benches: Vec<String> =
            f.c.get::<BenchList>("/api/bench/benchmarks")
                .await
                .benchmarks
                .into_iter()
                .map(|b| b.id)
                .collect();
        assert_eq!(benches, made.iter().rev().map(|b| b.id.clone()).collect::<Vec<_>>());
        let bid = made[0].id.clone();
        let teacher = f.model(&home, "teacher", &["circle", "square"], 7, false).await;
        let luri = format!("/api/bench/benchmarks/{bid}/loops");
        let pool = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "train" });
        let mut started: Vec<BenchLoop> = Vec::new();
        for _ in 0..4 {
            let l: BenchLoop = f.c.post(&luri, json!({ "teacher": teacher, "pool": pool })).await;
            if let Some(prev) = started.last() {
                assert!(l.created > prev.created);
            }
            started.push(l);
        }
        for l in &started {
            f.loop_ended(&bid, &l.id).await;
        }
        let loops: Vec<String> =
            f.c.get::<BenchLoopList>(&luri).await.loops.into_iter().map(|l| l.id).collect();
        assert_eq!(loops, started.iter().rev().map(|l| l.id.clone()).collect::<Vec<_>>());
        (benches, bid, loops)
    };
    let f = Fixture::new(&home);
    assert_eq!(
        f.c.get::<BenchList>("/api/bench/benchmarks")
            .await
            .benchmarks
            .into_iter()
            .map(|b| b.id)
            .collect::<Vec<_>>(),
        benches
    );
    assert_eq!(
        f.c.get::<BenchLoopList>(&format!("/api/bench/benchmarks/{bid}/loops"))
            .await
            .loops
            .into_iter()
            .map(|l| l.id)
            .collect::<Vec<_>>(),
        loops
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_benchmark_record_does_not_hide_its_backup() {
    let (t, f, _, b, _) = setup("bench-copy-damaged", 10, small_plan()).await;
    let home = t.join("home");
    f.store.shutdown();
    drop(f);

    let dir = home.join("bench").join(&b.id);
    let saved = read_json(&dir.join("bench.json"));
    let copy = home.join("bench").join(format!("{} - Copy", b.id));
    std::fs::create_dir_all(&copy).unwrap();
    std::fs::write(copy.join("bench.json"), saved.to_string()).unwrap();
    let mut newer = saved;
    newer["version"] = json!(999);
    for damaged in [newer, json!({ "id": b.id })] {
        std::fs::write(dir.join("bench.json"), damaged.to_string()).unwrap();
        let f = Fixture::new(&home);
        assert_eq!(f.c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks.len(), 1);
        assert_eq!(f.c.get::<Bench>(&format!("/api/bench/benchmarks/{}", b.id)).await.name, "b");
        f.store.shutdown();
    }
}

#[test]
fn shutdown_returns_with_an_idle_worker() {
    let t = TestDir::new("bench-shutdown");
    for i in 0..25 {
        let home = t.join(format!("home{i}"));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let store = RealStore::open(home).device("cpu");
            store.shutdown();
            drop(store);
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(30)).expect("shutdown returned");
    }
}
