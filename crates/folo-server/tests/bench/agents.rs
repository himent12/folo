//! Agents: agent entries under the labeling policy, and designing a plan with an agent.

use std::sync::atomic::Ordering;

use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{Fixture, Step, axis, paid, setup, small_plan};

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

    let prompts = f.agent.prompts.lock().unwrap().clone();
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0], ("Classes: circle, square\nInstructions: Count the shapes.\n2 images follow, in order: image 1 (64 x 64 pixels), image 2 (64 x 64 pixels).".into(), 2));
    assert_eq!(f.agent.systems.lock().unwrap()[0], folo_server::label::prompt::BENCH_SYSTEM);
    assert_eq!(
        f.agent.schemas.lock().unwrap()[0]["properties"]["images"]["items"]["properties"]["boxes"]["items"]["minItems"],
        json!(6)
    );
    let gal = f.gallery(&b.id, &e.id, "").await;
    assert!(gal.images.iter().all(|i| i.detections.len() == 1 && i.detections[0].score == 1.0));

    let n = f.agent.calls.load(Ordering::SeqCst);
    let cond =
        json!({ "contestant": { "kind": "agent", "agent": "claude" }, "conditions": true, "max_images": 2 });
    let cd = f.run_agent(&b.id, cond, vec![]).await;
    assert_eq!(
        (cd.status, cd.progress.total, f.agent.calls.load(Ordering::SeqCst) - n),
        (BenchEntryStatus::Done, 8, 4)
    );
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
        (done.status, f.agent.calls.load(Ordering::SeqCst), u.calls, u.input_tokens),
        (BenchEntryStatus::Done, 3, 3, 2000 + paid().input_tokens)
    );
    let fl =
        f.run_agent(&b.id, claude, (0..4).map(|_| Step::Fail("API Error: 529 Overloaded")).collect()).await;
    assert_eq!((fl.status, f.agent.calls.load(Ordering::SeqCst)), (BenchEntryStatus::Failed, 7));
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
    let (prompt, imgs) = f.agent.prompts.lock().unwrap().last().cloned().unwrap();
    assert!(imgs == 4 && prompt.starts_with("About this camera: A camera under murky water.\nFor this request: mostly at dusk\nClasses to find: circle ("));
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

    let calls = f.agent.calls.load(Ordering::SeqCst);
    f.agent.script(vec![Step::Reply("no".into()), Step::Reply("{\"conditions\":[]}".into())]);
    let e = c.err_post(&uri, json!({ "agent": "claude" }), 502, "agent_failed").await;
    assert!(
        e.message.contains("not a plan")
            && e.hint.is_some()
            && f.agent.calls.load(Ordering::SeqCst) - calls == 2
    );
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
