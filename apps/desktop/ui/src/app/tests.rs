//! Runtime tests: entities, effects, subscriptions, globals, executors and quit on the headless platform.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};

use crate::{
    App, AppContext, Context, Entity, EventEmitter, Global, HeadlessApp, HeadlessOptions, Subscription,
    TextBackend, WeakEntity,
};

fn app() -> HeadlessApp {
    HeadlessApp::new(HeadlessOptions { text: TextBackend::Fixed, ..Default::default() })
}

fn new_counter(app: &mut HeadlessApp) -> Entity<Counter> {
    app.update(|cx| cx.new(|_| Counter::default()))
}

fn notify(app: &mut HeadlessApp, entity: &Entity<Counter>) {
    app.update(|cx| entity.update(cx, |_, cx| cx.notify()));
}

struct Tracked(Rc<Cell<usize>>);
impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[derive(Default)]
struct Counter {
    count: usize,
    log: Vec<String>,
    subs: Vec<Subscription>,
}

struct Bumped(usize);
impl EventEmitter<Bumped> for Counter {}

struct Theme(u32);
impl Global for Theme {}

struct QuitView {
    quits: Rc<Cell<usize>>,
    _sub: Option<Subscription>,
}
impl crate::Render for QuitView {
    fn render(&mut self, _: &mut crate::Window, _: &mut Context<Self>) -> impl crate::IntoElement {
        crate::div()
    }
}

#[test]
fn entities_read_update_and_weak_handles() {
    let mut app = app();
    let counter = new_counter(&mut app);
    let weak = counter.downgrade();
    let result = app.update(|cx| {
        counter.update(cx, |c, cx| {
            c.count += 2;
            assert_eq!(cx.entity_id(), cx.entity().entity_id());
            c.count * 10
        })
    });
    assert_eq!(result, 20);
    assert_eq!(app.read(|cx| counter.read(cx).count), 2);
    assert_eq!(app.read(|cx| counter.read_with(cx, |c, _| c.count)), 2);
    assert!(weak.upgrade().is_some());
    assert_eq!(app.update(|cx| weak.update(cx, |c, _| c.count)).unwrap(), 2);
}

#[test]
fn dropping_handles_releases_state_and_owned_entities_at_flush() {
    let mut app = app();
    let drops = Rc::new(Cell::new(0));
    let entity = app.update(|cx| cx.new(|_| Tracked(drops.clone())));
    let weak = entity.downgrade();
    let clone = entity.clone();
    drop(entity);
    assert!(weak.upgrade().is_some(), "a clone still holds it");
    drop(clone);
    assert!(weak.upgrade().is_none());
    assert_eq!(drops.get(), 0, "state lives until the flush");
    app.update(|_| {});
    assert_eq!(drops.get(), 1);
    assert!(app.update(|cx| weak.update(cx, |_, _| ())).is_err());

    let inner = app.update(|cx| cx.new(|_| Tracked(drops.clone())));
    let inner_weak = inner.downgrade();
    let outer = app.update(|cx| cx.new(|_| (inner, Tracked(drops.clone()))));
    drop(outer);
    app.update(|_| {});
    assert_eq!(drops.get(), 3);
    assert!(inner_weak.upgrade().is_none());
}

#[test]
#[should_panic(expected = "already being updated")]
fn re_entrant_update_panics() {
    let mut app = app();
    let counter = new_counter(&mut app);
    app.update(|cx| counter.update(cx, |_, cx| counter.update(cx, |_, _| ())));
}

#[test]
fn notify_runs_observers_once_per_flush_and_emit_reaches_subscribers() {
    let mut app = app();
    let source = new_counter(&mut app);
    let watcher = app.update(|cx| {
        cx.new(|cx: &mut Context<Counter>| {
            let mut c = Counter::default();
            c.subs.push(cx.observe(&source, |this, _, _| this.log.push("notified".into())));
            c.subs.push(cx.subscribe(&source, |this, _, event: &Bumped, _| {
                this.log.push(format!("bumped {}", event.0))
            }));
            c
        })
    });
    app.update(|cx| {
        source.update(cx, |_, cx| {
            cx.notify();
            cx.notify();
            cx.emit(Bumped(7));
        })
    });
    assert_eq!(app.read(|cx| watcher.read(cx).log.clone()), ["notified", "bumped 7"]);
}

#[test]
fn subscription_activation_drop_and_detach_lifecycle() {
    let mut app = app();
    let source = new_counter(&mut app);
    let seen = Rc::new(Cell::new(0));
    let sub = app.update(|cx| {
        source.update(cx, |_, cx| cx.notify());
        let seen = seen.clone();
        cx.observe(&source, move |_, _| seen.set(seen.get() + 1))
    });
    assert_eq!(seen.get(), 0, "the notify queued before subscribing is not seen");
    notify(&mut app, &source);
    assert_eq!(seen.get(), 1);
    drop(sub);
    notify(&mut app, &source);
    assert_eq!(seen.get(), 1);

    app.update(|cx| {
        let seen = seen.clone();
        cx.subscribe(&source, move |_, _: &Bumped, _| seen.set(seen.get() + 1)).detach();
    });
    app.update(|cx| source.update(cx, |_, cx| cx.emit(Bumped(1))));
    assert_eq!(seen.get(), 2);
    let id = source.entity_id();
    drop(source);
    app.update(|_| {});
    assert!(!app.read(|cx| cx.event_listeners.has(&id)), "released with the emitter");
}

#[test]
fn observer_dropped_during_dispatch_is_removed_even_after_resubscribe() {
    let mut app = app();
    for resubscribe in [false, true] {
        let source = new_counter(&mut app);
        let seen = Rc::new(Cell::new(0));
        let slot: Rc<RefCell<Option<Subscription>>> = Rc::default();
        let added: Rc<RefCell<Vec<Subscription>>> = Rc::default();
        let sub = app.update(|cx| {
            let (seen, slot, added) = (seen.clone(), slot.clone(), added.clone());
            cx.observe(&source, move |source, cx| {
                seen.set(seen.get() + 1);
                if resubscribe {
                    added.borrow_mut().push(cx.observe(&source, |_, _| {}));
                }
                drop(slot.borrow_mut().take());
            })
        });
        *slot.borrow_mut() = Some(sub);
        notify(&mut app, &source);
        notify(&mut app, &source);
        assert_eq!(seen.get(), 1);
        drop(added.take());
        assert!(!app.read(|cx| cx.observers.has(&source.entity_id())));
    }
}

#[test]
fn effects_flush_in_order_and_defer_runs_after_queued_effects() {
    let mut app = app();
    let log: Rc<RefCell<Vec<&str>>> = Rc::default();
    let source = new_counter(&mut app);
    let _sub = app.update(|cx| {
        let log = log.clone();
        cx.observe(&source, move |_, cx| {
            log.borrow_mut().push("observer");
            let log = log.clone();
            cx.defer(move |_| log.borrow_mut().push("deferred by observer"));
        })
    });
    app.update(|cx| {
        let (l2, l3) = (log.clone(), log.clone());
        cx.defer(move |_| l2.borrow_mut().push("defer 1"));
        source.update(cx, |_, cx| cx.notify());
        cx.defer(move |_| l3.borrow_mut().push("defer 2"));
        log.borrow_mut().push("update body");
    });
    assert_eq!(*log.borrow(), ["update body", "defer 1", "observer", "defer 2", "deferred by observer"]);
}

#[test]
fn globals_set_update_and_observe() {
    let mut app = app();
    app.update(|cx| cx.set_global(Theme(1)));
    let seen = Rc::new(Cell::new(0));
    let _sub = app.update(|cx| {
        let seen = seen.clone();
        cx.observe_global::<Theme>(move |cx| seen.set(cx.global::<Theme>().0))
    });
    let read = app.update(|cx| {
        cx.update_global::<Theme, _>(|theme, cx| {
            theme.0 = 5;
            assert!(!cx.has_global::<Theme>(), "leased out during the update");
            theme.0
        })
    });
    assert_eq!((read, seen.get()), (5, 5));
    app.update(|cx| cx.global_mut::<Theme>().0 = 9);
    assert_eq!((seen.get(), app.read(|cx| cx.read_global(|t: &Theme, _| t.0))), (9, 9));
}

#[test]
fn foreground_background_and_async_context_tasks() {
    let mut app = app();
    let counter = app.update(|cx| cx.new(|_| Counter { count: 3, ..Default::default() }));
    let hits = Arc::new(AtomicUsize::new(0));
    let out = Rc::new(Cell::new(0));
    let (hits2, out2, counter2) = (hits.clone(), out.clone(), counter.clone());
    app.update(|cx| {
        counter.update(cx, |_, cx| {
            cx.spawn(async move |this: WeakEntity<Counter>, cx| {
                let name = cx
                    .background_executor()
                    .spawn(async { std::thread::current().name().map(String::from) })
                    .await;
                this.update(cx, |c, cx| {
                    c.log.push(name.unwrap_or_default());
                    cx.notify();
                })
            })
            .detach();
        });
        let inner = cx.spawn(async |_| 21);
        cx.spawn(async move |cx| {
            cx.background_spawn(async move { hits2.fetch_add(1, SeqCst) }).await;
            let entity = cx.new(|_| Counter { count: 4, ..Default::default() }).unwrap();
            let a = counter2.read_with(cx, |c, _| c.count).unwrap();
            let b = entity.read_with(cx, |c, _| c.count).unwrap();
            out2.set(a * b + inner.await);
        })
        .detach();
    });
    assert!(app.read(|cx| counter.read(cx).log.is_empty()), "nothing runs until pumped");
    app.run_until_idle();
    assert_eq!(app.read(|cx| counter.read(cx).log.clone()), ["folo-ui-headless"]);
    assert_eq!((hits.load(SeqCst), out.get()), (1, 33));
}

#[test]
fn timers_periodic_and_cancellation() {
    let mut app = app();
    let fired = Rc::new(RefCell::new(Vec::new()));
    let ticks = Rc::new(Cell::new(0));
    let cancelled = Rc::new(Cell::new(false));
    let start = app.now();
    for ms in [300u64, 100, 200] {
        let fired = fired.clone();
        app.update(|cx| {
            cx.spawn(async move |cx| {
                cx.background_executor().timer(Duration::from_millis(ms)).await;
                fired.borrow_mut().push(ms);
            })
            .detach();
        });
    }
    let dropped_task = app.update(|cx| {
        let cancelled = cancelled.clone();
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_millis(10)).await;
            cancelled.set(true);
        })
    });
    drop(dropped_task);
    app.run_until_idle();
    assert!(fired.borrow().is_empty());
    app.advance_clock(Duration::from_millis(150));
    assert_eq!(*fired.borrow(), [100]);
    assert!(!cancelled.get());
    app.advance_clock(Duration::from_millis(200));
    assert_eq!(*fired.borrow(), [100, 200, 300]);
    assert_eq!(app.now() - start, Duration::from_millis(350));

    let ticks2 = ticks.clone();
    app.update(|cx| {
        cx.spawn(async move |cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(100)).await;
                ticks2.set(ticks2.get() + 1);
            }
        })
        .detach();
    });
    app.advance_clock(Duration::from_millis(1050));
    assert_eq!(ticks.get(), 10);
}

#[test]
fn run_until_held_and_pump_progress() {
    let mut app = app();
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let order = Rc::new(RefCell::new(Vec::new()));
    let (o1, o2) = (order.clone(), order.clone());
    app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().spawn(async move { gate.recv().ok() }).await;
            o1.borrow_mut().push("held");
        })
        .detach();
        cx.spawn(async move |cx| {
            cx.background_executor().spawn(async {}).await;
            o2.borrow_mut().push("later");
        })
        .detach();
    });
    app.run_until_held(1);
    assert_eq!(*order.borrow(), ["later"]);
    release.send(()).unwrap();
    app.run_until_idle();
    assert_eq!(*order.borrow(), ["later", "held"]);

    let (release, gate) = std::sync::mpsc::channel::<()>();
    let done = Rc::new(Cell::new(false));
    let done_bg = done.clone();
    app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().spawn(async move { gate.recv().ok() }).await;
            done_bg.set(true);
        })
        .detach();
    });
    assert!(app.pump_progress(Duration::from_millis(5)) && !done.get());
    assert!(!app.pump_progress(Duration::from_millis(10)) && !done.get());
    release.send(()).unwrap();
    assert!(app.pump_progress(Duration::from_secs(2)) && done.get());
    app.run_until_idle();
    assert!(!app.pump_progress(Duration::from_millis(10)));
}

#[test]
#[should_panic(expected = "still running")]
fn run_until_idle_fails_loudly_on_a_stuck_background_job() {
    let mut app = app();
    app.dispatcher().set_idle_timeout(Duration::from_millis(50));
    app.update(|cx| {
        cx.background_executor().spawn(async { std::thread::sleep(Duration::from_millis(400)) }).detach()
    });
    app.run_until_idle();
}

#[test]
#[should_panic(expected = "a background job panicked: boom")]
fn a_panicking_background_job_fails_run_until_idle() {
    let mut app = app();
    app.update(|cx| cx.background_executor().spawn(async { panic!("boom") }).detach());
    app.run_until_idle();
}

#[test]
fn global_actions_dispatch_capture_then_bubble() {
    crate::actions!(test_runtime, [Ping]);
    let mut app = app();
    let log: Rc<RefCell<Vec<&str>>> = Rc::default();
    let (l1, l2) = (log.clone(), log.clone());
    app.update(|cx| {
        cx.on_action(move |_: &Ping, _| l1.borrow_mut().push("first"));
        cx.on_action(move |_: &Ping, cx: &mut App| {
            l2.borrow_mut().push("second");
            cx.propagate();
        });
    });
    app.update(|cx| {
        cx.dispatch_global_action(&Ping, crate::DispatchPhase::Capture);
        assert!(cx.propagate_event);
        cx.dispatch_global_action(&Ping, crate::DispatchPhase::Bubble);
        assert!(!cx.propagate_event);
    });
    assert_eq!(*log.borrow(), ["second", "first"]);
}

#[test]
fn quit_callbacks_reentrant_entity_update_and_joined_futures() {
    // Idempotent quit + entity handler runs once.
    let mut app1 = app();
    let quits = Rc::new(Cell::new(0));
    let counter: Entity<Counter> = app1.update(|cx| {
        let quits = quits.clone();
        cx.new(move |cx: &mut Context<Counter>| {
            let mut c = Counter::default();
            c.subs.push(cx.on_app_quit(move |this, _| {
                this.count += 1;
                quits.set(quits.get() + 1);
                async {}
            }));
            c
        })
    });
    app1.update(|cx| counter.update(cx, |_, cx| cx.quit()));
    app1.update(|cx| cx.quit());
    assert_eq!((quits.get(), app1.read(|cx| counter.read(cx).count)), (1, 1));
    assert!(app1.platform().quit_requested.get());

    // Closing the last window quits through `on_window_closed` after releasing the root view.
    let mut app2 = app();
    let (view_quits, app_quits) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
    app2.update(|cx| {
        let view_quits = view_quits.clone();
        cx.open_window(crate::WindowOptions::default(), move |_, cx| {
            cx.new(move |cx: &mut Context<QuitView>| {
                let sub = cx.on_app_quit(|this, _| {
                    this.quits.set(this.quits.get() + 1);
                    async {}
                });
                QuitView { quits: view_quits, _sub: Some(sub) }
            })
        })
        .expect("open a window");
        let app_quits = app_quits.clone();
        cx.on_app_quit(move |_| {
            app_quits.set(app_quits.get() + 1);
            async {}
        })
        .detach();
        cx.on_window_closed(|cx| cx.quit()).detach();
    });
    let close = app2.platform().windows.borrow()[0].callbacks.borrow_mut().close.take();
    close.expect("the window registered on_close")();
    assert_eq!((app_quits.get(), view_quits.get()), (1, 0));
    assert!(app2.read(|cx| cx.windows().is_empty()) && app2.platform().quit_requested.get());

    // Quit futures are polled concurrently (`join_all`).
    let mut app3 = app();
    let (tx, rx) = crate::oneshot::channel::<()>();
    let done = Rc::new(Cell::new(false));
    app3.update(|cx| {
        let (mut rx, done) = (Some(rx), done.clone());
        cx.on_app_quit(move |_| {
            let (rx, done) = (rx.take(), done.clone());
            async move {
                if let Some(rx) = rx {
                    done.set(rx.await.is_ok());
                }
            }
        })
        .detach();
        let mut tx = Some(tx);
        cx.on_app_quit(move |_| {
            let tx = tx.take();
            async move {
                if let Some(tx) = tx {
                    tx.send(()).ok();
                }
            }
        })
        .detach();
    });
    app3.update(|cx| cx.quit());
    assert!(done.get());
}

#[test]
fn dropping_the_app_drops_its_queued_tasks_and_dispatcher() {
    let mut app = app();
    let dispatcher = Arc::downgrade(app.dispatcher());
    let drops = Rc::new(Cell::new(0));
    // A task waiting on a timer, and one queued and never pumped: both runnables sit in the dispatcher's
    // queues, and each one's scheduler holds the dispatcher.
    app.update(|cx| {
        let tracked = Tracked(drops.clone());
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_secs(1)).await;
            drop(tracked);
        })
        .detach();
    });
    app.run_until_idle();
    let tracked = Tracked(drops.clone());
    app.update(|cx| cx.spawn(async move |_| drop(tracked)).detach());
    drop(app);
    assert_eq!(drops.get(), 2, "both tasks' state is dropped with the app");
    assert!(dispatcher.upgrade().is_none(), "nothing keeps the dispatcher alive");
}

#[test]
fn late_wakes_after_dropping_the_app_are_harmless() {
    // Timer + queued task + late clock tick on a separately held dispatcher.
    let mut app1 = app();
    let dispatcher = Arc::downgrade(app1.dispatcher());
    let strong_dispatcher = app1.dispatcher().clone();
    let drops = Rc::new(Cell::new(0));
    let late_result: Rc<RefCell<Option<anyhow::Result<()>>>> = Rc::default();
    let late_result2 = late_result.clone();
    app1.update(|cx| {
        let tracked = Tracked(drops.clone());
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_millis(10)).await;
            *late_result2.borrow_mut() = Some(cx.update(|_| ()));
            drop(tracked);
        })
        .detach();
    });
    app1.run_until_idle();
    let tracked = Tracked(drops.clone());
    app1.update(|cx| cx.spawn(async move |_| drop(tracked)).detach());
    drop(app1);
    assert_eq!(drops.get(), 2, "both tasks' state is dropped immediately with the app");
    strong_dispatcher.advance_clock(Duration::from_millis(20));
    drop(strong_dispatcher);
    assert_eq!(drops.get(), 2);
    assert!(late_result.borrow().as_ref().is_none_or(|r| r.is_err()));
    assert!(dispatcher.upgrade().is_none());

    // Waiting task whose background job wakes off-thread after app drop.
    let mut app2 = app();
    let dispatcher = Arc::downgrade(app2.dispatcher());
    let drops = Rc::new(Cell::new(0));
    let (tx, rx) = crate::oneshot::channel::<()>();
    app2.update(|cx| {
        let tracked = Tracked(drops.clone());
        cx.spawn(async move |cx| {
            cx.background_spawn(async move { rx.await.ok() }).await;
            drop(tracked);
        })
        .detach();
    });
    app2.run_until_idle();
    drop(app2);
    assert_eq!(drops.get(), 1);
    assert!(std::thread::spawn(move || tx.send(()).ok()).join().is_ok());
    assert_eq!(drops.get(), 1);
    assert!(dispatcher.upgrade().is_none());

    // Waiting task woken directly by its saved waker from another thread after app drop.
    let mut app3 = app();
    let dispatcher = Arc::downgrade(app3.dispatcher());
    let drops = Rc::new(Cell::new(0));
    let waker = Arc::new(std::sync::Mutex::new(None::<std::task::Waker>));
    let slot = waker.clone();
    app3.update(|cx| {
        let tracked = Tracked(drops.clone());
        cx.spawn(async move |_| {
            std::future::poll_fn(|cx| {
                *slot.lock().unwrap() = Some(cx.waker().clone());
                std::task::Poll::<()>::Pending
            })
            .await;
            drop(tracked);
        })
        .detach();
    });
    app3.run_until_idle();
    let waker = waker.lock().unwrap().take().expect("task was polled");
    drop(app3);
    assert_eq!(drops.get(), 1);
    assert!(dispatcher.upgrade().is_some(), "waker still holds dispatcher");
    assert!(std::thread::spawn(move || waker.wake()).join().is_ok());
    assert_eq!(drops.get(), 1);
    assert!(dispatcher.upgrade().is_none());
}
