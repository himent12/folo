//! Runtime tests: entities, effects, subscriptions, globals, executors, actions, and quit.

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

crate::impl_fns! {
    fn app() -> HeadlessApp => HeadlessApp::new(HeadlessOptions { text: TextBackend::Fixed, ..Default::default() });
    fn new_counter(app: &mut HeadlessApp) -> Entity<Counter> => app.update(|cx| cx.new(|_| Counter::default()));
    fn notify(app: &mut HeadlessApp, entity: &Entity<Counter>) => app.update(|cx| entity.update(cx, |_, cx| cx.notify()));
    fn count_cell() -> Rc<Cell<usize>> => Rc::new(Cell::new(0));
}
fn spawn_timer(app: &mut HeadlessApp, ms: u64, f: impl FnOnce() + 'static) {
    app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_millis(ms)).await;
            f();
        })
        .detach()
    });
}
fn spawn_bg_gate(app: &mut HeadlessApp, f: impl FnOnce() + 'static) -> std::sync::mpsc::Sender<()> {
    let (rel, gate) = std::sync::mpsc::channel::<()>();
    app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().spawn(async move { gate.recv().ok() }).await;
            f();
        })
        .detach()
    });
    rel
}
fn spawn_on_quit(cx: &App, f: impl FnOnce() + 'static) {
    let mut f = Some(f);
    cx.on_app_quit(move |_| {
        let f = f.take();
        async move {
            if let Some(f) = f {
                f();
            }
        }
    })
    .detach();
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
    count: Rc<Cell<usize>>,
    _sub: Option<Subscription>,
}
impl crate::Render for QuitView {
    fn render(&mut self, _: &mut crate::Window, _: &mut Context<Self>) -> impl crate::IntoElement {
        crate::div()
    }
}

#[test]
fn entities_drops_observers_subscriptions_effects_and_globals() {
    let mut app = app();
    let counter = new_counter(&mut app);
    let weak = counter.downgrade();
    let res = app.update(|cx| {
        counter.update(cx, |c, cx| {
            c.count += 2;
            assert_eq!(cx.entity_id(), cx.entity().entity_id());
            c.count * 10
        })
    });
    assert_eq!(
        (res, app.read(|cx| counter.read(cx).count), app.read(|cx| counter.read_with(cx, |c, _| c.count))),
        (20, 2, 2)
    );
    assert!(weak.upgrade().is_some() && app.update(|cx| weak.update(cx, |c, _| c.count)).unwrap() == 2);

    // Dropping handles releases state & owned entities at flush.
    let drops = count_cell();
    let entity = app.update(|cx| cx.new(|_| Tracked(drops.clone())));
    let (weak, clone) = (entity.downgrade(), entity.clone());
    drop(entity);
    assert!(weak.upgrade().is_some());
    drop(clone);
    assert!(weak.upgrade().is_none() && drops.get() == 0);
    app.update(|_| {});
    assert!(drops.get() == 1 && app.update(|cx| weak.update(cx, |_, _| ())).is_err());

    let inner = app.update(|cx| cx.new(|_| Tracked(drops.clone())));
    let iw = inner.downgrade();
    let outer = app.update(|cx| cx.new(|_| (inner, Tracked(drops.clone()))));
    drop(outer);
    app.update(|_| {});
    assert!(drops.get() == 3 && iw.upgrade().is_none());

    // Notify runs once per flush; emit reaches subscribers; activation/drop/detach lifecycle.
    let source = new_counter(&mut app);
    let watcher = app.update(|cx| {
        cx.new(|cx: &mut Context<Counter>| {
            let mut c = Counter::default();
            c.subs.push(cx.observe(&source, |this, _, _| this.log.push("notified".into())));
            c.subs.push(
                cx.subscribe(&source, |this, _, e: &Bumped, _| this.log.push(format!("bumped {}", e.0))),
            );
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

    let seen = count_cell();
    let sub = app.update(|cx| {
        source.update(cx, |_, cx| cx.notify());
        let s = seen.clone();
        cx.observe(&source, move |_, _| s.set(s.get() + 1))
    });
    assert_eq!(seen.get(), 0);
    notify(&mut app, &source);
    assert_eq!(seen.get(), 1);
    drop(sub);
    notify(&mut app, &source);
    assert_eq!(seen.get(), 1);
    app.update(|cx| {
        let s = seen.clone();
        cx.subscribe(&source, move |_, _: &Bumped, _| s.set(s.get() + 1)).detach();
    });
    app.update(|cx| source.update(cx, |_, cx| cx.emit(Bumped(1))));
    assert_eq!(seen.get(), 2);
    let id = source.entity_id();
    drop(source);
    app.update(|_| {});
    assert!(!app.read(|cx| cx.event_listeners.has(&id)));

    // Observer dropped during dispatch is removed even after resubscribe.
    for resub in [false, true] {
        let src = new_counter(&mut app);
        let (seen, slot, added) =
            (count_cell(), Rc::new(RefCell::new(None)), Rc::new(RefCell::new(Vec::new())));
        let (s, sl, ad) = (seen.clone(), slot.clone(), added.clone());
        *slot.borrow_mut() = Some(app.update(|cx| {
            cx.observe(&src, move |src, cx| {
                s.set(s.get() + 1);
                if resub {
                    ad.borrow_mut().push(cx.observe(&src, |_, _| {}));
                }
                drop(sl.borrow_mut().take());
            })
        }));
        notify(&mut app, &src);
        notify(&mut app, &src);
        drop(added.take());
        assert!(seen.get() == 1 && !app.read(|cx| cx.observers.has(&src.entity_id())));
    }

    // Effect ordering & defer.
    let log: Rc<RefCell<Vec<&str>>> = Rc::default();
    let src = new_counter(&mut app);
    let l = log.clone();
    let _sub = app.update(|cx| {
        cx.observe(&src, move |_, cx| {
            l.borrow_mut().push("observer");
            let l = l.clone();
            cx.defer(move |_| l.borrow_mut().push("deferred by observer"));
        })
    });
    app.update(|cx| {
        let (l2, l3) = (log.clone(), log.clone());
        cx.defer(move |_| l2.borrow_mut().push("defer 1"));
        src.update(cx, |_, cx| cx.notify());
        cx.defer(move |_| l3.borrow_mut().push("defer 2"));
        log.borrow_mut().push("update body");
    });
    assert_eq!(*log.borrow(), ["update body", "defer 1", "observer", "defer 2", "deferred by observer"]);

    // Globals set/update/observe + global actions capture/bubble.
    app.update(|cx| cx.set_global(Theme(1)));
    let seen = Rc::new(Cell::new(0));
    let s = seen.clone();
    let _sub = app.update(|cx| cx.observe_global::<Theme>(move |cx| s.set(cx.global::<Theme>().0)));
    let read = app.update(|cx| {
        cx.update_global::<Theme, _>(|t, cx| {
            t.0 = 5;
            assert!(!cx.has_global::<Theme>());
            t.0
        })
    });
    assert_eq!((read, seen.get()), (5, 5));
    app.update(|cx| cx.global_mut::<Theme>().0 = 9);
    assert_eq!((seen.get(), app.read(|cx| cx.read_global(|t: &Theme, _| t.0))), (9, 9));

    crate::actions!(test_runtime, [Ping]);
    let alog: Rc<RefCell<Vec<&str>>> = Rc::default();
    let (l1, l2) = (alog.clone(), alog.clone());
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
    assert_eq!(*alog.borrow(), ["second", "first"]);
}

#[test]
#[should_panic(expected = "already being updated")]
fn re_entrant_update_panics() {
    let mut app = app();
    let c = new_counter(&mut app);
    app.update(|cx| c.update(cx, |_, cx| c.update(cx, |_, _| ())));
}

#[test]
fn tasks_timers_held_and_pump_progress() {
    let mut app = app();
    let counter = app.update(|cx| cx.new(|_| Counter { count: 3, ..Default::default() }));
    let (hits, out) = (Arc::new(AtomicUsize::new(0)), Rc::new(Cell::new(0)));
    let (h2, o2, c2) = (hits.clone(), out.clone(), counter.clone());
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
            cx.background_spawn(async move { h2.fetch_add(1, SeqCst) }).await;
            let e = cx.new(|_| Counter { count: 4, ..Default::default() }).unwrap();
            let a = c2.read_with(cx, |c, _| c.count).unwrap();
            let b = e.read_with(cx, |c, _| c.count).unwrap();
            o2.set(a * b + inner.await);
        })
        .detach();
    });
    assert!(app.read(|cx| counter.read(cx).log.is_empty()));
    app.run_until_idle();
    assert_eq!(
        (app.read(|cx| counter.read(cx).log.clone()), hits.load(SeqCst), out.get()),
        (vec!["folo-ui-headless".into()], 1, 33)
    );

    // Timers, periodic, cancellation.
    let (fired, ticks, cancelled, start) =
        (Rc::new(RefCell::new(Vec::new())), Rc::new(Cell::new(0)), Rc::new(Cell::new(false)), app.now());
    for ms in [300u64, 100, 200] {
        let f = fired.clone();
        spawn_timer(&mut app, ms, move || f.borrow_mut().push(ms));
    }
    let c = cancelled.clone();
    drop(app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_millis(10)).await;
            c.set(true);
        })
    }));
    app.run_until_idle();
    assert!(fired.borrow().is_empty());
    app.advance_clock(Duration::from_millis(150));
    assert!(*fired.borrow() == [100] && !cancelled.get());
    app.advance_clock(Duration::from_millis(200));
    assert!(*fired.borrow() == [100, 200, 300] && app.now() - start == Duration::from_millis(350));

    let t2 = ticks.clone();
    app.update(|cx| {
        cx.spawn(async move |cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(100)).await;
                t2.set(t2.get() + 1);
            }
        })
        .detach()
    });
    app.advance_clock(Duration::from_millis(1050));
    assert_eq!(ticks.get(), 10);

    // run_until_held & pump_progress.
    let (mut app, order) = (self::app(), Rc::new(RefCell::new(Vec::new())));
    let (o1, o2) = (order.clone(), order.clone());
    let rel = spawn_bg_gate(&mut app, move || o1.borrow_mut().push("held"));
    app.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().spawn(async {}).await;
            o2.borrow_mut().push("later");
        })
        .detach();
    });
    app.run_until_held(1);
    assert_eq!(*order.borrow(), ["later"]);
    rel.send(()).unwrap();
    app.run_until_idle();
    assert_eq!(*order.borrow(), ["later", "held"]);

    let done = Rc::new(Cell::new(false));
    let d2 = done.clone();
    let rel = spawn_bg_gate(&mut app, move || d2.set(true));
    assert!(app.pump_progress(Duration::from_millis(5)) && !done.get());
    assert!(!app.pump_progress(Duration::from_millis(10)) && !done.get());
    rel.send(()).unwrap();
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
fn quit_callbacks_and_app_drop_cleanup() {
    let (mut a1, quits) = (app(), count_cell());
    let q = quits.clone();
    let counter: Entity<Counter> = a1.update(|cx| {
        cx.new(move |cx: &mut Context<Counter>| {
            let mut c = Counter::default();
            c.subs.push(cx.on_app_quit(move |this, _| {
                this.count += 1;
                q.set(q.get() + 1);
                async {}
            }));
            c
        })
    });
    a1.update(|cx| counter.update(cx, |_, cx| cx.quit()));
    a1.update(|cx| cx.quit());
    assert_eq!(
        (quits.get(), a1.read(|cx| counter.read(cx).count), a1.platform().quit_requested.get()),
        (1, 1, true)
    );

    // Closing last window quits after releasing root view.
    let (mut a2, vq, aq) = (app(), count_cell(), count_cell());
    let (vq2, aq2) = (vq.clone(), aq.clone());
    a2.update(|cx| {
        cx.open_window(crate::WindowOptions::default(), move |_, cx| {
            cx.new(move |cx: &mut Context<QuitView>| {
                let sub = cx.on_app_quit(|this, _| {
                    this.count.set(this.count.get() + 1);
                    async {}
                });
                QuitView { count: vq2, _sub: Some(sub) }
            })
        })
        .unwrap();
        cx.on_app_quit(move |_| {
            aq2.set(aq2.get() + 1);
            async {}
        })
        .detach();
        cx.on_window_closed(|cx| cx.quit()).detach();
    });
    a2.platform().windows.borrow()[0].callbacks.borrow_mut().close.take().unwrap()();
    assert_eq!(
        (aq.get(), vq.get(), a2.read(|cx| cx.windows().is_empty()), a2.platform().quit_requested.get()),
        (1, 0, true, true)
    );

    // Quit futures polled concurrently.
    let (mut a3, (tx, rx), done) = (app(), crate::oneshot::channel::<()>(), Rc::new(Cell::new(false)));
    let d2 = done.clone();
    a3.update(|cx| {
        let mut rx = Some(rx);
        cx.on_app_quit(move |_| {
            let (rx, d) = (rx.take(), d2.clone());
            async move {
                if let Some(rx) = rx {
                    d.set(rx.await.is_ok());
                }
            }
        })
        .detach();
        spawn_on_quit(cx, move || {
            tx.send(()).ok();
        });
    });
    a3.update(|cx| cx.quit());
    assert!(done.get());

    // Dropping app drops queued/timer tasks & dispatcher; late wakes after drop are harmless.
    let (mut a4, drops, late) = (app(), count_cell(), Rc::new(RefCell::new(None)));
    let (disp, strong) = (Arc::downgrade(a4.dispatcher()), a4.dispatcher().clone());
    let (l2, t1, t2) = (late.clone(), Tracked(drops.clone()), Tracked(drops.clone()));
    a4.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_executor().timer(Duration::from_millis(10)).await;
            *l2.borrow_mut() = Some(cx.update(|_| ()));
            drop(t1);
        })
        .detach()
    });
    a4.run_until_idle();
    a4.update(|cx| cx.spawn(async move |_| drop(t2)).detach());
    drop(a4);
    assert_eq!(drops.get(), 2);
    strong.advance_clock(Duration::from_millis(20));
    drop(strong);
    assert!(
        drops.get() == 2 && late.borrow().as_ref().is_none_or(|r| r.is_err()) && disp.upgrade().is_none()
    );

    // Off-thread wake from background job and from saved waker after drop.
    let (mut a5, drops, (tx, rx)) = (app(), count_cell(), crate::oneshot::channel::<()>());
    let (disp, t) = (Arc::downgrade(a5.dispatcher()), Tracked(drops.clone()));
    a5.update(|cx| {
        cx.spawn(async move |cx| {
            cx.background_spawn(async move { rx.await.ok() }).await;
            drop(t);
        })
        .detach()
    });
    a5.run_until_idle();
    drop(a5);
    assert!(
        drops.get() == 1
            && std::thread::spawn(move || tx.send(()).ok()).join().is_ok()
            && drops.get() == 1
            && disp.upgrade().is_none()
    );

    let (mut a6, drops, waker) =
        (app(), count_cell(), Arc::new(std::sync::Mutex::new(None::<std::task::Waker>)));
    let (disp, slot, t) = (Arc::downgrade(a6.dispatcher()), waker.clone(), Tracked(drops.clone()));
    a6.update(|cx| {
        cx.spawn(async move |_| {
            std::future::poll_fn(|cx| {
                *slot.lock().unwrap() = Some(cx.waker().clone());
                std::task::Poll::<()>::Pending
            })
            .await;
            drop(t);
        })
        .detach();
    });
    a6.run_until_idle();
    let waker = waker.lock().unwrap().take().unwrap();
    drop(a6);
    assert!(drops.get() == 1 && disp.upgrade().is_some());
    assert!(
        std::thread::spawn(move || waker.wake()).join().is_ok()
            && drops.get() == 1
            && disp.upgrade().is_none()
    );
}
