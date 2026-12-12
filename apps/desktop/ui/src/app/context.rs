//! `Context<T>`, `EventEmitter`, `AsyncApp`, the effect queue, and app-level observers/listeners.
//! Owner tag: `"runtime"`.

use std::{
    any::{Any, TypeId},
    future::Future,
    ops::{Deref, DerefMut},
    rc::{Rc, Weak},
};

use anyhow::anyhow;

use crate::{
    Action, AnyView, AnyWindowHandle, App, AppCell, AppContext, BackgroundExecutor, DispatchPhase, Entity,
    EntityId, ForegroundExecutor, Global, Subscription, Task, WeakEntity, Window, app::LocalBoxFuture,
};

/// Declares that an entity of this type emits events of type `E` (`cx.emit`, `cx.subscribe`).
pub trait EventEmitter<E: 'static>: 'static {}

/// The app while one entity of type `T` is being updated.
pub struct Context<'a, T> {
    pub(crate) app: &'a mut App,
    pub(crate) entity_state: WeakEntity<T>,
}

impl<T> Deref for Context<'_, T> {
    type Target = App;
    fn deref(&self) -> &App {
        self.app
    }
}

impl<T> DerefMut for Context<'_, T> {
    fn deref_mut(&mut self) -> &mut App {
        self.app
    }
}

impl<'a, T: 'static> Context<'a, T> {
    pub(crate) fn new_context(app: &'a mut App, entity_state: WeakEntity<T>) -> Self {
        Context { app, entity_state }
    }

    /// The entity's id.
    pub fn entity_id(&self) -> EntityId {
        self.entity_state.entity_id()
    }

    /// A strong handle to the entity (works while the entity is being built).
    pub fn entity(&self) -> Entity<T> {
        self.weak_entity().upgrade().expect("the entity is being built")
    }

    /// A weak handle to the entity.
    pub fn weak_entity(&self) -> WeakEntity<T> {
        self.entity_state.clone()
    }

    /// Says the entity changed: its observers run at the flush and every window redraws.
    pub fn notify(&mut self) {
        let id = self.entity_id();
        self.app.notify(id);
    }

    /// Emits `event` to the entity's subscribers (at the flush).
    pub fn emit<Evt: 'static>(&mut self, event: Evt)
    where
        T: EventEmitter<Evt>,
    {
        let emitter = self.entity_id();
        self.app.push_effect(Effect::Emit {
            emitter,
            event_type: TypeId::of::<Evt>(),
            event: Box::new(event),
        });
    }

    /// Calls `on_event` with each event `entity` emits, while the subscription lives.
    pub fn subscribe<T2: 'static + EventEmitter<Evt>, Evt: 'static>(
        &mut self,
        entity: &Entity<T2>,
        mut on_event: impl FnMut(&mut T, Entity<T2>, &Evt, &mut Context<T>) + 'static,
    ) -> Subscription {
        let this = self.weak_entity();
        self.app.subscribe_internal(entity, move |emitter, event, cx| {
            this.update(cx, |this, cx| on_event(this, emitter, event, cx)).is_ok()
        })
    }

    /// Calls `on_notify` whenever `entity` notifies, while the subscription lives.
    pub fn observe<W: 'static>(
        &mut self,
        entity: &Entity<W>,
        mut on_notify: impl FnMut(&mut T, Entity<W>, &mut Context<T>) + 'static,
    ) -> Subscription {
        let this = self.weak_entity();
        self.app.observe_internal(entity, move |observed, cx| {
            this.update(cx, |this, cx| on_notify(this, observed, cx)).is_ok()
        })
    }

    /// Calls `f` whenever global `G` changes, while the subscription lives.
    pub fn observe_global<G: Global>(
        &mut self,
        mut f: impl FnMut(&mut T, &mut Context<T>) + 'static,
    ) -> Subscription {
        let this = self.weak_entity();
        self.app.observe_global_internal::<G>(move |cx| this.update(cx, |this, cx| f(this, cx)).is_ok())
    }

    /// Calls `on_quit` when the app quits; the quit waits briefly for the returned future.
    pub fn on_app_quit<Fut: 'static + Future<Output = ()>>(
        &self,
        mut on_quit: impl FnMut(&mut T, &mut Context<T>) -> Fut + 'static,
    ) -> Subscription {
        let this = self.weak_entity();
        self.app.on_app_quit(move |cx| {
            let future = this.update(cx, |this, cx| on_quit(this, cx)).ok();
            async move {
                if let Some(future) = future {
                    future.await;
                }
            }
        })
    }

    /// Spawns `f` on the UI thread with a weak handle to this entity.
    pub fn spawn<AsyncFn: AsyncFnOnce(WeakEntity<T>, &mut AsyncApp) -> R + 'static, R: 'static>(
        &self,
        f: AsyncFn,
    ) -> Task<R> {
        let this = self.weak_entity();
        self.app.spawn(async move |cx| f(this, cx).await)
    }

    /// Wraps an entity method as an event listener (`.on_click(cx.listener(Self::clicked))`).
    pub fn listener<E: ?Sized>(
        &self,
        f: impl Fn(&mut T, &E, &mut Window, &mut Context<T>) + 'static,
    ) -> impl Fn(&E, &mut Window, &mut App) + 'static {
        let view = self.weak_entity();
        move |e, window, cx| {
            view.update(cx, |view, cx| f(view, e, window, cx)).ok();
        }
    }

    /// Like `listener`, for callbacks taking their argument by value and returning a value.
    pub fn processor<E, R>(
        &self,
        f: impl Fn(&mut T, E, &mut Window, &mut Context<T>) -> R + 'static,
    ) -> impl Fn(E, &mut Window, &mut App) -> R + 'static {
        let view = self.entity();
        move |e, window, cx| view.update(cx, |view, cx| f(view, e, window, cx))
    }
}

/// The app from inside a spawned future (weak reference; every call can fail once the app is gone).
#[derive(Clone)]
pub struct AsyncApp {
    pub(crate) app: Weak<AppCell>,
    pub(crate) background_executor: BackgroundExecutor,
    pub(crate) foreground_executor: ForegroundExecutor,
}

impl AsyncApp {
    /// The background executor.
    pub fn background_executor(&self) -> &BackgroundExecutor {
        &self.background_executor
    }

    /// The UI-thread executor.
    pub fn foreground_executor(&self) -> &ForegroundExecutor {
        &self.foreground_executor
    }

    /// Runs `f` with the app (and flushes its effects); `Err` once gone or already borrowed.
    pub fn update<R>(&self, f: impl FnOnce(&mut App) -> R) -> anyhow::Result<R> {
        let app = self.app.upgrade().ok_or_else(|| anyhow!("app was released"))?;
        let mut app = app.try_borrow_mut().ok_or_else(|| anyhow!("app is already borrowed"))?;
        Ok(app.update(f))
    }

    fn read<R>(&self, f: impl FnOnce(&App) -> R) -> anyhow::Result<R> {
        let app = self.app.upgrade().ok_or_else(|| anyhow!("app was released"))?;
        let app = app.try_borrow().ok_or_else(|| anyhow!("app is already borrowed"))?;
        Ok(f(&app))
    }

    /// Spawns another future on the UI thread.
    pub fn spawn<AsyncFn: AsyncFnOnce(&mut AsyncApp) -> R + 'static, R: 'static>(
        &self,
        f: AsyncFn,
    ) -> Task<R> {
        let mut cx = self.clone();
        self.foreground_executor.spawn(async move { f(&mut cx).await })
    }
}

macro_rules! delegate_app_context {
    (
        $(#[$meta:meta])*
        impl $(<$($g:tt),+>)? AppContext for $ty:ty {
            type Result<U> = $res:ty;
            mut_cx($self_m:ident, $cx_m:ident) => $run_mut:expr;
            ref_cx($self_r:ident, $cx_r:ident) => $run_ref:expr;
            win_cx($self_w:ident, $cx_w:ident) => $run_win:expr;
            bg($self_b:ident, $fut:ident) => $run_bg:expr;
        }
    ) => {
        impl $(<$($g),+>)? AppContext for $ty {
            type Result<U> = $res;
            fn new<U: 'static>(&mut self, build: impl FnOnce(&mut Context<U>) -> U) -> Self::Result<Entity<U>> {
                let $self_m = self;
                let $cx_m = |cx: &mut App| cx.new(build);
                $run_mut
            }
            fn update_entity<U: 'static, R>(&mut self, h: &Entity<U>, f: impl FnOnce(&mut U, &mut Context<U>) -> R) -> Self::Result<R> {
                let $self_m = self;
                let $cx_m = |cx: &mut App| cx.update_entity(h, f);
                $run_mut
            }
            fn read_entity<U: 'static, R>(&self, h: &Entity<U>, f: impl FnOnce(&U, &App) -> R) -> Self::Result<R> {
                let $self_r = self;
                let $cx_r = |cx: &App| cx.read_entity(h, f);
                $run_ref
            }
            fn update_window<R, F: FnOnce(AnyView, &mut Window, &mut App) -> R>(&mut self, w: AnyWindowHandle, f: F) -> anyhow::Result<R> {
                let $self_w = self;
                let $cx_w = |cx: &mut App| cx.update_window(w, f);
                $run_win
            }
            fn background_spawn<R: Send + 'static>(&self, future: impl Future<Output = R> + Send + 'static) -> Task<R> {
                let ($self_b, $fut) = (self, future);
                $run_bg
            }
            fn read_global<G: Global, R>(&self, cb: impl FnOnce(&G, &App) -> R) -> Self::Result<R> {
                let $self_r = self;
                let $cx_r = |cx: &App| cx.read_global(cb);
                $run_ref
            }
        }
    };
}

delegate_app_context! {
    impl<T> AppContext for Context<'_, T> {
        type Result<U> = U;
        mut_cx(s, f) => f(s.app);
        ref_cx(s, f) => f(s.app);
        win_cx(s, f) => f(s.app);
        bg(s, fut) => s.app.background_spawn(fut);
    }
}

delegate_app_context! {
    impl AppContext for AsyncApp {
        type Result<U> = anyhow::Result<U>;
        mut_cx(s, f) => s.update(f);
        ref_cx(s, f) => s.read(f);
        win_cx(s, f) => s.update(f)?;
        bg(s, fut) => s.background_executor.spawn(fut);
    }
}

// --- Effect queue & flush ---

pub(crate) enum Effect {
    Notify { emitter: EntityId },
    Emit { emitter: EntityId, event_type: TypeId, event: Box<dyn Any> },
    RefreshWindows,
    NotifyGlobalObservers { global_type: TypeId },
    Defer { callback: Box<dyn FnOnce(&mut App) + 'static> },
}

impl App {
    pub(crate) fn push_effect(&mut self, effect: Effect) {
        match &effect {
            Effect::NotifyGlobalObservers { global_type } => {
                self.windows_need_refresh = true;
                if !self.pending_global_notifications.insert(*global_type) {
                    return;
                }
            }
            Effect::RefreshWindows => self.windows_need_refresh = true,
            _ => {}
        }
        self.pending_effects.push_back(effect);
    }

    pub(crate) fn flush_effects(&mut self) {
        loop {
            self.release_dropped_entities();
            self.release_dropped_focus_handles();
            if let Some(effect) = self.pending_effects.pop_front() {
                match effect {
                    Effect::Notify { emitter } => {
                        self.pending_notifications.remove(&emitter);
                        self.observers.clone().retain(&emitter, |handler| handler(self));
                    }
                    Effect::Emit { emitter, event_type, event } => {
                        self.event_listeners.clone().retain(&emitter, |(stored, handler)| {
                            if *stored == event_type { handler(event.as_ref(), self) } else { true }
                        });
                    }
                    Effect::RefreshWindows => self.windows_need_refresh = true,
                    Effect::NotifyGlobalObservers { global_type } => {
                        self.pending_global_notifications.remove(&global_type);
                        self.global_observers.clone().retain(&global_type, |observer| observer(self));
                    }
                    Effect::Defer { callback } => callback(self),
                }
            } else {
                if std::mem::take(&mut self.windows_need_refresh) {
                    for window in self.windows.values_mut().flatten() {
                        window.refresh();
                    }
                }
                // The outer update has returned its window by now. Build the
                // tree for the retained UIA root even if nothing invalidated
                // this frame. Drop the queue borrow before rendering.
                #[cfg(windows)]
                if let Some(handle) =
                    self.this.upgrade().and_then(|app| app.pending_snapshots.borrow_mut().pop())
                {
                    let _ = self.update_window_id(handle, |_, window, cx| {
                        if !window.removed && window.accessibility_requested() {
                            window.draw(cx);
                        }
                    });
                    continue;
                }
                if self.pending_effects.is_empty() {
                    break;
                }
            }
        }
    }

    pub(crate) fn release_dropped_entities(&mut self) {
        loop {
            let dropped = self.entities.take_dropped();
            if dropped.is_empty() {
                break;
            }
            for (entity_id, state) in dropped {
                drop(self.observers.remove(&entity_id));
                drop(self.event_listeners.remove(&entity_id));
                drop(state);
            }
        }
    }

    pub(crate) fn release_dropped_focus_handles(&mut self) {
        let released: Vec<crate::FocusId> = {
            let mut handles = self.focus_handles.handles.write();
            let released: Vec<_> = handles
                .iter()
                .filter(|(_, f)| f.ref_count.load(std::sync::atomic::Ordering::SeqCst) == 0)
                .map(|(id, _)| *id)
                .collect();
            for id in &released {
                handles.remove(id);
            }
            released
        };
        if !released.is_empty() {
            for window in self.windows.values_mut().flatten() {
                if window.focus.is_some_and(|focus| released.contains(&focus)) {
                    window.blur();
                }
            }
        }
    }

    // --- Observers, subscriptions, global actions & quit handlers ---

    /// Says `entity_id` changed: its observers run at the flush, and every window redraws.
    pub fn notify(&mut self, entity_id: EntityId) {
        if self.drawing_window.is_none() {
            self.windows_need_refresh = true;
        }
        if self.pending_notifications.insert(entity_id) {
            self.push_effect(Effect::Notify { emitter: entity_id });
        }
    }

    /// Calls `on_notify` whenever `entity` notifies, while the subscription lives.
    pub fn observe<W: 'static>(
        &mut self,
        entity: &Entity<W>,
        mut on_notify: impl FnMut(Entity<W>, &mut App) + 'static,
    ) -> Subscription {
        self.observe_internal(entity, move |e, cx| {
            on_notify(e, cx);
            true
        })
    }

    pub(crate) fn observe_internal<W: 'static>(
        &mut self,
        entity: &Entity<W>,
        mut on_notify: impl FnMut(Entity<W>, &mut App) -> bool + 'static,
    ) -> Subscription {
        let handle = entity.downgrade();
        let (sub, activate) = self.observers.insert(
            entity.entity_id(),
            Box::new(move |cx| handle.upgrade().is_some_and(|e| on_notify(e, cx))),
        );
        self.defer(move |_| activate());
        sub
    }

    /// Calls `on_event` with each event of type `Evt` that `entity` emits, while the subscription lives.
    pub fn subscribe<T: 'static + EventEmitter<Evt>, Evt: 'static>(
        &mut self,
        entity: &Entity<T>,
        mut on_event: impl FnMut(Entity<T>, &Evt, &mut App) + 'static,
    ) -> Subscription {
        self.subscribe_internal(entity, move |e, ev, cx| {
            on_event(e, ev, cx);
            true
        })
    }

    pub(crate) fn subscribe_internal<T: 'static + EventEmitter<Evt>, Evt: 'static>(
        &mut self,
        entity: &Entity<T>,
        mut on_event: impl FnMut(Entity<T>, &Evt, &mut App) -> bool + 'static,
    ) -> Subscription {
        let handle = entity.downgrade();
        let (sub, activate) = self.event_listeners.insert(
            entity.entity_id(),
            (
                TypeId::of::<Evt>(),
                Box::new(move |ev, cx| {
                    let ev: &Evt = ev.downcast_ref().expect("event type");
                    handle.upgrade().is_some_and(|e| on_event(e, ev, cx))
                }),
            ),
        );
        self.defer(move |_| activate());
        sub
    }

    /// Calls `f` whenever global `G` is set or updated, while the subscription lives.
    pub fn observe_global<G: Global>(&mut self, mut f: impl FnMut(&mut App) + 'static) -> Subscription {
        self.observe_global_internal::<G>(move |cx| {
            f(cx);
            true
        })
    }

    pub(crate) fn observe_global_internal<G: Global>(
        &mut self,
        f: impl FnMut(&mut App) -> bool + 'static,
    ) -> Subscription {
        let (sub, activate) = self.global_observers.insert(TypeId::of::<G>(), Box::new(f));
        self.defer(move |_| activate());
        sub
    }

    /// Registers an app-level handler for action `A`.
    pub fn on_action<A: Action>(&mut self, listener: impl Fn(&A, &mut App) + 'static) {
        self.global_action_listeners.entry(TypeId::of::<A>()).or_default().push(Rc::new(
            move |action, phase, cx| {
                if phase == DispatchPhase::Bubble {
                    listener(action.downcast_ref().expect("action type"), cx)
                }
            },
        ));
    }

    #[allow(dead_code)]
    pub(crate) fn dispatch_global_action(&mut self, action: &dyn Action, phase: DispatchPhase) {
        if phase == DispatchPhase::Capture {
            self.propagate_event = true;
        }
        let Some(listeners) = self.global_action_listeners.get(&action.as_any().type_id()).cloned() else {
            return;
        };
        match phase {
            DispatchPhase::Capture => {
                for listener in &listeners {
                    listener(action.as_any(), phase, self);
                    if !self.propagate_event {
                        break;
                    }
                }
            }
            DispatchPhase::Bubble => {
                for listener in listeners.iter().rev() {
                    self.propagate_event = false;
                    listener(action.as_any(), phase, self);
                    if !self.propagate_event {
                        break;
                    }
                }
            }
        }
    }

    /// Registers `on_quit` to run when the app quits; the quit waits briefly for the returned future.
    pub fn on_app_quit<Fut: 'static + Future<Output = ()>>(
        &self,
        mut on_quit: impl FnMut(&mut App) -> Fut + 'static,
    ) -> Subscription {
        let (sub, activate) =
            self.quit_observers.insert((), Box::new(move |cx| Box::pin(on_quit(cx)) as LocalBoxFuture));
        activate();
        sub
    }
}
