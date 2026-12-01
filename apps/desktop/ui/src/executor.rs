//! Executors: `BackgroundExecutor` (thread pool + timers via `PlatformDispatcher`),
//! `ForegroundExecutor` (UI thread via `dispatch_on_main_thread`), and `Task<T>`. Owner tag: `"runtime"`.
//!
//! Foreground futures live in the spawning thread's TLS registry (`FOREGROUND`) while the `async-task`
//! holds only an id handle (`ForegroundFuture`), so runnables may safely drop on any thread after shutdown;
//! actual futures drop only on the main thread (via poll completion, cancel, or `drop_foreground_futures`).

use std::{
    any::Any,
    cell::RefCell,
    collections::HashMap,
    fmt,
    future::Future,
    marker::PhantomData,
    pin::{Pin, pin},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
    thread::{Thread, ThreadId},
    time::{Duration, Instant},
};

use crate::PlatformDispatcher;

/// Runs futures on background threads.
#[derive(Clone)]
pub struct BackgroundExecutor {
    pub(crate) dispatcher: Arc<dyn PlatformDispatcher>,
}

/// Runs futures on the UI thread (not `Send`).
#[derive(Clone)]
pub struct ForegroundExecutor {
    pub(crate) dispatcher: Arc<dyn PlatformDispatcher>,
    not_send: PhantomData<Rc<()>>,
}

/// A spawned future's result. Await it, or `detach` it; dropping it cancels the future.
#[must_use]
pub struct Task<T>(TaskState<T>);

enum TaskState<T> {
    Ready(Option<T>),
    Spawned(async_task::Task<T>),
}

impl<T> Task<T> {
    /// A task that is already done.
    pub fn ready(value: T) -> Self {
        Self(TaskState::Ready(Some(value)))
    }

    /// Lets the task run to completion with nobody awaiting it.
    pub fn detach(self) {
        if let TaskState::Spawned(task) = self.0 {
            task.detach();
        }
    }
}

impl<T> Future for Task<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        // SAFETY: `TaskState` is never moved out of the pinned `Task`; both arms are `Unpin`.
        match unsafe { &mut self.get_unchecked_mut().0 } {
            TaskState::Ready(value) => Poll::Ready(value.take().expect("Task polled after completion")),
            TaskState::Spawned(task) => Pin::new(task).poll(cx),
        }
    }
}

impl<T> fmt::Debug for Task<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match &self.0 {
            TaskState::Ready(_) => "Task::Ready",
            TaskState::Spawned(_) => "Task::Spawned",
        })
    }
}

impl BackgroundExecutor {
    /// An executor over `dispatcher`.
    pub fn new(dispatcher: Arc<dyn PlatformDispatcher>) -> Self {
        Self { dispatcher }
    }

    fn spawn_with<R: Send + 'static>(
        future: impl Future<Output = R> + Send + 'static,
        schedule: impl Fn(async_task::Runnable) + Send + Sync + 'static,
    ) -> Task<R> {
        let (runnable, task) = async_task::spawn(future, schedule);
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }

    /// Runs `future` on a background thread.
    pub fn spawn<R: Send + 'static>(&self, future: impl Future<Output = R> + Send + 'static) -> Task<R> {
        let d = self.dispatcher.clone();
        Self::spawn_with(future, move |r| d.dispatch(r))
    }

    /// Resolves after `duration` (through `dispatch_after`; a zero duration is ready immediately).
    pub fn timer(&self, duration: Duration) -> Task<()> {
        if duration.is_zero() {
            return Task::ready(());
        }
        let d = self.dispatcher.clone();
        Self::spawn_with(async {}, move |r| d.dispatch_after(duration, r))
    }

    /// The dispatcher's clock (the headless clock in tests).
    pub fn now(&self) -> Instant {
        self.dispatcher.now()
    }

    /// Polls `future` on this thread until ready or `timeout` (real time) elapses; `None` on timeout.
    pub fn block_with_timeout<F: Future>(&self, timeout: Duration, future: F) -> Option<F::Output> {
        let deadline = Instant::now() + timeout;
        let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
                return Some(output);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            std::thread::park_timeout(deadline - now);
        }
    }
}

struct ThreadWaker(Thread);
impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

impl ForegroundExecutor {
    /// An executor over `dispatcher`; call on the UI thread.
    pub fn new(dispatcher: Arc<dyn PlatformDispatcher>) -> Self {
        Self { dispatcher, not_send: PhantomData }
    }

    /// Runs `future` on the UI thread.
    pub fn spawn<R: 'static>(&self, future: impl Future<Output = R> + 'static) -> Task<R> {
        let future = ForegroundFuture::register(dispatcher_key(&*self.dispatcher), future);
        let d = self.dispatcher.clone();
        // SAFETY: `ForegroundFuture` (ids only) and the schedule closure (`Arc<dyn PlatformDispatcher>`)
        // are `Send + 'static`. Output `R` is only created and dropped on this UI thread (`poll` asserts it).
        let (runnable, task) =
            unsafe { async_task::spawn_unchecked(future, move |r| d.dispatch_on_main_thread(r)) };
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }

    /// The dispatcher's clock.
    pub fn now(&self) -> Instant {
        self.dispatcher.now()
    }
}

fn dispatcher_key(dispatcher: &dyn PlatformDispatcher) -> usize {
    dispatcher as *const dyn PlatformDispatcher as *const () as usize
}

thread_local! {
    static FOREGROUND: RefCell<Registry> = RefCell::default();
}

#[derive(Default)]
struct Registry {
    tasks: HashMap<usize, HashMap<u64, Option<Box<dyn Any>>>>,
}

impl Registry {
    fn remove(&mut self, dispatcher: usize, id: u64) -> Option<Box<dyn Any>> {
        let tasks = self.tasks.get_mut(&dispatcher)?;
        let future = tasks.remove(&id).flatten();
        if tasks.is_empty() {
            self.tasks.remove(&dispatcher);
        }
        future
    }
}

/// Drops all foreground futures of `dispatcher` on this thread (called from dispatcher `shut_down`).
pub(crate) fn drop_foreground_futures(dispatcher: &dyn PlatformDispatcher) {
    let key = dispatcher_key(dispatcher);
    let futures = FOREGROUND.try_with(|r| r.try_borrow_mut().ok().and_then(|mut r| r.tasks.remove(&key)));
    // Drop outside the RefCell borrow: dropping a future may spawn or cancel other tasks.
    drop(futures);
}

struct ForegroundFuture<F> {
    dispatcher: usize,
    id: u64,
    thread: ThreadId,
    future: PhantomData<fn() -> F>,
}

impl<F: Future + 'static> ForegroundFuture<F> {
    fn register(dispatcher: usize, future: F) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let boxed: Box<dyn Any> = Box::new(Box::pin(future));
        FOREGROUND.with_borrow_mut(|r| r.tasks.entry(dispatcher).or_default().insert(id, Some(boxed)));
        Self { dispatcher, id, thread: std::thread::current().id(), future: PhantomData }
    }
}

impl<F: Future + 'static> Future for ForegroundFuture<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        assert_eq!(std::thread::current().id(), self.thread, "a foreground task polled off its thread");
        let (dispatcher, id) = (self.dispatcher, self.id);
        let taken =
            FOREGROUND.with_borrow_mut(|r| r.tasks.get_mut(&dispatcher)?.get_mut(&id).and_then(Option::take));
        let Some(taken) = taken else { return Poll::Pending };
        let mut future = *taken.downcast::<Pin<Box<F>>>().expect("a foreground future of its own type");
        let poll = future.as_mut().poll(cx);
        let left = FOREGROUND.with_borrow_mut(|r| {
            if poll.is_ready() {
                r.remove(dispatcher, id);
                return Some(future);
            }
            match r.tasks.get_mut(&dispatcher).and_then(|t| t.get_mut(&id)) {
                Some(slot) => {
                    *slot = Some(Box::new(future));
                    None
                }
                None => Some(future),
            }
        });
        drop(left); // Drop outside the RefCell borrow.
        poll
    }
}

impl<F> Drop for ForegroundFuture<F> {
    fn drop(&mut self) {
        if std::thread::current().id() != self.thread {
            return;
        }
        let future = FOREGROUND
            .try_with(|r| r.try_borrow_mut().ok().and_then(|mut r| r.remove(self.dispatcher, self.id)))
            .ok()
            .flatten();
        drop(future); // Drop outside the RefCell borrow.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::headless::HeadlessDispatcher;
    use std::cell::Cell;

    struct DropFlag(Rc<Cell<bool>>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    struct SpawnsOnDrop {
        executor: ForegroundExecutor,
        ready: bool,
        ran: Rc<Cell<bool>>,
        dropped: Rc<Cell<bool>>,
    }
    impl Future for SpawnsOnDrop {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
            if self.ready { Poll::Ready(()) } else { Poll::Pending }
        }
    }
    impl Drop for SpawnsOnDrop {
        fn drop(&mut self) {
            let (ran, dropped) = (self.ran.clone(), DropFlag(self.dropped.clone()));
            self.executor
                .spawn(async move {
                    let _d = dropped;
                    ran.set(true);
                })
                .detach();
        }
    }

    type Setup = (Arc<HeadlessDispatcher>, ForegroundExecutor, SpawnsOnDrop, Rc<Cell<bool>>, Rc<Cell<bool>>);

    fn setup(ready: bool) -> Setup {
        let d = Arc::new(HeadlessDispatcher::new());
        let (ran, dropped) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(false)));
        let ex = ForegroundExecutor::new(d.clone());
        let future = SpawnsOnDrop { executor: ex.clone(), ready, ran: ran.clone(), dropped: dropped.clone() };
        (d, ex, future, ran, dropped)
    }

    #[test]
    fn a_future_that_spawns_when_dropped_after_finishing_does_not_panic() {
        let (d, ex, future, ran, dropped) = setup(true);
        ex.spawn(future).detach();
        d.run_until_idle();
        assert!(ran.get() && dropped.get(), "the task its destructor spawned ran");
    }

    #[test]
    fn a_future_that_spawns_when_dropped_on_cancel_does_not_panic() {
        let (d, ex, future, ran, dropped) = setup(false);
        let task = ex.spawn(future);
        d.run_until_idle();
        drop(task);
        d.run_until_idle();
        assert!(ran.get() && dropped.get(), "the task its destructor spawned ran");
    }

    #[test]
    fn a_future_that_spawns_when_dropped_at_shut_down_does_not_panic() {
        let (d, ex, future, ran, dropped) = setup(false);
        ex.spawn(future).detach();
        d.run_until_idle();
        d.shut_down();
        assert!(!ran.get() && dropped.get(), "the task its destructor spawned was dropped, not run");
        let key = dispatcher_key(&*d);
        assert!(FOREGROUND.with_borrow(|r| !r.tasks.contains_key(&key)), "registry holds nothing of it");
    }
}
