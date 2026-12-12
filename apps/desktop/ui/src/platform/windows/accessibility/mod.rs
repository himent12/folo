//! Win32 UI Automation. Only small, public metadata and opaque requests cross threads.
//! No COM callback borrows the app, calls a listener or sends synchronous window input.
mod nullable;
mod provider;

use super::WM_FOLO_ACCESSIBILITY;
use crate::{
    AccessibleRole, FocusId,
    window::accessibility::{Control, Request},
};
use ::windows::{
    Win32::{
        Foundation::{HWND, LPARAM, WPARAM},
        UI::{Accessibility::*, Input::KeyboardAndMouse::IsWindowEnabled, WindowsAndMessaging::PostMessageW},
    },
    core::{Error, HRESULT, Result},
};
use parking_lot::Mutex;
use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::VecDeque,
    sync::Arc,
};

#[derive(Clone)]
struct Node {
    id: u64,
    focus: FocusId,
    name: &'static str,
    role: AccessibleRole,
    bounds: UiaRect,
    enabled: bool,
    writable: bool,
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
    scope: u64,
    next_id: u64,
    focused: Option<u64>,
    window_focused: bool,
    closed: bool,
    pending: VecDeque<Request>,
}

impl Tree {
    fn node(&self, id: u64) -> Result<Node> {
        self.nodes.iter().find(|n| n.id == id).cloned().ok_or_else(unavailable)
    }

    fn focus(&self) -> Option<u64> {
        self.focused.filter(|_| self.window_focused)
    }
}

struct Shared {
    // An opaque HWND, never dereferenced. All mutable provider state is under one lock.
    hwnd: usize,
    tree: Mutex<Tree>,
}

impl Shared {
    fn hwnd(&self) -> HWND {
        HWND(self.hwnd as _)
    }

    fn enabled(&self) -> bool {
        // SAFETY: read-only query. A native modal dialog can disable its owner.
        unsafe { IsWindowEnabled(self.hwnd()).as_bool() }
    }

    fn post(&self) -> Result<()> {
        // SAFETY: asynchronous wake only, no pointers or actions in message parameters.
        unsafe { PostMessageW(Some(self.hwnd()), WM_FOLO_ACCESSIBILITY, WPARAM(0), LPARAM(0)) }
    }

    fn request(&self, id: u64, request: Request) -> Result<()> {
        let mut tree = self.tree.lock();
        let node = tree.node(id)?;
        if (!matches!(request, Request::Focus(_)) && !node.enabled) || !self.enabled() {
            return Err(Error::from_hresult(HRESULT(UIA_E_ELEMENTNOTENABLED as i32)));
        }
        if tree.pending.len() >= 64 {
            return Err(Error::from_hresult(HRESULT(UIA_E_TIMEOUT as i32)));
        }
        self.post()?;
        tree.pending.push_back(request);
        Ok(())
    }
}

fn unavailable() -> Error {
    Error::from_hresult(HRESULT(UIA_E_ELEMENTNOTAVAILABLE as i32))
}

/// Per-window bridge. The callback and event delivery stay on the owning window thread.
pub struct Accessibility {
    shared: Arc<Shared>,
    callback: OnceCell<Box<dyn Fn(Request) -> bool>>,
    listening: Cell<bool>,
    retry_snapshot: Cell<bool>,
    structure_changed: Cell<bool>,
    focus_changed: Cell<bool>,
    changes: RefCell<Vec<(u64, AccessibleRole, AccessibleRole)>>,
}

impl Accessibility {
    pub(super) fn new(hwnd: HWND) -> Self {
        Self {
            shared: Arc::new(Shared { hwnd: hwnd.0 as usize, tree: Mutex::default() }),
            callback: OnceCell::new(),
            listening: Cell::new(false),
            retry_snapshot: Cell::new(false),
            structure_changed: Cell::new(false),
            focus_changed: Cell::new(false),
            changes: Default::default(),
        }
    }

    pub(crate) fn on_request(&self, callback: impl Fn(Request) -> bool + 'static) {
        let _ = self.callback.set(Box::new(callback));
    }

    pub(crate) fn listening(&self) -> bool {
        self.listening.get()
    }

    pub(super) fn root_provider(&self) -> Option<IRawElementProviderSimple> {
        if self.shared.tree.lock().closed {
            return None;
        }
        let callback = self.callback.get()?;
        // During a nested native loop the app may already be borrowed. Keep
        // collecting controls on the next draw and retry on the next request.
        if !self.listening.replace(true) || self.retry_snapshot.replace(false) {
            self.retry_snapshot.set(!callback(Request::Snapshot));
        }
        Some(provider::root(&self.shared))
    }

    pub(super) fn get_object(&self, wp: WPARAM, lp: LPARAM) -> Option<isize> {
        if lp.0 as i32 != UiaRootObjectId {
            return None;
        }
        let root = self.root_provider()?;
        // SAFETY: answering WM_GETOBJECT for our HWND, with the original message parameters.
        Some(unsafe { UiaReturnRawElementProvider(self.shared.hwnd(), wp, lp, &root) }.0)
    }

    pub(super) fn invalidate(&self) {
        let mut tree = self.shared.tree.lock();
        tree.closed = true;
        tree.nodes.clear();
        tree.pending.clear();
        tree.focused = None;
        self.changes.borrow_mut().clear();
    }

    pub(super) fn close(&self) {
        self.invalidate();
        if self.listening.replace(false) {
            // SAFETY: WM_DESTROY, release UIA's reference to this HWND's provider.
            unsafe { UiaReturnRawElementProvider(self.shared.hwnd(), WPARAM(0), LPARAM(0), None) };
        }
    }

    pub(super) fn window_focus(&self, active: bool) {
        let mut tree = self.shared.tree.lock();
        tree.window_focused = active;
        if tree.focus().is_some() {
            self.notify(false, true);
        }
    }

    pub(crate) fn publish(&self, controls: &mut [Control], scope: u64, focus: Option<FocusId>, scale: f32) {
        self.retry_snapshot.set(false);
        let mut tree = self.shared.tree.lock();
        if tree.closed {
            return;
        }
        let old_focus = tree.focus();
        let mut changed = tree.nodes.len() != controls.len();
        tree.nodes.truncate(controls.len());
        tree.focused = None;
        for (index, control) in controls.iter_mut().enumerate() {
            // Never recycle a provider for a different slot, route, label, role or focus handle.
            // Toggle state, current page and geometry alone do not change identity.
            let previous = tree.nodes.get(index).filter(|n| {
                tree.scope == scope
                    && n.focus == control.focus
                    && n.name == control.name
                    && n.enabled == control.enabled()
                    && n.writable == control.setter.is_some()
                    && std::mem::discriminant(&n.role) == std::mem::discriminant(&control.role)
                    && !matches!((&n.role, &control.role),
                        (AccessibleRole::IndexedButton { number: a, .. }, AccessibleRole::IndexedButton { number: b, .. }) if a != b)
            });
            control.id = if let Some(node) = previous {
                if node.role != control.role {
                    self.changes.borrow_mut().push((node.id, node.role.clone(), control.role.clone()));
                }
                node.id
            } else {
                changed = true;
                tree.next_id += 1;
                tree.next_id
            };
            if Some(control.focus) == focus {
                tree.focused = Some(control.id);
            }
            let b = control.bounds;
            let node = Node {
                id: control.id,
                name: control.name,
                role: control.role.clone(),
                focus: control.focus,
                enabled: control.enabled(),
                writable: control.setter.is_some(),
                bounds: UiaRect {
                    left: (b.left().0 * scale).round().into(),
                    top: (b.top().0 * scale).round().into(),
                    width: ((b.right().0 * scale).round() - (b.left().0 * scale).round()).into(),
                    height: ((b.bottom().0 * scale).round() - (b.top().0 * scale).round()).into(),
                },
            };
            if let Some(slot) = tree.nodes.get_mut(index) {
                *slot = node;
            } else {
                tree.nodes.push(node);
            }
        }
        tree.scope = scope;
        self.notify(changed, tree.focus().is_some() && tree.focus() != old_focus);
    }

    // Raise events outside paint and the lock. UIA may synchronously ask for the tree again.
    fn notify(&self, structure: bool, focus: bool) {
        if (structure || focus || !self.changes.borrow().is_empty())
            && !self.structure_changed.get()
            && !self.focus_changed.get()
            && self.shared.post().is_err()
        {
            return;
        }
        self.structure_changed.set(self.structure_changed.get() || structure);
        self.focus_changed.set(self.focus_changed.get() || focus);
    }

    pub(super) fn dispatch(&self) {
        let request = self.shared.tree.lock().pending.pop_front();
        if let Some(request) = request
            && self.shared.enabled()
            && let Some(f) = self.callback.get()
        {
            f(request);
        }
        let structure = self.structure_changed.take();
        let focus = self.focus_changed.take();
        let changes = self.changes.take();
        // SAFETY: no borrowed app or tree state. Provider objects own the shared metadata.
        unsafe {
            if !self.listening()
                || (!structure && !focus && changes.is_empty())
                || !UiaClientsAreListening().as_bool()
            {
                return;
            }
            if structure {
                let _ = UiaRaiseStructureChangedEvent(
                    &provider::root(&self.shared),
                    StructureChangeType_ChildrenInvalidated,
                    std::ptr::null_mut(),
                    0,
                );
            }
            for (id, old, new) in changes {
                if self.shared.tree.lock().node(id).is_ok() {
                    provider::raise_changes(&provider::child(&self.shared, id), &old, &new);
                }
            }
            let id = self.shared.tree.lock().focus();
            if focus && let Some(id) = id {
                let _ = UiaRaiseAutomationEvent(
                    &provider::child(&self.shared, id),
                    UIA_AutomationFocusChangedEventId,
                );
            }
        }
    }
}
