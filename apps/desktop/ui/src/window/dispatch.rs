//! Focus (`FocusId`, `FocusHandle`, `WeakFocusHandle`, `FocusMap`, `Focusable`) and the key dispatch
//! tree + Tab stop map (`DispatchTree`). Owner tag: `"window"`.

use std::{
    any::TypeId,
    cell::RefCell,
    collections::HashMap,
    fmt,
    rc::Rc,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use parking_lot::RwLock;
use smallvec::SmallVec;

use crate::{Action, App, DispatchPhase, KeyContext, Keymap, Keystroke, Window};

// ── Focus handles & FocusMap ────────────────────────────────────────────────────────────────────────

/// A focus handle's id (process-unique).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FocusId(pub(crate) u64);

impl FocusId {
    /// Whether this id is the window's focused element.
    pub fn is_focused(&self, window: &Window) -> bool {
        window.focus == Some(*self)
    }

    /// Whether the focused element is this one or a descendant of it in the last frame.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        window.focused_id(cx).is_some_and(|focused| self.contains(focused, window))
    }

    /// Whether this element is the focused one or inside it in the last frame.
    pub fn within_focused(&self, window: &Window, cx: &App) -> bool {
        window.focused_id(cx).is_some_and(|focused| focused.contains(*self, window))
    }

    pub(crate) fn contains(&self, other: FocusId, window: &Window) -> bool {
        window.rendered_frame.dispatch_tree.focus_contains(*self, other)
    }
}

pub(crate) struct FocusRef {
    pub(crate) ref_count: AtomicUsize,
    pub(crate) tab_stop: bool,
    pub(crate) tab_index: isize,
}

/// Every live focus handle (owned by the app, shared with each handle).
#[derive(Default)]
pub struct FocusMap {
    pub(crate) handles: RwLock<HashMap<FocusId, FocusRef>>,
    pub(crate) next_id: AtomicU64,
}

/// A focusable handle: track with `.track_focus(&handle)`, focus with `window.focus(&handle)`.
pub struct FocusHandle {
    /// The id.
    pub id: FocusId,
    pub(crate) handles: Arc<FocusMap>,
    /// Whether Tab stops here (mirrored in `FocusMap`).
    pub tab_stop: bool,
    /// Order among tab stops (lower first; equal ones in tree order).
    pub tab_index: isize,
}

impl FocusHandle {
    pub(crate) fn new(handles: &Arc<FocusMap>) -> Self {
        let id = FocusId(handles.next_id.fetch_add(1, Ordering::Relaxed) + 1);
        handles
            .handles
            .write()
            .insert(id, FocusRef { ref_count: AtomicUsize::new(1), tab_stop: false, tab_index: 0 });
        Self { id, handles: handles.clone(), tab_stop: false, tab_index: 0 }
    }

    pub(crate) fn for_id(id: FocusId, handles: &Arc<FocusMap>) -> Option<Self> {
        let map = handles.handles.read();
        let entry = map.get(&id)?;
        let mut count = entry.ref_count.load(Ordering::SeqCst);
        while count > 0 {
            match entry.ref_count.compare_exchange(count, count + 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => {
                    return Some(Self {
                        id,
                        handles: handles.clone(),
                        tab_stop: entry.tab_stop,
                        tab_index: entry.tab_index,
                    });
                }
                Err(actual) => count = actual,
            }
        }
        None
    }

    /// Makes the handle a Tab stop (or not).
    pub fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.tab_stop = tab_stop;
        if let Some(e) = self.handles.handles.write().get_mut(&self.id) {
            e.tab_stop = tab_stop;
        }
        self
    }

    /// Sets its position in Tab order.
    pub fn tab_index(mut self, tab_index: isize) -> Self {
        self.tab_index = tab_index;
        if let Some(e) = self.handles.handles.write().get_mut(&self.id) {
            e.tab_index = tab_index;
        }
        self
    }

    pub(crate) fn tab_stop_config(&self) -> (isize, bool) {
        self.handles
            .handles
            .read()
            .get(&self.id)
            .map_or((self.tab_index, self.tab_stop), |e| (e.tab_index, e.tab_stop))
    }

    /// A weak handle.
    pub fn downgrade(&self) -> WeakFocusHandle {
        WeakFocusHandle { id: self.id, handles: Arc::downgrade(&self.handles) }
    }

    /// Focuses this handle in `window`.
    pub fn focus(&self, window: &mut Window) {
        window.focus(self)
    }

    /// Whether it is the window's focused handle.
    pub fn is_focused(&self, window: &Window) -> bool {
        self.id.is_focused(window)
    }

    /// Whether the focused element is this one or inside it.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        self.id.contains_focused(window, cx)
    }

    /// Whether this element is inside the focused one.
    pub fn within_focused(&self, window: &Window, cx: &App) -> bool {
        self.id.within_focused(window, cx)
    }
}

impl Clone for FocusHandle {
    fn clone(&self) -> Self {
        Self::for_id(self.id, &self.handles).expect("a live focus handle has an entry")
    }
}

impl Drop for FocusHandle {
    fn drop(&mut self) {
        let mut map = self.handles.handles.write();
        if let Some(e) = map.get(&self.id)
            && e.ref_count.fetch_sub(1, Ordering::SeqCst) == 1
        {
            map.remove(&self.id);
        }
    }
}

impl PartialEq for FocusHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for FocusHandle {}

impl fmt::Debug for FocusHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FocusHandle").field("id", &self.id).finish()
    }
}

/// A focus handle that does not keep its id alive.
#[derive(Clone)]
pub struct WeakFocusHandle {
    pub(crate) id: FocusId,
    pub(crate) handles: Weak<FocusMap>,
}

impl WeakFocusHandle {
    /// A strong handle, if the id is still alive.
    pub fn upgrade(&self) -> Option<FocusHandle> {
        FocusHandle::for_id(self.id, &self.handles.upgrade()?)
    }
}

/// An entity that has a focus handle (`TextInput`, `FoloApp`).
pub trait Focusable: 'static {
    /// Its focus handle.
    fn focus_handle(&self, cx: &App) -> FocusHandle;
}

// ── Key dispatch tree & Tab stops ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DispatchNodeId(pub(crate) usize);

pub(crate) type KeyListener = Rc<dyn Fn(&dyn std::any::Any, DispatchPhase, &mut Window, &mut App)>;
pub(crate) type ActionListener = Rc<dyn Fn(&dyn std::any::Any, DispatchPhase, &mut Window, &mut App)>;

#[derive(Clone)]
pub(crate) struct DispatchActionListener {
    pub(crate) action_type: TypeId,
    pub(crate) listener: ActionListener,
}

#[derive(Default)]
pub(crate) struct DispatchNode {
    pub(crate) key_listeners: Vec<KeyListener>,
    pub(crate) action_listeners: Vec<DispatchActionListener>,
    pub(crate) context: Option<KeyContext>,
    pub(crate) focus_id: Option<FocusId>,
    pub(crate) parent: Option<DispatchNodeId>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TabStop {
    pub(crate) focus_id: FocusId,
    pub(crate) tab_index: isize,
    pub(crate) tab_stop: bool,
}

pub(crate) struct KeyMatch {
    pub(crate) bindings: SmallVec<[Box<dyn Action>; 1]>,
}

/// The key dispatch tree: nodes, contexts, listeners, focus ids, and Tab stops.
#[derive(Default)]
pub struct DispatchTree {
    pub(crate) nodes: Vec<DispatchNode>,
    pub(crate) node_stack: Vec<DispatchNodeId>,
    pub(crate) context_stack: Vec<KeyContext>,
    pub(crate) focusable_node_ids: HashMap<FocusId, DispatchNodeId>,
    pub(crate) tab_stops: Vec<TabStop>,
    pub(crate) tab_stop_last_index: HashMap<FocusId, usize>,
    pub(crate) keymap: Option<Rc<RefCell<Keymap>>>,
}

impl DispatchTree {
    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.node_stack.clear();
        self.context_stack.clear();
        self.focusable_node_ids.clear();
        self.tab_stops.clear();
        self.tab_stop_last_index.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn push_node(&mut self) -> DispatchNodeId {
        let parent = self.node_stack.last().copied();
        let node_id = DispatchNodeId(self.nodes.len());
        self.nodes.push(DispatchNode { parent, ..Default::default() });
        self.node_stack.push(node_id);
        node_id
    }

    pub(crate) fn pop_node(&mut self) {
        if let Some(node_id) = self.node_stack.pop()
            && self.nodes[node_id.0].context.is_some()
        {
            self.context_stack.pop();
        }
    }

    pub(crate) fn set_active_node(&mut self, node_id: DispatchNodeId) {
        let parent = self.nodes[node_id.0].parent;
        while self.node_stack.last().copied() != parent && !self.node_stack.is_empty() {
            self.pop_node();
        }
        if self.node_stack.last().copied() == parent {
            self.node_stack.push(node_id);
            if let Some(context) = self.nodes[node_id.0].context.clone() {
                self.context_stack.push(context);
            }
        } else {
            let mut current = Some(node_id);
            while let Some(id) = current {
                let node = &self.nodes[id.0];
                if let Some(context) = node.context.clone() {
                    self.context_stack.push(context);
                }
                self.node_stack.push(id);
                current = node.parent;
            }
            self.context_stack.reverse();
            self.node_stack.reverse();
        }
    }

    pub(crate) fn active_node_id(&self) -> Option<DispatchNodeId> {
        self.node_stack.last().copied()
    }

    fn active_node(&mut self) -> Option<&mut DispatchNode> {
        let id = self.active_node_id()?;
        Some(&mut self.nodes[id.0])
    }

    pub(crate) fn set_key_context(&mut self, context: KeyContext) {
        if let Some(node) = self.active_node() {
            node.context = Some(context.clone());
            self.context_stack.push(context);
        }
    }

    pub(crate) fn set_focus_id(&mut self, focus_id: FocusId) {
        if let Some(node_id) = self.active_node_id() {
            self.nodes[node_id.0].focus_id = Some(focus_id);
            self.focusable_node_ids.insert(focus_id, node_id);
        }
    }

    pub(crate) fn insert_tab_stop(&mut self, focus_id: FocusId, tab_index: isize, tab_stop: bool) {
        let ix = self.tab_stops.len();
        self.tab_stops.push(TabStop { focus_id, tab_index, tab_stop });
        self.tab_stop_last_index.insert(focus_id, ix);
    }

    pub(crate) fn on_key_event(&mut self, listener: KeyListener) {
        if let Some(node) = self.active_node() {
            node.key_listeners.push(listener);
        }
    }

    pub(crate) fn on_action(&mut self, action_type: TypeId, listener: ActionListener) {
        if let Some(node) = self.active_node() {
            node.action_listeners.push(DispatchActionListener { action_type, listener });
        }
    }

    pub(crate) fn focusable_node_id(&self, focus_id: FocusId) -> Option<DispatchNodeId> {
        self.focusable_node_ids.get(&focus_id).copied()
    }

    pub(crate) fn focus_contains(&self, parent: FocusId, child: FocusId) -> bool {
        if parent == child {
            return true;
        }
        let Some(parent_node) = self.focusable_node_ids.get(&parent).copied() else { return false };
        let mut current = self.focusable_node_ids.get(&child).copied();
        while let Some(node_id) = current {
            if node_id == parent_node {
                return true;
            }
            current = self.nodes[node_id.0].parent;
        }
        false
    }

    pub(crate) fn dispatch_path(&self, node: DispatchNodeId) -> SmallVec<[DispatchNodeId; 32]> {
        let mut path = SmallVec::new();
        let mut current = Some(node);
        while let Some(id) = current {
            path.push(id);
            current = self.nodes.get(id.0).and_then(|n| n.parent);
        }
        path.reverse();
        path
    }

    pub(crate) fn context_path(&self, dispatch_path: &[DispatchNodeId]) -> SmallVec<[KeyContext; 4]> {
        dispatch_path.iter().filter_map(|id| self.nodes.get(id.0)?.context.clone()).collect()
    }

    pub(crate) fn node(&self, id: DispatchNodeId) -> &DispatchNode {
        &self.nodes[id.0]
    }

    pub(crate) fn root_node_id(&self) -> Option<DispatchNodeId> {
        (!self.nodes.is_empty()).then_some(DispatchNodeId(0))
    }

    pub(crate) fn bindings_for_input(
        &self,
        keystroke: &Keystroke,
        dispatch_path: &[DispatchNodeId],
    ) -> KeyMatch {
        let mut bindings = SmallVec::new();
        if let Some(keymap) = &self.keymap {
            let contexts = self.context_path(dispatch_path);
            let keymap = keymap.borrow();
            for binding in keymap.bindings_for_input(std::slice::from_ref(keystroke), &contexts) {
                bindings.push(binding.action().boxed_clone());
            }
        }
        KeyMatch { bindings }
    }

    /// The tab stop after (or before, with `reverse`) `focused`, wrapping by `(tab_index, paint_order)`.
    pub(crate) fn next_tab_stop(&self, focused: Option<FocusId>, reverse: bool) -> Option<FocusId> {
        let key = |ix: usize| (self.tab_stops[ix].tab_index, ix);
        let anchor = focused.and_then(|id| self.tab_stop_last_index.get(&id).copied());
        let candidates = || {
            (0..self.tab_stops.len()).filter(|&ix| {
                let stop = &self.tab_stops[ix];
                stop.tab_stop && self.tab_stop_last_index.get(&stop.focus_id) == Some(&ix)
            })
        };
        let found = match (anchor, reverse) {
            (Some(anchor), false) => {
                candidates().filter(|ix| key(*ix) > key(anchor)).min_by_key(|ix| key(*ix))
            }
            (Some(anchor), true) => {
                candidates().filter(|ix| key(*ix) < key(anchor)).max_by_key(|ix| key(*ix))
            }
            (None, _) => None,
        };
        let found = found.or_else(|| {
            if reverse {
                candidates().max_by_key(|ix| key(*ix))
            } else {
                candidates().min_by_key(|ix| key(*ix))
            }
        });
        found.map(|ix| self.tab_stops[ix].focus_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree_with(stops: &[(u64, isize, bool)]) -> DispatchTree {
        let mut tree = DispatchTree::default();
        for &(id, tab_index, tab_stop) in stops {
            tree.insert_tab_stop(FocusId(id), tab_index, tab_stop);
        }
        tree
    }

    #[test]
    fn tab_order_follows_tab_index_then_paint_order_and_wraps() {
        let tree = tree_with(&[
            (1, 0, true),
            (2, 1, true),
            (3, 1, true),
            (4, 0, false),
            (5, 2, false),
            (6, 0, true),
            (7, 2, true),
        ]);
        let step = |start, reverse, n| {
            let mut f = start;
            (0..n)
                .map(|_| {
                    f = tree.next_tab_stop(f, reverse);
                    f.unwrap().0
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(step(None, false, 6), [1, 6, 2, 3, 7, 1]);
        assert_eq!(step(Some(FocusId(1)), true, 5), [7, 3, 2, 6, 1]);
        assert_eq!(tree.next_tab_stop(Some(FocusId(4)), false), Some(FocusId(6)));
        assert_eq!(tree.next_tab_stop(Some(FocusId(99)), false), Some(FocusId(1)));
        assert_eq!(tree.next_tab_stop(Some(FocusId(99)), true), Some(FocusId(7)));
        assert_eq!(tree_with(&[(1, 0, false)]).next_tab_stop(None, false), None);

        let dup_split = tree_with(&[(1, 0, true), (2, 0, true), (1, 0, true)]);
        for (from, rev, want) in [
            (None, false, 2),
            (Some(FocusId(2)), false, 1),
            (Some(FocusId(1)), false, 2),
            (Some(FocusId(1)), true, 2),
        ] {
            assert_eq!(dup_split.next_tab_stop(from, rev), Some(FocusId(want)));
        }
        let dup_adj = tree_with(&[(1, 0, true), (1, 0, true), (2, 0, true)]);
        assert_eq!(dup_adj.next_tab_stop(Some(FocusId(1)), false), Some(FocusId(2)));
        assert_eq!(dup_adj.next_tab_stop(Some(FocusId(1)), true), Some(FocusId(2)));
    }

    #[test]
    fn paths_contexts_and_active_node() {
        let mut tree = DispatchTree::default();
        let root = tree.push_node();
        tree.set_focus_id(FocusId(10));
        let a = tree.push_node();
        let b = tree.push_node();
        tree.set_focus_id(FocusId(12));
        tree.pop_node();
        tree.pop_node();
        let c = tree.push_node();
        tree.set_focus_id(FocusId(13));
        tree.pop_node();
        tree.pop_node();
        assert!(tree.node_stack.is_empty());
        assert_eq!(tree.dispatch_path(b).as_slice(), [root, a, b]);
        assert!(tree.focus_contains(FocusId(10), FocusId(13)));
        assert!(!tree.focus_contains(FocusId(12), FocusId(13)));

        tree.set_active_node(root);
        tree.set_key_context(KeyContext(smallvec::smallvec!["Root".into()]));
        tree.set_active_node(a);
        tree.set_key_context(KeyContext(smallvec::smallvec!["A".into()]));
        tree.set_active_node(b);
        assert_eq!(tree.context_stack.len(), 2);
        tree.set_active_node(c);
        assert_eq!(tree.node_stack.as_slice(), [root, c]);
        assert_eq!(tree.context_stack.len(), 1);
        assert_eq!(tree.context_path(&tree.dispatch_path(b)).len(), 2);
        tree.node_stack.clear();
        tree.context_stack.clear();
        tree.set_active_node(b);
        assert_eq!(tree.node_stack.as_slice(), [root, a, b]);
        assert_eq!(tree.context_stack.len(), 2);
    }
}
