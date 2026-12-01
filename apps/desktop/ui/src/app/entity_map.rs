//! Entities: the `EntityMap` that owns every entity's state, and the handles `Entity<T>`, `WeakEntity<T>`,
//! `AnyEntity`, `AnyWeakEntity`. Owner tag: `"runtime"`.

use std::{
    any::{Any, TypeId},
    collections::HashMap,
    fmt,
    hash::{Hash, Hasher},
    marker::PhantomData,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst},
    },
};

use parking_lot::RwLock;

use crate::{App, AppContext, Context};

/// A process-unique entity id (never reused).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntityId(pub(crate) u64);

impl EntityId {
    /// The id as a number (stable for the process).
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

pub(crate) struct EntityRefCounts {
    pub(crate) counts: HashMap<EntityId, AtomicUsize>,
    pub(crate) dropped_entity_ids: Vec<EntityId>,
}

pub(crate) struct EntityMap {
    pub(crate) entities: HashMap<EntityId, Option<Box<dyn Any>>>,
    pub(crate) ref_counts: Arc<RwLock<EntityRefCounts>>,
    pub(crate) next_id: AtomicU64,
}

pub(crate) struct Lease<T> {
    pub(crate) entity: Option<Box<dyn Any>>,
    pub(crate) id: EntityId,
    _marker: PhantomData<T>,
}

impl EntityMap {
    pub(crate) fn new() -> Self {
        EntityMap {
            entities: HashMap::new(),
            ref_counts: Arc::new(RwLock::new(EntityRefCounts {
                counts: HashMap::new(),
                dropped_entity_ids: Vec::new(),
            })),
            next_id: AtomicU64::new(1),
        }
    }

    pub(crate) fn reserve<T: 'static>(&self) -> Entity<T> {
        let entity_id = EntityId(self.next_id.fetch_add(1, SeqCst));
        self.ref_counts.write().counts.insert(entity_id, AtomicUsize::new(1));
        Entity {
            any_entity: AnyEntity {
                entity_id,
                entity_type: TypeId::of::<T>(),
                entity_map: Arc::downgrade(&self.ref_counts),
            },
            entity_type: PhantomData,
        }
    }

    pub(crate) fn insert<T: 'static>(&mut self, entity: &Entity<T>, state: T) {
        self.entities.insert(entity.entity_id(), Some(Box::new(state)));
    }

    #[track_caller]
    pub(crate) fn lease<T: 'static>(&mut self, entity: &Entity<T>) -> Lease<T> {
        let id = entity.entity_id();
        let state = self
            .entities
            .get_mut(&id)
            .unwrap_or_else(|| missing_entity_panic::<T>(id))
            .take()
            .unwrap_or_else(|| double_lease_panic::<T>("update"));
        Lease { entity: Some(state), id, _marker: PhantomData }
    }

    pub(crate) fn end_lease<T>(&mut self, mut lease: Lease<T>) {
        if let Some(slot) = self.entities.get_mut(&lease.id) {
            *slot = lease.entity.take();
        }
    }

    #[track_caller]
    pub(crate) fn read<T: 'static>(&self, entity: &Entity<T>) -> &T {
        let id = entity.entity_id();
        self.entities
            .get(&id)
            .unwrap_or_else(|| missing_entity_panic::<T>(id))
            .as_ref()
            .unwrap_or_else(|| double_lease_panic::<T>("read"))
            .downcast_ref::<T>()
            .expect("entity state type")
    }

    pub(crate) fn take_dropped(&mut self) -> Vec<(EntityId, Box<dyn Any>)> {
        let mut ref_counts = self.ref_counts.write();
        let dropped = std::mem::take(&mut ref_counts.dropped_entity_ids);
        dropped
            .into_iter()
            .filter_map(|id| {
                let count = ref_counts.counts.remove(&id)?;
                debug_assert_eq!(count.load(SeqCst), 0, "dropped entity {id} still has handles");
                self.entities.remove(&id).flatten().map(|state| (id, state))
            })
            .collect()
    }
}

#[track_caller]
fn missing_entity_panic<T>(id: EntityId) -> ! {
    panic!("{} {id} was released or is still being built", std::any::type_name::<T>())
}

#[track_caller]
fn double_lease_panic<T>(operation: &str) -> ! {
    panic!(
        "cannot {operation} {} while it is already being updated (a re-entrant update of the same entity)",
        std::any::type_name::<T>()
    )
}

impl<T: 'static> Lease<T> {
    pub(crate) fn state_mut(&mut self) -> &mut T {
        self.entity.as_mut().and_then(|s| s.downcast_mut::<T>()).expect("entity state type")
    }
}

/// A strong, type-erased entity handle.
pub struct AnyEntity {
    pub(crate) entity_id: EntityId,
    pub(crate) entity_type: TypeId,
    pub(crate) entity_map: Weak<RwLock<EntityRefCounts>>,
}

impl AnyEntity {
    /// The entity id.
    pub fn entity_id(&self) -> EntityId {
        self.entity_id
    }

    /// The state's type id.
    pub fn entity_type(&self) -> TypeId {
        self.entity_type
    }

    /// A weak handle to the same entity.
    pub fn downgrade(&self) -> AnyWeakEntity {
        AnyWeakEntity {
            entity_id: self.entity_id,
            entity_type: self.entity_type,
            entity_ref_counts: self.entity_map.clone(),
        }
    }

    /// The typed handle, if the state is a `T`.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, AnyEntity> {
        if TypeId::of::<T>() == self.entity_type {
            Ok(Entity { any_entity: self, entity_type: PhantomData })
        } else {
            Err(self)
        }
    }
}

impl Clone for AnyEntity {
    fn clone(&self) -> Self {
        if let Some(ref_counts) = self.entity_map.upgrade() {
            let ref_counts = ref_counts.read();
            let count = ref_counts.counts.get(&self.entity_id).expect("cloned a released entity handle");
            assert_ne!(count.fetch_add(1, SeqCst), 0, "cloned a released entity handle");
        }
        AnyEntity {
            entity_id: self.entity_id,
            entity_type: self.entity_type,
            entity_map: self.entity_map.clone(),
        }
    }
}

impl Drop for AnyEntity {
    fn drop(&mut self) {
        let Some(ref_counts) = self.entity_map.upgrade() else { return };
        let ref_counts = ref_counts.upgradable_read();
        let Some(count) = ref_counts.counts.get(&self.entity_id) else { return };
        let previous = count.fetch_sub(1, SeqCst);
        assert_ne!(previous, 0, "over-released an entity handle");
        if previous == 1 {
            parking_lot::RwLockUpgradableReadGuard::upgrade(ref_counts)
                .dropped_entity_ids
                .push(self.entity_id);
        }
    }
}

/// A strong handle to an entity of type `T`.
pub struct Entity<T> {
    pub(crate) any_entity: AnyEntity,
    pub(crate) entity_type: PhantomData<fn(T) -> T>,
}

impl<T: 'static> Entity<T> {
    /// The entity id.
    pub fn entity_id(&self) -> EntityId {
        self.any_entity.entity_id
    }

    /// A weak handle.
    pub fn downgrade(&self) -> WeakEntity<T> {
        WeakEntity { any_entity: self.any_entity.downgrade(), entity_type: PhantomData }
    }

    /// Erases the type.
    pub fn into_any(self) -> AnyEntity {
        self.any_entity
    }

    /// Reads the state.
    pub fn read<'a>(&self, cx: &'a App) -> &'a T {
        cx.entities.read(self)
    }

    /// Reads the state through a closure.
    pub fn read_with<R, C: AppContext>(&self, cx: &C, f: impl FnOnce(&T, &App) -> R) -> C::Result<R> {
        cx.read_entity(self, f)
    }

    /// Updates the state (leased out of the map for the call).
    pub fn update<R, C: AppContext>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut T, &mut Context<T>) -> R,
    ) -> C::Result<R> {
        cx.update_entity(self, update)
    }
}

impl<T> Clone for Entity<T> {
    fn clone(&self) -> Self {
        Entity { any_entity: self.any_entity.clone(), entity_type: PhantomData }
    }
}

macro_rules! impl_entity_id_traits {
    ($($ty:ident $(<$g:ident>)? => |$s:ident| $id:expr),+ $(,)?) => {$(
        impl $(<$g>)? PartialEq for $ty $(<$g>)? {
            fn eq(&self, other: &Self) -> bool {
                let $s = self;
                let a = $id;
                let $s = other;
                a == $id
            }
        }
        impl $(<$g>)? Eq for $ty $(<$g>)? {}
        impl $(<$g>)? Hash for $ty $(<$g>)? {
            fn hash<H: Hasher>(&self, state: &mut H) {
                let $s = self;
                $id.hash(state);
            }
        }
        impl $(<$g>)? fmt::Debug for $ty $(<$g>)? {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let $s = self;
                f.debug_struct(stringify!($ty)).field("entity_id", &$id).finish()
            }
        }
    )+};
}

impl_entity_id_traits!(
    AnyEntity => |s| s.entity_id,
    Entity<T> => |s| s.any_entity.entity_id,
);

/// A weak, type-erased entity handle.
#[derive(Clone)]
pub struct AnyWeakEntity {
    pub(crate) entity_id: EntityId,
    pub(crate) entity_type: TypeId,
    pub(crate) entity_ref_counts: Weak<RwLock<EntityRefCounts>>,
}

impl AnyWeakEntity {
    /// The entity id.
    pub fn entity_id(&self) -> EntityId {
        self.entity_id
    }

    /// A strong handle, if the entity is still alive.
    pub fn upgrade(&self) -> Option<AnyEntity> {
        let ref_counts = self.entity_ref_counts.upgrade()?;
        let counts = ref_counts.read();
        let count = counts.counts.get(&self.entity_id)?;
        let mut current = count.load(SeqCst);
        loop {
            if current == 0 {
                return None;
            }
            match count.compare_exchange_weak(current, current + 1, SeqCst, SeqCst) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        drop(counts);
        Some(AnyEntity {
            entity_id: self.entity_id,
            entity_type: self.entity_type,
            entity_map: self.entity_ref_counts.clone(),
        })
    }
}

/// A weak handle to an entity of type `T`: what `cx.spawn` hands its future.
pub struct WeakEntity<T> {
    pub(crate) any_entity: AnyWeakEntity,
    pub(crate) entity_type: PhantomData<fn(T) -> T>,
}

impl<T: 'static> WeakEntity<T> {
    /// The entity id.
    pub fn entity_id(&self) -> EntityId {
        self.any_entity.entity_id
    }

    /// A strong handle, if the entity is still alive.
    pub fn upgrade(&self) -> Option<Entity<T>> {
        self.any_entity.upgrade().map(|any_entity| Entity { any_entity, entity_type: PhantomData })
    }

    /// Updates the entity if it is alive; `Err` when released (or when the app is gone).
    pub fn update<C: AppContext, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut T, &mut Context<T>) -> R,
    ) -> anyhow::Result<R>
    where
        anyhow::Result<C::Result<R>>: Flatten<R>,
    {
        let this = self.upgrade().ok_or_else(|| anyhow::anyhow!("entity released"))?;
        Flatten::flatten(Ok(cx.update_entity(&this, update)))
    }

    /// Reads the entity if it is alive.
    pub fn read_with<C: AppContext, R>(&self, cx: &C, read: impl FnOnce(&T, &App) -> R) -> anyhow::Result<R>
    where
        anyhow::Result<C::Result<R>>: Flatten<R>,
    {
        let this = self.upgrade().ok_or_else(|| anyhow::anyhow!("entity released"))?;
        Flatten::flatten(Ok(cx.read_entity(&this, read)))
    }
}

impl<T> Clone for WeakEntity<T> {
    fn clone(&self) -> Self {
        WeakEntity { any_entity: self.any_entity.clone(), entity_type: PhantomData }
    }
}

/// Flattens `Result<Result<T>>` and `Result<T>` to `Result<T>` (GPUI's `Flatten`).
pub trait Flatten<T> {
    /// Flattens.
    fn flatten(self) -> anyhow::Result<T>;
}

impl<T> Flatten<T> for anyhow::Result<anyhow::Result<T>> {
    fn flatten(self) -> anyhow::Result<T> {
        self?
    }
}

impl<T> Flatten<T> for anyhow::Result<T> {
    fn flatten(self) -> anyhow::Result<T> {
        self
    }
}
