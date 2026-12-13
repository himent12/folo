//! Two-generation bind-group cache keyed by `(layout, uniform chunk, storage buffers)` with exact retirement
//! when pool buffers are evicted or trimmed.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// Bind groups per generation (the cache holds at most `2 * GENERATION`).
pub(crate) const GENERATION: usize = 4096;

/// Fast FxHash-style hasher for internal handle keys.
#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);

impl Fx {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.add(u64::from_le_bytes(*w));
        }
        if !rest.is_empty() {
            let mut w = [0; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(w));
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.add(n as u64);
    }
    fn write_i32(&mut self, n: i32) {
        self.add(n as u32 as u64);
    }
    fn write_u32(&mut self, n: u32) {
        self.add(n as u64);
    }
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }

    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

pub(crate) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub(crate) type FxMap<V> = FxHashMap<u64, V>;
pub(crate) type FxSet = HashSet<u64, BuildHasherDefault<Fx>>;

/// Stable identity hash of a handle or key.
pub(crate) fn id_of(h: &impl Hash) -> u64 {
    let mut s = Fx::default();
    h.hash(&mut s);
    s.finish()
}

struct Entry {
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    buffers: Vec<wgpu::Buffer>,
    ids: Vec<u64>,
    bind: wgpu::BindGroup,
}

impl Entry {
    fn matches(
        &self,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        buffers: &[&wgpu::Buffer],
    ) -> bool {
        self.layout == *layout
            && self.uniform == *uniform
            && self.buffers.len() == buffers.len()
            && self.buffers.iter().zip(buffers).all(|(a, b)| a == *b)
    }
}

#[derive(Default)]
pub(crate) struct BindCache {
    cur: FxMap<Entry>,
    old: FxMap<Entry>,
    users: FxMap<FxSet>,
    seen: FxSet,
    pub(crate) off: bool,
}

impl BindCache {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_get<R>(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        buffers: &[&wgpu::Buffer],
        cacheable: impl FnOnce(&[&wgpu::Buffer], &[u64]) -> bool,
        created: &mut bool,
        f: impl FnOnce(&wgpu::BindGroup) -> R,
    ) -> R {
        if self.off {
            *created = true;
            return f(&create(device, layout, uniform, buffers));
        }
        let key = key(layout, uniform, buffers);
        if let Some(e) = self.cur.get(&key)
            && e.matches(layout, uniform, buffers)
        {
            return f(&e.bind);
        }
        if self.old.get(&key).is_some_and(|e| e.matches(layout, uniform, buffers)) {
            let e = self.old.remove(&key).expect("checked");
            self.roll();
            let slot = self.cur.entry(key).insert_entry(e);
            return f(&slot.get().bind);
        }
        *created = true;
        let bind = create(device, layout, uniform, buffers);
        if self.seen.len() >= 2 * GENERATION {
            self.seen.clear();
        }
        if self.seen.insert(key) {
            return f(&bind);
        }
        self.seen.remove(&key);
        let ids: Vec<u64> = if buffers.len() <= INLINE_ENTRIES {
            let mut stack = [0u64; INLINE_ENTRIES];
            for (slot, b) in stack.iter_mut().zip(buffers) {
                *slot = id_of(*b);
            }
            let slice = &stack[..buffers.len()];
            if !cacheable(buffers, slice) {
                return f(&bind);
            }
            slice.to_vec()
        } else {
            let ids: Vec<u64> = buffers.iter().map(|b| id_of(*b)).collect();
            if !cacheable(buffers, &ids) {
                return f(&bind);
            }
            ids
        };
        if let Some(e) = self.cur.remove(&key).or_else(|| self.old.remove(&key)) {
            self.unindex(key, &e.ids);
        }
        self.roll();
        for &id in &ids {
            self.users.entry(id).or_default().insert(key);
        }
        let slot = self.cur.entry(key).insert_entry(Entry {
            layout: layout.clone(),
            uniform: uniform.clone(),
            buffers: buffers.iter().map(|&b| b.clone()).collect(),
            ids,
            bind,
        });
        f(&slot.get().bind)
    }

    #[cfg(test)]
    pub(crate) fn get(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        buffers: &[&wgpu::Buffer],
        cacheable: impl FnOnce(&[&wgpu::Buffer], &[u64]) -> bool,
        created: &mut bool,
    ) {
        self.with_get(device, layout, uniform, buffers, cacheable, created, |_| ());
    }

    fn roll(&mut self) {
        if self.cur.len() < GENERATION {
            return;
        }
        for (k, e) in std::mem::replace(&mut self.old, std::mem::take(&mut self.cur)) {
            self.unindex(k, &e.ids);
        }
    }

    fn unindex(&mut self, key: u64, ids: &[u64]) {
        for id in ids {
            if let Some(keys) = self.users.get_mut(id) {
                keys.remove(&key);
                if keys.is_empty() {
                    self.users.remove(id);
                }
            }
        }
    }

    pub(crate) fn retire(&mut self, ids: &FxSet) {
        for id in ids {
            let Some(keys) = self.users.remove(id) else { continue };
            for k in keys {
                if let Some(e) = self.cur.remove(&k).or_else(|| self.old.remove(&k)) {
                    self.unindex(k, &e.ids);
                }
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.cur.clear();
        self.old.clear();
        self.users.clear();
        self.seen.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.cur.len() + self.old.len()
    }

    #[cfg(test)]
    pub(crate) fn index_size(&self) -> (usize, usize) {
        (self.users.len(), self.users.values().map(HashSet::len).sum())
    }

    #[cfg(test)]
    pub(crate) fn holds(
        &self,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        buffers: &[&wgpu::Buffer],
    ) -> Option<bool> {
        let key = key(layout, uniform, buffers);
        let found = |m: &FxMap<Entry>| m.get(&key).is_some_and(|e| e.matches(layout, uniform, buffers));
        if found(&self.cur) {
            Some(true)
        } else if found(&self.old) {
            Some(false)
        } else {
            None
        }
    }
}

fn key(layout: &wgpu::BindGroupLayout, uniform: &wgpu::Buffer, buffers: &[&wgpu::Buffer]) -> u64 {
    let mut s = Fx::default();
    layout.hash(&mut s);
    uniform.hash(&mut s);
    buffers.hash(&mut s);
    s.finish()
}

const INLINE_ENTRIES: usize = 24;

pub(super) fn create_with<'a>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    count: usize,
    mut entry: impl FnMut(usize) -> wgpu::BindingResource<'a>,
) -> wgpu::BindGroup {
    let uniform_entry = || wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform,
            offset: 0,
            size: wgpu::BufferSize::new(crate::pipeline::UNIFORM_SLOT),
        }),
    };
    let n = count + 1;
    if n <= INLINE_ENTRIES {
        let entries: [wgpu::BindGroupEntry<'_>; INLINE_ENTRIES] = std::array::from_fn(|i| {
            if i == 0 || i > count {
                uniform_entry()
            } else {
                wgpu::BindGroupEntry { binding: i as u32, resource: entry(i - 1) }
            }
        });
        return device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries[..n],
        });
    }
    let mut entries = Vec::with_capacity(n);
    entries.push(uniform_entry());
    entries.extend((0..count).map(|i| wgpu::BindGroupEntry { binding: i as u32 + 1, resource: entry(i) }));
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

pub(super) fn create(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    create_with(device, layout, uniform, buffers.len(), |i| buffers[i].as_entire_binding())
}
