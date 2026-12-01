// Syncs a benchmark page's Add Entry dialog open/kind state with `?add=model|agent|external`.
import { computed, effect, signal, untrack } from 'fw';
import { router } from '$lib/router';
import type { EntryKind } from './AddEntryDialog';

const parseKind = (p: string | null): EntryKind => (p === 'agent' || p === 'external' ? p : 'model');

export function useAddQuery(clearAdd: () => void, canClose: () => boolean = () => true) {
  const addParam = computed(() => (router.route.name === 'benchmark' ? router.route.query.get('add') : null));
  const first = untrack(() => addParam.get());
  const addOpen = signal(first !== null);
  const addKind = signal<EntryKind>(parseKind(first));
  let openedFromUrl = first !== null;

  function openAdd(kind: EntryKind = 'model', fromUrl = false) {
    openedFromUrl = fromUrl;
    addKind.set(kind);
    addOpen.set(true);
  }

  effect(() => {
    const p = addParam.get();
    if (p !== null) untrack(() => openAdd(parseKind(p), true));
    else if (openedFromUrl && untrack(() => addOpen.get()) && untrack(canClose)) {
      openedFromUrl = false;
      untrack(() => addOpen.set(false));
    }
  });

  effect(() => {
    if (addOpen.get()) return;
    openedFromUrl = false;
    const r = untrack(() => router.route);
    const loc = untrack(() => router.location);
    if (r.name === 'benchmark' && loc.name === 'benchmark' && r.query.has('add')) untrack(clearAdd);
  });

  return { addOpen, addKind, openAdd };
}
