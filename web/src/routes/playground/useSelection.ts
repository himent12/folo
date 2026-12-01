// Detection box selection, table row focus navigation, narrow threshold sheet state, and Escape/click-away handling.
import { computed, effect, onWindow, signal, untrack, type MediaQuery, type Signal } from 'fw';
import { nextRowIndex, scrollRowIntoView, type Det } from './viewState';

export interface UseSelectionInput {
  compare: Signal<boolean>;
  inspectSide: Signal<'a' | 'b'>;
  tab: Signal<'detections' | 'classes' | 'json'>;
  tbody: Signal<HTMLTableSectionElement | undefined>;
  keptA: () => Det[];
  keptB: () => Det[];
  pickedA: Signal<Det | null>;
  pickedB: Signal<Det | null>;
  rowsA: () => { b: Det; i: number }[];
  rowsB: () => { b: Det; i: number }[];
  resultA: () => { boxes: Det[]; ms: number } | null;
  resultB: () => { boxes: Det[]; ms: number } | null;
  selectedIdxA: () => number | null;
  selectedIdxB: () => number | null;
  activeIdxA: () => number | null;
  activeIdxB: () => number | null;
  isNarrow: () => boolean;
  pickerOpen: Signal<boolean>;
  sheetShown: () => boolean;
  closeSheet: () => void;
  onpaste: (e: ClipboardEvent) => void;
}

export function usePlaygroundSheet(narrow: MediaQuery, phone: MediaQuery, hasSource: () => boolean) {
  const tablet = computed(() => narrow.current && !phone.current);
  const moreOpen = signal(false);
  const sheetEl = signal<HTMLElement>();
  const moreBtn = signal<HTMLElement>();
  const sheetShown = computed(() => moreOpen.get() && narrow.current && hasSource());
  const sheetTitle = computed(() => (tablet.get() ? 'More settings' : 'Thresholds'));

  effect(() => { if (sheetShown.get()) sheetEl.get()?.focus(); });
  effect(() => { if (!narrow.current) untrack(() => moreOpen.set(false)); });
  effect(() => {
    if (!sheetShown.get() || !tablet.get()) return;
    const away = (e: PointerEvent) => {
      const t = e.target as Node;
      if (!sheetEl.peek()?.contains(t) && !moreBtn.peek()?.contains(t)) moreOpen.set(false);
    };
    document.addEventListener('pointerdown', away);
    return () => document.removeEventListener('pointerdown', away);
  });

  function closeSheet() {
    moreOpen.set(false);
    moreBtn.peek()?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true });
  }
  return { tablet, moreOpen, sheetEl, moreBtn, sheetShown, sheetTitle, closeSheet };
}

export function usePlaygroundSelection(o: UseSelectionInput) {
  const showingB = computed(() => o.compare.get() && o.inspectSide.get() === 'b');
  const tableResult = computed(() => (showingB.get() ? o.resultB() : o.resultA()));
  const tableRows = computed(() => (showingB.get() ? o.rowsB() : o.rowsA()));
  const tableSelectedIdx = computed(() => (showingB.get() ? o.selectedIdxB() : o.selectedIdxA()));
  const tableActiveIdx = computed(() => (showingB.get() ? o.activeIdxB() : o.activeIdxA()));
  const tabRow = computed(() => tableSelectedIdx.get() ?? tableRows.get()[0]?.i ?? null);
  const rowEl = (i: number) => o.tbody.peek()?.querySelector<HTMLTableRowElement>(`tr[data-det="${i}"]`) ?? null;

  function pickFromSide(side: 'a' | 'b', i: number) {
    const b = (side === 'b' ? o.keptB : o.keptA)()[i];
    if (!b) return;
    const needSide = side === 'b' ? o.inspectSide.peek() !== 'b' : o.compare.peek() && o.inspectSide.peek() !== 'a';
    const switched = needSide || o.tab.peek() !== 'detections';
    if (needSide) o.inspectSide.set(side);
    const sig = side === 'b' ? o.pickedB : o.pickedA;
    const next = sig.peek() === b ? null : b;
    sig.set(next);
    if (!next) return;
    if (o.tab.peek() !== 'detections') o.tab.set('detections');
    if (switched) queueMicrotask(() => scrollRowIntoView(rowEl(i), o.isNarrow()));
    else scrollRowIntoView(rowEl(i), o.isNarrow());
  }

  function onrowkey(e: KeyboardEvent, k: number) {
    const list = tableRows.peek();
    const to = nextRowIndex(e.key, k, list.length);
    if (to === null) return;
    e.preventDefault();
    if (list[to]) rowEl(list[to]!.i)?.focus();
  }

  const clearPicked = () => { o.pickedA.set(null); o.pickedB.set(null); };

  onWindow('paste', o.onpaste);
  onWindow('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || e.key !== 'Escape' || o.pickerOpen.peek() || document.querySelector('dialog[open]')) return;
    if (o.sheetShown()) { e.preventDefault(); e.stopPropagation(); o.closeSheet(); }
    else if (o.pickedA.peek() || o.pickedB.peek()) clearPicked();
  });
  onWindow('pointerdown', (e: PointerEvent) => {
    if ((o.pickedA.peek() || o.pickedB.peek()) && !(e.target as Element | null)?.closest?.('[data-det], [data-box], .zoom-hud')) clearPicked();
  });

  return {
    showingB,
    tableResult,
    tableRows,
    tableSelectedIdx,
    tableActiveIdx,
    tabRow,
    pickFromImage: (i: number) => pickFromSide('a', i),
    pickFromImageB: (i: number) => pickFromSide('b', i),
    onrowkey,
  };
}
