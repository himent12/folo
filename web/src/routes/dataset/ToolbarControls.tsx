/** Dataset toolbar controls: `ClassPicker` listbox, `ClassFilterStrip` chips, and phone `DisplayMenu` popover. */
import Check from '$icons/check';
import ChevronDown from '$icons/chevron-down';
import SlidersHorizontal from '$icons/sliders-horizontal';
import { computed, createUniqueId, css, defaults, effect, For, Index, onCleanup, signal, tick } from 'fw';
import { classInk, classStroke } from '$lib/design/classInk';
import { compact } from '$lib/format';
import { fadeScroll } from '$lib/ui/fadeScroll';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';
import type { Density } from '$lib/ui/TileGrid';
import { swatchStyle } from './health';

// ---------- ClassFilterStrip ----------
export interface ClassFilterStripProps {
  classes: readonly string[];
  counts: readonly number[];
  value: number | undefined;
  onchange: (cls: number | undefined) => void;
  limit?: number;
}
export interface RankedClassChip { cls: number; name: string; count: number; pctOfMax: number; sharePct: number; }

/** Sorts classes by descending box count (tie-broken by index) and slices for the strip, pinning any active class. */
export function rankedClassChips(
  classes: readonly string[], counts: readonly number[], active: number | undefined, expanded: boolean, limit = 8,
): { visible: RankedClassChip[]; hiddenCount: number; totalBoxes: number } {
  const n = Math.min(classes.length, counts.length);
  if (n === 0) return { visible: [], hiddenCount: 0, totalBoxes: 0 };
  let totalBoxes = 0, maxCount = 0;
  const all = Array.from({ length: n }, (_, cls) => {
    const c = Math.max(0, counts[cls] ?? 0);
    totalBoxes += c;
    if (c > maxCount) maxCount = c;
    return { cls, name: classes[cls] ?? `class ${cls}`, count: c };
  }).sort((a, b) => b.count - a.count || a.cls - b.cls);
  const denom = Math.max(1, maxCount);
  const mapped: RankedClassChip[] = all.map((item) => ({
    ...item,
    pctOfMax: item.count > 0 ? Math.max(4, (item.count / denom) * 100) : 0,
    sharePct: totalBoxes > 0 ? (item.count / totalBoxes) * 100 : 0,
  }));
  if (expanded || mapped.length <= limit) return { visible: mapped, hiddenCount: 0, totalBoxes };
  const head = mapped.slice(0, limit);
  if (active !== undefined && !head.some((x) => x.cls === active)) {
    const pinned = mapped.find((x) => x.cls === active);
    if (pinned) head.push(pinned);
  }
  return { visible: head, hiddenCount: mapped.length - head.length, totalBoxes };
}

export function ClassFilterStrip(props: ClassFilterStripProps) {
  const expanded = signal(false);
  const limit = () => props.limit ?? 8;
  const ranked = computed(() => rankedClassChips(props.classes, props.counts, props.value, expanded.get(), limit()));

  return (
    <div class="class-strip" role="group" aria-label="Filter by class distribution" data-scrolls use:fadeScroll>
      <For each={ranked.get().visible} key={(item) => item.cls}>
        {(item) => {
          const active = () => props.value === item().cls;
          const absent = () => item().count === 0;
          return (
            <button type="button" class="chip" class:absent={absent()} class:active={active()} aria-pressed={active()} onclick={() => props.onchange(active() ? undefined : item().cls)}>
              <span class="chip-top">
                <span class="sw" style={swatchStyle(item().cls, absent())} aria-hidden="true"></span>
                <span class="cname truncate">{item().name}</span>
                <span class="ccount num">
                  {compact(item().count)}
                  <span class="sr-only"> {item().count === 1 ? 'box' : 'boxes'}, {item().sharePct.toFixed(1)}%</span>
                </span>
              </span>
              <span class="bar-track" aria-hidden="true">
                <span class="bar-fill" style:width={`${item().pctOfMax}%`} style:background={classStroke(item().cls)}></span>
              </span>
            </button>
          );
        }}
      </For>
      {ranked.get().hiddenCount > 0 || (expanded.get() && Math.min(props.classes.length, props.counts.length) > limit()) ? (
        <button type="button" class="more-btn" aria-expanded={expanded.get()} onclick={() => expanded.set((v) => !v)}>
          {expanded.get() ? 'Show fewer' : `+${ranked.get().hiddenCount} more`}
        </button>
      ) : null}
    </div>
  );
}

// ---------- ClassPicker ----------
export interface ClassPickerProps {
  classes: readonly string[];
  counts?: readonly number[];
  value: number | undefined;
  onchange: (cls: number | undefined) => void;
  block?: boolean;
}

export function ClassPicker(props: ClassPickerProps) {
  const p = defaults(props, { block: false });
  const uid = createUniqueId();
  const open = signal(false);
  const root = signal<HTMLElement>();
  const list = signal<HTMLElement>();
  const options = () => [...(list.get()?.querySelectorAll<HTMLElement>('[role="option"]') ?? [])];
  let alive = true, typed = '', typedAt = 0;
  onCleanup(() => (alive = false));

  async function show() {
    typed = '';
    open.set(true);
    await tick();
    if (alive && open.peek()) (list.get()?.querySelector<HTMLElement>('[aria-selected="true"]') ?? options()[0])?.focus();
  }
  function hide(refocus = true) {
    open.set(false);
    if (refocus) root.get()?.querySelector<HTMLElement>('.trigger')?.focus();
  }
  function pick(cls: number | undefined) { hide(); if (cls !== p.value) p.onchange(cls); }
  function ontrigger(e: KeyboardEvent) {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    if (!open.peek()) return void show();
    const all = options();
    (e.key === 'ArrowDown' ? all[0] : all.at(-1))?.focus();
  }

  function typeAhead(key: string, from: number): HTMLElement | undefined {
    const now = Date.now();
    typed = now - typedAt > 1000 ? key : typed + key;
    typedAt = now;
    const q = typed.toLowerCase(), again = [...q].every((ch) => ch === q[0]);
    const all = options(), start = q.length > 1 && !again ? from : from + 1, needle = again ? q[0]! : q;
    for (let k = 0; k < all.length; k++) {
      const o = all[(start + k) % all.length]!;
      if ((o.querySelector('.name')?.textContent ?? '').trim().toLowerCase().startsWith(needle)) return o;
    }
    return undefined;
  }

  function onkeydown(e: KeyboardEvent) {
    const all = options(), i = all.indexOf(document.activeElement as HTMLElement);
    if (e.key.length === 1 && e.key !== ' ' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.isComposing) {
      e.preventDefault();
      typeAhead(e.key, Math.max(0, i))?.focus();
    } else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); hide(); }
    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); all[Math.max(0, Math.min(all.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))]?.focus(); }
    else if (e.key === 'Home' || e.key === 'End') { e.preventDefault(); all[e.key === 'Home' ? 0 : all.length - 1]?.focus(); }
    else if (e.key === 'Tab') hide(false);
  }

  effect(() => {
    if (!open.get()) return;
    const away = (e: PointerEvent) => { const r = root.get(); if (r && !r.contains(e.target as Node)) hide(false); };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return;
      const r = root.get(), top = [...document.querySelectorAll('dialog[open]')].at(-1);
      if (top && (!r || !top.contains(r))) return;
      e.preventDefault(); e.stopPropagation(); hide(true);
    };
    document.addEventListener('pointerdown', away);
    document.addEventListener('keydown', onEsc);
    return () => { document.removeEventListener('pointerdown', away); document.removeEventListener('keydown', onEsc); };
  });

  return (
    <div class="picker" class:block={p.block} ref={root} onfocusout={(e) => { const r = root.get(); if (open.get() && e.relatedTarget instanceof Node && r && !r.contains(e.relatedTarget)) hide(false); }}>
      <button
        type="button" class="trigger" class:active={p.value !== undefined}
        aria-haspopup="listbox" aria-expanded={open.get()} aria-controls={`${uid}-list`}
        aria-label={`Filter by class: ${p.value === undefined ? 'all classes' : p.classes[p.value]}`}
        onclick={() => (open.get() ? hide() : show())} onkeydown={ontrigger}
      >
        {p.value !== undefined ? (
          <><span class="sw" style:background={classInk(p.value)} aria-hidden="true"></span><span class="truncate">{p.classes[p.value]}</span></>
        ) : <span class="truncate">All classes</span>}
        <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
      </button>
      {open.get() ? (
        <div class="list" id={`${uid}-list`} role="listbox" aria-label="Classes" ref={list} onkeydown={onkeydown}>
          <button type="button" role="option" tabindex={-1} aria-selected={p.value === undefined} onclick={() => pick(undefined)}>
            <span class="check">{p.value === undefined ? <Check size={14} strokeWidth={2} /> : null}</span>
            <span class="name">All classes</span>
            {p.counts ? <span class="n" aria-hidden="true">boxes</span> : null}
          </button>
          <Index each={p.classes}>
            {(c, i) => (
              <button type="button" role="option" tabindex={-1} aria-selected={p.value === i} class:absent={p.counts?.[i] === 0} onclick={() => pick(i)}>
                <span class="check">{p.value === i ? <Check size={14} strokeWidth={2} /> : null}</span>
                <span class="sw" style={swatchStyle(i, p.counts?.[i] === 0)} aria-hidden="true"></span>
                <span class="name truncate" title={c()}>{c()}</span>
                {p.counts ? <span class="n num">{compact(p.counts[i])}<span class="sr-only"> {p.counts[i] === 1 ? 'box' : 'boxes'}</span></span> : null}
              </button>
            )}
          </Index>
        </div>
      ) : null}
    </div>
  );
}

// ---------- DisplayMenu ----------
export interface DisplayMenuProps {
  boxes: boolean;
  density: Density;
  onboxes: (on: boolean) => void;
  ondensity: (d: Density) => void;
}
const SIZES: { value: Density; label: string }[] = [{ value: 's', label: 'S' }, { value: 'm', label: 'M' }, { value: 'l', label: 'L' }];

export function DisplayMenu(props: DisplayMenuProps) {
  const uid = createUniqueId();
  const open = signal(false);
  const root = signal<HTMLElement>();
  const pop = signal<HTMLElement>();

  async function show() { open.set(true); await tick(); pop.get()?.querySelector<HTMLElement>('input, button')?.focus(); }
  function hide(refocus = true) { open.set(false); if (refocus) root.get()?.querySelector<HTMLElement>('.trigger')?.focus(); }
  function onkeydown(e: KeyboardEvent) { if (open.peek() && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); hide(); } }

  effect(() => {
    if (!open.get()) return;
    const away = (e: PointerEvent) => { const r = root.get(); if (r && !r.contains(e.target as Node)) hide(false); };
    document.addEventListener('pointerdown', away);
    return () => document.removeEventListener('pointerdown', away);
  });

  return (
    <div class="display" ref={root} onkeydown={onkeydown} onfocusout={(e) => { const r = root.get(); if (open.get() && !(r && e.relatedTarget instanceof Node && r.contains(e.relatedTarget))) hide(false); }}>
      <button type="button" class="trigger" aria-label="Display options" title="Display options" aria-haspopup="dialog" aria-expanded={open.get()} aria-controls={`${uid}-pop`} onclick={() => (open.get() ? hide() : show())}>
        <SlidersHorizontal size={14} strokeWidth={1.75} aria-hidden="true" />
      </button>
      {open.get() ? (
        <div class="pop" id={`${uid}-pop`} role="dialog" tabindex={-1} aria-label="Display options" ref={pop}>
          <Switch label="Boxes" hint="Draw the labelled boxes" checked={props.boxes} onchange={props.onboxes} />
          <div class="dm-row">
            <span class="dm-label">Thumbnail size</span>
            <Segmented label="Thumbnail size" size="sm" options={SIZES} value={props.density} onchange={props.ondensity} />
          </div>
        </div>
      ) : null}
    </div>
  );
}

css`
  /* ClassFilterStrip */
  .class-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; }
  .class-strip:focus-visible, .chip:focus-visible, .more-btn:focus-visible { outline-offset: -2px; }
  .chip { position: relative; display: inline-flex; flex-direction: column; justify-content: center; gap: 4px; min-width: 0; max-width: 180px; padding: 4px var(--space-2) 6px; border-radius: var(--radius-md); border: 1px solid var(--line-subtle); background: var(--bg-panel); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); text-align: left; overflow: hidden; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  @media (hover: hover) {
    .chip:hover { border-color: var(--line-strong); background: var(--bg-hover); color: var(--text-primary); }
    .more-btn:hover { border-color: var(--line-strong); color: var(--text-primary); }
  }
  .chip.absent { color: var(--text-tertiary); }
  .chip.active { border-color: var(--text-tertiary); background: var(--bg-active); color: var(--text-primary); }
  .chip-top { display: inline-flex; align-items: center; gap: 6px; min-width: 0; width: 100%; }
  .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  .cname { min-width: 0; font-weight: var(--weight-medium); }
  .ccount { flex-shrink: 0; margin-left: auto; color: var(--text-tertiary); }
  .chip.active .ccount { color: var(--text-secondary); }
  .bar-track { position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: var(--bg-active); }
  .bar-fill { display: block; height: 100%; opacity: 0.9; }
  .chip.active .bar-fill { opacity: 1; }
  .more-btn { display: inline-flex; align-items: center; height: 28px; padding: 0 var(--space-2); border-radius: var(--radius-md); border: 1px dashed var(--line-default); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; flex-shrink: 0; transition: border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  @media (pointer: coarse) { .chip, .more-btn { min-height: 44px; } }
  @media (max-width: 767px) {
    .class-strip { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; margin-inline: calc(var(--space-4) * -1); padding: 2px var(--space-4); }
    .class-strip:global([data-fade='end']) { mask-image: linear-gradient(90deg, #000 calc(100% - 48px), transparent); }
    .class-strip:global([data-fade='start']) { mask-image: linear-gradient(90deg, transparent, #000 48px); }
    .class-strip:global([data-fade='both']) { mask-image: linear-gradient(90deg, transparent, #000 48px, #000 calc(100% - 48px), transparent); }
    .chip { flex-shrink: 0; }
  }
  /* ClassPicker */
  .picker { position: relative; display: inline-flex; min-width: 0; }
  .picker .trigger { display: inline-flex; align-items: center; gap: 6px; max-width: 220px; height: var(--control-sm); padding: 0 6px 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-default); color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); white-space: nowrap; transition: border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .picker .trigger:hover, .picker .trigger[aria-expanded='true'] { color: var(--text-primary); border-color: var(--line-strong); }
  .picker .trigger.active { color: var(--text-primary); border-color: var(--text-tertiary); }
  .picker .trigger :global(svg) { flex-shrink: 0; color: var(--text-tertiary); }
  .list { position: absolute; top: calc(100% + 4px); left: 0; z-index: var(--z-overlay); min-width: min(240px, calc(100vw - 32px)); max-width: min(360px, calc(100vw - 32px)); max-height: 320px; overflow-y: auto; padding: var(--space-1); background: var(--bg-overlay); border: 1px solid var(--line-default); border-radius: var(--radius-lg); box-shadow: var(--shadow-md); display: grid; animation: in var(--dur-fast) var(--ease-out); }
  [role='option'] { min-width: 0; display: flex; align-items: center; gap: var(--space-2); height: 28px; padding: 0 var(--space-2); border-radius: var(--radius-md); color: var(--text-primary); font-size: var(--type-sm-size); text-align: left; }
  [role='option']:hover { background: var(--bg-hover); }
  [role='option']:focus-visible { background: var(--bg-hover); outline: var(--size-focus-ring) solid var(--focus); outline-offset: -2px; }
  .check { display: grid; place-items: center; width: 14px; flex-shrink: 0; color: var(--text-primary); }
  .picker .absent, .n { color: var(--text-tertiary); }
  .name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .picker.block { display: flex; }
  .picker.block .trigger { flex: 1; max-width: none; padding: 0 var(--space-2); background: var(--bg-raised); border-color: var(--line-control); color: var(--text-primary); font-weight: var(--weight-regular); }
  .picker.block .trigger:hover, .picker.block .trigger[aria-expanded='true'] { border-color: var(--line-control-hover); }
  .picker.block .trigger :global(svg) { margin-left: auto; }
  @media (pointer: coarse) {
    .picker .trigger, [role='option'] { height: 44px; }
    .picker.block .trigger { font-size: var(--type-lg-size); }
  }
  /* DisplayMenu */
  .display { position: relative; display: inline-flex; flex-shrink: 0; }
  .display .trigger { display: grid; place-items: center; width: var(--control-sm); height: var(--control-sm); border-radius: var(--radius-sm); border: 1px solid var(--line-default); color: var(--text-secondary); transition: border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .display .trigger:hover, .display .trigger[aria-expanded='true'] { color: var(--text-primary); border-color: var(--line-strong); }
  @media (pointer: coarse) { .display .trigger { width: 44px; height: 44px; } }
  .pop { position: absolute; top: calc(100% + 4px); right: 0; z-index: var(--z-overlay); width: min(280px, calc(100vw - 32px)); padding: var(--space-3) var(--space-4); background: var(--bg-overlay); border: 1px solid var(--line-default); border-radius: var(--radius-lg); box-shadow: var(--shadow-md); display: grid; gap: var(--space-3); animation: in var(--dur-fast) var(--ease-out); }
  .dm-row { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); }
  .dm-label { color: var(--text-primary); }
  @keyframes in { from { opacity: 0; transform: translateY(-2px); } }
`;
