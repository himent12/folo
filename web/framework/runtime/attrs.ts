// Element attributes, properties, classes, styles, spreads (`{...props}`), refs, actions (`use:`), and two-way bindings (`bind:`).

/* eslint-disable @typescript-eslint/no-explicit-any */

import { effectNow, onCleanup, renderEffect, runWithOwner, untrack } from './core';
import { DELEGATED, on, setDelegated } from './events';
import { eventOf } from './names';

const UNSET = {};
const XLINK_NS = 'http://www.w3.org/1999/xlink';
const HTML_NS = 'http://www.w3.org/1999/xhtml';
const isXlink = (k: string) => k.startsWith('xlink:');
const isEventKey = (k: string) => k.length > 2 && k[0] === 'o' && k[1] === 'n';

const ALIASES: Record<string, string> = {
  formnovalidate: 'formNoValidate', ismap: 'isMap', nomodule: 'noModule', playsinline: 'playsInline',
  readonly: 'readOnly', defaultvalue: 'defaultValue', defaultchecked: 'defaultChecked', srcobject: 'srcObject',
  novalidate: 'noValidate', allowfullscreen: 'allowFullscreen',
  disablepictureinpicture: 'disablePictureInPicture', disableremoteplayback: 'disableRemotePlayback',
};

const settersCache = new Map<string, Set<string>>();
function setters(el: Element): Set<string> {
  const key = el.getAttribute('is') || el.nodeName;
  let set = settersCache.get(key);
  if (set !== undefined) return set;
  settersCache.set(key, (set = new Set()));
  for (let proto: object | null = el; proto !== null && proto !== Element.prototype; proto = Object.getPrototypeOf(proto)) {
    const desc = Object.getOwnPropertyDescriptors(proto);
    for (const k in desc) if (desc[k]!.set && k !== 'innerHTML' && k !== 'textContent' && k !== 'innerText') set.add(k);
  }
  return set;
}

/** Sets an attribute as Svelte does: `null`/`undefined` remove it; a non-string with a DOM setter is a property. */
export function setAttribute(el: Element, name: string, value: unknown): void {
  if (value == null) {
    if (isXlink(name)) el.removeAttributeNS(XLINK_NS, name.slice(6));
    else el.removeAttribute(name);
  } else if (typeof value !== 'string' && setters(el).has(name)) (el as any)[name] = value;
  else if (isXlink(name)) el.setAttributeNS(XLINK_NS, name, String(value));
  else el.setAttribute(name, value as string);
}

/** Sets a DOM property (`disabled`, `readOnly`, `open`, ...). */
export function setProperty(el: Element, name: string, value: unknown): void { (el as any)[name] = value; }

/** Sets `value` as Svelte does (skips unchanged, `null`/`undefined` → `''`, handles `<progress>` 0). */
export function setValue(el: Element, value: unknown): void {
  const e = el as HTMLInputElement & { __value?: unknown };
  if (e.__value === (e.__value = value ?? undefined) || ((e.value as unknown) === value && (value !== 0 || el.nodeName !== 'PROGRESS'))) return;
  e.value = (value ?? '') as string;
}

/** Sets `checked` as Svelte does (skips unchanged). */
export function setChecked(el: Element, value: unknown): void {
  const e = el as HTMLInputElement & { __checked?: unknown };
  if (e.__checked === (e.__checked = value ?? undefined)) return;
  e.checked = value as boolean;
}

/** Internal: a reactive attribute. */
export function attr(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => { const v = fn(); if (v !== prev) setAttribute(el, name, v); return v; }, UNSET);
}

/** Internal: a reactive DOM property. */
export function prop(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => {
    const v = fn();
    if (v !== prev) {
      if (name === 'value') setValue(el, v);
      else if (name === 'checked') setChecked(el, v);
      else (el as any)[name] = v;
    }
    return v;
  }, UNSET);
}

/** `class` values as Svelte 5 takes them: strings, numbers, arrays, and clsx-style objects. */
export type ClassValue = string | number | bigint | boolean | null | undefined | ClassValue[] | Record<string, unknown>;

/** Joins class values (clsx). */
export function clsx(value: ClassValue): string {
  if (typeof value !== 'object' || value === null) return value == null || typeof value === 'boolean' ? '' : String(value);
  let out = '';
  if (Array.isArray(value)) {
    for (const v of value) { const s = clsx(v); if (s) out = out ? out + ' ' + s : s; }
  } else {
    for (const k in value) if (value[k]) out = out ? out + ' ' + k : k;
  }
  return out;
}

const WS = ' \t\n\r\f \u000b﻿';

/** Svelte's `to_class`: base value + scope class + directive additions/removals. */
export function toClass(value: unknown, scope: string | undefined, directives?: Record<string, unknown>): string | null {
  let c = value == null ? '' : '' + value;
  if (scope) c = c ? c + ' ' + scope : scope;
  if (directives) {
    for (const key of Object.keys(directives)) {
      if (!key) continue;
      if (directives[key]) c = c ? c + ' ' + key : key;
      else if (c.length) {
        const len = key.length;
        for (let a = 0; (a = c.indexOf(key, a)) >= 0; ) {
          const b = a + len;
          if ((a === 0 || WS.includes(c[a - 1]!)) && (b === c.length || WS.includes(c[b]!))) c = (a === 0 ? '' : c.substring(0, a)) + c.substring(b + 1);
          else a = b;
        }
      }
    }
  }
  return c === '' ? null : c;
}

function classUpdater(el: Element, scope: string | undefined) {
  let prevValue: string | undefined, prevDirs: Record<string, unknown> | undefined;
  return (raw: unknown, d: Record<string, unknown> | undefined) => {
    const value = clsx(raw as ClassValue);
    let dropped = false;
    if (prevDirs !== undefined) for (const k in prevDirs) if (d === undefined || !(k in d)) { dropped = true; break; }
    if (value !== prevValue || dropped) {
      const c = toClass(value, scope, d);
      if (c === null) el.removeAttribute('class');
      else if (el.namespaceURI === HTML_NS) (el as HTMLElement).className = c;
      else el.setAttribute('class', c);
    } else if (d !== undefined) {
      for (const k in d) if (prevDirs === undefined || !(k in prevDirs) || !d[k] !== !prevDirs[k]) el.classList.toggle(k, !!d[k]);
    }
    prevValue = value;
    prevDirs = d;
  };
}

/** Internal: a reactive `class` with optional scope class and `class:` directives. */
export function className(el: Element, fn: () => unknown, scope?: string, dirs?: () => Record<string, unknown>): void {
  const apply = classUpdater(el, scope);
  renderEffect(() => apply(fn(), dirs?.()));
}

/** Internal: a `class:name={on}` directive on an element with an otherwise static class. */
export function toggleClass(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => { const on = !!fn(); if (on !== prev) el.classList.toggle(name, on); return on; }, UNSET);
}

/** `style` as a string (`cssText`) or an object of properties (`{ color: 'red', '--x': '2px' }`). */
export type StyleValue = string | null | undefined | false | Record<string, string | number | null | undefined | false>;
type Styles = Record<string, unknown>;
type StyleCached = HTMLElement & { $$style?: unknown };

const kebab = new Map<string, string>();
const cssName = (k: string) =>
  k.charCodeAt(0) === 45 || !/[A-Z]/.test(k) ? k : (kebab.get(k) ?? (kebab.set(k, k.replace(/[A-Z]/g, (m) => '-' + m.toLowerCase())), kebab.get(k)!));
const hasStyleValue = (v: unknown) => v != null && v !== '';
const toCssName = (name: string) => (name[0] !== '-' || name[1] !== '-' ? name.toLowerCase() : name);

function appendStyles(styles: Styles | undefined, important: boolean): string {
  if (!styles) return '';
  const sep = important ? ' !important;' : ';';
  let css = '';
  for (const key of Object.keys(styles)) {
    const value = styles[key];
    if (hasStyleValue(value)) css += ' ' + key + ': ' + value + sep;
  }
  return css;
}

function toStyle(value: unknown, styles?: Styles, important?: Styles): string | null {
  if (!styles && !important) return value == null ? null : String(value);
  let out = '';
  if (value) {
    const text = String(value).replaceAll(/\/\*.*?\*\//g, '').trim();
    const reserved = new Set<string>([
      ...(styles ? Object.keys(styles).map(toCssName) : []),
      ...(important ? Object.keys(important).map(toCssName) : []),
    ]);
    let inStr: false | string = false, inApo = 0, inComment = false, start = 0, nameAt = -1;
    for (let i = 0, len = text.length; i < len; i++) {
      const c = text[i]!;
      if (inComment) { if (c === '/' && text[i - 1] === '*') inComment = false; }
      else if (inStr) { if (inStr === c) inStr = false; }
      else if (c === '/' && text[i + 1] === '*') inComment = true;
      else if (c === '"' || c === "'") inStr = c;
      else if (c === '(') inApo++;
      else if (c === ')') inApo--;
      if (!inComment && inStr === false && inApo === 0) {
        if (c === ':' && nameAt === -1) nameAt = i;
        else if (c === ';' || i === len - 1) {
          if (nameAt !== -1 && !reserved.has(toCssName(text.substring(start, nameAt).trim()))) {
            if (c !== ';') i++;
            out += ' ' + text.substring(start, i).trim() + ';';
          }
          start = i + 1;
          nameAt = -1;
        }
      }
    }
  }
  out = (out + appendStyles(styles, false) + appendStyles(important, true)).trim();
  return out === '' ? null : out;
}

function updateStyles(el: HTMLElement, prev?: Styles, next?: Styles, prevImp?: Styles, nextImp?: Styles): void {
  const s = el.style, hasImp = !!(prevImp || nextImp);
  const drop = (k: string) => { if (!hasStyleValue(next?.[k]) && !hasStyleValue(nextImp?.[k])) s.removeProperty(k); };
  const dropPrev = () => { if (prev) for (const k in prev) if ((hasImp || next === undefined || !(k in next)) && hasStyleValue(prev[k])) drop(k); };
  if (hasImp) {
    dropPrev();
    if (prevImp) for (const k in prevImp) if (hasStyleValue(prevImp[k])) drop(k);
  }
  if (next) for (const k in next) {
    const v = next[k];
    if (hasStyleValue(nextImp?.[k])) continue;
    if (!hasStyleValue(v)) { if (!hasImp && prev?.[k] !== v) drop(k); continue; }
    if (hasStyleValue(prevImp?.[k]) || !hasStyleValue(prev?.[k]) || prev![k] !== v) s.setProperty(k, String(v), undefined);
  }
  if (nextImp) for (const k in nextImp) {
    const v = nextImp[k];
    if (hasStyleValue(v) && (!hasStyleValue(prevImp?.[k]) || prevImp![k] !== v)) s.setProperty(k, String(v), 'important');
  }
  if (!hasImp) dropPrev();
}

/** Svelte's `set_style`: writes `cssText` on first apply or base change, `setProperty` for directive updates. */
export function setStyle(el: Element, value: unknown, prev: Styles | undefined, next: Styles | undefined, prevImportant?: Styles, nextImportant?: Styles): void {
  const e = el as StyleCached;
  if (!('$$style' in e) || e.$$style !== value) {
    const text = toStyle(value, next, nextImportant);
    if (text == null) el.removeAttribute('style');
    else e.style.cssText = text;
    e.$$style = value;
    return;
  }
  if (prev || next || prevImportant || nextImportant) updateStyles(e, prev, next, prevImportant, nextImportant);
}

/** Internal: sets one static `style:prop={value}` directive without an effect. */
export function setStyleProp(el: Element, prop: string, value: unknown, important?: boolean): void {
  if (hasStyleValue(value)) (el as HTMLElement).style.setProperty(prop, String(value), important ? 'important' : undefined);
}

/** Internal: a single reactive `style:prop={fn}` directive without `style` attribute or spread. */
export function styleProp(el: Element, prop: string, fn: () => unknown, important?: boolean): void {
  const style = (el as HTMLElement).style, priority = important ? 'important' : undefined;
  renderEffect<string | null>((prev) => {
    const raw = fn(), v = !hasStyleValue(raw) ? null : String(raw);
    if (v !== prev) { if (v === null) style.removeProperty(prop); else style.setProperty(prop, v, priority); }
    return v;
  }, null);
}

function styleUpdater(el: Element) {
  let prev: Styles | undefined, prevImp: Styles | undefined;
  return (raw: unknown, dirs: Styles | undefined, imp: Styles | undefined) => {
    let value: unknown = raw === false ? null : raw, next = dirs;
    if (raw !== null && typeof raw === 'object') {
      const o: Styles = {};
      for (const k in raw as Styles) { const v = (raw as Styles)[k]; o[cssName(k)] = v === false ? undefined : v; }
      value = '';
      next = dirs === undefined ? o : Object.assign(o, dirs);
    }
    setStyle(el, value, prev, next, prevImp, imp);
    prev = next;
    prevImp = imp;
  };
}

/** Internal: binds `style` with optional `style:` and `style:...|important` directives in one effect. */
export function bindStyle(el: Element, value: (() => StyleValue) | string | null, dirs?: () => Styles, important?: () => Styles): void {
  const apply = styleUpdater(el);
  renderEffect(() => apply(typeof value === 'function' ? value() : value, dirs?.(), important?.()));
}

const SKIP = new Set(['children', 'ref', '$$scope']);
const STANDARD_EVENTS = new Set(
  'compositionstart compositionupdate compositionend touchcancel transitionstart transitionrun transitioncancel animationiteration gotpointercapture lostpointercapture'.split(' '),
);

function normalizePropKey(el: Element, key: string): string {
  if (isEventKey(key)) {
    const low = key.slice(2).toLowerCase(), ev = eventOf(low);
    if (DELEGATED.has(ev.type) || STANDARD_EVENTS.has(ev.type) || 'on' + ev.type in el) return 'on' + low;
  }
  return key;
}

const clearDelegated = (el: Element, type: string, handler: unknown) => {
  if (handler !== undefined && (el as unknown as Record<string, unknown>)['$$' + type] === handler) setDelegated(el, type, undefined);
};

/** Internal: reactively applies `{...props}` to `el`, preserving scope class and `class:`/`style:` directives. */
export function spread(
  el: Element,
  props: object | (() => object),
  scope?: string,
  dirs?: () => Record<string, unknown> | undefined,
  styleDirs?: () => Record<string, unknown>,
  styleImportant?: () => Record<string, unknown>,
): void {
  const applyClass = classUpdater(el, scope), applyStyle = styleUpdater(el);
  let hasClass = false, hadDirs = false, prev: Record<string, unknown> = {};
  const handlers: Record<string, unknown> = {}, listeners = new Map<string, () => void>(), delegated = new Map<string, unknown>();
  onCleanup(() => {
    for (const off of listeners.values()) off();
    listeners.clear();
    for (const [type, handler] of delegated) clearDelegated(el, type, handler);
    delegated.clear();
  });
  renderEffect(() => {
    const src = (typeof props === 'function' ? (props as () => object)() : props) as Record<string, unknown>;
    const next: Record<string, unknown> = {};
    for (const rawKey in src) if (!SKIP.has(rawKey)) next[normalizePropKey(el, rawKey)] = src[rawKey];
    for (const key in prev) if (!(key in next)) next[key] = undefined;
    const d = dirs?.();
    if (!hasClass || 'class' in next || d !== undefined || hadDirs) {
      applyClass(next.class, d);
      hasClass = true;
      hadDirs = d !== undefined;
    }
    for (const key in next) {
      if (key === 'class' || key === 'style') continue;
      const value = next[key];
      const hasAttr = isXlink(key) ? el.hasAttributeNS(XLINK_NS, key.slice(6)) : el.hasAttribute(key);
      if (value === prev[key] && !(value === undefined && hasAttr)) continue;
      if (isEventKey(key)) {
        const { type, capture } = eventOf(key.slice(2));
        if (!capture && DELEGATED.has(type)) {
          if (value == null) (clearDelegated(el, type, delegated.get(type)), delegated.delete(type));
          else (setDelegated(el, type, value), delegated.set(type, value));
        } else {
          handlers[key] = value;
          const off = listeners.get(key);
          if (value == null) { if (off !== undefined) (off(), listeners.delete(key)); }
          else if (off === undefined) {
            const listener = function (this: EventTarget, e: Event) { (handlers[key] as ((this: EventTarget, e: Event) => unknown) | undefined)?.call(this, e); };
            listeners.set(key, runWithOwner(null, () => on(el, type, listener, capture ? { capture: true } : undefined)));
          }
        }
        continue;
      }
      if (key === 'value') {
        if (value == null && el.nodeName !== 'OPTION') {
          const input = el as HTMLInputElement & { __value?: unknown }, dv = input.defaultValue;
          input.removeAttribute('value');
          input.defaultValue = dv;
          input.value = prev[key] === undefined ? dv : '';
          input.__value = undefined;
        } else setValue(el, value);
        continue;
      }
      if (key === 'checked') {
        const input = el as HTMLInputElement;
        if (value == null) {
          const dc = input.defaultChecked;
          input.removeAttribute('checked');
          input.defaultChecked = dc;
          input.checked = prev[key] === undefined ? dc : false;
        } else input.checked = !!value;
        continue;
      }
      const name = el.namespaceURI === HTML_NS ? (ALIASES[key.toLowerCase()] ?? key) : key;
      if (value == null) {
        if (typeof prev[key] === 'boolean' && setters(el).has(name)) (el as any)[name] = false;
        setAttribute(el, key, null);
      } else if (typeof value !== 'string' && setters(el).has(name)) (el as any)[name] = value;
      else if (typeof value !== 'function') setAttribute(el, name, value);
    }
    prev = next;
    const sd = styleDirs?.(), si = styleImportant?.();
    if ('style' in next || sd !== undefined || si !== undefined) {
      applyStyle(next.style === undefined && !(src != null && 'style' in src) ? null : next.style, sd, si);
    }
  });
}

/** Something `bind:` can read and write: a signal, a `bindable` prop, or `field(obj, key)`. */
export interface Bindable<T> { get(): T; set(v: T): void }

/** A ref: a callback or a signal-like object set to the element (and cleared to `undefined` on teardown). */
export type Ref<T> = ((el: T) => void) | { set(v: T | undefined): void; peek?(): unknown } | null | undefined;

/** Internal: `ref={r}` / `bind:this={r}`. */
export function ref<T>(el: T, r: Ref<T>): void {
  if (typeof r === 'function') r(el);
  else if (r != null) { r.set(el); onCleanup(() => { if (r.peek === undefined || r.peek() === el) r.set(undefined); }); }
}

/** A Svelte action: `(node, param) => { update?(param), destroy?() }`. */
export type Action<E extends Element = HTMLElement, P = undefined> = (node: E, param: P) => void | ActionReturn<P>;
export interface ActionReturn<P = undefined> { update?: (param: P) => void; destroy?: () => void }

// eslint-disable-next-line no-self-compare
const safeNotEqual = (a: unknown, b: unknown) => (a != a ? b == b : a !== b || (a !== null && typeof a === 'object') || typeof a === 'function');

/** Internal: `use:action={param}` (runs after mount; updates on changed param; destroys on teardown). */
export function use<E extends Element, P>(el: E, action: Action<E, P>, param?: () => P): void {
  effectNow(() => {
    const payload = untrack(() => action(el, param?.() as P)) || {};
    if (param && payload.update) {
      let inited = false, prev: unknown;
      renderEffect(() => {
        const value = param();
        if (!inited) { prev = value; inited = true; return; }
        if (safeNotEqual(prev, value)) { prev = value; untrack(() => payload.update!(value)); }
      });
    }
    if (payload.destroy) return () => payload.destroy!();
  });
}

/** Internal: `use={...}` accepting an action, `[action, param]`, or a list of those. */
export function useValue<E extends Element>(el: E, value: unknown): void {
  if (typeof value === 'function') use(el, value as Action<E, unknown>);
  else if (Array.isArray(value)) {
    if (typeof value[0] === 'function') {
      const p = value[1];
      use(el, value[0] as Action<E, unknown>, typeof p === 'function' ? (p as () => unknown) : () => p);
    } else for (const v of value) useValue(el, v);
  }
}

const isNumberLike = (input: HTMLInputElement) => input.type === 'number' || input.type === 'range';
const toNumber = (value: string) => (value === '' ? null : +value);
const readInput = (input: HTMLInputElement) => (isNumberLike(input) ? toNumber(input.value) : input.value);
const optionValue = (o: HTMLOptionElement) => ('__value' in o ? (o as HTMLOptionElement & { __value: unknown }).__value : o.value);
type SelectEl = HTMLSelectElement & { __value?: unknown };

function selectOption(select: HTMLSelectElement, value: unknown, mounting = false): void {
  if (select.multiple) {
    if (!Array.isArray(value)) return;
    for (const option of select.options) option.selected = value.includes(optionValue(option));
    return;
  }
  for (const option of select.options) if (Object.is(optionValue(option), value)) { option.selected = true; return; }
  if (!mounting || value !== undefined) select.selectedIndex = -1;
}

function initSelect(select: SelectEl): void {
  if (typeof MutationObserver === 'undefined') return;
  const observer = new MutationObserver(() => { if ('__value' in select) selectOption(select, select.__value); });
  observer.observe(select, { childList: true, subtree: true, attributes: true, attributeFilter: ['value'] });
  onCleanup(() => observer.disconnect());
}

/** Internal: `bind:value={sig}` on `<input>`, `<textarea>`, or `<select>`. */
export function bindValue(el: Element, sig: Bindable<unknown>): void {
  if (el.nodeName === 'SELECT') {
    const select = el as SelectEl;
    let mounting = true;
    on(select, 'change', () => {
      const o = select.multiple ? null : (select.options[select.selectedIndex] ?? select.querySelector<HTMLOptionElement>('option:not([disabled])'));
      const value = select.multiple ? [...select.selectedOptions].map(optionValue) : o ? optionValue(o) : null;
      sig.set(value);
      select.__value = value;
    });
    effectNow(() => {
      let value = sig.get();
      selectOption(select, value, mounting);
      if (mounting && value === undefined) {
        const o = select.options[select.selectedIndex];
        if (o) { value = optionValue(o); untrack(() => sig.set(value)); }
      }
      select.__value = value;
      mounting = false;
    });
    initSelect(select);
    return;
  }
  const input = el as HTMLInputElement;
  on(input, 'input', () => sig.set(readInput(input)));
  if (untrack(() => sig.get()) == null && input.value) sig.set(readInput(input));
  renderEffect(() => {
    const value = sig.get();
    if ((isNumberLike(input) && value === toNumber(input.value)) || (input.type === 'date' && !value && !input.value)) return;
    const next = value == null ? '' : String(value);
    if (next !== input.value) input.value = next;
  });
}

/** Internal: one-way `<select value={v}>` selecting matching options as they render or change. */
export function selectValue(select: Element, fn: () => unknown): void {
  const el = select as SelectEl;
  let prev: unknown = UNSET;
  effectNow(() => {
    const value = fn();
    if (value === prev) return;
    prev = value;
    el.value = ((el.__value = value) ?? '') as string;
    selectOption(el, value);
  });
  initSelect(el);
}

/** Internal: `bind:checked={sig}` on a checkbox. */
export function bindChecked(el: Element, sig: Bindable<boolean>): void {
  const input = el as HTMLInputElement;
  on(input, 'change', () => sig.set(input.checked));
  if (untrack(() => sig.get()) == null) sig.set(input.checked);
  renderEffect(() => { input.checked = !!sig.get(); });
}

/** Internal: `bind:group={sig}` on a radio or checkbox with `value={...}`. */
export function bindGroup(el: Element, sig: Bindable<unknown>, value: () => unknown): void {
  const input = el as HTMLInputElement, isCheckbox = input.type === 'checkbox';
  on(input, 'change', () => {
    const v = value();
    if (!isCheckbox) { if (input.checked) sig.set(v); return; }
    const list = (untrack(() => sig.get()) as unknown[] | undefined) ?? [];
    sig.set(input.checked ? (list.includes(v) ? list : [...list, v]) : list.filter((x) => x !== v));
  });
  renderEffect(() => {
    const g = sig.get(), v = value();
    input.checked = isCheckbox ? Array.isArray(g) && g.includes(v) : Object.is(g, v);
  });
}

/** Internal: `bind:open={sig}` on `<details>` or `<dialog>`. */
export function bindOpen(el: Element, sig: Bindable<boolean>): void {
  const e = el as HTMLDetailsElement;
  on(e, el.nodeName === 'DIALOG' ? 'close' : 'toggle', () => sig.set(e.open));
  renderEffect(() => { const open = !!sig.get(); if (e.open !== open) e.open = open; });
}

type SizeKey = 'clientWidth' | 'clientHeight' | 'offsetWidth' | 'offsetHeight';
let resizeObserver: ResizeObserver | undefined;
const sizeWatchers = new WeakMap<Element, Set<() => void>>();
const notifySize = (entries: ResizeObserverEntry[]) => { for (const e of entries) for (const fn of sizeWatchers.get(e.target) ?? []) fn(); };

/** Internal: read-only `bind:clientWidth` and co. via a shared ResizeObserver. */
export function bindSize(el: Element, key: SizeKey, sig: { set(v: number): void }): void {
  const update = () => sig.set((el as HTMLElement)[key]);
  effectNow(() => {
    untrack(update);
    if (typeof ResizeObserver === 'undefined') return;
    resizeObserver ??= new ResizeObserver(notifySize);
    let set = sizeWatchers.get(el);
    if (set === undefined) { sizeWatchers.set(el, (set = new Set())); resizeObserver.observe(el); }
    set.add(update);
    return () => { set!.delete(update); if (set!.size === 0) { sizeWatchers.delete(el); resizeObserver!.unobserve(el); } };
  });
}
