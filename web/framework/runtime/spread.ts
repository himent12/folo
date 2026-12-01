// `{...props}` on an element (port of Svelte's `set_attributes`): every key is applied as Svelte would, reactively;
// keys that disappear are removed. A listener the spread adds (a non-delegated `on<type>`) belongs to the element, not
// to a run of the spread's effect: added once per key, it calls the key's current handler, and goes when the key does
// (or the element).

/* eslint-disable @typescript-eslint/no-explicit-any */

import { onCleanup, renderEffect, runWithOwner } from './core';
import { applyClass, clsx, hasSetter, propName, setAttribute, setStyle, setValue, styleParts, type ClassValue } from './dom';
import { DELEGATED, on, setDelegated } from './events';
import { eventOf } from './names';

const SKIP = new Set(['children', 'ref', '$$scope']);
const XLINK_NS = 'http://www.w3.org/1999/xlink';
/** Standard DOM events that may lack an IDL `on*` property on elements; camelCase aliases normalize to lowercase. */
const STANDARD_EVENTS = new Set([
  'compositionstart',
  'compositionupdate',
  'compositionend',
  'touchcancel',
  'transitionstart',
  'transitionrun',
  'transitioncancel',
  'animationiteration',
  'gotpointercapture',
  'lostpointercapture',
]);

/** Normalizes camelCase DOM event aliases (`onClick`, `onScroll`, `onKeyDownCapture`) while preserving custom event case (`onValueChanged`). */
function normalizePropKey(el: Element, key: string): string {
  if (key.length > 2 && key[0] === 'o' && key[1] === 'n') {
    const low = key.slice(2).toLowerCase();
    const ev = eventOf(low);
    if (DELEGATED.has(ev.type) || STANDARD_EVENTS.has(ev.type) || 'on' + ev.type in el) return 'on' + low;
  }
  return key;
}

function clearDelegated(el: Element, type: string, handler: unknown): void {
  if (handler !== undefined && (el as unknown as Record<string, unknown>)['$$' + type] === handler) setDelegated(el, type, undefined);
}

/**
 * Internal: applies `props` (an object, or a function returning one) to `el`; `scope` is the file's CSS scope class,
 * `dirs` the element's `class:` directives (kept on when the spread sets `class`), `styleDirs` / `styleImportant` its
 * `style:` directives (applied with the spread's `style`, as Svelte's `set_style`).
 */
export function spread(
  el: Element,
  props: object | (() => object),
  scope?: string,
  dirs?: () => Record<string, unknown> | undefined,
  styleDirs?: () => Record<string, unknown>,
  styleImportant?: () => Record<string, unknown>,
): void {
  let prevStyles: Record<string, unknown> | undefined;
  let prevImportant: Record<string, unknown> | undefined;
  let prev: Record<string, unknown> = {};
  const handlers: Record<string, unknown> = {};
  /** The listeners added, by key: each removed when its key goes, all when the element does. */
  const listeners = new Map<string, () => void>();
  /** Delegated event handlers set by this spread, cleared on dispose only if still installed. */
  const delegated = new Map<string, unknown>();
  onCleanup(() => {
    for (const off of listeners.values()) off();
    listeners.clear();
    for (const [type, handler] of delegated) clearDelegated(el, type, handler);
    delegated.clear();
  });
  let prevClass: string | undefined;
  let prevDirs: Record<string, unknown> | undefined;
  renderEffect(() => {
    const src = (typeof props === 'function' ? (props as () => object)() : props) as Record<string, unknown>;
    const next: Record<string, unknown> = {};
    for (const rawKey in src) if (!SKIP.has(rawKey)) next[normalizePropKey(el, rawKey)] = src[rawKey];
    for (const key in prev) if (!(key in next)) next[key] = undefined;
    const d = dirs?.();
    if (prevClass === undefined || 'class' in next || d !== undefined || prevDirs !== undefined) {
      // A `class` key that went is `undefined` here: its classes go, the scope class and directives stay on.
      const cls = clsx(next.class as ClassValue);
      applyClass(el, cls, scope, d, prevClass, prevDirs);
      prevClass = cls;
      prevDirs = d;
    }
    for (const key in next) {
      if (key === 'class' || key === 'style') continue;
      const value = next[key];
      const hasAttr = key.startsWith('xlink:') ? el.hasAttributeNS(XLINK_NS, key.slice(6)) : el.hasAttribute(key);
      if (value === prev[key] && !(value === undefined && hasAttr)) continue;
      if (key.length > 2 && key[0] === 'o' && key[1] === 'n') {
        const { type, capture } = eventOf(key.slice(2));
        if (!capture && DELEGATED.has(type)) {
          if (value == null) {
            clearDelegated(el, type, delegated.get(type));
            delegated.delete(type);
          } else {
            setDelegated(el, type, value);
            delegated.set(type, value);
          }
        } else {
          handlers[key] = value;
          const off = listeners.get(key);
          if (value == null) {
            if (off !== undefined) {
              off();
              listeners.delete(key);
            }
          } else if (off === undefined) {
            // Owned by the spread (above), not by this run of its effect, which a change of any key ends.
            const listener = function (this: EventTarget, e: Event) {
              (handlers[key] as ((this: EventTarget, e: Event) => unknown) | undefined)?.call(this, e);
            };
            listeners.set(key, runWithOwner(null, () => on(el, type, listener, capture ? { capture: true } : undefined)));
          }
        }
        continue;
      }
      if (key === 'value') {
        if (value == null && el.nodeName !== 'OPTION') {
          // Back to the default value; no typed value (`__value`) left behind.
          const input = el as HTMLInputElement & { __value?: unknown };
          const d = input.defaultValue;
          input.removeAttribute('value');
          input.defaultValue = d;
          input.value = prev[key] === undefined ? d : '';
          input.__value = undefined;
        } else setValue(el, value);
        continue;
      }
      if (key === 'checked') {
        const input = el as HTMLInputElement;
        if (value == null) {
          const d = input.defaultChecked;
          input.removeAttribute('checked');
          input.defaultChecked = d;
          input.checked = prev[key] === undefined ? d : false;
        } else input.checked = !!value;
        continue;
      }
      const name = el.namespaceURI === 'http://www.w3.org/1999/xhtml' ? (propName(key) ?? key) : key;
      if (value == null) {
        if (typeof prev[key] === 'boolean' && hasSetter(el, name)) (el as any)[name] = false;
        setAttribute(el, key, null);
      } else if (typeof value !== 'string' && hasSetter(el, name)) (el as any)[name] = value;
      else if (typeof value !== 'function') setAttribute(el, name, value);
    }
    prev = next;
    const sd = styleDirs?.();
    const si = styleImportant?.();
    if ('style' in next || sd !== undefined || si !== undefined) {
      // No `style` key but directives: `null`, as Svelte forces the call.
      const [value, styles] = styleParts(next.style === undefined && !(src != null && 'style' in src) ? null : next.style, sd);
      setStyle(el, value, prevStyles, styles, prevImportant, si);
      prevStyles = styles;
      prevImportant = si;
    }
  });
}
