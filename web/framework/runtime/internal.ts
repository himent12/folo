// What compiled JSX calls. Not for application code.

import { computed, reader } from './core';

export { template, insert, run, runNode } from './dom';
export {
  attr, prop, setAttribute, setProperty, setValue, setChecked, className, toggleClass,
  setStyleProp, styleProp, bindStyle, spread, ref, use, useValue, bindValue, bindChecked,
  bindGroup, bindOpen, bindSize, selectValue,
} from './attrs';
export { createComponent, mergeProps, bound, propMemo, propJsx, derive } from './component';
export { setEvent, setDelegated, delegateEvents } from './events';
export { transition } from './motion';
export { memo, untrack } from './core';

/** A condition's truthiness as a reader: only flips re-run what reads it. */
export function cond(fn: () => unknown) {
  const c = computed(() => !!fn());
  return reader(() => c.get());
}
