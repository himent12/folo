// fw: FOLO Studio's UI runtime. See ../README.md and ../PORTING.md.

export {
  signal, state, computed, effect, renderEffect, batch, flush, tick, untrack, isTracking,
  onCleanup, onDestroy, onMount, createRoot, getOwner, runWithOwner, dispose,
  setContext, getContext, hasContext, createContext, memo,
  type Signal, type ReadSignal, type SignalOptions, type Context, type Owner, type Cleanup, type Reader,
} from './core';
export { mergeProps, splitProps, defaults, bindable, field, createUniqueId, createUniqueId as propsId, type Component, type ComponentProps } from './component';
export { Show, For, Index, Switch, Match, Key, Dynamic, Portal, type ShowProps, type ForProps, type IndexProps } from './flow';
export { render } from './dom';
export { on, onWindow, onDocument } from './events';
export { deep, snapshot, ReactiveMap, ReactiveSet, MediaQuery, mediaQuery, createSubscriber } from './reactivity';
export { fade, fly, linear, cubicOut, cubicInOut, Tween, type TransitionConfig, type TransitionFn, type EasingFunction, type FadeParams, type FlyParams, type TweenOptions } from './motion';
export { clsx, type ClassValue, type StyleValue, type Action, type ActionReturn, type Bindable, type Ref } from './attrs';
export type { IconComponent, IconProps } from './icon';

/** The attributes an intrinsic element takes: `ElementProps<'button'>`. */
export type ElementProps<K extends keyof JSX.IntrinsicElements> = JSX.IntrinsicElements[K];

/** Compile-time scoped CSS marker (`css\`...\``); extracted and removed by the fw Vite plugin. */
export function css(_strings: TemplateStringsArray): void {
  throw new Error('fw: css`` must be compiled (is the fw Vite plugin installed, and is this a .tsx file?)');
}
