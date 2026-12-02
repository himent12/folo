// JSX types for fw (`jsx: "preserve"`, global `JSX` namespace) over vendored Svelte 5 element types.

import type { SvelteHTMLElements } from './vendor/svelte-elements';
import type { Action, Bindable, Ref, StyleValue } from './runtime/attrs';
import type { TransitionFn } from './runtime/motion';

type Tags = HTMLElementTagNameMap & Omit<SVGElementTagNameMap, keyof HTMLElementTagNameMap> & { a: HTMLAnchorElement; title: HTMLTitleElement };
type ElementOf<K> = K extends keyof Tags ? Tags[K] : Element;
type UseValue<E extends Element> = Action<E, any> | readonly [Action<E, any>, unknown?] | readonly (Action<E, any> | readonly [Action<E, any>, unknown?])[];

interface FwAttributes<E extends Element> {
  children?: JSX.Element;
  ref?: Ref<E>;
  use?: UseValue<E>;
  style?: StyleValue | null;
  'bind:this'?: Ref<E>;
  'bind:value'?: Bindable<any>;
  'bind:checked'?: Bindable<boolean>;
  'bind:group'?: Bindable<any>;
  'bind:open'?: Bindable<boolean>;
  'bind:clientWidth'?: { set(v: number): void };
  'bind:clientHeight'?: { set(v: number): void };
  'bind:offsetWidth'?: { set(v: number): void };
  'bind:offsetHeight'?: { set(v: number): void };
  [directive: `class:${string}`]: unknown;
  [directive: `style:${string}`]: string | number | null | undefined | false;
  [directive: `use:${string}`]: unknown;
  [directive: `transition:${string}` | `in:${string}` | `out:${string}`]: unknown;
}

type Intrinsic<K extends Tag> = Omit<SvelteHTMLElements[K], 'children' | 'style' | `bind:${string}` | `on:${string}`> & FwAttributes<ElementOf<K>>;
type Tag = keyof { [K in keyof SvelteHTMLElements as string extends K ? never : K extends `svelte:${string}` ? never : K]: 0 };
type BindKeys<P> = Exclude<keyof P, 'children'>;
interface BindTarget<T> { get(): T | undefined; set(v: Exclude<T, undefined>): void }
type RequiredKeys<P> = { [K in BindKeys<P>]-?: {} extends Pick<P, K> ? never : K }[BindKeys<P>];
type UnionToIntersection<U> = (U extends unknown ? (x: U) => void : never) extends (x: infer I) => void ? I : never;
type LastOf<U> = UnionToIntersection<U extends unknown ? () => U : never> extends () => infer R ? R : never;
type Count<U, N extends unknown[] = []> = [U] extends [never] ? N['length'] : N['length'] extends 7 ? 7 : Count<Exclude<U, LastOf<U>>, [...N, 0]>;
type EitherRequired<P, R extends keyof P> = { [K in R]: (x: { [Q in K]: P[K] } | { [Q in K as Q extends string ? `bind:${Q}` : never]: BindTarget<P[K]> }) => void }[R] extends (x: infer I) => void ? I : never;
type BindProps<P> = { [K in BindKeys<P> as K extends string ? `bind:${K}` : never]?: BindTarget<P[K]> };
type Bindified<P> = [RequiredKeys<P>] extends [never]
  ? P & BindProps<P>
  : Count<RequiredKeys<P>> extends 7
    ? P & BindProps<P>
    : Omit<P, RequiredKeys<P>> & BindProps<P> & EitherRequired<P, RequiredKeys<P>>;

declare global {
  namespace JSX {
    type Element = Node | ArrayElement | FunctionElement | (string & {}) | number | bigint | boolean | null | undefined;
    interface ArrayElement extends Array<Element> {}
    interface FunctionElement { (): Element }
    type ElementType = keyof IntrinsicElements | ((props: any) => Element);
    interface ElementChildrenAttribute { children: {} }
    interface IntrinsicAttributes {}
    type LibraryManagedAttributes<_C, P> = Bindified<P>;
    type IntrinsicElements = { [K in Tag]: Intrinsic<K> };
  }
}

export type { TransitionFn };
