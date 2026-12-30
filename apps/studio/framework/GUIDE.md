# Writing components in fw

A practical reference for writing FOLO Studio components in `fw` (`apps/studio/framework/`): every construct, pattern, and
pitfall. Good in-tree examples: `src/lib/ui/{Button,Badge,Segmented,Menu,Dialog,DialogStatus,Spinner,SheetHandle}.tsx`,
`src/lib/charts/Sparkline.tsx`, and their tests `*.test.tsx`.

The rule that explains almost everything below: **a component function runs once.** Nothing in its body re-runs.
Only three places are reactive: JSX expressions (`{...}` children and attribute values), `computed(...)`, and
`effect(...)`. A value is reactive only if it is *read inside one of those* through a call (`sig.get()`, `fn()`) or a
property read (`props.x`, `obj.y`).

## Contents

1. [Files, names, and imports](#1-files-names-and-imports)
2. [State, computed values, and effects](#2-state-computed-values-and-effects)
3. [Props](#3-props)
4. [Markup](#4-markup)
5. [Control flow and snippets](#5-control-flow-and-snippets)
6. [Directives and special helpers](#6-directives-and-special-helpers)
7. [Styles](#7-styles)
8. [Whitespace](#8-whitespace)
9. [Modules, classes, and reactive utilities](#9-modules-classes-and-reactive-utilities)
10. [Tests](#10-tests)
11. [Pitfalls checklist](#11-pitfalls-checklist)

---

## 1. Files, names, and imports

- **Components**: `Foo.tsx` with `export default function Foo(props: FooProps)`. Module-level helpers and types are
  ordinary top-level `export`s of the same file.
- **Logic and state modules**: plain `.ts` files beside the components (`foo.ts`).
- **Tests**: `Foo.test.tsx` (DOM tests with `// @vitest-environment happy-dom` on line 1) or `foo.test.ts` (unit tests).
- **Icons**: `import Icon from '$icons/x'` (vendored Lucide icon data in `framework/icons/lucide.json`; run
  `node framework/tools/icons.mjs --add` after adding a new icon import).
- **Framework imports**: everything comes from `'fw'`:
  `import { signal, computed, effect, For, Show, css, ... } from 'fw'`.

**Case sensitivity.** Windows and macOS disks ignore case, and module resolution tries `.ts` before `.tsx`:
if a folder had both `Field.tsx` and `field.ts`, importing `$lib/ui/Field` would load `field.ts` there (and `Field.tsx`
on Linux). Whenever a component has a lowercase `.ts` twin in the same folder, import it with its `.tsx` extension:
`import Field from '$lib/ui/Field.tsx'` (`tsconfig.json` allows `.tsx` imports). The fw Vite plugin makes a
case-mismatched import a build error with the fix in the message, so the wrong module is never picked silently.

## 2. State, computed values, and effects

### `signal` (primitives and immutable values)

```tsx
const open = signal(false);          // `state(false)` is an alias for `signal(false)`
const at = signal<{ top: number } | null>(null);
open.set(!open.get());               // or open.set((o) => !o)
if (open.get()) ...
```

`get()` tracks (inside JSX, `computed`, or `effect`), `peek()` reads without tracking, `set(v)` writes, and
`set((prev) => next)` updates. To store a *function* in a signal, wrap it: `s.set(() => fn)`. Equal writes (`Object.is`)
are skipped; `signal(v, { equals: false })` notifies on every write.

### Reactive objects and arrays (`deep`)

- Replaced wholesale (`items.set([...items.get(), x])`): use a `signal` holding immutable values. This is the default.
- **Mutated in place** (`items.push(x)`, `form.name = v`, `rows[i].done = true`): use `deep(...)`, a reactive proxy.

```tsx
const form = deep({ name: '', tags: [] as string[] });
form.tags.push('a');                 // reactive: whatever read form.tags updates
```

If the variable itself is also reassigned, hold the proxy in a signal: `const form = signal(deep({...}))`,
`form.set(deep({...}))`, `form.get().tags.push(...)`. Use `snapshot(x)` to take a plain non-reactive copy of a `deep`
value.

### `computed`

```tsx
const iconSize = computed(() => (p.size === 'lg' ? 16 : 14));
const geo = computed(() => { ...; return { d, a }; });
// read: iconSize.get(), geo.get()
```

Lazy and memoized: recomputed only when read after a source changed. For a cheap one-liner used in one place you may
also write a plain function `const iconSize = () => (p.size === 'lg' ? 16 : 14)` and call it in JSX (no memo).

### `effect` and lifecycle helpers

```tsx
effect(() => {
  if (!open.get()) return;
  document.addEventListener('pointerdown', away);
  return () => document.removeEventListener('pointerdown', away);
});
```

Effects run after the component is in the DOM and after the DOM updates of each later flush. A component's own effects
(written in its body) are created once it has rendered, so the effects and actions of the components and elements it
renders run before its own; siblings run in document order. A returned cleanup function runs before the next run and on
teardown. Teardown order on unmount is children first, then the parent.

| Helper | Behaviour |
|---|---|
| `effect.pre(fn)` | Runs before DOM updates; first run is synchronous |
| `createRoot((dispose) => ...)` | Creates a standalone reactive ownership root |
| `isTracking()` | Reports whether execution is currently inside a tracking context |
| `onMount(fn)` | Runs once after the component mounts (may return a cleanup) |
| `onCleanup(fn)` | Registers a teardown callback on the current owner (`onDestroy` is an alias) |
| `untrack(fn)` | Runs `fn` without subscribing to signals read inside it |
| `tick()` | Returns a promise resolving after the next scheduled flush |
| `flush()` | Synchronously flushes pending render and user effects |
| `getContext` / `setContext` / `hasContext` | Scoped to the component owner tree (call at component init) |
| `createContext(default)` | Typed context helper returning `{ get(), set(v) }` |
| `createUniqueId()` | Generates deterministic per-component DOM ids (`c1`, `c2`, ...) |

## 3. Props

### Reading props

`props` is an object of getters: **read `props.x` where you use it; never destructure it** (destructuring reads once
and the value never updates).

```tsx
export default function Badge(props: { tone?: Tone; children: JSX.Element; mono?: boolean }) {
  return <span class={`badge ${props.tone ?? 'neutral'}`} class:mono={props.mono ?? false}>{props.children}</span>;
}
```

### Defaults (`defaults`)

```tsx
const p = defaults(props, { variant: 'secondary', size: 'md', loading: false, class: '' });
const [, rest] = splitProps(p, ['variant', 'size', 'loading', 'disabled', 'children', 'class']);
// use p.variant, p.class, rest
```

A default applies while the prop is `undefined`. `defaults` evaluates its object once; for a stateful default used once
at init (`status = new DialogStatus()`), write `const status = props.status ?? new DialogStatus()`.

### Rest props (`splitProps`, `mergeProps`)

`splitProps(props, ['a', 'b'])` returns `[{ a, b }, rest]`, both live (getters through to `props`). Spread `rest` onto
an element (`<button {...rest}>`) or a component (`<Inner {...rest} />`); later attributes win. `mergeProps(a, b, ...)`
merges props objects while keeping getters (later wins).

### Two-way bindings (`bindable` and `bind:`)

```tsx
const open = bindable(props, 'open', false);   // signal-like: open.get(), open.set(false)
const value = bindable(props, 'value');
```

When the parent binds a prop (`<Dialog bind:open={open} title="…">` or `<Segmented bind:value={runOn} … />`), writes go
to the parent's signal; when the parent passes a plain value, writes stay local until the parent's value changes,
whatever it changes to (`A -> B -> A` brings back `A`, not the child's write).

The right side of `bind:x={...}` is anything with `get()`/`set()`: a `signal`, a `bindable(...)` passed down, or
`field(obj, 'key')` for a property of a `deep` object or a props object. Always pass the value explicitly (`bind:open={open}`).

Types: a caller may write `bind:x` instead of `x` for a *required* prop while the component has at most 6 required
props (the `x` or `bind:x` union doubles with each one, so past that the props stay as declared). A component with more
required props that a caller binds declares the bound prop optional (`value?: T`).

### Prop expression memoization

The compiler wraps a prop in a lazy `computed` when the expression calls something (`items={rows()}`), or reads state
through anything other than a plain identifier or member read (`src={err ? null : src}`, `active={i === index()}`; a
template literal counts by its own expressions). The child then sees a new value, and its effects re-run, only when the
value changed. Plain reads (`label={props.label}`) and JSX values pass through as they are. Because a memoized prop is
evaluated outside any component, do not create components or effects directly in a prop expression — pass a function
instead (as for snippets).

### Component and element types

| Need | Type |
|---|---|
| Renderable JSX child / slot | `JSX.Element` |
| Parameterized snippet prop | `(a: () => A, b: () => B) => JSX.Element` (accessors for reactive args) |
| Component type | `Component<P>` from `'fw'` (`(props: P) => JSX.Element`) |
| Intrinsic HTML element attributes | `ElementProps<'button'>` from `'fw'` |
| Extract props from a component | `ComponentProps<typeof X>` from `'fw'` |
| Generic component | `export default function Segmented<T extends string>(props: SegmentedProps<T>)` |

## 4. Markup

JSX uses standard HTML attribute names (`class`, `for`, `tabindex`, `aria-*`, `stroke-width`), not React's camelCase
names.

- **Classes**: `class="a b"`, ``class={`a ${b}`}``, or clsx arrays/objects `class={[a, { on }]}`.
- **Numbers**: numeric attributes take numbers (`tabindex={-1}`, `width={80}`), not string literals, unless the
  attribute's type accepts strings.
- **Comments**: `{/* comment */}`.
- **Raw HTML**: `<div innerHTML={x} />` (avoid unless strictly necessary).

**Events**: lowercase DOM names (`onclick={handler}`, `onkeydown={handler}`), with typed `currentTarget`. Common
bubbling events (`click`, `input`, `change`, `keydown`/`keyup`, `pointer*`, `mouse*`, `focusin`/`focusout`, `touch*`,
`dblclick`, `contextmenu`, `beforeinput`) are delegated through one listener per type on each render root and the
document, respecting handler order, `stopPropagation`, and disabled elements. Capture listeners (`onclickcapture`,
`onkeydowncapture`) are supported.

**Attribute and property semantics**: `null`/`undefined` removes an attribute. Boolean values on HTML boolean attributes
(`disabled`, `checked`, `open`, `readonly`, `required`, ...) add or remove the attribute; booleans on other attributes
stringify (`spellcheck={false}` → `spellcheck="false"`, `aria-expanded={false}` → `"false"`, or set the DOM property
when one exists, such as `hidden`). DOM properties (`disabled`, `checked`, `value`, `open`, `readonly`, ...) are set as
properties, and `value` on `<select>` selects after the options render. A bare attribute (`<div data-notice>`) is
present with an empty string value.

**Text runs.** Adjacent static text and expressions compile to one text node (`Epoch {a}/{b}`), keeping browser glyph
shaping consistent. A block splits the text around it: an expression with JSX in it (`{x ? <b/> : null}`, a list), a
call of a local snippet (`{link()}`), a snippet prop (`{props.children}`, `{props.footer}` when typed as `JSX.Element`),
or a conditional with one of those in a branch (`{on ? a() : b()}`). Write them directly with no extra fragment.

**Dynamic vs static detection.** The compiler makes an expression reactive when it contains a call or a property read. A
plain identifier or literal is set once. So `title={label}` with a reassigned `let label` will **not** update: make
`label` a signal and read `title={label.get()}`.

## 5. Control flow and snippets

### Conditionals: ternaries, `&&`, `<Show>`, and `<Switch>`

```tsx
{p.loading ? <Spinner /> : p.icon ? <Dynamic component={p.icon} /> : 'none'}
```

A ternary or `&&` in a JSX child position creates and disposes its branch only when the condition's truthiness flips,
not on every change. Wrap multiple nodes in a branch in a fragment `<>...</>`. A falsy `&&` left side renders nothing
(even `0`).

Use `<Show>` when the branch has `transition:`/`in:`/`out:` (ternaries do not run outros), or to narrow a value:

```tsx
<Show when={user()} fallback={<i>none</i>}>{(u) => <b>{u().name}</b>}</Show>
```

For multi-way chains, `<Switch fallback={...}><Match when={a}>..</Match><Match when={b}>..</Match></Switch>` reads
more cleanly than nested ternaries.

**Returning a conditional**: a component, row, or snippet that *returns* a conditional must wrap it in a fragment:
`return <>{c ? a : b}</>`. A bare `return c ? a : b` is plain JavaScript and evaluates only once.

### Lists: `<For>` (keyed) and `<Index>` (unkeyed)

```tsx
<For each={p.options} key={(o) => o.value} fallback={<p>Nothing</p>}>
  {(o) => {
    const on = () => o().value === value.get();       // local derived accessor inside the row
    return <button class:on={on()} onclick={() => select(o().value)}>{o().label}</button>;
  }}
</For>
```

- In `<For>`, the row function runs once per key; `o()` returns the row's current item (a kept row whose item object is
  replaced under the same key receives the new item). The optional second parameter `i` is an accessor (`i()`).
- Without stable keys, use `<Index each={list}>{(item, i) => ...}</Index>`, where `item()` is an accessor and `i` is a
  plain number. For a fixed count, use `<Index each={Array.from({ length: n })}>{(_, i) => ...}</Index>`.
- Rows keep their DOM nodes and focus when reordered (minimal DOM moves). A conditional row must wrap its return in a
  fragment: `<>{cond ? a : b}</>`.
- Derived values inside a row or snippet must stay functions (`const x = () => ...`) or `computed(...)`, never a plain
  `const x = o().y`, because the row function runs only once.

### `<Key>`

```tsx
<Key when={tab.get()}>
  <div class="swap" in:fade={{ duration: motion(160) }}>...</div>
</Key>
```

Destroys and recreates its subtree whenever `when` changes.

### Snippets and `children`

```tsx
const option = (o: () => Option, on: () => boolean) => <button aria-checked={on()}>{o().label}</button>;
// render: {option(o, on)}
// children: {props.children}   or   {props.children ? ... : null}
```

- **Reactive snippet parameters are accessors** (`() => T`), called inside the snippet; otherwise changing a parameter
  would recreate the snippet's DOM (losing focus and hover). Static values can be passed plainly.
- Always render `children` as `{props.children}` (never call it). It is `undefined` when the parent passed none.
- When passing a named snippet to a component, pass a function: `<Dialog footer={() => <><Button>Cancel</Button></>}>`
  or `row={(item) => <td>{item().name}</td>}`. Never pass raw JSX (`footer={<Button/>}`), because a JSX prop expression
  is recreated each time the child reads the prop (even in a truthiness check). The child renders it with `{props.footer}`
  (no arguments) or `{props.row(item)}`.
- A single `{(x) => ...}` child is passed through as a render prop (used by `For` and `Show`).

## 6. Directives and special helpers

| Construct | Usage |
|---|---|
| `class:on={x}` | Toggles class `on` reactively (always pass the value; bare `class:on` means `true`) |
| `style:top={v}`, `style:top="1px"` | Sets a style property (`null`/`undefined` removes it); overrides `style="..."` / `style={...}` |
| `style={{ '--c': v }}` | Sets CSS custom properties (`--` is not valid in a JSX attribute name); composes with `style:` directives |
| `ref={(e) => (el = e)}` | Synchronous element ref callback (plain `let el!: HTMLElement;`) |
| `ref={el}` | Signal ref (`const el = signal<HTMLElement>()`, cleared to `undefined` when the element unmounts) |
| `bind:value={v}` | Two-way binding for `<input>`, `<textarea>`, `<select>` (`v` a signal; numbers for `type="number"`/`"range"`) |
| `bind:checked={v}`, `bind:group={v}` | Two-way checkbox/radio binding (`bind:group` requires the element's `value`) |
| `bind:open={v}` | Two-way binding on `<details>` / `<dialog>` |
| `bind:clientWidth={w}` | Measures element dimensions into a signal (also `clientHeight`, `offsetWidth`, `offsetHeight`) |
| `use:tooltip={o().tip}` | Runs an action after mount with `update(param)` on changes and `destroy()` on removal (`use:balanced` when parameterless) |
| `use={[[a, p], [b]]}` | Applies a static list of actions evaluated once |
| `transition:fly={{...}}`, `in:fade`, `out:x` | Local intro/outro animations (`import { fly, fade, cubicOut } from 'fw'`) |
| `onWindow('keydown', f)` | Attaches a cleaned-up `window` listener in the component body |
| `onDocument('...', f)` | Attaches a cleaned-up `document` listener in the component body |
| `<Dynamic component={as} …>` | Renders a dynamic HTML tag name or reactive component reference |

- **Refs** are set synchronously when the element is created (and signal refs clear synchronously on removal).
- **Size bindings** read the size once after mount, which forces a layout if the DOM changed since the last one. Elements
  mounted in one flush share that layout unless something writes to the DOM between their reads, so mount a list's rows
  together: a frame callback per row is a flush and usually a forced layout per row. `frameBatch` in Studio's
  `ImageGrid.tsx` collects them to reduce forced layouts.
- **Actions** run after mount (as a user effect); `update(param)` runs whenever the param expression re-evaluates
  (always for a fresh object literal), and `destroy()` runs on removal.
- **Transitions** are local: an intro plays when the nearest block (`For`, `Show`, `Key`, `Switch`) inserts the element
  after that block's first render; an outro plays when that block removes it, keeping the nodes in the DOM until it
  finishes. Pass durations through `motion(ms)` so reduced motion skips animation.
- **SVG**: SVG-only tags (`g`, `path`, `text`, ...) are automatically created in the SVG namespace; wrap an ambiguous
  SVG root (`a`, `title`) in `<g>`.

## 7. Styles

Each component places its scoped styles in one top-level `css` tagged template (no `${}` interpolations), usually at
the end of the file:

```tsx
import { css } from 'fw';
...
css`
  .badge {
    display: inline-flex;
  }
  :global([data-theme='light']) .seg {
    background: var(--bg-active);
  }
`;
```

- The compiler extracts the `css` block, scopes its selectors (`:global(...)`, nesting, `:is/:where/:has/:not`,
  `@keyframes` prefixing with `-global-` opt-out), removes the call, and imports it as a virtual `<file>.fw.css` module.
- Inside the template literal, escape JS template characters: `` ` `` → `` \` ``, `${` → `\${`, `\` → `\\` (CSS
  comments containing backticks are common). The compiler unescapes them before parsing CSS.
- Every element the file's JSX creates receives the file's scope class (`fw-` + a hash of its path). Unused selectors
  are kept in the output, scoped so they cannot leak outside the file.
- **Cascade order**: a file's CSS is imported after the CSS of the components it imports, so a parent's rule wins a
  specificity tie over its child's (`:global(dialog.shortcuts.lg)` over Dialog's `dialog.lg`). Never duplicate a class
  just to win a tie.

## 8. Whitespace

JSX keeps whitespace on a single line as written, **drops any whitespace containing a newline**, and joins multi-line
text with a single space:

| Source | Renders | To keep a space |
|---|---|---|
| `<b>a</b>⏎<i>b</i>` | `ab` | `<b>a</b>{' '}<i>b</i>` (or `<b>a</b> <i>b</i>` on one line) |
| `{a}⏎{b}` | `ab` | `{a}{' '}{b}` |
| `text⏎<b>x</b>` | `textx` | `text{' '}<b>x</b>` (or `text <b>x</b>` on one line) |
| `<p> x </p>` | ` x ` | `<p>x</p>` |
| `<p>⏎  x⏎</p>` | `x` | already trimmed |

Rules of thumb:
- Inside flex and grid containers, whitespace between items renders nothing, so no `{' '}` is needed (most toolbars,
  buttons, and rows).
- In inline or block text (paragraphs, labels, `<Meta>` items, adjacent `<span>`/`<b>` elements), write `{' '}` wherever
  a line break separates two inline pieces that need a space between them.
- In `<svg>` (outside `<text>`), `<select>`, and tables, whitespace-only text nodes are ignored.

## 9. Modules, classes, and reactive utilities

### Classes with reactive fields

Wrap private signals behind getters and setters so callers keep property access (`status.notice`, `status.notice = x`):

```ts
class DialogStatus {
  #notice = signal<Notice | null>(null);
  get notice() { return this.#notice.get(); }
  set notice(v: Notice | null) { this.#notice.set(v); }
}
```

For derived fields, expose a getter over a private `computed`. See `src/lib/ui/toast.ts` and `src/lib/ui/feedback.ts`.

### Built-in reactive utilities (from `'fw'`)

- `new MediaQuery(media.phone, false)` (or `mediaQuery(q)`): reads via `.current` or `.get()`. Creates one `matchMedia`
  list per instance so test stubs apply to instances created after them.
- `ReactiveMap` / `ReactiveSet`: reactive `Map` and `Set` collections.
- `createSubscriber`: bridges external event sources into the signal graph.
- `Tween` (`.current`, `.target`, `.set`): animated numeric interpolation.
- `fade`, `fly`, `linear`, `cubicOut`, `cubicInOut`: transitions and easing functions.
- `render(() => <App />, target)`: mounts an application tree and returns its `unmount` function.

## 10. Tests

DOM component tests use Vitest with `happy-dom`:

```tsx
// @vitest-environment happy-dom
import { flush, tick } from 'fw';
import { render, fromHTML } from '../../../framework/testing';

const { container, unmount } = render(() => <Menu label="More" items={items} />);
flush();
unmount();
```

- Call `flush()` to run pending DOM and effect updates synchronously; `await tick()` waits for the next microtask flush.
- To reuse a props object across renders: `render(() => <Menu {...props} />)`.
- To test reactive prop updates, read a signal inside the JSX passed to `render`:
  `const v = signal('a'); render(() => <X value={v.get()} />); v.set('b'); flush();`
- To build snippet fixtures from raw HTML strings, use `fromHTML`: `() => fromHTML('<b>x</b>')`, or with an accessor
  argument ``(why: () => string) => fromHTML(`<i>${why()}</i>`)``.

## 11. Pitfalls checklist

1. **Destructuring props** (`const { a } = props`) — reads once. Use `props.a`, `defaults`, or `splitProps`.
2. **Reading a signal in the component body** (`const x = s.get()` at top level) — runs once. Read it in JSX, a
   `computed`, or an `effect`.
3. **Plain `const` derived values inside `<For>` / `<Index>` rows** — must be a function (`const x = () => ...`) or
   `computed(...)`.
4. **Snippet arguments passed as plain values** — pass accessors (`() => T`) for anything that can change.
5. **Bare conditional returns** — always wrap in a fragment: `return <>{c ? a : b}</>`.
6. **Dropped newline whitespace** — write `{' '}` between multi-line inline elements/text (section 8).
7. **Numbers as strings** — write `tabindex={-1}`, not `tabindex="-1"`.
8. **`class:x` shorthand** — always give the boolean expression (`class:mono={props.mono}`).
9. **In-place mutation of a `signal` value** (`list.get().push(x)`) does not notify: call
   `list.set([...list.get(), x])`, or use `deep`.
10. **Effects reading what they write** will loop; wrap reads that should not subscribe in `untrack`.
11. **Dynamic component variables** — `<Icon />` does not react when `Icon` changes; use `<Dynamic component={...} />`.
12. **CSS custom properties** — use `style={{ '--x': v }}`, not `style:--x`.
13. **Effects that only sync derived state** — prefer `computed` instead of `signal` + `effect`.
14. **Order of effects** — a component's own body effects run after the effects and actions of what it renders; among
    themselves they run in the order written.
