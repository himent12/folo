/** Inspector side rail: image labels (hover/click to zoom), class legend, and image metadata with copyable path. */
import Copy from '$icons/copy';
import { bindable, computed, css, For, Index, signal } from 'fw';
import type { DatasetImage as Img } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import { count } from '$lib/format';
import DialogStatusRegion from '$lib/ui/DialogStatus';
import type { DialogStatus } from '$lib/ui/feedback';
import { tooltip } from '$lib/ui/tooltip';
import { stem, swatchStyle } from './health';

export interface InspectorRailProps {
  img: Img | undefined;
  classes: readonly string[];
  only: ReadonlySet<number> | null;
  hovered?: number | null;
  selected: number | null;
  pick: (i: number) => void;
  status: DialogStatus;
}

const LEGEND_ALL = 12;

function shortDir(f: string, pathW: number, chW: number): { text: string; cut: boolean } {
  const s = stem(f);
  const d = f.slice(0, Math.max(0, f.length - s.length - 1));
  if (!d || !pathW || !chW) return { text: d, cut: false };
  const fit = Math.floor((pathW - 28) / chW) - s.length - 1;
  return d.length <= fit ? { text: d, cut: false } : { text: d.slice(0, Math.max(1, fit - 1)), cut: true };
}

export default function InspectorRail(props: InspectorRailProps) {
  const hovered = bindable(props, 'hovered');
  const counts = computed(() => {
    const c = new Map<number, number>();
    for (const b of props.img?.boxes ?? []) c.set(b.class, (c.get(b.class) ?? 0) + 1);
    return c;
  });
  const all = computed(() => props.classes.map((name, i) => ({ i, name, n: counts.get().get(i) ?? 0 })));
  const legend = computed(() => (props.classes.length > LEGEND_ALL ? all.get().filter((l) => l.n > 0) : all.get()));
  const others = computed(() => props.classes.length - legend.get().length);
  const name = (c: number) => props.classes[c] ?? `class ${c}`;

  const pathW = signal(0);
  const ch10 = signal(0);
  const sd = computed(() => (props.img ? shortDir(props.img.file, pathW.get(), ch10.get() / 10) : { text: '', cut: false }));

  async function copyFile(f: string) {
    try {
      await navigator.clipboard.writeText(f);
      props.status.success('Path copied', f);
    } catch {
      props.status.error(new Error('The browser blocked clipboard access; select the path and copy it by hand.'), 'Could not copy the path');
    }
  }

  const img = () => props.img!;

  return (
    <aside>
      <section class="labels-sec">
        <h3>Labels <span class="meta num">{props.img?.boxes.length ?? 0}</span></h3>
        {props.img && props.img.boxes.length ? (
          <div class="labels-scroll scroll-shade">
            <ul class="labels" onpointerleave={() => hovered.set(null)}>
              <Index each={img().boxes}>
                {(b, i) => (
                  <li>
                    <button
                      type="button"
                      class:hot={hovered.get() === i}
                      class:on={props.selected === i}
                      class:dim={props.only !== null && !props.only.has(b().class)}
                      aria-current={props.selected === i ? 'true' : undefined}
                      onpointerenter={(e) => e.pointerType !== 'touch' && hovered.set(i)}
                      onpointerleave={() => hovered.get() === i && hovered.set(null)}
                      onfocus={(e) => e.currentTarget.matches(':focus-visible') && hovered.set(i)}
                      onblur={() => hovered.set(null)}
                      onclick={() => props.pick(i)}
                      aria-label={`${name(b().class)}, ${Math.round(b().x2 - b().x1)} by ${Math.round(b().y2 - b().y1)} pixels. ${props.selected === i ? 'Selected; show the whole image' : 'Zoom to box'}`}
                    >
                      <span class="sw" style:background={classColor(b().class)}></span>
                      <span class="cn truncate">{name(b().class)}</span>
                      <span class="sz num">{Math.round(b().x2 - b().x1)}×{Math.round(b().y2 - b().y1)}</span>
                    </button>
                  </li>
                )}
              </Index>
            </ul>
          </div>
        ) : props.img ? (
          <p class="none">No boxes. This image is a background example.</p>
        ) : null}
      </section>

      <section>
        <h3>Classes</h3>
        <ul class="legend">
          <For each={legend.get()} key={(l) => l.i}>
            {(l) => (
              <li class:absent={l().n === 0}>
                <span class="sw" style={swatchStyle(l().i, l().n === 0)}></span>
                <span class="truncate">{l().name}</span>
                {l().n ? <span class="num faint">{l().n}</span> : null}
              </li>
            )}
          </For>
        </ul>
        {props.classes.length > LEGEND_ALL && others.get() ? (
          <p class="none others">
            {count(others.get(), legend.get().length ? 'other class' : 'class', legend.get().length ? 'other classes' : 'classes')}, none in this image
          </p>
        ) : null}
      </section>

      {props.img ? (
        <section>
          <h3>Image</h3>
          <dl>
            <dt>File</dt>
            <dd class="path" bind:clientWidth={pathW}>
              <span class="mono ch" aria-hidden="true" bind:clientWidth={ch10}>0000000000</span>
              <span class="mono mid" aria-label={img().file} use:tooltip={{ text: img().file }}>
                {sd.get().text ? (
                  <>
                    <span class="dir">{sd.get().text}</span>
                    {sd.get().cut ? <span class="ell">…</span> : null}/
                  </>
                ) : null}
                <span class="base">{stem(img().file)}</span>
              </span>
              <button type="button" class="copy" aria-label={`Copy the path ${img().file}`} use:tooltip={{ text: 'Copy path' }} onclick={() => copyFile(img().file)}>
                <Copy size={12} strokeWidth={2} aria-hidden="true" />
              </button>
            </dd>
            <dt>Split</dt>
            <dd>{img().split}</dd>
            <dt>Size</dt>
            <dd class="num">{img().width} × {img().height} px</dd>
            <dt>ID</dt>
            <dd class="mono">{img().id}</dd>
          </dl>
          <DialogStatusRegion status={props.status} class="copy-status" />
        </section>
      ) : null}
    </aside>
  );
}

css`
  aside {
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow-y: auto;
    border-left: 1px solid var(--line-subtle);
    padding: var(--space-2) 0 var(--space-4);
  }
  aside > section { flex: none; }
  aside > section.labels-sec {
    flex: 0 1 auto;
    display: flex;
    flex-direction: column;
    min-height: 84px; /* grid-ok: the heading and two label rows */
  }
  .labels-scroll { min-height: 0; overflow-y: auto; margin: 0 calc(var(--space-4) * -1); padding: 0 var(--space-4); }
  section { padding: var(--space-2) var(--space-4); }
  section + section { border-top: 1px solid var(--line-subtle); }
  h3 {
    display: flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    font-weight: var(--weight-medium);
    color: var(--text-secondary);
  }
  h3 .meta { color: var(--text-tertiary); font-weight: var(--weight-regular); }
  .labels { margin: 0 calc(var(--space-2) * -1); display: grid; }
  .labels button {
    width: 100%;
    display: grid;
    grid-template-columns: 10px minmax(0, 1fr) auto;
    align-items: center;
    gap: var(--space-2);
    height: 28px;
    padding: 0 var(--space-2);
    border-radius: var(--radius-sm);
    text-align: left;
    transition: background-color var(--dur-fast) var(--ease-standard);
  }
  @media (hover: hover) {
    .labels button.hot:not(.on) { background: var(--bg-hover); }
  }
  .labels button.on { background: var(--bg-active); box-shadow: var(--select-bar); border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
  .labels button.dim { opacity: 0.5; }
  .labels button:focus-visible { outline-offset: -2px; }
  .sw { width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }
  .sz, .none { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .legend { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-3); }
  .legend li { display: flex; align-items: center; gap: var(--space-2); height: 28px; min-width: 0; font-size: var(--type-sm-size); }
  .legend li.absent, dt { color: var(--text-tertiary); }
  .others { margin-top: var(--space-1); }
  dl {
    display: grid;
    grid-template-columns: 48px minmax(0, 1fr);
    grid-auto-rows: minmax(28px, auto);
    align-items: center;
    column-gap: var(--space-3);
    font-size: var(--type-sm-size);
  }
  dd { overflow-wrap: anywhere; }
  section :global(.copy-status.on) { margin-top: var(--space-2); }
  .path { position: relative; display: flex; align-items: center; gap: var(--space-1); min-width: 0; }
  .mid { display: flex; min-width: 0; white-space: nowrap; }
  .dir { min-width: 0; overflow: hidden; text-overflow: clip; }
  .ell { font-family: var(--font-sans); }
  .ch { position: absolute; visibility: hidden; pointer-events: none; }
  .base { flex-shrink: 0; }
  .copy { display: grid; place-items: center; flex-shrink: 0; width: 24px; height: 24px; border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .copy:hover { background: var(--bg-hover); color: var(--text-primary); }
  @media (max-width: 767px) {
    .labels-scroll { overflow: visible; background: none; }
    aside {
      display: block;
      flex: 1;
      min-height: 0;
      border-left: 0;
      border-top: 1px solid var(--line-subtle);
      padding-bottom: calc(var(--space-4) + env(safe-area-inset-bottom));
    }
  }
  @media (pointer: coarse) {
    .labels button { height: 44px; }
    .copy { width: 44px; height: 44px; margin-block: calc(var(--space-2) * -1); }
  }
`;
