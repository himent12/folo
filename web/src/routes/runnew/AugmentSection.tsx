// New run, section 4: augmentation controls folded behind a summary line beside a seeded 4-sample preview.
import ChevronRight from '$icons/chevron-right';
import RotateCcw from '$icons/rotate-ccw';
import Shuffle from '$icons/shuffle';
import { computed, css, deep, For, Index, signal } from 'fw';
import { rng } from '$lib/api/mock/rng';
import type { Augment, DatasetImage as Img } from '$lib/api/types';
import DatasetImage from '$lib/detect/DatasetImage';
import { num } from '$lib/format';
import Button from '$lib/ui/Button';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import Slider from '$lib/ui/Slider';
import { DEFAULT_AUGMENT } from './draft';
import type { RunNewState } from './state';

type AugKey = 'mosaic' | 'mixup' | 'hsv' | 'fliplr' | 'scale' | 'translate';
type ScalarAugKey = Exclude<AugKey, 'hsv'>;

const trim = (v: number) => String(+v.toFixed(3));
const pctFmt = (v: number) => `±${v.toFixed(2)}`;

const SLIDERS: readonly { k: ScalarAugKey; label: string; max: number; step: number; hint: string; format?: (v: number) => string }[] = [
  { k: 'mosaic', label: 'Mosaic', max: 1, step: 0.05, hint: 'Stitch 4 images into one: more objects per sample.' },
  { k: 'mixup', label: 'Mixup', max: 1, step: 0.05, hint: 'Blend two images and keep both sets of boxes.' },
  { k: 'fliplr', label: 'Horizontal flip', max: 1, step: 0.05, hint: 'Chance to mirror left-right.' },
  { k: 'scale', label: 'Scale', max: 0.9, step: 0.05, format: pctFmt, hint: 'Random zoom in and out.' },
  { k: 'translate', label: 'Translate', max: 0.5, step: 0.01, format: pctFmt, hint: 'Random shift, as a fraction of the size.' },
];

function AugPreview(p: { datasetId: string; images: Img[]; classes: string[]; augment: Augment; focus: AugKey | null; seed: number }) {
  const draws = computed(() => {
    const images = p.images;
    if (!images.length) return [];
    const a = p.augment;
    const focus = p.focus;
    const on = (k: AugKey) => focus === null || focus === k;
    return [0, 1, 2, 3].map((i) => {
      const r = rng(p.seed * 7919 + i * 104729);
      const pickImg = () => images[Math.floor(r() * images.length)] as Img;
      const base = images[i % images.length] as Img;
      const mosaic = on('mosaic') && (focus === 'mosaic' ? a.mosaic > 0 : r() < a.mosaic);
      const factor = (k: AugKey, vals: readonly number[], mul: number) => (on(k) ? (focus === k ? vals[i]! : r() * 2 - 1) * mul : 0);
      return {
        mosaic,
        tiles: mosaic ? [base, pickImg(), pickImg(), pickImg()] : [base],
        flip: on('fliplr') && (focus === 'fliplr' ? a.fliplr > 0 && i % 2 === 1 : r() < a.fliplr),
        scale: 1 + factor('scale', [-1, -0.5, 0.5, 1], a.scale * 0.6),
        tx: factor('translate', [-1, 1, -1, 1], a.translate),
        ty: factor('translate', [-1, -1, 1, 1], a.translate),
        hue: factor('hsv', [-1, -0.5, 0.5, 1], a.hsv[0] * 360),
        sat: 1 + factor('hsv', [1, -0.6, 0.6, -1], a.hsv[1]),
        val: 1 + factor('hsv', [0.6, -0.6, -1, 1], a.hsv[2] * 0.7),
        mix: on('mixup') && (focus === 'mixup' ? a.mixup > 0 : r() < a.mixup) ? pickImg() : null,
      };
    });
  });

  const tile = (img: () => Img) => (
    <DatasetImage datasetId={p.datasetId} imageId={img().id} width={img().width} height={img().height} thumb={320} boxes={img().boxes} classes={p.classes} compact fit="cover" />
  );

  return (
    <div class="grid" aria-label="Augmentation preview: four random training samples" role="img">
      <Index
        each={draws.get()}
        fallback={
          <Index each={[0, 1, 2, 3]}>
            {() => (
              <div class="frame empty">
                <div class="view"></div>
                <span class="tag">{'\u00a0'}</span>
              </div>
            )}
          </Index>
        }
      >
        {(d) => {
          const parts = () => [d().mosaic && 'mosaic', d().flip && 'flip', Math.abs(d().scale - 1) > 0.02 && `×${d().scale.toFixed(2)}`, d().mix && 'mixup'].filter(Boolean) as string[];
          return (
            <div class="frame">
              <div class="view">
                <div
                  class="canvas"
                  style:transform={`translate(${d().tx * 100}%, ${d().ty * 100}%) scale(${d().scale}) scaleX(${d().flip ? -1 : 1})`}
                  style:filter={`hue-rotate(${d().hue}deg) saturate(${d().sat}) brightness(${d().val})`}
                >
                  {d().mosaic ? (
                    <div class="mosaic">
                      <Index each={d().tiles}>{(t) => <div class="cell">{tile(t)}</div>}</Index>
                    </div>
                  ) : (
                    tile(() => d().tiles[0] as Img)
                  )}
                  {d().mix ? <div class="mix" style:opacity={0.5}>{tile(() => d().mix as Img)}</div> : null}
                </div>
              </div>
              <span class="tag" aria-hidden="true">
                <Index each={parts()} fallback="original">
                  {(part, i) => (
                    <>
                      {i > 0 ? <span class="sep">·</span> : null}
                      {part()}
                    </>
                  )}
                </Index>
              </span>
            </div>
          );
        }}
      </Index>
    </div>
  );
}

export default function AugmentSection(props: { s: RunNewState }) {
  const s = props.s;
  const focus = signal<AugKey | null>(null);
  const shuffle = signal(1);
  const augShown = computed(() => s.augOpen.get() || s.errors.get().close !== null);

  const at = <K extends ScalarAugKey | 'close_mosaic'>(k: K) => ({
    get: () => s.augment.get()[k],
    set: (v: Augment[K]) => {
      s.augment.get()[k] = v;
    },
  });
  const saturation = {
    get: () => s.augment.get().hsv[1],
    set: (v: number) => {
      s.augment.get().hsv[1] = v;
    },
  };

  const augLine = computed(() => {
    const a = s.augment.get();
    const d = DEFAULT_AUGMENT;
    return [
      { k: 'mosaic', v: trim(a.mosaic), changed: a.mosaic !== d.mosaic },
      { k: 'mixup', v: trim(a.mixup), changed: a.mixup !== d.mixup },
      { k: 'flip', v: trim(a.fliplr), changed: a.fliplr !== d.fliplr },
      { k: 'scale', v: `±${trim(a.scale)}`, changed: a.scale !== d.scale },
      { k: 'translate', v: `±${trim(a.translate)}`, changed: a.translate !== d.translate },
      { k: 'colour', v: trim(a.hsv[1]), changed: a.hsv[1] !== d.hsv[1] },
      { k: 'close mosaic', v: String(a.close_mosaic), changed: a.close_mosaic !== d.close_mosaic },
    ];
  });
  const augChanged = computed(() => augLine.get().filter((it) => it.changed));

  const Ctl = (p: { k: AugKey; children: JSX.Element }) => (
    <div
      class="aug-row"
      class:focused={focus.get() === p.k}
      onpointerenter={() => focus.set(p.k)}
      onpointerleave={() => focus.set(null)}
      onfocusin={() => focus.set(p.k)}
      onfocusout={() => focus.set(null)}
    >
      {p.children}
    </div>
  );

  return (
    <Panel
      title="4 · Augmentation"
      id="sec-aug"
      actions={() => (
        <span class="aug-actions" class:shut={!augShown.get()}>
          <Button size="sm" variant="ghost" icon={Shuffle} onclick={() => shuffle.set((n) => n + 1)}>
            New samples
          </Button>
          <Button size="sm" variant="ghost" icon={RotateCcw} onclick={() => (s.augment.set(deep(structuredClone(DEFAULT_AUGMENT))), s.closeEdited.set(false))}>
            Defaults
          </Button>
        </span>
      )}
    >
      <button type="button" class="aug-toggle" aria-expanded={augShown.get()} aria-controls="aug-body" onclick={() => s.augOpen.set(!augShown.get())}>
        <ChevronRight size={14} aria-hidden="true" />
        <span class="aug-line num wide-only">
          <For each={augLine.get()} key={(it) => it.k}>
            {(it, i) => (
              <>
                {i() > 0 ? <span class="sep" aria-hidden="true">·</span> : null}
                <span class:changed={it().changed}>{it().k} {it().v}</span>
              </>
            )}
          </For>
        </span>
        <span class="aug-line num phone-only">
          {augChanged.get().length ? (
            <>
              <span>{augChanged.get().length} changed</span>
              <For each={augChanged.get()} key={(it) => it.k}>
                {(it) => (
                  <>
                    <span class="sep" aria-hidden="true">·</span>
                    <span class="changed">{it().k} {it().v}</span>
                  </>
                )}
              </For>
            </>
          ) : (
            <span>All {augLine.get().length} settings at their defaults</span>
          )}
        </span>
        <span class="aug-verb">{augShown.get() ? 'Hide' : 'Edit'}</span>
      </button>
      <div class="aug" id="aug-body" class:shut={!augShown.get()}>
        <div class="aug-controls">
          {SLIDERS.map((sl) => (
            <Ctl k={sl.k}>
              <Slider label={sl.label} bind:value={at(sl.k)} min={0} max={sl.max} step={sl.step} format={sl.format} hint={sl.hint} />
            </Ctl>
          ))}
          <Ctl k="hsv">
            <Slider
              label="Colour jitter (saturation)"
              bind:value={saturation}
              min={0}
              max={1}
              step={0.05}
              hint={`Hue ±${s.augment.get().hsv[0]}, value ±${s.augment.get().hsv[2]}: robustness to lighting.`}
            />
          </Ctl>
          <div class="aug-row">
            <Field
              label="Close mosaic"
              for="close"
              hint={
                s.closeEff.get() !== null && s.closeEff.get()! < s.augment.get().close_mosaic && s.augment.get().mosaic > 0
                  ? `At most half the run: mosaic closes for the last ${num(s.closeEff.get()!)} ${s.closeEff.get() === 1 ? 'epoch' : 'epochs'}.`
                  : 'Train the last N epochs without mosaic to settle the boxes.'
              }
              error={s.errors.get().close}
            >
              <Input id="close" type="number" min="0" step="1" max={s.epochs.get()} bind:value={at('close_mosaic')} oninput={() => s.closeEdited.set(true)} suffix="epochs" invalid={!!s.errors.get().close} />
            </Field>
          </div>
        </div>
        <div class="aug-preview">
          <p class="overline">{focus.get() ? `Preview · ${focus.get() === 'fliplr' ? 'flip' : focus.get()} only` : 'Preview · all augmentations'}</p>
          {s.dataset.get() ? (
            <AugPreview datasetId={s.dataset.get()!.id} images={s.sampleImages.data ?? []} classes={s.dataset.get()!.classes} augment={s.augment.get()} focus={focus.get()} seed={shuffle.get()} />
          ) : null}
          <p class="aug-hint">Hover or focus a setting to see it alone. Boxes move with the pixels, as in training.</p>
        </div>
      </div>
    </Panel>
  );
}

css`
  .aug { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-5); }
  .aug-controls { display: grid; gap: 2px; }
  .aug-row { padding: var(--space-2) var(--space-3); margin: 0 calc(-1 * var(--space-3)); border-radius: var(--radius-md); transition: background-color var(--dur-fast) var(--ease-standard); }
  .aug-row.focused { background: var(--bg-hover); }
  .aug-preview { display: grid; gap: var(--space-2); align-content: start; align-self: start; position: sticky; top: calc(var(--size-topbar) + var(--space-4)); }
  .aug-hint { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .aug-hint, .aug-controls :global(.hint), .aug-controls :global(.msg) { max-width: 360px; text-wrap: pretty; }
  .aug-toggle {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-height: var(--control-lg);
    margin-top: calc(-1 * var(--space-1));
    padding: 0 var(--space-2);
    margin-inline: calc(-1 * var(--space-2));
    width: calc(100% + 2 * var(--space-2));
    border-radius: var(--radius-md);
    color: var(--text-secondary);
    font-size: var(--type-sm-size);
    text-align: left;
  }
  .aug-toggle:hover { background: var(--bg-hover); color: var(--text-primary); }
  .aug-toggle > :global(svg) { flex-shrink: 0; transition: transform var(--dur-fast) var(--ease-standard); }
  .aug-toggle[aria-expanded='true'] { margin-bottom: var(--space-3); }
  .aug-toggle[aria-expanded='true'] > :global(svg) { transform: rotate(90deg); }
  .aug-line { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .aug-line .sep { margin-inline: var(--space-1-5); color: var(--text-tertiary); }
  .aug-line.phone-only, .aug.shut, .aug-actions.shut { display: none; }
  .aug-line .changed { color: var(--text-primary); font-weight: var(--weight-medium); }
  .aug-verb { flex-shrink: 0; color: var(--text-tertiary); }
  .aug-actions { display: contents; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-2); }
  .frame { display: flex; flex-direction: column; overflow: hidden; border-radius: var(--radius-md); border: 1px solid var(--line-subtle); background: var(--bg-raised); }
  .view { position: relative; aspect-ratio: 1; overflow: hidden; background: repeating-linear-gradient(45deg, var(--bg-inset) 0 6px, transparent 6px 12px), var(--bg-raised); }
  .canvas, .mosaic, .mix { position: absolute; inset: 0; }
  .canvas { transition: transform var(--dur-chart) var(--ease-standard), filter var(--dur-chart) var(--ease-standard); }
  .mosaic { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; }
  .cell { position: relative; overflow: hidden; }
  .tag { flex: 1; padding: var(--space-1) var(--space-2); border-top: 1px solid var(--line-subtle); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-variant-numeric: tabular-nums; }
  .tag .sep { margin: 0 var(--space-1); color: var(--text-tertiary); }
  @media (max-width: 1279px) { .aug { grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: var(--space-4); } }
  @media (max-width: 767px) {
    .aug-line.wide-only { display: none; }
    .aug-line.phone-only { display: block; padding-block: var(--space-2); white-space: normal; }
    .aug-line.phone-only > span { white-space: nowrap; }
    .aug { grid-template-columns: minmax(0, 1fr); }
    .aug-preview { position: static; order: -1; }
  }
`;
