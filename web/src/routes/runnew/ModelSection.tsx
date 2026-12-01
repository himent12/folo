// New run, section 2: FOLO v1/v2 family toggle, model size specification table (segmented on phones), and Start from weights.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import { computed, css, For, MediaQuery, signal } from 'fw';
import type { ArchFamily } from '$lib/api/types';
import { archFamily, archWithFamily } from '$lib/arch';
import { media } from '$lib/design/tokens';
import { compact, num } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { scoreText } from '$lib/scoreSummary';
import { latencyMs, latencyRange, measuredLatency } from '$lib/throughput';
import Field from '$lib/ui/Field.tsx';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import { arches, archesForFamily } from './estimate';
import type { RunNewState } from './state';

export type ModelSectionState = Pick<
  RunNewState,
  'arch' | 'weights' | 'folo2Supported' | 'tp' | 'oomRun' | 'was' | 'pickedPublished' | 'startHint' | 'pickedAbout' | 'errors' | 'weightChoices' | 'otherChoices' | 'publishedOptions' | 'scoreCtx' | 'pickWeights'
>;

export default function ModelSection(props: { s: ModelSectionState }) {
  const s = props.s;
  const sizesOpen = signal(false);
  const phone = new MediaQuery(media.phone, false);
  const aboutOpen = signal(false);
  const folo2Ok = () => s.folo2Supported.get() !== false;
  const family = computed<ArchFamily>(() => archFamily(s.arch.get()));
  const familyArches = computed(() => archesForFamily(family.get()));
  const selArch = computed(() => arches.find((a) => a.arch === s.arch.get()));
  const selHere = computed(() => (selArch.get() ? measuredLatency(s.tp.data, selArch.get()!.arch) : undefined));

  function switchFamily(next: ArchFamily) {
    if (next === 'folo2' && !folo2Ok()) return;
    const mapped = archWithFamily(s.arch.peek(), next);
    if (mapped !== s.arch.peek()) s.arch.set(mapped);
  }

  const archTable = () => (
    <>
      <div class="arches" role="radiogroup" aria-label="Model size">
        <div class="a-head" aria-hidden="true">
          <span class="a-head-lead">Size</span>
          <span>Params</span>
          <span>GFLOPs</span>
          <span class="a-head-lat">Latency</span>
          <span></span>
        </div>
        <For each={familyArches.get()} key={(a) => a.arch}>
          {(a) => {
            const on = () => a().arch === s.arch.get();
            const here = computed(() => measuredLatency(s.tp.data, a().arch));
            return (
              <label class="arch" class:on={on()}>
                <input type="radio" name="arch" value={a().arch} bind:group={s.arch} class="sr-only" />
                <span class="a-size">{a().size}</span>
                <Ident value={a().arch} class="a-name" />
                <span class="a-note">{a().note}</span>
                <span class="a-v a-params num">{compact(a().params)}</span>
                <span class="a-v a-flops num">{num(a().flops, 1)}</span>
                <span class="a-v lat">
                  {here.get() ? (
                    <>
                      <span class="num here">{num(here.get()!.latency_ms, 2)} ms</span>
                      <span class="a-src">measured</span>
                    </>
                  ) : a().ms !== undefined ? (
                    <>
                      <span class="num">{num(a().ms!, 2)} ms</span>
                      <span class="a-src">reference</span>
                    </>
                  ) : (
                    <>
                      <span class="faint" title="Not measured yet">—</span>
                      <span class="a-src" aria-hidden="true"></span>
                    </>
                  )}
                </span>
                <span class="tick" aria-hidden="true">
                  {on() ? <Check size={14} strokeWidth={2.25} /> : null}
                </span>
              </label>
            );
          }}
        </For>
      </div>
      <p class="ref num">
        <Meta>
          <span>Latency at 640 px, end to end</span>
          <span>reference: RTX 4080 SUPER, f32</span>
          <span>—: not measured yet</span>
        </Meta>
      </p>
    </>
  );

  return (
    <Panel title="2 · Model" id="sec-model" meta={s.was('model') ? `was ${s.oomRun.get()?.config.arch}` : undefined}>
      <div class="family-bar">
        <Segmented
          id="arch-family"
          label="Architecture family"
          size="sm"
          value={family.get()}
          onchange={switchFamily}
          describedby="arch-family-note"
          options={[
            { value: 'folo' as const, label: 'FOLO v1' },
            { value: 'folo2' as const, label: 'FOLO v2', disabled: !folo2Ok(), tip: folo2Ok() ? undefined : 'This server does not advertise folo2_arch support yet.' },
          ]}
        />
        <p class="family-note" id="arch-family-note">
          {!folo2Ok()
            ? 'FOLO v2 requires a server with folo2_arch support.'
            : family.get() === 'folo2'
              ? 'SPD stem · Rep-block backbone · HyperACE-Lite · IoU-aware head.'
              : 'Classic C3k2 + C2PSA detector family.'}
        </p>
      </div>
      {s.pickedPublished.get() ? (
        <p class="a-from" role="status">
          <Ident value={s.pickedPublished.get()!.arch} />, from <Ident value={s.pickedPublished.get()!.name} />.{' '}
          <span class="faint">The run trains the weights' size; another size starts from scratch.</span>
        </p>
      ) : null}
      {phone.current ? (
        <>
          {!sizesOpen.get() ? (
            <div class="a-pick">
              <Segmented id="arch-pick" label="Model size" bind:value={s.arch} options={familyArches.get().map((a) => ({ value: a.arch, label: a.size }))} />
              {selArch.get() ? (
                <p class="a-sel">
                  <Ident value={selArch.get()!.arch} /> {selArch.get()!.note}
                </p>
              ) : null}
            </div>
          ) : null}
          <details class="advanced a-compare" bind:open={sizesOpen}>
            <summary>
              <ChevronRight size={14} aria-hidden="true" /> Compare sizes <span class="faint">params, compute, latency</span>
            </summary>
            {archTable()}
            {selArch.get() && selHere.get() ? (
              <>
                <p class="a-lat num">
                  <Ident value={selArch.get()!.arch} /> measured here <span class="a-lat-v">{latencyMs(selHere.get()!.latency_ms)}</span>
                </p>
                <p class="a-specs num">
                  {latencyRange(selHere.get()!.latency_ms_low, selHere.get()!.latency_ms_high)} · {num(selHere.get()!.samples)} predictions · 640 px · {selHere.get()!.precision} · end to end
                </p>
              </>
            ) : null}
          </details>
        </>
      ) : (
        archTable()
      )}
      <div class="row2">
        <Field
          label="Start from"
          for="weights"
          hint={s.startHint.get()}
          error={s.errors.get().weights}
          aside={() => <>{s.pickedAbout.get() ? <InfoButton label="Where these weights come from" controls="weights-about" bind:open={aboutOpen} /> : null}</>}
        >
          <Select
            id="weights"
            bind:value={s.weights}
            onchange={s.pickWeights}
            invalid={!!s.errors.get().weights}
            options={[
              { value: 'none', label: FROM_SCRATCH },
              ...s.weightChoices.get().map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })),
              ...s.otherChoices.get().map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })),
              ...s.publishedOptions.get().map((m) => ({
                value: m.id,
                label: m.metrics ? `${m.name} · ${scoreText(m.metrics.map50_95, s.scoreCtx.get()(m))}` : m.name,
                group: 'Published weights',
                title: m.about,
                short: m.name,
              })),
            ]}
          />
        </Field>
        {s.pickedAbout.get() && aboutOpen.get() ? <p class="weights-about" id="weights-about">{s.pickedAbout.get()}</p> : null}
      </div>
    </Panel>
  );
}

css`
  .family-bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-3); margin-bottom: var(--space-3); }
  .family-note, .a-note, .a-specs { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .family-note, .a-note { min-width: 0; }
  .arches { display: grid; grid-template-columns: 28px auto minmax(0, 1fr) repeat(2, 64px) auto 28px; column-gap: var(--space-3); row-gap: var(--space-1); }
  .a-head, .arch { grid-column: 1 / -1; display: grid; grid-template-columns: subgrid; align-items: center; }
  .a-head { padding: 0 calc(var(--space-3) + 1px) var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); text-align: right; }
  .a-head-lead { grid-column: 1 / 4; text-align: left; }
  @media (min-width: 768px) { .a-head-lat { text-align: left; } }
  .arch {
    position: relative;
    min-height: 36px;
    padding: 0 var(--space-3);
    border-radius: var(--radius-md);
    border: 1px solid var(--line-default);
    background: var(--bg-raised);
    cursor: pointer;
    transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), box-shadow var(--dur-fast) var(--ease-standard);
  }
  .arch:hover { border-color: var(--line-strong); }
  .arch.on { background: var(--bg-active); box-shadow: var(--select-bar); }
  .arch:has(:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
  .tick { display: grid; color: var(--text-primary); }
  .a-size { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-semibold); }
  .arch :global(.a-name) { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .arch.on :global(.a-name) { color: var(--text-secondary); }
  @media (min-width: 768px) and (max-width: 1279px) {
    .arch { grid-template-rows: auto auto; row-gap: 0; padding-block: 6px; }
    .a-size, .a-v, .tick { grid-row: 1 / 3; }
    .arch :global(.a-name) { grid-column: 2 / 4; grid-row: 1; }
    .a-note { grid-column: 2 / 4; grid-row: 2; }
  }
  .a-v { font-size: var(--type-sm-size); text-align: right; white-space: nowrap; }
  .a-v.num, .lat .num { color: var(--text-secondary); }
  .arch.on .a-v.num, .arch.on .lat .num, .lat .num.here { color: var(--text-primary); }
  .a-src { display: inline-block; min-width: 10ch; margin-left: var(--space-2); text-align: left; color: var(--text-tertiary); }
  .ref { margin-top: var(--space-2); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .row2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-5); margin-top: var(--space-4); }
  .row2 > :global(*) { grid-column: 1; }
  .weights-about, .a-from, .a-lat { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .weights-about { margin-top: var(--space-2); max-inline-size: var(--measure); }
  .a-from { margin-bottom: var(--space-3); text-wrap: pretty; }
  .a-sel { margin-top: var(--space-2); color: var(--text-primary); }
  .a-sel :global(.ident) { margin-right: var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .a-lat { margin-top: var(--space-1); }
  .a-lat-v { color: var(--text-primary); font-weight: var(--weight-medium); }
  .a-compare[open] .arches { margin-top: var(--space-3); }
  .advanced { margin-top: var(--space-4); border-top: 1px solid var(--line-subtle); padding-top: var(--space-3); }
  .advanced summary { display: flex; align-items: center; gap: var(--space-2); height: var(--control-md); color: var(--text-secondary); font-weight: var(--weight-medium); cursor: pointer; list-style: none; border-radius: var(--radius-sm); }
  .advanced summary::-webkit-details-marker { display: none; }
  .advanced summary :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .advanced[open] summary :global(svg) { transform: rotate(90deg); }
  .advanced summary:hover { color: var(--text-primary); }
  .advanced summary .faint { font-weight: var(--weight-regular); }
  @media (pointer: coarse) { .advanced summary { height: 44px; } }
  @media (max-width: 767px) {
    .arches { grid-template-columns: 28px minmax(0, 1fr) repeat(2, 52px) 28px; column-gap: var(--space-2); }
    .a-head-lat, .a-note { display: none; }
    .a-head-lead { grid-column: 1 / 3; }
    .arch { min-height: 56px; grid-template-rows: auto auto; row-gap: 0; padding-block: 6px; }
    .a-size, .a-params, .a-flops, .tick { grid-row: 1 / 3; }
    .a-size { grid-column: 1; }
    .arch :global(.a-name) { grid-column: 2; grid-row: 1; }
    .a-params { grid-column: 3; }
    .a-flops { grid-column: 4; }
    .a-v.lat { grid-column: 2; grid-row: 2; text-align: left; }
    .tick { grid-column: 5; }
    .a-src { min-width: 0; margin-left: var(--space-1); }
    .row2 { grid-template-columns: minmax(0, 1fr); }
  }
`;
