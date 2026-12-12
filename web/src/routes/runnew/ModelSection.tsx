// New run, sections 1 & 2: dataset cards (phone select below 768 px), FOLO v1/v2 family toggle, model size table, and Start from weights.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import CircleAlert from '$icons/circle-alert';
import Info from '$icons/info';
import { bindable, computed, css, For, Index, MediaQuery, signal } from 'fw';
import type { Resource } from '$lib/api/resource';
import type { ArchFamily } from '$lib/api/types';
import { archFamily, archWithFamily } from '$lib/arch';
import { media } from '$lib/design/tokens';
import ClassStrip from '$lib/detect/ClassStrip';
import { compact, count, num } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { scoreText } from '$lib/scoreSummary';
import { latencyMs, latencyRange, measuredLatency } from '$lib/throughput';
import Badge from '$lib/ui/Badge';
import { balanced } from '$lib/ui/balancedGrid';
import Field from '$lib/ui/Field.tsx';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import { PROBLEM_LABEL, type ListedDataset } from '../datasets/problem';
import { noValNote, type FormErrors } from './draft';
import { arches, archesForFamily } from './estimate';
import type { RunNewState } from './state';

export interface DatasetSectionProps { datasets: Resource<ListedDataset[]>; datasetId: string; dataset: ListedDataset | undefined; errors: FormErrors; }

/** New run, section 1: dataset cards from 768 px up and a compact select with summary on phones. */
export function DatasetSection(props: DatasetSectionProps) {
  const datasetId = bindable(props, 'datasetId');
  const note = () => (!props.errors.dataset && props.dataset && !props.dataset.problem ? noValNote(props.dataset) : null);

  return (
    <Panel title="1 · Dataset" id="sec-data">
      {!props.datasets.data ? (
        <div class="cards" use:balanced={{ n: 3, min: 184, gap: 8 }}><Index each={[0, 1, 2]}>{() => <Skeleton h="88px" r="var(--radius-md)" />}</Index></div>
      ) : (
        <>
          <div class="ds-pick">
            <Select id="dataset-pick" label="Dataset" bind:value={datasetId} invalid={!!props.errors.dataset} describedby={note() ? 'dataset-note' : undefined}
              options={props.datasets.data!.map((d) => ({ value: d.id, label: d.problem ? `${d.name} (${PROBLEM_LABEL[d.problem]})` : d.name }))} />
            {props.dataset && !props.dataset.problem ? (
              <p class="ds-line num"><Meta><span>{num(props.dataset.splits.train)} train</span><span>{num(props.dataset.splits.val)} val</span><span>{count(props.dataset.classes.length, 'class')}</span><span>{props.dataset.format}</span></Meta></p>
            ) : null}
          </div>
          <div class="cards" role="radiogroup" aria-label="Dataset" aria-invalid={props.errors.dataset ? 'true' : undefined} aria-describedby={props.errors.dataset ? 'dataset-error' : note() ? 'dataset-note' : undefined} use:balanced={{ n: props.datasets.data!.length, min: 184, gap: 8 }}>
            <For each={props.datasets.data!} key={(d) => d.id}>
              {(d) => {
                const on = () => d().id === datasetId.get();
                return (
                  <div class="card" class:on={on()}>
                    <label class="c-hit">
                      <input type="radio" name="dataset" value={d().id} bind:group={datasetId} class="sr-only" />
                      <span class="c-top">
                        <span class="c-name">{on() ? <span class="tick" aria-hidden="true"><Check size={14} strokeWidth={2.25} /></span> : null}{d().name}</span>
                        {d().problem ? <Badge tone="warning">{PROBLEM_LABEL[d().problem!]}</Badge> : <span class="c-fmt">{d().format}</span>}
                      </span>
                      <span class="c-meta num"><Meta><span>{compact(d().splits.train)} train</span><span>{compact(d().splits.val)} val</span><span>{count(d().classes.length, 'class')}</span></Meta></span>
                    </label>
                    {d().stats ? <span class="c-strip"><ClassStrip dataset={d().name} counts={d().stats!.class_counts} classes={d().classes} height={4} named /></span> : null}
                  </div>
                );
              }}
            </For>
          </div>
          {props.errors.dataset ? (
            <p class="ds-error" id="dataset-error" role="alert">
              <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>{props.errors.dataset}{props.dataset && !props.dataset.problem ? ' Training needs images in a train split: pick another dataset, or add training images to this one.' : ''}</span>
            </p>
          ) : null}
          <div aria-live="polite">
            {note() ? <p class="ds-note" id="dataset-note"><Info size={14} strokeWidth={1.75} aria-hidden="true" /><span>{note()}</span></p> : null}
          </div>
        </>
      )}
    </Panel>
  );
}

export type ModelSectionState = Pick<RunNewState, 'arch' | 'weights' | 'folo2Supported' | 'tp' | 'oomRun' | 'was' | 'pickedPublished' | 'startHint' | 'pickedAbout' | 'errors' | 'weightChoices' | 'otherChoices' | 'publishedOptions' | 'scoreCtx' | 'pickWeights'>;

/** New run, section 2: FOLO v1/v2 family toggle, model size specification table (segmented on phones), and Start from weights. */
export default function ModelSection(props: { s: ModelSectionState }) {
  const s = props.s, sizesOpen = signal(false), aboutOpen = signal(false), phone = new MediaQuery(media.phone, false);
  const folo2Ok = () => s.folo2Supported.get() !== false;
  const family = computed<ArchFamily>(() => archFamily(s.arch.get())), familyArches = computed(() => archesForFamily(family.get()));
  const selArch = computed(() => arches.find((a) => a.arch === s.arch.get()));
  const selHere = computed(() => (selArch.get() ? measuredLatency(s.tp.data, selArch.get()!.arch) : undefined));
  const switchFamily = (next: ArchFamily) => { if (next === 'folo2' && !folo2Ok()) return; const mapped = archWithFamily(s.arch.peek(), next); if (mapped !== s.arch.peek()) s.arch.set(mapped); };

  const archTable = () => (
    <>
      <div class="arches" role="radiogroup" aria-label="Model size">
        <div class="a-head" aria-hidden="true"><span class="a-head-lead">Size</span><span>Params</span><span>GFLOPs</span><span class="a-head-lat">Latency</span><span></span></div>
        <For each={familyArches.get()} key={(a) => a.arch}>
          {(a) => {
            const on = () => a().arch === s.arch.get(), here = computed(() => measuredLatency(s.tp.data, a().arch));
            return (
              <label class="arch" class:on={on()}>
                <input type="radio" name="arch" value={a().arch} bind:group={s.arch} class="sr-only" />
                <span class="a-size">{a().size}</span>
                <Ident value={a().arch} class="a-name" />
                <span class="a-note">{a().note}</span>
                <span class="a-v a-params num">{compact(a().params)}</span>
                <span class="a-v a-flops num">{num(a().flops, 1)}</span>
                <span class="a-v lat">
                  {here.get() ? <><span class="num here">{num(here.get()!.latency_ms, 2)} ms</span><span class="a-src">measured</span></>
                    : a().ms !== undefined ? <><span class="num">{num(a().ms!, 2)} ms</span><span class="a-src">reference</span></>
                      : <><span class="faint" title="Not measured yet">—</span><span class="a-src" aria-hidden="true"></span></>}
                </span>
                <span class="tick" aria-hidden="true">{on() ? <Check size={14} strokeWidth={2.25} /> : null}</span>
              </label>
            );
          }}
        </For>
      </div>
      <p class="ref num"><Meta><span>Latency at 640 px, end to end</span><span>reference: RTX 4080 SUPER, f32</span><span>—: not measured yet</span></Meta></p>
    </>
  );

  return (
    <Panel title="2 · Model" id="sec-model" meta={s.was('model') ? `was ${s.oomRun.get()?.config.arch}` : undefined}>
      <div class="family-bar">
        <Segmented id="arch-family" label="Architecture family" size="sm" value={family.get()} onchange={switchFamily} describedby="arch-family-note"
          options={[{ value: 'folo' as const, label: 'FOLO v1' }, { value: 'folo2' as const, label: 'FOLO v2', disabled: !folo2Ok(), tip: folo2Ok() ? undefined : 'This server does not advertise folo2_arch support yet.' }]} />
        <p class="family-note" id="arch-family-note">
          {!folo2Ok() ? 'This server supports FOLO v1. Connect to a server with folo2_arch support to use v2.'
            : family.get() === 'folo2' ? 'Use v2 weights or start from scratch. Compare sizes to check compute and latency.'
            : 'Choose v1 to reuse v1 weights. For a first run, try the smallest size to keep compute low.'}
        </p>
      </div>
      {s.pickedPublished.get() ? (
        <p class="a-from" role="status"><Ident value={s.pickedPublished.get()!.arch} />, from <Ident value={s.pickedPublished.get()!.name} />. <span class="faint">The run trains the weights' size; another size starts from scratch.</span></p>
      ) : null}
      {phone.current ? (
        <>
          {!sizesOpen.get() ? (
            <div class="a-pick">
              <Segmented id="arch-pick" label="Model size" bind:value={s.arch} options={familyArches.get().map((a) => ({ value: a.arch, label: a.size }))} />
              {selArch.get() ? <p class="a-sel"><Ident value={selArch.get()!.arch} /> {selArch.get()!.note}</p> : null}
            </div>
          ) : null}
          <details class="advanced a-compare" bind:open={sizesOpen}>
            <summary><ChevronRight size={14} aria-hidden="true" /> Compare sizes <span class="faint">params, compute, latency</span></summary>
            {archTable()}
            {selArch.get() && selHere.get() ? (
              <>
                <p class="a-lat num"><Ident value={selArch.get()!.arch} /> measured here <span class="a-lat-v">{latencyMs(selHere.get()!.latency_ms)}</span></p>
                <p class="a-specs num">{latencyRange(selHere.get()!.latency_ms_low, selHere.get()!.latency_ms_high)} · {num(selHere.get()!.samples)} predictions · 640 px · {selHere.get()!.precision} · end to end</p>
              </>
            ) : null}
          </details>
        </>
      ) : archTable()}
      <div class="row2">
        <Field label="Start from" for="weights" hint={s.startHint.get()} error={s.errors.get().weights} aside={() => <>{s.pickedAbout.get() ? <InfoButton label="Where these weights come from" controls="weights-about" bind:open={aboutOpen} /> : null}</>}>
          <Select id="weights" bind:value={s.weights} onchange={s.pickWeights} invalid={!!s.errors.get().weights}
            options={[
              { value: 'none', label: FROM_SCRATCH },
              ...s.weightChoices.get().map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })),
              ...s.otherChoices.get().map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })),
              ...s.publishedOptions.get().map((m) => ({ value: m.id, label: m.metrics ? `${m.name} · ${scoreText(m.metrics.map50_95, s.scoreCtx.get()(m))}` : m.name, group: 'Published weights', title: m.about, short: m.name })),
            ]} />
        </Field>
        {s.pickedAbout.get() && aboutOpen.get() ? <p class="weights-about" id="weights-about">{s.pickedAbout.get()}</p> : null}
      </div>
    </Panel>
  );
}

css`
  .ds-error, .ds-note { display: flex; align-items: flex-start; gap: var(--space-1); margin-top: var(--space-2); max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--danger-text); }
  .ds-note { color: var(--text-secondary); }
  .ds-error > :global(svg), .ds-note > :global(svg) { flex-shrink: 0; margin-top: 1px; }
  .cards { display: grid; grid-template-columns: repeat(var(--cols, 1), minmax(0, 1fr)); gap: var(--space-2); }
  .card { position: relative; display: grid; grid-template-rows: 1fr auto; gap: 6px; padding: var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-raised); cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), box-shadow var(--dur-fast) var(--ease-standard); }
  .card:hover { border-color: var(--line-control); }
  .card.on { background: var(--bg-selected); border-color: var(--accent-line); }
  .card .tick { display: inline-grid; place-items: center; width: 16px; height: 16px; margin-right: var(--space-1-5); vertical-align: -2px; border-radius: 50%; color: var(--accent-on); background: var(--accent-solid); }
  .card:has(input:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
  .c-hit { display: grid; align-content: start; gap: 6px; cursor: pointer; }
  .c-hit::after { content: ''; position: absolute; inset: 0; border-radius: inherit; }
  .c-strip { position: relative; z-index: 1; }
  .c-top { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-2); }
  .c-name { font-size: var(--type-md-size); font-weight: var(--weight-semibold); min-width: 0; overflow-wrap: anywhere; }
  .c-fmt { font-size: var(--type-sm-size); text-transform: uppercase; color: var(--text-secondary); }
  .c-meta { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .ds-pick { display: none; }
  .ds-line { margin-top: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .family-bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-3); margin-bottom: var(--space-3); }
  .family-note, .a-note, .a-specs { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .family-note, .a-note { min-width: 0; }
  .arches { display: grid; grid-template-columns: 28px auto minmax(0, 1fr) repeat(2, 64px) auto 28px; column-gap: var(--space-3); row-gap: var(--space-1); }
  .a-head, .arch { grid-column: 1 / -1; display: grid; grid-template-columns: subgrid; align-items: center; }
  .a-head { padding: 0 calc(var(--space-3) + 1px) var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); text-align: right; }
  .a-head-lead { grid-column: 1 / 4; text-align: left; }
  @media (min-width: 768px) { .a-head-lat { text-align: left; } }
  .arch { position: relative; min-height: 40px; padding: 0 var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-raised); cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), box-shadow var(--dur-fast) var(--ease-standard); }
  .arch:hover { border-color: var(--line-control); }
  .arch.on { background: var(--bg-selected); border-color: var(--accent-line); }
  .arch:has(:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
  .arch .tick { display: grid; color: var(--accent-text); }
  .arch.on .a-size { color: var(--accent-text); }
  .a-size { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-semibold); }
  .arch :global(.a-name) { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .arch.on :global(.a-name) { color: var(--text-secondary); }
  @media (min-width: 768px) and (max-width: 1279px) {
    .arch { grid-template-rows: auto auto; row-gap: 0; padding-block: 6px; }
    .a-size, .a-v, .arch .tick { grid-row: 1 / 3; }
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
    .ds-pick { display: block; }
    .ds-pick :global(select) { height: 44px; }
    .cards { display: none; }
    .arches { grid-template-columns: 28px minmax(0, 1fr) repeat(2, 52px) 28px; column-gap: var(--space-2); }
    .a-head-lat, .a-note { display: none; }
    .a-head-lead { grid-column: 1 / 3; }
    .arch { min-height: 56px; grid-template-rows: auto auto; row-gap: 0; padding-block: 6px; }
    .a-size, .a-params, .a-flops, .arch .tick { grid-row: 1 / 3; }
    .a-size { grid-column: 1; }
    .arch :global(.a-name) { grid-column: 2; grid-row: 1; }
    .a-params { grid-column: 3; }
    .a-flops { grid-column: 4; }
    .a-v.lat { grid-column: 2; grid-row: 2; text-align: left; }
    .arch .tick { grid-column: 5; }
    .a-src { min-width: 0; margin-left: var(--space-1); }
    .row2 { grid-template-columns: minmax(0, 1fr); }
  }
`;
