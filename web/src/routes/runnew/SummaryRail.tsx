// Sticky Summary rail, narrow-screen Summary sheet, bottom Start dock, review rows, and disabled-Start jump line for New run.
import ArrowRight from '$icons/arrow-right';
import ChevronUp from '$icons/chevron-up';
import CircleAlert from '$icons/circle-alert';
import Play from '$icons/play';
import TriangleAlert from '$icons/triangle-alert';
import { css, For } from 'fw';
import { bytes, usdRange } from '$lib/format';
import { useLabel } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { dock } from '$lib/shell/dock';
import { sidebar } from '$lib/shell/sidebarState';
import { timeRange } from '$lib/throughput';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import Field from '$lib/ui/Field.tsx';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Spinner from '$lib/ui/Spinner';
import { tooltip } from '$lib/ui/tooltip';
import CliCommand from './CliCommand';
import EstimateFigures from './EstimateFigures';
import { START_KEYS, type RunNewState } from './state';
import { aheadLine, roughBytes, type ReviewRow } from './summary';
import { nameHint, runName, type FormErrors, type Jump } from './validation';

export interface WhyLineProps {
  id: string;
  cls?: string;
  why: { text: string; key: Jump; more?: number } | null;
  jump: (key: Jump) => void;
}

/** First validation error beside a disabled Start button; clicking jumps straight to its field. */
export function WhyLine(p: WhyLineProps) {
  return (
    <>
      {p.why ? (
        <p class={`why ${p.cls ?? ''}`} id={p.id} role={p.id === 'start-why' ? 'status' : undefined}>
          <CircleAlert size={14} strokeWidth={2} aria-hidden="true" />
          <button type="button" class="why-go" onclick={() => p.why && p.jump(p.why.key)}>
            {p.why?.text}
            {(p.why?.more ?? 0) > 0 ? <span class="why-more"> (+{p.why?.more} more)</span> : null}
            <ArrowRight size={12} strokeWidth={2} aria-hidden="true" />
          </button>
        </p>
      ) : null}
    </>
  );
}

function ReviewList(props: { withName: boolean; name: string; errors: FormErrors; review: ReviewRow[]; jump: (key: Jump) => void }) {
  const rows = () =>
    props.withName
      ? [{ key: 'name' as const, label: 'Run name', value: props.name.trim() || '—', warn: !!props.errors.name }, ...props.review]
      : props.review;
  return (
    <ul class="review" aria-label="Settings">
      <For each={rows()} key={(r) => r.key}>
        {(r) => (
          <li>
            <button
              type="button"
              class="rv"
              class:warn={!!r().warn}
              onclick={() => props.jump(r().key)}
              aria-label={`${r().label}: ${r().key === 'name' && !props.name.trim() ? 'none' : r().value}${r().warn ? ', needs attention' : ''}. Edit`}
            >
              <span class="rv-k">{r().label}</span>
              <span class="rv-end">
                {r().warn ? <CircleAlert class="rv-mark" size={14} strokeWidth={2} aria-hidden="true" /> : null}
                <span class="rv-v" class:mono={!!r().mono}>{r().value}</span>
              </span>
            </button>
          </li>
        )}
      </For>
    </ul>
  );
}

/** Desktop/laptop sticky Summary rail (full-width two-column summary below 1024 px). */
export function SummaryRail(props: { s: RunNewState }) {
  const s = props.s;
  return (
    <aside class="summary">
      <Panel title="Summary">
        <div class="sum">
          <div class="sum-col">
            <Field label="Run name" for="name" error={s.errors.get().name} hint={nameHint(s.name.get(), s.taken.get(), s.nameEdited.get()) ?? undefined}>
              <Input
                id="name"
                bind:value={s.name}
                oninput={() => s.nameEdited.set(true)}
                onblur={() => {
                  const n = runName(s.name.get());
                  if (n && n !== s.name.get()) s.name.set(n);
                }}
                invalid={!!s.errors.get().name}
                spellcheck="false"
                autocomplete="off"
              />
            </Field>
            <ReviewList withName={false} name={runName(s.name.get())} errors={s.errors.get()} review={s.review.get()} jump={s.jump} />
          </div>
          <div class="sum-col">
            <EstimateFigures s={s} where="rail" />
            {s.ahead.get() ? <p class="ahead">{aheadLine(s.ahead.get()!)}</p> : null}
            <div class="start" ref={s.startEl}>
              {s.noFit.get() && (s.fix.get() || s.fixLoading.get()) ? (
                <Button variant="primary" size="lg" block loading={s.fixLoading.get()} onclick={() => s.fix.get() && s.applyFix(s.fix.get()!)}>
                  {s.fix.get() ? `${useLabel(s.fix.get()!)}${s.fix.get()!.vram !== undefined ? ` · ${roughBytes(s.fix.get()!.vram!)}` : ''}` : 'Finding settings that fit'}
                </Button>
              ) : null}
              <span class="start-tip" use:tooltip={{ text: s.startLabel.get(), keys: START_KEYS }}>
                <Button
                  type="submit"
                  variant={s.noFit.get() ? 'secondary' : 'primary'}
                  size="lg"
                  icon={Play}
                  block
                  loading={s.submitting.get()}
                  disabled={!s.valid.get()}
                  aria-describedby={[s.showWhy.get() ? 'start-why' : '', s.noFit.get() ? 'rail-nofit' : ''].filter(Boolean).join(' ') || undefined}
                >
                  {s.startLabel.get()}
                </Button>
              </span>
              <WhyLine id="start-why" why={s.showWhy.get() ? s.why.get() : null} jump={s.jump} />
            </div>
            <CliCommand
              cliParts={s.cli.parts.get()}
              cli={s.cli.line.get()}
              cliPlaceholder={s.cli.placeholder.get()}
              onCpu={s.onCpu.get()}
              onCloud={s.onCloud.get()}
              pending={!s.prefilled.get() ? 'Loading run settings…' : s.pendingWeights.get() ? 'Waiting for linked weights to load…' : null}
              seedMissing={!!s.errors.get().seed}
              cloudBlocked={s.cliBlocked.get()}
              cloudServer={s.cloudServerUrl.get()}
            />
          </div>
        </div>
      </Panel>
    </aside>
  );
}

/** Narrow-screen Summary dialog inside `<form>` so its Start button submits the form cleanly. */
export function SummarySheet(props: { s: RunNewState }) {
  const s = props.s;
  const hasFix = () => s.noFit.get() && (s.fix.get() || s.fixLoading.get());
  return (
    <Dialog
      bind:open={s.sumOpen}
      title="Summary"
      size="sm"
      footer={() => (
        <>
          <Button variant="ghost" onclick={() => s.sumOpen.set(false)}>Keep editing</Button>
          <Button
            type="submit"
            variant={hasFix() ? undefined : 'primary'}
            icon={Play}
            loading={s.submitting.get()}
            disabled={!s.valid.get()}
            aria-describedby={[s.showWhy.get() ? 'sheet-why' : '', hasFix() ? 'sheet-nofit' : ''].filter(Boolean).join(' ') || undefined}
          >
            {s.startLabel.get()}
          </Button>
          {hasFix() ? (
            <Button variant="primary" loading={s.fixLoading.get()} onclick={() => s.fix.get() && s.applyFix(s.fix.get()!)}>
              {s.fix.get() ? useLabel(s.fix.get()!) : 'Finding a fit'}
            </Button>
          ) : null}
        </>
      )}
    >
      <div class="sum">
        <ReviewList withName name={runName(s.name.get())} errors={s.errors.get()} review={s.review.get()} jump={s.jump} />
        <EstimateFigures s={s} where="sheet" />
        {s.ahead.get() ? <p class="ahead">{aheadLine(s.ahead.get()!)}</p> : null}
        <WhyLine id="sheet-why" why={s.showWhy.get() ? s.why.get() : null} jump={s.jump} />
      </div>
    </Dialog>
  );
}

/** Narrow-screen fixed bottom dock showing the estimate (opening the Summary sheet) and Start or OOM fix action. */
export function StartDock(props: { s: RunNewState }) {
  const s = props.s;
  return (
    <div
      use:dock
      data-tip-chrome
      class="dock cta-row"
      class:away={s.startVisible.get()}
      role="region"
      aria-label="Start training"
      inert={s.startVisible.get()}
      style={{ '--dock-left': sidebar.collapsed ? 'var(--size-sidebar-collapsed)' : 'var(--size-sidebar)' }}
    >
      {s.showWhy.get() && s.why.get() ? (
        <WhyLine id="dock-why" cls="dock-why" why={s.why.get()} jump={s.jump} />
      ) : (
        <button type="button" class="dock-est num" aria-haspopup="dialog" aria-label="Show the run summary" onclick={() => s.sumOpen.set(true)}>
          <Meta>
            <span class:rough={s.shown.get().rough || !s.estReady.get()} class:stale={s.estStale.get()}>
              {s.estReady.get() && s.estStale.get() ? <span class="dock-spin"><Spinner size={12} /></span> : null}
              {s.estReady.get() ? timeRange(s.shown.get().lo, s.shown.get().hi) : 'Estimating…'}
            </span>
            {s.estReady.get() && s.cloudCost.get() ? <span class:stale={s.estStale.get()}>{usdRange(s.cloudCost.get()!.lo, s.cloudCost.get()!.hi)}</span> : null}
            {s.estReady.get() && s.memShown.get() ? (
              <span class:stale={s.estStale.get()}>
                {s.noFit.get() && s.gpuMem.get() ? `${roughBytes(s.vram.get())} / ${bytes(s.gpuMem.get(), prefs.units)}` : `${roughBytes(s.vram.get())} GPU memory`}
              </span>
            ) : null}
            {s.estReady.get() && s.noFit.get() ? (
              <span class="dock-warn danger"><TriangleAlert size={12} aria-hidden="true" />Likely won't fit</span>
            ) : null}
            {s.short.get() ? (
              <span class="dock-warn"><TriangleAlert size={12} aria-hidden="true" />{s.short.get()!.scratch ? 'Too short to learn' : 'Mostly warmup'}</span>
            ) : null}
            {s.dataset.get() ? (
              <span class="faint">
                <Meta line>
                  <span>{s.dataset.get()!.name}</span>
                  <Ident value={s.arch.get()} />
                </Meta>
              </span>
            ) : null}
          </Meta>
          <span class="dock-more"><ChevronUp size={14} strokeWidth={1.75} aria-hidden="true" /></span>
        </button>
      )}
      {s.noFit.get() && (s.fix.get() || s.fixLoading.get()) ? (
        <Button variant="primary" size="lg" loading={s.fixLoading.get()} onclick={() => s.fix.get() && s.applyFix(s.fix.get()!)}>
          {s.fix.get() ? useLabel(s.fix.get()!) : 'Finding a fit'}
        </Button>
      ) : (
        <span class="start-tip" use:tooltip={{ text: s.startLabel.get(), keys: START_KEYS }}>
          <Button type="submit" variant="primary" size="lg" icon={Play} loading={s.submitting.get()} disabled={!s.valid.get()} aria-describedby={s.showWhy.get() ? 'dock-why' : undefined}>
            {s.startLabel.get()}
          </Button>
        </span>
      )}
    </div>
  );
}

css`
  .summary { position: sticky; top: calc(var(--size-topbar) + var(--space-4)); }
  .sum, .sum-col { display: grid; align-content: start; gap: var(--space-4); min-width: 0; }
  .start .start-tip { display: block; }
  .dock .start-tip { display: inline-flex; }
  .ahead { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .review { display: grid; grid-template-columns: minmax(0, 1fr); margin: calc(-1 * var(--space-1)) calc(-1 * var(--space-2)) 0; }
  .rv { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); width: 100%; height: 28px; padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); text-align: left; transition: background-color var(--dur-fast) var(--ease-standard); }
  .rv:hover { background: var(--bg-hover); }
  .rv:focus-visible { outline-offset: -2px; }
  .rv-k { flex-shrink: 0; color: var(--text-tertiary); }
  .rv-v { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-primary); }
  .rv-end { display: flex; align-items: center; gap: var(--space-1); min-width: 0; }
  .rv-end :global(.rv-mark) { flex-shrink: 0; color: var(--danger-solid); }
  .why { display: flex; align-items: flex-start; gap: var(--space-2); margin-top: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .why > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--danger-solid); }
  .why-go { display: inline; min-width: 0; color: inherit; text-align: left; text-decoration: underline; text-decoration-color: color-mix(in srgb, currentColor 40%, transparent); text-underline-offset: 3px; border-radius: var(--radius-xs); }
  .why-go:hover { text-decoration-color: currentColor; }
  .why-go :global(svg) { display: inline; margin-left: var(--space-1); vertical-align: -1px; color: var(--text-tertiary); }
  .why-more, .dock-est .stale { color: var(--text-tertiary); }
  .dock-spin { display: inline-flex; margin-right: var(--space-1); vertical-align: -2px; }
  .dock, .dock-est .faint { display: none; }
  @media (pointer: coarse) {
    .rv.rv { height: 44px; }
    .why { align-items: center; }
    .why > :global(svg) { margin-top: 0; }
    .why-go { display: inline-block; min-height: 44px; padding-block: var(--space-3); }
  }
  @media (max-width: 1023px) {
    .summary { position: static; }
    .summary .sum { grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-6); }
    .dock-why { flex: 1; min-width: 0; margin-top: 0; }
    .dock {
      position: fixed;
      left: var(--dock-left, 0);
      right: 0;
      bottom: 0;
      z-index: var(--z-sticky);
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: var(--space-4);
      padding: var(--space-3) var(--space-4);
      background: color-mix(in srgb, var(--bg-app) 90%, transparent);
      backdrop-filter: blur(12px) saturate(1.4);
      border-top: 1px solid var(--line-subtle);
      transition: transform var(--dur-base) var(--ease-out), opacity var(--dur-base) var(--ease-out);
    }
    .dock.away { transform: translateY(100%); opacity: 0; }
    .dock-est { display: flex; align-items: center; gap: var(--space-3); min-height: var(--control-lg); padding: 0 var(--space-2); border-radius: var(--radius-md); color: var(--text-secondary); font-size: var(--type-sm-size); text-align: left; }
    .dock-est:hover { background: var(--bg-hover); color: var(--text-primary); }
    .dock-more { display: grid; color: var(--text-tertiary); }
    .dock-warn { display: inline-flex; align-items: center; gap: var(--space-1); color: var(--text-secondary); }
    .dock-warn > :global(svg) { color: var(--warning-text); }
    .dock-warn.danger > :global(svg) { color: var(--danger-text); }
  }
  @media (max-width: 767px) {
    .summary .sum { grid-template-columns: minmax(0, 1fr); }
    .dock { left: 0; bottom: calc(var(--tabbar-h) + env(safe-area-inset-bottom)); display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: var(--space-3); padding: var(--space-2) var(--space-4); }
    .dock-est { position: relative; flex-wrap: wrap; gap: 0 var(--space-3); min-width: 0; margin-left: calc(-1 * var(--space-2)); padding: var(--space-1) var(--space-6) var(--space-1) var(--space-2); line-height: var(--type-sm-line); }
    .dock-more { position: absolute; right: var(--space-2); top: 50%; transform: translateY(-50%); }
    .dock-est .faint { display: block; flex-basis: 100%; font-size: var(--type-sm-size); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  }
`;
