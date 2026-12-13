// Sticky Summary rail, narrow-screen Summary sheet, bottom Start dock, estimate figures, review rows, and disabled-Start jump line.
import ArrowRight from '$icons/arrow-right';
import ChevronRight from '$icons/chevron-right';
import ChevronUp from '$icons/chevron-up';
import CircleAlert from '$icons/circle-alert';
import Copy from '$icons/copy';
import Play from '$icons/play';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, effect, For, Index, signal } from 'fw';
import { limitText, validHours } from '$lib/cloud';
import { bytes, count, num, usdRange } from '$lib/format';
import { useLabel } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { dock } from '$lib/shell/dock';
import { sidebar } from '$lib/shell/sidebarState';
import { timeRange } from '$lib/throughput';
import { SHELL, withAutoBatch } from '$lib/trainCli';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import Field from '$lib/ui/Field.tsx';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import Spinner from '$lib/ui/Spinner';
import { tooltip } from '$lib/ui/tooltip';
import { copyWithToast } from '../routeUi';
import { accumulationText } from '../run/runModel';
import { nameHint, runName, type FormErrors, type Jump } from './draft';
import { aheadLine, roughBytes, type ReviewRow } from './estimate';
import { START_KEYS, type RunNewState } from './state';

interface WhyLineProps { id: string; cls?: string; why: { text: string; key: Jump; more?: number } | null; jump: (key: Jump) => void; }
type EstimateFiguresState = Pick<RunNewState, 'noFigures' | 'estReady' | 'sched' | 'batchN' | 'est' | 'stepsOpen' | 'shown' | 'estStale' | 'estimating' | 'memShown' | 'vram' | 'onCloud' | 'cloudPick' | 'cloudCost' | 'gpuMem' | 'scale' | 'onCpu' | 'vramLevel' | 'vramPct' | 'noFit' | 'fix' | 'fixLoading' | 'short' | 'shortWhy' | 'epochs'>;

const hasFix = (s: RunNewState) => s.noFit.get() && !!(s.fix.get() || s.fixLoading.get());
const joinIds = (...xs: (string | false)[]) => xs.filter(Boolean).join(' ') || undefined;

function FixBtn(p: { s: RunNewState; size?: 'lg'; block?: boolean; withVram?: boolean; loadingText: string }) {
  const f = () => p.s.fix.get();
  return (
    <Button variant="primary" size={p.size} block={p.block} loading={p.s.fixLoading.get()} onclick={() => f() && p.s.applyFix(f()!)}>
      {f() ? `${useLabel(f()!)}${p.withVram && f()!.vram !== undefined ? ` · ${roughBytes(f()!.vram!)}` : ''}` : p.loadingText}
    </Button>
  );
}

function StartBtn(p: { s: RunNewState; variant?: 'primary' | 'secondary'; size?: 'lg'; block?: boolean; tip?: boolean; describedby?: string }) {
  const btn = () => (
    <Button type="submit" variant={p.variant} size={p.size} icon={Play} block={p.block} loading={p.s.submitting.get()} disabled={!p.s.valid.get()} aria-describedby={p.describedby}>
      {p.s.startLabel.get()}
    </Button>
  );
  return p.tip ? <span class="start-tip" use:tooltip={{ text: p.s.startLabel.get(), keys: START_KEYS }}>{btn()}</span> : btn();
}

/** Expandable CLI preview showing the equivalent `folo train` command with optional `--set auto_batch=true`. */
export function CliCommand(props: { cliParts: string[]; cli: string; cliPlaceholder: string | null; onCpu?: boolean; onCloud?: boolean; pending?: string | null; seedMissing?: boolean; cloudBlocked?: string | null; cloudServer?: string | null }) {
  const autoBatch = signal(false), autoDisabled = computed(() => !!props.onCpu || !!props.onCloud);
  const autoActive = computed(() => autoBatch.get() && !autoDisabled.get());
  const shown = computed(() => (autoActive.get() ? withAutoBatch(props.cliParts, props.cli) : { parts: props.cliParts, line: props.cli }));
  const blocked = () => props.pending || (props.seedMissing ? 'Enter a seed first: the command needs one.' : props.cloudBlocked ?? null);
  const copyLabel = () => (props.cliPlaceholder ? 'Copy template' : 'Copy command');
  return (
    <details class="cli">
      <summary><ChevronRight size={14} aria-hidden="true" />CLI command <span class="faint">the same run from a terminal</span></summary>
      {blocked() ? <p class="cli-note">{blocked()}</p> : (
        <>
          <div class="cli-top">
            <p class="cli-shell">In {SHELL}:</p>
            <label class="cli-auto" class:off={autoDisabled.get()} title={props.onCloud ? 'Auto-batch VRAM applies to local GPU runs only.' : undefined}>
              <input type="checkbox" data-auto-batch-toggle checked={autoActive.get()} disabled={autoDisabled.get()} onchange={(e) => autoBatch.set((e.currentTarget as HTMLInputElement).checked)} />
              <span>Auto-batch VRAM</span>
            </label>
          </div>
          {props.cliPlaceholder ? <p class="cli-req"><TriangleAlert size={14} aria-hidden="true" />Weights path required</p> : null}
          <div class="cli-body">
            <code aria-describedby={props.cliPlaceholder ? 'cli-note' : undefined}>
              <Index each={shown.get().parts}>
                {(p, i) => (
                  <span class="ln" class:cont={i > 0}>
                    {props.cliPlaceholder && p() === `--weights <path to ${props.cliPlaceholder}>`
                      ? <>{'--weights '}<span class="ph">{'<path to '}<span class="ph-file">{props.cliPlaceholder}</span>{'>'}</span></>
                      : p()}
                    {i < shown.get().parts.length - 1 ? ' `' : ''}
                  </span>
                )}
              </Index>
            </code>
            <span class="cli-copy">
              <Button size="sm" variant="ghost" icon={Copy} aria-label={copyLabel()} title={copyLabel()} onclick={() => void copyWithToast(shown.get().line, props.cliPlaceholder ? 'Template copied: replace the weights path' : 'Command copied')} />
            </span>
          </div>
          {autoActive.get() ? <p class="cli-note" data-auto-batch-note>CLI-only: probes GPU VRAM budget (80% target) via <span class="mono">--set auto_batch=true</span>; Start training still uses the selected numeric batch size.</p> : null}
          {props.cliPlaceholder ? <p class="cli-note" id="cli-note">Put the path of {props.cliPlaceholder} on the server in its place: this server does not report it.</p> : null}
          {props.onCloud && props.cloudServer ? <p class="cli-note">Targets <span class="mono">{props.cloudServer}</span>; if this server requires a token, set <span class="mono">FOLO_TOKEN</span> (or pass <span class="mono">--token</span>).</p> : null}
        </>
      )}
    </details>
  );
}

/** First validation error beside a disabled Start button; clicking jumps straight to its field. */
export function WhyLine(p: WhyLineProps) {
  return (
    <>
      {p.why ? (
        <p class={`why ${p.cls ?? ''}`} id={p.id} role={p.id === 'start-why' ? 'status' : undefined}>
          <CircleAlert size={14} strokeWidth={2} aria-hidden="true" />
          <button type="button" class="why-go" onclick={() => p.why && p.jump(p.why.key)}>
            {p.why?.text}{(p.why?.more ?? 0) > 0 ? <span class="why-more"> (+{p.why?.more} more)</span> : null}
            <ArrowRight size={12} strokeWidth={2} aria-hidden="true" />
          </button>
        </p>
      ) : null}
    </>
  );
}

/** Summary figures (rail and phone sheet): schedule, estimated time/basis, cloud cost/limit, GPU memory meter, and warnings. */
export function EstimateFigures(props: { s: EstimateFiguresState; where: string }) {
  const s = props.s;
  const swarm = () => s.onCloud.get() && s.cloudPick.width > 1;
  const stepsWhy = computed(() => {
    if (swarm()) return `Each GPU trains on a different share of the epoch. Steps use the largest share and a batch of ${s.batchN.get()} per GPU.`;
    const batches = `${num(s.est.get().stepsPerEpoch)} ${s.est.get().stepsPerEpoch === 1 ? 'batch' : 'batches'} of ${s.batchN.get()}`;
    return s.sched.get().accumulate > 1 ? `${batches} an epoch, ${s.sched.get().accumulate} to each optimizer step.` : `${batches} an epoch, one optimizer step each.`;
  });

  return (
    <>
      {s.noFigures.get() || !s.estReady.get() ? (
        <dl class="est" aria-busy={!s.noFigures.get() || undefined}>
          <dt>Schedule</dt><dd class="num">{s.noFigures.get() ? <NoValue label="no estimate" /> : <Skeleton w="88px" inline />}</dd>
          <dt>Est. time</dt><dd class="num" class:rough={!s.noFigures.get()}>{s.noFigures.get() ? <NoValue label="no estimate" /> : 'Estimating…'}</dd>
        </dl>
      ) : (
        <>
          <dl class="est">
            <dt>Schedule</dt>
            <dd class="num sched">
              <InfoButton label="How the steps are counted" controls={`${props.where}-steps-why`} bind:open={s.stepsOpen} class="steps" trigger={() => <>{count(s.sched.get().stepsPerEpoch, 'optimizer step')} <span class="faint">/ epoch</span></>} />
            </dd>
            {s.sched.get().accumulate > 1 ? <dd class="sched-acc num">{accumulationText(s.sched.get().accumulate, s.batchN.get())}</dd> : null}
            {s.stepsOpen.get() ? <dd class="steps-why" id={`${props.where}-steps-why`}>{stepsWhy.get()}</dd> : null}
            {swarm() ? <>
              <dt>GPU swarm</dt><dd class="num">{s.cloudPick.width} paid runtimes</dd>
              <dd class="cost-note">All GPUs use Colab compute units. Actual time depends on setup, synchronization and the slowest GPU.</dd>
            </> : null}
            <dt>{swarm() ? '1 GPU reference' : 'Est. time'}</dt>
            <dd class="num" class:rough={s.shown.get().rough} class:stale={s.estStale.get()} aria-busy={s.estimating.get() || undefined}>{timeRange(s.shown.get().lo, s.shown.get().hi)}</dd>
            <dd class="basis">
              <details class="est-how" class:stale={s.estStale.get()}>
                <summary>{s.estStale.get() ? <span class="updating"><Spinner size={12} />Updating…</span> : <span>{s.shown.get().basis}</span>}<ChevronRight size={12} strokeWidth={2} aria-hidden="true" /></summary>
                <dl class="how-list num">
                  <For each={s.shown.get().phases} key={(p) => p.phase}>
                    {(p) => <div><dt>{num(p().epochs)} {p().epochs === 1 ? 'epoch' : 'epochs'}, {p().phase === 'mosaic' ? 'mosaic' : 'no mosaic'}</dt><dd>{num(p().epoch_s, p().epoch_s < 10 ? 1 : 0)} s each · {num(p().train_imgs_per_s)} img/s</dd></div>}
                  </For>
                  <div><dt>Validation{s.shown.get().val.reference ? ', reference' : ''}</dt><dd>{count(s.shown.get().val.images, 'image')} · {num(s.shown.get().val.rate)} img/s</dd></div>
                  <div><dt>First epoch</dt><dd>+{num(s.shown.get().startup, 1)} s startup</dd></div>
                  {s.memShown.get() ? <div><dt>Peak GPU memory</dt><dd>{roughBytes(s.vram.get())} {s.shown.get().vramMeasured ? 'measured' : 'reference'}</dd></div> : null}
                </dl>
                <p class="how-note">{s.shown.get().how}{s.shown.get().updated ? ` Last measured ${s.shown.get().updated}.` : null}</p>
              </details>
            </dd>
            {s.onCloud.get() && s.cloudPick.offer.get() ? (
              <>
                {s.cloudCost.get() ? <><dt>Est. cost</dt><dd class="num" class:rough={s.shown.get().rough} class:stale={s.estStale.get()}>{usdRange(s.cloudCost.get()!.lo, s.cloudCost.get()!.hi)}</dd><dd class="cost-note">Training only: booting and the upload come on top.</dd></> : null}
                {validHours(s.cloudPick.hours.get()) ? <><dt>{s.cloudPick.offer.get()!.price_per_hour === null ? 'Stop after' : 'Est. at limit'}</dt><dd class="num">{limitText(s.cloudPick.offer.get()!.price_per_hour, s.cloudPick.hours.get()!)}</dd></> : null}
              </>
            ) : null}
            {s.memShown.get() ? (
              <><dt>Est. GPU memory</dt><dd class="num" class:stale={s.estStale.get()}>{roughBytes(s.vram.get())}{s.gpuMem.get() ? <> <span class="faint">/ {bytes(s.gpuMem.get(), prefs.units)}</span></> : null}</dd></>
            ) : null}
          </dl>
          {s.memShown.get() && !s.gpuMem.get() && s.onCloud.get() ? <p class="calib">The offer does not say how much memory its GPU has.</p> : null}
          {s.scale.get() > 1 && !s.onCpu.get() ? <p class="calib">Scaled up from the failed run's settings, which did not fit.</p> : null}
          {s.memShown.get() && s.gpuMem.get() ? <div class="vram" class:stale={s.estStale.get()} aria-hidden="true"><i class={s.vramLevel.get()} style:width={`${Math.round(Math.min(1, s.vramPct.get()) * 100)}%`}></i></div> : null}
          {s.noFit.get() ? (
            <p class="callout danger" id={`${props.where}-nofit`} role="alert">
              <TriangleAlert size={14} aria-hidden="true" />
              <span>Likely won't fit: {s.onCloud.get() && s.cloudPick.offer.get() ? `the ${s.cloudPick.offer.get()!.gpu}` : 'this GPU'} has {bytes(s.gpuMem.get(), prefs.units)}.{!s.fix.get() && !s.fixLoading.get() ? ' No smaller batch, image size or model fits with 10% to spare.' : null}</span>
            </p>
          ) : s.onCpu.get() ? (
            <p class="callout"><TriangleAlert size={14} aria-hidden="true" /><span>Training on the CPU is roughly 14× slower than on a GPU.</span></p>
          ) : null}
        </>
      )}
      {s.short.get() ? (
        <div class="short">
          <p class="callout">
            <TriangleAlert size={14} aria-hidden="true" />
            <span>{s.short.get()!.scratch ? `Too short to learn: ${count(s.short.get()!.steps, 'optimizer step')}.` : `Mostly warmup: ${num(s.short.get()!.warmup)} of ${count(s.short.get()!.steps, 'optimizer step')}.`}</span>
            <button type="button" class="more" aria-expanded={s.shortWhy.get()} aria-controls={`${props.where}-short-why`} onclick={() => s.shortWhy.set(!s.shortWhy.get())}>Why?</button>
          </p>
          {s.shortWhy.get() ? (
            <div class="short-why" id={`${props.where}-short-why`}>
              {s.short.get()!.scratch ? <p>{count(s.epochs.get(), 'epoch', 'epochs')} × {count(s.short.get()!.stepsPerEpoch, 'optimizer step')}. From scratch, a detector needs a few hundred, so expect an mAP near&nbsp;0.</p> : null}
              {s.short.get()!.warmupHeavy ? <p>Warmup takes {num(s.short.get()!.warmup)} of the {count(s.short.get()!.steps, 'optimizer step')}, so the learning rate peaks late.</p> : null}
              <button type="button" class="fix" onclick={() => s.epochs.set(s.short.get()!.epochs)}>Train {count(s.short.get()!.epochs, 'epoch', 'epochs')}</button>
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

function ReviewList(props: { withName: boolean; name: string; errors: FormErrors; review: ReviewRow[]; jump: (key: Jump) => void }) {
  const rows = () => (props.withName ? [{ key: 'name' as const, label: 'Run name', value: props.name.trim() || '—', warn: !!props.errors.name }, ...props.review] : props.review);
  return (
    <ul class="review" aria-label="Settings">
      <For each={rows()} key={(r) => r.key}>
        {(r) => (
          <li>
            <button type="button" class="rv" class:warn={!!r().warn} onclick={() => props.jump(r().key)} aria-label={`${r().label} ${r().key === 'name' && !props.name.trim() ? 'none' : r().value}${r().warn ? ', needs attention' : ''}. Edit`}>
              <span class="rv-k">{r().label}</span>{' '}
              <span class="rv-end">{r().warn ? <CircleAlert class="rv-mark" size={14} strokeWidth={2} aria-hidden="true" /> : null}<span class="rv-v" class:mono={!!r().mono}>{r().value}</span></span>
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
              <Input id="name" bind:value={s.name} oninput={() => s.nameEdited.set(true)} onblur={() => { const n = runName(s.name.get()); if (n && n !== s.name.get()) s.name.set(n); }} invalid={!!s.errors.get().name} spellcheck="false" autocomplete="off" />
            </Field>
            <ReviewList withName={false} name={runName(s.name.get())} errors={s.errors.get()} review={s.review.get()} jump={s.jump} />
          </div>
          <div class="sum-col">
            <EstimateFigures s={s} where="rail" />
            {s.ahead.get() ? <p class="ahead">{aheadLine(s.ahead.get()!)}</p> : null}
            <div class="start" ref={s.startEl}>
              {hasFix(s) ? <FixBtn s={s} size="lg" block withVram loadingText="Finding settings that fit" /> : null}
              <StartBtn s={s} variant={s.noFit.get() ? 'secondary' : 'primary'} size="lg" block tip describedby={joinIds(s.showWhy.get() && 'start-why', s.noFit.get() && 'rail-nofit')} />
              <WhyLine id="start-why" why={s.showWhy.get() ? s.why.get() : null} jump={s.jump} />
            </div>
            <CliCommand cliParts={s.cli.parts.get()} cli={s.cli.line.get()} cliPlaceholder={s.cli.placeholder.get()} onCpu={s.onCpu.get()} onCloud={s.onCloud.get()} pending={!s.prefilled.get() ? 'Loading run settings…' : s.pendingWeights.get() ? 'Waiting for linked weights to load…' : null} seedMissing={!!s.errors.get().seed} cloudBlocked={s.cliBlocked.get()} cloudServer={s.cloudServerUrl.get()} />
          </div>
        </div>
      </Panel>
    </aside>
  );
}

/** Narrow-screen Summary dialog inside `<form>` so its Start button submits the form cleanly. */
export function SummarySheet(props: { s: RunNewState }) {
  const s = props.s;
  return (
    <Dialog bind:open={s.sumOpen} title="Summary" size="sm" footer={() => (
      <>
        <Button variant="ghost" onclick={() => s.sumOpen.set(false)}>Keep editing</Button>
        <StartBtn s={s} variant={hasFix(s) ? undefined : 'primary'} describedby={joinIds(s.showWhy.get() && 'sheet-why', hasFix(s) && 'sheet-nofit')} />
        {hasFix(s) ? <FixBtn s={s} loadingText="Finding a fit" /> : null}
      </>
    )}>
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
  const s = props.s, dockHeight = signal(0), visible = signal(false), focused = signal(false);
  const away = computed(() => visible.get() && !focused.get());
  effect(() => {
    const el = s.startEl.get(), height = dockHeight.get();
    visible.set(false);
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const style = getComputedStyle(document.documentElement);
    const top = Math.ceil(parseFloat(style.scrollPaddingTop) || 0);
    const bottom = Math.max(height, Math.ceil(parseFloat(style.scrollPaddingBottom) || 0));
    const io = new IntersectionObserver((entries) => {
      const last = entries.at(-1);
      visible.set(!!last?.isIntersecting && last.intersectionRatio >= 1);
    }, { threshold: 1, rootMargin: `-${top}px 0px -${bottom}px 0px` });
    io.observe(el);
    return () => io.disconnect();
  });
  return (
    <div use:dock bind:offsetHeight={dockHeight} data-tip-chrome class="dock cta-row" class:away={away.get()}
      onfocusin={() => focused.set(true)} onfocusout={(e) => focused.set(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))}
      role="region" aria-label="Start training" inert={away.get()} style={{ '--dock-left': sidebar.collapsed ? 'var(--size-sidebar-collapsed)' : 'var(--size-sidebar)' }}>
      {s.showWhy.get() && s.why.get() ? <WhyLine id="dock-why" cls="dock-why" why={s.why.get()} jump={s.jump} /> : (
        <button type="button" class="dock-est num" aria-haspopup="dialog" onclick={() => s.sumOpen.set(true)}>
          <span class="sr-only">Show the run summary</span>{' '}
          <Meta>
            <span class:rough={s.shown.get().rough || !s.estReady.get()} class:stale={s.estStale.get()}>
              {s.estReady.get() && s.estStale.get() ? <span class="dock-spin"><Spinner size={12} /></span> : null}
              {s.onCloud.get() && s.cloudPick.width > 1 ? `${s.cloudPick.width} paid Colab GPUs` : s.estReady.get() ? timeRange(s.shown.get().lo, s.shown.get().hi) : 'Estimating…'}
            </span>
            {s.estReady.get() && s.cloudCost.get() ? <span class:stale={s.estStale.get()}>{usdRange(s.cloudCost.get()!.lo, s.cloudCost.get()!.hi)}</span> : null}
            {s.estReady.get() && s.memShown.get() ? <span class:stale={s.estStale.get()}>{s.noFit.get() && s.gpuMem.get() ? `${roughBytes(s.vram.get())} / ${bytes(s.gpuMem.get(), prefs.units)}` : `${roughBytes(s.vram.get())} GPU memory`}</span> : null}
            {s.estReady.get() && s.noFit.get() ? <span class="dock-warn danger"><TriangleAlert size={12} aria-hidden="true" />Likely won't fit</span> : null}
            {s.short.get() ? <span class="dock-warn"><TriangleAlert size={12} aria-hidden="true" />{s.short.get()!.scratch ? 'Too short to learn' : 'Mostly warmup'}</span> : null}
            {s.dataset.get() ? <span class="faint"><Meta line><span>{s.dataset.get()!.name}</span><Ident value={s.arch.get()} /></Meta></span> : null}
          </Meta>
          <span class="dock-more"><ChevronUp size={14} strokeWidth={1.75} aria-hidden="true" /></span>
        </button>
      )}
      {hasFix(s) ? <FixBtn s={s} size="lg" loadingText="Finding a fit" /> : <StartBtn s={s} variant="primary" size="lg" tip describedby={joinIds(s.showWhy.get() && 'dock-why')} />}
    </div>
  );
}

css`
  .summary { position: sticky; top: calc(var(--size-topbar) + var(--space-4)); }
  .start :global(.btn.lg) { --h: var(--control-xl); font-size: var(--type-md-size); }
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
  .est { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); display: grid; grid-template-columns: auto 1fr; gap: 6px var(--space-3); font-size: var(--type-sm-size); }
  .est dt, .how-list dt { color: var(--text-tertiary); }
  .est dd { text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .est dd.cost-note, .est dd.sched-acc, .est dd.steps-why, .est dd.basis { grid-column: 1 / -1; margin-top: -2px; white-space: normal; }
  .est dd.cost-note, .est dd.sched-acc, .est dd.steps-why { text-align: left; }
  .est dd.rough, .est dd.steps-why { color: var(--text-secondary); }
  .est dd.cost-note, .est dd.sched-acc, .est dd.stale, .est-how.stale .how-list dd { color: var(--text-tertiary); }
  .est dd.steps-why { text-wrap: pretty; }
  .est dd.basis, .est dd.sched { overflow: visible; }
  .updating { display: inline-flex; align-items: center; gap: var(--space-1); }
  .est-how summary { display: inline-flex; align-items: center; gap: 2px; max-width: 100%; border-radius: var(--radius-xs); color: var(--text-tertiary); cursor: pointer; list-style: none; }
  .est-how summary::-webkit-details-marker { display: none; }
  .est-how summary > span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .est-how summary :global(svg) { flex-shrink: 0; transition: transform var(--dur-fast) var(--ease-standard); }
  .est-how[open] summary :global(svg) { transform: rotate(90deg); }
  .est-how summary:hover { color: var(--text-secondary); }
  .how-list { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px var(--space-3); margin-top: var(--space-2); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); text-align: left; }
  .how-list > div { display: contents; }
  .how-list dd { align-self: start; color: var(--text-secondary); text-align: right; white-space: nowrap; }
  .how-note { max-inline-size: var(--measure); margin-top: var(--space-2); text-align: left; color: var(--text-tertiary); text-wrap: pretty; }
  .vram { height: 4px; margin-top: calc(-1 * var(--space-2)); border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  .vram i { display: block; height: 100%; background: var(--text-secondary); transition: width var(--dur-chart) var(--ease-standard); }
  .vram i.warning { background: var(--warning-solid); }
  .vram i.danger { background: var(--danger-solid); }
  .vram.stale i { background: var(--text-tertiary); }
  .callout { display: flex; align-items: flex-start; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); text-wrap: pretty; }
  .callout > :global(svg) { flex-shrink: 0; margin-top: 3px; /* grid-ok: the 14 px icon centred on the 20 px first line */ color: var(--warning-text); }
  .callout.danger > :global(svg) { color: var(--danger-text); }
  .callout > span { min-width: 0; }
  .short { display: grid; gap: var(--space-2); }
  .short-why { display: grid; justify-items: start; max-inline-size: calc(var(--measure) + 22px); gap: var(--space-2); padding-left: 22px; /* grid-ok: the icon (14) and the gap (8) */ font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); text-wrap: pretty; }
  .more, .fix { color: var(--text-primary); text-decoration: underline; text-underline-offset: 3px; border-radius: var(--radius-xs); }
  .more { flex-shrink: 0; text-decoration-color: color-mix(in srgb, currentColor 40%, transparent); }
  .fix { font-weight: var(--weight-medium); text-align: left; text-decoration-color: var(--line-strong); }
  .more:hover, .fix:hover { text-decoration-color: currentColor; }
  .calib { margin-top: calc(-1 * var(--space-1)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .cli { margin-top: calc(-1 * var(--space-1)); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .cli summary { display: flex; align-items: center; gap: var(--space-2); height: var(--control-md); color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); cursor: pointer; list-style: none; border-radius: var(--radius-sm); }
  .cli summary::-webkit-details-marker { display: none; }
  .cli summary :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .cli[open] summary :global(svg) { transform: rotate(90deg); }
  .cli summary:hover { color: var(--text-primary); }
  .cli summary .faint { font-weight: var(--weight-regular); }
  .cli-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); margin-top: var(--space-2); }
  .cli-shell, .cli-note { color: var(--text-tertiary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .cli-note { margin-top: var(--space-2); }
  .cli-auto { display: inline-flex; align-items: center; gap: 6px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); cursor: pointer; user-select: none; }
  .cli-auto.off { color: var(--text-disabled); cursor: not-allowed; }
  .cli-auto input { accent-color: var(--accent-solid); }
  .cli-body { position: relative; margin-top: var(--space-1); }
  .cli-body code { display: block; padding: var(--space-2) var(--space-8) var(--space-2) var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); font-family: var(--font-mono); font-size: var(--type-sm-size); line-height: 18px; color: var(--text-secondary); white-space: pre-wrap; overflow-wrap: anywhere; }
  .ln { display: block; padding-left: 4ch; text-indent: -4ch; }
  .ln.cont { padding-left: 6ch; }
  .ph { color: var(--text-tertiary); }
  .ph-file { display: inline-block; max-width: 100%; text-indent: 0; }
  .cli-req { display: flex; align-items: center; gap: var(--space-2); margin-top: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .cli-req > :global(svg) { flex-shrink: 0; color: var(--warning-text); }
  .cli-copy { position: absolute; top: var(--space-1); right: var(--space-1); }
  @media (pointer: coarse) {
    .rv.rv { height: 44px; }
    .why { align-items: center; }
    .why > :global(svg) { margin-top: 0; }
    .why-go { display: inline-block; min-height: 44px; padding-block: var(--space-3); }
    .est-how summary, .fix, .more, .cli-auto { min-height: 44px; }
  }
  @media (max-width: 1279px) { .how-list { grid-template-columns: minmax(0, 1fr); row-gap: 0; } .how-list dd { text-align: left; white-space: normal; } .how-list > div + div > dt { margin-top: 6px; } }
  @media (max-width: 1023px) {
    .summary { position: static; }
    .summary .sum { grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-6); }
    .summary .est { padding-top: 0; border-top: 0; }
    .dock-why { flex: 1; min-width: 0; margin-top: 0; }
    .dock { position: fixed; left: var(--dock-left, 0); right: 0; bottom: 0; z-index: var(--z-sticky); display: flex; align-items: center; justify-content: flex-end; gap: var(--space-4); padding: var(--space-3) var(--space-4); background: color-mix(in srgb, var(--bg-app) 90%, transparent); backdrop-filter: blur(12px) saturate(1.4); border-top: 1px solid var(--line-subtle); transition: transform var(--dur-base) var(--ease-out), opacity var(--dur-base) var(--ease-out); }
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
    .summary .est { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
    .dock { left: 0; bottom: calc(var(--tabbar-h) + env(safe-area-inset-bottom)); display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: var(--space-3); padding: var(--space-2) var(--space-4); }
    .dock-est { position: relative; flex-wrap: wrap; gap: 0 var(--space-3); min-width: 0; margin-left: calc(-1 * var(--space-2)); padding: var(--space-1) var(--space-6) var(--space-1) var(--space-2); line-height: var(--type-sm-line); }
    .dock-more { position: absolute; right: var(--space-2); top: 50%; transform: translateY(-50%); }
    .dock-est .faint { display: block; flex-basis: 100%; font-size: var(--type-sm-size); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  }
`;
