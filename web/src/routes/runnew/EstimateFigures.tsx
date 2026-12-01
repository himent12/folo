// Summary figures (rail and phone sheet): schedule, estimated time/basis, cloud cost/limit, GPU memory meter, and warnings.
import ChevronRight from '$icons/chevron-right';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, For } from 'fw';
import { limitText, validHours } from '$lib/cloud';
import { bytes, count, num, usdRange } from '$lib/format';
import { prefs } from '$lib/prefs';
import { timeRange } from '$lib/throughput';
import InfoButton from '$lib/ui/InfoButton';
import NoValue from '$lib/ui/NoValue';
import Skeleton from '$lib/ui/Skeleton';
import Spinner from '$lib/ui/Spinner';
import { accumulationText } from '../run/resolved';
import type { RunNewState } from './state';
import { roughBytes } from './summary';

export type EstimateFiguresState = Pick<
  RunNewState,
  'noFigures' | 'estReady' | 'sched' | 'batchN' | 'est' | 'stepsOpen' | 'shown' | 'estStale' | 'estimating' | 'memShown' | 'vram' | 'onCloud' | 'cloudPick' | 'cloudCost' | 'gpuMem' | 'scale' | 'onCpu' | 'vramLevel' | 'vramPct' | 'noFit' | 'fix' | 'fixLoading' | 'short' | 'shortWhy' | 'epochs'
>;

export default function EstimateFigures(props: { s: EstimateFiguresState; where: string }) {
  const s = props.s;
  const stepsWhy = computed(() => {
    const batches = `${num(s.est.get().stepsPerEpoch)} ${s.est.get().stepsPerEpoch === 1 ? 'batch' : 'batches'} of ${s.batchN.get()}`;
    return s.sched.get().accumulate > 1 ? `${batches} an epoch, ${s.sched.get().accumulate} to each optimizer step.` : `${batches} an epoch, one optimizer step each.`;
  });

  return (
    <>
      {s.noFigures.get() || !s.estReady.get() ? (
        <dl class="est" aria-busy={!s.noFigures.get() || undefined}>
          <dt>Schedule</dt>
          <dd class="num">{s.noFigures.get() ? <NoValue label="no estimate" /> : <Skeleton w="88px" inline />}</dd>
          <dt>Est. time</dt>
          <dd class="num" class:rough={!s.noFigures.get()}>{s.noFigures.get() ? <NoValue label="no estimate" /> : 'Estimating…'}</dd>
        </dl>
      ) : (
        <>
          <dl class="est">
            <dt>Schedule</dt>
            <dd class="num sched">
              <InfoButton
                label="How the steps are counted"
                controls={`${props.where}-steps-why`}
                bind:open={s.stepsOpen}
                class="steps"
                trigger={() => <>{count(s.sched.get().stepsPerEpoch, 'optimizer step')} <span class="faint">/ epoch</span></>}
              />
            </dd>
            {s.sched.get().accumulate > 1 ? <dd class="sched-acc num">{accumulationText(s.sched.get().accumulate, s.batchN.get())}</dd> : null}
            {s.stepsOpen.get() ? <dd class="steps-why" id={`${props.where}-steps-why`}>{stepsWhy.get()}</dd> : null}
            <dt>Est. time</dt>
            <dd class="num" class:rough={s.shown.get().rough} class:stale={s.estStale.get()} aria-busy={s.estimating.get() || undefined}>
              {timeRange(s.shown.get().lo, s.shown.get().hi)}
            </dd>
            <dd class="basis">
              <details class="est-how" class:stale={s.estStale.get()}>
                <summary>
                  {s.estStale.get() ? <span class="updating"><Spinner size={12} />Updating…</span> : <span>{s.shown.get().basis}</span>}
                  <ChevronRight size={12} strokeWidth={2} aria-hidden="true" />
                </summary>
                <dl class="how-list num">
                  <For each={s.shown.get().phases} key={(p) => p.phase}>
                    {(p) => (
                      <div>
                        <dt>{num(p().epochs)} {p().epochs === 1 ? 'epoch' : 'epochs'}, {p().phase === 'mosaic' ? 'mosaic' : 'no mosaic'}</dt>
                        <dd>{num(p().epoch_s, p().epoch_s < 10 ? 1 : 0)} s each · {num(p().train_imgs_per_s)} img/s</dd>
                      </div>
                    )}
                  </For>
                  <div>
                    <dt>Validation{s.shown.get().val.reference ? ', reference' : ''}</dt>
                    <dd>{count(s.shown.get().val.images, 'image')} · {num(s.shown.get().val.rate)} img/s</dd>
                  </div>
                  <div>
                    <dt>First epoch</dt>
                    <dd>+{num(s.shown.get().startup, 1)} s startup</dd>
                  </div>
                  {s.memShown.get() ? (
                    <div>
                      <dt>Peak GPU memory</dt>
                      <dd>{roughBytes(s.vram.get())} {s.shown.get().vramMeasured ? 'measured' : 'reference'}</dd>
                    </div>
                  ) : null}
                </dl>
                <p class="how-note">
                  {s.shown.get().how}
                  {s.shown.get().updated ? ` Last measured ${s.shown.get().updated}.` : null}
                </p>
              </details>
            </dd>
            {s.onCloud.get() && s.cloudPick.offer.get() ? (
              <>
                {s.cloudCost.get() ? (
                  <>
                    <dt>Est. cost</dt>
                    <dd class="num" class:rough={s.shown.get().rough} class:stale={s.estStale.get()}>{usdRange(s.cloudCost.get()!.lo, s.cloudCost.get()!.hi)}</dd>
                    <dd class="cost-note">Training only: booting and the upload come on top.</dd>
                  </>
                ) : null}
                {validHours(s.cloudPick.hours.get()) ? (
                  <>
                    <dt>Limit</dt>
                    <dd class="num">{limitText(s.cloudPick.offer.get()!.price_per_hour, s.cloudPick.hours.get()!)}</dd>
                  </>
                ) : null}
              </>
            ) : null}
            {s.memShown.get() ? (
              <>
                <dt>Est. GPU memory</dt>
                <dd class="num" class:stale={s.estStale.get()}>
                  {roughBytes(s.vram.get())}
                  {s.gpuMem.get() ? <> <span class="faint">/ {bytes(s.gpuMem.get(), prefs.units)}</span></> : null}
                </dd>
              </>
            ) : null}
          </dl>
          {s.memShown.get() && !s.gpuMem.get() && s.onCloud.get() ? <p class="calib">The offer does not say how much memory its GPU has.</p> : null}
          {s.scale.get() > 1 && !s.onCpu.get() ? <p class="calib">Scaled up from the failed run's settings, which did not fit.</p> : null}
          {s.memShown.get() && s.gpuMem.get() ? (
            <div class="vram" class:stale={s.estStale.get()} aria-hidden="true">
              <i class={s.vramLevel.get()} style:width={`${Math.round(Math.min(1, s.vramPct.get()) * 100)}%`}></i>
            </div>
          ) : null}
          {s.noFit.get() ? (
            <p class="callout danger" id={`${props.where}-nofit`} role="alert">
              <TriangleAlert size={14} aria-hidden="true" />
              <span>
                Likely won't fit: {s.onCloud.get() && s.cloudPick.offer.get() ? `the ${s.cloudPick.offer.get()!.gpu}` : 'this GPU'} has {bytes(s.gpuMem.get(), prefs.units)}.
                {!s.fix.get() && !s.fixLoading.get() ? ' No smaller batch, image size or model fits with 10% to spare.' : null}
              </span>
            </p>
          ) : s.onCpu.get() ? (
            <p class="callout">
              <TriangleAlert size={14} aria-hidden="true" />
              <span>Training on the CPU is roughly 14× slower than on a GPU.</span>
            </p>
          ) : null}
        </>
      )}
      {s.short.get() ? (
        <div class="short">
          <p class="callout">
            <TriangleAlert size={14} aria-hidden="true" />
            <span>
              {s.short.get()!.scratch
                ? `Too short to learn: ${count(s.short.get()!.steps, 'optimizer step')}.`
                : `Mostly warmup: ${num(s.short.get()!.warmup)} of ${count(s.short.get()!.steps, 'optimizer step')}.`}
            </span>
            <button type="button" class="more" aria-expanded={s.shortWhy.get()} aria-controls={`${props.where}-short-why`} onclick={() => s.shortWhy.set(!s.shortWhy.get())}>
              Why?
            </button>
          </p>
          {s.shortWhy.get() ? (
            <div class="short-why" id={`${props.where}-short-why`}>
              {s.short.get()!.scratch ? (
                <p>{count(s.epochs.get(), 'epoch', 'epochs')} × {count(s.short.get()!.stepsPerEpoch, 'optimizer step')}. From scratch, a detector needs a few hundred, so expect an mAP near&nbsp;0.</p>
              ) : null}
              {s.short.get()!.warmupHeavy ? (
                <p>Warmup takes {num(s.short.get()!.warmup)} of the {count(s.short.get()!.steps, 'optimizer step')}, so the learning rate peaks late.</p>
              ) : null}
              <button type="button" class="fix" onclick={() => s.epochs.set(s.short.get()!.epochs)}>
                Train {count(s.short.get()!.epochs, 'epoch', 'epochs')}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

css`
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
  .callout > :global(svg) {
    flex-shrink: 0;
    margin-top: 3px; /* grid-ok: the 14 px icon centred on the 20 px first line */
    color: var(--warning-text);
  }
  .callout.danger > :global(svg) { color: var(--danger-text); }
  .callout > span { min-width: 0; }
  .short { display: grid; gap: var(--space-2); }
  .short-why {
    display: grid;
    justify-items: start;
    max-inline-size: calc(var(--measure) + 22px);
    gap: var(--space-2);
    padding-left: 22px; /* grid-ok: the icon (14) and the gap (8) */
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-secondary);
    text-wrap: pretty;
  }
  .more, .fix { color: var(--text-primary); text-decoration: underline; text-underline-offset: 3px; border-radius: var(--radius-xs); }
  .more { flex-shrink: 0; text-decoration-color: color-mix(in srgb, currentColor 40%, transparent); }
  .fix { font-weight: var(--weight-medium); text-align: left; text-decoration-color: var(--line-strong); }
  .more:hover, .fix:hover { text-decoration-color: currentColor; }
  .calib { margin-top: calc(-1 * var(--space-1)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  @media (pointer: coarse) { .est-how summary, .fix, .more { min-height: 44px; } }
  @media (max-width: 1279px) {
    .how-list { grid-template-columns: minmax(0, 1fr); row-gap: 0; }
    .how-list dd { text-align: left; white-space: normal; }
    .how-list > div + div > dt { margin-top: 6px; }
  }
  @media (max-width: 1023px) { :global(.summary) .est { padding-top: 0; border-top: 0; } }
  @media (max-width: 767px) { :global(.summary) .est { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); } }
`;
