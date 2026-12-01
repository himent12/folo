// Cloud run status panel: handover phases, transfer progress, instance cost/limit, checkpoint sync, and spot recovery.
import Check from '$icons/check';
import RotateCcw from '$icons/rotate-ccw';
import TriangleAlert from '$icons/triangle-alert';
import WifiOff from '$icons/wifi-off';
import X from '$icons/x';
import { computed, css, effect, For, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { pollTogether } from '$lib/api/share';
import type { CloudPreemptionStatus, RunCloud } from '$lib/api/types';
import { isAlive, offerLine, panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, transferShare, transferText, type PhaseRun } from '$lib/cloud';
import { ago, hoursText, timeOfDay, usd } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import type { SpotRecovery } from './cloudRecovery';

export interface CloudPanelProps {
  cloud: RunCloud;
  provider: string;
  run?: PhaseRun;
  provisions?: boolean;
  recovery?: SpotRecovery | null;
  preemption?: CloudPreemptionStatus | null;
}

const UNCONFIRMED_POLL_MS = 30_000;
const isFailureRecovery = (kind: SpotRecovery['kind']) => kind === 'exhausted' || kind === 'no_checkpoint' || kind === 'failed';

export default function CloudPanel(props: CloudPanelProps) {
  const provisions = () => props.provisions ?? true;
  const released = computed(() => props.cloud.phase === 'released');
  const instanceId = computed(() => (released.get() && provisions() ? props.cloud.instance_id : null));
  const instance = new Resource(async (s) => {
    const id = instanceId.get();
    return id ? ((await hub.api.cloudInstances(s)).find((i) => i.id === id) ?? null) : null;
  });
  const own = computed(() => (instance.data && instance.data.id === instanceId.get() ? instance.data : null));
  const unconfirmed = computed(() => (own.get() && isAlive(own.get()!.status) ? own.get() : null));
  const unknown = computed(() => !!instanceId.get() && !own.get() && instance.error !== undefined);

  effect(() => {
    if (!unconfirmed.get() && !unknown.get()) return;
    return pollTogether(UNCONFIRMED_POLL_MS, () => {
      if (document.visibilityState !== 'visible' || hub.mode === 'connecting') return;
      if (untrack(() => instance.loading || instance.refreshing)) return;
      void instance.refresh();
    });
  });

  const states = computed(() => phaseStates(props.cloud, props.run, provisions(), !!unconfirmed.get()));
  const share = computed(() => transferShare(props.cloud.progress));
  const cost = computed(() => {
    const i = own.get();
    if (i) return i.cost_usd === null ? 'not billed' : isAlive(i.status) ? `${usd(i.cost_usd)} so far` : usd(i.cost_usd);
    const c = props.cloud;
    return c.cost_usd === null ? 'not billed' : released.get() ? usd(c.cost_usd) : `${usd(c.cost_usd)} so far`;
  });

  const now = signal(Date.now());
  effect(() => {
    if (released.get()) return;
    const t = setInterval(() => now.set(Date.now()), 30_000);
    return () => clearInterval(t);
  });

  const limit = computed(() => {
    const c = props.cloud;
    return !released.get() && c.deadline ? `${hoursText(c.max_hours)} · stops by ${timeOfDay(c.deadline)}` : hoursText(c.max_hours);
  });
  const recovery = () => props.recovery ?? null;
  const recoveryTone = computed(() => {
    const rec = recovery();
    if (!rec) return null;
    return isFailureRecovery(rec.kind) ? ('danger' as const) : rec.kind === 'recovering' || rec.kind === 'stopped' ? ('warning' as const) : ('neutral' as const);
  });
  const recoveryFact = computed(() => {
    const rec = recovery();
    if (!rec || rec.attempts <= 0) return null;
    const count = rec.maxAttempts !== null ? `${rec.attempts} of ${rec.maxAttempts}` : `${rec.attempts}`;
    if (rec.kind === 'exhausted') return `${count} · exhausted`;
    if (rec.kind === 'failed') return `${count} · failed`;
    return rec.resumeEpoch !== null ? `${count} · epoch ${rec.resumeEpoch}` : count;
  });
  const spotPolicyFact = computed(() => {
    if (recoveryFact.get() || !provisions() || !props.preemption) return null;
    const n = props.preemption.max_retries;
    return n === 0 ? 'Disabled' : `Up to ${n} ${n === 1 ? 'retry' : 'retries'}`;
  });

  const settingsLink = () => (
    <a class="link" href={href('/settings?section=cloud')}>Settings › Cloud</a>
  );

  return (
    <Panel
      title="Cloud"
      meta={props.provider}
      id="cloud"
      actions={
        recovery() ? (
          <span data-spot-recovery-badge={recovery()!.kind}>
            <Badge tone={recoveryTone.get() ?? 'neutral'}>
              {isFailureRecovery(recovery()!.kind) ? <TriangleAlert size={12} aria-hidden="true" /> : <RotateCcw size={12} aria-hidden="true" />}
              {recovery()!.badge}
            </Badge>
          </span>
        ) : undefined
      }
    >
      <div class="body">
        <div class="wrap">
          <ol class="phases" aria-label="Hand-over">
            <For each={states.get()} key={(p) => p.phase}>
              {(p) => {
                const s = () => p().state;
                const label = () => panelPhaseLabel(p().phase, provisions());
                return (
                  <li data-state={s()} aria-current={s() === 'now' ? 'step' : undefined}>
                    <span class="mark" aria-hidden="true">
                      {s() === 'done' ? <Check size={12} strokeWidth={2.25} /> : s() === 'failed' ? <X size={12} strokeWidth={2.25} /> : null}
                    </span>
                    <span class="name">{label()}</span>
                    {s() === 'failed' ? <span class="sr-only">(failed)</span> : s() === 'skipped' ? <span class="sr-only">(not reached)</span> : null}
                    {s() === 'now' && props.cloud.progress ? (
                      <>
                        <span class="xfer num">{transferText(props.cloud.progress, prefs.units)}</span>
                        {share.get() !== null ? (
                          <span class="bar">
                            <Progress value={share.get()!} size="xs" label={`${label()}: ${transferText(props.cloud.progress, prefs.units)}`} />
                          </span>
                        ) : null}
                      </>
                    ) : null}
                  </li>
                );
              }}
            </For>
            {phaseIndex(props.cloud.phase) < 0 ? (
              <li data-state="now" aria-current="step">
                <span class="mark" aria-hidden="true"></span>
                <span class="name">{phaseLabel(props.cloud.phase)}</span>
              </li>
            ) : null}
          </ol>
          <dl class="facts">
            {recovery() ? (
              <p
                class="recovery-line"
                class:danger={isFailureRecovery(recovery()!.kind)}
                class:recovering={recovery()!.kind === 'recovering'}
                role={isFailureRecovery(recovery()!.kind) ? 'alert' : 'status'}
                data-spot-recovery={recovery()!.kind}
              >
                {isFailureRecovery(recovery()!.kind) ? <TriangleAlert size={14} strokeWidth={2} aria-hidden="true" /> : <RotateCcw size={14} strokeWidth={2} aria-hidden="true" />}
                <span>{recovery()!.summary}</span>
              </p>
            ) : null}
            {props.cloud.unanswered_since ? (
              <p class="warn-line" role="status">
                <WifiOff size={14} strokeWidth={2} aria-hidden="true" />
                <span>The worker has not answered since {timeOfDay(props.cloud.unanswered_since)}. FOLO keeps asking; the run may still be training or waiting there.</span>
              </p>
            ) : unconfirmed.get() || unknown.get() ? (
              <p class="warn-line" role="status">
                <TriangleAlert size={14} strokeWidth={2} aria-hidden="true" />
                <span>
                  {unconfirmed.get() ? 'Termination not confirmed: the instance may still be billed.' : 'Could not check that the instance is terminated.'}{' '}
                  {settingsLink()}
                </span>
              </p>
            ) : null}
            <div>
              <dt>{provisions() ? 'Instance' : 'GPU'}</dt>
              <dd>
                {props.cloud.instance_id ? (
                  <a class="link" href={href('/settings?section=cloud')}>{offerLine(props.cloud.offer, prefs.units)}</a>
                ) : (
                  offerLine(props.cloud.offer, prefs.units)
                )}
              </dd>
            </div>
            <div><dt>Cost</dt><dd class="num">{cost.get()}</dd></div>
            <div><dt>Limit</dt><dd class="num">{limit.get()}</dd></div>
            <div>
              <dt>Last checkpoint copy</dt>
              <dd class="num">{props.cloud.synced ? ago(props.cloud.synced, now.get()) : released.get() ? 'none' : 'none yet'}</dd>
            </div>
            {recoveryFact.get() ? (
              <div><dt>Spot recoveries</dt><dd class="num">{recoveryFact.get()}</dd></div>
            ) : spotPolicyFact.get() ? (
              <div><dt>Spot auto-resume</dt><dd class="num">{spotPolicyFact.get()}</dd></div>
            ) : null}
          </dl>
        </div>
      </div>
    </Panel>
  );
}

css`
  .body { container-type: inline-size; }
  @container (min-width: 560px) {
    .wrap { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-8); align-items: start; }
    .wrap .phases { margin-bottom: 0; }
    .wrap .facts { border-top: 0; }
  }
  .phases { display: grid; margin-bottom: var(--space-3); }
  .phases li {
    display: grid;
    grid-template-columns: 16px minmax(0, 1fr) auto;
    grid-template-rows: 24px;
    align-items: center;
    column-gap: var(--space-2);
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-tertiary);
  }
  .mark { display: grid; place-items: center; width: 14px; height: 14px; border-radius: 50%; border: 1px solid var(--line-strong); }
  [data-state='done'] { color: var(--text-secondary); }
  [data-state='done'] .mark { border-color: transparent; background: var(--bg-active); color: var(--text-primary); }
  [data-state='now'] { color: var(--text-primary); }
  [data-state='now'] .name { font-weight: var(--weight-medium); }
  [data-state='now'] .mark { border-color: var(--accent-line); box-shadow: inset 0 0 0 3px var(--bg-panel); background: var(--accent-line); }
  [data-state='failed'] { color: var(--text-primary); }
  [data-state='failed'] .mark { border-color: transparent; color: var(--danger-solid); }
  [data-state='skipped'] .mark { border-style: dashed; }
  .warn-line, .recovery-line {
    display: flex;
    align-items: flex-start;
    gap: var(--space-2);
    padding: 4px 0;
    border-bottom: 1px solid var(--line-subtle);
    color: var(--text-secondary);
  }
  .warn-line :global(svg), .recovery-line :global(svg) { flex: none; margin-top: 2px; color: var(--warning-solid); }
  .recovery-line :global(svg) { color: var(--text-secondary); }
  .recovery-line.recovering :global(svg) { color: var(--warning-solid); }
  .recovery-line.danger { color: var(--text-primary); }
  .recovery-line.danger :global(svg) { color: var(--danger-solid); }
  .xfer { color: var(--text-secondary); white-space: nowrap; }
  .bar { grid-column: 2 / -1; padding: 2px 0 var(--space-1); }
  .facts { display: grid; border-top: 1px solid var(--line-subtle); }
  .facts > div {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    column-gap: var(--space-4);
    padding: 4px 0;
    border-bottom: 1px solid var(--line-subtle);
  }
  .facts > div:last-child { border-bottom: 0; padding-bottom: 0; }
  .facts dt { color: var(--text-tertiary); }
  .facts dd { margin-left: auto; text-align: right; }
  .link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .link:hover { text-decoration-color: var(--text-secondary); }
`;
