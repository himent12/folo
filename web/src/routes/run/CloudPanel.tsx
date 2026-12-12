// Cloud run status panel (`CloudPanel`) and spot-preemption automatic checkpoint-resume detection (`parseSpotRecovery`, `SpotRecoveryTracker`).
import Check from '$icons/check';
import RotateCcw from '$icons/rotate-ccw';
import TriangleAlert from '$icons/triangle-alert';
import WifiOff from '$icons/wifi-off';
import X from '$icons/x';
import { computed, css, effect, For, signal, untrack } from 'fw';
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { pollTogether } from '$lib/api/share';
import type { CloudPreemptionStatus, LogLine, Run, RunCloud } from '$lib/api/types';
import { isAlive, offerLine, panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, transferShare, transferText, type PhaseRun } from '$lib/cloud';
import { ago, hoursText, timeOfDay, usd } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';

export type SpotRecoveryKind = 'recovering' | 'resumed' | 'failed' | 'exhausted' | 'no_checkpoint' | 'stopped';
export interface SpotRecovery { kind: SpotRecoveryKind; attempts: number; maxAttempts: number | null; resumeEpoch: number | null; backoffSeconds: number | null; badge: string; summary: string; }
export type SpotRecoveryRun = Pick<Run, 'status' | 'error' | 'error_code' | 'cloud_preemption'> & { id?: string };

interface ScanAcc {
  sawRecovery: boolean; pendingAttempt: boolean; releasingOld: boolean; completedRecoveries: number;
  firstAttemptSeen: number | null; attempts: number; maxAttempts: number | null; resumeEpoch: number | null;
  backoffSeconds: number | null; exhaustedMax: number | null; noCheckpoint: boolean; stoppedDuringRecovery: boolean; sawManualReset: boolean;
}

const MANUAL_RESUME_RE = /^(?:resuming from weights\/last\.folo|no epoch finished before; starting over)$/i;
const AUTO_RESUME_RE = /auto-resuming from synced checkpoint[^\n]*?\(epoch (\d+),\s*attempt (\d+)\/(\d+)(?: after ([\d.]+)s backoff)?\)/i;
const RELEASE_PREEMPTED_RE = /releasing the preempted instance before resuming on a new worker/i;
const RESTART_RECOVERY_RE = /server restarted during preemption recovery; continuing auto-resume/i;
const WORKER_TOOK_RUN_RE = /the worker took the run as \S+/i;
const EXHAUSTED_RE = /automatic checkpoint resume exhausted all (\d+) attempt/i;
const NO_CHECKPOINT_RE = /no (?:synced checkpoint \(weights\/last\.folo\)|incomplete weights\/last\.folo) is available to (?:auto-)?resume from|has no incomplete training state to auto-resume from/i;
const STOPPED_RECOVERY_RE = /stop(?:ped| requested) during preemption recovery|ended the run (?:during preemption recovery|after worker preemption)/i;
const STEP_TEXT: Record<string, string> = { booting: 'booting a replacement worker', syncing: 'syncing the dataset and checkpoint to a replacement worker', provisioning: 'provisioning a replacement worker' };
const PRE_TRAIN_PHASES = new Set(['provisioning', 'booting', 'syncing']);
const PAST_LAUNCH_PHASES = new Set(['training', 'collecting', 'releasing', 'released']);
const TRAIN_PHASES = new Set(['training', 'collecting']);

const emptyAcc = (): ScanAcc => ({
  sawRecovery: false, pendingAttempt: false, releasingOld: false, completedRecoveries: 0, firstAttemptSeen: null,
  attempts: 0, maxAttempts: null, resumeEpoch: null, backoffSeconds: null, exhaustedMax: null, noCheckpoint: false, stoppedDuringRecovery: false, sawManualReset: false,
});

function scanMessage(acc: ScanAcc, message: string): void {
  if (MANUAL_RESUME_RE.test(message.trim())) return void Object.assign(acc, emptyAcc(), { sawManualReset: true });
  const auto = AUTO_RESUME_RE.exec(message);
  if (auto) {
    acc.sawRecovery = true; acc.pendingAttempt = true; acc.releasingOld = false;
    const [ep, att, max] = [Number(auto[1]), Number(auto[2]), Number(auto[3])];
    const backoff = auto[4] !== undefined ? Number(auto[4]) : null;
    if (Number.isFinite(ep)) acc.resumeEpoch = ep;
    if (Number.isFinite(att)) { if (acc.firstAttemptSeen === null || att < acc.firstAttemptSeen) acc.firstAttemptSeen = att; acc.attempts = Math.max(acc.attempts, att); }
    if (Number.isFinite(max)) acc.maxAttempts = max;
    acc.backoffSeconds = backoff !== null && Number.isFinite(backoff) ? backoff : null;
    return;
  }
  const isRelease = RELEASE_PREEMPTED_RE.test(message);
  if (isRelease || RESTART_RECOVERY_RE.test(message)) {
    acc.sawRecovery = true;
    if (!acc.pendingAttempt) (acc.pendingAttempt = true, acc.releasingOld = isRelease, acc.attempts = Math.max(acc.attempts, acc.completedRecoveries + 1));
    else if (!isRelease) acc.releasingOld = false;
    return;
  }
  if (WORKER_TOOK_RUN_RE.test(message)) { if (acc.pendingAttempt) (acc.pendingAttempt = false, acc.releasingOld = false, acc.completedRecoveries += 1); return; }
  const ex = EXHAUSTED_RE.exec(message);
  if (ex && Number.isFinite(Number(ex[1]))) acc.exhaustedMax = Number(ex[1]);
  if (NO_CHECKPOINT_RE.test(message)) acc.noCheckpoint = true;
  if (STOPPED_RECOVERY_RE.test(message)) acc.stoppedDuringRecovery = true;
}

const sameRecovery = (a: SpotRecovery | null, b: SpotRecovery | null) =>
  a === b || (!!a && !!b && a.kind === b.kind && a.attempts === b.attempts && a.maxAttempts === b.maxAttempts && a.resumeEpoch === b.resumeEpoch && a.backoffSeconds === b.backoffSeconds && a.badge === b.badge && a.summary === b.summary);

function resolveRecovery(acc: ScanAcc, cloud: Pick<RunCloud, 'phase' | 'ended_in'>, run?: SpotRecoveryRun): SpotRecovery | null {
  let { exhaustedMax, noCheckpoint, stoppedDuringRecovery } = acc;
  if (run?.error) {
    const ex = EXHAUSTED_RE.exec(run.error);
    if (ex && Number.isFinite(Number(ex[1]))) exhaustedMax = Number(ex[1]);
    if (NO_CHECKPOINT_RE.test(run.error)) noCheckpoint = true;
    if (STOPPED_RECOVERY_RE.test(run.error)) stoppedDuringRecovery = true;
  }
  const cp = acc.sawManualReset && !acc.sawRecovery ? null : (run?.cloud_preemption ?? null);
  const structuredRetries = cp?.retries ?? 0;
  const attempts = Math.max(exhaustedMax ?? 0, acc.attempts, structuredRetries);
  const maxAttempts = exhaustedMax ?? acc.maxAttempts ?? (cp ? cp.max_retries : null);
  const { resumeEpoch, backoffSeconds } = acc;

  const make = (kind: SpotRecoveryKind, att: number, badge: string, summary: string, max = maxAttempts): SpotRecovery =>
    ({ kind, attempts: att, maxAttempts: max, resumeEpoch, backoffSeconds, badge, summary });
  const makeResumed = (n: number, lead: string, epPrefix: string, tail: string): SpotRecovery =>
    make('resumed', n, `Auto-resumed (${n}×)`, `${lead} ${n === 1 ? '1 spot preemption' : `${n} spot preemptions`}${resumeEpoch !== null ? ` (${epPrefix}resumed from epoch ${resumeEpoch})` : ''}${tail}.`);

  const effectivePhase = cloud.ended_in ?? cloud.phase;
  const inPreTraining = PRE_TRAIN_PHASES.has(cloud.phase), phasePastLaunch = PAST_LAUNCH_PHASES.has(cloud.phase);
  const reachedTraining = TRAIN_PHASES.has(cloud.phase) || (cloud.ended_in != null && TRAIN_PHASES.has(cloud.ended_in));
  const endedInPreTraining = PRE_TRAIN_PHASES.has(effectivePhase);
  const isPreTrainingError = run?.error_code === 'cloud_boot_failed' || run?.error_code === 'cloud_launch_failed' ||
    (run?.error_code === 'cloud_sync_failed' && cloud.ended_in !== 'collecting' && cloud.phase !== 'collecting');

  const pendingLog = acc.pendingAttempt && (acc.releasingOld || !reachedTraining);
  const logCompleted = acc.pendingAttempt && !pendingLog ? acc.completedRecoveries + 1 : acc.completedRecoveries;
  const tailTruncated = acc.firstAttemptSeen !== null && acc.firstAttemptSeen > 1;
  const resolvedCompleted = acc.sawRecovery
    ? (tailTruncated && (reachedTraining || run?.status === 'completed') ? Math.max(logCompleted, structuredRetries, acc.firstAttemptSeen! - 1 + logCompleted) : logCompleted)
    : (run?.status === 'completed' || reachedTraining ? structuredRetries : 0);
  const logsClearedRecovery = !pendingLog && logCompleted > 0 && logCompleted >= structuredRetries;
  const structuredRecovering = !!cp?.recovering && !phasePastLaunch && !logsClearedRecovery;

  if (run?.status === 'failed') {
    const isLostErr = run.error_code === 'cloud_instance_lost' || run.error_code == null;
    if (isLostErr && exhaustedMax !== null) {
      return make('exhausted', Math.max(attempts, exhaustedMax), 'Auto-resume exhausted', `Spot worker preempted; automatic checkpoint resume exhausted all ${exhaustedMax} ${exhaustedMax === 1 ? 'attempt' : 'attempts'}. Permanent failure — resume manually to continue from the last synced checkpoint.`, exhaustedMax);
    }
    if (isLostErr && noCheckpoint) {
      return make('no_checkpoint', attempts, 'Preempted · no checkpoint', 'Spot worker was preempted with no resumable synced checkpoint (weights/last.folo), so automatic recovery could not run. Permanent failure — start the run again to retry.');
    }
    const failedBeforeTraining = !acc.sawRecovery && structuredRetries > 0 && (endedInPreTraining || isPreTrainingError);
    if (pendingLog || structuredRecovering || failedBeforeTraining) {
      const attNum = Math.max(attempts, 1), attText = maxAttempts !== null ? `${attNum} of ${maxAttempts}` : `${attNum}`;
      const priorDone = acc.sawRecovery ? acc.completedRecoveries : failedBeforeTraining && structuredRetries > 1 ? structuredRetries - 1 : 0;
      const priorNote = priorDone > 0 ? ` (after ${priorDone} earlier ${priorDone === 1 ? 'recovery' : 'recoveries'})` : '';
      return make('failed', attNum, 'Spot recovery failed', `Spot recovery attempt ${attText} failed before a replacement worker resumed training${priorNote}. Permanent failure — resume manually to continue from the last synced checkpoint.`);
    }
    return resolvedCompleted > 0 ? makeResumed(resolvedCompleted, 'Automatically recovered from', 'last ', ' before the run ended') : null;
  }

  if (run?.status === 'stopped') {
    const stoppedBeforeTraining = !acc.sawRecovery && structuredRetries > 0 && endedInPreTraining;
    if (stoppedDuringRecovery || pendingLog || structuredRecovering || stoppedBeforeTraining) {
      const attText = attempts > 0 ? ` (attempt ${attempts}${maxAttempts !== null ? ` of ${maxAttempts}` : ''})` : '';
      return make('stopped', attempts, 'Stopped during spot recovery', `Stopped while auto-resuming from spot preemption${attText}. Synced checkpoint weights/last.folo was kept.`);
    }
    return resolvedCompleted > 0 ? makeResumed(resolvedCompleted, 'Recovered automatically from', '', ' before the run stopped') : null;
  }

  if (!acc.sawRecovery && !structuredRecovering && structuredRetries === 0) return null;
  const active = run?.status === undefined || run.status === 'queued' || run.status === 'running' || run.status === 'stopping';
  if (active && (pendingLog || structuredRecovering || (!acc.sawRecovery && structuredRetries > 0 && inPreTraining))) {
    const cur = Math.max(attempts, 1);
    const badge = maxAttempts !== null ? `Spot auto-resume ${cur}/${maxAttempts}` : `Spot auto-resume #${cur}`;
    const detail = maxAttempts !== null ? `attempt ${cur} of ${maxAttempts}` : `attempt ${cur}`;
    const stepText = STEP_TEXT[cloud.phase] ?? 'releasing the preempted worker and provisioning a replacement';
    return make('recovering', cur, badge, `Spot worker preempted — automatically ${stepText} to resume${resumeEpoch !== null ? ` from epoch ${resumeEpoch}` : ''} (${detail}). Automatic recovery in progress, not a permanent failure.`);
  }
  return resolvedCompleted > 0 ? makeResumed(resolvedCompleted, 'Recovered automatically from', '', '') : null;
}

export function parseSpotRecovery(cloud: Pick<RunCloud, 'phase' | 'ended_in'>, run: SpotRecoveryRun | undefined, logs: readonly LogLine[]): SpotRecovery | null {
  const acc = emptyAcc();
  for (const line of logs) scanMessage(acc, line.message);
  return resolveRecovery(acc, cloud, run);
}

/** Incremental scanner over `LiveRun.logsLog` with structural memoization to avoid 10 Hz DOM churn. */
export class SpotRecoveryTracker {
  #cursor: LogCursor | null = null; #acc: ScanAcc = emptyAcc(); #last: SpotRecovery | null = null; #runId: string | null = null;
  sync(log: AppendLog<LogLine>, cloud: Pick<RunCloud, 'phase' | 'ended_in'> | undefined, run: SpotRecoveryRun | undefined): SpotRecovery | null {
    const runId = run?.id ?? null, sameRun = runId !== null && this.#runId === runId;
    if (runId !== null && !sameRun) (this.#runId = runId, this.#acc = emptyAcc(), this.#cursor = null, this.#last = null);
    const r = log.read(this.#cursor);
    this.#cursor = r.cursor;
    if (r.reset) {
      const fresh = emptyAcc();
      for (const line of r.added) scanMessage(fresh, line.message);
      const hasSignal = fresh.sawManualReset || fresh.sawRecovery || fresh.exhaustedMax !== null || fresh.noCheckpoint || fresh.stoppedDuringRecovery;
      if (!sameRun || r.added.length === 0 || hasSignal) this.#acc = fresh;
      else for (const line of r.added) scanMessage(this.#acc, line.message);
    } else for (const line of r.added) scanMessage(this.#acc, line.message);
    const next = cloud ? resolveRecovery(this.#acc, cloud, run) : null;
    return sameRecovery(this.#last, next) ? this.#last : (this.#last = next);
  }
}

export interface CloudPanelProps { cloud: RunCloud; provider: string; run?: PhaseRun & { id?: string; config?: Pick<Run['config'], 'compute'> }; provisions?: boolean; recovery?: SpotRecovery | null; preemption?: CloudPreemptionStatus | null; }
const UNCONFIRMED_POLL_MS = 30_000;
const isFailureRecovery = (kind: SpotRecovery['kind']) => kind === 'exhausted' || kind === 'no_checkpoint' || kind === 'failed';

export default function CloudPanel(props: CloudPanelProps) {
  const provisions = () => props.provisions ?? true;
  const released = computed(() => props.cloud.phase === 'released');
  const width = () => props.run?.config?.compute?.swarm_size ?? 1;
  const swarm = () => width() > 1;
  const offer = () => (swarm() ? `${width()} × ` : '') + offerLine(props.cloud.offer, prefs.units);
  // A partial launch may never get a leader ID. Check every runtime on this run, including prior attempts.
  const ledgerKey = computed(() => released.get() && provisions() ? (swarm() ? props.run?.id : props.cloud.instance_id) : null);
  const instance = new Resource(async (s) => {
    const key = ledgerKey.get(), group = swarm();
    if (!key) return null;
    const rows = await hub.api.cloudInstances(s);
    const item = group ? rows.find((i) => i.run_id === key && isAlive(i.status)) : rows.find((i) => i.id === key);
    return { key, item };
  });
  const own = computed(() => instance.data?.key === ledgerKey.get() ? instance.data?.item ?? null : null);
  const unconfirmed = computed(() => (own.get() && isAlive(own.get()!.status) ? own.get() : null));
  const unknown = computed(() => !!ledgerKey.get() && !own.get() && instance.error !== undefined);

  effect(() => {
    if (!unconfirmed.get() && !unknown.get()) return;
    return pollTogether(UNCONFIRMED_POLL_MS, () => {
      if (document.visibilityState === 'visible' && hub.mode !== 'connecting' && !untrack(() => instance.loading || instance.refreshing)) void instance.refresh();
    });
  });

  const states = computed(() => phaseStates(props.cloud, props.run, provisions(), !!unconfirmed.get()));
  const share = computed(() => transferShare(props.cloud.progress));
  const cost = computed(() => {
    if (props.cloud.provider === 'colab') return 'Colab compute units';
    const i = own.get();
    if (i) return i.cost_usd === null ? 'not billed' : isAlive(i.status) ? `${usd(i.cost_usd)} so far` : usd(i.cost_usd);
    const c = props.cloud;
    return c.cost_usd === null ? 'not billed' : released.get() ? usd(c.cost_usd) : `${usd(c.cost_usd)} so far`;
  });
  const now = signal(Date.now());
  effect(() => { if (released.get()) return; const t = setInterval(() => now.set(Date.now()), 30_000); return () => clearInterval(t); });
  const limit = computed(() => (!released.get() && props.cloud.deadline ? `${hoursText(props.cloud.max_hours)} · stop request at ${timeOfDay(props.cloud.deadline)}` : hoursText(props.cloud.max_hours)));
  const recovery = () => props.recovery ?? null;
  const recoveryTone = computed(() => {
    const rec = recovery();
    return !rec ? null : isFailureRecovery(rec.kind) ? ('danger' as const) : rec.kind === 'recovering' || rec.kind === 'stopped' ? ('warning' as const) : ('neutral' as const);
  });
  const recoveryFact = computed(() => {
    const rec = recovery();
    if (!rec || rec.attempts <= 0) return null;
    const count = rec.maxAttempts !== null ? `${rec.attempts} of ${rec.maxAttempts}` : `${rec.attempts}`;
    return rec.kind === 'exhausted' ? `${count} · exhausted` : rec.kind === 'failed' ? `${count} · failed` : rec.resumeEpoch !== null ? `${count} · epoch ${rec.resumeEpoch}` : count;
  });
  const spotPolicyFact = computed(() => {
    if (recoveryFact.get() || !provisions() || !props.preemption) return null;
    const n = props.preemption.max_retries;
    return n === 0 ? 'Disabled' : `Up to ${n} ${n === 1 ? 'retry' : 'retries'}`;
  });

  return (
    <Panel
      title="Cloud" meta={props.provider} id="cloud"
      actions={recovery() ? (
        <span data-spot-recovery-badge={recovery()!.kind}>
          <Badge tone={recoveryTone.get() ?? 'neutral'}>
            {isFailureRecovery(recovery()!.kind) ? <TriangleAlert size={12} aria-hidden="true" /> : <RotateCcw size={12} aria-hidden="true" />}
            {recovery()!.badge}
          </Badge>
        </span>
      ) : undefined}
    >
      <div class="body">
        <div class="wrap">
          <ol class="phases" aria-label="Hand-over">
            <For each={states.get()} key={(p) => p.phase}>
              {(p) => {
                const s = () => p().state, label = () => panelPhaseLabel(p().phase, provisions());
                return (
                  <li data-state={s()} aria-current={s() === 'now' ? 'step' : undefined}>
                    <span class="mark" aria-hidden="true">{s() === 'done' ? <Check size={12} strokeWidth={2.25} /> : s() === 'failed' ? <X size={12} strokeWidth={2.25} /> : null}</span>
                    <span class="name">{label()}</span>
                    {s() === 'failed' ? <span class="sr-only">(failed)</span> : s() === 'skipped' ? <span class="sr-only">(not reached)</span> : null}
                    {s() === 'now' && props.cloud.progress ? (
                      <>
                        <span class="xfer num">{transferText(props.cloud.progress, prefs.units)}</span>
                        {share.get() !== null ? <span class="bar"><Progress value={share.get()!} size="xs" label={`${label()}: ${transferText(props.cloud.progress, prefs.units)}`} /></span> : null}
                      </>
                    ) : null}
                  </li>
                );
              }}
            </For>
            {phaseIndex(props.cloud.phase) < 0 ? <li data-state="now" aria-current="step"><span class="mark" aria-hidden="true"></span><span class="name">{phaseLabel(props.cloud.phase)}</span></li> : null}
          </ol>
          <dl class="facts">
            {recovery() ? (
              <p class="recovery-line" class:danger={isFailureRecovery(recovery()!.kind)} class:recovering={recovery()!.kind === 'recovering'} role={isFailureRecovery(recovery()!.kind) ? 'alert' : 'status'} data-spot-recovery={recovery()!.kind}>
                {isFailureRecovery(recovery()!.kind) ? <TriangleAlert size={14} strokeWidth={2} aria-hidden="true" /> : <RotateCcw size={14} strokeWidth={2} aria-hidden="true" />}
                <span>{recovery()!.summary}</span>
              </p>
            ) : null}
            {props.cloud.unanswered_since ? (
              <p class="warn-line" role="status"><WifiOff size={14} strokeWidth={2} aria-hidden="true" /><span>The worker has not answered since {timeOfDay(props.cloud.unanswered_since)}. FOLO keeps asking; the run may still be training or waiting there.</span></p>
            ) : unconfirmed.get() || unknown.get() ? (
              <p class="warn-line" role="status">
                <TriangleAlert size={14} strokeWidth={2} aria-hidden="true" />
                <span>{swarm() ? 'Some runtimes may still be consuming compute units. Check their status.' : unconfirmed.get() ? 'Termination not confirmed: the instance may still be billed.' : 'Could not check that the instance is terminated.'}{' '}<a class="link" href={href('/settings?section=cloud')}>Settings › Cloud</a></span>
              </p>
            ) : null}
            <div><dt>{swarm() ? 'GPU swarm' : provisions() ? 'Instance' : 'GPU'}</dt><dd>{swarm() || props.cloud.instance_id ? <a class="link" href={href('/settings?section=cloud')}>{offer()}</a> : offer()}</dd></div>
            <div><dt>Cost</dt><dd class="num">{cost.get()}</dd></div>
            <div><dt>Limit</dt><dd class="num">{limit.get()}</dd></div>
            <div><dt>Last checkpoint copy</dt><dd class="num">{props.cloud.synced ? ago(props.cloud.synced, now.get()) : released.get() ? 'none' : 'none yet'}</dd></div>
            {recoveryFact.get() ? <div><dt>{swarm() ? 'Swarm recoveries' : 'Spot recoveries'}</dt><dd class="num">{recoveryFact.get()}</dd></div> : spotPolicyFact.get() ? <div><dt>{swarm() ? 'Swarm retries' : 'Spot auto-resume'}</dt><dd class="num">{spotPolicyFact.get()}</dd></div> : null}
          </dl>
        </div>
      </div>
    </Panel>
  );
}

css`
  .body { container-type: inline-size; }
  @container (min-width: 560px) { .wrap { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: var(--space-8); align-items: start; } .wrap .phases { margin-bottom: 0; } .wrap .facts { border-top: 0; } }
  .phases { display: grid; margin-bottom: var(--space-3); }
  .phases li { display: grid; grid-template-columns: 16px minmax(0, 1fr) auto; grid-template-rows: 24px; align-items: center; column-gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .mark { display: grid; place-items: center; width: 14px; height: 14px; border-radius: 50%; border: 1px solid var(--line-strong); }
  [data-state='done'] { color: var(--text-secondary); }
  [data-state='done'] .mark { border-color: transparent; background: var(--bg-active); color: var(--text-primary); }
  [data-state='now'], [data-state='failed'] { color: var(--text-primary); }
  [data-state='now'] .name { font-weight: var(--weight-medium); }
  [data-state='now'] .mark { border-color: var(--accent-line); box-shadow: inset 0 0 0 3px var(--bg-panel); background: var(--accent-line); }
  [data-state='failed'] .mark { border-color: transparent; color: var(--danger-solid); }
  [data-state='skipped'] .mark { border-style: dashed; }
  .warn-line, .recovery-line { display: flex; align-items: flex-start; gap: var(--space-2); padding: 4px 0; border-bottom: 1px solid var(--line-subtle); color: var(--text-secondary); }
  .warn-line :global(svg), .recovery-line :global(svg) { flex: none; margin-top: 2px; color: var(--warning-solid); }
  .recovery-line :global(svg) { color: var(--text-secondary); }
  .recovery-line.recovering :global(svg) { color: var(--warning-solid); }
  .recovery-line.danger { color: var(--text-primary); }
  .recovery-line.danger :global(svg) { color: var(--danger-solid); }
  .xfer { color: var(--text-secondary); white-space: nowrap; }
  .bar { grid-column: 2 / -1; padding: 2px 0 var(--space-1); }
  .facts { display: grid; border-top: 1px solid var(--line-subtle); }
  .facts > div { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; column-gap: var(--space-4); padding: 4px 0; border-bottom: 1px solid var(--line-subtle); }
  .facts > div:last-child { border-bottom: 0; padding-bottom: 0; }
  .facts dt { color: var(--text-tertiary); }
  .facts dd { margin-left: auto; text-align: right; }
  .link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .link:hover { text-decoration-color: var(--text-secondary); }
`;
