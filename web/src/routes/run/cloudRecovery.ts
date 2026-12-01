// Derives spot preemption and automatic checkpoint-resume status for cloud runs from `RunCloud`, `Run`, and log lines.
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import type { LogLine, Run, RunCloud } from '$lib/api/types';

export type SpotRecoveryKind = 'recovering' | 'resumed' | 'failed' | 'exhausted' | 'no_checkpoint' | 'stopped';

/** Derived spot-preemption auto-resume status shown in the Run header and CloudPanel. */
export interface SpotRecovery {
  kind: SpotRecoveryKind;
  attempts: number;
  maxAttempts: number | null;
  resumeEpoch: number | null;
  backoffSeconds: number | null;
  badge: string;
  summary: string;
}

export type SpotRecoveryRun = Pick<Run, 'status' | 'error' | 'error_code' | 'cloud_preemption'> & { id?: string };

interface ScanAcc {
  sawRecovery: boolean;
  pendingAttempt: boolean;
  releasingOld: boolean;
  completedRecoveries: number;
  firstAttemptSeen: number | null;
  attempts: number;
  maxAttempts: number | null;
  resumeEpoch: number | null;
  backoffSeconds: number | null;
  exhaustedMax: number | null;
  noCheckpoint: boolean;
  stoppedDuringRecovery: boolean;
  sawManualReset: boolean;
}

const MANUAL_RESUME_RE = /^(?:resuming from weights\/last\.folo|no epoch finished before; starting over)$/i;
const AUTO_RESUME_RE = /auto-resuming from synced checkpoint[^\n]*?\(epoch (\d+),\s*attempt (\d+)\/(\d+)(?: after ([\d.]+)s backoff)?\)/i;
const RELEASE_PREEMPTED_RE = /releasing the preempted instance before resuming on a new worker/i;
const RESTART_RECOVERY_RE = /server restarted during preemption recovery; continuing auto-resume/i;
const WORKER_TOOK_RUN_RE = /the worker took the run as \S+/i;
const EXHAUSTED_RE = /automatic checkpoint resume exhausted all (\d+) attempt/i;
const NO_CHECKPOINT_RE = /no (?:synced checkpoint \(weights\/last\.folo\)|incomplete weights\/last\.folo) is available to (?:auto-)?resume from|has no incomplete training state to auto-resume from/i;
const STOPPED_RECOVERY_RE = /stop(?:ped| requested) during preemption recovery|ended the run (?:during preemption recovery|after worker preemption)/i;

const STEP_TEXT: Record<string, string> = {
  booting: 'booting a replacement worker',
  syncing: 'syncing the dataset and checkpoint to a replacement worker',
  provisioning: 'provisioning a replacement worker',
};
const PRE_TRAIN_PHASES = new Set(['provisioning', 'booting', 'syncing']);
const PAST_LAUNCH_PHASES = new Set(['training', 'collecting', 'releasing', 'released']);
const TRAIN_PHASES = new Set(['training', 'collecting']);

const emptyAcc = (): ScanAcc => ({
  sawRecovery: false,
  pendingAttempt: false,
  releasingOld: false,
  completedRecoveries: 0,
  firstAttemptSeen: null,
  attempts: 0,
  maxAttempts: null,
  resumeEpoch: null,
  backoffSeconds: null,
  exhaustedMax: null,
  noCheckpoint: false,
  stoppedDuringRecovery: false,
  sawManualReset: false,
});

function scanMessage(acc: ScanAcc, message: string): void {
  if (MANUAL_RESUME_RE.test(message.trim())) {
    Object.assign(acc, emptyAcc(), { sawManualReset: true });
    return;
  }
  const auto = AUTO_RESUME_RE.exec(message);
  if (auto) {
    acc.sawRecovery = true;
    acc.pendingAttempt = true;
    acc.releasingOld = false;
    const [ep, att, max] = [Number(auto[1]), Number(auto[2]), Number(auto[3])];
    const backoff = auto[4] !== undefined ? Number(auto[4]) : null;
    if (Number.isFinite(ep)) acc.resumeEpoch = ep;
    if (Number.isFinite(att)) {
      if (acc.firstAttemptSeen === null || att < acc.firstAttemptSeen) acc.firstAttemptSeen = att;
      acc.attempts = Math.max(acc.attempts, att);
    }
    if (Number.isFinite(max)) acc.maxAttempts = max;
    acc.backoffSeconds = backoff !== null && Number.isFinite(backoff) ? backoff : null;
    return;
  }
  const isRelease = RELEASE_PREEMPTED_RE.test(message);
  if (isRelease || RESTART_RECOVERY_RE.test(message)) {
    acc.sawRecovery = true;
    if (!acc.pendingAttempt) {
      acc.pendingAttempt = true;
      acc.releasingOld = isRelease;
      acc.attempts = Math.max(acc.attempts, acc.completedRecoveries + 1);
    } else if (!isRelease) {
      acc.releasingOld = false;
    }
    return;
  }
  if (WORKER_TOOK_RUN_RE.test(message)) {
    if (acc.pendingAttempt) {
      acc.pendingAttempt = false;
      acc.releasingOld = false;
      acc.completedRecoveries += 1;
    }
    return;
  }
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

  const make = (kind: SpotRecoveryKind, att: number, badge: string, summary: string, max = maxAttempts): SpotRecovery => ({
    kind,
    attempts: att,
    maxAttempts: max,
    resumeEpoch,
    backoffSeconds,
    badge,
    summary,
  });
  const makeResumed = (n: number, lead: string, epPrefix: string, tail: string): SpotRecovery => {
    const count = n === 1 ? '1 spot preemption' : `${n} spot preemptions`;
    const ep = resumeEpoch !== null ? ` (${epPrefix}resumed from epoch ${resumeEpoch})` : '';
    return make('resumed', n, `Auto-resumed (${n}×)`, `${lead} ${count}${ep}${tail}.`);
  };

  const effectivePhase = cloud.ended_in ?? cloud.phase;
  const inPreTraining = PRE_TRAIN_PHASES.has(cloud.phase);
  const phasePastLaunch = PAST_LAUNCH_PHASES.has(cloud.phase);
  const reachedTraining = TRAIN_PHASES.has(cloud.phase) || (cloud.ended_in !== undefined && cloud.ended_in !== null && TRAIN_PHASES.has(cloud.ended_in));
  const endedInPreTraining = PRE_TRAIN_PHASES.has(effectivePhase);
  const isPreTrainingError =
    run?.error_code === 'cloud_boot_failed' ||
    run?.error_code === 'cloud_launch_failed' ||
    (run?.error_code === 'cloud_sync_failed' && cloud.ended_in !== 'collecting' && cloud.phase !== 'collecting');

  const pendingLog = acc.pendingAttempt && (acc.releasingOld || !reachedTraining);
  const logCompleted = acc.pendingAttempt && !pendingLog ? acc.completedRecoveries + 1 : acc.completedRecoveries;
  const tailTruncated = acc.firstAttemptSeen !== null && acc.firstAttemptSeen > 1;
  const resolvedCompleted = acc.sawRecovery
    ? tailTruncated && (reachedTraining || run?.status === 'completed')
      ? Math.max(logCompleted, structuredRetries, acc.firstAttemptSeen! - 1 + logCompleted)
      : logCompleted
    : run?.status === 'completed' || reachedTraining
      ? structuredRetries
      : 0;
  const logsClearedRecovery = !pendingLog && logCompleted > 0 && logCompleted >= structuredRetries;
  const structuredRecovering = !!cp?.recovering && !phasePastLaunch && !logsClearedRecovery;

  if (run?.status === 'failed') {
    const isLostErr = run.error_code === 'cloud_instance_lost' || run.error_code == null;
    if (isLostErr && exhaustedMax !== null) {
      const unit = exhaustedMax === 1 ? 'attempt' : 'attempts';
      return make('exhausted', Math.max(attempts, exhaustedMax), 'Auto-resume exhausted', `Spot worker preempted; automatic checkpoint resume exhausted all ${exhaustedMax} ${unit}. Permanent failure — resume manually to continue from the last synced checkpoint.`, exhaustedMax);
    }
    if (isLostErr && noCheckpoint) {
      return make('no_checkpoint', attempts, 'Preempted · no checkpoint', 'Spot worker was preempted with no resumable synced checkpoint (weights/last.folo), so automatic recovery could not run. Permanent failure — start the run again to retry.');
    }
    const failedBeforeTraining = !acc.sawRecovery && structuredRetries > 0 && (endedInPreTraining || isPreTrainingError);
    if (pendingLog || structuredRecovering || failedBeforeTraining) {
      const attNum = Math.max(attempts, 1);
      const attText = maxAttempts !== null ? `${attNum} of ${maxAttempts}` : `${attNum}`;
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
  const activeBeforeTraining = !acc.sawRecovery && structuredRetries > 0 && inPreTraining;
  if (active && (pendingLog || structuredRecovering || activeBeforeTraining)) {
    const cur = Math.max(attempts, 1);
    const badge = maxAttempts !== null ? `Spot auto-resume ${cur}/${maxAttempts}` : `Spot auto-resume #${cur}`;
    const detail = maxAttempts !== null ? `attempt ${cur} of ${maxAttempts}` : `attempt ${cur}`;
    const stepText = STEP_TEXT[cloud.phase] ?? 'releasing the preempted worker and provisioning a replacement';
    const epNote = resumeEpoch !== null ? ` from epoch ${resumeEpoch}` : '';
    return make('recovering', cur, badge, `Spot worker preempted — automatically ${stepText} to resume${epNote} (${detail}). Automatic recovery in progress, not a permanent failure.`);
  }

  return resolvedCompleted > 0 ? makeResumed(resolvedCompleted, 'Recovered automatically from', '', '') : null;
}

/** Derives spot preemption recovery status from a cloud run's state and log lines. */
export function parseSpotRecovery(cloud: Pick<RunCloud, 'phase' | 'ended_in'>, run: SpotRecoveryRun | undefined, logs: readonly LogLine[]): SpotRecovery | null {
  const acc = emptyAcc();
  for (const line of logs) scanMessage(acc, line.message);
  return resolveRecovery(acc, cloud, run);
}

/** Incremental scanner over `LiveRun.logsLog` with structural memoization to avoid 10 Hz DOM churn. */
export class SpotRecoveryTracker {
  #cursor: LogCursor | null = null;
  #acc: ScanAcc = emptyAcc();
  #last: SpotRecovery | null = null;
  #runId: string | null = null;

  sync(log: AppendLog<LogLine>, cloud: Pick<RunCloud, 'phase' | 'ended_in'> | undefined, run: SpotRecoveryRun | undefined): SpotRecovery | null {
    const runId = run?.id ?? null;
    const sameRun = runId !== null && this.#runId === runId;
    if (runId !== null && !sameRun) {
      this.#runId = runId;
      this.#acc = emptyAcc();
      this.#cursor = null;
      this.#last = null;
    }

    const r = log.read(this.#cursor);
    this.#cursor = r.cursor;
    if (r.reset) {
      const fresh = emptyAcc();
      for (const line of r.added) scanMessage(fresh, line.message);
      const hasSignal = fresh.sawManualReset || fresh.sawRecovery || fresh.exhaustedMax !== null || fresh.noCheckpoint || fresh.stoppedDuringRecovery;
      if (!sameRun || r.added.length === 0 || hasSignal) this.#acc = fresh;
      else for (const line of r.added) scanMessage(this.#acc, line.message);
    } else {
      for (const line of r.added) scanMessage(this.#acc, line.message);
    }

    const next = cloud ? resolveRecovery(this.#acc, cloud, run) : null;
    if (sameRecovery(this.#last, next)) return this.#last;
    return (this.#last = next);
  }
}
