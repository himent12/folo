// Live SSE monitor for an RL training run: pipeline phases, transfer summary, return/loss sparklines, and per-env scores.
import CircleAlert from '$icons/circle-alert';
import Square from '$icons/square';
import { computed, css, effect, For, signal, untrack, type ReadSignal } from 'fw';
import { hub } from '$lib/api/index';
import type { RlEnvScore, RlRun, RlRunDone, RlRunIteration, RlRunMetrics, RlRunPhase, RlTransferSummary } from '$lib/api/types';
import Sparkline from '$lib/charts/Sparkline';
import { num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Stat from '$lib/ui/Stat';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import Callout from '../run/Callout';
import { ContinuePolicy, DownloadPolicy } from './Controls';
import { BASE_KIND_LABEL, isRlTerminal, mapRlEventStatus, mergeRlIterations, PHASE_LABEL, PHASE_ORDER, rlPhaseTier, rlRunBadgeState, rlStatusRank } from './state';

const sparkCard = (title: string, values: ReadSignal<number[]>, value: () => string, color: string) => (
  <div class="spark-card">
    <div class="spark-head"><span class="spark-title">{title}</span><span class="num spark-val">{value()}</span></div>
    <Sparkline values={values.get()} width={260} height={44} color={color} />
  </div>
);

export default function LiveRunMonitor(props: { run: RlRun; onRefresh: () => void; onContinuePolicy?: (policyId: string) => void }) {
  const status = signal<RlRun['status']>(props.run.status), phase = signal<RlRunPhase>(props.run.phase);
  const phaseDetail = signal<string | null>(props.run.phase_detail ?? null), transfer = signal<RlTransferSummary | null>(props.run.transfer ?? null);
  const iterations = signal<RlRunIteration[]>([]), runIteration = signal<number>(props.run.iteration), scores = signal<RlEnvScore[]>(props.run.env_scores);
  const meanReturn = signal<number | null>(props.run.mean_return ?? null), bestReturn = signal<number | null>(props.run.best_return ?? null);
  const policyId = signal<string | null>(props.run.policy_id ?? null), errorMsg = signal<string | null>(props.run.error ?? null), stopping = signal(false);

  const raiseBest = (v: number) => bestReturn.set((prev) => (prev === null ? v : Math.max(prev, v)));
  let closeStream: (() => void) | null = null, loadSeq = 0;
  let activeSession: { id: string; lastInitial: RlRun | null; applyExternal: (r: RlRun, notifyOnTerminal?: boolean) => void } | null = null;
  const runId = computed(() => props.run.id);

  effect(() => {
    const id = runId.get(), connecting = (void hub.epoch, hub.mode === 'connecting'), initial = untrack(() => props.run), seq = ++loadSeq;
    closeStream?.(); closeStream = null;
    status.set(initial.status); phase.set(initial.phase); phaseDetail.set(initial.phase_detail ?? null);
    transfer.set(initial.transfer ?? null); iterations.set([]); runIteration.set(initial.iteration);
    scores.set(initial.env_scores); meanReturn.set(initial.mean_return ?? null); bestReturn.set(initial.best_return ?? null);
    policyId.set(initial.policy_id ?? null); errorMsg.set(initial.error ?? null); stopping.set(false);

    const ac = new AbortController(), seenPhases = new Set<RlRunPhase>();
    const recordPhase = (p: RlRunPhase) => {
      seenPhases.add(p);
      if (hub.mode === 'mock' && p === 'collecting_episodes') seenPhases.add('adapting_dynamics');
      else if (hub.mode !== 'mock' && p === 'adapting_dynamics') seenPhases.add('collecting_episodes');
    };
    recordPhase(initial.phase);
    let terminalClosed = false, terminalNotified = isRlTerminal(initial.status), backfilledIter = terminalNotified ? initial.iteration : 0;
    const isLive = () => seq === loadSeq && !terminalClosed;
    const isCurrent = () => seq === loadSeq && !ac.signal.aborted;
    const currentIteration = () => Math.max(runIteration.peek(), iterations.peek().at(-1)?.iteration ?? 0);
    const isPhaseRegressed = (cur: RlRunPhase, next: RlRunPhase) => {
      const [ct, nt] = [rlPhaseTier(cur), rlPhaseTier(next)];
      return nt < ct || (nt === ct && next !== cur && seenPhases.has(next));
    };
    const stopStream = () => { terminalClosed = true; closeStream?.(); closeStream = null; };
    const notifyTerminalRefresh = () => { if (!terminalNotified) { terminalNotified = true; props.onRefresh(); } };

    const applyMetricsSnapshot = (m: RlRunMetrics, allowReturnFill = false) => {
      const prevIter = currentIteration(), metricsIter = m.iterations.at(-1)?.iteration ?? 0;
      iterations.set((prev) => mergeRlIterations(prev, m.iterations));
      if (m.env_scores.length && (scores.peek().length === 0 || metricsIter >= prevIter)) scores.set(m.env_scores);
      if (allowReturnFill && m.iterations.length) {
        const last = m.iterations.at(-1)!;
        if (meanReturn.peek() === null) meanReturn.set(last.mean_return);
        raiseBest(Math.max(...m.iterations.map((x) => x.mean_return)));
      }
    };

    const applyRunSnapshot = (r: RlRun) => {
      const curStatus = status.peek(), curPhase = phase.peek(), curIter = currentIteration();
      const curTerminal = isRlTerminal(curStatus), incTerminal = isRlTerminal(r.status);
      const nextPhase: RlRunPhase = incTerminal ? (r.status as RlRunPhase) : r.phase;
      const [curRank, incRank] = [rlStatusRank(curStatus), rlStatusRank(r.status)];
      const lockedTerminal = curTerminal && (!incTerminal || r.status !== curStatus);
      const statusRegressed = incRank < curRank, statusAdvanced = !lockedTerminal && incRank > curRank;
      const [curTier, incTier] = [rlPhaseTier(curPhase), rlPhaseTier(nextPhase)];
      const phaseRegressed = !statusAdvanced && !incTerminal && isPhaseRegressed(curPhase, nextPhase);
      const phaseAdvanced = !lockedTerminal && !statusRegressed && (incTier > curTier || (incTier === curTier && nextPhase !== curPhase && !seenPhases.has(nextPhase)));
      const iterRegressed = r.iteration < curIter, iterAdvanced = r.iteration > curIter, transferRegressed = transfer.peek() !== null && !r.transfer;

      runIteration.set((prev) => Math.max(prev, r.iteration));
      if (r.transfer) transfer.set(r.transfer);
      if (r.best_return != null) raiseBest(r.best_return);

      if (lockedTerminal || statusRegressed) {
        if (r.mean_return != null && meanReturn.peek() === null) meanReturn.set(r.mean_return);
        if (r.env_scores.length && scores.peek().length === 0) scores.set(r.env_scores);
        if (!lockedTerminal && r.error != null && errorMsg.peek() === null) errorMsg.set(r.error);
        return;
      }

      if (r.policy_id) policyId.set(r.policy_id);
      const staleProgress = !statusAdvanced && (phaseRegressed || iterRegressed);
      if (statusAdvanced || !staleProgress) {
        status.set(r.status);
        if (statusAdvanced || phaseAdvanced) { phase.set(nextPhase); recordPhase(nextPhase); phaseDetail.set(incTerminal && r.phase !== r.status ? null : (r.phase_detail ?? null)); }
        else if (incTerminal) { phase.set(nextPhase); recordPhase(nextPhase); if (r.phase === r.status && r.phase_detail !== undefined) phaseDetail.set(r.phase_detail ?? null); }
        else if (!transferRegressed && (iterAdvanced || r.phase_detail)) phaseDetail.set(r.phase_detail ?? null);
      }

      const behindLive = staleProgress || iterRegressed;
      if (r.env_scores.length && (!behindLive || scores.peek().length === 0)) scores.set(r.env_scores);
      if (r.mean_return != null && (!behindLive || meanReturn.peek() === null)) meanReturn.set(r.mean_return);
      if (r.error != null) errorMsg.set(r.error);
      else if (r.error === null && r.status !== 'failed' && !staleProgress) errorMsg.set(null);
    };

    const fetchMetrics = (allowReturnFill: boolean) =>
      void hub.api.rlRunMetrics(id, ac.signal).then((m) => isCurrent() && applyMetricsSnapshot(m, allowReturnFill)).catch(() => {});

    const reconcile = (notifyOnTerminal: boolean) => {
      if (hub.mode === 'connecting') return;
      void Promise.all([hub.api.rlRun(id, ac.signal).catch(() => null), hub.api.rlRunMetrics(id, ac.signal).catch(() => null)]).then(([runSnap, metricsSnap]) => {
        if (!isCurrent()) return;
        if (metricsSnap) applyMetricsSnapshot(metricsSnap, true);
        if (runSnap) {
          applyRunSnapshot(runSnap);
          if (isRlTerminal(runSnap.status)) { stopStream(); if (notifyOnTerminal) notifyTerminalRefresh(); }
        }
      });
    };

    const applyExternal = (incoming: RlRun, notifyOnTerminal = true) => {
      if (!isCurrent()) return;
      const wasTerminal = isRlTerminal(status.peek());
      applyRunSnapshot(incoming);
      if (!isRlTerminal(incoming.status)) return;
      stopStream();
      if (notifyOnTerminal && !wasTerminal && isRlTerminal(status.peek())) notifyTerminalRefresh();
      else terminalNotified = true;
      stopping.set(false);
      const latestIter = iterations.peek().at(-1)?.iteration ?? 0;
      const missingMetrics = incoming.iteration > latestIter || iterations.peek().length < incoming.iteration;
      if (!connecting && hub.mode !== 'connecting' && incoming.iteration > backfilledIter && missingMetrics) {
        backfilledIter = incoming.iteration;
        fetchMetrics(true);
      }
    };

    const session = (activeSession = { id, lastInitial: initial as RlRun | null, applyExternal });
    if (!connecting) fetchMetrics(false);

    if (!connecting && !isRlTerminal(initial.status)) {
      // Dedicated terminal events carry their result. A status-only event still needs reconciliation.
      const finish = (next: 'done' | 'failed' | 'stopped', apply?: () => void) => {
        if (!isLive()) return;
        status.set(next); phase.set(next); recordPhase(next); phaseDetail.set(null);
        apply?.(); stopStream(); notifyTerminalRefresh();
      };
      const unsub = hub.api.rlRunEvents(id, {
        status: (ev) => {
          if (!isLive()) return;
          const next = mapRlEventStatus(ev.status), cur = status.peek();
          if (rlStatusRank(next) < rlStatusRank(cur) || (isRlTerminal(cur) && next !== cur)) return;
          status.set(next);
          if (ev.error != null) errorMsg.set(ev.error);
          if (isRlTerminal(next)) { phase.set(next); recordPhase(next); phaseDetail.set(null); stopStream(); reconcile(false); notifyTerminalRefresh(); }
        },
        phase: (ev) => {
          if (!isLive() || isRlTerminal(status.peek())) return;
          if (isPhaseRegressed(phase.peek(), ev.phase)) { if (ev.transfer && !transfer.peek()) transfer.set(ev.transfer); return; }
          const terminalPhase = isRlTerminal(ev.phase);
          if (!terminalPhase && status.peek() === 'queued' && ev.phase !== 'queued') status.set('running');
          phase.set(ev.phase); recordPhase(ev.phase);
          if (ev.detail !== undefined) phaseDetail.set(ev.detail ?? null);
          if (ev.transfer) transfer.set(ev.transfer);
          if (terminalPhase) reconcile(true);
        },
        iteration: (it) => {
          if (!isLive()) return;
          const prevIter = currentIteration();
          iterations.set((prev) => mergeRlIterations(prev, [it]));
          runIteration.set((prev) => Math.max(prev, it.iteration));
          if (it.iteration >= prevIter) meanReturn.set(it.mean_return);
          raiseBest(it.mean_return);
        },
        env_eval: (ev) => { if (isLive()) scores.set(ev.scores); },
        done: (ev: RlRunDone) => finish('done', () => {
          if (ev.mean_return !== null) meanReturn.set(ev.mean_return);
          if (ev.best_return !== null) raiseBest(ev.best_return);
          if (ev.policy_id) policyId.set(ev.policy_id);
        }),
        failed: (ev) => finish('failed', () => errorMsg.set(ev.error)),
        stopped: () => finish('stopped'),
        reconnect: () => { if (isLive()) reconcile(true); },
      });
      if (terminalClosed) unsub(); else closeStream = unsub;
    }
    return () => { ac.abort(); stopStream(); if (activeSession === session) activeSession = null; };
  });

  effect(() => {
    const incoming = props.run;
    untrack(() => {
      if (!activeSession || activeSession.id !== incoming.id) return;
      if (activeSession.lastInitial === incoming) { activeSession.lastInitial = null; return; }
      activeSession.applyExternal(incoming);
    });
  });

  const totalIters = computed(() => Math.max(1, props.run.total_iterations || props.run.config.iterations || 1));
  const doneIters = computed(() => Math.max(props.run.iteration, runIteration.get(), iterations.get().length, iterations.get().at(-1)?.iteration ?? 0));
  const progress = computed(() => (status.get() === 'done' ? 1 : Math.min(1, doneIters.get() / totalIters.get())));
  const active = computed(() => !isRlTerminal(status.get())), latest = computed(() => iterations.get().at(-1) ?? null);
  const returnsSeries = computed(() => iterations.get().map((i) => i.mean_return));
  const lossSeries = computed(() => iterations.get().map((i) => i.actor_loss + i.critic_loss));
  const phases = computed(() =>
    props.run.config.adapt_epochs === 0 && props.run.base_model_kind !== 'detect' && props.run.base_model_kind !== 'world'
      ? PHASE_ORDER.filter((p) => p !== 'adapting_dynamics') : PHASE_ORDER);
  const phaseIndex = computed(() => phases.get().indexOf(phase.get()));

  async function stopRun() {
    if (stopping.peek()) return;
    const { id, name } = props.run, session = activeSession;
    stopping.set(true);
    try {
      const updated = await hub.api.stopRlRun(id);
      if (updated && session && activeSession === session) session.applyExternal(updated, false);
      props.onRefresh();
      toast.info(updated?.status === 'stopped' ? `Stopped ${name}.` : `Stopping ${name}…`);
    } catch (err) { toast.error(err, 'Could not stop RL run'); }
    finally { if (activeSession === session) stopping.set(false); }
  }

  return (
    <div data-rl-run-monitor={props.run.id}>
      <Panel title={`RL run: ${props.run.name}`} pad="none" actions={() => (
        <div class="mon-acts">
          <StatusBadge state={rlRunBadgeState({ status: status.get(), phase: phase.get() })} />
          {active.get() ? <Button size="sm" variant="danger" icon={Square} loading={stopping.get()} onclick={() => void stopRun()}>Stop</Button> : null}
          {policyId.get() ? <><DownloadPolicy id={policyId.get()!} /><ContinuePolicy id={policyId.get()!} onContinue={props.onContinuePolicy} /></> : null}
        </div>
      )}>
        <div class="mon-body">
          <div class="mon-meta">
            <Meta>
              <span>{`${BASE_KIND_LABEL[props.run.base_model_kind]}: ${props.run.base_model_name}`}</span>
              <span class="num">{`${props.run.env_ids.length} ${props.run.env_ids.length === 1 ? 'env' : 'envs'}`}</span>
              <span>{`Preset: ${props.run.config.preset ?? 'balanced'}`}</span>
              <span>{`Device: ${props.run.config.device ?? 'auto'}`}</span>
            </Meta>
            {transfer.get() ? (
              <div class="transfer-row">
                <Badge tone="info" mono>{`Transferred ${transfer.get()!.loaded_tensors}/${transfer.get()!.total_tensors} tensors from ${transfer.get()!.source_task}`}</Badge>
                {transfer.get()!.note ? <span class="transfer-note">{transfer.get()!.note}</span> : null}
              </div>
            ) : null}
          </div>

          <ol class="phase-steps" aria-label="RL pipeline phases">
            <For each={phases.get()}>
              {(step) => {
                const idx = () => phases.get().indexOf(step());
                const state = () => status.get() === 'done' ? 'done' : phase.get() === step() ? 'active' : phaseIndex.get() > idx() && idx() >= 0 ? 'done' : 'pending';
                return <li class={`phase-step ${state()}`}><span class="dot" aria-hidden="true"></span><span>{PHASE_LABEL[step()]}</span></li>;
              }}
            </For>
          </ol>

          <div class="prog-row">
            <div class="prog-head num"><span>{phaseDetail.get() ?? PHASE_LABEL[phase.get()]}</span><span>{`${doneIters.get()} / ${totalIters.get()} iterations`}</span></div>
            <Progress value={progress.get()} size="md" tone={status.get() === 'failed' ? 'danger' : status.get() === 'done' ? 'success' : 'accent'}
              label={`RL progress ${doneIters.get()} of ${totalIters.get()} iterations`} />
          </div>

          {errorMsg.get() ? <div class="err-pad"><Callout tone="danger" icon={CircleAlert} title="RL run failed" role="alert">{errorMsg.get()}</Callout></div> : null}

          <KpiStrip flush label="RL run metrics">
            <Stat label="Mean return" value={num(meanReturn.get(), 2)} /><Stat label="Best return" value={num(bestReturn.get(), 2)} />
            <Stat label="Actor loss" value={num(latest.get()?.actor_loss, 3)} /><Stat label="Critic loss" value={num(latest.get()?.critic_loss, 3)} />
            <Stat label="Entropy" value={num(latest.get()?.entropy, 3)} />
          </KpiStrip>

          {iterations.get().length >= 2 ? (
            <div class="sparks">
              {sparkCard('Mean return', returnsSeries, () => num(meanReturn.get(), 2), 'var(--chart-1)')}
              {sparkCard('Total RL loss', lossSeries, () => num(lossSeries.get().at(-1), 3), 'var(--chart-2)')}
            </div>
          ) : null}

          {scores.get().length > 0 ? (
            <div class="env-scores">
              <h3 class="scores-title">Per-environment evaluation return</h3>
              <table class="table" aria-label="Per-environment RL evaluation scores">
                <thead><tr><th>Environment</th><th class="r">Episodes</th><th class="r">Mean return</th></tr></thead>
                <tbody>
                  <For each={scores.get()} key={(s) => s.env_id}>
                    {(s) => <tr><td>{s().env_name}</td><td class="r num">{num(s().episodes)}</td><td class="r num">{num(s().mean_return, 2)}</td></tr>}
                  </For>
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
      </Panel>
    </div>
  );
}

css`
  .mon-acts { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .mon-body { display: grid; grid-template-columns: minmax(0, 1fr); }
  .mon-meta { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-2); padding: var(--space-3) var(--space-4); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .transfer-row { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); min-width: 0; }
  .transfer-row :global(.badge) { max-width: 100%; height: auto; min-height: 20px; padding-block: 2px; line-height: var(--type-sm-line); white-space: normal; overflow-wrap: anywhere; }
  .transfer-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .phase-steps { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-4); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .phase-step { display: inline-flex; align-items: center; gap: 6px; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .phase-step .dot { width: 8px; height: 8px; border-radius: var(--radius-full); background: var(--line-default); flex-shrink: 0; }
  .phase-step.done { color: var(--success-text); }
  .phase-step.done .dot { background: var(--success-solid); }
  .phase-step.active { color: var(--accent-text); font-weight: var(--weight-semibold); }
  .phase-step.active .dot { background: var(--accent-solid); }
  .prog-row { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .prog-head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: var(--space-1) var(--space-3); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .err-pad { padding: 0 var(--space-4) var(--space-4); }
  .sparks { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); padding: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .spark-card { display: grid; grid-template-columns: minmax(0, 1fr); min-width: 0; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .spark-card :global(svg) { max-width: 100%; height: auto; }
  .spark-head { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); }
  .spark-title { color: var(--text-secondary); }
  .spark-val { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .env-scores { border-top: 1px solid var(--line-subtle); min-width: 0; }
  .env-scores .table td:first-child { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .scores-title { padding: var(--space-3) var(--space-4) var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); color: var(--text-secondary); }
  @media (max-width: 767px) {
    .sparks { grid-template-columns: minmax(0, 1fr); }
    .env-scores .table :is(th, td) { padding-inline: var(--space-2); }
    .mon-body :global(.kpi-strip) { --kpi-columns: repeat(2, minmax(0, 1fr)); }
    .mon-body :global(.kpi-strip .stat) { padding-inline: var(--space-2); }
    .mon-body :global(.kpi-strip .value) { font-size: var(--type-xl-size); height: auto; }
  }
`;
