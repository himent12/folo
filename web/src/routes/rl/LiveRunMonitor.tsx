// Live SSE monitor for an RL training run: pipeline phases, transfer summary, return/loss sparklines, and per-env scores.
import CircleAlert from '$icons/circle-alert';
import Download from '$icons/download';
import Sparkles from '$icons/sparkles';
import Square from '$icons/square';
import { computed, css, effect, For, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { RlEnvScore, RlRun, RlRunIteration, RlRunPhase, RlTransferSummary } from '$lib/api/types';
import Sparkline from '$lib/charts/Sparkline';
import { num } from '$lib/format';
import { href } from '$lib/router';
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
import { BASE_KIND_LABEL, isRlTerminal, mapRlEventStatus, mergeRlIterations, PHASE_LABEL, PHASE_ORDER, rlRunBadgeState } from './state';

export default function LiveRunMonitor(props: {
  run: RlRun;
  onRefresh: () => void;
  onContinuePolicy?: (policyId: string) => void;
}) {
  const status = signal<RlRun['status']>(props.run.status);
  const phase = signal<RlRunPhase>(props.run.phase);
  const phaseDetail = signal<string | null>(props.run.phase_detail ?? null);
  const transfer = signal<RlTransferSummary | null>(props.run.transfer ?? null);
  const iterations = signal<RlRunIteration[]>([]);
  const runIteration = signal<number>(props.run.iteration);
  const scores = signal<RlEnvScore[]>(props.run.env_scores);
  const meanReturn = signal<number | null>(props.run.mean_return ?? null);
  const bestReturn = signal<number | null>(props.run.best_return ?? null);
  const policyId = signal<string | null>(props.run.policy_id ?? null);
  const errorMsg = signal<string | null>(props.run.error ?? null);
  const stopping = signal(false);

  let closeStream: (() => void) | null = null;
  let loadSeq = 0;

  effect(() => {
    const id = props.run.id;
    const initial = untrack(() => props.run);
    const seq = ++loadSeq;
    closeStream?.();
    closeStream = null;
    status.set(initial.status);
    phase.set(initial.phase);
    phaseDetail.set(initial.phase_detail ?? null);
    transfer.set(initial.transfer ?? null);
    iterations.set([]);
    runIteration.set(initial.iteration);
    scores.set(initial.env_scores);
    meanReturn.set(initial.mean_return ?? null);
    bestReturn.set(initial.best_return ?? null);
    policyId.set(initial.policy_id ?? null);
    errorMsg.set(initial.error ?? null);
    stopping.set(false);

    const ac = new AbortController();
    let terminalClosed = false;
    let terminalNotified = false;
    const stopStream = () => {
      terminalClosed = true;
      closeStream?.();
      closeStream = null;
    };
    const notifyTerminalRefresh = () => {
      if (terminalNotified) return;
      terminalNotified = true;
      props.onRefresh();
    };
    const applyRunSnapshot = (r: RlRun) => {
      const lockedTerminal = isRlTerminal(status.peek()) && !isRlTerminal(r.status);
      if (!lockedTerminal) {
        status.set(r.status);
        phase.set(r.phase);
        phaseDetail.set(r.phase_detail ?? null);
      }
      runIteration.set((prev) => Math.max(prev, r.iteration));
      if (r.transfer) transfer.set(r.transfer);
      if (r.env_scores.length) scores.set(r.env_scores);
      if (r.mean_return !== undefined && r.mean_return !== null) meanReturn.set(r.mean_return);
      if (r.best_return !== undefined && r.best_return !== null) bestReturn.set(r.best_return);
      if (r.policy_id) policyId.set(r.policy_id);
      if (r.error !== undefined && r.error !== null) errorMsg.set(r.error);
      else if (!lockedTerminal && r.error === null) errorMsg.set(null);
    };
    const reconcile = (notifyOnTerminal: boolean) => {
      void Promise.all([
        hub.api.rlRun(id, ac.signal).catch(() => null),
        hub.api.rlRunMetrics(id, ac.signal).catch(() => null),
      ]).then(([runSnap, metricsSnap]) => {
        if (seq !== loadSeq || ac.signal.aborted) return;
        if (metricsSnap) {
          iterations.set((prev) => mergeRlIterations(prev, metricsSnap.iterations));
          if (metricsSnap.env_scores.length) scores.set(metricsSnap.env_scores);
          const last = metricsSnap.iterations.at(-1);
          if (last && meanReturn.peek() === null) meanReturn.set(last.mean_return);
          if (metricsSnap.iterations.length) {
            const maxRet = Math.max(...metricsSnap.iterations.map((x) => x.mean_return));
            bestReturn.set((prev) => (prev === null ? maxRet : Math.max(prev, maxRet)));
          }
        }
        if (runSnap) {
          applyRunSnapshot(runSnap);
          if (isRlTerminal(runSnap.status)) {
            stopStream();
            if (notifyOnTerminal) notifyTerminalRefresh();
          }
        }
      });
    };

    void hub.api.rlRunMetrics(id, ac.signal).then((m) => {
      if (seq !== loadSeq || ac.signal.aborted) return;
      iterations.set((prev) => mergeRlIterations(prev, m.iterations));
      if (m.env_scores.length) scores.set(m.env_scores);
    }).catch(() => {});

    if (!isRlTerminal(initial.status)) {
      const unsub = hub.api.rlRunEvents(id, {
        status: (ev) => {
          if (seq !== loadSeq) return;
          const next = mapRlEventStatus(ev.status);
          if (isRlTerminal(status.peek()) && !isRlTerminal(next)) return;
          status.set(next);
          if (ev.error !== undefined && ev.error !== null) errorMsg.set(ev.error);
          if (isRlTerminal(next)) {
            phase.set(next);
            phaseDetail.set(null);
            stopStream();
            reconcile(false);
            notifyTerminalRefresh();
          }
        },
        phase: (ev) => {
          if (seq !== loadSeq) return;
          if (status.peek() === 'queued' && ev.phase !== 'queued' && ev.phase !== 'done' && ev.phase !== 'failed' && ev.phase !== 'stopped') {
            status.set('running');
          }
          phase.set(ev.phase);
          if (ev.detail !== undefined) phaseDetail.set(ev.detail ?? null);
          if (ev.transfer) transfer.set(ev.transfer);
        },
        iteration: (it) => {
          if (seq !== loadSeq) return;
          iterations.set((prev) => mergeRlIterations(prev, [it]));
          meanReturn.set(it.mean_return);
          bestReturn.set((prev) => (prev === null ? it.mean_return : Math.max(prev, it.mean_return)));
        },
        env_eval: (ev) => {
          if (seq !== loadSeq) return;
          scores.set(ev.scores);
        },
        done: (ev) => {
          if (seq !== loadSeq) return;
          status.set('done');
          phase.set('done');
          phaseDetail.set(null);
          if (ev.mean_return !== null) meanReturn.set(ev.mean_return);
          if (ev.best_return !== null) bestReturn.set(ev.best_return);
          if (ev.policy_id) policyId.set(ev.policy_id);
          stopStream();
          notifyTerminalRefresh();
        },
        failed: (ev) => {
          if (seq !== loadSeq) return;
          status.set('failed');
          phase.set('failed');
          phaseDetail.set(null);
          errorMsg.set(ev.error);
          stopStream();
          notifyTerminalRefresh();
        },
        stopped: () => {
          if (seq !== loadSeq) return;
          status.set('stopped');
          phase.set('stopped');
          phaseDetail.set(null);
          stopStream();
          notifyTerminalRefresh();
        },
        reconnect: () => {
          if (seq !== loadSeq) return;
          reconcile(true);
        },
      });
      if (terminalClosed) unsub();
      else closeStream = unsub;
    }

    return () => {
      ac.abort();
      closeStream?.();
      closeStream = null;
    };
  });

  onCleanup(() => { closeStream?.(); closeStream = null; });

  const totalIters = computed(() => Math.max(1, props.run.total_iterations || props.run.config.iterations || 1));
  const doneIters = computed(() =>
    Math.max(props.run.iteration, runIteration.get(), iterations.get().length, iterations.get().at(-1)?.iteration ?? 0),
  );
  const progress = computed(() => (status.get() === 'done' ? 1 : Math.min(1, doneIters.get() / totalIters.get())));
  const active = computed(() => !isRlTerminal(status.get()));
  const latest = computed(() => iterations.get().at(-1) ?? null);
  const returnsSeries = computed(() => iterations.get().map((i) => i.mean_return));
  const lossSeries = computed(() => iterations.get().map((i) => i.actor_loss + i.critic_loss));
  const phases = computed(() =>
    props.run.config.adapt_epochs === 0 && props.run.base_model_kind !== 'detect' && props.run.base_model_kind !== 'world'
      ? PHASE_ORDER.filter((p) => p !== 'adapting_dynamics')
      : [...PHASE_ORDER],
  );
  const phaseIndex = computed(() => phases.get().indexOf(phase.get()));

  async function stopRun() {
    if (stopping.peek()) return;
    stopping.set(true);
    try {
      await hub.api.stopRlRun(props.run.id);
      props.onRefresh();
      toast.info(`Stopping ${props.run.name}…`);
    } catch (err) {
      toast.error(err, 'Could not stop RL run');
    } finally {
      stopping.set(false);
    }
  }

  return (
    <div data-rl-run-monitor={props.run.id}>
    <Panel
      title={`RL run: ${props.run.name}`}
      pad="none"
      actions={() => (
        <div class="mon-acts">
          <StatusBadge state={rlRunBadgeState({ status: status.get(), phase: phase.get() })} />
          {active.get() ? (
            <Button size="sm" variant="danger" icon={Square} loading={stopping.get()} onclick={() => void stopRun()}>Stop</Button>
          ) : null}
          {policyId.get() ? (
            <>
              <Button
                size="sm"
                variant="secondary"
                icon={Download}
                disabled={hub.mode === 'mock'}
                title={hub.mode === 'mock' ? 'Binary policy download requires a live server.' : 'Download trained policy.folo'}
                href={hub.mode === 'mock' ? undefined : hub.api.rlPolicyWeightsUrl(policyId.get()!)}
              >
                Download policy.folo
              </Button>
              <Button
                size="sm"
                variant="primary"
                icon={Sparkles}
                href={href(`/rl?base=${encodeURIComponent(`omni-rl:${policyId.get()!}`)}`)}
                onclick={props.onContinuePolicy ? (e) => { e.preventDefault(); props.onContinuePolicy!(policyId.get()!); } : undefined}
              >
                Continue RL
              </Button>
            </>
          ) : null}
        </div>
      )}
    >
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
              <Badge tone="info" mono>
                {`Transferred ${transfer.get()!.loaded_tensors}/${transfer.get()!.total_tensors} tensors from ${transfer.get()!.source_task}`}
              </Badge>
              {transfer.get()!.note ? <span class="transfer-note">{transfer.get()!.note}</span> : null}
            </div>
          ) : null}
        </div>

        <ol class="phase-steps" aria-label="RL pipeline phases">
          <For each={phases.get()}>
            {(step) => {
              const idx = () => phases.get().indexOf(step());
              const state = () =>
                status.get() === 'done' ? 'done'
                  : phase.get() === step() ? 'active'
                  : phaseIndex.get() > idx() && idx() >= 0 ? 'done' : 'pending';
              return (
                <li class={`phase-step ${state()}`}>
                  <span class="dot" aria-hidden="true"></span>
                  <span>{PHASE_LABEL[step()]}</span>
                </li>
              );
            }}
          </For>
        </ol>

        <div class="prog-row">
          <div class="prog-head num">
            <span>{phaseDetail.get() ?? PHASE_LABEL[phase.get()]}</span>
            <span>{`${doneIters.get()} / ${totalIters.get()} iterations`}</span>
          </div>
          <Progress
            value={progress.get()}
            size="md"
            tone={status.get() === 'failed' ? 'danger' : status.get() === 'done' ? 'success' : 'accent'}
            label={`RL progress ${doneIters.get()} of ${totalIters.get()} iterations`}
          />
        </div>

        {errorMsg.get() ? (
          <div class="err-pad">
            <Callout tone="danger" icon={CircleAlert} title="RL run failed" role="alert">
              {errorMsg.get()}
            </Callout>
          </div>
        ) : null}

        <KpiStrip flush label="RL run metrics">
          <Stat label="Mean return" value={meanReturn.get() !== null ? num(meanReturn.get()!, 2) : '—'} />
          <Stat label="Best return" value={bestReturn.get() !== null ? num(bestReturn.get()!, 2) : '—'} />
          <Stat label="Actor loss" value={latest.get() ? num(latest.get()!.actor_loss, 3) : '—'} />
          <Stat label="Critic loss" value={latest.get() ? num(latest.get()!.critic_loss, 3) : '—'} />
          <Stat label="Entropy" value={latest.get() ? num(latest.get()!.entropy, 3) : '—'} />
        </KpiStrip>

        {iterations.get().length >= 2 ? (
          <div class="sparks">
            <div class="spark-card">
              <div class="spark-head">
                <span class="spark-title">Mean return</span>
                <span class="num spark-val">{meanReturn.get() !== null ? num(meanReturn.get()!, 2) : '—'}</span>
              </div>
              <Sparkline values={returnsSeries.get()} width={260} height={44} color="var(--chart-1)" />
            </div>
            <div class="spark-card">
              <div class="spark-head">
                <span class="spark-title">Total RL loss</span>
                <span class="num spark-val">{latest.get() ? num(latest.get()!.actor_loss + latest.get()!.critic_loss, 3) : '—'}</span>
              </div>
              <Sparkline values={lossSeries.get()} width={260} height={44} color="var(--chart-2)" />
            </div>
          </div>
        ) : null}

        {scores.get().length > 0 ? (
          <div class="env-scores">
            <h3 class="scores-title">Per-environment evaluation return</h3>
            <table class="table" aria-label="Per-environment RL evaluation scores">
              <thead>
                <tr>
                  <th>Environment</th>
                  <th class="r">Episodes</th>
                  <th class="r">Mean return</th>
                </tr>
              </thead>
              <tbody>
                <For each={scores.get()} key={(s) => s.env_id}>
                  {(s) => (
                    <tr>
                      <td>{s().env_name}</td>
                      <td class="r num">{num(s().episodes)}</td>
                      <td class="r num">{num(s().mean_return, 2)}</td>
                    </tr>
                  )}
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
  .mon-body { display: grid; }
  .mon-meta { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .transfer-row { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .transfer-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .phase-steps { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-4); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .phase-step { display: inline-flex; align-items: center; gap: 6px; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .phase-step .dot { width: 8px; height: 8px; border-radius: var(--radius-full); background: var(--line-default); flex-shrink: 0; }
  .phase-step.done { color: var(--success-text); }
  .phase-step.done .dot { background: var(--success-solid); }
  .phase-step.active { color: var(--accent-text); font-weight: var(--weight-semibold); }
  .phase-step.active .dot { background: var(--accent-solid); }
  .prog-row { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .prog-head { display: flex; justify-content: space-between; gap: var(--space-3); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .err-pad { padding: 0 var(--space-4) var(--space-4); }
  .sparks { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); padding: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .spark-card { display: grid; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .spark-head { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); }
  .spark-title { color: var(--text-secondary); }
  .spark-val { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .env-scores { border-top: 1px solid var(--line-subtle); }
  .scores-title { padding: var(--space-3) var(--space-4) var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); color: var(--text-secondary); }
  @media (max-width: 767px) { .sparks { grid-template-columns: minmax(0, 1fr); } }
`;
