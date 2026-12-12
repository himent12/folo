// Active training run row pinned above Settings in the sidebar (expanded row or collapsed rail tile).
import Activity from '$icons/activity';
import { computed, css, effect, signal } from 'fw';
import { asOf, etaText, Now } from '$lib/api/freshness';
import { streamedRun } from '$lib/api/live';
import { ETA_PENDING, etaSettled, runProgress, workerSilent } from '$lib/api/progress';
import type { Run } from '$lib/api/types';
import { href } from '$lib/router';
import Progress from '$lib/ui/Progress';
import { tooltip } from '$lib/ui/tooltip';
import { effectiveRuns, training, watched } from './runList';

export default function SidebarLive(props: { collapsed: boolean }) {
  const listed = computed(() => effectiveRuns(watched.runs)?.find(training));
  const streamed = computed(() => streamedRun(listed.get()?.id));
  const live = computed(() => { const s = streamed.get(); return s ? (training(s) ? s : undefined) : listed.get(); });
  const progress = computed(() => { const l = live.get(); return l ? runProgress(l) : 0; });
  const since = computed(() => (streamed.get() ? null : watched.since));
  const now = new Now(() => since.get() !== null);
  const said = signal('');
  let seen: string | null | undefined;
  effect(() => {
    const id = live.get()?.id ?? null, name = live.get()?.name;
    if (!watched.runs) return void (seen = undefined);
    if (seen !== undefined && id && id !== seen) said.set(`${name} started training`);
    seen = id;
  });

  const run = () => live.get();
  const silent = () => { const r = run(); return !!r && workerSilent(r); };
  const held = () => silent() || since.get() !== null;
  const freshness = () => silent() ? 'Worker not answering' : since.get() !== null ? asOf(since.get()!, now.current) : '';
  const percent = () => `${Math.floor(progress.get() * 100 + 1e-9)}%`;
  const left = (r: Run) => (silent() ? 'Time unavailable' : etaSettled(r) ? `${held() && r.eta_s !== null ? '~' : ''}${etaText(r.eta_s, null, now.current)}` : ETA_PENDING);
  const remaining = computed(() => { const r = run(); return !held() && r && etaSettled(r) && r.eta_s !== null ? left(r) : null; });
  const facts = () => { const r = run(); return r ? `${r.name} · epoch ${r.epoch} of ${r.epochs} · ${left(r)}` : ''; };
  const name = () => {
    const r = run();
    if (!r) return '';
    const stage = held() ? 'Last known' : 'Training';
    const summary = [stage, remaining.get(), r.name, percent()].filter(Boolean).join(' ');
    const time = held() ? freshness() : !remaining.get() ? left(r) : null;
    return [summary, `epoch ${r.epoch} of ${r.epochs}`, time].filter(Boolean).join(' · ');
  };

  return (
    <>
      <p class="sr-only" aria-live="polite">{said.get()}</p>
      {live.get() ? (
        <a href={href(`/runs/${run()?.id ?? ''}`)} class="live-run" class:rail={props.collapsed} class:held={held()} aria-label={name()} use:tooltip={{ text: held() ? `Last known · ${freshness()} · ${facts()}` : facts(), side: props.collapsed ? 'right' : 'top' }}>
          {!props.collapsed ? (
            <span class="summary">
              <Activity size={14} strokeWidth={1.75} aria-hidden="true" />
              {held() ? 'Last known' : 'Training'}{' '}
              {remaining.get() ? <span class="eta num">{remaining.get()}</span> : null}
            </span>
          ) : null}{' '}
          {props.collapsed ? <span class="pct num">{percent()}</span> : <span class="line"><span class="name truncate">{run()?.name ?? ''}</span>{' '}<span class="pct num">{percent()}</span></span>}
          <Progress label="Training progress" value={progress.get()} size={props.collapsed ? 'xs' : 'sm'} tone={held() ? 'neutral' : 'accent'} />
        </a>
      ) : null}
    </>
  );
}

css`
  .live-run { display: flex; flex-direction: column; justify-content: center; gap: var(--space-2); padding: var(--space-3); border: 1px solid var(--line-default); background: var(--bg-raised); border-radius: var(--radius-lg); transition: background-color var(--dur-fast) var(--ease-standard); }
  .live-run:hover { background: var(--bg-hover); }
  .summary { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1-5); font-size: var(--type-sm-size); color: var(--accent-text); }
  .held .summary, .eta { color: var(--text-secondary); }
  .eta { margin-left: auto; }
  .line { display: flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .name { font-size: var(--type-base-size); font-weight: var(--weight-medium); flex: 1; min-width: 0; color: var(--text-primary); }
  .pct { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .live-run.rail { align-items: center; width: var(--control-xl); height: var(--control-xl); margin: 0 auto; padding: 0; gap: var(--space-1); background: var(--bg-raised); border: 1px solid var(--line-subtle); border-radius: var(--radius-lg); }
  .live-run.rail:hover { border-color: var(--line-default); }
  .rail :global(.track) { width: var(--space-6); }
`;
