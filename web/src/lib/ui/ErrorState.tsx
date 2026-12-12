/** Error / deleted-resource state with contextual retry, settings link, and expandable technical details. */
import Crosshair from '$icons/crosshair';
import RotateCw from '$icons/rotate-cw';
import Settings from '$icons/settings';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, onMount, signal } from 'fw';
import { NOT_FOLO, SIGN_IN, TOKEN_WALL } from '$lib/api/handshake';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { sentence } from '$lib/format';
import { isOom, oomDetail } from '$lib/oom';
import { href } from '$lib/router';
import Button from './Button';
import CodeText from './CodeText';
import CommandLine from './CommandLine';
import { isConnectRefused, isOffline } from './offline';
import { forAgents, userHint } from './toast';

const GONE: Record<string, { noun: string; list?: { label: string; path: string } }> = {
  run_not_found: { noun: 'run', list: { label: 'All runs', path: '/runs' } },
  model_not_found: { noun: 'model', list: { label: 'All models', path: '/models' } },
  dataset_not_found: { noun: 'dataset', list: { label: 'All datasets', path: '/datasets' } },
  label_job_not_found: { noun: 'labeling job', list: { label: 'All labeling jobs', path: '/datasets/label' } },
  bench_not_found: { noun: 'benchmark', list: { label: 'All benchmarks', path: '/benchmarks' } },
  bench_entry_not_found: { noun: 'entry', list: { label: 'All benchmarks', path: '/benchmarks' } },
  bench_loop_not_found: { noun: 'loop', list: { label: 'All benchmarks', path: '/benchmarks' } },
  image_not_found: { noun: 'image' }, bench_image_not_found: { noun: 'image' }, label_image_not_found: { noun: 'image' },
  world_dataset_not_found: { noun: 'world dataset', list: { label: 'World Models', path: '/world?tab=datasets' } },
  world_episode_not_found: { noun: 'episode' },
  world_run_not_found: { noun: 'world run', list: { label: 'World Models', path: '/world?tab=runs' } },
  world_model_not_found: { noun: 'world model', list: { label: 'World Models', path: '/world?tab=models' } },
  world_session_not_found: { noun: 'world session' },
  world_env_not_found: { noun: 'environment' },
};

/** Deleted-resource descriptor when `error` is a 404 for a known entity, else null. */
export const goneOf = (error: unknown): (typeof GONE)[string] | null =>
  error instanceof ApiError && error.status === 404 ? (GONE[error.code] ?? null) : null;

const LISTS: Record<string, [all: string, one: string]> = {
  runs: ['runs', 'this run'], models: ['models', 'this model'], datasets: ['datasets', 'this dataset'],
  jobs: ['labeling jobs', 'this labeling job'], benchmarks: ['benchmarks', 'this benchmark'],
  entries: ['entries', 'this entry'], loops: ['loops', 'this loop'], images: ['images', 'this image'],
  connections: ['cloud connections', 'this cloud connection'], instances: ['cloud instances', 'this cloud instance'],
  providers: ['cloud providers', 'this cloud provider'], offers: ['GPU offers', 'this GPU offer'], agents: ['labeling agents', 'this labeling agent'],
};
const PARTS: Record<string, string> = {
  metrics: "the run's metrics", samples: 'the validation samples', logs: 'the log', eval: 'the evaluation',
  issues: 'the dataset check', system: 'the system information', throughput: 'the throughput table',
  cli: 'the command', catalog: 'the conditions', result: 'the result', estimate: 'the estimate',
};

/** Human label for a failed `GET /api/...` request, or null for non-read requests. */
export function readOf(request: string | undefined): string | null {
  const m = /^GET \/api\/(.+)$/.exec(request ?? '');
  if (!m) return null;
  const parts = m[1]!.split('/'), last = parts[parts.length - 1]!, before = parts[parts.length - 2];
  return LISTS[last]?.[0] ?? (before ? LISTS[before]?.[1] : undefined) ?? PARTS[last] ?? `the ${last.replace(/[-_]/g, ' ')}`;
}

export interface ErrorStateProps { error: unknown; retry?: () => void; title?: string; compact?: boolean; featured?: boolean; actions?: JSX.Element; hint?: string; }

export default function ErrorState(props: ErrorStateProps) {
  const offline = computed(() => isOffline(props.error)), connectRefused = computed(() => isConnectRefused(props.error)), gone = computed(() => goneOf(props.error));
  const heading = computed(() => {
    const g = gone.get();
    if (offline.get()) return "Can't reach the FOLO server";
    if (g) return `${sentence(g.noun).replace(/\.$/, '')} not found`;
    if (props.title) return props.title;
    if (connectRefused.get()) return 'Not connected to the FOLO server';
    const what = props.error instanceof ApiError ? readOf(props.error.request) : null;
    if (what) return `Could not load ${what}`;
    return props.error instanceof ApiError && props.error.status >= 500 ? 'The server ran into a problem' : 'Something went wrong';
  });
  const oom = computed(() => !offline.get() && isOom(props.error));
  const raw = computed(() => (props.error instanceof Error ? props.error.message : String(props.error)));
  const message = computed(() =>
    offline.get() ? `Nothing answered at ${hub.serverUrl}.`
    : gone.get() ? `This ${gone.get()!.noun} was deleted or the link is wrong.`
    : oom.get() ? 'The GPU ran out of memory.'
    : props.error instanceof ApiError ? sentence(raw.get()) : raw.get(),
  );
  const serverHint = computed(() => (props.error instanceof ApiError && props.error.hint ? sentence(props.error.hint) : undefined));
  const hint = computed(() => {
    if (offline.get()) return props.featured ? 'Check the server address or start a local server in your terminal.' : 'Start `folo serve`, or check the server URL.';
    if (gone.get()) return undefined;
    if (props.hint) return props.hint;
    if (connectRefused.get()) {
      if (raw.get() === NOT_FOLO) return 'Check the server address in Connection settings and test it again.';
      if (raw.get() === SIGN_IN) return 'Sign in with your server provider, then retry. You can also switch servers in Connection settings.';
      if (raw.get() === TOKEN_WALL) return 'Choose a FOLO server that allows access from Studio.';
      return 'Ask the server owner for access or choose another server in Connection settings.';
    }
    const h = props.error instanceof ApiError ? userHint(props.error) : null;
    return h ? sentence(h) : undefined;
  });
  const code = computed(() => (props.error instanceof ApiError && !connectRefused.get() ? `${props.error.code}${props.error.status ? ` · HTTP ${props.error.status}` : ''}` : undefined));
  const request = computed(() => (props.error instanceof ApiError ? props.error.request : undefined));
  const detail = computed(() => (oom.get() ? oomDetail(raw.get()) : null));
  const hiddenHint = computed(() => { const s = serverHint.get(); return !offline.get() && !gone.get() && s && (props.hint || forAgents(s)) ? s.replaceAll('`', '') : null; });
  const settingsLink = () => (
    <Button size={props.featured ? 'lg' : 'sm'} variant={props.featured ? (connectRefused.get() ? 'primary' : 'secondary') : 'ghost'} icon={Settings} href={href('/settings?section=connection')}>Connection settings</Button>
  );
  const retry = computed(() => (gone.get() ? undefined : props.retry));

  let root!: HTMLElement;
  const headerHasList = signal(false);
  onMount(() => {
    const path = gone.peek()?.list?.path;
    headerHasList.set(!!path && !!root.closest('.page')?.querySelector(`:scope > header a[href="${href(path)}"]`));
  });
  const list = computed(() => (headerHasList.get() ? undefined : gone.get()?.list));

  return (
    <div class="err" class:compact={props.compact ?? false} class:featured={props.featured} class:gone={!!gone.get()} role={gone.get() ? 'status' : 'alert'} ref={(e) => (root = e)}>
      <div class="icon">{gone.get() ? <Crosshair size={16} strokeWidth={1.75} /> : <TriangleAlert size={16} strokeWidth={1.75} />}</div>
      <div class="text">
        {props.featured ? <h2 class="title">{heading.get()}</h2> : <p class="title">{heading.get()}</p>}
        <p class="msg"><CodeText text={message.get()} /></p>
        {hint.get() ? <p class="hint"><CodeText text={hint.get()!} /></p> : null}
        {props.featured && offline.get() ? <CommandLine command="folo serve" label="Start a local FOLO server" /> : null}
        {code.get() || request.get() || detail.get() || hiddenHint.get() ? (
          <details class="code">
            <summary>Technical details</summary>
            {detail.get() ? <span class="line">{detail.get()}</span> : null}
            {hiddenHint.get() ? <span class="line">{`Server hint: ${hiddenHint.get()}`}</span> : null}
            {code.get() ? <span class="line">{code.get()}</span> : null}
            {request.get() ? <span class="line">{request.get()}</span> : null}
          </details>
        ) : null}
        {retry.get() || offline.get() || connectRefused.get() || props.actions || list.get() ? (
          <div class="acts cta-stack">
            {props.actions}
            {list.get() ? <Button size="sm" href={href(list.get()!.path)}>{list.get()!.label}</Button> : null}
            {connectRefused.get() ? settingsLink() : null}
            {retry.get() ? <Button size={props.featured ? 'lg' : 'sm'} variant={props.featured && !connectRefused.get() ? 'primary' : 'secondary'} icon={RotateCw} onclick={retry.get()}>Retry</Button> : null}
            {offline.get() ? settingsLink() : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

css`
  .err { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-4); }
  .compact { padding: var(--space-3) 0; }
  :global(.page) > .err { padding: var(--space-1) 0; }
  :global(.pad-md > .body) > .err.compact, :global(.pad-sm > .body) > .err.compact { padding: var(--space-1) 0 0; }
  .icon { color: var(--danger-text); padding-top: 2px; }
  .featured { padding: 0; }
  .featured .icon { display: none; }
  .featured .text { grid-template-columns: minmax(0, 1fr); gap: var(--space-2); overflow-wrap: anywhere; }
  .featured .title { font-size: var(--type-xl-size); line-height: var(--type-xl-line); letter-spacing: var(--type-xl-tracking); font-weight: var(--weight-semibold); }
  .featured .hint { color: var(--text-secondary); }
  .gone .icon { color: var(--text-tertiary); }
  .text { flex: 1; min-width: 0; display: grid; gap: 2px; }
  .title { font-weight: var(--weight-medium); color: var(--text-primary); }
  .msg { color: var(--text-secondary); }
  .hint { color: var(--text-tertiary); }
  .code { margin-top: 2px; font-family: var(--font-mono); color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .code .line { display: block; overflow-wrap: anywhere; }
  .code summary { display: flex; align-items: center; gap: var(--space-1); cursor: pointer; font-family: var(--font-sans); width: max-content; list-style: none; }
  .code summary::-webkit-details-marker { display: none; }
  .code summary::before { content: ''; width: 5px; height: 5px; margin: 0 2px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform var(--dur-fast) var(--ease-standard); }
  .code[open] summary::before { transform: rotate(45deg); }
  @media (pointer: coarse) { .code summary { min-height: 44px; } }
  .acts { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); margin-top: var(--space-2); }
`;
