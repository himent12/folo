/** Settings › Cloud: cloud connections, live/recent instances, unconfirmed termination alerts, and Connect/Disconnect/Terminate flows. */
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import CloudIcon from '$icons/cloud';
import Plus from '$icons/plus';
import Power from '$icons/power';
import RefreshCw from '$icons/refresh-cw';
import TriangleAlert from '$icons/triangle-alert';
import Unplug from '$icons/unplug';
import { computed, css, effect, For, onCleanup, ReactiveSet, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { pollTogether } from '$lib/api/share';
import type { CloudConnection, CloudInstance } from '$lib/api/types';
import { INSTANCE_LABEL, isAlive, offerParts, providerName } from '$lib/cloud';
import { ago, timeOfDay, usd } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import { watched } from '$lib/shell/runList';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Ident from '$lib/ui/Ident';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import { toast } from '$lib/ui/toast';
import Callout from '../run/Callout';
import ConnectDialog from './ConnectDialog';
import { isHubConnecting, watchHubReset } from './hubReset';

const TWO = [0, 1];

export default function Cloud() {
  const providers = new Resource((s) => hub.api.cloudProviders(s));
  const connections = new Resource((s) => hub.api.cloudConnections(s));
  const instances = new Resource((s) => hub.api.cloudInstances(s));
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });

  const anyAlive = computed(() => !!instances.data?.some((i) => isAlive(i.status)));
  effect(() => {
    if (!anyAlive.get()) return;
    return pollTogether(5000, () => {
      if (document.visibilityState !== 'visible' || isHubConnecting()) return;
      if (untrack(() => instances.loading || instances.refreshing)) return;
      void instances.refresh();
    });
  });

  const runName = (id: string | null) => (id ? runs.data?.find((r) => r.id === id)?.name : undefined);
  const provName = (id: string) => providerName(id, providers.data);
  const provisioning = computed(() => !!connections.data?.some((c) => providers.data?.find((p) => p.id === c.provider)?.provisions));
  const showInstances = computed(() => !!instances.data?.length || provisioning.get() || (!!instances.error && !!connections.data?.length));
  const unconfirmed = computed(() => instances.data?.filter((i) => i.status === 'terminating' && i.error) ?? []);

  let alive = true;
  let serverGen = 0;
  let endFocusFrame: number | null = null;
  const cancelEndFocus = () => {
    if (endFocusFrame !== null) { cancelAnimationFrame(endFocusFrame); endFocusFrame = null; }
  };
  onCleanup(() => { alive = false; serverGen++; cancelEndFocus(); });
  const reconnecting = computed(() => hub.mode === 'connecting');
  const stale = (gen: number, epoch: number) => !alive || gen !== serverGen || isHubConnecting() || hub.epoch !== epoch;

  /** Shared state & session-isolated runner for confirmation dialogs (Disconnect & Terminate). */
  function confirmAction<T>(onClose?: () => void) {
    const item = signal<T | null>(null);
    const open = signal(false);
    const busy = signal(false);
    const status = new DialogStatus();
    let seq = 0;
    const clear = () => { onClose?.(); seq++; busy.set(false); status.clear(); };
    effect(() => { if (!open.get()) clear(); });
    return {
      item,
      open,
      busy,
      status,
      reset: () => { clear(); open.set(false); },
      ask: (x: T) => {
        if (isHubConnecting()) return false;
        clear();
        item.set(x);
        open.set(true);
        return true;
      },
      run: async <R,>(
        work: (x: T) => Promise<R>,
        onSuccess: (x: T, res: R) => [tone: 'success' | 'info', title: string, detail?: string],
        errTitle: (x: T) => string,
        closeMatch?: (x: T, cur: T | null) => boolean,
      ) => {
        const x = item.peek();
        if (!x || busy.peek() || isHubConnecting()) return;
        const mySeq = ++seq;
        const [gen, epoch] = [serverGen, hub.epoch];
        busy.set(true);
        try {
          const res = await work(x);
          if (stale(gen, epoch)) return;
          if (mySeq === seq || closeMatch?.(x, item.peek())) open.set(false);
          const [tone, title, detail] = onSuccess(x, res);
          toast[tone](title, detail);
        } catch (e) {
          if (stale(gen, epoch)) return;
          // page-level: dismissed dialog error falls back to a toast after the dialog is no longer active.
          if (mySeq === seq && open.peek()) status.error(e, errTitle(x));
          else toast.error(e, errTitle(x));
        } finally {
          if (alive && mySeq === seq) busy.set(false);
        }
      },
    };
  }

  const connecting = signal(false);
  const checking = new ReactiveSet<string>();
  const leave = confirmAction<CloudConnection>();
  const end = confirmAction<CloudInstance>(cancelEndFocus);

  watchHubReset(() => {
    serverGen++;
    checking.clear();
    connecting.set(false);
    leave.reset();
    end.reset();
  });

  function connected(c: CloudConnection) {
    const cur = connections.data ?? [];
    if (!cur.some((x) => x.id === c.id)) connections.set([...cur, c]);
    void instances.refresh();
  }

  async function check(c: CloudConnection) {
    if (checking.has(c.id) || isHubConnecting()) return;
    const [gen, epoch] = [serverGen, hub.epoch];
    checking.add(c.id);
    try {
      const next = await hub.api.checkCloudConnection(c.id);
      if (stale(gen, epoch)) return;
      connections.set((connections.data ?? []).map((x) => (x.id === next.id ? next : x)));
    } catch (e) {
      // page-level: Check is a row action, no dialog is open.
      if (!stale(gen, epoch)) toast.error(e, `Could not check ${c.name}`);
    } finally {
      if (alive && gen === serverGen && hub.epoch === epoch) checking.delete(c.id);
    }
  }

  const secrets = computed(() => {
    const l = leave.item.get();
    const p = l ? providers.data?.find((x) => x.id === l.provider) : undefined;
    const names = p?.fields.filter((f) => f.secret).map((f) => (/^[A-Z]{2}/.test(f.label) ? f.label : f.label.toLowerCase())) ?? [];
    return names.length ? `the ${names.join(' and the ')}` : 'its credentials';
  });

  const disconnect = () =>
    leave.run(
      (c) => hub.api.disconnectCloud(c.id),
      (c) => {
        connections.set((connections.data ?? []).filter((x) => x.id !== c.id));
        return ['success', `Disconnected ${c.name}`];
      },
      (c) => `Could not disconnect ${c.name}`,
      (c, cur) => cur?.id === c.id,
    );

  const activeRunName = (id: string | null) => {
    const r = id ? runs.data?.find((x) => x.id === id) : undefined;
    return r && (r.status === 'running' || r.status === 'queued' || r.status === 'stopping') ? r.name : undefined;
  };
  const endText = computed(() => {
    const i = end.item.get();
    if (!i) return '';
    const run = activeRunName(i.run_id);
    const prov = provName(i.provider);
    const own =
      i.status === 'terminating'
        ? `FOLO asks ${prov} again to terminate the ${i.offer.gpu}. Billing may continue until ${prov} confirms it is stopped.`
        : `FOLO asks ${prov} to terminate the ${i.offer.gpu}. Billing continues until ${prov} confirms it is stopped.`;
    return run ? `${own} Its run ${run} fails; the checkpoints already copied to this machine stay.` : own;
  });

  function askTerminate(i: CloudInstance) {
    if (!end.ask(i)) return;
    endFocusFrame = requestAnimationFrame(() => {
      endFocusFrame = null;
      if (alive && end.open.peek()) document.querySelector<HTMLElement>('dialog[open] [data-safe]')?.focus();
    });
  }

  const terminate = () =>
    end.run(
      (i) => hub.api.terminateCloudInstance(i.id),
      (i, next) => {
        const run = activeRunName(i.run_id);
        instances.set((instances.data ?? []).map((x) => (x.id === next.id ? next : x)));
        void runs.refresh();
        return ['info', next.status === 'terminated' ? `Terminated the ${i.offer.gpu}` : `Terminating the ${i.offer.gpu}`, run ? `${run} fails; its copied checkpoints stay.` : undefined];
      },
      () => 'Could not terminate the instance',
    );

  const status = (i: () => CloudInstance) => (
    <span class="st" data-status={i().status}><span class="dot" aria-hidden="true"></span>{INSTANCE_LABEL[i().status]}</span>
  );
  const gpu = (i: () => CloudInstance) => (
    <span class="gpu"><Meta><For each={offerParts(i().offer, prefs.units)} key={(p) => p}>{(p) => <span>{p()}</span>}</For></Meta></span>
  );
  const cost = (i: CloudInstance) => (i.cost_usd === null ? 'not billed' : usd(i.cost_usd));
  const stopsBy = (i: CloudInstance) => isAlive(i.status) && i.status !== 'terminating' && !!i.deadline;
  const terminateBtn = (i: () => CloudInstance) => (
    <Button size="sm" variant="danger" icon={Power} disabled={reconnecting.get()} onclick={() => askTerminate(i())}>Terminate</Button>
  );
  const stateErr = (error: unknown, title: string, retry: () => void) => (
    <div class="state"><ErrorState error={error} title={title} retry={retry} compact /></div>
  );

  return (
    <>
      <Panel
        title="Cloud"
        id="cloud"
        divided
        pad="none"
        actions={() => (
          <>
            {connections.data?.length ? (
              <Button size="sm" icon={Plus} disabled={!providers.data || reconnecting.get()} onclick={() => connecting.set(true)}>Connect</Button>
            ) : null}
          </>
        )}
      >
        {providers.error && !providers.data && connections.error && !connections.data ? (
          stateErr(connections.error, 'Could not load cloud settings', () => {
            if (isHubConnecting()) return void hub.connect();
            void providers.refresh();
            void connections.refresh();
            if (instances.error && !instances.data) void instances.refresh();
          })
        ) : (
          <>
            {providers.error && !providers.data ? stateErr(providers.error, 'Could not load the cloud providers', () => providers.refresh()) : null}
            {connections.error && !connections.data ? (
              stateErr(connections.error, 'Could not load the connections', () => connections.refresh())
            ) : !connections.data ? (
              <ul class="cx" aria-hidden="true">
                <For each={TWO} key={(i) => i}>
                  {() => (
                    <li class="cx-row">
                      <span class="cx-main"><Skeleton w="96px" h="14px" /><Skeleton w="220px" h="12px" /></span>
                      <span class="cx-end"><Skeleton w="72px" h="12px" /><Skeleton w="128px" h="24px" r="var(--radius-md)" /></span>
                    </li>
                  )}
                </For>
              </ul>
            ) : !connections.data.length ? (
              <EmptyState
                icon={CloudIcon}
                title="No cloud connected"
                description="Connect RunPod to train on a rented GPU, or another FOLO server of yours."
                actions={() => <Button icon={Plus} disabled={!providers.data || reconnecting.get()} onclick={() => connecting.set(true)}>Connect</Button>}
              />
            ) : (
              <ul class="cx" aria-label="Cloud connections">
                <For each={connections.data ?? []} key={(c) => c.id}>
                  {(c) => {
                    const bad = () => c().status === 'error';
                    return (
                      <li class="cx-row">
                        <div class="cx-main">
                          <p class="cx-name">{c().name}</p>
                          <p class="cx-meta num">
                            <Meta>
                              {c().name !== provName(c().provider) ? <span>{provName(c().provider)}</span> : null}
                              {c().account ? <span>{c().account}</span> : null}
                              {c().balance_usd !== null ? <span>Balance {usd(c().balance_usd!)}</span> : null}
                              {c().checked ? <span>checked {ago(c().checked!)}</span> : null}
                            </Meta>
                          </p>
                          {bad() ? (
                            <p class="cx-error"><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>{c().error ?? 'The last check failed.'}</span></p>
                          ) : c().note ? (
                            <p class="cx-note"><TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>{c().note}</span></p>
                          ) : null}
                        </div>
                        <div class="cx-end">
                          <span class="cx-state" data-state={c().status}>
                            {bad() ? <><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />Check failed</> : <><CircleCheck size={14} strokeWidth={1.75} aria-hidden="true" />Connected</>}
                          </span>
                          <span class="cx-acts">
                            <Button size="sm" icon={RefreshCw} loading={checking.has(c().id)} disabled={reconnecting.get()} onclick={() => check(c())}>
                              {bad() ? 'Check again' : 'Check'}
                            </Button>
                            <Button size="sm" variant="danger" icon={Unplug} disabled={reconnecting.get()} onclick={() => leave.ask(c())}>Disconnect</Button>
                          </span>
                        </div>
                      </li>
                    );
                  }}
                </For>
              </ul>
            )}
          </>
        )}
      </Panel>

      {showInstances.get() ? (
        <Panel title="Instances" id="cloud-instances" meta="last 7 days" divided pad="none">
          {unconfirmed.get().length ? (
            <div class="warn">
              <For each={unconfirmed.get()} key={(i) => i.id}>
                {(i) => (
                  <Callout tone="warning" icon={TriangleAlert} title="Termination not confirmed" role="alert">
                    FOLO could not confirm that <Ident value={i().name} /> is terminated: {i().error}. It keeps trying. Check the provider’s console
                    {i().provider_ref ? <> for <Ident value={i().provider_ref!} /></> : null}; the instance may still be billed.
                  </Callout>
                )}
              </For>
            </div>
          ) : null}
          {instances.error && !instances.data ? (
            stateErr(instances.error, 'Could not load the instances', () => instances.refresh())
          ) : instances.data && !instances.data.length ? (
            <p class="none">No instances. FOLO starts one per cloud run and terminates it when the run ends.</p>
          ) : (
            <>
              <table class="table tall inst" aria-label="Cloud instances" aria-busy={!instances.data && !instances.error}>
                <thead>
                  <tr>
                    <th scope="col">Instance</th>
                    <th scope="col">Run</th>
                    <th scope="col">Status</th>
                    <th scope="col" class="r" style:width="80px">Cost so far</th>
                    <th scope="col" class="act"><span class="sr-only">Actions</span></th>
                  </tr>
                </thead>
                <tbody>
                  {!instances.data ? (
                    <For each={TWO} key={(i) => i}>
                      {() => (
                        <tr aria-hidden="true">
                          <td><Skeleton w="200px" h="12px" /><Skeleton w="140px" h="10px" /></td>
                          <td><Skeleton w="88px" h="12px" /></td>
                          <td><Skeleton w="72px" h="12px" /></td>
                          <td class="r"><Skeleton w="40px" h="12px" /></td>
                          <td></td>
                        </tr>
                      )}
                    </For>
                  ) : (
                    <For each={instances.data ?? []} key={(i) => i.id}>
                      {(i) => {
                        const live = () => isAlive(i().status);
                        return (
                          <tr class:ended={!live()}>
                            <td>
                              {gpu(i)}
                              <span class="sub num"><Meta><span><Ident value={i().name} /></span><span>started {ago(i().created)}</span></Meta></span>
                            </td>
                            <td class="run">{i().run_id ? <a href={href(`/runs/${i().run_id}`)}>{runName(i().run_id) ?? i().run_id}</a> : <NoValue label="no run" />}</td>
                            <td>
                              {status(i)}
                              {stopsBy(i()) ? <span class="sub num">stops by {timeOfDay(i().deadline!)}</span> : null}
                            </td>
                            <td class="r num">{cost(i())}</td>
                            <td class="act">{live() ? terminateBtn(i) : null}</td>
                          </tr>
                        );
                      }}
                    </For>
                  )}
                </tbody>
              </table>
              {instances.data ? (
                <ul class="m-rows" aria-label="Cloud instances">
                  <For each={instances.data ?? []} key={(i) => i.id}>
                    {(i) => {
                      const live = () => isAlive(i().status);
                      return (
                        <li class="m-row" class:ended={!live()}>
                          <div class="m-main">
                            {gpu(i)}
                            <span class="sub num">
                              <Meta>
                                {status(i)}
                                <span>{cost(i())}</span>
                                {stopsBy(i()) ? <span>stops by {timeOfDay(i().deadline!)}</span> : null}
                                {i().run_id ? <span><a href={href(`/runs/${i().run_id}`)}>{runName(i().run_id) ?? i().run_id}</a></span> : null}
                              </Meta>
                            </span>
                          </div>
                          {live() ? terminateBtn(i) : null}
                        </li>
                      );
                    }}
                  </For>
                </ul>
              ) : null}
            </>
          )}
        </Panel>
      ) : null}

      {providers.data ? <ConnectDialog bind:open={connecting} providers={providers.data ?? []} onconnected={connected} /> : null}

      <Dialog
        bind:open={leave.open}
        title={`Disconnect ${leave.item.get()?.name ?? ''}?`}
        description={`FOLO forgets ${secrets.get()}. Runs and models stay.`}
        size="sm"
        status={leave.status}
        footer={() => (
          <>
            <Button onclick={() => leave.open.set(false)}>Cancel</Button>
            <Button variant="destructive" icon={Unplug} loading={leave.busy.get()} disabled={reconnecting.get()} onclick={disconnect}>Disconnect</Button>
          </>
        )}
      />

      <Dialog
        bind:open={end.open}
        title={end.item.get()?.status === 'terminating' ? 'Retry termination?' : 'Terminate this instance?'}
        description={endText.get()}
        size="sm"
        status={end.status}
        footer={() => (
          <>
            <Button data-safe onclick={() => end.open.set(false)}>{end.item.get()?.status === 'terminating' ? 'Cancel' : 'Keep it running'}</Button>
            <Button variant="destructive" icon={Power} loading={end.busy.get()} disabled={reconnecting.get()} onclick={terminate}>Terminate</Button>
          </>
        )}
      />
    </>
  );
}

css`
  .state { padding: 0 var(--space-4); }
  .cx { display: grid; }
  .cx-row { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-4); padding: var(--space-3) var(--space-4); }
  .cx-row + .cx-row { border-top: 1px solid var(--line-subtle); }
  .cx-main { display: grid; gap: 2px; min-width: 0; }
  .cx-name { font-weight: var(--weight-medium); }
  .cx-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .cx-error, .cx-note { display: flex; align-items: flex-start; gap: var(--space-1-5); max-inline-size: var(--measure); margin-top: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); text-wrap: pretty; }
  .cx-error { color: var(--danger-text); }
  .cx-note { color: var(--text-secondary); overflow-wrap: anywhere; }
  .cx-note :global(svg) { color: var(--warning-text); }
  .cx-error :global(svg), .cx-note :global(svg) { flex-shrink: 0; margin-top: 1px; }
  .cx-end { flex-shrink: 0; display: flex; align-items: center; gap: var(--space-4); }
  .cx-acts { display: flex; gap: var(--space-2); }
  .cx-state { display: inline-flex; align-items: center; gap: var(--space-1-5); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; }
  .cx-state[data-state='ok'] :global(svg) { color: var(--success-text); }
  .cx-state[data-state='error'] :global(svg) { color: var(--danger-text); }
  .warn { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4) 0; }
  .none { padding: var(--space-3) var(--space-4) var(--space-4); max-inline-size: calc(var(--measure) + 2 * var(--space-4)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .inst .gpu { display: block; }
  .inst td:first-child { white-space: normal; }
  .sub { display: block; font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .inst td { vertical-align: top; padding-top: var(--space-2); padding-bottom: var(--space-2); }
  .inst td.act { vertical-align: middle; text-align: right; }
  .run a { color: var(--text-primary); }
  .ended, .ended .gpu, .ended .run a { color: var(--text-tertiary); }
  .ended .gpu { font-weight: var(--weight-regular); }
  .st { display: inline-flex; align-items: center; gap: var(--space-1-5); white-space: nowrap; }
  .st .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--text-tertiary); }
  .st[data-status='running'] .dot { background: var(--accent-line); }
  .st[data-status='terminating'] .dot { background: var(--warning-solid); }
  .st[data-status='lost'] .dot { background: var(--danger-solid); }
  .m-rows { display: none; }
  @media (max-width: 767px) {
    .cx-row { flex-direction: column; align-items: stretch; gap: var(--space-3); }
    .cx-end { flex-wrap: wrap; justify-content: space-between; row-gap: var(--space-2); }
    .inst { display: none; }
    .m-rows { display: block; }
    .m-row { display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
    .m-row + .m-row { border-top: 1px solid var(--line-subtle); }
    .m-main { flex: 1; min-width: 0; display: grid; }
    .m-row .gpu { font-weight: var(--weight-medium); }
    .m-row.ended .gpu { font-weight: var(--weight-regular); }
    .m-row a { color: inherit; text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  }
`;
