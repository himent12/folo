// Run detail page (`#/runs/<id>`): header, outcome callout, KPIs, metric charts, samples, per-class AP, logs, cloud, config.
import ArrowLeft from '$icons/arrow-left';
import Box from '$icons/box';
import ChevronsUp from '$icons/chevrons-up';
import CircleStop from '$icons/circle-stop';
import CloudUpload from '$icons/cloud-upload';
import Copy from '$icons/copy';
import GitCompare from '$icons/git-compare-arrows';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import ScanSearch from '$icons/scan-search';
import Trash from '$icons/trash-2';
import TriangleAlert from '$icons/triangle-alert';
import WifiOff from '$icons/wifi-off';
import X from '$icons/x';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { modelsResource } from '$lib/api/models';
import { settledEta, trainingSeconds } from '$lib/api/progress';
import { hasFeature, ordinal, queuePlace } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Run as RunRecord } from '$lib/api/types';
import { archFromCli, isFolo2Arch } from '$lib/arch';
import { beforeTraining, cloudGpu, phaseTitle, phaseWhat, providerName } from '$lib/cloud';
import { media } from '$lib/design/tokens';
import { fallbackNotice, runEvalSource, scoresTitle } from '$lib/evaluated';
import { ago, deviceName, eta } from '$lib/format';
import { FROM_SCRATCH_META, origin } from '$lib/lineage';
import { isOom } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { href, router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { copyText, pageCommands, type PageCommand } from '$lib/shell/pageCommands';
import { noteRunEnded, watched } from '$lib/shell/runList';
import { timeRange } from '$lib/throughput';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Ident from '$lib/ui/Ident';
import Lineage from '$lib/ui/Lineage';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import StatusBadge from '$lib/ui/StatusBadge';
import Tabs from '$lib/ui/Tabs';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';
import { datasetPresence } from './overview/newDatasets';
import Callout from './run/Callout';
import CloudPanel from './run/CloudPanel';
import { SpotRecoveryTracker } from './run/cloudRecovery';
import ConfigPanel from './run/ConfigPanel';
import DeleteRun from './run/DeleteRun';
import Logs from './run/Logs';
import Outcome, { canContinue, canResume } from './run/Outcome';
import PerClass from './run/PerClass';
import { queueItems, REMOVE_LABEL, removedToast, removeDescription, removeQueued, removeTitle, startHint, startLabel } from './run/queueActions';
import { queueState } from './run/queueState';
import { goneEvalOn } from './run/readings';
import { HEAD_LABEL } from './run/resolved';
import RunCharts, { RunChart, SHORT } from './run/RunCharts';
import { buildCheckpointCli, runExportMenuItems, runExportPageCommands } from './run/runExport';
import { ACTIVE, RunModel } from './run/runModel';
import RunSkeleton from './run/RunSkeleton';
import Samples from './run/Samples';
import { stopDescription, stoppedToast } from './run/StopRun';
import { WarningsLog } from './run/warnings';
import { exactTime } from './runs/when';

type Section = 'pr' | 'lr' | 'samples' | 'classes' | 'logs' | 'cloud' | 'config';
const NO_CLASSES: string[] = [];

const sameItems = (a: MenuItem[], b: MenuItem[]) =>
  a.length === b.length && a.every((x, i) => x.label === b[i]!.label && x.href === b[i]!.href && x.icon === b[i]!.icon && x.danger === b[i]!.danger);

function WaitingPanels(props: { queue: RunRecord[]; ahead: RunRecord | undefined; self: string; waiting: number; later: { name: string; what: string }[] }) {
  return (
    <>
      {props.queue.length ? (
        <Panel title="Queue" meta={`${props.waiting} waiting`} pad="none" id="queue">
          <ol class="queue">
            {props.ahead ? (
              <li class="q-row">
                <span class="q-n">
                  <span class="live-dot" aria-hidden="true"></span>
                  <span class="sr-only">Training</span>
                </span>
                <a class="q-name" href={href(`/runs/${props.ahead.id}`)}>{props.ahead.name}</a>
                <span class="q-meta num">{settledEta(props.ahead) !== null ? `${eta(settledEta(props.ahead)!)} left` : 'training'}</span>
              </li>
            ) : null}
            <For each={props.queue} key={(q) => q.id}>
              {(q) => {
                const self = () => q().id === props.self;
                return (
                  <li class="q-row" class:self={self()} aria-current={self() ? 'true' : undefined}>
                    <span class="q-n num" aria-label={ordinal(q().queue_position ?? 0)}>{q().queue_position}</span>
                    {self() ? (
                      <>
                        <span class="q-name">{q().name}</span>
                        <span class="q-meta">this run</span>
                      </>
                    ) : (
                      <>
                        <a class="q-name" href={href(`/runs/${q().id}`)}>{q().name}</a>
                        <span class="q-meta"></span>
                      </>
                    )}
                  </li>
                );
              }}
            </For>
          </ol>
        </Panel>
      ) : null}
      <Panel title="When training starts" pad="none" id="later">
        <ul class="later">
          <For each={props.later} key={(l) => l.name}>
            {(l) => (
              <li>
                <span class="l-name">{l().name}</span>
                <span class="l-what">{l().what}</span>
              </li>
            )}
          </For>
        </ul>
      </Panel>
    </>
  );
}

export default function Run() {
  const id = computed(() => router.route.params.id ?? '');
  let prevActiveId: string | undefined;
  const live = new LiveRun(() => id.get() || null, {
    onEnded: (r, terminal) => {
      const curId = r?.id ?? untrack(() => id.get());
      const listed = curId ? untrack(() => watched.runs?.find((x) => x.id === curId)) : undefined;
      const listedActive = !!listed && ACTIVE.includes(listed.status);
      if (r) {
        if (prevActiveId === curId || listedActive) noteRunEnded(r);
      } else if (listedActive) {
        noteRunEnded({ ...listed, status: terminal.status, error: terminal.error, queue_position: null });
      }
    },
  });
  effect(() => {
    const curId = live.runId;
    const curStatus = live.status;
    prevActiveId = curId && curStatus && ACTIVE.includes(curStatus) ? curId : undefined;
  });

  const datasets = new Resource((s) => hub.api.datasets(s), { poll: 5000 });
  const others = new Resource((s) => hub.api.runs(s), { poll: 5000, startFrom: () => watched.source });
  const system = new Resource((s) => hub.api.system(s));
  const models = modelsResource();
  const cli = new Resource(async (s) => {
    const rid = id.get();
    if (!rid || !hasFeature(system.data, 'run_cli')) return null;
    const cmd = await hub.api.runCli(rid, s);
    return { id: rid, cli: cmd.cli, arch: archFromCli(cmd) };
  });
  const runCli = computed(() => (cli.data?.id === id.get() ? cli.data.cli : null));
  const cliArch = computed(() => (cli.data?.id === id.get() ? cli.data.arch : null));

  const run = computed(() => {
    const r = live.run;
    const a = cliArch.get();
    return r && a && isFolo2Arch(a) && a !== r.config.arch ? { ...r, config: { ...r.config, arch: a } } : r;
  });
  const config = computed(() => run.get()?.config);
  const resolved = computed(() => run.get()?.resolved);
  const cloud = computed(() => run.get()?.cloud);
  const status = computed(() => run.get()?.status);
  const dataset = computed(() => {
    const c = config.get();
    return c ? datasets.data?.find((d) => d.id === c.dataset_id) : undefined;
  });
  const recorded = computed(() => run.get()?.dataset);
  const datasetGone = computed(() => !!datasets.data && !dataset.get());
  const datasetName = computed(() => dataset.get()?.name ?? recorded.get()?.name);
  const presence = datasetPresence(datasets, () => [config.get()?.dataset_id]);
  const runModel = computed(() => {
    const mid = run.get()?.model_id;
    return mid ? models.data?.find((m) => m.id === mid) : undefined;
  });
  const classes = computed(() => dataset.get()?.classes ?? (recorded.get()?.classes.length ? recorded.get()!.classes : runModel.get()?.classes) ?? NO_CLASSES);
  const evalOn = computed(() => (!datasetGone.get() ? runEvalSource(dataset.get()) : (void live.version, goneEvalOn(datasetName.get() ?? null, live.logs))));
  const splitNotice = computed(() => (evalOn.get() ? fallbackNotice(evalOn.get()!) : null));

  const crumbName = computed(() => run.get()?.name ?? id.get());
  effect(() => setCrumbs({ label: 'Runs', path: '/runs' }, { label: crumbName.get() }));

  const stepCount = computed(() => (void live.version, live.steps.length));
  const epochsDone = computed(() => (void live.version, live.epochs.length));
  const queuedOnly = computed(() => status.get() === 'queued' && stepCount.get() === 0);
  const historyError = computed(() => (run.get() ? live.error : undefined));
  const retryHistory = () => live.retry();

  const model = new RunModel({
    get run() { return live.run; },
    steps: live.stepsLog,
    epochs: live.epochsLog,
    get version() { return live.version; },
    get server() { return live.server; },
    get shortAnswers() { return live.shortAnswers; },
  });

  const isCloud = computed(() => !!cloud.get());
  const cloudProviders = new Resource((s) => (isCloud.get() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
  const provider = computed(() => (cloud.get() ? providerName(cloud.get()!.provider, cloudProviders.data ?? undefined) : ''));
  const provisions = computed(() => cloudProviders.data?.find((p) => p.id === cloud.get()?.provider)?.provisions ?? cloud.get()?.provider !== 'remote');
  const handover = computed(() => (cloud.get() && status.get() === 'queued' ? cloud.get()! : null));
  const removing = computed(() => status.get() === 'queued' && !cloud.get());
  const { ahead, place, queue, waitingCount, before, wait, frontTime, starting, canStart, move } = queueState({ run: () => run.get(), live, others, system });

  const waitingLayout = queuedOnly;
  const active = computed(() => (status.get() ? ACTIVE.includes(status.get()!) : false));
  const neverTrained = computed(
    () => !active.get() && !live.loading && historyError.get() === undefined && stepCount.get() === 0 && epochsDone.get() === 0 && (run.get()?.step ?? 0) === 0,
  );
  const elapsed = computed(() => (run.get() ? trainingSeconds(run.get()!) : null));

  const warningsLog = new WarningsLog();
  const warnings = computed(() => (void live.version, warningsLog.sync(live.logsLog)));
  const spotTracker = new SpotRecoveryTracker();
  const spotRecovery = computed(() => (void live.version, spotTracker.sync(live.logsLog, cloud.get(), run.get())));

  const picked = signal<Section | null>(null);
  const stacked = new MediaQuery(media.upToLaptop, false);
  const phone = new MediaQuery(media.phone, false);
  const phoneCharts = computed(() => phone.current && !neverTrained.get() && historyError.get() === undefined);
  const section = computed<Section>(() => {
    const p = picked.get();
    if (p && ((p !== 'pr' && p !== 'lr') || phoneCharts.get())) return p;
    return queuedOnly.get() ? 'config' : neverTrained.get() ? 'logs' : 'samples';
  });
  const lineage = computed(() => (config.get() ? origin(config.get()!.weights, models.data ?? []) : null));
  const headerModel = computed(() => (status.get() === 'completed' ? (run.get()?.model_id ?? null) : null));
  const checkpointCli = computed(() => (run.get() ? buildCheckpointCli(run.get()!, runModel.get(), dataset.get(), evalOn.get()) : null));
  const hasPerClass = computed(() => (void live.version, (live.epochs.at(-1)?.val.per_class.length ?? 0) > 0));
  const exportItems = computed<MenuItem[]>(
    () => (run.get() && epochsDone.get() > 0 ? runExportMenuItems(() => run.peek(), () => live.epochs, () => classes.get(), () => datasetName.get(), hasPerClass.get()) : []),
    { equals: sameItems },
  );

  const stopOpen = signal(false);
  const deleteOpen = signal(false);
  const busy = signal(false);
  const resuming = signal(false);
  let mounted = true;
  let stopSeq = 0;
  let resumeSeq = 0;
  onCleanup(() => (mounted = false));
  const stopStatus = new DialogStatus();
  let prevRunId = untrack(() => id.get());
  effect(() => {
    const curId = id.get();
    if (curId === prevRunId) return;
    prevRunId = curId;
    stopSeq++;
    resumeSeq++;
    untrack(() => {
      stopOpen.set(false);
      deleteOpen.set(false);
      stopStatus.clear();
      picked.set(null);
      busy.set(false);
      resuming.set(false);
    });
  });

  async function stop() {
    const cur = run.peek();
    if (!cur || busy.peek()) return;
    const seq = ++stopSeq;
    const wasRemoving = removing.peek();
    const startDone = epochsDone.peek();
    const startPath = router.location.path;
    busy.set(true);
    try {
      if (wasRemoving) {
        const r = await live.stop(() => removeQueued(cur));
        if (mounted && seq === stopSeq) stopOpen.set(false);
        removedToast(cur);
        if (!r && mounted && seq === stopSeq && router.location.path === startPath) router.go('/runs', { replace: true });
        return;
      }
      const r = await live.stop(() => hub.api.stopRun(cur.id));
      runsChanged();
      if (!r) return;
      if (mounted && seq === stopSeq) stopOpen.set(false);
      stoppedToast(r, untrack(() => (seq === stopSeq ? epochsDone.get() : startDone)));
    } catch (e) {
      const msg = wasRemoving ? 'Could not remove the run from the queue' : 'Could not stop the run';
      if (mounted && seq === stopSeq && stopOpen.peek()) stopStatus.error(e, msg);
      else toast.error(e, msg);
    } finally {
      if (seq === stopSeq) busy.set(false);
    }
  }

  async function resume() {
    const cur = run.peek();
    if (!cur || resuming.peek()) return;
    const seq = ++resumeSeq;
    resuming.set(true);
    try {
      const r = await live.resume(() => hub.api.resumeRun(cur.id));
      // page-level: Resume is a header and palette action, never inside a dialog.
      toast.success(r.epoch > 0 ? `Resuming ${r.name}` : `Starting ${r.name} again`, r.epoch > 0 ? `From the checkpoint of epoch ${r.epoch}.` : 'No epoch had finished, so it starts over.');
      runsChanged();
    } catch (e) {
      // page-level: as above.
      toast.error(e, 'Could not resume the run');
    } finally {
      if (seq === resumeSeq) resuming.set(false);
    }
  }

  const menuItems = (wide: boolean): MenuItem[] => {
    const r = run.get();
    if (!r) return [];
    const out: MenuItem[] = wide ? [] : [{ label: 'Compare', icon: GitCompare, href: href(`/runs/compare?ids=${r.id}`) }];
    if (r.model_id) {
      if (!headerModel.get()) out.push({ label: 'Open model', icon: Box, href: href(`/models/${r.model_id}`) });
      if (!headerModel.get() || !wide || r.best?.map50_95 === 0) out.push({ label: 'Try in Playground', icon: ScanSearch, href: href(`/playground?model=${r.model_id}`) });
    }
    out.push({ label: 'New run like this', icon: Copy, href: href(`/runs/new?from=${r.id}`) }, ...exportItems.get());
    const openRemove = () => stopOpen.set(true);
    const p = place.get();
    if (p !== null) out.push(...queueItems(p, waitingCount.get(), ahead.get(), move, openRemove));
    else if (r.status === 'queued' && !r.cloud) out.push({ label: REMOVE_LABEL, icon: X, danger: true, onclick: openRemove });
    if (!active.get()) out.push({ label: 'Delete run', icon: Trash, danger: true, onclick: () => deleteOpen.set(true) });
    return out;
  };
  const moreItems = computed(() => menuItems(false), { equals: sameItems });
  const wideItems = computed(() => menuItems(true), { equals: sameItems });

  const later = computed(() => [
    { name: 'Metrics', what: 'mAP, precision and recall, loss, LR and throughput, by epoch' },
    { name: 'Samples', what: `Predictions on up to 16 ${(dataset.get()?.splits.val ?? 0) > 0 ? 'validation' : 'evaluation'} images after every epoch` },
    { name: 'Per class', what: classes.get().length === 1 ? 'AP for its one class' : `AP for each of ${classes.get().length || 'its'} classes` },
    { name: 'Logs', what: "The trainer's output, live" },
  ]);

  pageCommands((): PageCommand[] => {
    const r = run.get();
    if (!r) return [];
    const out: PageCommand[] = [];
    if (r.status === 'running' || (r.cloud && r.status === 'queued')) out.push({ id: 'run-stop', label: `Stop ${r.name}`, match: ['Stop run'], icon: CircleStop, run: () => stopOpen.set(true) });
    if ((r.status === 'stopped' || (r.status === 'failed' && !isOom(r.error))) && canResume()) {
      out.push(
        canContinue(r)
          ? { id: 'run-resume', label: `Resume ${r.name}`, match: ['Resume run'], icon: Play, run: () => void resume() }
          : { id: 'run-resume', label: `Start ${r.name} again`, match: ['Start again', 'Resume run'], icon: RotateCcw, run: () => void resume() },
      );
    }
    out.push(
      { id: 'run-compare', label: `Compare ${r.name}`, match: ['Compare run'], icon: GitCompare, run: () => router.go(`/runs/compare?ids=${r.id}`) },
      { id: 'run-clone', label: 'New run like this', match: ['Clone run', 'Duplicate run', 'Copy settings', r.name], icon: Copy, run: () => router.go(`/runs/new?from=${r.id}`) },
      { id: 'run-copy-id', label: 'Copy run id', match: [r.id], icon: Copy, run: () => void copyText(r.id, 'run id') },
    );
    const line = runCli.get();
    if (line) out.push({ id: 'run-copy-cli', label: 'Copy CLI command', match: ['folo train', 'PowerShell'], icon: Copy, run: () => void copyText(line, 'CLI command') });
    out.push(...runExportPageCommands(() => run.peek(), () => live.epochs, () => classes.get(), () => datasetName.get(), checkpointCli.get(), epochsDone.get() > 0, hasPerClass.get()));
    return out;
  });

  const R = () => run.get()!;
  const cloudPanel = () => <CloudPanel cloud={cloud.get()!} provider={provider.get()} run={R()} provisions={provisions.get()} recovery={spotRecovery.get()} preemption={R().cloud_preemption} />;

  const waiting = () => (
    <>
      {handover.get() ? (
        phaseWhat(handover.get()!, provider.get(), prefs.units)
      ) : starting.get() ? (
        'Preparing data and building the model…'
      ) : place.get() !== null && place.get()! > 1 ? (
        <>
          {wait.get()?.known ? <>Starts in {timeRange(wait.get()!.lo, wait.get()!.hi)}, after{' '}</> : wait.get() && wait.get()!.lo >= 60 ? <>Starts in more than {eta(wait.get()!.lo)}, after{' '}</> : 'Starts after '}
          {ahead.get() ? <><a class="link" href={href(`/runs/${ahead.get()!.id}`)}>{ahead.get()!.name}</a>{' '}({settledEta(ahead.get()!) !== null ? `${eta(settledEta(ahead.get()!)!)} left` : 'time left not known yet'}) and{' '}</> : null}
          {before.get() ? <><a class="link" href={href(`/runs/${before.get()!.id}`)}>{before.get()!.name}</a>{place.get()! > 2 ? <>{' '}and {place.get()! - 2} more</> : null}</> : <>{place.get()! - 1} queued {place.get() === 2 ? 'run' : 'runs'}</>}
          {' '}({frontTime.get()}).
        </>
      ) : ahead.get() ? (
        <>Starts when <a class="link" href={href(`/runs/${ahead.get()!.id}`)}>{ahead.get()!.name}</a> finishes{settledEta(ahead.get()!) !== null ? <>, in about {eta(settledEta(ahead.get()!)!)}</> : null}.</>
      ) : (
        'Starts as soon as the device is free.'
      )}
    </>
  );

  const startNext = () =>
    canStart.get() ? (
      <span class="start" use:tooltip={startHint(ahead.get())}>
        <Button size="sm" icon={ChevronsUp} onclick={() => move({ action: 'start' })}>{startLabel(ahead.get())}</Button>
      </span>
    ) : null;

  const when = () => (
    <time datetime={R().created} title={`Created ${exactTime(R().created)}${R().started ? ` · started ${exactTime(R().started)}` : ''}`}>
      created {ago(R().created)}
    </time>
  );

  return (
    <>
      {live.error && !run.get() ? (
        <Page title="Run" actions={() => <Button icon={ArrowLeft} href={href('/runs')}>All runs</Button>}>
          <ErrorState error={live.error} title="Could not load this run" retry={() => live.retry()} />
        </Page>
      ) : !run.get() ? (
        <RunSkeleton />
      ) : (
        <>
          <div class="run-page">
            <Page
              title={R().name}
              inlineActions
              badge={() => (
                <span class="status-row">
                  <StatusBadge run={R()} />
                  <span class="faint when-phone">{when()}</span>
                  {live.connection === 'reconnecting' ? (
                    <Badge tone="warning"><WifiOff size={12} /> Reconnecting</Badge>
                  ) : spotRecovery.get()?.kind === 'recovering' ? (
                    <Badge tone="warning"><RotateCcw size={12} /> {spotRecovery.get()!.badge}</Badge>
                  ) : cloud.get()?.unanswered_since ? (
                    <Badge tone="warning"><WifiOff size={12} /> Worker not answering</Badge>
                  ) : null}
                </span>
              )}
              sub={() => (
                <Meta class={config.get()!.amp || config.get()!.head === 'o2o' ? 'run-meta extra' : 'run-meta'}>
                  {datasetGone.get() ? (
                    <span class="truncate" title={`${datasetName.get() ?? 'Removed dataset'} (removed): no longer registered in FOLO`}>
                      {datasetName.get() ?? 'Removed dataset'} (removed)
                    </span>
                  ) : (
                    <a class="link truncate" href={href(`/datasets/${config.get()!.dataset_id}`)} title={datasetName.get() ?? config.get()!.dataset_id}>
                      {datasetName.get() ?? config.get()!.dataset_id}
                    </a>
                  )}
                  <Ident value={config.get()!.arch} />
                  <span class="cfg num size">{config.get()!.imgsz} px</span>
                  <span class="cfg num size">batch {config.get()!.batch}</span>
                  <span class="cfg lineage">
                    {!lineage.get() || lineage.get()!.kind === 'scratch' ? FROM_SCRATCH_META : <>fine-tuned from <Lineage origin={lineage.get()!} /></>}
                  </span>
                  {config.get()!.amp ? <span class="cfg">Mixed precision</span> : null}
                  {config.get()!.head === 'o2o' ? <span class="cfg">{HEAD_LABEL.o2o}</span> : null}
                  {cloud.get() ? (
                    <span class="truncate dev cloud" title={`${provider.get()} · ${cloudGpu({ device: R().device, cloud: cloud.get()! })}`}>
                      {provider.get()} · {cloudGpu({ device: R().device, cloud: cloud.get()! })}
                    </span>
                  ) : (
                    <span class="truncate dev" title={R().device}>{deviceName(R().device)}</span>
                  )}
                  <span class="faint when">{when()}</span>
                </Meta>
              )}
              actions={() => (
                <>
                  <span class="wide-only">
                    <Button icon={GitCompare} href={href(`/runs/compare?ids=${R().id}`)}>Compare</Button>
                    {headerModel.get() && R().best?.map50_95 !== 0 ? (
                      <Button icon={ScanSearch} href={href(`/playground?model=${headerModel.get()}`)}>Try in Playground</Button>
                    ) : null}
                  </span>
                  {status.get() === 'running' || (cloud.get() && status.get() === 'queued') ? (
                    <>
                      <span class="wide-only"><Button variant="danger" icon={CircleStop} onclick={() => stopOpen.set(true)}>Stop</Button></span>
                      <span class="phone-only"><Button variant="danger" icon={CircleStop} aria-label={`Stop ${R().name}`} title="Stop run" onclick={() => stopOpen.set(true)} /></span>
                    </>
                  ) : null}
                  {headerModel.get() ? <Button variant="primary" icon={Box} href={href(`/models/${headerModel.get()}`)}>Open model</Button> : null}
                  {wideItems.get().length ? <span class="wide-only"><Menu label="More run actions" items={wideItems.get()} /></span> : null}
                  <span class="phone-only"><Menu label="More run actions" items={moreItems.get()} /></span>
                </>
              )}
            >
              <Outcome
                run={R()}
                elapsed={elapsed.get()}
                resuming={resuming.get()}
                onresume={resume}
                waiting={queuedOnly.get() ? waiting : undefined}
                waitingTitle={handover.get() ? phaseTitle(handover.get()!, provider.get()) : starting.get() ? 'Starting' : place.get() !== null ? queuePlace(place.get()!) : undefined}
                waitingIcon={handover.get() && beforeTraining(handover.get()!.phase) ? CloudUpload : undefined}
                waitingActions={canStart.get() ? startNext : undefined}
                warnings={warnings.get()}
                datasetName={datasetName.get()}
                datasetRemoved={presence(config.get()?.dataset_id) === 'removed'}
                system={system.data ?? (system.error ? null : undefined)}
              />

              {splitNotice.get() && !waitingLayout.get() ? (
                <Callout tone="warning" icon={TriangleAlert} title={splitNotice.get()!.title} role="note" label="Evaluation split">
                  {splitNotice.get()!.why}
                </Callout>
              ) : null}
              {model.shortNote.get() && !waitingLayout.get() ? (
                <Callout tone="warning" icon={TriangleAlert} title={model.shortNote.get()!.title} role="note" label="Run history">
                  {model.shortNote.get()!.why}
                </Callout>
              ) : null}

              {waitingLayout.get() ? (
                <div class="waiting">
                  <div class="w-main">
                    <ConfigPanel config={config.get()!} resolved={resolved.get()} datasetName={datasetName.get()} weights={lineage.get()} essential={phone.current} cli={runCli.get()} runId={R().id} />
                  </div>
                  <div class="w-side">
                    {cloud.get() ? cloudPanel() : null}
                    <WaitingPanels queue={place.get() !== null ? queue.get() : []} ahead={ahead.get()} self={R().id} waiting={waitingCount.get()} later={later.get()} />
                  </div>
                </div>
              ) : (
                <>
                  <RunCharts model={model} loading={live.loading} evalOn={evalOn.get()} error={historyError.get()} retry={retryHistory} never={neverTrained.get()} phone={phone.current} />
                  <div class="phone-pick" data-scrolls>
                    <Tabs
                      label="Run sections"
                      idPrefix="run-sec"
                      value={section.get()}
                      onchange={(v) => picked.set(v)}
                      tabs={[
                        ...(phoneCharts.get() ? [{ value: 'pr' as const, label: 'P / R' }, { value: 'lr' as const, label: 'LR' }] : []),
                        ...(neverTrained.get() ? [] : [{ value: 'samples' as const, label: 'Samples' }, { value: 'classes' as const, label: 'Classes' }]),
                        { value: 'logs', label: 'Logs' },
                        ...(isCloud.get() ? [{ value: 'cloud' as const, label: 'Cloud' }] : []),
                        { value: 'config', label: 'Config' },
                      ]}
                    />
                  </div>
                  <div
                    class="detail"
                    class:cloud={isCloud.get()}
                    class:never={neverTrained.get()}
                    data-show={section.get()}
                    id="run-sec-panel"
                    role={phone.current ? 'tabpanel' : undefined}
                    aria-labelledby={phone.current ? `run-sec-${section.get()}` : undefined}
                  >
                    {phoneCharts.get() ? (
                      <>
                        <div class="part" data-part="pr"><RunChart kind="pr" model={model} height={SHORT} loading={live.loading} /></div>
                        <div class="part" data-part="lr"><RunChart kind="lr" model={model} height={SHORT} loading={live.loading} /></div>
                      </>
                    ) : null}
                    {!neverTrained.get() ? (
                      <>
                        <div class="part" data-part="samples">
                          <Samples
                            runId={R().id}
                            classes={classes.get()}
                            datasetGone={datasetGone.get()}
                            epochsDone={epochsDone.get()}
                            ended={model.unvalidated.get()}
                            pending={model.pending.get()}
                            title={`${scoresTitle(evalOn.get())} samples`}
                            unavailable={historyError.get() !== undefined}
                          />
                        </div>
                        <div class="part" data-part="classes">
                          <PerClass
                            classes={classes.get()}
                            epochs={live.epochs}
                            version={live.version}
                            loading={live.loading || model.pending.get()}
                            compact
                            unavailable={historyError.get() !== undefined}
                            ended={model.unvalidated.get()}
                            exportItems={exportItems.get()}
                          />
                        </div>
                      </>
                    ) : null}
                    <div class="part" data-part="logs"><Logs log={live.logsLog} version={live.version} live={active.get()} earlier={live.logsEarlier} /></div>
                    {cloud.get() ? <div class="part" data-part="cloud">{cloudPanel()}</div> : null}
                    <div class="part" data-part="config">
                      <ConfigPanel
                        config={config.get()!}
                        resolved={resolved.get()}
                        datasetName={datasetName.get()}
                        weights={lineage.get()}
                        compact={!stacked.current || phone.current}
                        cli={runCli.get()}
                        checkpointCli={checkpointCli.get()}
                        runId={R().id}
                      />
                    </div>
                  </div>
                </>
              )}
            </Page>
          </div>

          <Dialog
            bind:open={stopOpen}
            onbeforeclose={() => !busy.peek()}
            title={removing.get() ? removeTitle(R().name) : `Stop ${R().name}?`}
            description={removing.get() ? removeDescription(R()) : stopDescription(R(), epochsDone.get())}
            size="sm"
            status={stopStatus}
            footer={() => (
              <>
                <Button disabled={busy.get()} onclick={() => !busy.peek() && stopOpen.set(false)}>
                  {removing.get() ? 'Keep it queued' : handover.get() ? 'Keep going' : 'Keep training'}
                </Button>
                <Button variant="destructive" icon={removing.get() ? X : CircleStop} loading={busy.get()} onclick={stop}>
                  {removing.get() ? REMOVE_LABEL : 'Stop run'}
                </Button>
              </>
            )}
          />
          <DeleteRun run={deleteOpen.get() ? R() : null} onclose={() => deleteOpen.set(false)} ondeleted={() => router.go('/runs', { replace: true })} />
        </>
      )}
    </>
  );
}

css`
  .run-page { display: contents; }
  .run-page :global(h1[data-route-focus]) {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    overflow: hidden;
    overflow-wrap: anywhere;
  }
  .status-row { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1) var(--space-2); }
  .when-phone { display: none; font-size: var(--type-sm-size); white-space: nowrap; }
  .wide-only { display: contents; }
  .phone-only { display: none; }
  .link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .link:hover { text-decoration-color: var(--text-secondary); }
  .dev { max-width: 320px; }
  .start { display: inline-flex; }
  .waiting { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .w-side { display: grid; gap: var(--space-4); min-width: 0; }
  .w-main { min-width: 0; }
  .queue, .later { list-style: none; margin: 0; padding: 0 0 var(--space-2); }
  .q-row { display: grid; grid-template-columns: 24px minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); height: 36px; padding: 0 var(--space-4); border-top: 1px solid var(--line-subtle); }
  .q-row:first-child, .later li:first-child { border-top: 0; }
  @media (pointer: coarse) { .q-row { height: 44px; } }
  .q-n { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .live-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--accent-line); }
  .q-name { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-primary); }
  a.q-name:hover { text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .q-row.self { background: var(--bg-active); }
  .q-row.self .q-name { font-weight: var(--weight-medium); }
  .q-meta { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .later li { display: grid; gap: 2px; padding: var(--space-2) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .l-name { font-weight: var(--weight-medium); }
  .l-what { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .detail { --log-h: 200px; display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); align-items: stretch; }
  .part { display: grid; min-width: 0; }
  .phone-pick { display: none; }
  @media (min-width: 1024px) {
    .detail { grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); grid-template-rows: auto minmax(0, 1fr); }
    .detail.cloud { grid-template-rows: auto auto minmax(0, 1fr); }
    .detail.cloud [data-part='logs'] { grid-row: span 2; }
    .detail.never { grid-template-rows: minmax(0, 1fr); }
    .detail.cloud.never { grid-template-rows: auto minmax(0, 1fr); }
  }
  @media (max-width: 1279px) { .size { display: none; } }
  @media (max-width: 1023px) {
    .waiting { grid-template-columns: minmax(0, 1fr); }
    .w-side { display: contents; }
    .w-side :global(#queue), .w-side :global(#cloud) { order: -1; }
  }
  @media (min-width: 768px) and (max-width: 1023px) {
    .when, :global(.run-meta.extra > .dev) { display: none; }
    .when-phone { display: inline; }
  }
  @media (max-width: 767px) {
    .wide-only, .w-side :global(#later), .dev, .cfg, .when { display: none; }
    .phone-only { display: contents; }
    .when-phone { display: inline; }
    .phone-pick {
      display: flex;
      position: sticky;
      top: var(--size-topbar);
      z-index: var(--z-sticky);
      margin-top: calc(-1 * var(--space-2));
      background: var(--bg-app);
      margin-bottom: calc(var(--space-3) - var(--space-4));
    }
    .phone-pick :global([role='tab']) { flex: 1; justify-content: center; }
    .detail { gap: 0; --log-h: 300px; }
    .detail:not([data-show='pr']) [data-part='pr'],
    .detail:not([data-show='lr']) [data-part='lr'],
    .detail:not([data-show='samples']) [data-part='samples'],
    .detail:not([data-show='classes']) [data-part='classes'],
    .detail:not([data-show='logs']) [data-part='logs'],
    .detail:not([data-show='cloud']) [data-part='cloud'],
    .detail:not([data-show='config']) [data-part='config'] { display: none; }
  }
`;
