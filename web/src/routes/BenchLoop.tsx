// Single self-improvement loop page (`#/benchmarks/{id}/loops/{loopId}`): generation mAP chart, live progress, verdict, and provenance table.
import ArrowLeft from '$icons/arrow-left';
import Check from '$icons/check';
import CircleSlash from '$icons/circle-slash';
import Repeat from '$icons/repeat';
import Square from '$icons/square';
import Trash from '$icons/trash-2';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, deep, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { LiveBench } from '$lib/api/liveBench';
import { Resource } from '$lib/api/resource';
import type { BenchGeneration } from '$lib/api/types';
import { isLoopActive } from '$lib/bench/rules';
import { fitFloorNote } from '$lib/charts/domain';
import XYChart from '$lib/charts/XYChart';
import { media } from '$lib/design/tokens';
import { ago, date, metric, num, sentence } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { setCrumbs } from '$lib/shell/crumbs';
import { pageCommands, type PageCommand } from '$lib/shell/pageCommands';
import { watched } from '$lib/shell/runList';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import { generationDomain, generationPoints } from './bench/charts';
import { ConfirmDialog } from './bench/dialogForm';
import { benchUnavailable } from './bench/support';
import Unsupported from './bench/Unsupported';
import { hintText, intervalText, labelsLine, LOOP_CAVEAT, loopQuestion, loopStatus, loopSteps, loopVerdictText, progressFacts, scoreText, VERDICT } from './bench/words';
import { labelUnavailable } from './label/support';
import Callout from './run/Callout';
import { tickingNow } from './runs/when';

const PLOT = 220;
const SPLIT_NAME = { train: 'training', val: 'validation', test: 'test' } as const;
const genWord = (g: number) => (g === 0 ? 'Teacher' : `Gen ${g}`);
const known = <T extends { id: string }>(list: readonly T[] | undefined, x: string | null) => !!x && !!list?.some((y) => y.id === x);

export default function BenchLoop() {
  const clock = tickingNow();
  const id = computed(() => router.route.params.id ?? '');
  const loopId = computed(() => router.route.params.loopId ?? '');
  const phone = new MediaQuery(media.phone, false);
  const system = new Resource((s) => hub.api.system(s));
  const noBench = computed(() => benchUnavailable(system.data));
  const noLabel = computed(() => labelUnavailable(system.data));
  const models = new Resource((s) => (noBench.get() ? Promise.resolve(undefined) : hub.api.models(s)));
  const datasets = new Resource((s) => (noBench.get() ? Promise.resolve([]) : hub.api.datasets(s)));
  const jobs = new Resource((s) => (noBench.get() ? Promise.resolve(undefined) : noLabel.get() ? Promise.resolve([]) : hub.api.labelJobs(s)));
  const runs = new Resource((s) => (noBench.get() ? Promise.resolve([]) : hub.api.runs(s)), { startFrom: () => watched.source });
  const catalog = new Resource((s) => (noBench.get() ? Promise.resolve(undefined) : hub.api.benchCatalog(s)));
  const live = new LiveBench(() => (noBench.get() ? null : id.get() || null));
  const bench = () => live.bench;
  const loop = computed(() => live.loops.find((l) => l.id === loopId.get()));
  const unsupported = computed(() => benchUnavailable(system.data, live.error));

  effect(() => setCrumbs({ label: 'Benchmarks', path: '/benchmarks' }, { label: bench()?.name ?? id.get(), path: `/benchmarks/${id.get()}?tab=loops` }, { label: loop.get()?.name ?? loopId.get() }));

  const planned = computed(() => loop.get()?.config.generations ?? 1);
  const teacherName = computed(() => loop.get()?.generations[0]?.model_name ?? models.data?.find((m) => m.id === loop.get()?.config.teacher)?.name ?? loop.get()?.config.teacher ?? '');
  const poolName = computed(() => {
    const p = loop.get()?.config.pool;
    if (!p) return '';
    return p.kind === 'dataset'
      ? `the ${SPLIT_NAME[p.split ?? 'train']} split of ${datasets.data?.find((x) => x.id === p.dataset_id)?.name ?? p.dataset_id}`
      : `the images of ${jobs.data?.find((j) => j.id === p.job_id)?.name ?? 'a labeling job'}`;
  });
  const student = computed(() => loop.get()?.config.student?.arch ?? null);

  const asked = deep<Record<string, true>>({});
  effect(() => {
    const l = loop.get();
    if (!l) return;
    for (const g of l.generations) {
      const checks: [Resource<{ id: string }[]>, string | null][] = [
        [datasets as unknown as Resource<{ id: string }[]>, g.labels?.dataset_id ?? null],
        [runs as unknown as Resource<{ id: string }[]>, g.run_id],
        [models as unknown as Resource<{ id: string }[]>, g.model_id],
      ];
      for (const [r, x] of checks) {
        if (!x || !r.data || untrack(() => asked[x]) || known(r.data, x)) continue;
        asked[x] = true;
        void r.refresh();
      }
    }
  });
  const gone = <T extends { id: string }>(r: Resource<T[]>, x: string | null) => !!x && !!r.data && !r.loading && !r.refreshing && !!asked[x] && !known(r.data, x);
  const entryKnown = (x: string | null) => !!x && live.entries.some((e) => e.id === x);

  const fit = computed(() => (loop.get() ? generationDomain(loop.get()!.generations, PLOT) : null));
  const first = computed(() => loop.get()?.generations[0]);
  const cursor = signal<number | null>(null);
  const genAt = (g: number) => loop.get()?.generations.find((x) => x.generation === g);
  const current = computed(() => (loop.get() && isLoopActive(loop.get()!) ? loop.get()!.generations.at(-1) : undefined));
  const now = computed(() => (loop.get() ? loopSteps(loop.get()!) : null));
  const nowPhase = computed(() => now.get()?.steps.find((s) => s.state === 'now')?.phase ?? null);
  const graded = computed(() => !!loop.get()?.generations.some((g) => g.map50_95 !== null));
  const nowEntry = computed(() => (current.get()?.entry_id ? live.entries.find((e) => e.id === current.get()!.entry_id) : undefined));
  const ended = computed(() => (loop.get()?.status === 'failed' ? 'failed' : loop.get()?.status === 'stopped' ? 'stopped' : null));

  const stopping = signal(false);
  const stopBusy = signal(false);
  const stopStatus = new DialogStatus();
  const removing = signal(false);
  const removeBusy = signal(false);
  const removeStatus = new DialogStatus();
  let mounted = true;
  let actionSeq = 0;
  onCleanup(() => (mounted = false));
  effect(() => {
    void [id.get(), loopId.get(), hub.epoch];
    actionSeq++;
    stopping.set(false);
    removing.set(false);
    stopBusy.set(false);
    removeBusy.set(false);
    stopStatus.clear();
    removeStatus.clear();
  });

  async function runLoopAction(
    kind: 'stop' | 'remove',
    openSig: typeof stopping,
    busySig: typeof stopBusy,
    status: DialogStatus,
  ) {
    const l = loop.peek();
    if (!l || busySig.peek() || router.location.path !== router.route.path) return;
    const bid = id.peek(), targetId = l.id, epoch = hub.epoch, seq = ++actionSeq, startPath = router.route.path, mark = live.mark();
    const isSame = () => mounted && id.peek() === bid && loopId.peek() === targetId && hub.epoch === epoch && hub.mode !== 'connecting';
    const errTitle = kind === 'stop' ? 'Could not stop the loop' : 'Could not delete the loop';
    busySig.set(true);
    try {
      if (kind === 'stop') {
        const stopped = await hub.api.stopBenchLoop(bid, targetId);
        if (isSame()) { live.putLoop(stopped, mark); openSig.set(false); }
      } else {
        await hub.api.deleteBenchLoop(bid, targetId);
        const same = isSame();
        if (same) { live.dropLoop(targetId); openSig.set(false); }
        if (hub.epoch === epoch && hub.mode !== 'connecting') toast.success(`Deleted ${l.name}`, 'Its datasets, runs, models and entries stay.');
        if (same && router.location.path === startPath) router.go(`/benchmarks/${bid}?tab=loops`, { replace: true });
      }
    } catch (e) {
      if (isSame() && openSig.peek()) status.error(e, errTitle);
      else if (hub.epoch === epoch && hub.mode !== 'connecting') toast.error(e, errTitle);
    } finally {
      if (seq === actionSeq) busySig.set(false);
    }
  }

  const menu = computed<MenuItem[]>(() => (loop.get() && !isLoopActive(loop.get()!) ? [{ label: 'Delete loop', icon: Trash, danger: true, onclick: () => removing.set(true) }] : []));
  pageCommands((): PageCommand[] => {
    const l = loop.get();
    if (!l) return [];
    return [
      { id: 'bench-loop-back', label: 'Back to the loops', icon: ArrowLeft, run: () => router.go(`/benchmarks/${id.get()}?tab=loops`) },
      ...(isLoopActive(l) && l.status !== 'stopping' ? [{ id: 'bench-loop-stop', label: `Stop loop ${l.name}`, icon: Square, run: () => stopping.set(true) }] : []),
    ];
  });

  const readout = (c: () => number | null, hint: () => string | null) => (
    <>
      {hint() ? (
        <span class="hint">{hint()}</span>
      ) : c() === null && !graded.get() ? (
        <span class="hint">{loop.get()?.status === 'running' ? 'No generation graded yet: the first point is the teacher’s, once its benchmark entry is done.' : 'No generation was graded.'}</span>
      ) : c() === null ? (
        <>
          <span class="key"><i class="dot" aria-hidden="true" />mAP50-95 per generation, with its 95% interval</span>{' '}
          {first.get()?.ci95 ? <span class="key gap"><i class="bandk" aria-hidden="true" />the first teacher’s interval</span> : null}
        </>
      ) : (
        (() => {
          const g = () => genAt(c()!);
          return (
            <>
              <span class="t">{c() === 0 ? 'Generation 0, the first teacher' : `Generation ${c()}`}</span>
              <span class="sep">·</span>{' '}
              {g()?.map50_95 != null ? (
                <>
                  <span class="v">mAP50-95 {metric(g()!.map50_95!)}</span>
                  {g()!.ci95 ? <><span class="sep">·</span><span>{intervalText(g()!.ci95!)}</span></> : null}
                  {g()!.score !== null ? <><span class="sep">·</span><span>score {scoreText(g()!.score!)}</span></> : null}
                </>
              ) : <span>{g() ? (ended.get() ? 'not benchmarked' : 'not benchmarked yet') : ended.get() ? 'not run' : 'to come'}</span>}
            </>
          );
        })()
      )}
    </>
  );

  const refLink = <T extends { id: string }>(res: Resource<T[]>, x: string, label: string, url: string) => (
    <>
      {known(res.data, x) ? <a class="link" href={href(url)}>{label}</a>
        : gone(res, x) ? <span class="faint" title="No longer on this server">{label} deleted</span>
        : <span class="faint">{label}</span>}
    </>
  );

  const generationsList = computed(() => Array.from({ length: planned.get() + 1 }, (_, g) => g));

  const genRow = (k: () => number) => {
    const g = () => genAt(k());
    const noResult = () => (ended.get() ? (g() ? 'not benchmarked' : 'not run') : 'not yet');
    const ln = computed(() => (g()?.labels ? labelsLine(g()!.labels!) : null));
    return (
      <tr class:future={!g()}>
        <td class="lead num">{genWord(k())}</td>
        <td class="mdl">
          {g()?.model_name ? (
            <>
              {g()!.entry_id && entryKnown(g()!.entry_id) ? <a class="link" href={href(`/benchmarks/${bench()?.id}/entries/${g()!.entry_id}`)}>{g()!.model_name}</a> : g()!.model_name}{' '}
              {g()!.model_id && known(models.data, g()!.model_id) ? <span class="sub"><a class="quiet" href={href(`/models/${g()!.model_id}`)}>model</a></span> : null}
            </>
          ) : g() && ended.get() ? (
            <span class="faint">Not trained</span>
          ) : g() ? (
            <NoValue label={current.get() === g() && nowPhase.get() === 'training' ? 'training now' : 'trains once labeled'} />
          ) : <span class="faint">{ended.get() ? 'Not run' : 'to come'}</span>}{' '}
          {ln.get() ? <span class="sub ph-lbl" class:thin={ln.get()!.thin}><span class="cap-first">{ln.get()!.text}</span></span> : null}
        </td>
        <td class="hide-sm lbl">
          {!g() ? <span class="faint">—</span> : g()!.generation === 0 ? (
            <span class="faint">Its own training labels</span>
          ) : ln.get() ? (
            <span class="ln" class:thin={ln.get()!.thin}>
              {ln.get()!.thin ? <TriangleAlert size={13} strokeWidth={1.75} aria-hidden="true" /> : null}
              <span><span class="cap-first">{ln.get()!.text}</span>{ln.get()!.thin ? <span class="sr-only">: a thin dataset</span> : null}</span>
            </span>
          ) : ended.get() && g() === loop.get()?.generations.at(-1) ? (
            <span class="faint">None: the loop {ended.get()} here</span>
          ) : current.get() === g() && nowPhase.get() === 'labeling' ? (
            <NoValue label="being labeled now" />
          ) : <NoValue label="not labeled yet" />}
        </td>
        <td class="hide-md">
          {g()?.labels ? (
            <Meta>
              <span>{refLink(datasets, g()!.labels!.dataset_id, 'dataset', `/datasets/${g()!.labels!.dataset_id}`)}</span>{' '}
              {g()!.run_id ? <span>{refLink(runs, g()!.run_id!, 'run', `/runs/${g()!.run_id}`)}</span> : null}
            </Meta>
          ) : <span class="faint">{k() === 0 ? 'none' : '—'}</span>}
        </td>
        <td class="r num hide-sm">{g()?.score != null ? scoreText(g()!.score!) : <NoValue label={noResult()} />}</td>
        <td class="r num">
          {g()?.map50_95 != null ? (
            <><span class="m">{metric(g()!.map50_95!)}</span>{g()!.ci95 ? <span class="ci">{intervalText(g()!.ci95!)}</span> : null}</>
          ) : <NoValue label={noResult()} />}
        </td>
      </tr>
    );
  };

  const loaded = (l: () => NonNullable<ReturnType<typeof loop.get>>) => (
    <>
      <Page
        title={l().name}
        inlineActions
        sub={() => (
          <Meta>
            <span><StatusBadge plain state={loopStatus(l())} /></span>
            <span>teacher {known(models.data, l().config.teacher) ? <a class="link" href={href(`/models/${l().config.teacher}`)}>{teacherName.get()}</a> : teacherName.get()}</span>
            {student.get() ? <span>students <Ident value={student.get()!} /></span> : null}
            <span class="num">{planned.get()} {planned.get() === 1 ? 'generation' : 'generations'} of {num(l().config.student?.epochs ?? 30)} epochs</span>
            <span class="faint" title={date(l().created)}>started {ago(l().created, clock.get())}</span>
          </Meta>
        )}
        subPhone={() => <span>{loopStatus(l()).label} · {planned.get()} {planned.get() === 1 ? 'generation' : 'generations'}</span>}
        actions={() => (
          <>
            {!phone.current ? <Button icon={ArrowLeft} href={href(`/benchmarks/${bench()?.id}?tab=loops`)}>Loops</Button> : null}
            {isLoopActive(l()) ? (
              phone.current ? (
                <Button variant="danger" icon={Square} disabled={l().status === 'stopping'} onclick={() => stopping.set(true)} aria-label={`Stop ${l().name}`} />
              ) : (
                <Button variant="danger" icon={Square} disabled={l().status === 'stopping'} onclick={() => stopping.set(true)}>
                  {l().status === 'stopping' ? 'Stopping' : 'Stop loop'}
                </Button>
              )
            ) : null}
            {menu.get().length ? <Menu label="More loop actions" items={menu.get()} /> : null}
          </>
        )}
      >
        <p class="question">{loopQuestion(teacherName.get(), poolName.get(), student.get(), planned.get())}</p>{' '}
        {l().status === 'failed' ? (
          <Callout tone="danger" icon={TriangleAlert} title={`It failed at generation ${l().generations.at(-1)?.generation ?? 0}`} role="alert">
            <CodeText text={sentence(l().error ?? 'The loop failed.')} />
            {hintText(l().hint) ? <>{' '}<CodeText text={hintText(l().hint)!} /></> : null}
          </Callout>
        ) : l().status === 'stopped' ? (
          <Callout tone="neutral" icon={CircleSlash} title={`Stopped at generation ${l().generations.at(-1)?.generation ?? 0}`} role="note">
            The generations it finished are kept below; it has no verdict.
          </Callout>
        ) : null}{' '}
        <div class="top" class:running={!!current.get()}>
          <Panel title="mAP50-95 by generation" meta={fit.get() ? (fitFloorNote(fit.get()!) ?? 'unchanged images') : undefined}>
            {fit.get() ? (
              <XYChart
                label="mAP50-95 of each generation with its 95% interval; the first teacher's interval as a band"
                series={[{ id: 'map', label: 'mAP50-95', color: 'var(--text-primary)', points: generationPoints(l().generations), dots: true }]}
                xDomain={[-0.4, planned.get() + 0.4]}
                yDomain={fit.get()!.domain}
                xTicks={generationsList.get()}
                yTicks={fit.get()!.ticks}
                xFormat={genWord}
                yFormat={(v) => v.toFixed(fit.get()!.decimals)}
                height={PLOT + 40}
                band={first.get()?.ci95 ? { lo: first.get()!.ci95![0], hi: first.get()!.ci95![1], label: 'first teacher’s 95% interval' } : null}
                stops={generationsList.get()}
                bind:cursor={cursor}
                readout={readout}
                table={{
                  caption: 'mAP50-95 and score per generation',
                  head: ['Generation', 'mAP50-95', '95% interval', 'Score'],
                  rows: generationsList.get().map((g) => {
                    const x = genAt(g);
                    return [genWord(g), x?.map50_95 != null ? metric(x.map50_95) : '—', x?.ci95 ? intervalText(x.ci95) : '—', x?.score != null ? scoreText(x.score) : '—'];
                  }),
                }}
              />
            ) : null}
          </Panel>

          <div class="side">
            {current.get() && now.get() ? (
              <Panel title="Now" meta={`generation ${current.get()!.generation} of ${planned.get()}`}>
                <ol class="steps" aria-label={`The steps of generation ${current.get()!.generation}`}>
                  <For each={now.get()!.steps} key={(s) => s.phase}>
                    {(s) => (
                      <li class={s().state}>
                        <span class="mark" aria-hidden="true">{s().state === 'done' ? <Check size={12} strokeWidth={2} /> : null}</span>
                        <span class="s-name">{s().name}</span>
                        <span class="s-state">{s().state === 'done' ? 'done' : s().state === 'now' ? (l().status === 'stopping' ? 'stopping' : 'now') : 'next'}</span>
                      </li>
                    )}
                  </For>
                </ol>
                <p class="now-links">
                  {nowPhase.get() === 'training' ? (
                    current.get()!.run_id ? (
                      <>Training run: {known(runs.data, current.get()!.run_id) ? <a class="link" href={href(`/runs/${current.get()!.run_id}`)}>{l().name} gen {current.get()!.generation}</a> : <Ident value={current.get()!.run_id!} />}.</>
                    ) : 'Its training run is being made.'
                  ) : null}{' '}
                  {nowPhase.get() === 'benchmarking' && current.get()!.entry_id && nowEntry.get() ? (
                    (() => {
                      const p = computed(() => progressFacts(nowEntry.get()!, catalog.data));
                      return (
                        <>
                          Its entry: <a class="link" href={href(`/benchmarks/${bench()?.id}/entries/${current.get()!.entry_id}`)}>{nowEntry.get()!.name}</a>, {(p.get().where[0] ?? '').toLowerCase() + p.get().where.slice(1)}
                          {p.get().pct && nowEntry.get()!.status === 'running' ? <> · <span class="num">{p.get().pct}</span></> : null}.
                        </>
                      );
                    })()
                  ) : null}{' '}
                  {nowPhase.get() === 'labeling' ? 'The teacher labels the pool by itself; nothing it labels is checked against truth.' : null}
                </p>
              </Panel>
            ) : null}{' '}
            <Panel title="Verdict" actions={() => <InfoButton label="What a loop does not show" trigger={() => <>What it does not show</>} text={LOOP_CAVEAT} />}>
              {l().verdict ? (
                <>
                  <p class="v-word">{VERDICT[l().verdict!].word}</p>{' '}
                  <p class="v-text">{(loopVerdictText(l()) ?? '').replace(/^[^:]+: (\w)/, (_, c: string) => c.toUpperCase())}</p>
                </>
              ) : (
                <p class="v-text faint">
                  {isLoopActive(l())
                    ? `Once the last generation is benchmarked: above the first teacher’s interval${first.get()?.ci95 ? ` (${intervalText(first.get()!.ci95!)})` : ''} is improved, inside it held, below it regressed.`
                    : 'It did not finish, so it has no verdict.'}
                </p>
              )}{' '}
              <p class="v-how">Read on mAP50-95 of the unchanged images; a generation inside the band is not clearly different from the first teacher.</p>
            </Panel>
          </div>
        </div>{' '}
        <Panel title="Generations" meta="what each one was made of" pad="none">
          <div class="scroll">
            <table class="table gens" aria-label={`Generations of ${l().name}`}>
              <thead>
                <tr>
                  <th class="lead w-gen">Generation</th>
                  <th>Model</th>
                  <th class="hide-sm">Labels it trained on</th>
                  <th class="hide-md w-ds">Dataset · run</th>
                  <th class="r hide-sm w-score">Score</th>
                  <th class="r w-map">mAP50-95<span class="ci-h">{' · interval'}</span></th>
                </tr>
              </thead>
              <tbody><For each={generationsList.get()} key={(k) => k}>{(k) => genRow(k)}</For></tbody>
            </table>
          </div>
        </Panel>{' '}
        <p class="list-foot">Its datasets are named “{l().name} gen 1”, …: they, its runs, models and entries stay when the loop is deleted. The pool’s own labels were never read.</p>
      </Page>{' '}
      <ConfirmDialog
        open={stopping.get()} busy={stopBusy.get()} status={stopStatus}
        title={`Stop ${l().name}?`}
        description="It stops what the loop is doing now (its entry or its run). The generations it finished, and their datasets, runs and models, stay."
        cancelLabel="Keep running" confirmLabel="Stop loop" icon={Square}
        onClose={() => stopping.set(false)} onConfirm={() => void runLoopAction('stop', stopping, stopBusy, stopStatus)}
      />{' '}
      <ConfirmDialog
        open={removing.get()} busy={removeBusy.get()} status={removeStatus}
        title={`Delete ${l().name}?`}
        description="Removes the loop from this benchmark. Its datasets, runs, models and entries stay."
        confirmLabel="Delete loop" icon={Trash}
        onClose={() => removing.set(false)} onConfirm={() => void runLoopAction('remove', removing, removeBusy, removeStatus)}
      />
    </>
  );

  return (
    <>
      {unsupported.get() ? (
        <Page title="Benchmarks"><Unsupported /></Page>
      ) : live.error && !bench() ? (
        <Page title="Loop" actions={() => <Button icon={ArrowLeft} href={href('/benchmarks')}>All benchmarks</Button>}>
          {live.error instanceof ApiError && live.error.status === 404
            ? <ErrorState error={live.error} title="Benchmark not found" />
            : <ErrorState error={live.error} title="Could not load this loop" retry={() => live.retry()} />}
        </Page>
      ) : !bench() || live.loading ? (
        <div class="sk-page" aria-busy="true" aria-label="Loading loop">
          <div class="sk-head"><Skeleton w="min(240px, 60%)" h="24px" /><Skeleton w="min(520px, 90%)" h="14px" /></div>
          <div class="sk-grid"><Skeleton h="320px" r="var(--radius-lg)" /><Skeleton h="320px" r="var(--radius-lg)" /></div>
          <Skeleton h="200px" r="var(--radius-lg)" />
        </div>
      ) : !loop.get() ? (
        <Page title="Loop" actions={() => <Button icon={ArrowLeft} href={href(`/benchmarks/${bench()?.id}?tab=loops`)}>Loops</Button>}>
          <EmptyState icon={Repeat} title="Loop not found" description={`${bench()!.name} has no loop ${loopId.get()}: it may have been deleted.`} />
        </Page>
      ) : loaded(() => loop.get()!)}
    </>
  );
}

css`
  .question { margin-top: calc(-1 * var(--space-2)); font-size: var(--type-md-size); line-height: var(--type-md-line); color: var(--text-secondary); max-inline-size: var(--measure-dialog); }
  .link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .quiet { color: var(--text-tertiary); text-decoration: underline; text-decoration-color: var(--line-default); text-underline-offset: 3px; }
  .top { display: grid; grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); gap: var(--space-4); align-items: start; }
  .side { display: grid; gap: var(--space-4); min-width: 0; }
  .steps { display: grid; }
  .steps li { display: grid; grid-template-columns: 20px minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); min-height: 36px; border-top: 1px solid var(--line-subtle); }
  .steps li:first-child { border-top: 0; }
  .mark { display: grid; place-items: center; width: 16px; height: 16px; border-radius: 50%; box-shadow: inset 0 0 0 1px var(--line-strong); color: var(--text-primary); }
  .steps li.done .mark { background: var(--bg-active); box-shadow: none; }
  .steps li.now .mark { box-shadow: inset 0 0 0 4px var(--accent-line); }
  .steps li.todo .s-name { color: var(--text-tertiary); }
  .s-state { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .steps li.now .s-state { color: var(--text-secondary); }
  .now-links { margin-top: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .now-links:empty { display: none; }
  .v-word { font-size: var(--type-xl-size); line-height: var(--type-xl-line); font-weight: var(--weight-semibold); }
  .v-text { color: var(--text-secondary); max-inline-size: var(--measure); }
  .v-how { margin-top: var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); max-inline-size: var(--measure); }
  .key { display: inline-flex; align-items: center; gap: 6px; }
  .key.gap { margin-left: var(--space-3); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--text-primary); }
  .bandk { width: 14px; height: 10px; border-radius: 2px; background: var(--bg-active); box-shadow: inset 0 0 0 1px var(--line-default); }
  .sep { margin: 0 var(--space-2); color: var(--text-tertiary); }
  .t { color: var(--text-tertiary); }
  .v { color: var(--text-primary); }
  .hint { color: var(--text-secondary); }
  .scroll { overflow-x: auto; }
  .gens .lbl { white-space: normal; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .ln { display: inline-flex; gap: 6px; align-items: baseline; }
  .ln :global(svg) { flex-shrink: 0; align-self: center; color: var(--warning-solid); }
  .ln.thin { color: var(--text-primary); }
  .cap-first { display: inline-block; }
  .cap-first::first-letter { text-transform: uppercase; }
  .gens .mdl { white-space: normal; overflow-wrap: anywhere; }
  .gens tr.future td { color: var(--text-tertiary); }
  .m { font-weight: var(--weight-medium); }
  .w-gen { width: 104px; }
  .w-ds { width: 200px; }
  .w-score { width: 72px; }
  .w-map { width: 184px; }
  .ci { margin-left: var(--space-2); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .sk-page { max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6); display: grid; gap: var(--space-5); }
  .sk-head { display: grid; gap: var(--space-2); }
  .sk-grid { display: grid; grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); gap: var(--space-4); }
  @media (max-width: 1023px) {
    .top, .sk-grid { grid-template-columns: minmax(0, 1fr); }
  }
  .ph-lbl { display: none; }
  @media (max-width: 767px) {
    .ph-lbl { display: block; white-space: normal; color: var(--text-secondary); }
    .ph-lbl.thin { color: var(--warning-text); }
  }
  @media (max-width: 767px) {
    .sk-page { padding: var(--space-4); }
    .ci, .ci-h { display: none; }
    .w-gen, .w-map { width: 88px; }
  }
  @media (max-width: 1023px) {
    .top.running .side { order: -1; }
  }
`;
