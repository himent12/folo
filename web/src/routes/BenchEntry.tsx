/** Benchmark entry detail screen (`#/benchmarks/{id}/entries/{entryId}`): sticky JumpNav, score, axis sections, live progress, and stop/delete actions. */
import ArrowLeft from '$icons/arrow-left';
import Box from '$icons/box';
import ChevronRight from '$icons/chevron-right';
import CircleSlash from '$icons/circle-slash';
import Copy from '$icons/copy';
import RotateCcw from '$icons/rotate-ccw';
import Square from '$icons/square';
import Target from '$icons/target';
import Trash from '$icons/trash-2';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, effect, For, Index, MediaQuery, signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { BenchEntry, BenchLoop } from '$lib/api/types';
import { isEntryActive } from '$lib/bench/rules';
import { media } from '$lib/design/tokens';
import { ago, date, num, sentence, usd } from '$lib/format';
import { AGENT_NAME } from '$lib/label';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { setCrumbs } from '$lib/shell/crumbs';
import { copyText, pageCommands, type PageCommand } from '$lib/shell/pageCommands';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import { fadeScroll } from '$lib/ui/fadeScroll';
import Ident from '$lib/ui/Ident';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';
import { ranks, stale } from './bench/charts';
import { BenchPageShell, ConfirmDialog, useBenchLive, useConfirmAction } from './bench/dialogForm';
import ImagesSection from './bench/entry/ImagesSection';
import { AccuracySection, CalibrationSection, LocalizationSection, RobustnessSection, RunningPanel, ScoreSection, SelfLabelSection } from './bench/entry/Sections';
import NewLoopDialog from './bench/NewLoopDialog';
import { axisWhyNot, costFacts, coverageFacts, entryStatus, hintText, scoreText, SPEED_HELP, teacherEligibility } from './bench/words';
import { modelLabel } from './label/words';
import Callout from './run/Callout';
import { tickingNow } from './runs/when';
import { SCROLL_KEYS, sectionAt } from './settings/spy';

const SECTIONS = [
  { id: 'score', label: 'Score' }, { id: 'accuracy', label: 'Accuracy' }, { id: 'robustness', label: 'Robustness' },
  { id: 'calibration', label: 'Calibration' }, { id: 'self-labeling', label: 'Self-labeling' },
  { id: 'localization', label: 'Localization' }, { id: 'images', label: 'Images' },
];
const SK_JUMP = [56, 72, 88, 80, 96, 88, 56], SK_ROWS = [0, 1, 2, 3, 4], SK_SECTIONS = [420, 520, 360];
type ModelContestant = Extract<BenchEntry['contestant'], { kind: 'model' }>;
type AgentContestant = Extract<BenchEntry['contestant'], { kind: 'agent' }>;

function JumpNav(props: { sections: { id: string; label: string }[]; label: string }) {
  const current = signal<string | undefined>(undefined), el = signal<HTMLElement>();
  let chosen: string | null = null, spy = () => {};
  effect(() => {
    const list = props.sections;
    let raf = 0;
    const update = () => {
      raf = 0;
      if (chosen) { current.set(chosen); return; }
      const line = el.peek()?.getBoundingClientRect().bottom ?? 100;
      const tops = list.flatMap((x) => { const s = document.getElementById(x.id); return s ? [{ id: x.id, top: s.getBoundingClientRect().top }] : []; });
      current.set(sectionAt(tops, line + 24));
    };
    spy = update;
    const onscroll = () => { if (!raf) raf = requestAnimationFrame(update); };
    const release = () => { if (chosen !== null) { chosen = null; onscroll(); } };
    const onkey = (e: KeyboardEvent) => { if (SCROLL_KEYS.has(e.key) && !(e.target as HTMLElement | null)?.closest('input, textarea, select, [role=slider], [role=radiogroup], [role=group], [role=grid]')) release(); };
    const onpointer = (e: PointerEvent) => e.target === document.documentElement && release();
    update();
    window.addEventListener('scroll', onscroll, { passive: true });
    window.addEventListener('resize', onscroll);
    window.addEventListener('wheel', release, { passive: true });
    window.addEventListener('touchmove', release, { passive: true });
    window.addEventListener('keydown', onkey);
    window.addEventListener('pointerdown', onpointer);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('scroll', onscroll);
      window.removeEventListener('resize', onscroll);
      window.removeEventListener('wheel', release);
      window.removeEventListener('touchmove', release);
      window.removeEventListener('keydown', onkey);
      window.removeEventListener('pointerdown', onpointer);
    };
  });
  function reveal(on?: HTMLElement | null) {
    const nav = el.get();
    if (!nav || !on) return;
    const left = on.offsetLeft - nav.offsetLeft;
    if (left - 48 < nav.scrollLeft || left + on.offsetWidth + 48 > nav.scrollLeft + nav.clientWidth)
      nav.scrollTo({ left: Math.max(0, left - (nav.clientWidth - on.offsetWidth) / 2), behavior: 'instant' });
  }
  effect(() => {
    void current.get();
    reveal(el.get()?.querySelector<HTMLElement>('a.on'));
  });
  function goTo(id: string, keyboard: boolean) {
    chosen = id; current.set(id);
    const target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ block: 'start' });
    const heading = target.querySelector<HTMLElement>('h2, h3') ?? target;
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true, ...(keyboard ? {} : { focusVisible: false }) });
    spy();
  }
  return (
    <div class="jump-bar" data-tip-chrome>
      <nav class="jump" aria-label={props.label} data-scrolls use:fadeScroll ref={el}>
        <For each={props.sections} key={(s) => s.id}>
          {(s) => <a href={`#${s().id}`} class:on={current.get() === s().id} aria-current={current.get() === s().id ? 'location' : undefined} onfocus={(e) => reveal(e.currentTarget)} onclick={(e) => { e.preventDefault(); goTo(s().id, e.detail === 0); }}>{s().label}</a>}
        </For>
      </nav>
      <button class="jump-more prev" aria-label="Earlier sections" onclick={() => el.get()?.scrollBy({ left: -200 })}><ChevronRight size={16} strokeWidth={1.75} /></button>
      <button class="jump-more next" aria-label="Later sections" onclick={() => el.get()?.scrollBy({ left: 200 })}><ChevronRight size={16} strokeWidth={1.75} /></button>
    </div>
  );
}

export default function BenchEntryPage() {
  const clock = tickingNow(), phone = new MediaQuery(media.phone, false);
  const id = computed(() => router.route.params.id ?? ''), entryId = computed(() => router.route.params.entryId ?? '');
  const { live, unsupported, whenBench } = useBenchLive(() => id.get());
  const catalog = whenBench((s) => hub.api.benchCatalog(s));
  const agents = whenBench((s) => hub.api.labelAgents(s), { labelOnly: true });
  const models = whenBench((s) => hub.api.models(s));
  const datasets = whenBench((s) => hub.api.datasets(s));
  const jobs = whenBench((s) => hub.api.labelJobs(s), { labelOnly: true });
  const bench = computed(() => live.bench), entry = computed(() => live.entries.find((e) => e.id === entryId.get()));
  const done = computed(() => entry.get()?.status === 'done');
  const result = new Resource((s) => (done.get() ? hub.api.benchResult(id.get(), entryId.get(), s) : Promise.resolve(undefined)));

  effect(() => setCrumbs({ label: 'Benchmarks', path: '/benchmarks' }, { label: bench.get()?.name ?? id.get(), path: `/benchmarks/${id.get()}` }, { label: entry.get()?.name ?? entryId.get() }));

  const model = computed(() => { const e = entry.get(); return e?.contestant.kind === 'model' ? models.data?.find((m) => m.id === (e.contestant as ModelContestant).model_id) : undefined; });
  const rank = computed(() => {
    const e = entry.get();
    if (!e || !done.get()) return null;
    const r = ranks(live.entries.filter((x) => !stale(x, bench.get()?.fingerprint ?? x.fingerprint))), at = r.get(e.id);
    return at ? { at, of: r.size } : null;
  });
  const ahead = computed(() => {
    const e = entry.get();
    return e?.status === 'queued' ? live.entries.filter((x) => x.contestant.kind === 'model' && x.id !== e.id && isEntryActive(x) && (x.status !== 'queued' || x.created < e.created)) : [];
  });

  const loopOpen = signal(false);
  const loop = computed(() => {
    const e = entry.get(), b = bench.get(), m = model.get();
    if (!e || !b || e.contestant.kind !== 'model') return null;
    if (models.data && !m) return { why: 'Its model is no longer on this server, so it cannot teach.', start: () => {} };
    if (!m) return { why: 'Loading models', start: () => {} };
    const el = teacherEligibility(m, b);
    return { why: el.ok ? null : `${el.why}, so it cannot teach on this benchmark.`, start: () => loopOpen.set(true) };
  });
  function loopStarted(l: BenchLoop) {
    live.putLoop(l, live.mark());
    toast.success(`Loop ${l.name} started`, 'Its first student trains on this model’s labels.', { label: 'Open loop', run: () => router.go(`/benchmarks/${id.peek()}/loops/${l.id}`) });
  }

  const ctx = () => `${id.peek()}:${entryId.peek()}`;
  const stopAct = useConfirmAction(false, ctx);
  const removeAct = useConfirmAction(false, ctx);
  effect(() => { void [id.get(), entryId.get(), hub.epoch]; stopAct.reset(); removeAct.reset(); });

  const stop = () => {
    const e = entry.peek();
    if (!e) return;
    const bid = id.peek(), mark = live.mark();
    void stopAct.run({
      errTitle: 'Could not stop the entry', checkPath: true, isOpen: () => stopAct.open.peek(),
      task: async () => {
        const stopped = await hub.api.stopBenchEntry(bid, e.id);
        return (same) => { if (same) { live.putEntry(stopped, mark); stopAct.open.set(false); } };
      },
    });
  };
  const remove = () => {
    const e = entry.peek();
    if (!e) return;
    const bid = id.peek();
    void removeAct.run({
      errTitle: 'Could not delete the entry', checkPath: true, isOpen: () => removeAct.open.peek(),
      task: async () => {
        await hub.api.deleteBenchEntry(bid, e.id);
        return (same, startPath) => {
          if (same) { live.dropEntry(e.id); removeAct.open.set(false); }
          toast.success(`Deleted ${e.name}`, 'Its result is gone from the leaderboard. The model and its files were not touched.');
          if (same && router.location.path === startPath) router.go(`/benchmarks/${bid}`, { replace: true });
        };
      },
    });
  };

  const menu = computed((): MenuItem[] => {
    const e = entry.get();
    if (!e) return [];
    const m = model.get();
    return [
      ...(m ? [{ label: 'Open model', icon: Box, href: href(`/models/${m.id}`) }] : []),
      { label: 'Copy entry id', icon: Copy, onclick: () => void copyText(e.id, 'entry id') },
      ...(isEntryActive(e) && e.status !== 'stopping' ? [{ label: 'Stop entry', icon: Square, danger: true, onclick: () => stopAct.open.set(true) }] : []),
      ...(!isEntryActive(e) ? [{ label: 'Delete entry', icon: Trash, danger: true, onclick: () => removeAct.open.set(true) }] : []),
    ];
  });
  pageCommands((): PageCommand[] => {
    const e = entry.get();
    if (!e) return [];
    const l = loop.get();
    return [
      { id: 'bench-entry-board', label: 'Back to the leaderboard', icon: ArrowLeft, run: () => router.go(`/benchmarks/${id.peek()}`) },
      ...(l && !l.why ? [{ id: 'bench-entry-loop', label: `Start a loop with ${e.name} as teacher`, icon: RotateCcw, run: l.start }] : []),
      ...(isEntryActive(e) && e.status !== 'stopping' ? [{ id: 'bench-entry-stop', label: `Stop entry ${e.name}`, icon: Square, run: () => stopAct.open.set(true) }] : []),
    ];
  });

  const en = () => entry.get()!, b = () => bench.get()!, r = () => result.data!;
  const facts = computed(() => (entry.get() && bench.get() ? coverageFacts(entry.get()!, bench.get()!) : []));
  const cost = computed(() => (entry.get() ? costFacts(entry.get()!) : null));

  const who = (e: () => BenchEntry) => {
    const c = () => e().contestant, mc = () => c() as ModelContestant, ac = () => c() as AgentContestant;
    return (
      <>
        {c().kind === 'model' ? (
          <>
            {model.get() ? <Ident value={mc().arch} href={href(`/models/${model.get()!.id}`)} title={`Open ${model.get()!.name}`} /> : <span title={models.data ? 'The model is no longer on this server' : undefined}><Ident value={mc().arch} /></span>}
            <span class="num">{num(mc().params / 1e6, 2)}M params</span>
            <span class="num">{mc().imgsz} px</span>
            {models.data && !model.get() ? <span>model deleted since</span> : null}
          </>
        ) : c().kind === 'agent' ? (
          <><span>{AGENT_NAME[ac().agent]}</span><span>{modelLabel(ac().model, agents.data?.find((a) => a.id === ac().agent))}</span><span>{ac().effort} effort</span></>
        ) : <><span>External</span>{e().scored ? <span>with confidences</span> : null}</>}
      </>
    );
  };

  return (
    <BenchPageShell
      unsupported={unsupported.get()} live={live} title="Entry" errorTitle="Could not load this entry" loadingLabel="Loading entry"
      skeleton={() => (
        <>
          <div class="sk-head"><Skeleton w="min(240px, 60%)" h="24px" /><Skeleton w="min(560px, 90%)" h="14px" /></div>
          <div class="sk-jump"><Index each={SK_JUMP}>{(w) => <Skeleton w={`${w()}px`} h="14px" />}</Index></div>
          <div class="sk-panel">
            <div class="sk-title"><Skeleton w="64px" h="14px" /></div>
            <div class="sk-score"><div class="sk-hero"><Skeleton w="120px" h="36px" /><Skeleton w="160px" h="12px" /></div><div class="sk-rows"><Index each={SK_ROWS}>{() => <Skeleton h="16px" />}</Index></div></div>
          </div>
        </>
      )}
    >
      {() => (
        <>
          {!entry.get() ? (
            <Page title="Entry" actions={() => <Button icon={ArrowLeft} href={href(`/benchmarks/${b().id}`)}>Leaderboard</Button>}>
              <EmptyState icon={Target} title="Entry not found" description={`${b().name} has no entry ${entryId.get()}: it may have been deleted.`} />
            </Page>
          ) : (
            <>
              <Page
                title={en().name} inlineActions
                sub={() => (
                  <Meta>
                    <span><StatusBadge plain state={entryStatus(en())} /></span>
                    {who(en)}
                    <For each={facts.get()} key={(x) => x}>{(x) => <span>{x()}</span>}</For>
                    {cost.get() && done.get() ? (en().speed ? <span class="num" use:tooltip={`${en().speed!.device}: ${SPEED_HELP}`}>{cost.get()!.value} per image</span> : <span class="num" title={cost.get()!.sub}>{cost.get()!.value}</span>) : null}
                    <span class="faint" title={date(en().created)}>added {ago(en().created, clock.get())}</span>
                  </Meta>
                )}
                subPhone={() => <span class="num">{entryStatus(en()).label}{en().score ? <>{' '}· score {scoreText(en().score!.total)}{en().score!.partial ? <>, partial</> : null}</> : null}</span>}
                actions={() => (<>{!phone.current ? <Button icon={ArrowLeft} href={href(`/benchmarks/${b().id}`)}>Leaderboard</Button> : null}<Menu label="More entry actions" items={menu.get()} /></>)}
              >
                {done.get() && bench.get() && stale(en(), b().fingerprint) ? (
                  <Callout tone="warning" icon={TriangleAlert} title="Graded on an earlier version of this benchmark" role="note">
                    Its fingerprint is not the benchmark’s (the engine that grades has changed since), so its numbers do not compare with the current entries. Run it again to compare.
                  </Callout>
                ) : null}
                {done.get() && en().score ? (
                  <>
                    <JumpNav sections={SECTIONS} label={`Sections of ${en().name}'s result`} />
                    <div class="sections">
                      <ScoreSection entry={en()} bench={b()} result={result.data} rank={rank.get()} />
                      {result.data ? (
                        <>
                          <AccuracySection result={r()} entry={en()} bench={b()} />
                          {r().robustness ? <RobustnessSection result={r()} entry={en()} bench={b()} catalog={catalog.data} /> : (
                            <Panel title="Robustness" meta="accuracy kept under each condition" id="robustness">
                              <div class="none">
                                <p class="n-title">Not measured</p>
                                <p class="n-why">
                                  {axisWhyNot('robustness', en(), b())}{' '}
                                  {b().plan.conditions.length ? (en().contestant.kind === 'external' ? 'Send its predictions under the plan’s conditions as well (every image at every planned severity) to have this axis.' : `Add the entry again with “Run the plan’s conditions” on: ${b().plan.conditions.length} conditions, each image again at every severity.`) : null}
                                </p>
                                <Button size="sm" href={href(`/benchmarks/${b().id}?tab=conditions`)}>See the conditions</Button>
                              </div>
                            </Panel>
                          )}
                          <CalibrationSection result={r()} entry={en()} bench={b()} />
                          <SelfLabelSection result={r()} entry={en()} loop={loop.get()} />
                          <LocalizationSection result={r()} />
                          <ImagesSection bench={b()} entry={en()} accuracy={r().accuracy} />
                        </>
                      ) : result.error ? <ErrorState error={result.error} title="Could not load the result" retry={() => result.refresh()} /> : <Index each={SK_SECTIONS}>{(h) => <Skeleton h={`${h()}px`} r="var(--radius-lg)" />}</Index>}
                    </div>
                  </>
                ) : isEntryActive(en()) ? (
                  <RunningPanel entry={en()} bench={b()} catalog={catalog.data} lost={live.lost !== null} ahead={ahead.get()} />
                ) : (
                  <>
                    <Callout
                      tone={en().status === 'failed' ? 'danger' : 'neutral'} icon={en().status === 'failed' ? TriangleAlert : CircleSlash}
                      title={en().status === 'failed' ? 'It failed: nothing was scored' : 'Stopped before the end: nothing was scored'}
                      role={en().status === 'failed' ? 'alert' : 'note'}
                      actions={() => <Button href={href(`/benchmarks/${b().id}?add=${en().contestant.kind}`)}>Add it again</Button>}
                    >
                      {en().status === 'failed' ? <><CodeText text={sentence(en().error ?? 'The entry failed.')} />{hintText(en().hint) ? <>{' '}<CodeText text={hintText(en().hint)!} /></> : null}</> : 'A stopped entry keeps nothing of what it ran. Add it again to grade it.'}
                    </Callout>
                    <Panel title="What it was asked to run">
                      <dl class="facts">
                        <div><dt>Images</dt><dd class="num">{num(en().images)} of {num(bench.get()?.images ?? en().images)}</dd></div>
                        <div><dt>Conditions</dt><dd>{!bench.get()?.plan.conditions.length ? 'None in the plan' : en().conditions ? `All ${bench.get()!.plan.conditions.length} of the plan` : 'Unchanged images only'}</dd></div>
                        <div><dt>Got through</dt><dd class="num">{num(en().progress.done)} of {num(en().progress.total)} {en().contestant.kind === 'external' ? 'records' : 'image passes'}</dd></div>
                        {en().usage ? <div><dt>Calls</dt><dd class="num">{num(en().usage!.calls)}{en().usage!.cost_usd !== null ? <>{' '}· {usd(en().usage!.cost_usd!)}</> : null}</dd></div> : null}
                        <div><dt>Added</dt><dd title={date(en().created)}>{ago(en().created, clock.get())}</dd></div>
                        {en().finished ? <div><dt>Ended</dt><dd title={date(en().finished!)}>{ago(en().finished!, clock.get())}</dd></div> : null}
                      </dl>
                    </Panel>
                  </>
                )}
              </Page>
              <NewLoopDialog bind:open={loopOpen} bench={b()} models={models.data} datasets={datasets.data} jobs={jobs.data} entries={live.entries} teacher={model.get()?.id ?? null} onstarted={loopStarted} />
              <ConfirmDialog open={stopAct.open.get()} busy={stopAct.busy.get()} status={stopAct.status} title={`Stop ${en().name}?`} description="It ends what is in flight. A stopped entry has no score: what it ran so far is not kept." cancelLabel="Keep running" confirmLabel="Stop entry" icon={Square} onClose={() => stopAct.open.set(false)} onConfirm={stop} />
              <ConfirmDialog open={removeAct.open.get()} busy={removeAct.busy.get()} status={removeAct.status} title={`Delete ${en().name}?`} description="Removes the entry and its result from the leaderboard. The model, its files and the benchmark's images are not touched." confirmLabel="Delete entry" icon={Trash} onClose={() => removeAct.open.set(false)} onConfirm={remove} />
            </>
          )}
        </>
      )}
    </BenchPageShell>
  );
}

css`
  .jump-bar { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); margin: calc(-1 * var(--space-2)) calc(-1 * var(--space-6)) 0; background: var(--bg-app); border-bottom: 1px solid var(--line-subtle); }
  .jump { display: flex; align-items: stretch; gap: var(--space-4); height: 44px; padding: 0 var(--space-6); overflow-x: auto; scrollbar-width: none; }
  .jump::-webkit-scrollbar { display: none; }
  .jump:global([data-fade='end']) { mask-image: linear-gradient(to right, #000 calc(100% - 80px), transparent calc(100% - 32px)); }
  .jump:global([data-fade='start']) { mask-image: linear-gradient(to left, #000 calc(100% - 64px), transparent calc(100% - 36px)); }
  .jump:global([data-fade='both']) { mask-image: linear-gradient(to right, transparent 36px, #000 64px, #000 calc(100% - 64px), transparent calc(100% - 36px)); }
  .jump-more { position: absolute; inset-block: 0; width: 44px; display: none; place-items: center; color: var(--text-secondary); }
  .jump-more.prev { left: 0; transform: rotate(180deg); }
  .jump-more.next { right: 0; }
  .jump:global([data-fade='start']) ~ .prev, .jump:global([data-fade='end']) ~ .next,
  .jump:global([data-fade='both']) ~ .jump-more { display: grid; }
  .jump a { position: relative; flex-shrink: 0; display: flex; align-items: center; height: 100%; color: var(--text-secondary); font-weight: var(--weight-medium); white-space: nowrap; transition: color var(--dur-fast) var(--ease-standard); }
  .jump a::after { content: ''; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; border-radius: 2px 2px 0 0; background: var(--text-primary); transform: scaleX(0); transition: transform var(--dur-base) var(--ease-out); }
  .jump a.on { color: var(--text-primary); }
  .jump a.on::after { transform: scaleX(1); }
  @media (hover: hover) { .jump a:hover { color: var(--text-primary); } }
  .sections { display: grid; gap: var(--space-4); min-width: 0; }
  .sections :global(:is(#score, #accuracy, #robustness, #calibration, #self-labeling, #localization, #images)) { scroll-margin-top: calc(44px + var(--space-1)); }
  @media (pointer: coarse) {
    .jump { height: 52px; }
    .sections :global(:is(#score, #accuracy, #robustness, #calibration, #self-labeling, #localization, #images)) { scroll-margin-top: calc(52px + var(--space-1)); }
  }
  .facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: var(--space-3) var(--space-6); }
  .facts div { display: grid; gap: 2px; }
  .facts dt { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .none { display: grid; justify-items: start; gap: var(--space-2); }
  .n-title { font-weight: var(--weight-medium); }
  .n-why { color: var(--text-secondary); max-inline-size: var(--measure-dialog); }
  .sk-head { display: grid; gap: var(--space-2); }
  .sk-jump { display: flex; align-items: center; gap: var(--space-5); height: 44px; border-bottom: 1px solid var(--line-subtle); }
  .sk-panel { border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .sk-title { display: flex; align-items: center; height: 40px; padding: 0 var(--space-4); }
  .sk-score { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 9fr); gap: var(--space-8); padding: 0 var(--space-4) var(--space-4); }
  .sk-hero, .sk-rows { display: grid; gap: var(--space-4); align-content: start; }
  @media (max-width: 1023px) { .sk-score { grid-template-columns: minmax(0, 1fr); } }
  @media (max-width: 767px) {
    .jump-bar { margin-inline: calc(-1 * var(--space-4)); }
    .jump { padding: 0 var(--space-4); }
    .sk-jump { overflow: hidden; }
  }
`;
