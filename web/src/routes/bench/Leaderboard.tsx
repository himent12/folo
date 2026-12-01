// Benchmark leaderboard table and phone list: ranked scores, five-axis bars, shared 95% interval scale, and compare selection.
import Plus from '$icons/plus';
import Square from '$icons/square';
import Target from '$icons/target';
import Trash from '$icons/trash-2';
import { bindable, computed, css, For, signal } from 'fw';
import type { Bench, BenchCatalog, BenchEntry, LabelAgent } from '$lib/api/types';
import { AXES, AXIS_NAME, AXIS_WEIGHT, isEntryActive } from '$lib/bench/rules';
import { metric, pct, sentence } from '$lib/format';
import { href, router } from '$lib/router';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import EmptyState from '$lib/ui/EmptyState';
import Gate from '$lib/ui/Gate';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import { rowNav } from '$lib/ui/rowNav';
import StatusBadge from '$lib/ui/StatusBadge';
import { tooltip } from '$lib/ui/tooltip';
import IntervalPlot from './IntervalPlot';
import { along, bandEntry, boardOrder, COMPARE_CAP_TIP, COMPARE_MAX, COMPARE_MIN, compareHint, finished, intervalScale, overlaps, ranks, scaleTicks, stale, toggleSelection } from './leaderboard';
import ScoreAxes from './ScoreAxes';
import { contestantFacts, costFacts, coverageFacts, entryStatus, hintText, partialWhy, progressFacts, progressShare, scoreText, SPEED_HELP, STALE_HELP } from './words';

export interface LeaderboardProps {
  bench: Bench;
  entries: readonly BenchEntry[];
  catalog?: BenchCatalog;
  agents?: readonly LabelAgent[];
  selected?: string[];
  lost?: boolean;
  addWhy?: string | null;
  onadd: () => void;
  onstop: (e: BenchEntry) => void;
  ondelete: (e: BenchEntry) => void;
  oncompare?: () => void;
}

const SCORE_HELP = AXES.map((a) => `${AXIS_NAME[a]} ${pct(AXIS_WEIGHT[a], 0)}`).join(' · ');
const AXES_LABEL = `Axes: ${AXES.map((a) => AXIS_NAME[a]).join(', ')}`;
const KEY_LINE = `The bars by each score, left to right: ${AXES.map((a) => AXIS_NAME[a]).join(', ')}, each 0–1.`;

export default function Leaderboard(props: LeaderboardProps) {
  const selected = bindable(props, 'selected', [] as string[]);
  const entries = computed(() => boardOrder(props.entries, props.bench.fingerprint));
  const isStale = (e: BenchEntry) => stale(e, props.bench.fingerprint);
  const current = computed(() => entries.get().filter((e) => !isStale(e)));
  const rank = computed(() => ranks(current.get()));
  const ci = (e: BenchEntry) => e.ci95 ?? undefined;
  const scale = computed(() => intervalScale(current.get().filter(finished).map((e) => ({ id: e.id, ci: e.ci95 }))));
  const domain = computed(() => scale.get()?.domain ?? null);
  const plotWidth = signal(0);
  const ticks = computed(() => (domain.get() ? scaleTicks(domain.get()!, plotWidth.get()) : []));
  const leader = computed(() => bandEntry(current.get()));
  const band = computed(() => (leader.get() ? (ci(leader.get()!) ?? null) : null));
  const phonePicking = signal(false);
  const doneCount = computed(() => entries.get().filter(finished).length);
  const active = computed(() => entries.get().filter(isEntryActive).length);
  const toggle = (id: string) => selected.set(toggleSelection(selected.peek(), id, entries.peek()));
  const tied = (e: BenchEntry) => !!band.get() && e.id !== leader.get()?.id && !!ci(e) && overlaps(ci(e)!, band.get()!);

  const items = (e: BenchEntry): MenuItem[] => [
    ...(finished(e) ? [{ label: 'Open result', icon: Target, href: href(`/benchmarks/${props.bench.id}/entries/${e.id}`) }] : []),
    ...(isEntryActive(e) && e.status !== 'stopping' ? [{ label: 'Stop entry', icon: Square, onclick: () => props.onstop(e) }] : []),
    ...(!isEntryActive(e) ? [{ label: 'Delete entry', icon: Trash, danger: true, onclick: () => props.ondelete(e) }] : []),
  ];

  const who = (e: () => BenchEntry) => {
    const c = computed(() => contestantFacts(e(), props.agents));
    return (
      <Meta>
        {c.get().arch ? <Ident value={c.get().arch!} /> : null}
        <For each={c.get().facts} key={(f) => f}>{(f) => <span>{f()}</span>}</For>
      </Meta>
    );
  };

  const coverage = (e: () => BenchEntry) => {
    const f = computed(() => coverageFacts(e(), props.bench));
    return (
      <>
        {!finished(e()) ? (
          <NoValue label={isEntryActive(e()) ? 'not yet' : 'nothing was graded'} />
        ) : f.get().length ? (
          <Meta><For each={f.get()} key={(x) => x}>{(x) => <span>{x()}</span>}</For></Meta>
        ) : (
          <span class="faint">Complete</span>
        )}
      </>
    );
  };

  return (
    <>
      <Panel
        title="Leaderboard"
        meta={entries.get().length ? `${entries.get().length} ${entries.get().length === 1 ? 'entry' : 'entries'}` : undefined}
        pad="none"
        actions={() => (
          <InfoButton
            label="How the score is made"
            trigger={() => <>How the score is made</>}
            text="One number, 0 to 100: the weighted mean of five axes, each 0–1, over the ones that were measured."
            how={`${SCORE_HELP}. An axis that could not be measured is left out and the entry is partial, as is one that ran part of the images.`}
          />
        )}
      >
        {!entries.get().length ? (
          <EmptyState
            icon={Target}
            title="No entries yet"
            description="An entry is one contestant's run of this benchmark: a model of this server, Claude Code, Codex or Antigravity looking at the images, or any other model's predictions. The first entry fixes the plan, so look over the conditions first."
            actions={() => (
              <Gate reason={props.addWhy ?? null}>
                {(why) => <Button icon={Plus} disabled={!!why()} aria-describedby={why()} onclick={props.onadd}>Add entry</Button>}
              </Gate>
            )}
          />
        ) : (
          <>
            <div class="scroll">
              <table
                class="table tall board"
                class:picking={selected.get().length > 0}
                class:pickable={doneCount.get() >= 2}
                aria-label={`Leaderboard of ${props.bench.name}`}
                use:rowNav={{ toggle: (row: HTMLElement) => toggle(row.dataset.id ?? '') }}
              >
                <thead>
                  <tr>
                    <th class="check"><span class="sr-only">Select for comparison</span></th>
                    <th class="r rank">#</th>
                    <th class="lead">Entry</th>
                    <th class="r score">Score</th>
                    <th class="axes-col">
                      <span class="axes-key" aria-label={AXES_LABEL}>
                        <For each={AXES} key={(a) => a}>
                          {(a) => <span class="ak" use:tooltip={`${AXIS_NAME[a()]} · ${pct(AXIS_WEIGHT[a()], 0)} of the score`} aria-hidden="true">{AXIS_NAME[a()][0]}</span>}
                        </For>
                      </span>
                    </th>
                    <th class="map">
                      <span class="map-head">
                        <span class="mh-label" title="mAP50-95 on the unchanged images">mAP50-95</span>
                        <span class="mh-iv">95% interval</span>
                      </span>
                    </th>
                    <th class="hide-md ran">Graded on</th>
                    <th class="r hide-lg cost"><span use:tooltip={`Speed: ms per image for a model. ${SPEED_HELP} Cost: what an agent's calls used.`}>Speed · cost</span></th>
                    <th class="act"><span class="sr-only">Actions</span></th>
                  </tr>
                </thead>
                <tbody>
                  <For each={entries.get()} key={(e) => e.id}>
                    {(e) => {
                      const on = () => selected.get().includes(e().id);
                      const capped = () => !on() && selected.get().length >= COMPARE_MAX;
                      const done = () => finished(e());
                      const cost = computed(() => costFacts(e()));
                      return (
                        <tr class="link" class:on={on()} class:faded={!done() || isStale(e())} data-row data-id={e().id} aria-label={e().name} onclick={() => router.go(`/benchmarks/${props.bench.id}/entries/${e().id}`)}>
                          <td class="check" onclick={(ev) => ev.stopPropagation()}>
                            {done() ? (
                              <label class="hit" use:tooltip={capped() ? COMPARE_CAP_TIP : null}>
                                <input type="checkbox" checked={on()} disabled={capped()} aria-label={`Select ${e().name} for comparison`} onchange={() => toggle(e().id)} />
                              </label>
                            ) : null}
                          </td>
                          <td class="r rank num">
                            {rank.get().has(e().id) ? rank.get().get(e().id) : <NoValue label={isStale(e()) ? 'not ranked: graded on an earlier version of this benchmark' : 'not ranked'} />}
                          </td>
                          <td class="lead">
                            <a class="name" href={href(`/benchmarks/${props.bench.id}/entries/${e().id}`)} onclick={(ev) => ev.stopPropagation()} title={e().name}>{e().name}</a>{' '}
                            <span class="sub">{who(e)}</span>
                          </td>
                          {done() && e().score ? (
                            <>
                              <td class="r score">
                                <span class="score-v num">
                                  {e().score!.partial ? <span class="partial" use:tooltip={partialWhy(e(), props.bench)}>partial</span> : null}
                                  {scoreText(e().score!.total)}
                                </span>
                              </td>
                              <td class="axes-col"><ScoreAxes axes={e().score!.axes} /></td>
                              <td class="map">
                                <span class="map-cell">
                                  <span class="map-v num">{metric(e().map50_95)}</span>
                                  {isStale(e()) ? (
                                    <span class="plot stale-note" use:tooltip={STALE_HELP}>not on this scale</span>
                                  ) : domain.get() && ci(e()) ? (
                                    (() => {
                                      const off = () => scale.get()?.below.has(e().id) ?? false;
                                      return (
                                        <span
                                          class="plot"
                                          use:tooltip={`95% interval ${metric(ci(e())![0])}–${metric(ci(e())![1])}${off() ? `: below this scale, which starts at ${domain.get()![0].toFixed(2)}` : tied(e()) ? `: overlaps ${leader.get()?.name}’s, so not clearly different from it` : ''}`}
                                        >
                                          <IntervalPlot value={e().map50_95 ?? 0} ci={ci(e())!} domain={domain.get()!} band={band.get()} height={47} below={off()} />
                                        </span>
                                      );
                                    })()
                                  ) : <span class="plot" />}
                                </span>
                              </td>
                            </>
                          ) : (
                            <>
                              <td class="r score"><StatusBadge plain state={entryStatus(e())} /></td>
                              <td class="state-cell" colspan={2}>
                                {isEntryActive(e()) ? (
                                  (() => {
                                    const p = computed(() => progressFacts(e(), props.catalog));
                                    return (
                                      <span class="prog">
                                        {e().status === 'running' ? <Progress value={progressShare(e())} size="xs" tone={props.lost ? 'neutral' : 'accent'} label={`${e().name} progress`} /> : null}
                                        <span class="prog-text">
                                          <Meta line>
                                            <span>{p.get().where}</span>
                                            {p.get().pct && e().status === 'running' ? <span class="num">{p.get().pct}</span> : null}
                                          </Meta>
                                        </span>
                                      </span>
                                    );
                                  })()
                                ) : e().status === 'failed' ? (
                                  <span class="fail">
                                    <span class="fail-why"><CodeText text={sentence(e().error ?? 'The entry failed.')} /></span>
                                    {hintText(e().hint) ? <span class="fail-hint"><CodeText text={hintText(e().hint)!} /></span> : null}
                                  </span>
                                ) : <span class="faint">Stopped before the end: nothing was scored.</span>}
                              </td>
                            </>
                          )}
                          <td class="hide-md ran">{coverage(e)}</td>
                          <td class="r hide-lg cost">
                            {cost.get() && done() ? (
                              <><span class="num" use:tooltip={e().speed ? SPEED_HELP : null}>{cost.get()!.value}</span><span class="sub">{cost.get()!.sub}</span></>
                            ) : e().contestant.kind === 'external' && done() ? (
                              <NoValue label="not measured for an external model" />
                            ) : <NoValue label={isEntryActive(e()) ? 'not yet' : 'unavailable'} />}
                          </td>
                          <td class="act" onclick={(ev) => ev.stopPropagation()}>
                            <Menu label={`Actions for ${e().name}`} items={items(e())} variant="ghost" fixed />
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
                {domain.get() ? (
                  <tfoot>
                    <tr class="axis-row" aria-hidden="true">
                      <td class="check" /><td class="rank" /><td class="lead" /><td class="score" /><td class="axes-col" />
                      <td class="map">
                        <span class="map-cell">
                          <span />
                          <span class="ticks" bind:clientWidth={plotWidth}>
                            <For each={ticks.get()} key={(t) => t}>
                              {(t) => <span class="tk num" style:left={`${(along(domain.get()!, t()) * 100).toFixed(2)}%`}>{t().toFixed(2)}</span>}
                            </For>
                          </span>
                        </span>
                      </td>
                      <td class="hide-md ran" /><td class="hide-lg cost" /><td class="act" />
                    </tr>
                  </tfoot>
                ) : null}
              </table>
            </div>
            {doneCount.get() >= 2 ? (
              <div class="phone-pick">
                {phonePicking.get() ? (
                  <>
                    <span class="pick-why" data-gate-why>{compareHint(selected.get().length)}</span>
                    <Button size="sm" variant="ghost" onclick={() => (phonePicking.set(false), selected.set([]))}>Cancel</Button>
                    <Button size="sm" variant={selected.get().length >= COMPARE_MIN ? 'primary' : 'secondary'} disabled={selected.get().length < COMPARE_MIN} onclick={() => props.oncompare?.()}>Compare</Button>
                  </>
                ) : (
                  <>
                    <span class="pick-why">Pick 2–4 finished entries to compare them</span>
                    <Button size="sm" onclick={() => phonePicking.set(true)}>Select</Button>
                  </>
                )}
              </div>
            ) : null}
            <ul class="rows" class:picking={phonePicking.get()} aria-label={`Leaderboard of ${props.bench.name}`}>
              <For each={entries.get()} key={(e) => e.id}>
                {(e) => {
                  const done = () => finished(e());
                  const f = computed(() => coverageFacts(e(), props.bench));
                  const on = () => selected.get().includes(e().id);
                  const capped = () => !on() && selected.get().length >= COMPARE_MAX;
                  return (
                    <li class:faded={!done() || isStale(e())} class:on={phonePicking.get() && on()}>
                      {phonePicking.get() && done() ? (
                        <label class="m-check" use:tooltip={capped() ? COMPARE_CAP_TIP : null}>
                          <input type="checkbox" checked={on()} disabled={capped()} aria-label={`Select ${e().name} for comparison`} onchange={() => toggle(e().id)} />
                        </label>
                      ) : null}
                      <a href={href(`/benchmarks/${props.bench.id}/entries/${e().id}`)}>
                        <span class="m-rank num">{rank.get().get(e().id) ?? ''}</span>
                        <span class="m-main">
                          <span class="name truncate">{e().name}</span>
                          <span class="m-meta">{who(e)}</span>
                          {done() && f.get().length ? (
                            <span class="m-meta"><Meta><For each={f.get()} key={(x) => x}>{(x) => <span>{x()}</span>}</For></Meta></span>
                          ) : null}
                          {isEntryActive(e()) ? (
                            <span class="m-meta">
                              <Meta>
                                <span>{progressFacts(e(), props.catalog).where}</span>
                                {e().status === 'running' ? <span class="num">{progressFacts(e(), props.catalog).pct}</span> : null}
                              </Meta>
                            </span>
                          ) : null}
                          {e().status === 'failed' ? <span class="m-cause" data-fact><CodeText text={sentence(e().error ?? 'The entry failed.')} /></span> : null}
                        </span>
                        <span class="m-side">
                          {done() && e().score ? (
                            <>
                              <span class="num m-score">
                                {e().score!.partial ? <span class="m-partial">partial</span> : null}
                                {scoreText(e().score!.total)}
                              </span>
                              <ScoreAxes axes={e().score!.axes} />
                            </>
                          ) : <StatusBadge plain state={entryStatus(e())} />}
                        </span>
                      </a>
                      {e().status === 'running' ? <span class="m-prog" aria-hidden="true" style:transform={`scaleX(${progressShare(e())})`} /> : null}
                    </li>
                  );
                }}
              </For>
            </ul>
          </>
        )}
      </Panel>
      {entries.get().length ? (
        <>
          <p class="list-foot num">
            <Meta>
              <span>{entries.get().length} {entries.get().length === 1 ? 'entry' : 'entries'}</span>{' '}
              {active.get() ? <span>{active.get()} running or waiting</span> : null}{' '}
              {band.get() && leader.get() ? (
                <span class="wide-only">
                  {leader.get()!.score?.partial ? 'the band is the leading entry’s 95% interval (partial: no entry is complete yet)' : 'the band is the leading complete entry’s 95% interval'}
                  : an interval that overlaps it is not clearly different
                </span>
              ) : null}{' '}
              {scale.get()?.below.size ? <span class="wide-only">◂ marks an interval below the scale</span> : null}{' '}
              {doneCount.get() >= 2 ? <span class="tablet-only" data-gate-why>{compareHint(selected.get().length)}</span> : null}
            </Meta>
          </p>{' '}
          <p class="list-foot key-line">{KEY_LINE}</p>
        </>
      ) : null}
    </>
  );
}

css`
  .scroll { overflow-x: auto; }
  .board .check { position: relative; width: 32px; min-width: 32px; padding: 0; }
  .board :is(th, td).rank { width: 32px; padding-left: 0; padding-right: var(--space-2); color: var(--text-tertiary); }
  .board th.score { width: 96px; }
  .board .axes-col { width: 80px; }
  .board th.map { width: 188px; }
  .board th.ran { width: 148px; }
  .board td.ran { white-space: normal; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .board td.map { height: 48px; padding-top: 0; padding-bottom: 0; }
  .board th.cost { width: 100px; }
  .board .act { width: 40px; padding: 0 var(--space-2) 0 0; text-align: right; }
  .board td.lead { max-width: 0; }
  .name { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .board tr.faded .name { color: var(--text-secondary); }
  .hit { position: absolute; inset: 0; display: flex; align-items: center; padding-left: var(--space-3); cursor: pointer; }
  .hit:has(> input:disabled), .m-check:has(> input:disabled) { cursor: not-allowed; }
  input[type='checkbox'] { width: 14px; height: 14px; margin: 0; accent-color: var(--text-primary); cursor: pointer; }
  input[type='checkbox']:disabled { cursor: not-allowed; pointer-events: none; }
  .board .check input { opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  .board tbody tr:is(:hover, :focus-within, .on) .check input, .board:is(.picking, .pickable) .check input, .board .check input:focus-visible { opacity: 1; }
  @media (pointer: coarse) {
    .board .check { width: 44px; }
    .board .check input { opacity: 1; width: 20px; height: 20px; }
  }
  .score-v { font-size: var(--type-lg-size); line-height: var(--type-lg-line); font-weight: var(--weight-semibold); }
  .partial { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .map-head { display: grid; grid-template-columns: 64px minmax(0, 1fr); align-items: center; gap: var(--space-3); }
  .mh-label { text-align: right; }
  .mh-iv { font-weight: var(--weight-regular); }
  .axes-key { display: inline-flex; gap: 4px; }
  .ak { width: 10px; text-align: center; font-size: var(--type-sm-size); cursor: default; }
  .board tfoot td { height: 24px; padding-top: 0; padding-bottom: 0; border-top: 0; }
  .ticks { position: relative; display: block; height: 16px; }
  .tk {
    position: absolute; top: 0; transform: translateX(-50%); color: var(--chart-label);
    /* small: chart tick */
    font-size: var(--type-xs-size);
  }
  .phone-pick { display: none; }
  .list-foot.key-line { margin-top: calc(var(--space-1) - var(--space-5)); }
  .m-check { display: none; }
  .map-cell { display: grid; grid-template-columns: 64px minmax(0, 1fr); align-items: center; gap: var(--space-3); height: 100%; }
  .stale-note { align-self: center; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); white-space: normal; }
  .map-v { text-align: right; color: var(--text-secondary); }
  .plot { display: block; align-self: stretch; min-width: 0; }
  .ran, .cost { color: var(--text-secondary); }
  .state-cell { max-width: 0; }
  .prog { display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px; }
  .prog-text { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .fail { display: grid; white-space: normal; }
  .fail-why { color: var(--text-secondary); }
  .fail-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .rows { display: none; }
  @media (max-width: 1279px) {
    .wide-only { display: none; }
  }
  .tablet-only { display: none; }
  @media (min-width: 768px) and (max-width: 1023px) {
    .tablet-only { display: inline; }
  }
  @media (max-width: 767px) {
    .phone-pick { display: flex; align-items: center; gap: var(--space-2); min-height: 52px; padding: var(--space-2) var(--space-4); border-top: 1px solid var(--line-subtle); }
    .pick-why { flex: 1; min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .rows.picking .m-check { position: absolute; left: var(--space-1); top: 0; bottom: 0; z-index: 1; display: grid; place-items: center; width: 44px; }
    .rows.picking li > a { padding-left: calc(var(--space-4) + 36px); }
    .m-check input { width: 20px; height: 20px; opacity: 1; }
    .rows li.on { background: var(--bg-active); box-shadow: var(--select-bar); }
  }
  @media (max-width: 767px) {
    .scroll { display: none; }
    .rows { display: block; }
    .rows li { position: relative; }
    .rows li + li { border-top: 1px solid var(--line-subtle); }
    .rows a { display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
    .rows a:active { background: var(--bg-hover); }
    .m-rank { flex-shrink: 0; width: 16px; align-self: flex-start; padding-top: 2px; color: var(--text-tertiary); text-align: right; }
    .m-main { flex: 1; min-width: 0; display: grid; gap: 2px; }
    .rows .name { font-weight: var(--weight-medium); }
    .rows li.faded .name { color: var(--text-secondary); }
    .m-meta, .m-cause { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
    .m-cause { color: var(--text-secondary); }
    .m-side { flex-shrink: 0; display: grid; justify-items: end; gap: 4px; }
    .m-score { font-size: var(--type-lg-size); line-height: var(--type-lg-line); font-weight: var(--weight-semibold); }
    .m-partial { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
    .m-prog { position: absolute; left: 0; right: 0; bottom: -1px; height: 2px; transform-origin: left; background: var(--accent-line); }
  }
`;
