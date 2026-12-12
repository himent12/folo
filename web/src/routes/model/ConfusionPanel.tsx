// Confusion matrix panel with ranked confusions/misses rail and phone list-first exploration.
import ArrowLeft from '$icons/arrow-left';
import ChevronDown from '$icons/chevron-down';
import { bindable, computed, css, For, signal, tick, type MediaQuery } from 'fw';
import { reduceConfusion, type Evaluation } from '$lib/api/evaluation';
import type { Resource } from '$lib/api/resource';
import type { Model, ModelEval } from '$lib/api/types';
import ConfusionMatrix, { type ConfusionMatrixApi } from '$lib/charts/ConfusionMatrix';
import { sharePct } from '$lib/charts/confusionInk';
import { classInk } from '$lib/design/classInk';
import { matrixCounted, matrixVsPr, type EvalSource } from '$lib/evaluated';
import { num } from '$lib/format';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import type { ModelSection } from '../Model';
import { cmIndex, prContext, rankConfusions, type ConfusionEntry } from './helpers';

export interface ConfusionPanelProps {
  m: Model;
  ev: Evaluation | null;
  source: EvalSource;
  phone: MediaQuery;
  section?: ModelSection;
  evaluation: Resource<ModelEval>;
}

const CM_MAX = 12;
const RANK_MAX = 5;

export default function ConfusionPanel(props: ConfusionPanelProps) {
  const section = bindable(props, 'section');
  const phone = () => props.phone.current;
  const matrixLine = computed(() => (props.ev ? matrixCounted(props.source, props.ev.images, props.ev.matrixAt) : ''));
  const matrixHow = computed(() => (props.ev ? matrixVsPr(props.ev.matrixAt, prContext(props.ev, false)) : ''));
  const matrixAtMeta = computed(() => (props.ev?.matrixAt ? `conf ${props.ev.matrixAt.conf.toFixed(2)} · IoU ${props.ev.matrixAt.iou.toFixed(2)}` : null));

  const fromRank = signal<ConfusionEntry | null>(null);
  const cm = computed(() => {
    const { m, ev } = props;
    if (!m || !ev) return null;
    const full = { classes: m.classes, ids: undefined as number[] | undefined, matrix: ev.confusion, partial: false, groupedCorrect: undefined };
    if (m.classes.length <= CM_MAX) return full;
    const common = [...ev.perClass].sort((a, b) => b.instances - a.instances).slice(0, CM_MAX).map((c) => c.class).sort((a, b) => a - b);
    // Reveal the exact ranked pair, even for rare classes. Put the pair
    // first on phones and keep the common columns stable on wider screens.
    const e = fromRank.get();
    const pair = e ? (e.kind === 'missed' ? [e.r] : [e.r, e.c]) : [];
    const keep = [...new Set(phone() ? [...pair, ...common] : [...common, ...pair])];
    if (keep.length === m.classes.length) return full;
    // The collapsed diagonal also counts confusions between two omitted
    // classes. Only the original diagonal represents correct classifications.
    const groupedCorrect = m.classes.reduce((sum, _, i) =>
      sum + (keep.includes(i) ? 0 : ev.confusion[i]?.[i] ?? 0), 0);
    return { classes: [...keep.map((i) => m.classes[i] ?? `class ${i}`), 'Other'], ids: [...keep, -1], matrix: reduceConfusion(ev.confusion, keep), partial: true, groupedCorrect };
  });

  const missed = computed(() => {
    const conf = props.ev?.confusion;
    if (!conf) return null;
    const k = conf.length - 1;
    let total = 0;
    let miss = 0;
    for (let r = 0; r < k; r++) {
      const row = conf[r] ?? [];
      total += row.reduce((a, b) => a + b, 0);
      miss += row[k] ?? 0;
    }
    return total ? { v: miss / total } : null;
  });

  let matrixView: ConfusionMatrixApi | undefined;
  const cmExplore = signal(false);
  const ranked = computed(() => {
    const all = props.ev ? rankConfusions(props.ev.confusion, Infinity) : [];
    return [
      { kind: 'confused', title: 'Most confused', rows: all.filter((e) => e.kind === 'confused').slice(0, RANK_MAX) },
      { kind: 'missed', title: 'Most missed', rows: all.filter((e) => e.kind === 'missed').slice(0, RANK_MAX) },
    ].filter((g) => g.rows.length);
  });
  const anyErrors = computed(() => !!props.ev && rankConfusions(props.ev.confusion, 1, 1).length > 0);

  function cellOf(e: ConfusionEntry): { r: number; c: number } | null {
    const c0 = cm.get();
    if (!c0) return null;
    const r = cmIndex(e.r, c0.ids);
    const c = e.kind === 'missed' ? c0.classes.length : cmIndex(e.c, c0.ids);
    return r === null || c === null ? null : { r, c };
  }

  async function openMatrix(entry: ConfusionEntry | null) {
    fromRank.set(entry);
    section.set('confusion');
    if (phone()) cmExplore.set(true);
    await tick();
    const panel = document.getElementById('cm');
    if (phone()) panel?.scrollIntoView({ block: 'start' });
    const at = entry && cellOf(entry);
    if (at) matrixView?.reveal(at.r, at.c, phone() ? 'nearest' : 'center');
    else panel?.querySelector<HTMLElement>('.to-list')?.focus({ preventScroll: true });
  }
  async function closeMatrix() {
    const entry = fromRank.peek();
    fromRank.set(null);
    cmExplore.set(false);
    await tick();
    const origin = entry && document.querySelector<HTMLElement>(`#cm [data-rank="${entry.r}-${entry.c}"]`);
    const target = origin ?? document.querySelector<HTMLElement>('#cm .explore');
    target?.focus({ preventScroll: true });
    target?.scrollIntoView({ block: 'center' });
  }

  const values = signal<'share' | 'count'>('share');
  const valuesSwitch = () => <Segmented size="sm" label="Cell values" bind:value={values} options={[{ value: 'share', label: 'Row %' }, { value: 'count', label: 'Counts' }]} />;
  const cmBack = () => <button type="button" class="to-list" onclick={closeMatrix}><ArrowLeft size={14} aria-hidden="true" />Back to lists</button>;
  const name = (i: number) => props.m.classes[i];
  const c = () => cm.get()!;

  return (
    <Panel
      title={phone() && !cmExplore.get() ? 'Confusions and misses' : 'Confusion matrix'}
      meta={
        phone() && !cmExplore.get()
          ? 'largest share of a class first'
          : [
              cm.get()?.partial
                ? (phone() ? `${c().classes.length - 1} classes + Other` : `${c().classes.length - 1} classes + Other + background`)
                : phone() ? null : values.get() === 'count' ? 'objects per true class' : 'share of each true class',
              matrixAtMeta.get(),
            ].filter(Boolean).join(' · ') || undefined
      }
      actions={phone() ? (cmExplore.get() && cm.get() ? cmBack : undefined) : cm.get() ? valuesSwitch : undefined}
      id="cm"
    >
      {cm.get() && phone() && !cmExplore.get() ? (
        <>
          <For
            each={ranked.get()}
            key={(g) => g.kind}
            fallback={
              <p class="none">
                {anyErrors.get() ? 'No class has the 20 objects it takes to rank its confusions here; the matrix shows every cell.' : 'No class is confused with another or missed.'}
              </p>
            }
          >
            {(g) => (
              <>
                <h3 class="rank-h" id={`cm-rank-${g().kind}`}>{g().title}</h3>
                <ol class="rank" aria-labelledby={`cm-rank-${g().kind}`}>
                  <For each={g().rows} key={(e) => `${e.r}-${e.c}`}>
                    {(e) => (
                      <li>
                        <button type="button" class="rk" data-rank={`${e().r}-${e().c}`} onclick={() => openMatrix(e())}>
                          <span class="rk-what">
                            <span class="sw" style:background={classInk(e().r)} aria-hidden="true"></span>
                            {e().kind === 'missed' ? <><b>{name(e().r)}</b> missed</> : <><b>{name(e().r)}</b> → <b>{name(e().c)}</b></>}
                          </span>
                          <span class="rk-pct num">{sharePct(e().v)}%</span>
                          <span class="rk-sub num">{num(e().count)} of {num(e().total)} {e().kind === 'missed' ? 'objects found no box' : `objects predicted as ${name(e().c)}`}</span>
                        </button>
                      </li>
                    )}
                  </For>
                </ol>
              </>
            )}
          </For>
          <div class="rank-foot">
            <p>{missed.get() ? <><span class="num">{sharePct(missed.get()!.v) || '0'}%</span> of all objects missed overall. </> : null}{matrixLine.get()}</p>
            <Button class="explore" onclick={() => openMatrix(null)}>Explore the matrix</Button>
          </div>
        </>
      ) : cm.get() ? (
        <div class="cm-layout" class:few={c().classes.length < 5}>
          <div class="cm-main">
            <ConfusionMatrix expose={(api) => (matrixView = api)} classes={c().classes} classIds={c().ids} groupedCorrect={c().groupedCorrect} matrix={c().matrix} label={`Confusion matrix of ${props.m.name}`} minCell={32} maxCell={48} values={phone() ? 'share' : values.get()} scale />
          </div>
          <div class="cm-rail">
            <div class="rail-in">
              {!phone() ? (
                <For each={ranked.get()} key={(g) => g.kind}>
                  {(g) => (
                    <section class="rl" aria-labelledby={`cm-rl-${g().kind}`}>
                      <h3 class="rl-h" id={`cm-rl-${g().kind}`}>{g().title}</h3>
                      <ol>
                        <For each={g().rows} key={(e) => `${e.r}-${e.c}`}>
                          {(e) => (
                            <li>
                              <button
                                type="button"
                                class="rl-row"
                                title="Show in the matrix"
                                aria-label={`${e().kind === 'missed' ? name(e().r) : `${name(e().r)} → ${name(e().c)}`} ${num(e().count)} of ${num(e().total)} ${sharePct(e().v)}% ${e().kind === 'missed' ? 'missed' : 'misclassified'}. Show in the matrix`}
                                onclick={() => openMatrix(e())}
                              >
                                <span class="rl-what">
                                  <span class="sw" style:background={classInk(e().r)} aria-hidden="true"></span>
                                  {e().kind === 'missed' ? <b class="truncate">{name(e().r)}</b> : <span class="truncate"><b>{name(e().r)}</b> → <b>{name(e().c)}</b></span>}
                                </span>{' '}
                                <span class="rl-n num">{num(e().count)} of {num(e().total)}</span>{' '}
                                <span class="rl-pct num">{sharePct(e().v)}%</span>
                              </button>
                            </li>
                          )}
                        </For>
                      </ol>
                    </section>
                  )}
                </For>
              ) : null}
              <div class="cm-notes">
                {missed.get() && !phone() ? <p><span class="num strong">{sharePct(missed.get()!.v) || '0'}%</span> of all objects missed overall.</p> : null}
                <p>{matrixLine.get()} Each row shows how the model classified those objects. The background column counts misses. The background row counts false detections.</p>
                <p>For named classes, the diagonal counts correct predictions.{c().partial ? ' Other → Other also counts mistakes between classes grouped under Other.' : ''}</p>
                <details class="how">
                  <summary><ChevronDown size={14} aria-hidden="true" />How the shares are computed</summary>
                  <div class="how-body">
                    <p>{matrixHow.get()}</p>
                    <p>Each row sums to 100% of that class's ground-truth boxes, in whole percentages ("{'<'}1" under half a percent). A cell too small for its number shows a dot instead; hover, tap or focus any cell for its count. An empty cell had no objects at all.</p>
                    {c().partial ? <p>The matrix names the {CM_MAX} most common classes{fromRank.get() ? ' and the classes in your selection' : ''}. Other combines the remaining {props.m.classes.length - c().classes.length + 1} classes.</p> : null}
                  </div>
                </details>
              </div>
            </div>
          </div>
        </div>
      ) : props.evaluation.error ? <p class="none">No evaluation available.</p> : <Skeleton h="300px" />}
    </Panel>
  );
}

css`
  .rank-h { display: flex; align-items: center; min-height: 32px; margin: 0 calc(var(--space-4) * -1); padding: 0 var(--space-4); border-top: 1px solid var(--line-subtle); background: var(--bg-raised); font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .rank { margin: 0 calc(var(--space-4) * -1); border-top: 1px solid var(--line-subtle); }
  .rank li + li, .rl li + li { border-top: 1px solid var(--line-subtle); }
  .rk { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: baseline; gap: 2px var(--space-3); width: 100%; min-height: 56px; padding: var(--space-2) var(--space-4); text-align: left; }
  .rk:hover { background: var(--bg-hover); }
  .rk:focus-visible, .rl-row:focus-visible { outline-offset: -2px; }
  .rk-what { display: inline-flex; align-items: center; gap: var(--space-2); min-width: 0; color: var(--text-secondary); }
  .rk-what b, .rl-what b, .cm-notes .strong { color: var(--text-primary); font-weight: var(--weight-medium); }
  .rk-pct { font-weight: var(--weight-medium); }
  .rk-sub { grid-column: 1 / -1; padding-left: calc(8px + var(--space-2)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .rank-foot { display: grid; justify-items: start; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); margin: 0 calc(var(--space-4) * -1); padding-inline: var(--space-4); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .to-list { display: inline-flex; align-items: center; gap: var(--space-1); min-height: 44px; margin: -6px calc(var(--space-1) * -1) -6px 0; padding: 0 var(--space-1); font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .to-list:hover, .how summary:hover { color: var(--text-primary); }
  .cm-layout { display: flex; flex-wrap: wrap; gap: var(--space-4) var(--space-8); align-items: flex-start; }
  .cm-main { flex: 0 1 auto; min-width: 0; max-width: 100%; }
  .cm-rail { flex: 1 1 280px; position: sticky; top: calc(var(--size-topbar) + var(--space-4)); min-width: 0; container: cm-rail / inline-size; }
  .rail-in { display: grid; gap: var(--space-5); }
  @container cm-rail (min-width: 560px) {
    .rail-in { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4) var(--space-8); }
    .rail-in .cm-notes { grid-column: 1 / -1; }
  }
  @media (min-width: 1024px) {
    .cm-layout { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: var(--space-4); }
    .cm-main { grid-column: span 8; }
    .cm-rail { grid-column: span 4; }
    .cm-layout.few .cm-main, .cm-layout.few .cm-rail { grid-column: span 6; }
    .cm-layout .rail-in { grid-template-columns: minmax(0, 1fr); gap: var(--space-5); }
    .cm-layout .rail-in .cm-notes { grid-column: auto; }
  }
  .rl-h { display: flex; align-items: center; height: 28px; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); border-bottom: 1px solid var(--line-subtle); }
  .rl-row { display: grid; grid-template-columns: minmax(0, 1fr) auto 40px; align-items: center; gap: var(--space-3); width: calc(100% + var(--space-4)); height: 32px; margin: 0 calc(var(--space-2) * -1); padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); text-align: left; color: var(--text-secondary); }
  .rl-row:hover { background: var(--bg-hover); color: var(--text-primary); }
  .rl-what { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .rl-n, .none { color: var(--text-tertiary); }
  .rl-pct { text-align: right; color: var(--text-primary); font-weight: var(--weight-medium); }
  .cm-notes { display: grid; gap: var(--space-2); max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .how summary { display: inline-flex; align-items: center; gap: var(--space-1); min-height: 24px; list-style: none; cursor: pointer; color: var(--text-tertiary); border-radius: var(--radius-sm); }
  .how summary::-webkit-details-marker { display: none; }
  .how summary :global(svg) { transform: rotate(-90deg); transition: transform var(--dur-fast) var(--ease-standard); }
  .how[open] summary :global(svg) { transform: none; }
  .how-body { display: grid; gap: var(--space-2); padding-top: var(--space-1); color: var(--text-tertiary); }
  @media (pointer: coarse) {
    .rl-row { height: 44px; }
    .how summary { min-height: 44px; }
  }
  .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
`;
