// Comparable columns for saved metrics, current class AP and checkpoint specifications.
import { bindable, computed, css, For } from 'fw';
import { count, metric } from '$lib/format';
import { href } from '$lib/router';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import { delta, signed, type Ap, type Comparison, type ScoreRow } from './data';

/** Keep the same column order across tables, including when a phone shows one peer at a time. */
export default function Tables(props: { data: Comparison; slots: number[]; ap: Ap }) {
  const ap = bindable(props, 'ap');
  const rows = computed(() => {
    const all = props.data.classes[ap.get()];
    return props.slots.length === props.data.models.length ? all : all.filter((row) => props.slots.some((i) => row.values[i] != null));
  });
  const directional = () => !props.data.caution && !props.data.pending;
  const heading = (lead: string, source?: 'saved' | 'current') => (
    <thead>
      <tr>
        <th scope="col">{lead}</th>
        <For each={props.slots} key={(i) => i}>
          {(i) => (
            <th scope="col" class="r" class:base={i() === 0}>
              <a href={href(`/models/${encodeURIComponent(props.data.models[i()]!.id)}`)}>{props.data.names[i()]}</a>
              {i() === 0 ? <span class="sr-only"> (baseline)</span> : null}
              {source ? <span class="source">{props.data[source][i()]}</span> : null}
            </th>
          )}
        </For>
      </tr>
    </thead>
  );
  const sameRun = () => !!props.data.models[0]?.run_id &&
    props.data.models.every((m) => m.run_id === props.data.models[0]!.run_id);
  const scores = (values: () => ScoreRow[], saved = false) => (
    <tbody>
      <For each={values()} key={(r) => r.label}>
        {(r) => (
          <tr>
            <th scope="row">{r().label}</th>
            <For each={props.slots} key={(i) => i}>
              {(i) => {
                const v = () => r().values[i()], d = () => delta(r(), i());
                const color = () => directional() && (!saved || sameRun()) && !r().threshold ? d() ?? 0 : 0;
                return (
                  <td class="r" class:base={i() === 0}>
                    {v() != null ? (
                      <span class="reading">
                        {!r().threshold ? <span class="track" aria-hidden="true"><span style:width={`${Math.max(0, Math.min(1, v()!)) * 100}%`} /></span> : null}
                        <span class="value">{metric(v())}</span>
                        {i() > 0 ? (
                          <span class="delta" class:up={color() > 0} class:down={color() < 0}>
                            {d() == null ? <NoValue label={r().comparable?.[i()] === false ? "different or unverified evaluations" : "no baseline score"} /> : <><span class="sr-only">Change from baseline </span>{signed(d()!)}</>}
                          </span>
                        ) : null}
                      </span>
                    ) : <NoValue label="score unavailable" />}
                  </td>
                );
              }}
            </For>
          </tr>
        )}
      </For>
    </tbody>
  );

  return (
    <>
      <Panel title="Saved metrics" meta="Δ from baseline" pad="none" id="model-scores">
        <table class="table" aria-label="Saved metrics and changes from baseline">
          {heading('Metric', 'saved')}
          {scores(() => props.data.scores, true)}
        </table>
      </Panel>
      <Panel title="Per-class AP" meta={rows.get().length ? count(rows.get().length, 'class', 'classes') : undefined} pad="none" id="model-ap"
        actions={() => <Segmented size="sm" label="Per-class metric" bind:value={ap} options={[{ value: 'map50_95', label: 'AP50-95' }, { value: 'map50', label: 'AP50' }]} />}>
        <table class="table" aria-label={ap.get() === 'map50' ? 'Per-class AP50' : 'Per-class AP50-95'} aria-busy={props.data.pending}>
          {heading('Class', 'current')}
          {scores(() => rows.get())}
        </table>
        {rows.get().length ? (
          <p class="note">Current evaluations, matched by class name. A dash means the score or baseline is missing.</p>
        ) : props.data.pending ? <div class="note"><Skeleton w="100%" h="20px" /></div> : <p class="note">No per-class scores available.</p>}
      </Panel>
      <Panel title="Model details" pad="none" id="model-details">
        <table class="table" aria-label="Model details">
          {heading('Detail')}
          <tbody>
            <For each={props.data.details} key={(r) => r.label}>
              {(r) => (
                <tr>
                  <th scope="row">{r().label}</th>
                  <For each={props.slots} key={(i) => i}>
                    {(i) => <td class="r" class:base={i() === 0}>{r().values[i()] ?? <NoValue label="unknown" />}</td>}
                  </For>
                </tr>
              )}
            </For>
          </tbody>
        </table>
      </Panel>
    </>
  );
}

css`
  table { table-layout: fixed; }
  .table th, .table td { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .table th:first-child { width: 168px; }
  thead th { position: sticky; top: var(--size-topbar); z-index: 1; background: var(--bg-raised); vertical-align: top; }
  thead a { font-size: var(--type-base-size); color: var(--text-primary); }
  thead a:hover { text-decoration: underline; text-underline-offset: 3px; }
  .source { display: block; color: var(--text-secondary); font-weight: var(--weight-regular); margin-top: 2px; }
  tbody th { font-size: var(--type-base-size); }
  tbody tr:last-child th { border-bottom: 0; }
  tbody tr:hover { background: var(--bg-hover); }
  thead .base a { color: var(--accent-text); }
  tbody .base { background: color-mix(in srgb, var(--accent-muted) 36%, transparent); }
  .reading { display: flex; align-items: center; justify-content: flex-end; gap: var(--space-3); white-space: nowrap; }
  .value { font-weight: var(--weight-medium); }
  .delta { min-width: 7ch; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .up { color: var(--success-text); }
  .down { color: var(--danger-text); }
  .track { height: 4px; width: 112px; border-radius: var(--radius-full); background: var(--line-default); }
  .table:has(th:nth-child(5)) .track { width: 56px; }
  .track span { display: block; height: 100%; background: var(--chart-1); border-radius: inherit; }
  .base .track span { background: var(--accent-solid); }
  .note { padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); color: var(--text-tertiary); font-size: var(--type-sm-size); }
  @media (max-width: 1279px) {
    .table:has(th:nth-child(4)) .track { width: 80px; }
    .table:has(th:nth-child(5)) .track { display: none; }
    .table th:first-child { width: 140px; }
  }
  @media (max-width: 1023px) {
    .track { display: none; }
    .reading { gap: var(--space-1); }
  }
  @media (max-width: 767px) {
    .table th:first-child { width: max(92px, 29%); }
    .table th, .table td { padding-inline: var(--space-2); }
    .reading { flex-direction: column; align-items: flex-end; gap: 0; }
    .table tbody th, thead a { font-size: var(--type-sm-size); }
    .note { padding: var(--space-3); }
  }
`;
