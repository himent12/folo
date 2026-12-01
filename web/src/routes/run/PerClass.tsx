// Per-class validation AP table for the latest epoch with delta vs previous epoch and adaptive bar scaling.
import Download from '$icons/download';
import { computed, css, For, Index } from 'fw';
import type { Epoch } from '$lib/api/types';
import { stepDecimals, unitTop } from '$lib/charts/domain';
import { classInk } from '$lib/design/classInk';
import { score } from '$lib/format';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import { tooltip } from '$lib/ui/tooltip';

export interface PerClassProps {
  classes: string[];
  epochs: Epoch[];
  version: number;
  loading: boolean;
  compact?: boolean;
  unavailable?: boolean;
  ended?: boolean;
  exportItems?: MenuItem[];
}

const sameTwo = (a: [Epoch | undefined, Epoch | undefined], b: [Epoch | undefined, Epoch | undefined]) => a[0] === b[0] && a[1] === b[1];

function formatBarTop(top: number): string {
  const d = stepDecimals(top);
  if (d > 12) return top.toExponential(1);
  const s = top.toFixed(d).replace(/(\.\d*?[1-9])0+$/, '$1').replace(/\.0+$/, '');
  return s === '0' ? top.toExponential(1) : s;
}

export default function PerClass(props: PerClassProps) {
  const lastTwo = computed(
    (): [Epoch | undefined, Epoch | undefined] => {
      void props.version;
      return [props.epochs.at(-1), props.epochs.at(-2)];
    },
    { equals: sameTwo },
  );
  const rows = computed(() => {
    const [last, prev] = lastTwo.get();
    if (!last) return [];
    return last.val.per_class
      .map((c) => ({
        ...c,
        name: props.classes[c.class] ?? `class ${c.class}`,
        delta: prev ? c.map50_95 - (prev.val.per_class.find((p) => p.class === c.class)?.map50_95 ?? c.map50_95) : 0,
      }))
      .sort((a, b) => b.map50_95 - a.map50_95);
  });
  const barTop = computed(() => {
    const max = Math.max(0, ...rows.get().map((r) => r.map50_95));
    const top = unitTop(max);
    return max > 0 && top < 0.5 ? top : 1;
  });
  const epochNo = computed(() => lastTwo.get()[0]?.epoch ?? null);
  const compact = () => props.compact ?? false;

  return (
    <Panel
      title="Per class"
      meta={epochNo.get() ? `epoch ${epochNo.get()}${barTop.get() < 1 ? ` · bars 0–${formatBarTop(barTop.get())}` : ''}` : undefined}
      pad="none"
      id="per-class"
      actions={
        props.exportItems?.length
          ? () => <Menu variant="ghost" icon={Download} text="Export" label="Export run metrics" items={props.exportItems!} />
          : undefined
      }
    >
      {props.unavailable ? (
        <p class="none">Per-class results show once the run's metrics load.</p>
      ) : props.loading ? (
        <div class="sk">
          <Index each={[0, 1, 2, 3]}>{() => <Skeleton h="18px" />}</Index>
        </div>
      ) : rows.get().length === 0 ? (
        <p class="none">
          {lastTwo.get()[0]
            ? 'No per-class results: no class has a box in the validation images.'
            : props.ended
              ? 'No per-class results: it ended before its first validation.'
              : 'Per-class metrics appear after the first validation pass.'}
        </p>
      ) : (
        <div class="scroll">
          <table class="table dense">
            <thead>
              <tr>
                <th>Class</th>
                <th class="r">AP50-95</th>
                <th class="r delta-h" use:tooltip={'Change since the previous epoch'}>
                  <span aria-hidden="true">Δ prev</span>
                  <span class="sr-only">Change since the previous epoch</span>
                </th>
                <th class="bar-col">
                  <span class="sr-only">{barTop.get() < 1 ? `AP50-95 bar, scaled to 0–${formatBarTop(barTop.get())}` : 'AP50-95 bar'}</span>
                </th>
                {!compact() ? (
                  <>
                    <th class="r">AP50</th>
                    <th class="r">Precision</th>
                    <th class="r">Recall</th>
                  </>
                ) : null}
              </tr>
            </thead>
            <tbody>
              <For each={rows.get()} key={(c) => c.class}>
                {(c) => (
                  <tr>
                    <td class="c-name">
                      <span class="cls">
                        <span class="sw" style:background={classInk(c().class)}></span>
                        <span class="truncate" title={c().name}>{c().name}</span>
                      </span>
                    </td>
                    <td class="r num">{score(c().map50_95)}</td>
                    <td class="r num delta" class:up={c().delta > 0.0005} class:down={c().delta < -0.0005}>
                      {Math.abs(c().delta) >= 0.0005 ? (
                        <span aria-label={`${c().delta > 0 ? 'up' : 'down'} ${Math.abs(c().delta).toFixed(3)}`}>
                          {c().delta > 0 ? '▲' : '▼'}&#8201;{Math.abs(c().delta).toFixed(3)}
                        </span>
                      ) : (
                        <span aria-label="no change">·</span>
                      )}
                    </td>
                    <td class="bar-col">
                      <span class="bar">
                        <span style:width={`${Math.min(1, c().map50_95 / barTop.get()) * 100}%`}></span>
                      </span>
                    </td>
                    {!compact() ? (
                      <>
                        <td class="r num">{score(c().map50)}</td>
                        <td class="r num faint">{score(c().precision)}</td>
                        <td class="r num faint">{score(c().recall)}</td>
                      </>
                    ) : null}
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

css`
  .scroll { overflow-x: auto; }
  .sk { display: grid; gap: var(--space-3); padding: var(--space-4); }
  .none { padding: 0 var(--space-4) var(--space-4); color: var(--text-tertiary); }
  .cls { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  td.c-name { width: 60%; max-width: 0; }
  .sw { flex: none; width: 8px; height: 8px; border-radius: 2px; box-shadow: 0 0 0 1px var(--class-halo); }
  .delta { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .delta.up { color: var(--text-secondary); }
  .delta.down { color: var(--text-tertiary); }
  .bar-col { width: 20%; min-width: 40px; }
  .bar { display: block; height: 4px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  th.delta-h { white-space: nowrap; }
  .bar span {
    display: block;
    height: 100%;
    border-radius: 2px;
    background: var(--text-tertiary);
    transition: width var(--dur-chart) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard);
  }
  @media (hover: hover) { tr:hover .bar span { background: var(--text-primary); } }
`;
