// Five score-axis mini bars at a glance, plus plain-text summary for tooltips and ARIA.
import { computed, css, For } from 'fw';
import type { BenchAxisScore } from '$lib/api/types';
import { AXIS_NAME } from '$lib/bench/rules';
import { tooltip } from '$lib/ui/tooltip';

export const axesText = (axes: readonly BenchAxisScore[]): string =>
  axes.map((a) => `${AXIS_NAME[a.axis]} ${a.value === null ? 'not measured' : a.value.toFixed(2)}`).join(' · ');

export default function ScoreAxes(props: { axes: readonly BenchAxisScore[] }) {
  const text = computed(() => axesText(props.axes));
  return (
    <span class="axes" role="img" aria-label={`Axes: ${text.get()}`}>
      <For each={props.axes} key={(a) => a.axis}>
        {(a) => (
          <>
            {a().value === null ? (
              <span class="bar none" data-axis={a().axis} use:tooltip={`${AXIS_NAME[a().axis]}: not measured`} />
            ) : (
              <span class="bar" data-axis={a().axis} use:tooltip={`${AXIS_NAME[a().axis]} ${a().value!.toFixed(2)}`}>
                <span class="fill" style:height={`${Math.max(0, Math.min(1, a().value!)) * 100}%`} />
              </span>
            )}
          </>
        )}
      </For>
    </span>
  );
}

css`
  .axes { display: inline-flex; align-items: flex-end; gap: 4px; height: 20px; vertical-align: middle; }
  .bar { position: relative; width: 10px; height: 20px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  .fill { position: absolute; left: 0; right: 0; bottom: 0; background: var(--text-secondary); }
  .bar.none { background: none; box-shadow: none; border: 1px dashed var(--line-strong); }
`;
