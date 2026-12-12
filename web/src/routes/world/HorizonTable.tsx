// Shared run and evaluation readout. The API measures each horizon separately.
import { css, For } from 'fw';
import type { WorldHorizonMetric } from '$lib/api/types';
import { num } from '$lib/format';
import TableState from '$lib/ui/TableState';
import { formatPsnr } from './worldCanvas';

/** All four rollout measurements, with compact horizon labels on narrow screens. */
export default function HorizonTable(props: { label: string; rows: WorldHorizonMetric[] }) {
  return (
    <div class="horizons">
      <table class="table" aria-label={props.label}>
        <thead>
          <tr>
            <th><span>Horizon</span><span class="compact">Step</span></th>
            <th class="r">PSNR</th>
            <th class="r">SSIM</th>
            <th class="r">MSE</th>
            <th class="r">ΔL1</th>
          </tr>
        </thead>
        <tbody>
          {props.rows.length ? (
            <For each={props.rows} key={(h) => h.horizon}>
              {(h) => (
                <tr>
                  <td>{h().horizon}<span>-step</span></td>
                  <td class="r">{formatPsnr(h().psnr)}</td>
                  <td class="r">{num(h().ssim, 3)}</td>
                  <td class="r muted">{num(h().mse, 4)}</td>
                  <td class="r muted">{num(h().delta_l1, 4)}</td>
                </tr>
              )}
            </For>
          ) : (
            <TableState cols={5}>No rollout measurements yet.</TableState>
          )}
        </tbody>
      </table>
    </div>
  );
}

css`
  .horizons { container-type: inline-size; }
  .compact { display: none; }
  @container (max-width: 475px) {
    .table :is(td, th) { padding-inline: var(--space-1); white-space: normal; font-size: var(--type-sm-size); }
    .table :is(td, th):first-child span { display: none; }
    .table th:first-child .compact { display: inline; }
  }
`;
