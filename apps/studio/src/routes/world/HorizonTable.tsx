// Shared World Models table states, capability badges, and rollout horizon readout.
import { css, For } from 'fw';
import type { WorldHorizonMetric } from '$lib/api/types';
import { num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import TableState from '$lib/ui/TableState';
import type { IconType } from '$lib/ui/types';
import { formatPsnr } from './worldCanvas';

/** Shared error / loading / empty `<tbody>` state row for World catalog tables. */
export const WorldTableEmpty = (props: {
  cols: number; error: unknown; loading: boolean; errorTitle: string; loadingText: string;
  onRefresh: () => void; icon: IconType; emptyTitle: string; emptyDescription: string; actions?: JSX.Element;
}) => (
  <TableState cols={props.cols}>
    {props.error ? <ErrorState error={props.error} title={props.errorTitle} retry={props.onRefresh} />
      : props.loading ? <p role="status">{props.loadingText}</p>
      : <EmptyState icon={props.icon} title={props.emptyTitle} description={props.emptyDescription} actions={props.actions} />}
  </TableState>
);

/** Shared recurrent memory and latent/VAE capability badges. */
export const WorldCaps = (props: { mem?: number; vae?: boolean; latent?: boolean; latentTone?: 'accent' | 'neutral' }) => (
  <>
    {(props.mem ?? 0) > 0 ? <Badge>{`mem ${props.mem}ch`}</Badge> : null}
    {props.vae ? <Badge tone="accent">VAE</Badge> : props.latent ? <Badge tone={props.latentTone ?? 'accent'}>Latent</Badge> : null}
  </>
);

/** All four rollout measurements, with compact horizon labels on narrow screens. */
export default function HorizonTable(props: { label: string; rows: WorldHorizonMetric[] }) {
  return (
    <div class="horizons">
      <table class="table" aria-label={props.label}>
        <thead><tr><th><span>Horizon</span><span class="compact">Step</span></th><th class="r">PSNR</th><th class="r">SSIM</th><th class="r">MSE</th><th class="r">ΔL1</th></tr></thead>
        <tbody>
          {props.rows.length ? (
            <For each={props.rows} key={(h) => h.horizon}>
              {(h) => (
                <tr>
                  <td>{h().horizon}<span>-step</span></td><td class="r">{formatPsnr(h().psnr)}</td>
                  <td class="r">{num(h().ssim, 3)}</td><td class="r muted">{num(h().mse, 4)}</td><td class="r muted">{num(h().delta_l1, 4)}</td>
                </tr>
              )}
            </For>
          ) : <TableState cols={5}>No rollout measurements yet.</TableState>}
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
