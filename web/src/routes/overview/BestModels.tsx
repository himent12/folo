/** Overview's Best models table: one single-line row per comparable dataset/split group plus unranked footnote. */
import ArrowRight from '$icons/arrow-right';
import Box from '$icons/box';
import { css, For } from 'fw';
import type { Resource } from '$lib/api/resource';
import type { Model } from '$lib/api/types';
import { metric } from '$lib/format';
import { href, router } from '$lib/router';
import { scoreTag, type ScoreContext } from '$lib/scoreSummary';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import { tooltip } from '$lib/ui/tooltip';

export interface BestModelsProps {
  models: Resource<Model[]>;
  ready: boolean;
  top: { m: Model; ctx: ScoreContext }[];
  note: string | null;
}

export default function BestModels(props: BestModelsProps) {
  const models = props.models;
  const head = () => <thead><tr><th class="w-ds">Dataset</th><th class="w-min">Best model</th><th class="r">mAP50-95</th></tr></thead>;
  return (
    <Panel title="Best models" pad="none" id="best-models" actions={() => <Button size="sm" variant="ghost" iconRight={ArrowRight} href={href('/models')}>All models</Button>}>
      {models.error && !models.data ? (
        <ErrorState error={models.error} retry={() => models.refresh()} title="Could not load models" />
      ) : !props.ready ? (
        <div class="wrap">
          <table class="table" aria-busy="true" aria-label="Loading models">
            {head()}
            <tbody>
              <For each={[0, 1, 2, 3]} key={(i) => i}>
                {() => (
                  <tr aria-hidden="true">
                    <td class="ds"><Skeleton w="min(72px, 100%)" h="12px" /></td>
                    <td class="w-min"><Skeleton w="min(112px, 100%)" h="12px" /></td>
                    <td class="r"><span class="end"><Skeleton w="40px" h="12px" /></span></td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      ) : models.data?.length === 0 ? (
        <EmptyState icon={Box} title="No models yet" description="Finished runs save their best weights here." />
      ) : (
        <>
          {props.top.length ? (
            <div class="wrap">
              <table class="table" aria-label="Best models">
                {head()}
                <tbody>
                  <For each={props.top} key={(t) => t.m.id}>
                    {(t) => {
                      const tag = () => scoreTag(t().ctx);
                      const evalOn = () => (tag() ? `${t().ctx.datasetName} · ${tag()}` : (t().ctx.datasetName ?? ''));
                      return (
                        <tr class="link" onclick={() => router.go(`/models/${t().m.id}`)}>
                          <td class="ds">
                            <span class="ds-line" use:tooltip={evalOn()}>
                              <span class="ds-name">{t().ctx.datasetName}</span>
                              {tag() ? <span class="m-tag" data-fact><span class="sep">{' · '}</span>{tag()}</span> : null}
                            </span>
                          </td>
                          <td class="w-min">
                            <a class="name cut" href={href(`/models/${t().m.id}`)} onclick={(e) => e.stopPropagation()} use:tooltip={t().m.name}>{t().m.name}</a>
                            <span class="compact-ds cut" use:tooltip={evalOn()}>{evalOn()}</span>
                          </td>
                          <td class="r num"><span class="sr-only">mAP50-95 </span>{metric(t().m.metrics?.map50_95)}</td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              </table>
            </div>
          ) : null}{' '}
          {props.note ? <p class="unranked" class:alone={!props.top.length}>{props.note}</p> : null}
        </>
      )}
    </Panel>
  );
}

css`
  .wrap { container-type: inline-size; }
  .w-ds { width: 36%; }
  .w-min { width: 1%; white-space: nowrap; }
  .cut { display: block; width: 0; min-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ds-line { display: flex; width: 0; min-width: 100%; white-space: nowrap; }
  .ds-name { min-width: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
  .name.cut { width: auto; min-width: 0; max-width: calc(100cqw - 176px); font-weight: var(--weight-medium); color: var(--text-primary); }
  .end { display: flex; justify-content: flex-end; }
  .r.num { font-weight: var(--weight-medium); color: var(--text-primary); }
  .ds { color: var(--text-secondary); font-weight: var(--weight-regular); }
  .m-tag { flex: none; color: var(--text-tertiary); }
  .compact-ds { display: none; }
  @container (max-width: 479.98px) {
    .ds-line { flex-direction: column; }
    .sep { display: none; }
  }
  @container (max-width: 399.98px) {
    .table { table-layout: fixed; }
    .ds, .w-ds { display: none; }
    .w-min { width: auto; padding-left: var(--space-4); padding-block: var(--space-2); }
    .name.cut { max-width: 100%; }
    .compact-ds { display: block; font-size: var(--type-sm-size); color: var(--text-secondary); }
    th.r { width: 100px; }
  }
  .unranked { margin-top: auto; padding: var(--space-3) var(--space-4); font-size: var(--type-sm-size); color: var(--text-secondary); }
`;
