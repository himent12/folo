// Step 4 of Video Active Learning: honest matched-settings before/after evaluation, disclosures, and per-class regression table.
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import GitCompareArrows from '$icons/git-compare-arrows';
import TriangleAlert from '$icons/triangle-alert';
import { computed, createUniqueId, css, For, MediaQuery } from 'fw';
import type { Split } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { count, metric, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import Stat from '$lib/ui/Stat';
import type { EvaluateBeforeAfterResult } from '$lib/video/handoff';
import type { PerClassDeltaStatus } from '$lib/video/ranking';
import {
  describeEffectiveMismatch, formatSignedPp, SPLIT_ROLE_LABEL, VERDICT_META, type BadgeTone, type EvalResultContext,
} from './helpers';
import type { VideoWorkflowState } from './state';

const SPLIT_OPTIONS: { value: 'auto' | Split; label: string }[] = [
  { value: 'auto', label: 'Auto (prefer untouched test)' },
  { value: 'test', label: 'Untouched test split' },
  { value: 'val', label: 'Validation split (val)' },
  { value: 'train', label: 'Train split' },
];

const CLASS_STATUS_META: Record<PerClassDeltaStatus, { label: string; tone: BadgeTone }> = {
  improved: { label: 'Improved', tone: 'success' },
  regressed: { label: 'Regressed', tone: 'danger' },
  unchanged: { label: 'Unchanged', tone: 'neutral' },
  added: { label: 'Added', tone: 'info' },
  removed: { label: 'Removed', tone: 'warning' },
};

/** Pure presentation component for an honest before/after comparison report. */
export function EvalComparisonReport(props: { result: EvaluateBeforeAfterResult; context?: EvalResultContext | null }) {
  const phone = new MediaQuery(media.phone, false);
  const r = () => props.result;
  const cmp = () => r().comparison;
  const extraEffectiveDiffs = () => (
    r().beforeSnapshot.effective === undefined && r().afterSnapshot.effective === undefined
      ? describeEffectiveMismatch(r().beforeReport.effective, r().afterReport.effective)
      : []
  );
  const settingDifferences = () => [...cmp().settingDifferences, ...extraEffectiveDiffs()];
  const matched = () => cmp().settingsMatched && extraEffectiveDiffs().length === 0;
  const verdictKey = () => (matched() ? cmp().verdict : 'unmatched');
  const verdict = () => VERDICT_META[verdictKey()];
  const summaryText = () => (
    !matched() && cmp().settingsMatched
      ? `Settings did not match (${settingDifferences().length} difference${settingDifferences().length === 1 ? '' : 's'}); re-run both models with identical split, imgsz, conf, iou, and effective inference settings before judging improvement.`
      : cmp().summary
  );
  const matchedEffective = () => (matched() ? (r().beforeReport.effective ?? r().beforeSnapshot.effective ?? null) : null);
  const datasetLabel = () => props.context?.datasetName || r().beforeReport.dataset_name || r().beforeReport.dataset_id;
  const beforeLabel = () => props.context?.beforeModelName || r().beforeSnapshot.modelName;
  const afterLabel = () => props.context?.afterModelName || r().afterSnapshot.modelName;

  return (
    <div class="report-wrap" data-eval-report data-verdict={verdictKey()} data-split-role={cmp().splitRole}>
      {cmp().disclosure ? (
        <div class="banner warn" role="status" data-eval-disclosure={cmp().splitRole}>
          <TriangleAlert size={16} aria-hidden="true" />
          <span>{cmp().disclosure}</span>
        </div>
      ) : matched() && cmp().splitRole === 'untouched_test' ? (
        <div class="banner ok" role="status" data-eval-untouched>
          <CircleCheck size={16} aria-hidden="true" />
          <span>Evaluated on the untouched test holdout with matched settings across both models.</span>
        </div>
      ) : null}

      {!matched() ? (
        <div class="banner danger" role="alert" data-eval-unmatched>
          <CircleAlert size={16} aria-hidden="true" />
          <div class="banner-body">
            <p class="banner-title">Unmatched evaluation settings ({count(settingDifferences().length, 'difference')})</p>
            <ul>
              <For each={settingDifferences()} key={(d) => d}>{(d) => <li>{d()}</li>}</For>
            </ul>
          </div>
        </div>
      ) : null}

      <Panel
        title={matched() ? 'Matched before / after result' : 'Unmatched before / after evaluation'}
        actions={() => <Badge tone={verdict().tone} data-verdict-badge>{verdict().label}</Badge>}
      >
        <div class="stack">
          <p class="summary" data-eval-summary>{summaryText()}</p>

          <div class="effective-settings" data-eval-identities>
            <Meta>
              <span>Dataset: {datasetLabel()}</span>
              <span>Before: {beforeLabel()}</span>
              <span>After: {afterLabel()}</span>
            </Meta>
          </div>

          <div class="effective-settings num" data-eval-settings>
            <Meta>
              <span>Split: {r().split} ({SPLIT_ROLE_LABEL[cmp().splitRole]})</span>
              <span>imgsz {num(r().settings.imgsz)}</span>
              <span>conf {r().settings.conf}</span>
              <span>iou {r().settings.iou}</span>
              {matchedEffective() ? (
                <span>
                  Effective: {matchedEffective()!.head} · fusion {matchedEffective()!.fusion} · score {matchedEffective()!.score}
                  {matchedEffective()!.refine_edges ? ' · edge refine' : ''}
                </span>
              ) : null}
              <span>{count(r().beforeSnapshot.images, 'image')}</span>
              <span>{count(r().beforeSnapshot.boxes, 'GT box')}</span>
              <span>{matched() ? 'Settings matched' : 'Settings unmatched — deltas suppressed'}</span>
            </Meta>
          </div>

          {matched() && cmp().regressedClasses.length > 0 ? (
            <div class="banner warn" role="status" data-regressed-classes>
              <TriangleAlert size={16} aria-hidden="true" />
              <span>Regressed classes: {cmp().regressedClasses.join(', ')}.</span>
            </div>
          ) : null}

          <KpiStrip label={matched() ? 'Aggregate metric deltas' : 'Individual run metrics (unmatched)'}>
            <Stat
              label="mAP50-95"
              value={metric(r().afterSnapshot.map50_95)}
              sub={matched()
                ? `${metric(r().beforeSnapshot.map50_95)} → ${metric(r().afterSnapshot.map50_95)} (${formatSignedPp(cmp().deltas.map50_95)})`
                : `Before ${metric(r().beforeSnapshot.map50_95)} · After ${metric(r().afterSnapshot.map50_95)}`}
            />
            <Stat
              label="mAP50"
              value={metric(r().afterSnapshot.map50)}
              sub={matched()
                ? `${metric(r().beforeSnapshot.map50)} → ${metric(r().afterSnapshot.map50)} (${formatSignedPp(cmp().deltas.map50)})`
                : `Before ${metric(r().beforeSnapshot.map50)} · After ${metric(r().afterSnapshot.map50)}`}
            />
            <Stat
              label="Precision"
              value={metric(r().afterSnapshot.precision)}
              sub={matched()
                ? `${metric(r().beforeSnapshot.precision)} → ${metric(r().afterSnapshot.precision)} (${formatSignedPp(cmp().deltas.precision)})`
                : `Before ${metric(r().beforeSnapshot.precision)} · After ${metric(r().afterSnapshot.precision)}`}
            />
            <Stat
              label="Recall"
              value={metric(r().afterSnapshot.recall)}
              sub={matched()
                ? `${metric(r().beforeSnapshot.recall)} → ${metric(r().afterSnapshot.recall)} (${formatSignedPp(cmp().deltas.recall)})`
                : `Before ${metric(r().beforeSnapshot.recall)} · After ${metric(r().afterSnapshot.recall)}`}
            />
          </KpiStrip>

          {phone.current ? (
            <ul class="class-cards" aria-label={matched() ? 'Per-class before and after metrics' : 'Unmatched per-class metrics'} data-per-class-table>
              <For each={cmp().perClass} key={(c) => c.class}>
                {(c) => {
                  const st = () => CLASS_STATUS_META[c().status];
                  return (
                    <li class="class-card" class:regressed-row={matched() && c().status === 'regressed'} data-class-row={c().name}>
                      <div class="class-card-head">
                        <span class="class-card-name">{c().name}</span>
                        {matched() ? <Badge tone={st().tone}>{st().label}</Badge> : null}
                      </div>
                      <div class="class-card-meta num">
                        <span class="muted">Before {metric(c().before?.map50_95)}</span>
                        <span>After {metric(c().after?.map50_95)}</span>
                        {matched() ? (
                          <span class:delta-pos={(c().deltaMap50_95 ?? 0) > 0.001} class:delta-neg={(c().deltaMap50_95 ?? 0) < -0.001}>
                            {formatSignedPp(c().deltaMap50_95)}
                          </span>
                        ) : null}
                      </div>
                    </li>
                  );
                }}
              </For>
            </ul>
          ) : (
            <div class="table-scroll">
              {matched() ? (
                <table class="table dense" aria-label="Per-class before and after metrics" data-per-class-table>
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col" class="r" style:width="104px">Before mAP</th>
                      <th scope="col" class="r" style:width="104px">After mAP</th>
                      <th scope="col" class="r" style:width="96px">Δ mAP50-95</th>
                      <th scope="col" class="r hide-sm" style:width="96px">Δ mAP50</th>
                      <th scope="col" class="r hide-md" style:width="96px">Δ Prec</th>
                      <th scope="col" class="r hide-md" style:width="96px">Δ Recall</th>
                      <th scope="col" style:width="104px">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={cmp().perClass} key={(c) => c.class}>
                      {(c) => {
                        const st = () => CLASS_STATUS_META[c().status];
                        return (
                          <tr class:regressed-row={c().status === 'regressed'} data-class-row={c().name}>
                            <td>{c().name}</td>
                            <td class="r num muted">{metric(c().before?.map50_95)}</td>
                            <td class="r num">{metric(c().after?.map50_95)}</td>
                            <td class="r num" class:delta-pos={(c().deltaMap50_95 ?? 0) > 0.001} class:delta-neg={(c().deltaMap50_95 ?? 0) < -0.001}>
                              {formatSignedPp(c().deltaMap50_95)}
                            </td>
                            <td class="r num hide-sm">{formatSignedPp(c().deltaMap50)}</td>
                            <td class="r num hide-md">{formatSignedPp(c().deltaPrecision)}</td>
                            <td class="r num hide-md">{formatSignedPp(c().deltaRecall)}</td>
                            <td><Badge tone={st().tone}>{st().label}</Badge></td>
                          </tr>
                        );
                      }}
                    </For>
                  </tbody>
                </table>
              ) : (
                <table class="table dense" aria-label="Unmatched per-class metrics" data-per-class-table>
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col" class="r" style:width="112px">Before mAP</th>
                      <th scope="col" class="r" style:width="112px">After mAP</th>
                      <th scope="col" class="r hide-sm" style:width="112px">Before mAP50</th>
                      <th scope="col" class="r hide-sm" style:width="112px">After mAP50</th>
                      <th scope="col" class="r hide-md" style:width="104px">Before Prec</th>
                      <th scope="col" class="r hide-md" style:width="104px">After Prec</th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={cmp().perClass} key={(c) => c.class}>
                      {(c) => (
                        <tr data-class-row={c().name}>
                          <td>{c().name}</td>
                          <td class="r num muted">{metric(c().before?.map50_95)}</td>
                          <td class="r num">{metric(c().after?.map50_95)}</td>
                          <td class="r num muted hide-sm">{metric(c().before?.map50)}</td>
                          <td class="r num hide-sm">{metric(c().after?.map50)}</td>
                          <td class="r num muted hide-md">{metric(c().before?.precision)}</td>
                          <td class="r num hide-md">{metric(c().after?.precision)}</td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              )}
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}

export default function BeforeAfterPanel(props: { s: VideoWorkflowState }) {
  const s = props.s;
  const uid = createUniqueId();

  const datasetOptions = computed(() =>
    (s.datasets.data ?? []).map((d) => ({
      value: d.id,
      label: `${d.name} (${num(d.splits.train)}/${num(d.splits.val)}/${num(d.splits.test)})`,
    })),
  );

  const modelOptions = computed(() =>
    (s.models.data ?? []).map((m) => ({
      value: m.id,
      label: `${m.name} (${m.arch}, ${m.imgsz} px)`,
    })),
  );

  const evalGateReason = computed(() => {
    if (s.evaluating.get()) return 'Evaluation is running';
    if (!s.evalDatasetId.get().trim()) return 'Select a dataset to evaluate on';
    if (!s.evalBeforeModelId.get().trim()) return 'Select a before (baseline) model';
    if (!s.evalAfterModelId.get().trim()) return 'Select an after (fine-tuned) model';
    const mismatch = s.evalClassMismatch.get();
    if (mismatch) return mismatch;
    return null;
  });

  const resourceError = computed(() => (
    (s.datasets.error && !s.datasets.data ? s.datasets.error : null)
    ?? (s.models.error && !s.models.data ? s.models.error : null)
  ));

  return (
    <div class="eval-wrap" data-step-panel="eval">
      <Panel title="Matched-settings before / after evaluation">
        {resourceError.get() ? (
          <ErrorState
            error={resourceError.get()}
            title="Could not load evaluation resources"
            retry={() => { void s.datasets.refresh(); void s.models.refresh(); }}
            compact
          />
        ) : (
          <div class="stack">
            <div class="three-col">
              <Field label="Evaluation dataset" for={`${uid}-ds`}>
                <Select id={`${uid}-ds`} bind:value={s.evalDatasetId} options={datasetOptions.get()} disabled={s.evaluating.get() || !datasetOptions.get().length} />
              </Field>
              <Field label="Before model (baseline)" for={`${uid}-before`}>
                <Select
                  id={`${uid}-before`}
                  bind:value={s.evalBeforeModelId}
                  options={modelOptions.get()}
                  disabled={s.evaluating.get() || !modelOptions.get().length}
                  onchange={(id) => {
                    const found = (s.models.data ?? []).find((m) => m.id === id);
                    if (found) s.evalImgsz.set(found.imgsz);
                  }}
                />
              </Field>
              <Field label="After model (candidate)" for={`${uid}-after`}>
                <Select id={`${uid}-after`} bind:value={s.evalAfterModelId} options={modelOptions.get()} disabled={s.evaluating.get() || !modelOptions.get().length} />
              </Field>
            </div>

            <div class="four-col">
              <Field label="Split" for={`${uid}-split`} hint="Prefers untouched test when available.">
                <Select id={`${uid}-split`} bind:value={s.evalSplit} options={SPLIT_OPTIONS} disabled={s.evaluating.get()} />
              </Field>
              <Field label="Pinned imgsz" for={`${uid}-imgsz`} hint="Identical for both runs.">
                <Input id={`${uid}-imgsz`} type="number" min={32} max={2048} step={32} suffix="px" bind:value={s.evalImgsz} disabled={s.evaluating.get()} />
              </Field>
              <Field label="Pinned conf" for={`${uid}-conf`} hint="Default 0.001 for mAP.">
                <Input id={`${uid}-conf`} type="number" min={0.0001} max={0.99} step={0.001} bind:value={s.evalConf} disabled={s.evaluating.get()} />
              </Field>
              <Field label="Pinned IoU" for={`${uid}-iou`} hint="Default 0.7 for NMS.">
                <Input id={`${uid}-iou`} type="number" min={0.05} max={0.99} step={0.05} bind:value={s.evalIou} disabled={s.evaluating.get()} />
              </Field>
            </div>

            {s.evalClassMismatch.get() ? (
              <div class="banner warn" role="status" data-eval-class-mismatch>
                <TriangleAlert size={16} aria-hidden="true" />
                <span>{s.evalClassMismatch.get()}</span>
              </div>
            ) : null}

            {s.evalError.get() ? <ErrorState error={s.evalError.get()} title="Evaluation failed" compact /> : null}

            <div class="action-row">
              {evalGateReason.get() && !s.evaluating.get() ? <p class="why-text" data-gate-why>{evalGateReason.get()}</p> : null}
              <Gate reason={evalGateReason.get()}>
                {(why) => (
                  <Button
                    variant="primary"
                    icon={GitCompareArrows}
                    loading={s.evaluating.get()}
                    disabled={!!why()}
                    aria-describedby={why()}
                    data-run-eval
                    onclick={() => void s.runEvaluation()}
                  >
                    Run matched evaluation
                  </Button>
                )}
              </Gate>
            </div>
          </div>
        )}
      </Panel>

      {s.evalResult.get() ? (
        <EvalComparisonReport result={s.evalResult.get()!} context={s.evalResultContext.get()} />
      ) : null}
    </div>
  );
}

css`
  .eval-wrap, .report-wrap, .stack { display: grid; gap: var(--space-4); }
  .eval-wrap { gap: var(--space-5); }
  .three-col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-4); }
  .four-col { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-4); }
  .action-row { display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .why-text { margin-right: auto; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .summary { color: var(--text-primary); font-weight: var(--weight-medium); }
  .effective-settings { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); border: 1px solid var(--line-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .banner > :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .banner.danger { background: var(--danger-muted); border-color: color-mix(in srgb, var(--danger-solid) 45%, var(--line-panel)); }
  .banner.danger > :global(svg) { color: var(--danger-text); }
  .banner.warn { background: var(--warning-muted); border-color: color-mix(in srgb, var(--warning-solid) 35%, var(--line-panel)); }
  .banner.warn > :global(svg) { color: var(--warning-text); }
  .banner.ok { background: var(--success-muted); border-color: color-mix(in srgb, var(--success-solid) 40%, var(--line-panel)); }
  .banner.ok > :global(svg) { color: var(--success-text); }
  .banner-body { display: grid; gap: var(--space-1); min-width: 0; }
  .banner-title { font-weight: var(--weight-semibold); }
  .banner-body ul { display: grid; gap: var(--space-1); color: var(--text-secondary); }
  .table-scroll { overflow-x: auto; border: 1px solid var(--line-subtle); border-radius: var(--radius-md); }
  .class-cards { display: grid; border: 1px solid var(--line-subtle); border-radius: var(--radius-md); overflow: hidden; }
  .class-card { display: grid; gap: var(--space-1); padding: var(--space-3); border-bottom: 1px solid var(--line-subtle); }
  .class-card:last-child { border-bottom: 0; }
  .class-card-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
  .class-card-name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .class-card-meta { display: flex; flex-wrap: wrap; gap: var(--space-3); font-size: var(--type-sm-size); color: var(--text-primary); }
  .regressed-row { background: color-mix(in srgb, var(--danger-muted) 45%, transparent); }
  .delta-pos { color: var(--success-text); font-weight: var(--weight-medium); }
  .delta-neg { color: var(--danger-text); font-weight: var(--weight-medium); }
  @media (max-width: 1023px) { .three-col, .four-col { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 767px) { .three-col, .four-col { grid-template-columns: minmax(0, 1fr); } }
`;
