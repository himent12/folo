// Step 4 of Video Active Learning: honest matched-settings before/after evaluation, disclosures, and per-class regression table.
import CircleAlert from '$icons/circle-alert';
import GitCompareArrows from '$icons/git-compare-arrows';
import { computed, createUniqueId, css, For, MediaQuery } from 'fw';
import type { Split } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { count, metric, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import ErrorState from '$lib/ui/ErrorState';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Stat from '$lib/ui/Stat';
import type { EvaluateBeforeAfterResult } from '$lib/video/handoff';
import type { PerClassDeltaStatus } from '$lib/video/ranking';
import { Banner, ChoiceField, checkpointPicker, Fields, NumberField, resourceOptions, StepAction } from './Controls';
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
  const extraEffectiveDiffs = computed(() =>
    r().beforeSnapshot.effective === undefined && r().afterSnapshot.effective === undefined
      ? describeEffectiveMismatch(r().beforeReport.effective, r().afterReport.effective)
      : []
  );
  const settingDifferences = () => [...cmp().settingDifferences, ...extraEffectiveDiffs.get()];
  const matched = computed(() => cmp().settingsMatched && extraEffectiveDiffs.get().length === 0);
  const classLabel = () => matched.get() ? 'Per-class before and after metrics' : 'Unmatched per-class metrics';
  const statusBadge = (status: PerClassDeltaStatus) => {
    const meta = CLASS_STATUS_META[status];
    return <Badge tone={meta.tone}>{meta.label}</Badge>;
  };
  const metricStat = (key: keyof typeof props.result.comparison.deltas, label: string) => {
    const before = () => metric(r().beforeSnapshot[key]);
    const after = () => metric(r().afterSnapshot[key]);
    return <Stat label={label} value={after()} sub={matched.get()
      ? `${before()} → ${after()} (${formatSignedPp(cmp().deltas[key])})`
      : `Before ${before()} · After ${after()}`} />;
  };
  const verdictKey = () => (matched.get() ? cmp().verdict : 'unmatched');
  const verdict = () => VERDICT_META[verdictKey()];
  const summaryText = () => (
    !matched.get() && cmp().settingsMatched
      ? `Settings did not match (${settingDifferences().length} difference${settingDifferences().length === 1 ? '' : 's'}); re-run both models with identical split, imgsz, conf, iou, and effective inference settings before judging improvement.`
      : cmp().summary
  );
  const matchedEffective = () => (matched.get() ? (r().beforeReport.effective ?? r().beforeSnapshot.effective ?? null) : null);
  const datasetLabel = () => props.context?.datasetName || r().beforeReport.dataset_name || r().beforeReport.dataset_id;
  const beforeLabel = () => props.context?.beforeModelName || r().beforeSnapshot.modelName;
  const afterLabel = () => props.context?.afterModelName || r().afterSnapshot.modelName;

  return (
    <div class="report-wrap" data-eval-report data-verdict={verdictKey()} data-split-role={cmp().splitRole}>
      {cmp().disclosure ? (
        <Banner tone="warn" data-eval-disclosure={cmp().splitRole}><span>{cmp().disclosure}</span></Banner>
      ) : matched.get() && cmp().splitRole === 'untouched_test' ? (
        <Banner tone="ok" data-eval-untouched=""><span>Evaluated on the untouched test holdout with matched settings across both models.</span></Banner>
      ) : null}

      {!matched.get() ? (
        <Banner tone="danger" icon={CircleAlert} data-eval-unmatched="">
          <div class="banner-body">
            <p class="banner-title">Unmatched evaluation settings ({count(settingDifferences().length, 'difference')})</p>
            <ul>
              <For each={settingDifferences()} key={(d) => d}>{(d) => <li>{d()}</li>}</For>
            </ul>
          </div>
        </Banner>
      ) : null}

      <Panel
        title={matched.get() ? 'Matched before / after result' : 'Unmatched before / after evaluation'}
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
              <span>{matched.get() ? 'Settings matched' : 'Settings unmatched — deltas suppressed'}</span>
            </Meta>
          </div>

          {matched.get() && cmp().regressedClasses.length > 0 ? (
            <Banner tone="warn" data-regressed-classes=""><span>Regressed classes: {cmp().regressedClasses.join(', ')}.</span></Banner>
          ) : null}

          <KpiStrip label={matched.get() ? 'Aggregate metric deltas' : 'Individual run metrics (unmatched)'}>
            {metricStat('map50_95', 'mAP50-95')}
            {metricStat('map50', 'mAP50')}
            {metricStat('precision', 'Precision')}
            {metricStat('recall', 'Recall')}
          </KpiStrip>

          {phone.current ? (
            <ul class="class-cards" aria-label={classLabel()} data-per-class-table>
              <For each={cmp().perClass} key={(c) => c.class}>
                {(c) => (
                  <li class="class-card" class:regressed-row={matched.get() && c().status === 'regressed'} data-class-row={c().name}>
                    <div class="class-card-head">
                      <span class="class-card-name">{c().name}</span>
                      {matched.get() ? statusBadge(c().status) : null}
                    </div>
                    <div class="class-card-meta num">
                      <span class="muted">Before {metric(c().before?.map50_95)}</span>
                      <span>After {metric(c().after?.map50_95)}</span>
                      {matched.get() ? (
                        <span class:delta-pos={(c().deltaMap50_95 ?? 0) > 0.001} class:delta-neg={(c().deltaMap50_95 ?? 0) < -0.001}>
                          {formatSignedPp(c().deltaMap50_95)}
                        </span>
                      ) : null}
                    </div>
                  </li>
                )}
              </For>
            </ul>
          ) : (
            <div class="table-scroll">
              <table class="table dense" aria-label={classLabel()} data-per-class-table>
                <thead>
                  <tr>
                    <th scope="col">Class</th>
                    <th scope="col" class="r" style:width={matched.get() ? '104px' : '112px'}>Before mAP</th>
                    <th scope="col" class="r" style:width={matched.get() ? '104px' : '112px'}>After mAP</th>
                    {matched.get() ? (
                      <>
                        <th scope="col" class="r" style:width="96px">Δ mAP50-95</th>
                        <th scope="col" class="r hide-sm" style:width="96px">Δ mAP50</th>
                        <th scope="col" class="r hide-md" style:width="96px">Δ Prec</th>
                        <th scope="col" class="r hide-md" style:width="96px">Δ Recall</th>
                        <th scope="col" style:width="104px">Status</th>
                      </>
                    ) : (
                      <>
                        <th scope="col" class="r hide-sm" style:width="112px">Before mAP50</th>
                        <th scope="col" class="r hide-sm" style:width="112px">After mAP50</th>
                        <th scope="col" class="r hide-md" style:width="104px">Before Prec</th>
                        <th scope="col" class="r hide-md" style:width="104px">After Prec</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody>
                  <For each={cmp().perClass} key={(c) => c.class}>
                    {(c) => (
                      <tr class:regressed-row={matched.get() && c().status === 'regressed'} data-class-row={c().name}>
                        <td>{c().name}</td>
                        <td class="r num muted">{metric(c().before?.map50_95)}</td>
                        <td class="r num">{metric(c().after?.map50_95)}</td>
                        {matched.get() ? (
                          <>
                            <td class="r num" class:delta-pos={(c().deltaMap50_95 ?? 0) > 0.001} class:delta-neg={(c().deltaMap50_95 ?? 0) < -0.001}>
                              {formatSignedPp(c().deltaMap50_95)}
                            </td>
                            <td class="r num hide-sm">{formatSignedPp(c().deltaMap50)}</td>
                            <td class="r num hide-md">{formatSignedPp(c().deltaPrecision)}</td>
                            <td class="r num hide-md">{formatSignedPp(c().deltaRecall)}</td>
                            <td>{statusBadge(c().status)}</td>
                          </>
                        ) : (
                          <>
                            <td class="r num muted hide-sm">{metric(c().before?.map50)}</td>
                            <td class="r num hide-sm">{metric(c().after?.map50)}</td>
                            <td class="r num muted hide-md">{metric(c().before?.precision)}</td>
                            <td class="r num hide-md">{metric(c().after?.precision)}</td>
                          </>
                        )}
                      </tr>
                    )}
                  </For>
                </tbody>
              </table>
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
    resourceOptions(s.datasets.data, (d) => `${num(d.splits.train)}/${num(d.splits.val)}/${num(d.splits.test)}`),
  );

  const checkpoint = checkpointPicker(s.models, s.evaluating);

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
            <Fields columns={3}>
              <ChoiceField label="Evaluation dataset" id={`${uid}-ds`}
                value={s.evalDatasetId} options={datasetOptions.get()} disabled={s.evaluating.get() || !datasetOptions.get().length} />
              {checkpoint(`${uid}-before`, 'Before model (baseline)', s.evalBeforeModelId, s.evalImgsz)}
              {checkpoint(`${uid}-after`, 'After model (candidate)', s.evalAfterModelId)}
            </Fields>

            <Fields columns={4}>
              <ChoiceField label="Split" id={`${uid}-split`} hint="Prefers untouched test when available."
                value={s.evalSplit} options={SPLIT_OPTIONS} disabled={s.evaluating.get()} />
              <NumberField label="Pinned imgsz" id={`${uid}-imgsz`} hint="Identical for both runs." min={32} max={2048} step={32} suffix="px" value={s.evalImgsz} disabled={s.evaluating.get()} />
              <NumberField label="Pinned conf" id={`${uid}-conf`} hint="Default 0.001 for mAP." min={0.0001} max={0.99} step={0.001} value={s.evalConf} disabled={s.evaluating.get()} />
              <NumberField label="Pinned IoU" id={`${uid}-iou`} hint="Default 0.7 for NMS." min={0.05} max={0.99} step={0.05} value={s.evalIou} disabled={s.evaluating.get()} />
            </Fields>

            {s.evalClassMismatch.get() ? (
              <Banner tone="warn" data-eval-class-mismatch=""><span>{s.evalClassMismatch.get()}</span></Banner>
            ) : null}

            {s.evalError.get() ? <ErrorState error={s.evalError.get()} title="Evaluation failed" compact /> : null}

            <StepAction reason={evalGateReason.get()} loading={s.evaluating.get()}
              variant="primary" icon={GitCompareArrows} data-run-eval onclick={() => void s.runEvaluation()}
            >
              Run matched evaluation
            </StepAction>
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
  .summary { color: var(--text-primary); font-weight: var(--weight-medium); }
  .effective-settings { font-size: var(--type-sm-size); color: var(--text-secondary); }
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
`;
