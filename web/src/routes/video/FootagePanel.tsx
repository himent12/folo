// Step 1 of Video Active Learning: multi-clip video picker/dropzone, synthetic demo loader, model/runtime & sampling controls, and live scan progress.
import Film from '$icons/film';
import FlaskConical from '$icons/flask-conical';
import Info from '$icons/info';
import Play from '$icons/play';
import Square from '$icons/square';
import Trash2 from '$icons/trash-2';
import TriangleAlert from '$icons/triangle-alert';
import Upload from '$icons/upload';
import { computed, createUniqueId, css, For, MediaQuery } from 'fw';
import { hub } from '$lib/api/index';
import { media } from '$lib/design/tokens';
import { count, duration } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Segmented, { type SegmentedOption } from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import Viewfinder from '$lib/ui/Viewfinder';
import { VIDEO_ACCEPT } from '../playground/media';
import { CLIP_ROLE_OPTIONS, formatClipDuration, NONE_OPTION, PHASE_LABEL, type RuntimeChoice } from './helpers';
import type { VideoWorkflowState } from './state';

const MULTI_VIDEO_ACCEPT = `video/*,${VIDEO_ACCEPT}`;

export default function FootagePanel(props: { s: VideoWorkflowState }) {
  const s = props.s;
  const uid = createUniqueId();
  const phone = new MediaQuery(media.phone, false);
  let fileInput!: HTMLInputElement;

  const modelOptions = computed(() =>
    (s.models.data ?? []).map((m) => ({
      value: m.id,
      label: `${m.name} (${m.arch}, ${count(m.classes.length, 'class')})`,
    })),
  );
  const compareOptions = computed(() => [
    { value: NONE_OPTION, label: 'None (single model)' },
    ...(s.models.data ?? [])
      .filter((m) => m.id !== s.primaryModelId.get())
      .map((m) => ({ value: m.id, label: `${m.name} (${m.arch})` })),
  ]);

  const runtimeOptions = computed<SegmentedOption<RuntimeChoice>[]>(() => {
    const noWasm = s.wasmDisabledReason.get();
    return [
      { value: 'server', label: 'Server (/api/predict)' },
      { value: 'webgpu', label: 'Browser WebGPU', disabled: !!noWasm || !s.webgpu, tip: noWasm ?? (!s.webgpu ? 'WebGPU is not available in this browser.' : undefined) },
      { value: 'cpu', label: 'Browser CPU (WASM)', disabled: !!noWasm, tip: noWasm ?? undefined },
    ];
  });

  const scanGateReason = computed(() => {
    if (s.scanning.get()) return 'Scan is running';
    if (!s.readyClips.get().length) return 'Add at least one ready video clip first';
    if (!s.primaryModel.get()) return 'Select a primary detector model first';
    return null;
  });

  const scanProgressFrac = computed(() => {
    const p = s.scanProgress.get();
    if (!p) return 0;
    if (p.phase === 'done') return 1;
    if (p.phase === 'ranking' || p.phase === 'encoding') return 0.95;
    return p.totalSamples > 0 ? Math.min(0.92, p.processedSamples / p.totalSamples) : 0.05;
  });

  function onDrop(e: DragEvent) {
    e.preventDefault();
    s.dragging.set(false);
    if (s.scanning.get()) return;
    const files = [...(e.dataTransfer?.files ?? [])];
    if (files.length) void s.addFiles(files);
  }

  return (
    <div class="footage-grid" data-step-panel="footage">
      <input
        ref={(el) => (fileInput = el)}
        type="file"
        accept={MULTI_VIDEO_ACCEPT}
        multiple
        class="sr-only"
        tabindex={-1}
        aria-hidden="true"
        data-video-file-input
        onchange={(e) => {
          const files = [...(e.currentTarget.files ?? [])];
          if (files.length) void s.addFiles(files);
          e.currentTarget.value = '';
        }}
      />

      {s.handoffNote.get() ? (
        <div class="banner info" role="status" data-handoff-banner>
          <Info size={16} aria-hidden="true" />
          <span>{s.handoffNote.get()}</span>
        </div>
      ) : null}

      <Panel
        title="1. Footage clips"
        meta={s.clips.get().length ? count(s.clips.get().length, 'clip') : undefined}
        actions={() => (
          <>
            {s.clips.get().length ? (
              <>
                <Button size="sm" variant="secondary" icon={Upload} disabled={s.scanning.get()} onclick={() => fileInput.click()}>Add clips</Button>
                <Button size="sm" variant="ghost" icon={Trash2} disabled={s.scanning.get()} onclick={() => s.clearClips()}>Clear all</Button>
              </>
            ) : null}
          </>
        )}
      >
        <div
          class="drop-zone"
          class:dragging={s.dragging.get()}
          ondragover={(e) => { if (!s.scanning.get() && e.dataTransfer?.types.includes('Files')) { e.preventDefault(); s.dragging.set(true); } }}
          ondragleave={(e) => { const next = e.relatedTarget as Node | null; if (!next || !(e.currentTarget as HTMLElement).contains(next)) s.dragging.set(false); }}
          ondrop={onDrop}
        >
          {s.clips.get().length === 0 ? (
            <Viewfinder
              dragging={s.dragging.get()}
              title="Drop local video clips here"
              description={() => <>MP4, WebM or MOV. Add multiple clips to keep train, validation, and untouched test splits completely separated by clip.</>}
              actions={() => (
                <>
                  <Button variant="primary" icon={Film} onclick={() => fileInput.click()}>Choose video clips</Button>
                  {hub.api.mock ? (
                    <>
                      <Button variant="secondary" icon={FlaskConical} data-load-demo="three-clip" onclick={() => s.loadDemoClips('three_clip_demo')}>Load 3-clip synthetic demo</Button>
                      <Button variant="ghost" icon={FlaskConical} data-load-demo="looped-stress" onclick={() => s.loadDemoClips('looped_stress')}>Load 30-min looped stress fixture</Button>
                    </>
                  ) : null}
                </>
              )}
            />
          ) : (
            <div class="clip-list-wrap">
              {phone.current ? (
                <ul class="clip-cards" aria-label="Selected video clips">
                  <For each={s.clips.get()} key={(c) => c.id}>
                    {(c) => (
                      <li class="clip-card" data-clip-row={c().clip}>
                        <div class="clip-card-head">
                          <div class="clip-name">
                            <Ident value={c().clip} kind="id" />
                            {c().syntheticKind !== 'none' ? <Badge tone="outline">Synthetic</Badge> : null}
                            {c().loading ? <Badge tone="neutral">Reading…</Badge> : null}
                          </div>
                          <Button
                            size="sm"
                            variant="ghost"
                            icon={Trash2}
                            disabled={s.scanning.get()}
                            aria-label={`Remove ${c().clip}`}
                            onclick={() => s.removeClip(c().id)}
                          />
                        </div>
                        <div class="clip-card-meta num">
                          <span>{c().loading ? '…' : formatClipDuration(c().durationMs)}</span>
                          {c().width && c().height ? <span>{c().width}×{c().height}</span> : null}
                          {c().fps ? <span>{c().fps} fps</span> : null}
                        </div>
                        {c().error ? <span class="sub clip-err">{c().error}</span> : null}
                        <Select
                          size="sm"
                          label={`Split role for ${c().clip}`}
                          value={c().role}
                          options={CLIP_ROLE_OPTIONS}
                          disabled={s.scanning.get()}
                          onchange={(role) => s.setClipRole(c().id, role)}
                        />
                      </li>
                    )}
                  </For>
                </ul>
              ) : (
                <table class="table clips-table" aria-label="Selected video clips">
                  <thead>
                    <tr>
                      <th scope="col">Clip</th>
                      <th scope="col" class="r" style:width="96px">Duration</th>
                      <th scope="col" class="r hide-sm" style:width="112px">Resolution</th>
                      <th scope="col" class="r hide-md" style:width="80px">FPS</th>
                      <th scope="col" style:width="168px">Split role</th>
                      <th scope="col" class="r" style:width="56px"><span class="sr-only">Actions</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={s.clips.get()} key={(c) => c.id}>
                      {(c) => (
                        <tr data-clip-row={c().clip}>
                          <td>
                            <div class="clip-name">
                              <Ident value={c().clip} kind="id" />
                              {c().syntheticKind !== 'none' ? <Badge tone="outline">Synthetic</Badge> : null}
                              {c().loading ? <Badge tone="neutral">Reading…</Badge> : null}
                            </div>
                            {c().error ? <span class="sub clip-err">{c().error}</span> : null}
                          </td>
                          <td class="r num">{c().loading ? '…' : formatClipDuration(c().durationMs)}</td>
                          <td class="r num muted hide-sm">{c().width && c().height ? `${c().width}×${c().height}` : '—'}</td>
                          <td class="r num muted hide-md">{c().fps ? `${c().fps}` : '—'}</td>
                          <td>
                            <Select
                              size="sm"
                              label={`Split role for ${c().clip}`}
                              value={c().role}
                              options={CLIP_ROLE_OPTIONS}
                              disabled={s.scanning.get()}
                              onchange={(role) => s.setClipRole(c().id, role)}
                            />
                          </td>
                          <td class="r">
                            <Button
                              size="sm"
                              variant="ghost"
                              icon={Trash2}
                              disabled={s.scanning.get()}
                              aria-label={`Remove ${c().clip}`}
                              onclick={() => s.removeClip(c().id)}
                            />
                          </td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              )}

              {hub.api.mock ? (
                <div class="demo-bar">
                  <Button size="sm" variant="ghost" icon={FlaskConical} disabled={s.scanning.get()} data-load-demo="three-clip" onclick={() => s.loadDemoClips('three_clip_demo')}>3-clip synthetic demo</Button>
                  <Button size="sm" variant="ghost" icon={FlaskConical} disabled={s.scanning.get()} data-load-demo="looped-stress" onclick={() => s.loadDemoClips('looped_stress')}>30-min looped stress fixture</Button>
                </div>
              ) : null}
            </div>
          )}
        </div>

        {s.hasLoopedStressClip.get() ? (
          <div class="banner warn" role="status" data-synthetic-warning>
            <TriangleAlert size={16} aria-hidden="true" />
            <span>
              Synthetic 30-minute looped stress fixture (60× repeated 30 s segment) for testing bounded burst sampling,
              cancellation, and near-duplicate rejection. Never use looped repeats to claim real accuracy improvement.
            </span>
          </div>
        ) : s.hasSyntheticClips.get() ? (
          <div class="banner info" role="status" data-synthetic-note>
            <FlaskConical size={16} aria-hidden="true" />
            <span>
              Synthetic demo footage (fixed-camera 800×450 court fixtures) loaded so you can exercise scanning,
              anti-leakage splitting, and Labeling handoff without external MP4 files.
            </span>
          </div>
        ) : null}
      </Panel>

      <Panel title="2. Detector & sampling settings">
        {s.models.error && !s.models.data ? (
          <ErrorState error={s.models.error} title="Could not load models" retry={() => s.models.refresh()} compact />
        ) : s.models.data && s.models.data.length === 0 ? (
          <div class="banner warn" role="status">
            <TriangleAlert size={16} aria-hidden="true" />
            <span>No trained models are available yet. Train or register a detector model before scanning video frames.</span>
          </div>
        ) : (
          <div class="settings-form">
            <div class="two-col">
              <Field label="Primary detector" for={`${uid}-primary`} hint="Runs on sampled video frames to detect uncertainty and disappearing tracks.">
                <Select
                  id={`${uid}-primary`}
                  bind:value={s.primaryModelId}
                  options={modelOptions.get()}
                  disabled={s.scanning.get() || !modelOptions.get().length}
                />
              </Field>
              <Field label="Comparison model" for={`${uid}-compare`} optional hint="Optional second model to mine frame-level disagreement.">
                <Select
                  id={`${uid}-compare`}
                  bind:value={s.compareModelId}
                  options={compareOptions.get()}
                  disabled={s.scanning.get() || !modelOptions.get().length}
                />
              </Field>
            </div>

            {s.compareClassWarning.get() ? (
              <div class="banner warn" role="status" data-compare-class-warning>
                <TriangleAlert size={16} aria-hidden="true" />
                <span>{s.compareClassWarning.get()}</span>
              </div>
            ) : null}

            <Field label="Inference runtime" hint="Choose server /api/predict or in-browser folo-wasm when bundled.">
              <Segmented label="Inference runtime" wrap bind:value={s.runtime} options={runtimeOptions.get()} disabled={s.scanning.get()} />
            </Field>

            <div class="four-col">
              <Field label="Review budget" for={`${uid}-budget`} hint="Max ranked hard frames.">
                <Input id={`${uid}-budget`} type="number" min={1} max={500} bind:value={s.reviewBudget} disabled={s.scanning.get()} />
              </Field>
              <Field label="Max sampled frames" for={`${uid}-max-samples`} hint="Upper bound per scan.">
                <Input id={`${uid}-max-samples`} type="number" min={4} max={2000} bind:value={s.maxSamples} disabled={s.scanning.get()} />
              </Field>
              <Field label="Guard gap" for={`${uid}-gap`} hint="Cross-split temporal buffer.">
                <Input id={`${uid}-gap`} type="number" min={0} max={300} suffix="s" bind:value={s.guardGapSec} disabled={s.scanning.get()} />
              </Field>
              <Field label="Dedup dHash threshold" for={`${uid}-dhash`} hint="Hamming distance (default 6).">
                <Input id={`${uid}-dhash`} type="number" min={0} max={24} bind:value={s.dedupDhashDistance} disabled={s.scanning.get()} />
              </Field>
            </div>

            <Switch
              id={`${uid}-luma`}
              label="Verify dHash collisions with local 64×36 luminance"
              hint="Enabled by default so fixed-camera frames with moving subjects are not mistakenly collapsed as duplicates."
              bind:checked={s.dedupLocalLuma}
              disabled={s.scanning.get()}
            />

            {s.scanProgress.get() && s.scanning.get() ? (
              <div class="scan-progress" role="status" aria-live="polite" data-scan-progress>
                <div class="progress-head">
                  <div class="progress-title">
                    <Badge tone="accent">{PHASE_LABEL[s.scanProgress.get()!.phase]}</Badge>
                    <Ident value={s.scanProgress.get()!.clipName} kind="id" />
                  </div>
                  <Button size="sm" variant="danger" icon={Square} data-cancel-scan onclick={() => s.cancelScan()}>Cancel scan</Button>
                </div>
                <Progress value={scanProgressFrac.get()} label="Video scan progress" />
                <div class="progress-meta num">
                  <Meta>
                    <span>{s.scanProgress.get()!.processedSamples} / {s.scanProgress.get()!.totalSamples || '?'} samples</span>
                    <span>{count(s.scanProgress.get()!.candidatesFound, 'candidate')}</span>
                    <span>Elapsed {duration(s.scanElapsedMs.get() / 1000)}</span>
                  </Meta>
                </div>
              </div>
            ) : null}

            {s.scanCancelled.get() && !s.scanning.get() ? (
              <div class="banner info" role="status" data-scan-cancelled>
                <Info size={16} aria-hidden="true" />
                <span>
                  Scan cancelled after {count(s.scanProgress.get()?.processedSamples ?? 0, 'frame')}.
                  Clips and settings are preserved so you can adjust or re-run.
                </span>
              </div>
            ) : null}

            {s.scanError.get() ? <ErrorState error={s.scanError.get()} title="Video scan failed" compact /> : null}

            <div class="scan-actions">
              {scanGateReason.get() && !s.scanning.get() ? <p class="gate-why" data-gate-why>{scanGateReason.get()}</p> : null}
              <Gate reason={scanGateReason.get()}>
                {(why) => (
                  <Button
                    variant="primary"
                    icon={Play}
                    loading={s.scanning.get()}
                    disabled={!!why()}
                    aria-describedby={why()}
                    data-start-scan
                    onclick={() => void s.startScan()}
                  >
                    Scan clips
                  </Button>
                )}
              </Gate>
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}

css`
  .footage-grid { display: grid; gap: var(--space-5); }
  .drop-zone { border-radius: var(--radius-md); background: var(--bg-inset); transition: background-color var(--dur-fast) var(--ease-standard); }
  .drop-zone.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .clip-list-wrap { background: var(--bg-panel); border-radius: var(--radius-md); overflow-x: auto; }
  .clip-cards { display: grid; }
  .clip-card { display: grid; gap: var(--space-2); padding: var(--space-3); border-bottom: 1px solid var(--line-subtle); }
  .clip-card:last-child { border-bottom: 0; }
  .clip-card-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); min-width: 0; }
  .clip-card-meta { display: flex; flex-wrap: wrap; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .clip-name { display: inline-flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); min-width: 0; overflow-wrap: anywhere; }
  .clip-err { color: var(--danger-text); }
  .demo-bar { display: flex; flex-wrap: wrap; gap: var(--space-2); padding: var(--space-2) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .settings-form { display: grid; gap: var(--space-4); }
  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .four-col { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-4); }
  .banner { display: flex; align-items: flex-start; gap: var(--space-3); margin-top: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); border: 1px solid var(--line-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .footage-grid > .banner { margin-top: 0; }
  .banner :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .banner.info { background: var(--bg-raised); }
  .banner.info :global(svg) { color: var(--info-text); }
  .banner.warn { background: var(--warning-muted); border-color: color-mix(in srgb, var(--warning-solid) 35%, var(--line-panel)); }
  .banner.warn :global(svg) { color: var(--warning-text); }
  .scan-progress { display: grid; gap: var(--space-2); padding: var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-panel); }
  .progress-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2); }
  .progress-title { display: inline-flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .progress-meta { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .scan-actions { display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .gate-why { margin-right: auto; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 1023px) { .four-col { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 767px) { .two-col, .four-col { grid-template-columns: minmax(0, 1fr); } }
`;
