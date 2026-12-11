/** Entry detail sections: Score, Accuracy, Robustness, Calibration, Self-labeling, Localization, and RunningPanel. */
import Check from '$icons/check';
import ChevronDown from '$icons/chevron-down';
import Repeat from '$icons/repeat';
import { computed, css, effect, For, MediaQuery, signal } from 'fw';
import type { Bench, BenchCatalog, BenchEntry, BenchResult } from '$lib/api/types';
import { AXIS_ASKS, AXIS_NAME, GROUP_NAME, SEVERITIES, TARGET_PRECISION } from '$lib/bench/rules';
import { axisShares, localizationAxis, MIN_LABELS } from '$lib/bench/score';
import { unitTop } from '$lib/charts/domain';
import Histogram from '$lib/charts/Histogram.tsx';
import XYChart from '$lib/charts/XYChart';
import type { XYSeries } from '$lib/charts/xy';
import { media } from '$lib/design/tokens';
import { atBestF1, conf, count, metric, num, pct } from '$lib/format';
import { prefs } from '$lib/prefs';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Skeleton from '$lib/ui/Skeleton';
import { tooltip } from '$lib/ui/tooltip';
import { rampFlip } from '$lib/charts/rampInk';
import { axisColor, binAtConfidence, byWorstKept, heatShare, labelCurves, labelPointAt, RELIABILITY_X, reliabilityPoints, reliabilityStrip, severityDomain, severityPoints } from '../charts';
import { unitTick } from '../dialogForm';
import Preview from '../Preview';
import {
  axisPoints, axisRaw, axisWhyNot, bestF1Conf, calibrationReading, fine, givesNone, intervalReading, intervalText,
  keptText, labelsText, partialWhy, perImageText, progressFacts, progressShare, READINESS, READINESS_MEANS, receiving,
  robustnessReading, roundToTotal, scoreText, selfLabelReading, share, shareApart, sharesNote,
} from '../words';

const ordinal = (n: number) => `${n}${n % 10 === 1 && n % 100 !== 11 ? 'st' : n % 10 === 2 && n % 100 !== 12 ? 'nd' : n % 10 === 3 && n % 100 !== 13 ? 'rd' : 'th'}`;
const ACC_SHOWN = 10;
const ACC_TICKS = [0, 0.25, 0.5, 0.75, 1];
const clampPct = (v: number) => `${(Math.max(0, Math.min(1, v)) * 100).toFixed(2)}%`;
const CAL_TONE = { close: 'Well calibrated', over: 'Overconfident', under: 'Underconfident' } as const;
const LOC_EDGES = Array.from({ length: 11 }, (_, i) => +(0.5 + i * 0.05).toFixed(2));
const passWord = (st: string) => (st === 'done' ? 'done' : st === 'now' ? 'running now' : 'to come');
const ROB_PLOT = 200;
const ROB_KEYS: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
const fmtW = (w: number) => `×${num(w, w % 1 ? 1 : 0)}`;

export function ScoreSection(props: { entry: BenchEntry; bench: Bench; result: BenchResult | undefined; rank: { at: number; of: number } | null }) {
  const score = computed(() => props.entry.score!);
  const shares = computed(() => axisShares(score.get().axes));
  const points = computed(() => {
    const axes = score.get().axes, p = axisPoints(axes);
    const shown = roundToTotal(axes.map((a) => p[a.axis]), Number(scoreText(score.get().total).replace(/,/g, '')));
    return Object.fromEntries(axes.map((a, i) => [a.axis, shown[i] ?? null])) as Record<string, number | null>;
  });
  const note = computed(() => sharesNote(score.get().axes));

  return (
    <Panel title="Score" meta="0–100, the weighted mean of five axes" id="score">
      <div class="score">
        <div class="hero">
          <p class="total num"><span class="big">{scoreText(score.get().total)}</span><span class="of">of 100</span></p>
          <span class="stack" aria-hidden="true">
            <For each={score.get().axes} key={(a) => a.axis}>
              {(a) => <>{points.get()[a().axis] ? <span class="seg" style:width={`${points.get()[a().axis]}%`} style:background={axisColor(a().axis)} use:tooltip={`${AXIS_NAME[a().axis]} +${num(points.get()[a().axis], 1)}`} /> : null}</>}
            </For>
          </span>
          {props.rank ? <p class="rank num">{ordinal(props.rank.at)} of {props.rank.of} on this benchmark</p> : null}
          {score.get().partial ? <p class="partial"><span class="p-word">Partial</span> {partialWhy(props.entry, props.bench).replace(/^Partial: /, '')}</p> : <p class="complete">Complete: every image, every condition of the plan, every axis.</p>}
        </div>

        <div class="rows" role="table" aria-label="The score's axes">
          <div class="r head" role="row">
            <span role="columnheader">Axis</span><span role="columnheader" class="c-bar">Value, 0–1</span>
            <span role="columnheader" class="c-raw">Measured as</span><span role="columnheader" class="c-w">Weight</span><span role="columnheader" class="c-pts">Points</span>
          </div>
          <For each={score.get().axes} key={(a) => a.axis}>
            {(a) => {
              const measured = () => a().value !== null;
              return (
                <div class="r" class:none={!measured()} role="row" data-axis={a().axis}>
                  <span class="c-name" role="cell"><span class="nm">{AXIS_NAME[a().axis]}</span><span class="asks">{AXIS_ASKS[a().axis]}</span></span>
                  {measured() ? (
                    <>
                      <span class="c-bar" role="cell">
                        <span class="bar" aria-hidden="true"><span class="fill" style:background={axisColor(a().axis)} style:width={clampPct(a().value!)} /></span>
                        <span class="c-v num">{num(a().value, 2)}</span>
                      </span>
                      <span class="c-raw" role="cell">{props.result ? axisRaw(a().axis, props.result, props.entry.scored) : <Skeleton w="120px" h="12px" />}</span>
                    </>
                  ) : <span class="c-why" role="cell"><span class="nm-not">Not measured.</span> {axisWhyNot(a().axis, props.entry, props.bench)}</span>}
                  <span class="c-w num" role="cell">
                    <span class="w-word">weight </span>{pct(measured() ? shares.get()[a().axis] : a().weight, 0)}
                    {measured() && Math.abs(shares.get()[a().axis] - a().weight) > 1e-6 ? <span class="base">{pct(a().weight, 0)} in the plan</span> : null}
                  </span>
                  <span class="c-pts num" role="cell">{points.get()[a().axis] !== null ? `+${num(points.get()[a().axis], 1)}` : <span class="faint">—</span>}</span>
                </div>
              );
            }}
          </For>
          <div class="r sum" role="row">
            <span class="c-name" role="cell"><span class="nm">Score</span></span>
            <span class="c-sumline" role="cell">{note.get() ?? 'The five rows add up to the score.'}</span>
            <span class="c-pts num" role="cell">{scoreText(score.get().total)}</span>
          </div>
        </div>
      </div>
    </Panel>
  );
}

export function AccuracySection(props: { result: BenchResult; entry: BenchEntry; bench: Bench }) {
  const a = computed(() => props.result.accuracy);
  const missing = computed(() => new Set(props.entry.missing_classes.map((c) => c.toLowerCase())));
  const classes = computed(() => {
    const names = props.bench.classes, miss = missing.get();
    return a.get().per_class
      .map((c) => ({ ...c, name: names[c.class] ?? `class ${c.class}`, unknown: miss.has((names[c.class] ?? '').toLowerCase()) }))
      .sort((x, y) => Number(x.unknown) - Number(y.unknown) || y.map50_95 - x.map50_95 || x.name.localeCompare(y.name));
  });
  const barTop = computed(() => { const best = Math.max(0, ...a.get().per_class.map((c) => c.map50_95)); return best >= 0.5 ? 1 : unitTop(best); });
  const all = signal(false);
  const visible = computed(() => (all.get() ? classes.get() : classes.get().slice(0, ACC_SHOWN)));
  const metrics = computed(() => { const x = a.get(); return [['mAP50', x.map50], ['mAP75', x.map75], ['Precision', x.precision], ['Recall', x.recall], ['F1', x.f1]] as const; });
  const sizes = computed(() => [{ name: 'Small', range: 'under 32² px', v: a.get().map_small }, { name: 'Medium', range: '32²–96² px', v: a.get().map_medium }, { name: 'Large', range: 'over 96² px', v: a.get().map_large }]);

  return (
    <Panel title="Accuracy" meta="on the unchanged images" id="accuracy">
      <div class="acc">
        <div class="left">
          <div class="acc-head">
            <p class="hv"><span class="value num">{metric(a.get().map50_95)}</span><span class="unit">mAP50-95</span></p>
            <p class="ci num">95% interval {intervalText(a.get().ci95)}</p>
          </div>
          <div class="strip" role="img" aria-label={`mAP50-95 ${metric(a.get().map50_95)} with its 95% interval ${intervalText(a.get().ci95)}, on a scale from 0 to 1`}>
            <span class="track" />
            <span class="iv" style:left={clampPct(a.get().ci95[0])} style:width={`calc(${clampPct(a.get().ci95[1])} - ${clampPct(a.get().ci95[0])})`} />
            <span class="pt" style:left={clampPct(a.get().map50_95)} />
            <For each={ACC_TICKS} key={(t) => t}>{(t) => <span class="tk num" style:left={clampPct(t())}>{unitTick(t())}</span>}</For>
          </div>
          <p class="reading">{intervalReading(a.get().ci95, props.entry.images)}</p>
          <dl class="kv c5 acc-kv"><For each={metrics.get()} key={([k]) => k}>{(m) => <div><dt>{m()[0]}</dt><dd class="num">{metric(m()[1])}</dd></div>}</For></dl>
          <p class="cap">
            {!props.entry.scored ? `Precision, recall and F1 of all its boxes (it ${givesNone(props.entry)}), class means.`
              : bestF1Conf(a.get()) === null ? 'F1 is 0 at every confidence, so there is no best-F1 confidence.'
              : `Precision, recall and F1 ${atBestF1(a.get().best_conf)}, class means.`}
          </p>
          <h3 class="group-label sub-h">By object size</h3>
          <ul class="sizes" aria-label="mAP50-95 by object size">
            <For each={sizes.get()} key={(s) => s.name}>
              {(s) => (
                <li>
                  <span class="s-name">{s().name}<span class="s-range">{s().range}</span></span>
                  {s().v === null ? <span class="s-none">{props.entry.images < props.bench.images ? `None in the ${count(props.entry.images, 'image')} it ran` : 'None in this benchmark'}</span> : (
                    <><span class="bar" aria-hidden="true"><span class="fill" style:width={clampPct(s().v!)} /></span><span class="s-v num">{metric(s().v!)}</span></>
                  )}
                </li>
              )}
            </For>
          </ul>
        </div>
        <div class="right">
          <div class="pc-head"><h3 class="group-label">AP50-95 per class</h3><span class="pc-meta num">{barTop.get() < 1 ? `bars 0–${barTop.get()}` : 'bars 0–1'} · true boxes</span></div>
          <ul class="pc" aria-label="AP50-95 per class, highest first">
            <For each={visible.get()} key={(c) => c.class}>
              {(c) => (
                <li class:unknown={c().unknown}>
                  <span class="pc-name truncate" title={c().name}>{c().name}</span>
                  {c().unknown ? <span class="c-unk">Does not know this class</span> : (
                    <><span class="bar" aria-hidden="true"><span class="fill" style:width={`${(Math.min(1, c().map50_95 / barTop.get()) * 100).toFixed(2)}%`} /></span><span class="c-v num">{metric(c().map50_95)}</span></>
                  )}
                  <span class="c-n num" title={`True boxes of ${c().name}`}>{num(c().truths)}</span>
                </li>
              )}
            </For>
          </ul>
          {classes.get().length > ACC_SHOWN ? (
            <button type="button" class="more" aria-expanded={all.get()} onclick={() => all.set(!all.get())}>
              {all.get() ? `Show the first ${ACC_SHOWN}` : `Show all ${classes.get().length} classes`}<ChevronDown size={14} aria-hidden="true" />
            </button>
          ) : null}
          {props.bench.classes.length > a.get().per_class.length ? (
            <p class="cap">{props.bench.classes.length - a.get().per_class.length} of the benchmark’s {props.bench.classes.length} classes have no true box in the images it ran, so no AP.</p>
          ) : null}
        </div>
      </div>
    </Panel>
  );
}

export function CalibrationSection(props: { result: BenchResult; entry: BenchEntry; bench: Bench }) {
  const cal = computed(() => props.result.calibration), phone = new MediaQuery(media.phone, false);
  const reading = computed(() => (cal.get() ? calibrationReading(cal.get()!) : null)), cursor = signal<number | null>(null);
  const filled = computed(() => (cal.get() ? cal.get()!.bins.filter((b) => b.count > 0) : []));
  const readout = (c: () => number | null, hint: () => string | null) => {
    const b = computed(() => { const v = c(); return v === null || hint() ? null : binAtConfidence(cal.get()!, v); });
    return (
      <>
        {hint() ? <span class="hint">{hint()}</span> : c() === null ? (
          <><span class="key"><i class="dotk" aria-hidden="true" />A bin of confidences: share right</span><span class="key gap"><i class="diag" aria-hidden="true" />said = right</span></>
        ) : b.get() ? (
          <><span class="t">{num(b.get()!.lo, 1)}–{num(b.get()!.hi, 1)}</span><span class="sep">·</span><span>says {num(b.get()!.confidence!, 2)}</span><span class="sep">·</span><span class="v">right {pct(b.get()!.precision!, 0)}</span><span class="sep">·</span><span>{num(b.get()!.count)} detections</span></>
        ) : null}
      </>
    );
  };
  return (
    <Panel title="Calibration" meta="confidence against how often it is right" id="calibration">
      {cal.get() && reading.get() ? (
        <div class="split-chart">
          <XYChart
            label="Reliability diagram: share of detections right per confidence bin, against the bin's mean confidence"
            series={[{ id: 'bins', label: 'Share right', color: 'var(--text-primary)', points: reliabilityPoints(cal.get()!) }]}
            xDomain={RELIABILITY_X} yDomain={[0, 1]}
            xTicks={phone.current ? [0.1, 0.4, 0.7, 1] : [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]} yTicks={ACC_TICKS}
            xFormat={(v) => v.toFixed(1)} yFormat={unitTick} xLabel="Confidence it gave" yLabel="Share right" height={phone.current ? 260 : 300}
            refs={[{ axis: 'diagonal', label: 'said = right' }]} strip={{ items: reliabilityStrip(cal.get()!), unit: 'detections' }}
            bind:cursor={cursor} readout={readout}
            table={{ caption: 'Reliability per confidence bin', head: ['Mean confidence', 'Bin', 'Share right', 'Detections'], rows: filled.get().map((b) => [num(b.confidence!, 2), `${num(b.lo, 1)}–${num(b.hi, 1)}`, pct(b.precision!, 0), num(b.count)]) }}
          />
          <aside class="read">
            <h3 class="tone">{CAL_TONE[reading.get()!.tone]}</h3>
            <p class="sentence cal-sentence">{reading.get()!.sentence.replace(/^(?:[^:.]|\.\d)+: (\w)/, (_, c: string) => c.toUpperCase())}</p>
            <dl class="kv c3 lined">
              <div><dt>ECE</dt><dd class="num">{num(cal.get()!.ece, 3)}</dd></div>
              <div><dt>Calibration axis</dt><dd class="num">{num(1 - cal.get()!.ece, 2)}</dd></div>
              <div><dt>Detections</dt><dd class="num">{num(cal.get()!.detections)}</dd></div>
            </dl>
            <p class="how">Above the diagonal it is right more often than it says; below, less. Bigger dots stand on more detections, a hollow one on under 5% of them; the bars under the plot are the counts. ECE is the gap to the diagonal, weighted by those counts. Detections from confidence 0.1 up, on the unchanged images.</p>
          </aside>
        </div>
      ) : (
        <div class="cal-none">
          <p class="n-title">Not measured</p>
          <p class="n-why">{axisWhyNot('calibration', props.entry, props.bench)} The score leaves this axis out and the entry is partial; compare it with other entries on precision, recall and self-labeling.</p>
        </div>
      )}
    </Panel>
  );
}

export function SelfLabelSection(props: { result: BenchResult; entry: BenchEntry; loop: { why: string | null; start: () => void } | null }) {
  const s = computed(() => props.result.self_labeling), phone = new MediaQuery(media.phone, false);
  const curves = computed(() => labelCurves(s.get().curve)), scored = computed(() => props.entry.scored && s.get().curve.length > 1);
  const at = computed(() => (s.get().threshold !== null ? labelPointAt(s.get().curve, s.get().threshold!) : null));
  const cursor = signal<number | null>(null), stops = computed(() => s.get().curve.filter((p) => p.labels > 0).map((p) => p.confidence));
  const one = computed(() => s.get().curve[0]);
  const meters = computed(() => (one.get() ? [{ k: 'Right (precision)', v: one.get()!.precision ?? 0, target: true }, { k: 'Objects found (recall)', v: one.get()!.recall, target: false }] : []));

  const readout = (c: () => number | null, hint: () => string | null) => {
    const p = computed(() => (c() === null ? (at.get() ?? s.get().curve[0]) : labelPointAt(s.get().curve, c()!)));
    return (
      <>
        {hint() ? <span class="hint">{hint()}</span> : (
          <>
            <span class="t">{c() === null ? (at.get() ? `At t* ${conf(s.get().threshold)}` : 'All its detections') : `From ${conf(c())} up`}</span>
            <span class="key sl-key"><i class="ln" aria-hidden="true" />Right {p.get()?.precision != null ? fine(p.get()!.precision!) : '—'}</span>
            <span class="key sl-key"><i class="ln dash" aria-hidden="true" />Objects found {p.get() ? share(p.get()!.recall) : '—'}</span>
            {p.get() ? <span class="n">{c() === null && !at.get() ? <>{num(p.get()!.labels)} detections, none kept</> : <>{labelsText(p.get()!.labels)}{p.get()!.labels > 0 && p.get()!.labels < MIN_LABELS ? <>, too few to rest a threshold on</> : null}</>}</span> : null}
          </>
        )}
      </>
    );
  };

  return (
    <Panel title="Self-labeling" meta="the labels it keeps, by confidence threshold" id="self-labeling">
      <div class="split-chart">
        <div class="chart">
          {scored.get() ? (
            <XYChart
              label="Share of the labels kept that is right, and share of all objects they find, by the confidence they are kept from"
              series={[{ id: 'p', label: 'Right (precision)', color: 'var(--text-primary)', points: curves.get().precision }, { id: 'r', label: 'Objects found (recall)', color: 'var(--text-tertiary)', points: curves.get().recall, pattern: 'dash', thin: true }]}
              xDomain={[0, 1]} yDomain={[0, 1]} xTicks={phone.current ? [0, 0.5, 1] : [0, 0.2, 0.4, 0.6, 0.8, 1]} yTicks={ACC_TICKS}
              xFormat={(v) => (v === 0 || v === 1 ? String(v) : v.toFixed(1))} yFormat={unitTick} xLabel="Kept from confidence" yLabel="Share" height={phone.current ? 240 : 280}
              refs={[{ axis: 'y', value: TARGET_PRECISION, label: '90% right: enough to train on', below: s.get().threshold !== null }, ...(s.get().threshold !== null ? [{ axis: 'x' as const, value: s.get().threshold!, label: `t* ${conf(s.get().threshold)}` }] : [])]}
              marks={at.get() ? [{ x: at.get()!.confidence, y: at.get()!.recall, label: `${share(at.get()!.recall)} of objects, ${labelsText(at.get()!.labels)}`, side: at.get()!.confidence > 0.6 ? 'left' : 'right' }] : []}
              stops={stops.get()} bind:cursor={cursor} readout={readout}
              speak={(c) => { const p = labelPointAt(s.get().curve, c); return p ? `From ${conf(c)} up: ${labelsText(p.labels)}, ${p.precision !== null ? pct(p.precision, 0) : 'none'} right, ${share(p.recall)} of all objects` : `From ${conf(c)} up: no labels`; }}
              table={{ caption: 'Labels kept by confidence threshold', head: ['Kept from', 'Right', 'Objects found', 'Labels'], rows: s.get().curve.filter((p) => p.labels > 0 && Math.round(p.confidence * 100) % 5 === 0).map((p) => [conf(p.confidence), p.precision !== null ? pct(p.precision, 0) : '—', share(p.recall), num(p.labels)]) }}
            />
          ) : one.get() ? (
            <div class="one">
              <p class="one-h">One operating point: it {props.entry.scored ? 'gives no confidences' : givesNone(props.entry)}, so no threshold can trade labels for precision.</p>
              <For each={meters.get()} key={(row) => row.k}>
                {(row) => (
                  <div class="meter">
                    <span class="m-k">{row().k}</span>
                    <span class="m-bar" aria-hidden="true"><span class="m-fill" style:width={`${row().v * 100}%`} />{row().target ? <span class="m-target" style:left={`${TARGET_PRECISION * 100}%`} /> : null}</span>
                    <span class="m-v num">{row().target ? (one.get()!.labels >= MIN_LABELS ? shareApart(row().v, TARGET_PRECISION) : pct(row().v, 0)) : share(row().v)}</span>
                  </div>
                )}
              </For>
              <p class="one-cap">The mark on the first bar is the 90% a label set to train on needs. {labelsText(one.get()!.labels)} on {count(props.entry.images, 'image')}{one.get()!.labels < MIN_LABELS ? <>: too few to rest a label set on (it takes at least {MIN_LABELS})</> : null}.</p>
            </div>
          ) : null}
        </div>
        <aside class="read">
          <h3 class="verdict">{READINESS[s.get().readiness]}</h3>
          <p class="means">{READINESS_MEANS[s.get().readiness]}</p>
          <p class="sentence">{selfLabelReading(s.get(), scored.get(), props.entry.scored ? undefined : props.entry)}</p>
          <dl class="kv c2 lined">
            <div><dt>Threshold t*</dt><dd class="num">{s.get().threshold !== null ? conf(s.get().threshold) : '—'}</dd></div>
            <div><dt>Axis (objects at 90%)</dt><dd class="num">{share(s.get().recall)}</dd></div>
            <div><dt>{s.get().threshold !== null ? 'Labels at t*' : !scored.get() && s.get().recall > 0 ? 'Labels' : 'Detections (none kept)'}</dt><dd class="num">{num(s.get().labels)}<span class="per">{perImageText(s.get().labels_per_image, s.get().labels)}</span></dd></div>
            <div><dt>Mean IoU</dt><dd class="num">{s.get().mean_iou !== null ? num(s.get().mean_iou!, 2) : '—'}</dd></div>
          </dl>
          {props.loop ? (
            <div class="next">
              <p class="next-h">Does training on these labels help? A loop tests it: this model labels a pool of images, a student trains on those labels alone, and this benchmark grades the student.</p>
              {props.loop.why ? <p class="next-why" data-gate-why>{props.loop.why}</p> : <Button variant="primary" icon={Repeat} onclick={() => props.loop!.start()}>Test it: start a loop</Button>}
            </div>
          ) : null}
        </aside>
      </div>
    </Panel>
  );
}

export function LocalizationSection(props: { result: BenchResult }) {
  const loc = computed(() => props.result.localization);
  return (
    <Panel title="Localization" meta="IoU of its correct boxes" id="localization">
      <div class="split-chart">
        <div class="chart">
          {loc.get().matches > 0 ? (
            <Histogram
              edges={LOC_EDGES} counts={loc.get().histogram} height={200} color="var(--text-tertiary)" hoverColor="var(--text-secondary)"
              unit="detections" label="IoU of the correct detections with their true boxes, in steps of 0.05 from 0.5 to 1"
              binLabel={(lo, hi) => `IoU ${lo.toFixed(2)}–${hi.toFixed(2)}`} tickLabel={(lo, _hi, i) => (i % 2 === 0 ? lo.toFixed(1) : '')}
              marker={loc.get().mean_iou !== null ? { x: loc.get().mean_iou!, label: `mean ${num(loc.get().mean_iou!, 2)}` } : undefined} yLabel="Detections"
            />
          ) : <p class="loc-none">Nothing it found was right (IoU 0.5 with a true box of its class), so there is no box to measure. The axis is 0.</p>}
        </div>
        <aside class="read">
          <dl class="kv c3">
            <div><dt>Mean IoU</dt><dd class="num">{loc.get().mean_iou !== null ? num(loc.get().mean_iou!, 2) : '—'}</dd></div>
            <div><dt>Localization axis</dt><dd class="num">{num(localizationAxis(loc.get().mean_iou), 2)}</dd></div>
            <div><dt>Correct boxes</dt><dd class="num">{num(loc.get().matches)}</dd></div>
          </dl>
          <p class="how">A detection counts as right from IoU 0.5; the further right the mass sits, the tighter its boxes. The axis rescales the mean from 0.5–1 to 0–1, so a mean of 0.75 is 0.5. Correct detections at or above its best-F1 confidence, on the unchanged images.</p>
        </aside>
      </div>
    </Panel>
  );
}

export function RunningPanel(props: { entry: BenchEntry; bench: Bench; catalog: BenchCatalog | undefined; lost: boolean; ahead: BenchEntry[] }) {
  const nameOf = (id: string) => props.catalog?.conditions.find((c) => c.id === id)?.name ?? id;
  const passes = computed(() => [
    { key: 'clean', condition: null as string | null, severities: [] as number[] },
    ...(props.entry.conditions ? props.bench.plan.conditions.map((c) => ({ key: c.condition, condition: c.condition as string | null, severities: c.severities })) : []),
  ]);
  const passesDone = computed(() => (props.entry.images ? Math.floor(props.entry.progress.done / props.entry.images) : 0));
  const passIndex = computed(() => {
    const map = new Map<string, number>(); let k = 0;
    for (const ps of passes.get()) { if (ps.condition === null) map.set('', k++); else for (const s of ps.severities) map.set(`${ps.condition}:${s}`, k++); }
    return map;
  });
  const passState = (cond: string | null, sev: number | null) => {
    if (props.entry.status === 'queued') return 'todo';
    const i = passIndex.get().get(cond === null ? '' : `${cond}:${sev}`) ?? -1;
    return i < passesDone.get() ? 'done' : i === passesDone.get() ? 'now' : 'todo';
  };
  const p = computed(() => progressFacts(props.entry, props.catalog)), recv = computed(() => receiving(props.entry));
  const pill = (st: () => string, label: () => string, text: () => string | number) => (
    <span class={`pill ${st()}`} aria-label={label()}>{st() === 'done' ? <Check size={12} strokeWidth={2} aria-hidden="true" /> : null}{text()}</span>
  );

  return (
    <Panel title={props.entry.status === 'queued' ? 'Waiting to run' : props.entry.status === 'stopping' ? 'Stopping' : recv.get() ? 'Receiving predictions' : 'Running'} meta={recv.get() ? undefined : (p.get().pct ?? undefined)} id="progress">
      <div class="run">
        {recv.get() ? (
          <>
            <Progress value={progressShare(props.entry)} size="md" tone={props.lost ? 'neutral' : 'accent'} label={`${props.entry.name}: records received`} />
            <p class="run-lead num">{p.get().pct}, sent in parts by whatever runs the model (a script, or Add entry here).</p>
            <p class="run-cap">It is scored when its sender finishes it: every unchanged image answered, each condition whole or left out. Stopping it discards what was received.</p>
          </>
        ) : props.entry.status === 'queued' ? (
          <p class="run-lead">Model entries run one at a time on the server’s GPU. {props.ahead.length ? <>{props.ahead.length === 1 ? 'One entry runs' : `${props.ahead.length} entries run`} before it: {props.ahead.map((e) => e.name).join(', ')}.</> : null}</p>
        ) : (
          <>
            <Progress value={progressShare(props.entry)} size="md" tone={props.lost || props.entry.status === 'stopping' ? 'neutral' : 'accent'} label={`${props.entry.name} progress`} />
            <p class="run-lead num">{p.get().where}{props.entry.status === 'running' ? <>{' '}· {num(props.entry.progress.done)} of {num(props.entry.progress.total)} image passes</> : null}</p>
          </>
        )}
        {!recv.get() ? (
          <>
            <ol class="passes" aria-label="Passes it runs">
              <For each={passes.get()} key={(ps) => ps.key}>
                {(ps) => (
                  <li>
                    <span class="p-name">{ps().condition ? nameOf(ps().condition!) : 'Unchanged images'}</span>
                    <span class="p-sev">
                      {ps().condition === null ? pill(() => passState(null, null), () => passWord(passState(null, null)), () => count(props.entry.images, 'image'))
                        : <For each={ps().severities} key={(s) => s}>{(s) => pill(() => passState(ps().condition, s()), () => `Severity ${s()}: ${passWord(passState(ps().condition, s()))}`, () => s())}</For>}
                    </span>
                  </li>
                )}
              </For>
            </ol>
            <p class="run-cap">The score and the full result appear here when it is done{props.entry.conditions || !props.bench.plan.conditions.length ? '' : '; it runs the unchanged images only, so it will have no robustness'}.</p>
          </>
        ) : null}
      </div>
    </Panel>
  );
}

export function RobustnessSection(props: { result: BenchResult; entry: BenchEntry; bench: Bench; catalog: BenchCatalog | undefined }) {
  const rob = computed(() => props.result.robustness!), clean = computed(() => props.result.accuracy.map50_95);
  const rows = computed(() => byWorstKept(rob.get().conditions));
  const condMeta = (id: string) => props.catalog?.conditions.find((c) => c.id === id);
  const nameOf = (id: string) => condMeta(id)?.name ?? id;
  const groupOf = (id: string) => { const g = condMeta(id)?.group; return g ? GROUP_NAME[g] : ''; };
  const theme = () => prefs.resolvedTheme;
  const flip = computed(() => rampFlip(prefs.activeTheme));

  const worst = computed(() => {
    const c = rows.get()[0], p = c?.points.reduce((a, b) => (b.retention < a.retention ? b : a), c.points[0]!);
    return { condition: c?.condition ?? 'haze', severity: p?.severity ?? 3 };
  });
  const chosen = signal<{ condition: string; severity: number } | null>(null);
  const sel = computed(() => {
    const ch = chosen.get();
    return ch && rows.get().find((x) => x.condition === ch.condition)?.points.some((p) => p.severity === ch.severity) ? ch : worst.get();
  });
  const previewCond = signal(''), previewSev = signal(3);
  effect(() => { const s = sel.get(); previewCond.set(s.condition); previewSev.set(s.severity); });
  effect(() => {
    const pc = previewCond.get(), ps = previewSev.get(), s = sel.get();
    if (pc && (pc !== s.condition || ps !== s.severity) && rob.get().conditions.find((x) => x.condition === pc)?.points.some((p) => p.severity === ps))
      chosen.set({ condition: pc, severity: ps });
  });
  const pointed = signal<string | null>(null);
  const focusCond = computed(() => pointed.get() ?? sel.get().condition);
  const focused = computed(() => rob.get().conditions.find((c) => c.condition === focusCond.get()) ?? rows.get()[0]);

  let tableEl: HTMLTableElement | undefined, previewEl: HTMLDivElement | undefined, focusedCell: HTMLElement | null = null;
  const onfocusin = (e: FocusEvent) => { if (e.target instanceof HTMLElement && e.target.classList.contains('cell')) focusedCell = e.target; };
  function onfocusout(e: FocusEvent) {
    const leaving = e.target instanceof HTMLElement ? e.target : null, next = e.relatedTarget as Node | null;
    if (next) { if (!tableEl?.contains(next)) focusedCell = null; return; }
    queueMicrotask(() => { if (focusedCell === leaving && leaving?.isConnected && (!document.activeElement || !tableEl?.contains(document.activeElement))) focusedCell = null; });
  }
  effect(() => {
    void rows.get(); void sel.get();
    if (!focusedCell || focusedCell.isConnected || !tableEl?.isConnected) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== document.documentElement && !tableEl.contains(active)) { focusedCell = null; return; }
    const next = tableEl.querySelector<HTMLElement>('button.cell[tabindex="0"]');
    focusedCell = next ?? null; next?.focus();
  });
  function jumpToPreview(keyboard: boolean) {
    if (!previewEl) return;
    previewEl.scrollIntoView?.({ block: 'start' });
    const heading = previewEl.querySelector<HTMLElement>('h2, h3') ?? previewEl;
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true, ...(keyboard ? {} : { focusVisible: false }) });
  }
  function move(dr: number, dc: number) {
    const list = rows.peek();
    if (!list.length) return;
    const at = sel.peek();
    let r = Math.max(0, list.findIndex((c) => c.condition === at.condition)), s = at.severity;
    for (let k = 0; k < 6; k++) {
      if (dr) r = Math.max(0, Math.min(list.length - 1, r + dr));
      if (dc) s = Math.max(1, Math.min(5, s + dc));
      const row = list[r]!;
      if (!row.points.length) continue;
      if (row.points.some((p) => p.severity === s)) break;
      if (dr && !dc) { s = row.points.reduce((a, p) => (Math.abs(p.severity - s) < Math.abs(a - s) ? p.severity : a), row.points[0]!.severity); break; }
    }
    const row = list[r];
    if (!row?.points.some((p) => p.severity === s)) return;
    chosen.set({ condition: row.condition, severity: s });
    queueMicrotask(() => tableEl?.querySelector<HTMLElement>('button.cell[tabindex="0"]')?.focus());
  }

  const fit = computed(() => severityDomain(clean.get(), rob.get().conditions, ROB_PLOT));
  const series = computed<XYSeries[]>(() => rob.get().conditions.map((c) => ({ id: c.condition, label: nameOf(c.condition), color: 'var(--text-primary)', points: severityPoints(c, clean.get()), dots: c.condition === focusCond.get() })));
  const cursor = signal<number | null>(null);
  const reading = computed(() => robustnessReading(rob.get().conditions, nameOf));
  const readout = (c: () => number | null, hint: () => string | null) => {
    const p = computed(() => { const v = c(); return v === null || v === 0 ? undefined : focused.get()?.points.find((x) => x.severity === v); });
    return (
      <>
        {hint() ? <span class="hint">{hint()}</span> : c() === null || c() === 0 ? (
          <><span class="key"><i class="sw" aria-hidden="true" />{nameOf(focusCond.get())}</span><span class="sep">·</span><span>{keptText(focused.get()?.retention ?? 0)} kept on average</span></>
        ) : (
          <>
            <span class="key"><i class="sw" aria-hidden="true" />{nameOf(focusCond.get())} {c()}</span><span class="sep">·</span>
            {p.get() ? <><span class="v">mAP50-95 {metric(p.get()!.map50_95)}</span><span class="sep">·</span><span>{keptText(p.get()!.retention)} kept</span></> : <span>not run</span>}
          </>
        )}
      </>
    );
  };

  return (
    <div class="rob" id="robustness">
      <Panel title="Robustness" meta="accuracy kept under each condition" pad="none">
        <p class="lead">{reading.get()} The stronger a cell’s shade, the more it lost; each cell is the accuracy kept at that severity, of {metric(clean.get())} unchanged.</p>
        <div class="scroll">
          <table class="heat" ref={(e) => (tableEl = e)} aria-label="Accuracy kept by condition and severity. Arrow keys move between cells." onkeydown={(e) => { const step = ROB_KEYS[e.key]; if (step) (e.preventDefault(), move(step[0], step[1])); }} onfocusin={onfocusin} onfocusout={onfocusout}>
            <thead><tr><th class="h-cond">Condition</th><For each={SEVERITIES} key={(s) => s}>{(s) => <th class="h-sev num">{s()}</th>}</For><th class="h-mean num">Mean</th><th class="h-w num">Weight</th></tr></thead>
            <tbody>
              <For each={rows.get()} key={(c) => c.condition}>
                {(c) => (
                  <tr class:on={c().condition === sel.get().condition} onpointerenter={() => pointed.set(c().condition)} onpointerleave={() => pointed.set(null)}>
                    <th scope="row" class="cond"><span class="c-name">{nameOf(c().condition)}</span><span class="c-group">{groupOf(c().condition)}<span class="w-inline">{' '}· {fmtW(c().weight)}</span></span></th>
                    <For each={SEVERITIES} key={(s) => s}>
                      {(s) => {
                        const p = () => c().points.find((x) => x.severity === s()), on = () => c().condition === sel.get().condition && s() === sel.get().severity;
                        return (
                          <td class="sev">
                            {p() ? (
                              <button type="button" class="cell num" class:on={on()} class:hi={heatShare(p()!.retention, theme()) > flip.get()} style={{ '--s': heatShare(p()!.retention, theme()) }} tabindex={on() ? 0 : -1} aria-pressed={on()} aria-label={`${nameOf(c().condition)}, severity ${s()}: ${keptText(p()!.retention)} kept, mAP50-95 ${metric(p()!.map50_95)}`} onclick={() => chosen.set({ condition: c().condition, severity: s() })} onfocus={() => pointed.set(null)}>{keptText(p()!.retention)}</button>
                            ) : <span class="nil"><span class="sr-only">{`Severity ${s()} is not in the plan`}</span></span>}
                          </td>
                        );
                      }}
                    </For>
                    <td class="mean num">{keptText(c().retention)}</td><td class="w num">{fmtW(c().weight)}</td>
                  </tr>
                )}
              </For>
            </tbody>
            <tfoot><tr><th scope="row" class="cond">Robustness</th><td colspan={5} class="foot-why">the conditions’ means, weighted</td><td class="mean num axis">{keptText(rob.get().retention)}</td><td /></tr></tfoot>
          </table>
        </div>
        {props.catalog ? (
          <div class="preview-jump">
            <span class="pj-text" role="status" aria-live="polite">Preview: <span class="pj-val">{nameOf(previewCond.get() || sel.get().condition)}</span> · severity <span class="num">{previewSev.get()}</span></span>
            <Button size="sm" variant="ghost" iconRight={ChevronDown} onclick={(e) => jumpToPreview(e.detail === 0)}>View preview</Button>
          </div>
        ) : null}
        {rob.get().conditions.length < props.bench.plan.conditions.length ? <p class="lead note">It ran {rob.get().conditions.length} of the plan’s {props.bench.plan.conditions.length} conditions: the axis is over those.</p> : null}
      </Panel>
      <div class="side">
        <Panel title="Accuracy by severity" meta="mAP50-95, from unchanged">
          <XYChart
            label={`mAP50-95 of ${nameOf(focusCond.get())} by severity, the other conditions as context`}
            series={series.get()} highlight={focusCond.get()} xDomain={[0, 5]} yDomain={fit.get().domain}
            xTicks={[0, 1, 2, 3, 4, 5]} yTicks={fit.get().ticks} yFormat={(v) => v.toFixed(fit.get().decimals)} xFormat={(v) => (v === 0 ? 'none' : String(v))}
            xLabel="Severity" height={ROB_PLOT + 52} refs={[{ axis: 'y', value: clean.get(), label: `unchanged ${metric(clean.get())}` }]}
            stops={[0, ...(focused.get()?.points.map((p) => p.severity) ?? [])]} bind:cursor={cursor} readout={readout}
            table={{ caption: `mAP50-95 by severity for ${nameOf(focusCond.get())}`, head: ['Severity', 'mAP50-95', 'Kept'], rows: [['none', metric(clean.get()), '100%'], ...(focused.get()?.points ?? []).map((p) => [String(p.severity), metric(p.map50_95), keptText(p.retention)])] }}
          />
        </Panel>
        {props.catalog ? <div ref={(el) => (previewEl = el)} class="preview-anchor"><Preview bench={props.bench} catalog={props.catalog} bind:condition={previewCond} bind:severity={previewSev} /></div> : null}
      </div>
    </div>
  );
}

css`
  .split-chart { display: grid; grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); gap: var(--space-4) var(--space-8); align-items: start; }
  .chart { min-width: 0; }
  .read, .run { display: grid; gap: var(--space-3); align-content: start; }
  .kv { display: grid; gap: var(--space-3); }
  .kv.c2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kv.c3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .kv.c5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  .kv.lined { padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .kv div { display: grid; gap: 2px; }
  .kv dt { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .kv dd { font-size: var(--type-lg-size); line-height: var(--type-lg-line); font-weight: var(--weight-semibold); }
  .bar { height: 6px; border-radius: 3px; background: var(--bg-active); overflow: hidden; }
  .fill { display: block; height: 100%; background: var(--text-secondary); }
  .tone, .verdict { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); }
  .sentence { max-inline-size: var(--measure); }
  .cal-sentence { color: var(--text-secondary); }
  .how, .loc-none { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); max-inline-size: var(--measure); }
  .loc-none { color: var(--text-secondary); }
  .key { display: inline-flex; align-items: center; gap: 6px; }
  .key.gap { margin-left: var(--space-3); }
  .sl-key { margin-left: var(--space-3); color: var(--text-primary); }
  .dotk { width: 8px; height: 8px; border-radius: 50%; background: var(--text-primary); }
  .diag { width: 14px; height: 0; border-top: 1px dashed var(--text-tertiary); }
  .ln { width: 14px; height: 0; border-top: 2px solid var(--text-primary); }
  .ln.dash { border-top: 1px dashed var(--text-tertiary); }
  .sep { margin: 0 var(--space-2); color: var(--text-tertiary); }
  .t, .n { color: var(--text-tertiary); }
  .n { margin-left: var(--space-3); }
  .v { color: var(--text-primary); }
  .hint { color: var(--text-secondary); }
  .cal-none { display: grid; gap: var(--space-1); }
  .n-title { font-weight: var(--weight-medium); }
  .n-why { color: var(--text-secondary); max-inline-size: var(--measure-dialog); }
  .score { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 9fr); gap: var(--space-4) var(--space-8); align-items: start; }
  .hero { display: grid; gap: var(--space-2); align-content: start; }
  .total, .hv { display: flex; align-items: baseline; gap: var(--space-2); }
  .big { font-size: var(--type-3xl-size); line-height: var(--type-3xl-line); letter-spacing: var(--type-3xl-tracking); font-weight: var(--type-3xl-weight); font-variant-numeric: proportional-nums; }
  .of { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .stack { display: flex; height: 12px; margin-bottom: var(--space-1); border-radius: var(--radius-sm); background: var(--bg-active); overflow: hidden; }
  .seg + .seg { box-shadow: inset 1px 0 var(--bg-panel); }
  .rank, .run-lead, .p-name, .unit, .ci { color: var(--text-secondary); }
  .partial, .complete, .means, .next-h, .next-why { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); max-inline-size: var(--measure); }
  .p-word, .nm { font-weight: var(--weight-medium); }
  .p-word { color: var(--text-primary); }
  .rows { display: grid; min-width: 0; }
  .r { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(120px, 1fr) minmax(0, 1.1fr) 88px 56px; align-items: center; column-gap: var(--space-4); min-height: 48px; padding: var(--space-2) 0; border-top: 1px solid var(--line-subtle); }
  .r.head { min-height: 32px; padding: 0; border-top: 0; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-tertiary); }
  .r.head .c-w, .r.head .c-pts, .c-v, .c-w, .c-pts, .s-v, .c-n, .m-v { text-align: right; }
  .c-name { display: grid; min-width: 0; }
  .asks, .base { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .r.none .nm { color: var(--text-secondary); }
  .c-bar { display: grid; grid-template-columns: minmax(0, 1fr) 40px; align-items: center; gap: var(--space-3); }
  .c-raw, .c-why { color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .c-why { grid-column: 2 / span 2; }
  .nm-not { color: var(--text-primary); }
  .c-w { color: var(--text-secondary); }
  .w-word { display: none; color: var(--text-tertiary); }
  .base { display: block; white-space: nowrap; }
  .r.sum { border-top: 1px solid var(--line-default); }
  .c-sumline { grid-column: 2 / span 3; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .r.sum .c-pts { font-size: var(--type-lg-size); font-weight: var(--weight-semibold); }
  .acc { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: var(--space-6) var(--space-8); align-items: start; }
  .left, .right { display: grid; gap: var(--space-3); min-width: 0; align-content: start; }
  .acc-head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: var(--space-1) var(--space-4); }
  .value { font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); font-variant-numeric: proportional-nums; }
  .strip { position: relative; height: 32px; margin: 0 var(--space-2); }
  .track { position: absolute; left: 0; right: 0; top: 8px; height: 1px; background: var(--chart-axis); }
  .iv { position: absolute; top: 4px; height: 8px; min-width: 2px; border-radius: 3px; background: var(--text-tertiary); }
  .pt { position: absolute; top: 2px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; background: var(--text-primary); box-shadow: 0 0 0 2px var(--bg-panel); }
  .tk { position: absolute; top: 16px; transform: translateX(-50%); color: var(--chart-label); font-size: var(--type-xs-size); /* small: chart tick */ }
  .reading, .cap { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); max-inline-size: var(--measure-dialog); }
  .cap { color: var(--text-tertiary); }
  .acc-kv { margin-top: var(--space-2); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .sub-h { margin-top: var(--space-3); }
  .sizes li, .pc li { display: grid; align-items: center; column-gap: var(--space-3); min-height: 28px; }
  .sizes li { grid-template-columns: 168px minmax(0, 1fr) 48px; }
  .s-name { display: flex; align-items: baseline; gap: var(--space-2); }
  .s-range, .pc-meta, .c-n, .one-cap, .run-cap { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .s-none { grid-column: 2 / span 2; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .pc-head { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-3); }
  .pc li { grid-template-columns: minmax(96px, 200px) minmax(0, 1fr) 48px 56px; border-top: 1px solid var(--line-subtle); }
  .c-unk { grid-column: 2 / span 2; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .pc li.unknown .pc-name { color: var(--text-secondary); }
  .more { display: inline-flex; align-items: center; gap: var(--space-1); justify-self: start; min-height: 32px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .more[aria-expanded='true'] :global(svg) { transform: rotate(180deg); }
  @media (hover: hover) { .more:hover { color: var(--text-primary); } }
  @media (pointer: coarse) { .more { min-height: 44px; } }
  .next { display: grid; justify-items: start; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .one { display: grid; gap: var(--space-3); }
  .one-h { color: var(--text-secondary); max-inline-size: var(--measure-dialog); }
  .meter { display: grid; grid-template-columns: 176px minmax(0, 1fr) 48px; align-items: center; gap: var(--space-3); }
  .m-bar { position: relative; height: 8px; border-radius: 4px; background: var(--bg-active); }
  .m-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; background: var(--text-secondary); }
  .m-target { position: absolute; top: -4px; bottom: -4px; width: 2px; margin-left: -1px; background: var(--text-primary); }
  .per { display: inline; margin-left: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-secondary); }
  .passes { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 0 var(--space-6); margin-top: var(--space-1); }
  .passes li { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); min-height: 36px; border-top: 1px solid var(--line-subtle); }
  .p-sev { display: flex; gap: var(--space-1); }
  .pill { display: inline-flex; align-items: center; justify-content: center; gap: 2px; min-width: 24px; height: 24px; padding: 0 6px; border-radius: var(--radius-sm); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .pill.done { background: var(--bg-active); color: var(--text-primary); }
  .pill.now { box-shadow: inset 0 0 0 1.5px var(--accent-line); color: var(--text-primary); font-weight: var(--weight-medium); }
  .pill.todo { color: var(--text-tertiary); box-shadow: inset 0 0 0 1px var(--line-default); }
  .rob { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: var(--space-4); align-items: start; }
  .rob .side { display: grid; gap: var(--space-4); min-width: 0; }
  .rob .lead { padding: 0 var(--space-4) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .rob .lead.note { padding-top: var(--space-3); color: var(--text-tertiary); }
  .rob .scroll { overflow-x: auto; }
  .heat { width: 100%; border-collapse: separate; border-spacing: 0; font-variant-numeric: tabular-nums; }
  .heat th, .heat td { padding: 0; height: 36px; border-top: 1px solid var(--line-subtle); }
  .heat thead th { height: 32px; border-top: 0; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-tertiary); }
  .heat .h-cond, .heat .cond { padding-left: var(--space-4); text-align: left; }
  .h-sev { width: 60px; text-align: center; }
  .heat .h-mean, .heat .h-w { width: 64px; text-align: right; padding-right: var(--space-4); }
  .heat .h-mean { width: 72px; }
  .cond { font-weight: var(--weight-regular); }
  .rob .c-name { display: block; color: var(--text-primary); white-space: nowrap; }
  .c-group { display: block; font-size: var(--type-sm-size); line-height: 14px; color: var(--text-tertiary); }
  .heat tbody th, .heat tbody td { height: 44px; }
  .heat tbody tr.on th { box-shadow: var(--select-bar); }
  .heat tbody tr.on > * { background: var(--bg-active); }
  .heat .sev { padding: 2px 1px; }
  .cell { display: grid; place-items: center; width: 100%; height: 38px; border-radius: var(--radius-sm); background: color-mix(in oklab, var(--text-primary) calc(var(--s) * 100%), var(--bg-panel)); box-shadow: inset 0 0 0 1px var(--line-subtle); font-size: var(--type-sm-size); }
  :global([data-theme='dark']) .cell { color: #ffffff; }
  :global([data-theme='dark']) .cell.hi, :global([data-theme='light']) .cell { color: #000000; }
  :global([data-theme='light']) .cell.hi { color: #ffffff; }
  .cell.on { box-shadow: inset 0 0 0 2px var(--text-primary), inset 0 0 0 3px var(--bg-panel); font-weight: var(--weight-semibold); }
  .cell:focus-visible { outline-offset: 1px; }
  .nil { display: block; width: 100%; height: 38px; }
  .heat .mean, .heat .w { text-align: right; padding-right: var(--space-4); }
  .mean { font-weight: var(--weight-medium); }
  .w { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .heat tfoot th, .heat tfoot td { height: 40px; border-top: 1px solid var(--line-default); }
  .heat .foot-why { padding-left: var(--space-2); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .axis { font-weight: var(--weight-semibold); }
  .w-inline, .preview-jump { display: none; }
  .rob .key { color: var(--text-primary); }
  .rob .sw { width: 14px; height: 2px; border-radius: 1px; background: var(--text-primary); }
  .preview-anchor { scroll-margin-top: calc(44px + var(--space-1)); min-width: 0; }
  @media (pointer: coarse) { .preview-anchor { scroll-margin-top: calc(52px + var(--space-1)); } }
  @media (max-width: 1023px) {
    .split-chart, .score, .acc, .rob { grid-template-columns: minmax(0, 1fr); }
    .preview-jump { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); flex-wrap: wrap; padding: var(--space-2) var(--space-4); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .pj-val { color: var(--text-primary); font-weight: var(--weight-medium); }
  }
  @media (max-width: 767px) {
    .r { grid-template-columns: minmax(0, 1fr) 96px 48px; row-gap: var(--space-2); }
    .r.head { display: none; }
    .r .c-name { grid-column: 1 / -1; }
    .c-raw { grid-column: 1 / -1; grid-row: 3; }
    .c-why { grid-column: 1; }
    .c-sumline { grid-column: 1 / span 2; }
    .w-word { display: inline; }
    .acc-kv { gap: var(--space-2); }
    .acc-kv dd { font-size: var(--type-md-size); line-height: var(--type-md-line); }
    .sizes li { grid-template-columns: minmax(0, 1fr) 96px 48px; }
    .s-range { display: none; }
    .pc li { grid-template-columns: minmax(0, 1fr) 72px 48px 40px; }
    .meter { grid-template-columns: minmax(0, 1fr) 48px; }
    .m-k { grid-column: 1 / -1; }
    .sl-key, .n { margin-left: var(--space-2); }
    .h-sev { width: 44px; }
    .heat .h-mean { width: 48px; padding-right: var(--space-3); }
    .heat .mean { padding-right: var(--space-3); }
    .heat .h-w, .heat .w { display: none; }
    .w-inline { display: inline; }
    .foot-why { font-size: var(--type-sm-size); }
    .rob .c-name { white-space: normal; }
  }
`;
