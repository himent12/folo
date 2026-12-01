// Mock vision benchmarks state, lazy clock advancement, CRUD, entries (model/agent/external), and self-improvement loops.
import { ApiError, type BenchEventHandlers } from '../client';
import type {
  Bench, BenchCatalog, BenchDesign, BenchEntry, BenchEntryImagePage, BenchEntryImagesQuery, BenchGeneration, BenchImage,
  BenchImageOptions, BenchImagePage, BenchImagesQuery, BenchLoop, BenchPlan, BenchPrediction, BenchResult, BenchSource,
  CreateBench, DesignBench, Model, Split, StartBenchEntry, StartBenchLoop, UpdateBench,
} from '../types';
import { AGENT_NAME } from '../../label';
import { boxesKey, checkPredictions, predictionKey } from '../../bench/external';
import { clonePlan, planError } from '../../bench/plan';
import {
  AGENT_IMAGES, BENCH_NAME_MAX, DESCRIPTION_MAX, DESIGN_NOTE_MAX, GENERATED_CLASSES_DEFAULT, GENERATED_CLASSES_MAX,
  GENERATED_IMAGES_DEFAULT, GENERATED_IMGSZ_DEFAULT, GENERATED_IMGSZ_MAX, GENERATED_IMGSZ_MIN, GENERATED_SOURCE_ID,
  GENERATIONS_MAX, generatedShapeCollision, generatedSourceName, IMAGES_DEFAULT, IMAGES_MAX, IMAGES_PAGE_MAX,
  isEntryActive, MAX_SEVERITY, planFreezes, rankEntries, resolveGeneratedShapes,
} from '../../bench/rules';
import { f1 } from '../../bench/score';
import { catalog, CONDITIONS, designPlan, designUsage } from './benchCatalog';
import {
  agentEntryName, agentSkill, agentUsage, ARCH_BENCH, CALL_MS, fingerprintOf, generateResult, imageDetections,
  labelsPerImage, loopName, makeEntry, MIN_LABELED_IMAGES, missingClasses, noThresholdError, openBoxesMax, PER_CALL,
  poolLabels, sampleImages, SEED_MAX, specBenchImgs, starvedError, STOP_MS, studentName,
  type BenchHost, type BenchImg, type MBench, type MEnd, type MEntry, type MLoop, type Skill,
} from './benchData';
import { image, splitOffset, type MockDatasetSpec } from './datasets';
import { checkAgentId, checkMockModel, resolveAgentRequest } from './label';
import { conditionBoxes, renderCondition, renderImage } from './render';
import { hash, rng } from './rng';
import { EventHub, hex, iso, matchDetections, MIN, pageSlice, r4, SEC, UrlCache } from './util';

export { OPEN_BOXES_MAX, setOpenBoxesMax } from './benchData';
export type { MBench, MEntry, MLoop } from './benchData';

const GEN_TOP_KEYS = new Set(['name', 'description', 'source', 'max_images', 'seed', 'plan']);
const GEN_SRC_KEYS = new Set(['kind', 'images', 'classes', 'imgsz', 'seed', 'vary_aspect']);
const emptyGen = (generation: number, extra: Partial<BenchGeneration> = {}): BenchGeneration =>
  ({ generation, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null, ...extra });

function externalSkill(b: MBench, predictions: readonly BenchPrediction[], scored: boolean): Skill {
  let [right, found, truths, ious] = [0, 0, 0, 0];
  const byImage = new Map(b.images.map((i) => [i.id, i]));
  for (const p of predictions) {
    if (p.condition) continue;
    const im = byImage.get(p.image);
    if (!im) continue;
    truths += im.boxes.length;
    const sorted = [...p.boxes].sort((x, y) => (y.score ?? 1) - (x.score ?? 1));
    found += sorted.length;
    const m = matchDetections(im.boxes, sorted);
    right += m.right; ious += m.ious;
  }
  const [precision, recall] = [found ? right / found : 0, truths ? right / truths : 0];
  return { map: r4(Math.max(0.01, f1(precision, recall) * (scored ? 0.68 : 0.5))), fragility: 0.9, ece: 0.07, iou: right ? ious / right : 0.6, selfRecall: scored ? Math.max(0, recall - 0.15) : 0, point: { precision, recall } };
}

export class MockBench {
  #state: { benches: MBench[]; entries: MEntry[]; loops: MLoop[] } = { benches: [], entries: [], loops: [] };
  #hub = new EventHub<BenchEventHandlers>();
  #urls = new UrlCache(600);
  #next = 1;
  designFails = false;

  constructor(readonly t0: number, readonly host: BenchHost) {}

  addBench(b: MBench) { this.#state.benches.unshift(b); this.#state.benches.sort((x, y) => y.createdAt - x.createdAt); }
  addEntry(e: MEntry) { this.#state.entries.push(e); }
  addLoop(l: MLoop) { this.#state.loops.unshift(l); }

  #id(prefix: string, salt: string, digits = 4): string {
    for (let k = 0; ; k++) {
      const n = this.#next++;
      const id = digits <= 4
        ? `${prefix}_${hex(hash(`${salt}:${n}:${k}`))}`
        : `${prefix}_${Array.from({ length: Math.ceil(digits / 8) }, (_, i) => hex(hash(`${salt}:${n}:${k}:${i}`), 8)).join('').slice(0, digits)}`;
      if (!this.#state.benches.some((b) => b.id === id) && !this.#state.entries.some((e) => e.id === id) && !this.#state.loops.some((l) => l.id === id)) return id;
    }
  }
  #bench(id: string): MBench {
    const b = this.#state.benches.find((x) => x.id === id);
    if (!b) throw new ApiError(404, 'bench_not_found', `No benchmark with id ${id}.`, 'List them with GET /api/bench/benchmarks.');
    return b;
  }
  #entryOf(b: MBench, id: string): MEntry {
    const e = this.#state.entries.find((x) => x.id === id && x.benchId === b.id);
    if (!e) throw new ApiError(404, 'bench_entry_not_found', `${b.name} has no entry ${id}.`);
    return e;
  }
  #loopOf(b: MBench, id: string): MLoop {
    const l = this.#state.loops.find((x) => x.id === id && x.benchId === b.id);
    if (!l) throw new ApiError(404, 'bench_loop_not_found', `${b.name} has no loop ${id}.`);
    return l;
  }
  #entriesOf = (b: MBench) => this.#state.entries.filter((e) => e.benchId === b.id);
  #ready = (id: string, now: number): MBench => { const b = this.#bench(id); this.advance(now); return b; };
  #status = (e: MEntry, now: number): BenchEntry['status'] => e.end ? e.end.status : e.startedAt === null || now < e.startedAt ? 'queued' : e.stopAt !== null ? 'stopping' : 'running';

  #passes(e: MEntry, b: MBench): { condition: string | null; severity: number | null }[] {
    const out: { condition: string | null; severity: number | null }[] = [{ condition: null, severity: null }];
    if (!e.conditions) return out;
    for (const c of b.plan.conditions) if (!e.conditionsRun || e.conditionsRun.includes(c.condition)) for (const severity of c.severities) out.push({ condition: c.condition, severity });
    return out;
  }

  #toBench(b: MBench): Bench {
    const entries = rankEntries(this.#entriesOf(b).map((e) => this.#toEntry(e)));
    const fp = fingerprintOf(b);
    const top = entries.find((e) => e.status === 'done' && e.score && e.fingerprint === fp);
    const class_boxes = b.classes.map(() => 0);
    for (const im of b.images) for (const x of im.boxes) class_boxes[x.class] = (class_boxes[x.class] ?? 0) + 1;
    return {
      id: b.id, name: b.name, description: b.description, classes: [...b.classes], created: iso(b.createdAt),
      source: { ...b.source }, source_name: b.sourceName, images: b.images.length, boxes: class_boxes.reduce((a, n) => a + n, 0),
      class_boxes, plan: clonePlan(b.plan), seed: b.seed, fingerprint: fp, entries: entries.length,
      best: top?.score ? { entry_id: top.id, name: top.name, score: top.score.total, partial: top.score.partial } : null,
      active: entries.some(isEntryActive) || this.#state.loops.some((l) => l.benchId === b.id && !l.end),
    };
  }

  #toEntry(e: MEntry, now = Date.now()): BenchEntry {
    const b = this.#bench(e.benchId);
    const passes = this.#passes(e, b);
    const total = e.open ? e.images * (1 + b.plan.conditions.reduce((n, c) => n + c.severities.length, 0)) : e.images * passes.length;
    const status = this.#status(e, now);
    const done = e.open ? e.open.records.length : e.end?.status === 'done' ? total
      : e.startedAt !== null && now > e.startedAt ? Math.min(total, Math.floor(((Math.min(now, e.end?.at ?? now, e.stopAt ?? now) - e.startedAt) / e.duration) * total)) : 0;
    const pass = status === 'done' || e.open ? null : passes[Math.min(passes.length - 1, Math.floor(done / Math.max(1, e.images)))];
    const r = e.end?.status === 'done' ? e.result : null;
    const f = total === 0 || e.end?.status === 'done' ? 1 : done / total;
    const u = e.usage;
    return {
      id: e.id, bench_id: e.benchId, name: e.name, contestant: { ...e.contestant }, status,
      created: iso(e.createdAt), finished: e.end ? iso(e.end.at) : null,
      progress: { done, total, condition: pass?.condition ?? null, severity: pass?.severity ?? null },
      images: e.images, conditions: e.conditions, scored: e.scored, fingerprint: e.fingerprint,
      missing_classes: e.missing.map((i) => b.classes[i] ?? String(i)),
      score: r ? r.score : null, map50_95: r ? r.accuracy.map50_95 : null, ci95: r ? [r.accuracy.ci95[0], r.accuracy.ci95[1]] : null,
      conditions_run: r ? (r.robustness?.conditions.length ?? 0) : 0, speed: r && e.speed ? { ...e.speed } : null,
      usage: u ? (f === 1 ? { ...u } : { calls: e.end?.status === 'failed' ? 1 : Math.round(u.calls * f), input_tokens: Math.round(u.input_tokens * f), cached_input_tokens: Math.round(u.cached_input_tokens * f), output_tokens: Math.round(u.output_tokens * f), cost_usd: u.cost_usd === null ? null : Math.round(u.cost_usd * f * 1e6) / 1e6 }) : null,
      error: e.end?.error ?? null, ...(e.end?.hint ? { hint: e.end.hint } : {}),
    };
  }

  #toLoop(l: MLoop): BenchLoop {
    const [first, last] = [l.generations[0], l.generations.at(-1)];
    const verdict = l.end?.status === 'done' && first?.ci95 && last?.map50_95 != null && l.generations.length >= 2
      ? last.map50_95 > first.ci95[1] ? 'improved' : last.map50_95 < first.ci95[0] ? 'regressed' : 'held' : null;
    return {
      id: l.id, bench_id: l.benchId, name: l.name, status: l.end ? l.end.status : l.stopAt !== null ? 'stopping' : 'running',
      phase: l.end ? null : (l.step?.phase ?? 'benchmarking'), created: iso(l.createdAt), finished: l.end ? iso(l.end.at) : null,
      config: structuredClone(l.config),
      generations: l.generations.map((g) => ({ ...g, labels: g.labels ? { ...g.labels } : null, ci95: g.ci95 ? [g.ci95[0], g.ci95[1]] : null })),
      verdict, error: l.end?.error ?? null, ...(l.end?.hint ? { hint: l.end.hint } : {}),
    };
  }

  #tell(e: MEntry, now: number) { e.lastEmit = now; const out = this.#toEntry(e, now); this.#hub.emit(e.benchId, (h) => h.entry?.(out)); }
  #emitBench(b: MBench): Bench { const out = this.#toBench(b); this.#hub.emit(b.id, (h) => h.bench?.(out)); return out; }
  #emitEntry(b: MBench, e: MEntry, now: number, withBench = false): BenchEntry {
    const out = this.#toEntry(e, now);
    this.#hub.emit(b.id, (h) => h.entry?.(out));
    if (withBench) this.#emitBench(b);
    return out;
  }

  #finish(e: MEntry, at: number) {
    const b = this.#bench(e.benchId);
    e.result = generateResult({ benchId: b.id, entryId: e.id, classes: b.classes.length, plan: b.plan, benchImages: b.images.length, images: b.images.slice(0, e.images), conditions: e.conditions, conditionsRun: e.conditionsRun, scored: e.scored, missing: new Set(e.missing), skill: e.skill });
    e.end = { status: 'done', at, error: null, hint: null };
  }

  advance(now: number) {
    for (const e of this.#state.entries) {
      if (!e.open || now - e.open.lastPart < 30 * MIN) continue;
      e.open = null;
      e.end = { status: 'failed', at: now, error: 'no predictions arrived for 30 minutes', hint: 'start it again (POST /api/bench/benchmarks/{id}/entries with contestant.open: true) and send its parts without long pauses' };
      this.#tell(e, now);
    }
    for (let guard = 0; guard < 200 && this.#step(now); guard++) {}
    for (const e of this.#state.entries) if (!e.end && e.startedAt !== null && now >= e.startedAt && now - e.lastEmit >= 500) this.#tell(e, now);
  }

  #step(now: number): boolean {
    let first: { e: MEntry; at: number; kind: MEnd['status'] } | null = null;
    for (const e of this.#state.entries) {
      if (e.end || e.startedAt === null) continue;
      const candidates: { at: number; kind: MEnd['status'] }[] = [{ at: e.startedAt + e.duration, kind: 'done' }];
      if (e.failAfter) candidates.push({ at: e.startedAt + e.failAfter.ms, kind: 'failed' });
      if (e.stopAt !== null) candidates.push({ at: e.stopAt, kind: 'stopped' });
      const c = candidates.sort((a, b) => a.at - b.at)[0]!;
      if (c.at <= now && (!first || c.at < first.at)) first = { e, ...c };
    }
    const busy = this.#state.entries.some((e) => e.slot && !e.end && e.startedAt !== null);
    const waiting = this.#state.entries.filter((e) => e.slot && !e.end && e.startedAt === null).sort((a, b) => a.createdAt - b.createdAt)[0];
    if (!busy && waiting && waiting.createdAt + 400 <= now) {
      waiting.startedAt = Math.max(waiting.createdAt + 400, ...this.#state.entries.filter((e) => e.slot && e.end).map((e) => e.end!.at));
      this.#tell(waiting, now);
      return true;
    }
    const loopAt = this.#state.loops.filter((l) => !l.end).map((l) => ({ l, at: this.#loopDue(l) })).filter((x) => x.at !== null && x.at <= now).sort((a, b) => a.at! - b.at!)[0];
    if (loopAt && (!first || loopAt.at! <= first.at)) { this.#advanceLoop(loopAt.l, this.#bench(loopAt.l.benchId), now); return true; }
    if (!first) return false;
    const { e, at, kind } = first;
    if (kind === 'done') this.#finish(e, at);
    else e.end = kind === 'failed' ? { status: 'failed', at, error: e.failAfter!.error, hint: e.failAfter!.hint } : { status: 'stopped', at, error: null, hint: null };
    this.#tell(e, now);
    const b = this.#state.benches.find((x) => x.id === e.benchId);
    if (b) this.#emitBench(b);
    return true;
  }

  #loopDue(l: MLoop): number | null {
    if (l.stopAt !== null) return l.stopAt;
    const s = l.step;
    if (!s) return l.createdAt;
    if (s.phase === 'labeling') return s.at + 4 * SEC;
    if (s.phase === 'training') return s.at + 12 * SEC;
    return this.#state.entries.find((x) => x.id === s.entryId)?.end?.at ?? null;
  }

  #advanceLoop(l: MLoop, b: MBench, now: number) {
    if (l.end) return;
    const end = (status: MEnd['status'], at: number, error: string | null = null, hint: string | null = null) => { l.end = { status, at, error, hint }; l.step = null; };
    const tell = () => { const out = this.#toLoop(l); this.#hub.emit(b.id, (h) => h.loop?.(out)); };
    if (l.stopAt !== null && l.stopAt <= now) { end('stopped', l.stopAt); return tell(); }
    const s = l.step;
    if (!s) {
      const fp = fingerprintOf(b);
      const had = this.#state.entries.find((e) => e.benchId === b.id && e.contestant.kind === 'model' && e.contestant.model_id === l.teacher.id && e.end?.status === 'done' && e.fingerprint === fp && !e.result?.score.partial);
      const entry = had ?? this.#loopEntry(l, b, l.teacher.name, l.teacher.id, l.teacher.arch, l.teacher.skill, l.createdAt);
      l.generations = [emptyGen(0, { model_id: l.teacher.id, model_name: l.teacher.name, entry_id: entry.id })];
      l.step = { gen: 0, phase: 'benchmarking', at: l.createdAt, entryId: entry.id };
      this.#fillGen(l, 0, entry);
      if (had) this.#afterBenchmark(l, l.createdAt + 300);
      return tell();
    }
    const at = this.#loopDue(l);
    if (at === null || at > now) return;
    if (s.phase === 'benchmarking') {
      const e = this.#state.entries.find((x) => x.id === s.entryId);
      if (e?.end?.status !== 'done') { end('failed', at, `The benchmark entry of ${l.generations[s.gen]?.model_name ?? 'the model'} did not finish (${e?.end?.status ?? 'gone'}).`, 'Start the loop again.'); return tell(); }
      this.#fillGen(l, s.gen, e);
      this.#afterBenchmark(l, at);
    } else if (s.phase === 'labeling') {
      const teacher = l.generations[s.gen - 1]!;
      const te = this.#state.entries.find((x) => x.id === teacher.entry_id);
      const threshold = l.config.min_confidence ?? te?.result?.self_labeling.threshold ?? null;
      if (threshold === null) { const why = noThresholdError(teacher.model_name ?? l.teacher.name); end('failed', at, why.error, why.hint); return tell(); }
      const imgs = l.pool.images - l.pool.excluded;
      const kept = poolLabels(imgs, te?.result ? labelsPerImage(te.result, te.images, threshold) : 0, `${l.id}:${s.gen}`);
      if (kept.labeled < MIN_LABELED_IMAGES) { const why = starvedError(teacher.model_name ?? l.teacher.name, kept.boxes, kept.labeled, imgs, threshold); end('failed', at, why.error, why.hint); return tell(); }
      l.generations[s.gen]!.labels = { threshold, images: imgs, labeled_images: kept.labeled, boxes: kept.boxes, excluded: l.pool.excluded, dataset_id: `ds_${hex(hash(`${l.id}:${s.gen}:ds`))}` };
      l.generations[s.gen]!.run_id = `run_${hex(hash(`${l.id}:${s.gen}:run`))}`;
      l.step = { gen: s.gen, phase: 'training', at, entryId: null };
    } else {
      const [g, prev] = [l.generations[s.gen]!, l.generations[s.gen - 1]!];
      g.model_id = `m_${hex(hash(`${l.id}:${s.gen}:model`))}`;
      g.model_name = studentName(l.name, s.gen);
      const skill: Skill = { ...(this.#state.entries.find((x) => x.id === prev.entry_id)?.skill ?? l.teacher.skill), map: (prev.map50_95 ?? l.teacher.skill.map) + (l.gains[s.gen - 1] ?? 0.01) };
      const e = this.#loopEntry(l, b, g.model_name, g.model_id, l.student, skill, at);
      g.entry_id = e.id;
      l.step = { gen: s.gen, phase: 'benchmarking', at, entryId: e.id };
    }
    tell();
  }

  #afterBenchmark(l: MLoop, at: number) {
    const s = l.step!;
    if (s.gen >= (l.config.generations ?? 1)) { l.end = { status: 'done', at, error: null, hint: null }; l.step = null; return; }
    l.generations.push(emptyGen(s.gen + 1));
    l.step = { gen: s.gen + 1, phase: 'labeling', at, entryId: null };
    const te = this.#state.entries.find((x) => x.id === l.generations[s.gen]?.entry_id);
    if (l.config.min_confidence == null && te?.result && te.result.self_labeling.threshold === null) {
      const why = noThresholdError(l.generations[s.gen]?.model_name ?? l.teacher.name);
      l.end = { status: 'failed', at, error: why.error, hint: why.hint };
      l.step = null;
    }
  }

  #fillGen(l: MLoop, gen: number, e: MEntry) {
    if (e.end?.status === 'done' && e.result) Object.assign(l.generations[gen]!, { score: e.result.score.total, map50_95: e.result.accuracy.map50_95, ci95: [...e.result.accuracy.ci95] as [number, number] });
  }

  #loopEntry(l: MLoop, b: MBench, name: string, modelId: string, arch: string, skill: Skill, at: number): MEntry {
    const [msPass, msImg, params] = ARCH_BENCH[arch] ?? [5, 5, 9_000_000];
    const e = makeEntry(b, { id: this.#id('be', `${l.id}:${name}`), name, createdAt: at, skill, contestant: { kind: 'model', model_id: modelId, arch: arch as 'folo-n', params, imgsz: l.teacher.imgsz }, speed: { device: 'gpu:0', ms_per_image: msImg } });
    e.duration = e.images * this.#passes(e, b).length * msPass * 0.4;
    this.addEntry(e);
    const out = this.#toEntry(e, at);
    this.#hub.emit(b.id, (h) => h.entry?.(out));
    return e;
  }

  // ---------- Benchmarks CRUD & images ----------
  catalog = (): BenchCatalog => catalog();
  list(now: number): Bench[] { this.advance(now); return this.#state.benches.map((b) => this.#toBench(b)); }
  get = (id: string, now: number): Bench => this.#toBench(this.#ready(id, now));
  subscribe = (id: string, h: BenchEventHandlers) => this.#hub.subscribe(id, h);
  tick(id: string, now: number) { if (this.#state.benches.some((x) => x.id === id)) this.advance(now); }

  #checkFields(body: { name?: string; description?: string }) {
    if (body.name !== undefined && (!body.name.trim() || body.name.trim().length > BENCH_NAME_MAX)) throw new ApiError(400, 'invalid_body', `field \`name\`: must not be blank, at most ${BENCH_NAME_MAX} characters`);
    if (body.description !== undefined && body.description.length > DESCRIPTION_MAX) throw new ApiError(400, 'invalid_body', `field \`description\`: at most ${DESCRIPTION_MAX} characters`);
  }
  #checkPlan(plan: BenchPlan) { const e = planError(plan, CONDITIONS); if (e) throw new ApiError(400, 'invalid_body', `field \`plan\`: ${e}`); }
  #checkSeed(seed: number, field = 'seed') { if (!Number.isSafeInteger(seed) || seed < 0) throw new ApiError(400, 'invalid_body', `field \`${field}\`: a whole number from 0 to ${SEED_MAX}`); }
  #checkCondition(condition: string | undefined, severity: number | undefined) {
    if (condition === undefined && severity === undefined) return;
    if (condition === undefined || severity === undefined) throw new ApiError(400, 'invalid_query', '`condition` and `severity` go together');
    if (!CONDITIONS.some((c) => c.id === condition)) throw new ApiError(400, 'invalid_query', `unknown condition \`${condition}\``);
    if (!Number.isInteger(severity) || severity < 1 || severity > MAX_SEVERITY) throw new ApiError(400, 'invalid_query', `severity must be in 1..=${MAX_SEVERITY}`);
  }

  #sourceImages(source: BenchSource, now: number): { name: string; classes: string[]; images: Omit<BenchImg, 'id'>[] } {
    if (source.kind === 'dataset') {
      const spec = this.host.datasets().find((d) => d.id === source.dataset_id);
      if (!spec) throw new ApiError(404, 'dataset_not_found', `No dataset with id ${source.dataset_id}.`, 'List datasets with GET /api/datasets.');
      const split: Split = source.split ?? 'val';
      return { name: spec.name, classes: [...spec.classes], images: specBenchImgs(spec, splitOffset(spec, split), spec.splits[split]) };
    }
    try { const job = this.host.labeling.labeled(source.job_id, now); return { name: job.name, classes: job.classes, images: job.images.map(({ file, width, height, boxes, from }) => ({ file, width, height, boxes, from })) }; }
    catch { throw new ApiError(404, 'label_job_not_found', `No labeling job with id ${source.job_id}.`, 'List them with GET /api/label/jobs.'); }
  }

  create(body: CreateBench, now: number): Bench {
    this.#checkFields(body);
    if (!body.name?.trim()) throw new ApiError(400, 'invalid_body', 'field `name`: must not be blank');
    if (body.plan) this.#checkPlan(body.plan);
    let classes: string[]; let source: BenchSource; let sourceName: string; let images: BenchImg[]; let seed: number;
    if (body.source.kind === 'generated') {
      const gs = body.source;
      const bad = Object.keys(body).find((k) => !GEN_TOP_KEYS.has(k)) ?? Object.keys(gs).find((k) => !GEN_SRC_KEYS.has(k));
      if (bad) throw new ApiError(422, 'invalid_body', `Failed to deserialize the JSON body into the target type: unknown field \`${bad}\``);
      if (gs.images != null && body.max_images != null && gs.images !== body.max_images) throw new ApiError(400, 'invalid_body', `source.images (${gs.images}) and max_images (${body.max_images}) disagree: give one or the same count`);
      const count = gs.images ?? body.max_images ?? GENERATED_IMAGES_DEFAULT;
      if (!Number.isInteger(count) || count < 1 || count > IMAGES_MAX) throw new ApiError(400, 'invalid_body', `field \`source.images\`: 1 to ${IMAGES_MAX}`);
      if (gs.seed != null && body.seed != null && gs.seed !== body.seed) throw new ApiError(400, 'invalid_body', `source.seed (${gs.seed}) and seed (${body.seed}) disagree: give one or the same seed`);
      seed = gs.seed ?? body.seed ?? 0;
      this.#checkSeed(seed);
      const imgsz = gs.imgsz ?? GENERATED_IMGSZ_DEFAULT;
      if (!Number.isInteger(imgsz) || imgsz < GENERATED_IMGSZ_MIN || imgsz > GENERATED_IMGSZ_MAX) throw new ApiError(400, 'invalid_body', `field \`source.imgsz\`: ${GENERATED_IMGSZ_MIN} to ${GENERATED_IMGSZ_MAX}`);
      classes = (gs.classes ?? [...GENERATED_CLASSES_DEFAULT]).map((c) => c.trim());
      if (!classes.length || classes.length > GENERATED_CLASSES_MAX || classes.some((c) => !c)) throw new ApiError(400, 'invalid_body', `field \`source.classes\`: 1 to ${GENERATED_CLASSES_MAX} non-empty class names`);
      if (new Set(classes).size !== classes.length) throw new ApiError(400, 'invalid_body', 'field `source.classes`: class names must be distinct');
      const shapeDup = generatedShapeCollision(classes);
      if (shapeDup) throw new ApiError(400, 'invalid_body', `two classes name the shape "${shapeDup}"`);
      const sc = (num: number, den: number) => Math.max(GENERATED_IMGSZ_MIN, Math.round((imgsz * num) / den));
      const renderShapes = resolveGeneratedShapes(classes);
      sourceName = generatedSourceName({ images: count, imgsz, seed, vary_aspect: !!gs.vary_aspect });
      const spec: MockDatasetSpec = {
        id: `gen_${seed}_${imgsz}_${classes.join('_')}`, name: sourceName, path: 'generated', format: 'yolo', classes,
        classWeights: classes.map(() => 1), classShape: renderShapes.map((s) => (s === 'circle' || s === 'ring' ? 'round' : 'square')),
        renderShapes, splits: { train: 0, val: count, test: 0 }, width: imgsz, height: imgsz,
        frames: gs.vary_aspect ? [{ width: imgsz, height: imgsz, weight: 3 }, { width: imgsz, height: sc(3, 4), weight: 2 }, { width: sc(3, 4), height: imgsz, weight: 2 }, { width: imgsz, height: sc(9, 16), weight: 2 }, { width: imgsz, height: sc(2, 3), weight: 1 }] : undefined,
        meanBoxes: 4.5, emptyRate: 0.02, sizeRange: [0.08, 0.36], brokenLabels: 0, createdAgoS: 0, style: 'shapes', seed,
      };
      source = { kind: 'dataset', dataset_id: GENERATED_SOURCE_ID, split: null };
      images = specBenchImgs(spec, 0, count, (_, i) => `${String(i).padStart(6, '0')}.jpg`).map((im, i) => ({ ...im, id: String(i + 1) }));
    } else {
      const max = body.max_images ?? IMAGES_DEFAULT;
      if (!Number.isInteger(max) || max < 1 || max > IMAGES_MAX) throw new ApiError(400, 'invalid_body', `field \`max_images\`: 1 to ${IMAGES_MAX}`);
      const src = this.#sourceImages(body.source, now);
      const where = body.source.kind === 'dataset' ? `the ${body.source.split ?? 'val'} split of ${src.name}` : src.name;
      if (!src.images.length) throw new ApiError(400, 'invalid_dataset', `${where[0]!.toUpperCase()}${where.slice(1)} has no labeled image.`, body.source.kind === 'label_job' ? 'Label some of its images first.' : 'Pick a split that has images.');
      seed = body.seed ?? 0;
      this.#checkSeed(seed);
      classes = src.classes;
      source = body.source.kind === 'dataset' ? { kind: 'dataset', dataset_id: body.source.dataset_id, split: body.source.split ?? 'val' } : { ...body.source };
      sourceName = src.name;
      images = sampleImages(src.images, seed, body.name, max);
    }
    const b: MBench = { id: this.#id('bn', body.name + now, 12), name: body.name.trim(), description: body.description ?? '', classes, createdAt: now, source, sourceName, images, plan: clonePlan(body.plan ?? catalog().default_plan), seed };
    this.addBench(b);
    return this.#toBench(b);
  }

  update(id: string, body: UpdateBench, now: number): Bench {
    const b = this.#ready(id, now);
    this.#checkFields(body);
    if (body.plan) {
      const n = this.#entriesOf(b).filter((e) => planFreezes(this.#status(e, now))).length;
      if (n) throw new ApiError(409, 'bench_frozen', `${b.name} has ${n} finished or running ${n === 1 ? 'entry' : 'entries'}: its plan is fixed so they stay comparable.`, 'Delete those entries, or make a new benchmark with the plan you want.');
      this.#checkPlan(body.plan);
      b.plan = clonePlan(body.plan);
    }
    if (body.name !== undefined) b.name = body.name.trim();
    if (body.description !== undefined) b.description = body.description;
    return this.#emitBench(b);
  }

  delete(id: string, now: number) {
    const b = this.#ready(id, now);
    if (this.#entriesOf(b).some((e) => isEntryActive(this.#toEntry(e, now))) || this.#state.loops.some((l) => l.benchId === b.id && !l.end))
      throw new ApiError(409, 'bench_active', `An entry or a loop of ${b.name} is running.`, 'Stop it first, or wait for it to finish.');
    this.#state.benches = this.#state.benches.filter((x) => x !== b);
    this.#state.entries = this.#state.entries.filter((e) => e.benchId !== b.id);
    this.#state.loops = this.#state.loops.filter((l) => l.benchId !== b.id);
  }

  design(id: string, body: DesignBench, now: number): BenchDesign {
    const b = this.#ready(id, now);
    checkAgentId(body.agent);
    if ((body.note ?? '').length > DESIGN_NOTE_MAX) throw new ApiError(400, 'invalid_body', `note must be at most ${DESIGN_NOTE_MAX} characters`);
    const checkedModel = checkMockModel(body.model);
    const agent = this.host.agents().find((a) => a.id === body.agent);
    if (!agent?.available) throw new ApiError(501, 'not_supported', `${AGENT_NAME[body.agent]} is not installed on the server's machine.`, agent?.hint);
    const { model } = resolveAgentRequest(body.agent, checkedModel, body.effort, agent.default_model, agent.default_effort);
    if (this.designFails) throw new ApiError(502, 'agent_failed', `${AGENT_NAME[body.agent]} answered, but not with a plan: its reply had no \`conditions\` array.`, 'Ask again; a larger model (Sonnet) follows the format more reliably.');
    const text = `${b.description}\n${body.note ?? ''}`;
    return { plan: designPlan(text, body.agent, model), usage: designUsage(text, body.agent, model) };
  }

  #toImage = (im: BenchImg, condition?: string, severity?: number): BenchImage =>
    ({ id: im.id, file: im.file, width: im.width, height: im.height, boxes: conditionBoxes(im.boxes, im.width, im.height, condition, severity) });
  images(id: string, q: BenchImagesQuery, now: number): BenchImagePage {
    const b = this.#ready(id, now);
    this.#checkCondition(q.condition, q.severity);
    return { total: b.images.length, images: pageSlice(b.images, q.offset, q.limit, IMAGES_PAGE_MAX).map((im) => this.#toImage(im, q.condition, q.severity)) };
  }
  imageUrl(benchId: string, imageId: string, o: BenchImageOptions): Promise<string> {
    const b = this.#bench(benchId);
    this.#checkCondition(o.condition, o.severity);
    const im = b.images.find((x) => x.id === imageId);
    if (!im) return Promise.reject(new ApiError(404, 'bench_image_not_found', `${b.name} has no image ${imageId}.`));
    return this.#urls.get(`${b.id}/${im.id}/${o.condition ?? ''}/${o.severity ?? ''}/${o.thumb ?? 0}`, async () => {
      const base = 'blob' in im.from ? im.from.blob : await renderImage(im.from.spec, image(im.from.spec, im.from.index), im.from.index, o.thumb);
      return o.condition ? renderCondition(base, { condition: o.condition, severity: o.severity ?? 1, boxes: im.boxes, fullWidth: im.width, seed: `${b.seed}:${im.id}` }) : base;
    });
  }

  // ---------- Entries ----------
  entries = (id: string, now: number): BenchEntry[] => rankEntries(this.#entriesOf(this.#ready(id, now)).map((e) => this.#toEntry(e, now)));
  entry = (id: string, entryId: string, now: number): BenchEntry => this.#toEntry(this.#entryOf(this.#ready(id, now), entryId), now);
  #modelSkill(m: Model, salt: string): Skill {
    const [r, map, big] = [rng(hash(`skill:${m.id}:${salt}`)), m.metrics?.map50_95 ?? 0.45, m.arch === 'folo-n' ? 1 : m.arch === 'folo-s' ? 0.9 : 0.82];
    return { map: map * (0.97 + r() * 0.05), fragility: big * (0.95 + r() * 0.1), ece: 0.035 + r() * 0.04, iou: 0.76 + r() * 0.05, selfRecall: Math.min(0.9, 0.2 + map * 0.8) };
  }

  start(id: string, body: StartBenchEntry, now: number): BenchEntry {
    const b = this.#ready(id, now);
    const c = body.contestant;
    if (c?.kind !== 'model' && c?.kind !== 'agent' && c?.kind !== 'external')
      throw new ApiError(422, 'invalid_body', `field \`contestant\`: unknown variant \`${String((c as { kind?: unknown })?.kind)}\`, expected \`model\`, \`agent\` or \`external\``);
    if (c.kind === 'external') {
      if (!body.name?.trim()) throw new ApiError(400, 'invalid_body', 'field `name`: required for an external contestant');
      if (body.max_images != null || body.conditions != null) throw new ApiError(400, 'invalid_body', '`max_images` and `conditions` are not for an external contestant');
    }
    if (body.name != null && body.name.trim().length > BENCH_NAME_MAX) throw new ApiError(400, 'invalid_body', `field \`name\`: at most ${BENCH_NAME_MAX} characters`);
    if (body.max_images != null && (!Number.isInteger(body.max_images) || body.max_images < 1 || body.max_images > b.images.length))
      throw new ApiError(400, 'invalid_body', `field \`max_images\`: 1 to ${b.images.length}, the benchmark's images`);
    let e: MEntry;
    if (c.kind === 'model') {
      const m = this.host.models().find((x) => x.id === c.model_id);
      if (!m) throw new ApiError(404, 'model_not_found', `No model with id ${c.model_id}.`);
      const missing = missingClasses(b.classes, m.classes);
      if (missing.length === b.classes.length) throw new ApiError(400, 'bench_class_mismatch', `None of ${m.name}'s ${m.classes.length} classes is a class of ${b.name}.`, `The benchmark's classes are ${b.classes.join(', ')}; a model is matched to them by name.`);
      const [msPass, msImg] = ARCH_BENCH[m.arch] ?? [5, 5, 0];
      e = makeEntry(b, { id: this.#id('be', m.id + now), name: body.name?.trim() || m.name, createdAt: now, contestant: { kind: 'model', model_id: m.id, arch: m.arch, params: m.params, imgsz: m.imgsz }, images: body.max_images ?? b.images.length, conditions: body.conditions ?? true, missing, skill: this.#modelSkill(m, b.id), speed: { device: 'gpu:0', ms_per_image: msImg } });
      e.duration = e.images * this.#passes(e, b).length * msPass;
    } else if (c.kind === 'agent') {
      checkAgentId(c.agent);
      const checkedModel = checkMockModel(c.model);
      const agent = this.host.agents().find((a) => a.id === c.agent);
      if (!agent?.available) throw new ApiError(501, 'not_supported', `${AGENT_NAME[c.agent]} is not installed on the server's machine.`, agent?.hint);
      const { model, effort } = resolveAgentRequest(c.agent, checkedModel, c.effort, agent.default_model, agent.default_effort);
      e = makeEntry(b, { id: this.#id('be', c.agent + now), name: body.name?.trim() || agentEntryName(c.agent, model), createdAt: now, contestant: { kind: 'agent', agent: c.agent, model, effort }, images: body.max_images ?? Math.min(AGENT_IMAGES, b.images.length), conditions: body.conditions ?? false, scored: false, skill: agentSkill(c.agent, model, effort, `${b.id}:${now}`), startedAt: now + 600 });
      const totalPasses = e.images * this.#passes(e, b).length;
      e.duration = Math.ceil(totalPasses / PER_CALL[c.agent]!) * CALL_MS;
      e.usage = agentUsage(c.agent, model, effort, totalPasses, b.description, `${b.id}:${e.id}`);
    } else if (c.open) {
      const [keys, first, scored] = [new Set<string>(), c.predictions ?? [], c.scored ?? true];
      const check = checkPredictions(first, this.#ctx(b, c.scored), { part: true, seen: keys });
      if (!check.ok) throw new ApiError(400, 'invalid_body', check.error);
      e = makeEntry(b, { id: this.#id('be', (body.name ?? '') + now), name: (body.name ?? '').trim(), createdAt: now, contestant: { kind: 'external' }, conditions: false, scored, skill: { map: 0, fragility: 1, ece: 0, iou: 0.6, selfRecall: 0 }, startedAt: now, duration: Infinity, open: { records: [...first], keys, byKey: new Map(first.map((r) => [predictionKey(r.image, r.condition, r.severity), boxesKey(r.boxes, scored)])), lastPart: now, boxes: first.reduce((n, r) => n + r.boxes.length, 0) } });
    } else {
      const check = checkPredictions(c.predictions ?? [], this.#ctx(b, c.scored));
      if (!check.ok) throw new ApiError(400, 'invalid_body', check.error);
      const scored = c.scored ?? true;
      e = makeEntry(b, { id: this.#id('be', (body.name ?? '') + now), name: (body.name ?? '').trim(), createdAt: now, contestant: { kind: 'external' }, conditions: check.summary.conditions.length > 0, conditionsRun: check.summary.conditions.length < b.plan.conditions.length ? check.summary.conditions : null, scored, skill: externalSkill(b, check.predictions, scored), startedAt: now });
      this.addEntry(e);
      this.#finish(e, now);
      return this.#emitEntry(b, e, now, true);
    }
    this.addEntry(e);
    this.advance(now);
    return this.#emitEntry(b, e, now, true);
  }

  #ctx = (b: MBench, scored?: boolean) => ({ imageIds: b.images.map((i) => i.id), classes: b.classes.length, plan: b.plan, catalog: CONDITIONS.map((x) => x.id), names: Object.fromEntries(CONDITIONS.map((x) => [x.id, x.name])), scored });
  #open(b: MBench, entryId: string, now: number) {
    const e = this.#entryOf(b, entryId);
    if (!e.open) throw new ApiError(409, 'bench_entry_not_open', `${e.name} is not an open external entry (it is ${this.#status(e, now)}).`, 'Create one with `contestant.open: true`.');
    return e as MEntry & { open: NonNullable<MEntry['open']> };
  }

  sendPredictions(id: string, entryId: string, predictions: BenchPrediction[], now: number): BenchEntry {
    const b = this.#ready(id, now);
    const e = this.#open(b, entryId, now);
    const fresh: BenchPrediction[] = [];
    for (const [i, r] of (predictions ?? []).entries()) {
      const k = r && typeof r.image === 'string' ? predictionKey(r.image, r.condition, r.severity) : null;
      const had = k !== null ? e.open.byKey.get(k) : undefined;
      if (had === undefined) fresh.push(r);
      else if (had !== boxesKey(r.boxes, e.scored)) throw new ApiError(400, 'invalid_body', `Record ${i + 1}: image "${r.image}"${r.condition ? ` under ${r.condition} ${r.severity}` : ''} was received before with other boxes.`);
    }
    const keys = new Set(e.open.keys);
    const check = checkPredictions(fresh, this.#ctx(b, e.scored), { part: true, seen: keys });
    if (!check.ok) throw new ApiError(400, 'invalid_body', check.error);
    const boxes = e.open.boxes + fresh.reduce((n, r) => n + r.boxes.length, 0);
    if (boxes > openBoxesMax) throw new ApiError(400, 'invalid_body', `this part would make the entry hold ${boxes} boxes in memory, more than its ${openBoxesMax}: send it pass by pass (the unchanged images, then each condition and severity), so each condition's severity is graded and let go of as soon as all its images are in`);
    e.open.records.push(...fresh);
    for (const r of fresh) e.open.byKey.set(predictionKey(r.image, r.condition, r.severity), boxesKey(r.boxes, e.scored));
    Object.assign(e.open, { keys, boxes, lastPart: now });
    return this.#emitEntry(b, e, now);
  }

  finishEntry(id: string, entryId: string, now: number): BenchEntry {
    const b = this.#ready(id, now);
    const e = this.#open(b, entryId, now);
    const check = checkPredictions(e.open.records, this.#ctx(b, e.scored));
    if (!check.ok) throw new ApiError(400, 'invalid_body', check.error);
    e.conditions = check.summary.conditions.length > 0;
    e.conditionsRun = check.summary.conditions.length < b.plan.conditions.length ? check.summary.conditions : null;
    e.skill = externalSkill(b, e.open.records, e.scored);
    (e as MEntry).open = null;
    this.#finish(e, now);
    return this.#emitEntry(b, e, now, true);
  }

  #doneEntry(b: MBench, entryId: string, now: number) {
    const e = this.#entryOf(b, entryId);
    if (e.end?.status !== 'done' || !e.result) throw new ApiError(409, 'bench_entry_not_done', `${e.name} is ${this.#status(e, now)}, not done.`, 'Results are there once the entry is done.');
    return e as MEntry & { result: NonNullable<MEntry['result']> };
  }

  result(id: string, entryId: string, now: number): BenchResult {
    const e = this.#doneEntry(this.#ready(id, now), entryId, now);
    const r = e.result;
    return { entry: this.#toEntry(e, now), accuracy: structuredClone(r.accuracy), robustness: r.robustness ? structuredClone(r.robustness) : null, calibration: r.calibration ? structuredClone(r.calibration) : null, localization: structuredClone(r.localization), self_labeling: structuredClone(r.self_labeling) };
  }

  entryImages(id: string, entryId: string, q: BenchEntryImagesQuery, now: number): BenchEntryImagePage {
    const b = this.#ready(id, now);
    const e = this.#doneEntry(b, entryId, now);
    if (q.sort && q.sort !== 'order' && q.sort !== 'worst') throw new ApiError(400, 'invalid_query', `unknown sort \`${q.sort}\`: order or worst`);
    const missing = new Set(e.missing);
    const all = b.images.slice(0, e.images).map((im, k) => ({ k, page: { image: this.#toImage(im), ...imageDetections(im, { quality: Math.min(0.97, e.skill.map + 0.24), seed: hash(`${e.id}:${im.id}`), classes: b.classes.length, missing, bestConf: e.result.accuracy.best_conf, scored: e.scored }) } }));
    if (q.sort === 'worst') all.sort((x, y) => y.page.missed + y.page.wrong - (x.page.missed + x.page.wrong) || x.k - y.k);
    return { total: all.length, conf: e.result.accuracy.best_conf, images: pageSlice(all, q.offset, q.limit, IMAGES_PAGE_MAX).map((x) => x.page) };
  }

  stopEntry(id: string, entryId: string, now: number): BenchEntry {
    const b = this.#ready(id, now);
    const e = this.#entryOf(b, entryId);
    const status = this.#status(e, now);
    if (!isEntryActive({ status })) throw new ApiError(409, 'bench_entry_not_active', `${e.name} is ${status}: nothing to stop.`);
    if (e.open) { e.end = { status: 'stopped', at: now, error: null, hint: null }; e.open = null; return this.#emitEntry(b, e, now, true); }
    if (status === 'queued') e.end = { status: 'stopped', at: now, error: null, hint: null };
    else if (e.stopAt === null) e.stopAt = now + STOP_MS;
    return this.#emitEntry(b, e, now);
  }

  deleteEntry(id: string, entryId: string, now: number) {
    const b = this.#ready(id, now);
    const e = this.#entryOf(b, entryId);
    if (isEntryActive({ status: this.#status(e, now) })) throw new ApiError(409, 'bench_entry_active', `${e.name} is running.`, 'Stop it first.');
    const loop = this.#state.loops.find((l) => !l.end && l.generations.some((g) => g.entry_id === e.id));
    if (loop) throw new ApiError(409, 'bench_entry_in_loop', `The loop ${loop.name} uses ${e.name}.`, 'Wait for the loop to end, or stop it.');
    this.#state.entries = this.#state.entries.filter((x) => x !== e);
    this.#hub.emit(b.id, (h) => h.removed?.({ id: e.id }));
    this.#emitBench(b);
  }

  // ---------- Loops ----------
  loops = (id: string, now: number): BenchLoop[] => this.#state.loops.filter((l) => l.benchId === this.#ready(id, now).id).sort((x, y) => y.createdAt - x.createdAt).map((l) => this.#toLoop(l));
  loop = (id: string, loopId: string, now: number): BenchLoop => this.#toLoop(this.#loopOf(this.#ready(id, now), loopId));

  startLoop(id: string, body: StartBenchLoop, now: number, fixedId?: string): BenchLoop {
    const b = this.#ready(id, now);
    const m = this.host.models().find((x) => x.id === body.teacher);
    if (!m) throw new ApiError(404, 'model_not_found', `No model with id ${body.teacher}.`);
    if (m.classes.length !== b.classes.length || m.classes.some((c, i) => c !== b.classes[i]))
      throw new ApiError(400, 'invalid_body', `${m.name}'s classes are not ${b.name}'s (the same names in the same order).`, `The benchmark's classes: ${b.classes.join(', ')}.`);
    const gens = body.generations ?? 1;
    if (!Number.isInteger(gens) || gens < 1 || gens > GENERATIONS_MAX) throw new ApiError(400, 'invalid_body', `field \`generations\`: 1 to ${GENERATIONS_MAX}`);
    if (body.min_confidence != null && !(body.min_confidence >= 0 && body.min_confidence <= 1)) throw new ApiError(400, 'invalid_body', 'field `min_confidence`: 0 to 1');
    const st = body.student;
    if (st?.weights && !this.host.models().some((x) => x.id === st.weights)) throw new ApiError(404, 'model_not_found', `No model with id ${st.weights} (student.weights).`, 'List models with GET /api/models.');
    if (st?.device && !['auto', 'cpu', 'gpu:0'].includes(st.device)) throw new ApiError(404, 'device_not_found', `No device ${st.device} on this machine.`, 'Devices: cpu, gpu:0.');
    if (st?.imgsz != null && st.imgsz < 64) throw new ApiError(400, 'invalid_config', `imgsz must be at least 64 for training, got ${st.imgsz}`);
    this.#checkSeed(st?.seed ?? 0, 'student.seed');
    const poolSrc = body.pool.kind === 'dataset' ? { ...body.pool, split: body.pool.split ?? 'train' } : { ...body.pool };
    const pool = this.#sourceImages(poolSrc, now);
    const keyOf = (from: BenchImg['from']) => ('spec' in from ? `${from.spec.id}/${from.index}` : from.key);
    const inBench = new Set(b.images.map((i) => keyOf(i.from)));
    const excluded = pool.images.filter((i) => inBench.has(keyOf(i.from))).length;
    if (pool.images.length - excluded <= 0) throw new ApiError(400, 'invalid_dataset', `Every image of the pool is in ${b.name}.`, 'Pick a pool the benchmark was not made from (another split, another job).');
    const config: StartBenchLoop = { name: body.name?.trim() || loopName(m.name), teacher: m.id, pool: poolSrc, generations: gens, min_confidence: body.min_confidence ?? null, student: { arch: st?.arch ?? m.arch, epochs: st?.epochs ?? 30, imgsz: st?.imgsz ?? m.imgsz, batch: st?.batch ?? null, device: st?.device ?? 'auto', weights: st?.weights ?? null, seed: st?.seed ?? 0 } };
    const r = rng(hash(`loop:${b.id}:${m.id}:${now}`));
    const l: MLoop = { id: fixedId ?? this.#id('bl', m.id + now), benchId: b.id, name: config.name!, createdAt: now, config, teacher: { id: m.id, name: m.name, arch: m.arch, imgsz: m.imgsz, skill: this.#modelSkill(m, b.id) }, student: config.student!.arch!, pool: { images: pool.images.length, excluded }, generations: [], step: null, gains: Array.from({ length: gens }, (_, g) => 0.004 + r() * 0.02 - g * 0.002), stopAt: null, end: null, lastEmit: 0 };
    this.addLoop(l);
    this.#advanceLoop(l, b, now);
    const out = this.#toLoop(l);
    this.#hub.emit(b.id, (h) => h.loop?.(out));
    return out;
  }

  stopLoop(id: string, loopId: string, now: number): BenchLoop {
    const b = this.#ready(id, now);
    const l = this.#loopOf(b, loopId);
    if (l.end) throw new ApiError(409, 'bench_loop_not_active', `${l.name} has ended.`);
    if (l.stopAt === null) {
      l.stopAt = now + STOP_MS;
      const e = l.step?.entryId ? this.#state.entries.find((x) => x.id === l.step!.entryId) : undefined;
      if (e && !e.end) this.stopEntry(b.id, e.id, now);
    }
    const out = this.#toLoop(l);
    this.#hub.emit(b.id, (h) => h.loop?.(out));
    return out;
  }

  deleteLoop(id: string, loopId: string, now: number) {
    const b = this.#ready(id, now);
    const l = this.#loopOf(b, loopId);
    if (!l.end) throw new ApiError(409, 'bench_loop_active', `${l.name} is running.`, 'Stop it first.');
    this.#state.loops = this.#state.loops.filter((x) => x !== l);
    this.#hub.emit(b.id, (h) => h.removed?.({ id: l.id }));
  }
}
