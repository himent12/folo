// Vision benchmark mock records, server rules, state container, serialization, and lazy clock advancement.

import { ApiError, type BenchEventHandlers } from '../client';
import type {
  Bench, BenchCatalog, BenchContestant, BenchEntry, BenchGeneration, BenchImage, BenchLoop, BenchLoopPhase,
  BenchPlan, BenchPrediction, BenchSource, LabelAgent, LabelAgentId, LabelUsage, Model, StartBenchLoop,
} from '../types';
import { AGENT_NAME } from '../../label';
import { clonePlan } from '../../bench/plan';
import { isEntryActive, rankEntries } from '../../bench/rules';
import { catalog } from './benchCatalog';
import { generateResult, type GeneratedResult, type Skill } from './benchResults';
import type { MockDatasetSpec } from './datasets';
import type { ImgSource, MockLabeling } from './label';
import { hash, rng } from './rng';
import { EventHub, hex, iso, MIN, SEC } from './util';

/** [msPerPass, msPerImage, params] per architecture. */
export const ARCH_BENCH: Record<string, [number, number, number]> = {
  'folo-n': [3, 2.35, 2_630_000], 'folo-s': [4.2, 4.1, 9_100_000], 'folo-m': [6.5, 7.8, 20_100_000],
  'folo-l': [9, 11.9, 25_400_000], 'folo-x': [13, 18.6, 57_000_000],
  'folo2-n': [2.6, 1.95, 1_980_992], 'folo2-s': [3.6, 3.5, 7_179_024], 'folo2-m': [5.6, 6.6, 18_159_872],
  'folo2-l': [8.4, 11.0, 25_059_616], 'folo2-x': [11.0, 15.8, 47_235_760],
};

export const PER_CALL: Record<LabelAgentId, number> = { claude: 4, codex: 8, antigravity: 8 };
export const CALL_MS = 1500;
export const STOP_MS = 1000;
export const MIN_LABELED_IMAGES = 10;
export const OPEN_BOXES_MAX = 20_000_000;
export let openBoxesMax = OPEN_BOXES_MAX;
export const setOpenBoxesMax = (n: number) => (openBoxesMax = n);
export const SEED_MAX = Number.MAX_SAFE_INTEGER;

export type BenchImg = BenchImage & { from: ImgSource };
export type MBench = { id: string; name: string; description: string; classes: string[]; createdAt: number; source: BenchSource; sourceName: string; images: BenchImg[]; plan: BenchPlan; seed: number };
export type MEnd = { status: 'done' | 'failed' | 'stopped'; at: number; error: string | null; hint: string | null };
export type MEntry = {
  id: string; benchId: string; name: string; contestant: BenchContestant; createdAt: number; images: number;
  conditions: boolean; scored: boolean; fingerprint: string; missing: number[]; skill: Skill;
  conditionsRun: string[] | null; slot: boolean; startedAt: number | null; duration: number; stopAt: number | null;
  failAfter: { ms: number; error: string; hint: string | null } | null; end: MEnd | null;
  result: GeneratedResult | null; usage: LabelUsage | null; speed: { device: string; ms_per_image: number } | null;
  lastEmit: number; open?: { records: BenchPrediction[]; keys: Set<string>; byKey: Map<string, string>; boxes: number; lastPart: number } | null;
};
export type MLoop = {
  id: string; benchId: string; name: string; createdAt: number; config: StartBenchLoop;
  teacher: { id: string; name: string; arch: string; imgsz: number; skill: Skill }; student: string;
  pool: { images: number; excluded: number }; generations: BenchGeneration[];
  step: { gen: number; phase: BenchLoopPhase; at: number; entryId: string | null } | null;
  gains: number[]; stopAt: number | null; end: MEnd | null; lastEmit: number;
};
export interface BenchHost { models: () => Model[]; datasets: () => MockDatasetSpec[]; labeling: MockLabeling; agents: () => LabelAgent[] }

export function fingerprintOf(b: Pick<MBench, 'images' | 'plan' | 'seed'>): string {
  const plan = b.plan.conditions.map((c) => `${c.condition}:${c.severities.join('.')}:${c.weight}`).join(',');
  const imgs = b.images.map((i) => `${i.file}:${i.boxes.map((x) => `${x.class},${x.x1},${x.y1},${x.x2},${x.y2}`).join(';')}`).join('|');
  return hex(hash(`${imgs}#${plan}#${b.seed}`), 8) + hex(hash(`${b.seed}#${plan}#${imgs.length}`), 8);
}

export const agentEntryName = (agent: LabelAgentId, model: string | null) => (model ? `${AGENT_NAME[agent]} (${model})` : AGENT_NAME[agent]);
export const loopName = (teacher: string) => `${teacher} loop`;
export const studentName = (loop: string, g: number) => `${loop} gen ${g}-best`;

export function makeEntry(b: MBench, o: Pick<MEntry, 'id' | 'name' | 'contestant' | 'createdAt' | 'skill'> & Partial<MEntry>): MEntry {
  return {
    benchId: b.id, images: b.images.length, conditions: true, scored: true, fingerprint: fingerprintOf(b),
    missing: [], conditionsRun: null, slot: o.contestant.kind === 'model', startedAt: null, duration: 0,
    stopAt: null, failAfter: null, end: null, result: null, usage: null, speed: null, lastEmit: 0, ...o,
  };
}

export function poolLabels(images: number, perImage: number, seed: string): { boxes: number; labeled: number } {
  const r = rng(hash(`pool:${seed}`));
  const boxes = Math.round(images * perImage * (0.96 + r() * 0.08));
  const labeled = Math.round(images * (1 - Math.exp(-perImage)) * (0.95 + r() * 0.03));
  return { boxes, labeled: Math.min(images, boxes, labeled) };
}

export const starvedError = (teacher: string, boxes: number, labeled: number, images: number, threshold: number) => ({
  error: `the teacher '${teacher}' kept ${boxes} ${boxes === 1 ? 'box' : 'boxes'} on ${labeled} of the pool's ${images} images at confidence ${Math.round(threshold * 100) / 100}: too few to train a student on (at least ${MIN_LABELED_IMAGES} images)`,
  hint: 'a lower min_confidence keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more',
});

export const noThresholdError = (teacher: string) => ({
  error: `'${teacher}' never reaches 90% precision on at least 10 labels on this benchmark, so there is no confidence to label the pool from`,
  hint: "set min_confidence: its entry's self-labeling chart shows what each confidence costs in precision and coverage",
});

export function labelsPerImage(r: Pick<GeneratedResult, 'self_labeling'>, images: number, threshold: number): number {
  const curve = r.self_labeling.curve;
  if (!curve.length || images <= 0) return 0;
  return curve.reduce((a, x) => (Math.abs(x.confidence - threshold) < Math.abs(a.confidence - threshold) ? x : a)).labels / images;
}

export function missingClasses(benchClasses: readonly string[], modelClasses: readonly string[]): number[] {
  const have = new Set(modelClasses.map((c) => c.toLowerCase()));
  return benchClasses.map((c, i) => (have.has(c.toLowerCase()) ? -1 : i)).filter((i) => i >= 0);
}

const emptyGen = (generation: number, extra: Partial<BenchGeneration> = {}): BenchGeneration => ({
  generation, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null, ...extra,
});

export class MockBenchState {
  protected readonly state: { benches: MBench[]; entries: MEntry[]; loops: MLoop[] } = { benches: [], entries: [], loops: [] };
  #hub = new EventHub<BenchEventHandlers>();
  #next = 1;
  designFails = false;

  constructor(readonly t0: number, readonly host: BenchHost) {}

  addBench(b: MBench) {
    this.state.benches.unshift(b);
    this.state.benches.sort((x, y) => y.createdAt - x.createdAt);
  }
  addEntry(e: MEntry) { this.state.entries.push(e); }
  addLoop(l: MLoop) { this.state.loops.unshift(l); }

  id(prefix: string, salt: string, digits = 4): string {
    for (let k = 0; ; k++) {
      const n = this.#next++;
      const id =
        digits <= 4
          ? `${prefix}_${hex(hash(`${salt}:${n}:${k}`))}`
          : `${prefix}_${Array.from({ length: Math.ceil(digits / 8) }, (_, i) => hex(hash(`${salt}:${n}:${k}:${i}`), 8)).join('').slice(0, digits)}`;
      if (!this.state.benches.some((b) => b.id === id) && !this.state.entries.some((e) => e.id === id) && !this.state.loops.some((l) => l.id === id)) return id;
    }
  }

  protected bench(id: string): MBench {
    const b = this.state.benches.find((x) => x.id === id);
    if (!b) throw new ApiError(404, 'bench_not_found', `No benchmark with id ${id}.`, 'List them with GET /api/bench/benchmarks.');
    return b;
  }

  protected entryOf(b: MBench, id: string): MEntry {
    const e = this.state.entries.find((x) => x.id === id && x.benchId === b.id);
    if (!e) throw new ApiError(404, 'bench_entry_not_found', `${b.name} has no entry ${id}.`);
    return e;
  }

  protected loopOf(b: MBench, id: string): MLoop {
    const l = this.state.loops.find((x) => x.id === id && x.benchId === b.id);
    if (!l) throw new ApiError(404, 'bench_loop_not_found', `${b.name} has no loop ${id}.`);
    return l;
  }

  protected entriesOf = (b: MBench) => this.state.entries.filter((e) => e.benchId === b.id);

  toBench(b: MBench): Bench {
    const entries = rankEntries(this.entriesOf(b).map((e) => this.toEntry(e)));
    const fp = fingerprintOf(b);
    const top = entries.find((e) => e.status === 'done' && e.score && e.fingerprint === fp);
    const class_boxes = b.classes.map(() => 0);
    for (const im of b.images) for (const x of im.boxes) class_boxes[x.class] = (class_boxes[x.class] ?? 0) + 1;
    return {
      id: b.id, name: b.name, description: b.description, classes: [...b.classes], created: iso(b.createdAt),
      source: { ...b.source }, source_name: b.sourceName, images: b.images.length,
      boxes: class_boxes.reduce((a, n) => a + n, 0), class_boxes, plan: clonePlan(b.plan), seed: b.seed,
      fingerprint: fp, entries: entries.length,
      best: top?.score ? { entry_id: top.id, name: top.name, score: top.score.total, partial: top.score.partial } : null,
      active: entries.some(isEntryActive) || this.state.loops.some((l) => l.benchId === b.id && !l.end),
    };
  }

  protected status(e: MEntry, now: number): BenchEntry['status'] {
    return e.end ? e.end.status : e.startedAt === null || now < e.startedAt ? 'queued' : e.stopAt !== null ? 'stopping' : 'running';
  }

  protected passes(e: MEntry, b: MBench): { condition: string | null; severity: number | null }[] {
    const out: { condition: string | null; severity: number | null }[] = [{ condition: null, severity: null }];
    if (!e.conditions) return out;
    for (const c of b.plan.conditions) if (!e.conditionsRun || e.conditionsRun.includes(c.condition)) for (const severity of c.severities) out.push({ condition: c.condition, severity });
    return out;
  }

  toEntry(e: MEntry, now = Date.now()): BenchEntry {
    const b = this.bench(e.benchId);
    const passes = this.passes(e, b);
    const total = e.open ? e.images * (1 + b.plan.conditions.reduce((n, c) => n + c.severities.length, 0)) : e.images * passes.length;
    const status = this.status(e, now);
    let done = 0;
    if (e.open) done = e.open.records.length;
    else if (e.end?.status === 'done') done = total;
    else if (e.startedAt !== null && now > e.startedAt) done = Math.min(total, Math.floor(((Math.min(now, e.end?.at ?? now, e.stopAt ?? now) - e.startedAt) / e.duration) * total));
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
      score: r ? r.score : null, map50_95: r ? r.accuracy.map50_95 : null,
      ci95: r ? [r.accuracy.ci95[0], r.accuracy.ci95[1]] : null,
      conditions_run: r ? (r.robustness?.conditions.length ?? 0) : 0,
      speed: r && e.speed ? { ...e.speed } : null,
      usage: u
        ? f === 1
          ? { ...u }
          : {
              calls: e.end?.status === 'failed' ? 1 : Math.round(u.calls * f),
              input_tokens: Math.round(u.input_tokens * f), cached_input_tokens: Math.round(u.cached_input_tokens * f),
              output_tokens: Math.round(u.output_tokens * f), cost_usd: u.cost_usd === null ? null : Math.round(u.cost_usd * f * 1e6) / 1e6,
            }
        : null,
      error: e.end?.error ?? null, ...(e.end?.hint ? { hint: e.end.hint } : {}),
    };
  }

  toLoop(l: MLoop): BenchLoop {
    const [first, last] = [l.generations[0], l.generations.at(-1)];
    const verdict =
      l.end?.status === 'done' && first?.ci95 && last?.map50_95 != null && l.generations.length >= 2
        ? last.map50_95 > first.ci95[1] ? 'improved' : last.map50_95 < first.ci95[0] ? 'regressed' : 'held'
        : null;
    return {
      id: l.id, bench_id: l.benchId, name: l.name,
      status: l.end ? l.end.status : l.stopAt !== null ? 'stopping' : 'running',
      phase: l.end ? null : (l.step?.phase ?? 'benchmarking'),
      created: iso(l.createdAt), finished: l.end ? iso(l.end.at) : null,
      config: structuredClone(l.config),
      generations: l.generations.map((g) => ({ ...g, labels: g.labels ? { ...g.labels } : null, ci95: g.ci95 ? [g.ci95[0], g.ci95[1]] : null })),
      verdict, error: l.end?.error ?? null, ...(l.end?.hint ? { hint: l.end.hint } : {}),
    };
  }

  catalog(): BenchCatalog { return catalog(); }
  list(now: number): Bench[] { this.advance(now); return this.state.benches.map((b) => this.toBench(b)); }
  get(id: string, now: number): Bench { const b = this.bench(id); this.advance(now); return this.toBench(b); }

  advance(now: number) {
    for (const e of this.state.entries) {
      if (!e.open || now - e.open.lastPart < 30 * MIN) continue;
      e.open = null;
      e.end = { status: 'failed', at: now, error: 'no predictions arrived for 30 minutes', hint: 'start it again (POST /api/bench/benchmarks/{id}/entries with contestant.open: true) and send its parts without long pauses' };
      this.#tell(e, now);
    }
    for (let guard = 0; guard < 200 && this.#step(now); guard++) {}
    for (const e of this.state.entries) if (!e.end && e.startedAt !== null && now >= e.startedAt && now - e.lastEmit >= 500) this.#tell(e, now);
  }

  #step(now: number): boolean {
    let first: { e: MEntry; at: number; kind: MEnd['status'] } | null = null;
    for (const e of this.state.entries) {
      if (e.end || e.startedAt === null) continue;
      const candidates: { at: number; kind: MEnd['status'] }[] = [{ at: e.startedAt + e.duration, kind: 'done' }];
      if (e.failAfter) candidates.push({ at: e.startedAt + e.failAfter.ms, kind: 'failed' });
      if (e.stopAt !== null) candidates.push({ at: e.stopAt, kind: 'stopped' });
      const c = candidates.sort((a, b) => a.at - b.at)[0]!;
      if (c.at <= now && (!first || c.at < first.at)) first = { e, ...c };
    }
    const busy = this.state.entries.some((e) => e.slot && !e.end && e.startedAt !== null);
    const waiting = this.state.entries.filter((e) => e.slot && !e.end && e.startedAt === null).sort((a, b) => a.createdAt - b.createdAt)[0];
    if (!busy && waiting && waiting.createdAt + 400 <= now) {
      waiting.startedAt = Math.max(waiting.createdAt + 400, ...this.state.entries.filter((e) => e.slot && e.end).map((e) => e.end!.at));
      this.#tell(waiting, now);
      return true;
    }
    const loopAt = this.state.loops.filter((l) => !l.end).map((l) => ({ l, at: this.#loopDue(l) })).filter((x) => x.at !== null && x.at <= now).sort((a, b) => a.at! - b.at!)[0];
    if (loopAt && (!first || loopAt.at! <= first.at)) {
      this.advanceLoop(loopAt.l, this.bench(loopAt.l.benchId), now);
      return true;
    }
    if (!first) return false;
    const { e, at, kind } = first;
    if (kind === 'done') this.finish(e, at);
    else e.end = kind === 'failed' ? { status: 'failed', at, error: e.failAfter!.error, hint: e.failAfter!.hint } : { status: 'stopped', at, error: null, hint: null };
    this.#tell(e, now);
    const b = this.state.benches.find((x) => x.id === e.benchId);
    if (b) this.emitBench(b);
    return true;
  }

  #tell(e: MEntry, now: number) {
    e.lastEmit = now;
    const out = this.toEntry(e, now);
    this.emit(e.benchId, (h) => h.entry?.(out));
  }

  protected emitBench(b: MBench): Bench {
    const out = this.toBench(b);
    this.emit(b.id, (h) => h.bench?.(out));
    return out;
  }

  protected finish(e: MEntry, at: number) {
    const b = this.bench(e.benchId);
    e.result = generateResult({
      benchId: b.id, entryId: e.id, classes: b.classes.length, plan: b.plan, benchImages: b.images.length,
      images: b.images.slice(0, e.images), conditions: e.conditions, conditionsRun: e.conditionsRun,
      scored: e.scored, missing: new Set(e.missing), skill: e.skill,
    });
    e.end = { status: 'done', at, error: null, hint: null };
  }

  #loopDue(l: MLoop): number | null {
    if (l.stopAt !== null) return l.stopAt;
    const s = l.step;
    if (!s) return l.createdAt;
    if (s.phase === 'labeling') return s.at + 4 * SEC;
    if (s.phase === 'training') return s.at + 12 * SEC;
    return this.state.entries.find((x) => x.id === s.entryId)?.end?.at ?? null;
  }

  protected advanceLoop(l: MLoop, b: MBench, now: number) {
    if (l.end) return;
    const end = (status: MEnd['status'], at: number, error: string | null = null, hint: string | null = null) => { l.end = { status, at, error, hint }; l.step = null; };
    const tell = () => { const out = this.toLoop(l); this.emit(b.id, (h) => h.loop?.(out)); };
    if (l.stopAt !== null && l.stopAt <= now) { end('stopped', l.stopAt); return tell(); }
    const s = l.step;
    if (!s) {
      const fp = fingerprintOf(b);
      const had = this.state.entries.find((e) => e.benchId === b.id && e.contestant.kind === 'model' && e.contestant.model_id === l.teacher.id && e.end?.status === 'done' && e.fingerprint === fp && !e.result?.score.partial);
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
      const e = this.state.entries.find((x) => x.id === s.entryId);
      if (e?.end?.status !== 'done') {
        end('failed', at, `The benchmark entry of ${l.generations[s.gen]?.model_name ?? 'the model'} did not finish (${e?.end?.status ?? 'gone'}).`, 'Start the loop again.');
        return tell();
      }
      this.#fillGen(l, s.gen, e);
      this.#afterBenchmark(l, at);
    } else if (s.phase === 'labeling') {
      const teacher = l.generations[s.gen - 1]!;
      const te = this.state.entries.find((x) => x.id === teacher.entry_id);
      const threshold = l.config.min_confidence ?? te?.result?.self_labeling.threshold ?? null;
      if (threshold === null) {
        const why = noThresholdError(teacher.model_name ?? l.teacher.name);
        end('failed', at, why.error, why.hint);
        return tell();
      }
      const imgs = l.pool.images - l.pool.excluded;
      const kept = poolLabels(imgs, te?.result ? labelsPerImage(te.result, te.images, threshold) : 0, `${l.id}:${s.gen}`);
      if (kept.labeled < MIN_LABELED_IMAGES) {
        const why = starvedError(teacher.model_name ?? l.teacher.name, kept.boxes, kept.labeled, imgs, threshold);
        end('failed', at, why.error, why.hint);
        return tell();
      }
      l.generations[s.gen]!.labels = { threshold, images: imgs, labeled_images: kept.labeled, boxes: kept.boxes, excluded: l.pool.excluded, dataset_id: `ds_${hex(hash(`${l.id}:${s.gen}:ds`))}` };
      l.generations[s.gen]!.run_id = `run_${hex(hash(`${l.id}:${s.gen}:run`))}`;
      l.step = { gen: s.gen, phase: 'training', at, entryId: null };
    } else {
      const g = l.generations[s.gen]!;
      g.model_id = `m_${hex(hash(`${l.id}:${s.gen}:model`))}`;
      g.model_name = studentName(l.name, s.gen);
      const prev = l.generations[s.gen - 1]!;
      const skill: Skill = { ...(this.state.entries.find((x) => x.id === prev.entry_id)?.skill ?? l.teacher.skill), map: (prev.map50_95 ?? l.teacher.skill.map) + (l.gains[s.gen - 1] ?? 0.01) };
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
    const te = this.state.entries.find((x) => x.id === l.generations[s.gen]?.entry_id);
    if (l.config.min_confidence == null && te?.result && te.result.self_labeling.threshold === null) {
      const why = noThresholdError(l.generations[s.gen]?.model_name ?? l.teacher.name);
      l.end = { status: 'failed', at, error: why.error, hint: why.hint };
      l.step = null;
    }
  }

  #fillGen(l: MLoop, gen: number, e: MEntry) {
    if (e.end?.status === 'done' && e.result)
      Object.assign(l.generations[gen]!, { score: e.result.score.total, map50_95: e.result.accuracy.map50_95, ci95: [...e.result.accuracy.ci95] as [number, number] });
  }

  #loopEntry(l: MLoop, b: MBench, name: string, modelId: string, arch: string, skill: Skill, at: number): MEntry {
    const [msPass, msImg, params] = ARCH_BENCH[arch] ?? [5, 5, 9_000_000];
    const e = makeEntry(b, {
      id: this.id('be', `${l.id}:${name}`), name, createdAt: at, skill,
      contestant: { kind: 'model', model_id: modelId, arch: arch as 'folo-n', params, imgsz: l.teacher.imgsz },
      speed: { device: 'gpu:0', ms_per_image: msImg },
    });
    e.duration = e.images * this.passes(e, b).length * msPass * 0.4;
    this.addEntry(e);
    const out = this.toEntry(e, at);
    this.emit(b.id, (h) => h.entry?.(out));
    return e;
  }

  subscribe(id: string, h: BenchEventHandlers) { return this.#hub.subscribe(id, h); }
  tick(id: string, now: number) { if (this.state.benches.some((x) => x.id === id)) this.advance(now); }
  protected emit(id: string, f: (h: BenchEventHandlers) => void) { this.#hub.emit(id, f); }
}
