// Per-class confidence threshold helpers for Playground: normalization, class-name remapping, and JSON import/export.
export type PerClassConfMap = Record<number, number>;
export interface ThresholdCalibrationExport { schema: 'folo.thresholds.v1'; global: { best_conf: number }; per_class: { class: number; name?: string; best_conf: number }[] }
export type ParseThresholdsResult =
  | { ok: true; globalConf: number | null; perClassConf: PerClassConfMap; confInclusive: boolean; appliedCount: number; warnings: string[] }
  | { ok: false; error: string };

const CANONICAL_INT = /^(?:0|[1-9]\d*)$/;
const isPlainObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const fail = (error: string): ParseThresholdsResult => ({ ok: false, error });

export function parseClassId(raw: string): number | null {
  if (!CANONICAL_INT.test(raw)) return null;
  const id = Number(raw);
  return Number.isSafeInteger(id) && id <= 0xffff_ffff ? id : null;
}

export const isFiniteUnit = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
export const sortedClassIds = (map: Readonly<Record<number, number>>): number[] => Object.keys(map).map(Number).sort((a, b) => a - b);
export const roundConf = (v: number): number => Math.round(Math.max(0, Math.min(1, v)) * 10_000) / 10_000;

export function formatConfThreshold(v: number): string {
  const r = roundConf(Number.isFinite(v) ? v : 0), two = Math.round(r * 100) / 100;
  return Math.abs(r - two) <= 1e-6 ? two.toFixed(2) : String(r);
}

export function normalizePerClassConf(map: Readonly<Record<number, number>> | null | undefined): PerClassConfMap {
  const out: PerClassConfMap = {};
  if (!map) return out;
  for (const [k, v] of Object.entries(map)) { const id = parseClassId(k); if (id !== null && isFiniteUnit(v)) out[id] = roundConf(v); }
  return out;
}

export const perClassConfCount = (map: Readonly<Record<number, number>> | null | undefined): number => (map ? Object.keys(map).length : 0);
export const hasPerClassConf = (map: Readonly<Record<number, number>> | null | undefined): boolean => perClassConfCount(map) > 0;

export const perClassConfKey = (map: Readonly<Record<number, number>> | null | undefined): string =>
  !map ? '' : Object.entries(map).map(([k, v]) => [Number(k), v] as const).filter(([k, v]) => Number.isInteger(k) && k >= 0 && Number.isFinite(v)).sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');

export function mapPerClassConfToClasses(map: Readonly<Record<number, number>> | null | undefined, fromClasses: readonly string[], toClasses: readonly string[]): PerClassConfMap {
  if (!map) return {};
  if (fromClasses.length === toClasses.length && fromClasses.every((name, idx) => name === toClasses[idx])) return normalizePerClassConf(map);
  const toByName = new Map<string, number>();
  toClasses.forEach((name, idx) => { if (!toByName.has(name)) toByName.set(name, idx); });
  const out: PerClassConfMap = {};
  for (const [k, v] of Object.entries(map)) {
    const fromIdx = parseClassId(k);
    if (fromIdx === null || !isFiniteUnit(v)) continue;
    const targetIdx = fromClasses[fromIdx] !== undefined ? toByName.get(fromClasses[fromIdx]!) : undefined;
    if (targetIdx !== undefined) out[targetIdx] = roundConf(v);
  }
  return out;
}

export function perClassConfForExport(map: Readonly<Record<number, number>> | null | undefined): Record<string, number> | undefined {
  const norm = normalizePerClassConf(map), keys = sortedClassIds(norm);
  if (!keys.length) return undefined;
  return Object.fromEntries(keys.map((id) => [String(id), norm[id]!]));
}

export function exportThresholdsJson(globalConf: number, perClassConf: Readonly<Record<number, number>>, classes: readonly string[]): ThresholdCalibrationExport {
  const norm = normalizePerClassConf(perClassConf);
  return {
    schema: 'folo.thresholds.v1',
    global: { best_conf: roundConf(globalConf) },
    per_class: sortedClassIds(norm).map((id) => ({ class: id, ...(classes[id] !== undefined ? { name: classes[id] } : {}), best_conf: norm[id]! })),
  };
}

function resolveClassKey(rawKey: string, classes: readonly string[]): { id: number } | { unknown: string } | { ambiguous: string } {
  const parsed = parseClassId(rawKey);
  if (parsed !== null) return { id: parsed };
  const exact = classes.indexOf(rawKey);
  if (exact >= 0) return { id: exact };
  const needle = rawKey.trim().toLowerCase();
  if (needle) {
    const matches: number[] = [];
    classes.forEach((name, idx) => { if (name.trim().toLowerCase() === needle) matches.push(idx); });
    if (matches.length === 1) return { id: matches[0]! };
    if (matches.length > 1) return { ambiguous: rawKey };
  }
  return { unknown: rawKey };
}

export function parseThresholdsJson(raw: string, classes: readonly string[]): ParseThresholdsResult {
  const trimmed = raw.trim();
  if (!trimmed) return fail('Paste or upload a JSON threshold file.');
  let parsed: unknown;
  try { parsed = JSON.parse(trimmed); } catch (err) { return fail(`Invalid JSON: ${err instanceof Error ? err.message : 'parse error'}`); }
  if (!isPlainObject(parsed)) return fail('Expected a JSON object (ThresholdCalibration or { "class": conf } map).');

  const root = isPlainObject(parsed.thresholds) && ('per_class' in parsed.thresholds || 'global' in parsed.thresholds) ? parsed.thresholds : parsed;
  const warnings: string[] = [];

  if (
    typeof root.best_f1_conf === 'number' && !('global' in root) && Array.isArray(root.per_class) &&
    root.per_class.every((e) => e && typeof e === 'object' && !('best_conf' in (e as Record<string, unknown>)) && !('conf' in (e as Record<string, unknown>)))
  ) {
    if (!isFiniteUnit(root.best_f1_conf)) return fail(`best_f1_conf must be a finite number in [0, 1], got ${String(root.best_f1_conf)}.`);
    if (root.precision === 0 && root.recall === 0) return fail('Validation found no useful confidence threshold. Your current settings are unchanged.');
    warnings.push('No per-class best_conf entries found; applied global best_f1_conf only.');
    return { ok: true, globalConf: roundConf(root.best_f1_conf), perClassConf: {}, confInclusive: true, appliedCount: 0, warnings };
  }

  if ('per_class' in root || isPlainObject(root.global)) {
    let globalConf: number | null = null;
    if (root.global != null) {
      if (typeof root.global === 'number') {
        if (!isFiniteUnit(root.global)) return fail(`global threshold must be a finite number in [0, 1], got ${root.global}.`);
        globalConf = roundConf(root.global);
      } else if (isPlainObject(root.global)) {
        const gv = 'best_conf' in root.global ? root.global.best_conf : root.global.conf;
        if (gv != null) {
          if (!isFiniteUnit(gv)) return fail(`global.best_conf must be a finite number in [0, 1], got ${String(gv)}.`);
          globalConf = roundConf(gv);
        }
      } else return fail('global must be an object with best_conf or a number in [0, 1].');
    }
    // Desktop v1 manual exports fill the measurement fields with zeros for CLI compatibility.
    const manual = root.schema === 'folo.thresholds.v1' && isPlainObject(root.global) && root.global.best_f1 === 0 &&
      Array.isArray(root.per_class) && root.per_class.every((c) => isPlainObject(c) && c.truths === 0 && c.preds === 0);
    if (!manual && isPlainObject(root.global) && root.global.best_f1 === 0) {
      return fail('Validation found no useful confidence threshold. Your current settings are unchanged.');
    }
    const perClassConf: PerClassConfMap = {}, seen = new Set<number>();
    let tied = 0;
    if (root.per_class != null) {
      if (!Array.isArray(root.per_class)) return fail('per_class must be an array of { class, best_conf } objects.');
      for (let i = 0; i < root.per_class.length; i++) {
        const entry = root.per_class[i];
        if (!isPlainObject(entry)) return fail(`per_class[${i}] must be an object.`);
        let classId: number;
        if (typeof entry.class === 'number') {
          if (!Number.isInteger(entry.class) || entry.class < 0 || entry.class > 0xffff_ffff) return fail(`per_class[${i}].class must be a non-negative integer.`);
          classId = entry.class;
        } else if (typeof entry.class === 'string') {
          const r = resolveClassKey(entry.class, classes);
          if ('unknown' in r) { warnings.push(`Skipped unknown class "${r.unknown}" in per_class[${i}].`); continue; }
          if ('ambiguous' in r) return fail(`Class name "${r.ambiguous}" is ambiguous.`);
          classId = r.id;
        } else return fail(`per_class[${i}].class is required.`);
        const rawVal = 'best_conf' in entry ? entry.best_conf : entry.conf;
        if (!isFiniteUnit(rawVal)) return fail(`per_class[${i}].best_conf must be a finite number in [0, 1].`);
        if (seen.has(classId)) return fail(`Duplicate per_class entry for class ${classId}.`);
        seen.add(classId);
        if (!manual && entry.best_f1 === 0) { tied++; continue; }
        perClassConf[classId] = roundConf(rawVal);
      }
    }
    if (tied) warnings.push(`${tied} ${tied === 1 ? 'class uses' : 'classes use'} the global threshold because validation found no correct detections.`);
    return { ok: true, globalConf, perClassConf, confInclusive: true, appliedCount: Object.keys(perClassConf).length, warnings };
  }

  const perClassConf: PerClassConfMap = {}, seen = new Set<number>(), unknown: string[] = [];
  for (const [k, v] of Object.entries(root)) {
    if (!isFiniteUnit(v)) return fail(`Threshold for "${k}" must be a finite number in [0, 1].`);
    if (!classes.includes(k) && /^[+-]?\d+(?:\.\d+)?$/.test(k.trim()) && !CANONICAL_INT.test(k)) return fail(`Invalid class ID "${k}": must be a non-negative integer or class name.`);
    const r = resolveClassKey(k, classes);
    if ('unknown' in r) { unknown.push(r.unknown); continue; }
    if ('ambiguous' in r) return fail(`Class name "${r.ambiguous}" matches multiple classes; use numeric class IDs.`);
    if (seen.has(r.id)) return fail(`Duplicate threshold entry resolving to class ${r.id} ("${k}").`);
    seen.add(r.id);
    perClassConf[r.id] = roundConf(v);
  }
  if (unknown.length && !Object.keys(perClassConf).length) return fail(`No matching classes found in this model (unknown: ${unknown.slice(0, 4).join(', ')}).`);
  if (unknown.length) warnings.push(`Skipped unknown ${unknown.length === 1 ? 'class' : 'classes'}: ${unknown.slice(0, 4).join(', ')}${unknown.length > 4 ? '…' : ''}.`);
  return { ok: true, globalConf: null, perClassConf, confInclusive: true, appliedCount: Object.keys(perClassConf).length, warnings };
}
