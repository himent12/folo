// Benchmark plan validation, step-by-step editing, server-parity comparison, and plan diffing.
import type { BenchCatalog, BenchCondition, BenchPlan, BenchPlanCondition } from '../api/types';
import { MAX_SEVERITY, WEIGHT_MAX } from './rules';

const condName = (id: string, catalog?: readonly Pick<BenchCondition, 'id' | 'name'>[]) => catalog?.find((x) => x.id === id)?.name ?? id;
const kept = (s: string | null | undefined) => s?.trim() || null;

/** True when a typed weight string holds no finite number. */
export const unreadableWeight = (v: string | undefined) => v !== undefined && (!v.trim() || !Number.isFinite(Number(v)));

/** Validation error for a weight value, or null. */
export const weightError = (w: number): string | null => (!Number.isFinite(w) || w <= 0 || w > WEIGHT_MAX ? `More than 0, at most ${WEIGHT_MAX}` : null);

/** Validation error for a plan being edited (unreadable typed weight first, else `planError`). */
export function editedPlanError(plan: BenchPlan, typed: Readonly<Record<string, string>>, catalog?: readonly Pick<BenchCondition, 'id' | 'name'>[]): string | null {
  const empty = plan.conditions.find((c) => unreadableWeight(typed[c.condition]));
  return empty ? `${condName(empty.condition, catalog)}: the weight is empty. ${weightError(Number.NaN)}.` : planError(plan, catalog);
}

/** Validation error for a plan, or null (catalog membership, unique conditions, ascending 1–5 severities, valid weight). */
export function planError(plan: BenchPlan, catalog?: readonly Pick<BenchCondition, 'id' | 'name'>[]): string | null {
  const seen = new Set<string>();
  for (const c of plan.conditions) {
    const name = condName(c.condition, catalog);
    if (catalog && !catalog.some((x) => x.id === c.condition)) return `Unknown condition "${c.condition}".`;
    if (seen.has(c.condition)) return `${name} is in the plan twice.`;
    seen.add(c.condition);
    if (!c.severities.length) return `${name} needs at least one severity.`;
    if (c.severities.length > MAX_SEVERITY) return `${name} has more than ${MAX_SEVERITY} severities.`;
    for (let i = 0; i < c.severities.length; i++) {
      const s = c.severities[i]!;
      if (!Number.isInteger(s) || s < 1 || s > MAX_SEVERITY) return `${name}: severities run from 1 to ${MAX_SEVERITY}.`;
      if (i > 0 && s <= c.severities[i - 1]!) return `${name}: severities must be distinct and ascending.`;
    }
    if (weightError(c.weight)) return `${name}: the weight is more than 0 and at most ${WEIGHT_MAX}.`;
  }
  return null;
}

/** Total condition×severity image passes added to unchanged images. */
export const planPasses = (plan: BenchPlan) => plan.conditions.reduce((a, c) => a + c.severities.length, 0);

/** Looks up condition `id` in `plan`. */
export const planCondition = (plan: BenchPlan, id: string) => plan.conditions.find((c) => c.condition === id);

/** True when two plans match under server normalization (f32 weights, trimmed reasons). */
export function samePlan(a: BenchPlan, b: BenchPlan): boolean {
  if (kept(a.rationale) !== kept(b.rationale)) return false;
  if ((a.designed_by?.agent ?? null) !== (b.designed_by?.agent ?? null) || (a.designed_by?.model ?? null) !== (b.designed_by?.model ?? null)) return false;
  return (
    a.conditions.length === b.conditions.length &&
    a.conditions.every((c, i) => {
      const d = b.conditions[i];
      return !!d && d.condition === c.condition && Math.fround(d.weight) === Math.fround(c.weight) && kept(d.why) === kept(c.why) && d.severities.join() === c.severities.join();
    })
  );
}

function ordered(conditions: BenchPlanCondition[], catalog: readonly Pick<BenchCondition, 'id'>[]): BenchPlanCondition[] {
  const at = (id: string) => { const i = catalog.findIndex((c) => c.id === id); return i < 0 ? catalog.length : i; };
  return [...conditions].sort((a, b) => at(a.condition) - at(b.condition));
}

/** Turns condition `id` on (restoring from `fallback` or catalog default) or off, preserving catalog order. */
export function toggleCondition(plan: BenchPlan, id: string, on: boolean, catalog: BenchCatalog, fallback?: BenchPlan): BenchPlan {
  if (on === !!planCondition(plan, id)) return plan;
  if (!on) return { ...plan, conditions: plan.conditions.filter((c) => c.condition !== id) };
  const back = fallback && planCondition(fallback, id);
  const def = planCondition(catalog.default_plan, id);
  const added: BenchPlanCondition = back ? { ...back, severities: [...back.severities] } : { condition: id, severities: [...(def?.severities ?? [1, 3, 5])], weight: 1, why: null };
  return { ...plan, conditions: ordered([...plan.conditions, added], catalog.conditions) };
}

/** Toggles severity `s` for condition `id` (never removes the last remaining severity). */
export const toggleSeverity = (plan: BenchPlan, id: string, s: number): BenchPlan => ({
  ...plan,
  conditions: plan.conditions.map((c) => {
    if (c.condition !== id) return c;
    const has = c.severities.includes(s);
    if (has && c.severities.length === 1) return c;
    return { ...c, severities: has ? c.severities.filter((x) => x !== s) : [...c.severities, s].sort((a, b) => a - b) };
  }),
});

/** Sets condition `id`'s weight on `plan`. */
export const setWeight = (plan: BenchPlan, id: string, weight: number): BenchPlan => ({
  ...plan,
  conditions: plan.conditions.map((c) => (c.condition === id ? { ...c, weight } : c)),
});

/** Per-condition difference between two plans. */
export interface PlanChange {
  condition: string;
  from: BenchPlanCondition | null;
  to: BenchPlanCondition | null;
  parts: ('severities' | 'weight')[];
}

/** Computes added, removed, changed, and kept conditions between two plans in catalog order. */
export function diffPlans(from: BenchPlan, to: BenchPlan, catalog: readonly Pick<BenchCondition, 'id'>[]) {
  const out = { added: [] as PlanChange[], removed: [] as PlanChange[], changed: [] as PlanChange[], kept: [] as PlanChange[] };
  const ids = [...new Set([...catalog.map((c) => c.id), ...from.conditions.map((c) => c.condition), ...to.conditions.map((c) => c.condition)])];
  for (const id of ids) {
    const a = planCondition(from, id) ?? null, b = planCondition(to, id) ?? null;
    if (!a && !b) continue;
    if (!a) out.added.push({ condition: id, from: null, to: b, parts: [] });
    else if (!b) out.removed.push({ condition: id, from: a, to: null, parts: [] });
    else {
      const parts: PlanChange['parts'] = [...(a.severities.join() !== b.severities.join() ? ['severities' as const] : []), ...(a.weight !== b.weight ? ['weight' as const] : [])];
      (parts.length ? out.changed : out.kept).push({ condition: id, from: a, to: b, parts });
    }
  }
  return out;
}

/** Clones the catalog's default plan with no rationale or designer. */
export const defaultPlan = (catalog: BenchCatalog): BenchPlan => ({
  conditions: catalog.default_plan.conditions.map((c) => ({ ...c, severities: [...c.severities] })),
  rationale: null,
  designed_by: null,
});

/** Deep-clones a plan with severities sorted ascending for API requests. */
export const clonePlan = (plan: BenchPlan): BenchPlan => ({
  conditions: plan.conditions.map((c) => ({ condition: c.condition, severities: [...c.severities].sort((a, b) => a - b), weight: c.weight, why: c.why ?? null })),
  rationale: plan.rationale ?? null,
  designed_by: plan.designed_by ? { ...plan.designed_by } : null,
});
