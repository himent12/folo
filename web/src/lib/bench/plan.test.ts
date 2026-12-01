import { describe, expect, it } from 'vitest';
import type { BenchPlan } from '../api/types';
import { catalog } from '../api/mock/benchCatalog';
import { clonePlan, defaultPlan, diffPlans, planError, planPasses, samePlan, setWeight, toggleCondition, toggleSeverity, weightError } from './plan';

const cat = catalog();
const plan = (conditions: BenchPlan['conditions']): BenchPlan => ({ conditions, rationale: null, designed_by: null });

describe('plan validation, editing, comparison, and diff', () => {
  it('validates default/empty plans and rejects invalid conditions, severities, and weights', () => {
    expect([planError(cat.default_plan, cat.conditions), planError(plan([]), cat.conditions)]).toEqual([null, null]);
    const bad: Array<[BenchPlan['conditions'], RegExp]> = [
      [[{ condition: 'rain', severities: [1], weight: 1 }], /unknown condition "rain"/i],
      [[{ condition: 'haze', severities: [1], weight: 1 }, { condition: 'haze', severities: [2], weight: 1 }], /Haze is in the plan twice/],
      [[{ condition: 'haze', severities: [], weight: 1 }], /at least one severity/],
      [[{ condition: 'haze', severities: [3, 1], weight: 1 }], /ascending/],
      [[{ condition: 'haze', severities: [6], weight: 1 }], /1 to 5/],
      [[{ condition: 'haze', severities: [1], weight: 0 }], /weight/],
      [[{ condition: 'haze', severities: [1], weight: 10.5 }], /at most 10/],
    ];
    for (const [conds, re] of bad) expect(planError(plan(conds), cat.conditions)).toMatch(re);
    expect([Boolean(weightError(0)), weightError(10)]).toEqual([true, null]);
  });

  it('edits conditions/severities, counts passes, compares with f32/trim parity, and diffs plans', () => {
    const tuned = setWeight(toggleSeverity(defaultPlan(cat), 'haze', 2), 'haze', 3);
    const off = toggleCondition(tuned, 'haze', false, cat);
    expect(off.conditions.some((c) => c.condition === 'haze')).toBe(false);
    const back = toggleCondition(off, 'haze', true, cat, tuned);
    expect(back.conditions.find((c) => c.condition === 'haze')).toMatchObject({ severities: [1, 2, 3, 5], weight: 3 });
    expect(back.conditions.map((c) => c.condition)).toEqual(cat.conditions.map((c) => c.id));
    expect(toggleCondition(plan([]), 'jpeg', true, cat).conditions).toEqual([{ condition: 'jpeg', severities: [1, 3, 5], weight: 1, why: null }]);

    const one = plan([{ condition: 'haze', severities: [3], weight: 1 }]);
    expect(toggleSeverity(one, 'haze', 3)).toEqual(one);
    expect(toggleSeverity(one, 'haze', 1).conditions[0]!.severities).toEqual([1, 3]);

    expect(planPasses(cat.default_plan)).toBe(36);
    expect([
      samePlan(cat.default_plan, clonePlan(cat.default_plan)),
      samePlan(cat.default_plan, setWeight(cat.default_plan, 'haze', 2)),
      samePlan(cat.default_plan, { ...cat.default_plan, rationale: 'why' }),
      samePlan(setWeight(cat.default_plan, 'haze', 2.00000001), setWeight(cat.default_plan, 'haze', 2)),
      samePlan(setWeight(cat.default_plan, 'haze', 2.001), setWeight(cat.default_plan, 'haze', 2)),
      samePlan({ ...cat.default_plan, rationale: '  ' }, { ...cat.default_plan, rationale: null }),
    ]).toEqual([true, false, false, true, false, true]);

    const from = plan([
      { condition: 'low_light', severities: [1, 3, 5], weight: 1 },
      { condition: 'haze', severities: [1, 3, 5], weight: 1 },
      { condition: 'jpeg', severities: [1, 3, 5], weight: 1 },
    ]);
    const to = plan([
      { condition: 'low_light', severities: [1, 3, 5], weight: 1 },
      { condition: 'haze', severities: [2, 3, 4, 5], weight: 3, why: 'murky' },
      { condition: 'color_cast', severities: [1, 2, 3, 4, 5], weight: 3, why: 'green' },
    ]);
    const d = diffPlans(from, to, cat.conditions);
    expect([d.added.map((c) => c.condition), d.removed.map((c) => c.condition), d.changed.map((c) => [c.condition, c.parts]), d.kept.map((c) => c.condition)]).toEqual([
      ['color_cast'],
      ['jpeg'],
      [['haze', ['severities', 'weight']]],
      ['low_light'],
    ]);
  });
});
