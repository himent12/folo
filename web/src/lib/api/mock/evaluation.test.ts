import { describe, expect, it } from 'vitest';
import { area, synthEvaluation } from './evaluation';

const classes = ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'];
const metrics = { map50: 0.78, map50_95: 0.6, precision: 0.82, recall: 0.74 };

describe('synthEvaluation', () => {
  const ev = synthEvaluation({ seed: 'm_test', classes, metrics });

  it('is deterministic, monotone, centred on metrics, honours inputs, and builds a lookalike confusion matrix', () => {
    expect(synthEvaluation({ seed: 'm_test', classes, metrics })).toEqual(ev);
    expect(synthEvaluation({ seed: 'm_other', classes, metrics })).not.toEqual(ev);
    ev.curves.forEach((curve, c) => {
      for (let i = 1; i < curve.length; i++) {
        expect(curve[i]!.x).toBeGreaterThanOrEqual(curve[i - 1]!.x);
        expect(curve[i]!.y).toBeLessThanOrEqual(curve[i - 1]!.y);
      }
      expect(area(curve)).toBeCloseTo(ev.perClass[c]!.ap50, 1);
    });
    expect(Math.abs(ev.perClass.reduce((a, c) => a + c.ap50, 0) / classes.length - metrics.map50)).toBeLessThan(0.001);
    expect(Math.abs(ev.perClass.reduce((a, c) => a + c.ap50_95, 0) / classes.length - metrics.map50_95)).toBeLessThan(0.001);
    expect(Math.abs(ev.mean.reduce((a, p) => a + p.y, 0) / ev.mean.length - metrics.map50)).toBeLessThan(0.001);

    const perClass = classes.map((_, c) => ({ class: c, map50: 0.5, map50_95: 0.3, precision: 0.7, recall: 0.6 }));
    const instances = classes.map((_, c) => 100 + c);
    const custom = synthEvaluation({ seed: 'm', classes, metrics, perClass, instances });
    expect([custom.perClass.map((c) => c.ap50), custom.perClass.map((c) => c.instances)]).toEqual([classes.map(() => 0.5), instances]);

    expect(ev.confusion).toHaveLength(classes.length + 1);
    for (let t = 0; t < classes.length; t++) {
      const row = ev.confusion[t]!;
      expect([row.reduce((a, b) => a + b, 0), row[t]]).toEqual([ev.perClass[t]!.instances, Math.max(...row)]);
    }
    expect(ev.confusion[0]![3]!).toBeGreaterThan(ev.confusion[0]![1]!);
    expect(ev.confusion[classes.length]![classes.length]).toBe(0);
  });
});
