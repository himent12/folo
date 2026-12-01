import { describe, expect, it } from 'vitest';
import type { BenchLabelPoint } from '../api/types';
import { axisScores, axisShares, conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from './score';

describe('score definitions', () => {
  it('computes retention, robustness, ECE, localization, self-labeling, and weighted total/shares', () => {
    expect([retention(0.3, 0.6), retention(0.7, 0.6), retention(0.2, 0)]).toEqual([0.5, 1, 0]);
    expect(conditionRetention([{ retention: 1 }, { retention: 0.5 }, { retention: 0.3 }])).toBeCloseTo(0.6, 9);
    expect(robustnessAxis([{ weight: 3, retention: 0.5 }, { weight: 1, retention: 0.9 }])).toBeCloseTo(0.6, 9);
    expect(robustnessAxis([])).toBeNull();

    expect(
      expectedCalibrationError([
        { lo: 0, hi: 0.1, count: 0, confidence: null, precision: null },
        { lo: 0.5, hi: 0.6, count: 30, confidence: 0.55, precision: 0.45 },
        { lo: 0.9, hi: 1, count: 10, confidence: 0.95, precision: 0.95 },
      ]),
    ).toBeCloseTo(0.075, 9);
    expect(expectedCalibrationError([])).toBe(0);

    expect([localizationAxis(0.75), localizationAxis(null)]).toEqual([0.5, 0]);
    expect(histogramMeanIou([0, 0, 0, 0, 0, 2, 2, 0, 0, 0])).toBeCloseTo(0.8, 9);
    expect(histogramMeanIou(new Array(10).fill(0))).toBeNull();

    const p = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
    const curve = [p(0, 0.5, 0.9, 100), p(0.3, 0.88, 0.7, 60), p(0.4, 0.92, 0.6, 50), p(0.5, 0.97, 0.4, 30), p(1, null, 0, 0)];
    expect(labelOperatingPoint(curve)).toEqual({ threshold: 0.4, point: curve[2] });
    expect(labelOperatingPoint([p(0, 0.5, 0.9, 1), p(1, null, 0, 0)])).toEqual({ threshold: null, point: null });
    expect([labelOperatingPoint([p(1, 0.93, 0.7, 40)]).threshold, labelOperatingPoint([p(1, 0.93, 0.7, 40)]).point?.recall, labelOperatingPoint([p(1, 0.85, 0.7, 40)]).point]).toEqual([null, 0.7, null]);
    expect([readiness(0.5), readiness(0.25), readiness(0.249)]).toEqual(['ready', 'partial', 'not_ready']);

    const all = axisScores({ accuracy: 0.6, robustness: 0.8, self_labeling: 0.5, calibration: 0.95, localization: 0.6 });
    expect(scoreTotal(all)).toBeCloseTo(100 * (0.35 * 0.6 + 0.25 * 0.8 + 0.2 * 0.5 + 0.1 * 0.95 + 0.1 * 0.6), 9);
    const agent = axisScores({ accuracy: 0.4, robustness: null, self_labeling: 0.7, calibration: null, localization: 0.45 });
    expect(scoreTotal(agent)).toBeCloseTo((100 * (0.35 * 0.4 + 0.2 * 0.7 + 0.1 * 0.45)) / 0.65, 9);
    expect(axisShares(agent).robustness).toBe(0);
    expect(axisShares(agent).accuracy).toBeCloseTo(0.35 / 0.65, 9);
  });
});
