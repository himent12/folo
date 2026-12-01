import { describe, expect, it } from 'vitest';
import { ago, atBestF1, axisMetric, bytes, compact, conf, count, date, deviceName, duration, eta, hoursText, lr, metric, ms, pct, pricePerHour, score, scoreDecimals, sentence, sizeParts, timeOfDay, usd, usdRange } from './format';
import { unitTop } from './charts/domain';

describe('format', () => {
  it('formats metrics, percents, non-zero scores (#382), and axis-fitted legend decimals (#338)', () => {
    expect([metric(0.74123), metric(null), pct(0.7412), metric(0.00042)]).toEqual(['0.741', '—', '74.1%', '0.000']);
    const scoreCases: [number, string][] = [
      [0, '0.000'], [0.0005, '0.001'], [0.00042, '0.00042'], [0.00049, '0.00049'], [0.000094, '0.00009'], [0.000004, '<0.00001'],
    ];
    for (const [v, want] of scoreCases) expect(score(v)).toBe(want);
    expect(score(0.00042)).toBe(axisMetric(0.00042, unitTop(0.00042)));

    const tops: [number, number][] = [
      [1, 3], [0.5, 3], [0.05, 3], [0.01, 3], [0.005, 4], [0.001, 4], [0.00042, 5], [0.0001, 5], [0.000094, 5], [0.00001, 5], [0, 3],
    ];
    for (const [top, d] of tops) expect(scoreDecimals(top), String(top)).toBe(d);
    expect([
      axisMetric(0.00007, 0.00042), axisMetric(0.00039, 0.00042), axisMetric(0.00051, 0.001), axisMetric(0.00094, 0.001),
      axisMetric(0.00007, 1), axisMetric(0.5, 1), axisMetric(0.000094, unitTop(0.000094)), axisMetric(null),
    ]).toEqual(['0.00007', '0.00039', '0.0005', '0.0009', '0.000', '0.500', '0.00009', '—']);
  });

  it('compacts counts and moves unit rollovers to the next unit', () => {
    const cases: [number, string][] = [
      [940, '940'], [12_400, '12.4k'], [2_630_000, '2.63M'], [56_970_000, '57M'], [20_000, '20k'],
      [999_999, '1M'], [999_499, '999k'], [999_950_000, '1B'], [-999_999, '-1M'],
    ];
    for (const [v, want] of cases) expect(compact(v)).toBe(want);
  });

  it('formats bytes in both unit systems, handles rollovers, and splits sizeParts', () => {
    expect([
      bytes(16 * 2 ** 30), bytes(5_400_000, 'metric'), bytes(512),
      bytes(2 ** 20 - 1), bytes(2 ** 30 - 1), bytes(999_999, 'metric'), bytes(1023),
    ]).toEqual(['16.0 GiB', '5.4 MB', '512 B', '1.0 MiB', '1.0 GiB', '1.0 MB', '1,023 B']);

    expect([
      sizeParts(38_797_312), sizeParts(1.25 * 2 ** 30), sizeParts(300 * 1024 + 300),
      sizeParts(512), sizeParts(5_400_000, 'metric'), sizeParts(null),
    ]).toEqual([['37.0', 'MiB'], ['1.3', 'GiB'], ['300', 'KiB'], ['512', 'B'], ['5.4', 'MB'], ['—', '']]);
  });

  it('formats durations, eta, milliseconds, and learning rates without mantissa 10', () => {
    expect([duration(42), duration(750), duration(3840)]).toEqual(['42s', '12m 30s', '1h 04m']);
    expect([eta(45), eta(119), eta(373), eta(376), eta(3600), eta(3661), eta(null)]).toEqual([
      '45s', '1m 59s', '7m', '7m', '1h 00m', '1h 02m', '—',
    ]);
    expect([ms(3.14159), ms(12.34)]).toEqual(['3.14 ms', '12.3 ms']);
    expect([lr(0.0098), lr(0.009996), lr(0.00099951), lr(-0.009996)]).toEqual([
      '9.80 × 10⁻³', '1.00 × 10⁻²', '1.00 × 10⁻³', '-1.00 × 10⁻²',
    ]);
  });

  it('formats relative times and never says 60m, 24h or 14d ago', () => {
    const now = Date.parse('2026-11-08T14:30:00Z');
    expect([
      ago('2026-11-08T14:29:40Z', now), ago('2026-11-08T14:27:00Z', now), ago('2026-11-08T12:30:00Z', now),
      ago('2026-11-07T10:00:00Z', now), ago('2026-11-03T14:30:00Z', now),
    ]).toEqual(['just now', '3m ago', '2h ago', 'yesterday', '5d ago']);

    const t2 = Date.parse('2026-11-15T12:00:00Z');
    expect([
      ago('2026-11-15T11:00:20Z', t2), ago('2026-11-14T12:15:00Z', t2),
      ago('2026-11-01T23:00:00Z', t2), ago('2026-11-09T14:00:00Z', t2),
    ]).toEqual(['1h ago', 'yesterday', date('2026-11-01T23:00:00Z'), '6d ago']);
  });

  it('names devices, operating points, money/time limits, sentences, and counts', () => {
    expect([
      deviceName('NVIDIA GeForce RTX 4080 SUPER (vulkan)'), deviceName('NVIDIA GeForce RTX 4080 SUPER'),
      deviceName('AMD Radeon RX 7900 XTX (dx12)'), deviceName('cpu'),
      deviceName('CPU (24 threads)'), deviceName('AMD Ryzen 9 7950X (cpu)'),
    ]).toEqual(['RTX 4080 SUPER', 'RTX 4080 SUPER', 'RX 7900 XTX', 'CPU', 'CPU', 'Ryzen 9 7950X (CPU)']);

    expect([conf(0.312), conf(0.045), atBestF1(0.312), atBestF1(null), atBestF1(undefined)]).toEqual([
      '0.31', '0.045', 'at conf 0.31 (best F1)', 'at the best-F1 confidence', 'at the best-F1 confidence',
    ]);

    expect([pricePerHour(0.69), pricePerHour(2.5), pricePerHour(null)]).toEqual(['$0.69/h', '$2.50/h', '—']);
    expect([usd(0.42), usd(0), usd(0.004), usd(0.005), usd(99.994), usd(1240.4), usd(undefined)]).toEqual([
      '$0.42', '$0.00', '<$0.01', '$0.01', '$99.99', '$1,240', '—',
    ]);
    expect([usdRange(0.12, 0.93), usdRange(0.93, 0.12), usdRange(0.421, 0.419)]).toEqual(['$0.12–$0.93', '$0.12–$0.93', '$0.42']);
    expect([hoursText(12), hoursText(0.5), hoursText(0.25)]).toEqual(['12 h', '0.5 h', '0.25 h']);

    const now = new Date(2026, 10, 8, 9, 0).getTime();
    expect([
      timeOfDay(new Date(2026, 10, 8, 14, 32).toISOString(), now),
      timeOfDay(new Date(2026, 10, 9, 2, 5).toISOString(), now),
      timeOfDay(null, now),
    ]).toEqual(['14:32', 'Nov 9, 02:05', '—']);

    expect([
      sentence('device gpu:3 is not available'), sentence('`claude` printed no result'),
      sentence('`claude` printed no result', true), sentence('run `folo serve` first', true),
    ]).toEqual(['Device gpu:3 is not available.', '`claude` printed no result.', 'claude printed no result.', 'Run folo serve first.']);

    expect([
      count(1, 'class'), count(2, 'class'), count(0, 'image'), count(2400, 'image'), count(1, 'box'), count(3, 'box'),
    ]).toEqual(['1 class', '2 classes', '0 images', '2,400 images', '1 box', '3 boxes']);
  });
});
