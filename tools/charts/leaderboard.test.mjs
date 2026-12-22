import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { leaderboard } from './leaderboard.mjs';

const meta = { name: 'Fasteners', images: 80, fingerprint: '5d49f23c707d' };
const entry = {
  status: 'done',
  score: 76.3,
  partial: false,
  map50_95: 0.737,
  ci95: [0.715, 0.762],
  stale: false,
  name: 'Nano',
};
const cli = (rows) => ({ ...meta, leaderboard: rows });

test('the CLI and Studio agree on eligibility, composite scores and mAP intervals', () => {
  const rows = [
    { ...entry, score: 99, name: 'Partial result', partial: true },
    { ...entry, score: 0, name: 'Zero', map50_95: 0, ci95: null },
    { ...entry, score: 100, stale: true, name: 'Past version' },
    { ...entry, status: 'running', score: null, name: 'In progress' },
    entry,
  ];
  const a = leaderboard(cli(rows));
  const b = leaderboard({
    benchmark: meta,
    entries: rows.map(({ stale, ...r }) => ({ ...r, earlier_version: stale })),
  });
  assert.deepEqual(a, b);
  assert.equal(a.scope, '3 scores for this version');
  assert.equal(leaderboard(cli([entry])).scope, '1 score for this version');
  assert.deepEqual([a.shown, a.eligible, a.total], [3, 3, 5]);
  assert.match(
    a.svg,
    /Nano, score 76.3, mAP 0.737, 95% CI 0.715–0.762.*Zero, score 0.0, mAP 0.000.*Partial result, partial, score 99.0/,
  );
  assert.doesNotMatch(a.svg, /Past version|In progress/);
});

test('bound large leaderboards and report coverage in the figure', () => {
  const data = Array.from({ length: 17 }, (_, i) => ({ ...entry, name: 'model-' + i, score: i }));
  for (const mode of ['light', 'dark'])
    for (const narrow of [true, false]) {
      const { svg, shown } = leaderboard(cli(data), { mode, narrow });
      assert.equal(shown, 12);
      assert.match(svg, /12 of 17 scores for this version/);
      assert.match(svg, /model-16, score/);
      assert.doesNotMatch(svg, /model-4, score/);
      assert.match(svg, narrow ? /width="400"/ : /width="800"/);
    }
});

test('round decimal ties like Studio in labels, tooltips and accessible descriptions', () => {
  const data = { ...cli([{ ...entry, score: 44.15, map50_95: 0.3925, ci95: [0.2865, 0.467] }]), fingerprint: '' };
  const { svg } = leaderboard(data);
  for (const value of ['44.2', '0.393', '0.287–0.467']) assert.ok(svg.includes('>' + value + '</text>'));
  const summary = 'Nano, score 44.2, mAP 0.393, 95% CI 0.287–0.467';
  assert.equal(svg.split(summary).length - 1, 2);
  assert.ok(!svg.includes('. . '));
});

test('names stay text and controls cannot corrupt the XML', () => {
  const name = 'X</title><script>"&"\u0000\u202e\ud800🚀\udfff' + 'Ω'.repeat(120);
  const { svg } = leaderboard({ ...cli([{ ...entry, name }]), name });
  assert.match(svg, /X&lt;\/title&gt;&lt;script&gt;&quot;&amp;&quot;/);
  assert.match(svg, /\ufffd🚀\ufffd/u);
  assert.match(svg, /…/);
  assert.doesNotMatch(svg, /<script|\u0000|\u202e/);
});

test('bound wide labels without losing the accessible name', () => {
  for (const letter of ['m', 'W', '🚀']) {
    const name = letter.repeat(160);
    for (const narrow of [true, false]) {
      const { svg } = leaderboard(cli([{ ...entry, name }]), { mode: 'dark', narrow });
      assert.ok(svg.includes(name));
      const labels = [...svg.matchAll(/<text [^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
      assert.ok(labels.some((s) => s.includes('…')));
      assert.ok(!labels.some((s) => s.includes(letter.repeat(narrow ? 20 : 11))));
      if (letter === '🚀') assert.ok(!labels.some((s) => s.includes(letter.repeat(narrow ? 15 : 8))));
    }
  }
});

test('do not strand a one-character suffix on a second line', () => {
  const names = ['fasteners-n-best', 'yolo26n-pond-int8', 'yolo26n-pond-raw'];
  const { svg } = leaderboard(cli(names.map((name) => ({ ...entry, name }))));
  const labels = [...svg.matchAll(/<text [^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
  assert.ok(labels.includes('fasteners-n-best'));
  assert.ok(!labels.some((s) => s.length === 1));
});

test('phone and desktop distinguish variants and keep coverage with each partial score', () => {
  const prefix = 'Industrial surface inspection validation checkpoint · tile-';
  const data = cli([
    { ...entry, name: prefix + '640', partial: true, images: 12 },
    { ...entry, name: prefix + '960', partial: true, images: 80 },
    { ...entry, name: 'Earlier CLI export', partial: true },
  ]);
  for (const narrow of [true, false]) {
    const { svg } = leaderboard(data, { narrow });
    const rows = [...svg.matchAll(/<g><title>(.*?)<\/title>(.*?)<\/g>/gs)];
    assert.equal(rows.length, 3);
    for (const [i, coverage] of ['12 of 80 images', '80 of 80 images', 'Image count unavailable'].entries()) {
      assert.ok(rows[i][1].includes(coverage));
      assert.ok(rows[i][2].includes(coverage));
    }
    assert.match(rows[0][2], /tile-640<\/text>/);
    assert.match(rows[1][2], /tile-960<\/text>/);
    const duplicate = leaderboard(cli([entry, entry, { ...entry, name: 'A · Nano' }]), { narrow }).svg;
    assert.match(duplicate, />A · Nano<\/text>/);
    assert.match(duplicate, />B · Nano<\/text>/);
    assert.match(duplicate, />C · A · Nano<\/text>/);
  }
});

test('wrapped and shortened labels keep complete graphemes', () => {
  for (const glyph of ['👩🏽‍💻', '🇺🇸', 'e\u0301']) {
    const name = glyph.repeat(30);
    for (const narrow of [true, false]) {
      const { svg } = leaderboard(cli([{ ...entry, name }]), { narrow });
      const labels = [...svg.matchAll(/<text [^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
      const parts = labels.filter((s) => s.includes(glyph));
      assert.equal(parts.length, narrow ? 1 : 2);
      for (const part of parts) assert.equal(part.replaceAll(glyph, '').replaceAll('…', ''), '');
    }
  }
});

test('refuse invalid input, stale results, absent flags and out-of-range scores', () => {
  assert.throws(() => leaderboard({}), /Expected/);
  assert.throws(() => leaderboard(cli([null])), /Missing entry status/);
  assert.throws(() => leaderboard({ benchmark: meta, entries: [null] }), /Missing entry status/);
  assert.throws(() => leaderboard(cli([{ ...entry, stale: true }])), /No scored/);
  for (const fields of [
    { stale: null },
    { score: -1 },
    { score: 101 },
    { map50_95: 76 },
    { ci95: [0.7, 0.5] },
    { ci95: [0.2, 0.7] },
    { ci95: [0.8, 0.9] },
    { ci95: [0, 2] },
    { partial: 1 },
    { images: -1 },
    { images: 81 },
    { images: 1.5 },
  ]) {
    assert.throws(() => leaderboard(cli([{ ...entry, ...fields }])));
  }
});

test('read Windows JSON, and never overwrite an existing graphic', (t) => {
  const dir = mkdtempSync(join(process.env.FOLO_TEST_TMP || tmpdir(), 'folo-figure-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const source = join(dir, 'board.json'),
    file = join(dir, 'result.svg');
  writeFileSync(source, '\uFEFF' + JSON.stringify(cli([entry])), 'utf16le');
  const render = () =>
    spawnSync(
      process.execPath,
      [fileURLToPath(new URL('./export.mjs', import.meta.url)), source, file, '--narrow', '--dark'],
      { encoding: 'utf8' },
    );
  const first = render();
  assert.equal(first.status, 0, first.stderr);
  const expected = leaderboard(cli([entry]), { mode: 'dark', narrow: true }).svg;
  assert.equal(readFileSync(file, 'utf8'), expected);
  assert.match(render().stderr, /already exists/);
  assert.equal(readFileSync(file, 'utf8'), expected);
});
