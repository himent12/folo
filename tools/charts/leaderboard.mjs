// Studio and the command-line exporter share the renderer, ordering and inclusion rules.
import { escape, figure, scale } from './lib.mjs';

const MAX_ROWS = 12;
const clean = (value) =>
  String(value ?? '')
    .replace(/[\ud800-\udfff]/gu, '\ufffd') // The Unicode flag skips valid surrogate pairs.
    .replace(/[\u0000-\u001f\u007f-\u009f\ufffe\uffff\u202a-\u202e\u2066-\u2069]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();

// Match Studio's num(total, 1) and metric(value), including decimal ties such as 44.15.
const format = (digits) =>
  new Intl.NumberFormat('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format;
const scoreText = format(1);
const metric = format(3);
const graphemes = typeof Intl.Segmenter === 'function' && new Intl.Segmenter('en', { granularity: 'grapheme' });

// Keep Studio usable in older browsers, which can still split by Unicode code point.
function* characters(value, fromEnd = false) {
  if (!graphemes) {
    yield* fromEnd ? [...value].reverse() : value;
    return;
  }
  const parts = graphemes.segment(value);
  let pos = fromEnd ? value.length : 0;
  while (fromEnd ? pos > 0 : pos < value.length) {
    const { segment, index } = parts.containing(fromEnd ? pos - 1 : pos);
    yield segment;
    pos = fromEnd ? index : index + segment.length;
  }
}

// Leave room for fallback fonts, full-width characters and wide emoji glyphs.
function charWidth(c) {
  if (/\p{Regional_Indicator}/u.test(c)) return 2.8;
  if (/\p{Extended_Pictographic}/u.test(c)) return 1.55;
  if (/[il.,':| ]/.test(c)) return 0.36;
  if (/[mwMW@%]/.test(c)) return 1.12;
  if (/[0-9a-z-]/.test(c)) return 0.68;
  if (/[A-Z]/.test(c)) return 0.9;
  return c.length > 1 ? 1.55 : 1.12;
}

function shorten(value, em, fromEnd = false) {
  let used = 0, out = '';
  for (const c of characters(value, fromEnd)) {
    used += charWidth(c);
    // Reserve the ellipsis only if the full name would overflow.
    if (used > em) return fromEnd ? '…' + out : out + '…';
    if (used <= em - 1) out = fromEnd ? c + out : out + c;
  }
  return value;
}

function entryLines(name, mobile, partial) {
  // Variant names often differ only in a trailing resolution or checkpoint.
  if (mobile) {
    const em = partial ? 18 : 22;
    if (shorten(name, em) === name) return [name];
    return [shorten(name, em / 2).slice(0, -1) + shorten(name, em / 2 + 1, true)];
  }
  const first = shorten(name, 11.7);
  if (first === name) return [name];
  const prefix = first.slice(0, -1);
  // Prefer balanced lines at a word or variant boundary over a single trailing character.
  let split = prefix.length, best = Infinity, pos = 0;
  for (const c of characters(prefix)) {
    pos += c.length;
    const tail = name.slice(pos).trimStart();
    if (shorten(tail, 11.7) !== tail) continue;
    const penalty = Math.abs(name.length / 2 - pos) + (/[-_./ ]/.test(c) ? 0 : 3);
    if (penalty < best) {
      split = pos;
      best = penalty;
    }
  }
  return [name.slice(0, split).trimEnd(), shorten(name.slice(split).trimStart(), 11.7, true)];
}

function labelEntries(rows, mobile) {
  const labels = rows.map((r) => entryLines(r.name, mobile, r.partial).join(' '));
  // Reserve a letter for every row if any names collide. A literal name such
  // as "A · Nano" then cannot be mistaken for a prefixed "Nano".
  const identify = new Set(labels).size !== rows.length;
  return rows.map((r, i) => {
    const name = identify ? String.fromCharCode(65 + i) + ' · ' + r.name : r.name;
    return { ...r, name, lines: entryLines(name, mobile, r.partial) };
  });
}

function validScore(value, max = 1) {
  return Number.isFinite(value) && value >= 0 && value <= max;
}

function currentEntries(input) {
  const studio = Array.isArray(input?.entries) && input?.benchmark != null;
  const meta = studio ? input.benchmark : input;
  const rows = studio ? input.entries : input?.leaderboard;
  if (
    !Array.isArray(rows) ||
    typeof meta.name !== 'string' ||
    typeof meta.fingerprint !== 'string' ||
    !Number.isSafeInteger(meta.images) ||
    meta.images < 0
  ) {
    throw new Error('Expected a Studio leaderboard export or the JSON from folo bench show.');
  }
  const eligible = [];
  for (const row of rows) {
    const earlier = studio ? row?.earlier_version : row?.stale;
    if (typeof earlier !== 'boolean' || typeof row?.status !== 'string') {
      throw new Error('Missing entry status or benchmark version flag.');
    }
    if (earlier || row.status !== 'done' || row.score == null) continue;
    const { score, partial, images, map50_95: ap, ci95: ci } = row;
    if (images != null && (!Number.isSafeInteger(images) || images < 0 || images > meta.images)) {
      throw new Error('Invalid leaderboard image count.');
    }
    if (
      typeof row.name !== 'string' ||
      typeof partial !== 'boolean' ||
      !validScore(score, 100) ||
      (ap != null && !validScore(ap)) ||
      (ci != null &&
        (ap == null ||
          !Array.isArray(ci) ||
          ci.length !== 2 ||
          !validScore(ci[0]) ||
          !validScore(ci[1]) ||
          // FOLO's bootstrap always brackets the measured mAP.
          ci[0] > ap ||
          ci[1] < ap))
    ) {
      throw new Error('Invalid leaderboard score or mAP interval.');
    }
    eligible.push({ name: clean(row.name) || 'Untitled', score, partial, images, ap, ci });
  }
  if (!eligible.length) throw new Error('No scored entries for the current benchmark version.');
  // Both sources supply leaderboard order for exact ties.
  eligible.sort((a, b) => Number(a.partial) - Number(b.partial) || b.score - a.score);
  return { meta, total: rows.length, eligible };
}

const interval = (ci) => (ci ? ci.map(metric).join('–') : '');

// The score is a composite out of 100. The bootstrap interval only belongs to clean-image mAP.
export function leaderboard(input, { mode = 'light', narrow = false, palette } = {}) {
  const { meta, total, eligible } = currentEntries(input);
  const rows = labelEntries(eligible.slice(0, MAX_ROWS), narrow);
  const name = clean(meta.name) || 'Unnamed benchmark';
  const version = clean(meta.fingerprint);
  const count = meta.images.toLocaleString('en-US') + (meta.images === 1 ? ' image' : ' images');
  const subtitle = shorten(name, narrow ? 15 : 29) + '  ·  ' + count;
  // Older CLI exports lack the per-entry count. A missing metric alone can also cause a partial score.
  const coverageText = (r) =>
    r.images == null ? 'Image count unavailable' : `${r.images} of ${meta.images} images`;
  const describe = (r) =>
    [
      r.name,
      r.partial ? 'partial' : '',
      'score ' + scoreText(r.score),
      r.ap == null ? 'mAP unavailable' : 'mAP ' + metric(r.ap),
      r.ci ? '95% CI ' + interval(r.ci) : '',
      r.partial ? coverageText(r) : '',
    ]
      .filter(Boolean)
      .join(', ');
  const g = figure(
    { mode, narrow, palette },
    {
      title: 'Benchmark leaderboard',
      subtitle,
      desc: [name, version, ...rows.map(describe)].filter(Boolean).join('. '),
    },
  );
  const { text, line, rect, point, out, pad, right, top, narrow: mobile } = g;
  const barLeft = mobile ? pad : 244;
  const barEnd = mobile ? 110 : 411;
  const scoreEnd = mobile ? 166 : 474;
  const dotLeft = mobile ? 192 : 510;
  const dotEnd = mobile ? 274 : 638;
  const scoreX = scale(0, 100, barLeft, barEnd);
  const apX = scale(0, 1, dotLeft, dotEnd);
  const rowH = mobile ? 77 : 57;
  const origin = top + 30;
  const bottom = origin + rowH * rows.length;
  const header = (x, s) => text(x, top + 10, s, g.tick, g.secondary, 500);
  if (!mobile) header(pad, 'Entry');
  header(barLeft, 'Score / 100');
  header(dotLeft, 'mAP50–95  ·  95% CI');
  line(pad, origin, right, origin, g.axis);
  rows.forEach((r, i) => {
    const y = origin + rowH * i;
    const mid = y + (mobile ? 48 : rowH / 2);
    const color = r.partial ? g.context : g.series[0];
    out.push('<g><title>' + escape(describe(r)) + '</title>');
    if (i > 0) line(pad, y, right, y, g.grid);
    if (mobile) {
      text(pad, y + 21, r.lines[0], 15, g.ink, 500);
      if (r.partial) {
        text(right, y + 21, 'Partial', 13, g.secondary, 500, 'end');
        text(pad, y + 69, coverageText(r), 13, g.secondary);
      }
    } else {
      r.lines.forEach((label, j) => text(pad, y + (r.lines.length === 2 ? 23 : 34) + 21 * j, label, 17, g.ink, 500));
      if (r.partial) text(scoreEnd, y + 46, 'Partial · ' + coverageText(r), 13, g.secondary, 500, 'end');
    }
    const scoreY = r.partial ? mid - (mobile ? 4 : 7) : mid;
    const h = mobile ? 13 : 17;
    rect(barLeft, scoreY - h / 2, barEnd - barLeft, h, g.grid, 2);
    if (r.score > 0) rect(barLeft, scoreY - h / 2, scoreX(r.score) - barLeft, h, color, 2);
    text(scoreEnd, scoreY + 5, scoreText(r.score), mobile ? 15 : 18, g.ink, 600, 'end');
    if (r.ap == null) text(right, mid + 5, '—', g.body, g.secondary, 400, 'end');
    else {
      line(dotLeft, mid, dotEnd, mid, g.grid, 2);
      if (r.ci) {
        line(apX(r.ci[0]), mid, apX(r.ci[1]), mid, g.secondary, 2);
        for (const v of r.ci) line(apX(v), mid - 6, apX(v), mid + 6, g.secondary, 1.4);
      }
      point(apX(r.ap), mid, 4.5, color, 0, g.paper, 1);
      text(right, mid + (r.ci ? -3 : 5), metric(r.ap), mobile ? 15 : 17, g.ink, 600, 'end');
      if (r.ci) text(right, mid + 15, interval(r.ci), mobile ? 13 : 14, g.secondary, 400, 'end');
    }
    out.push('</g>');
  });
  const coverage = rows.length === eligible.length ? rows.length : `${rows.length} of ${eligible.length}`;
  const scope = `${coverage} ${eligible.length === 1 ? 'score' : 'scores'} for this version`;
  const id = version ? 'Version ' + shorten([...version].slice(0, 12).join(''), 12) : '';
  const notes = mobile
    ? [scope, 'mAP scale 0–1  ·  95% intervals', id]
    : [[scope, id].filter(Boolean).join('   ·   '), 'mAP runs from 0 to 1. Lines show 95% bootstrap intervals.'];
  if (rows.some((r) => r.partial)) {
    if (mobile) notes.push('Partial scores omit a metric,', 'condition or image.');
    else notes.push('Partial scores omit a metric, condition or image. Complete entries rank first.');
  }
  return {
    svg: g.finish(bottom, notes.filter(Boolean)),
    scope,
    shown: rows.length,
    eligible: eligible.length,
    total,
  };
}
