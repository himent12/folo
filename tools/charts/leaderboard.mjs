// Studio and the command-line exporter share the renderer, ordering and inclusion rules.
import { escape, figure, scale } from './lib.mjs';

const MAX_ROWS = 12;
const clean = (v) => String(v ?? '').replace(/[\ud800-\udfff]/gu, '\ufffd').replace(/[\u0000-\u001f\u007f-\u009f\ufffe\uffff\u202a-\u202e\u2066-\u2069]/gu, ' ').replace(/\s+/g, ' ').trim();
const format = (d) => new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).format;
const scoreText = format(1), metric = format(3);
const graphemes = typeof Intl.Segmenter === 'function' && new Intl.Segmenter('en', { granularity: 'grapheme' });

function* characters(value, fromEnd = false) {
  if (!graphemes) { yield* fromEnd ? [...value].reverse() : value; return; }
  const parts = graphemes.segment(value);
  for (let pos = fromEnd ? value.length : 0; fromEnd ? pos > 0 : pos < value.length; ) {
    const { segment, index } = parts.containing(fromEnd ? pos - 1 : pos);
    yield segment;
    pos = fromEnd ? index : index + segment.length;
  }
}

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
    if (used > em) return fromEnd ? '…' + out : out + '…';
    if (used <= em - 1) out = fromEnd ? c + out : out + c;
  }
  return value;
}

function entryLines(name, mobile, partial) {
  if (mobile) {
    const em = partial ? 18 : 22;
    return shorten(name, em) === name ? [name] : [shorten(name, em / 2).slice(0, -1) + shorten(name, em / 2 + 1, true)];
  }
  const first = shorten(name, 11.7);
  if (first === name) return [name];
  const prefix = first.slice(0, -1);
  let split = prefix.length, best = Infinity, pos = 0;
  for (const c of characters(prefix)) {
    pos += c.length;
    const tail = name.slice(pos).trimStart();
    if (shorten(tail, 11.7) !== tail) continue;
    const penalty = Math.abs(name.length / 2 - pos) + (/[-_./ ]/.test(c) ? 0 : 3);
    if (penalty < best) { split = pos; best = penalty; }
  }
  return [name.slice(0, split).trimEnd(), shorten(name.slice(split).trimStart(), 11.7, true)];
}

function labelEntries(rows, mobile) {
  const identify = new Set(rows.map((r) => entryLines(r.name, mobile, r.partial).join(' '))).size !== rows.length;
  return rows.map((r, i) => {
    const name = identify ? String.fromCharCode(65 + i) + ' · ' + r.name : r.name;
    return { ...r, name, lines: entryLines(name, mobile, r.partial) };
  });
}

const validScore = (v, max = 1) => Number.isFinite(v) && v >= 0 && v <= max;

function currentEntries(input) {
  const studio = Array.isArray(input?.entries) && input?.benchmark != null;
  const meta = studio ? input.benchmark : input, rows = studio ? input.entries : input?.leaderboard;
  if (!Array.isArray(rows) || typeof meta.name !== 'string' || typeof meta.fingerprint !== 'string' || !Number.isSafeInteger(meta.images) || meta.images < 0)
    throw new Error('Expected a Studio leaderboard export or the JSON from folo bench show.');
  const eligible = [];
  for (const row of rows) {
    const earlier = studio ? row?.earlier_version : row?.stale;
    if (typeof earlier !== 'boolean' || typeof row?.status !== 'string') throw new Error('Missing entry status or benchmark version flag.');
    if (earlier || row.status !== 'done' || row.score == null) continue;
    const { score, partial, images, map50_95: ap, ci95: ci } = row;
    if (images != null && (!Number.isSafeInteger(images) || images < 0 || images > meta.images)) throw new Error('Invalid leaderboard image count.');
    if (typeof row.name !== 'string' || typeof partial !== 'boolean' || !validScore(score, 100) || (ap != null && !validScore(ap)) ||
      (ci != null && (ap == null || !Array.isArray(ci) || ci.length !== 2 || !validScore(ci[0]) || !validScore(ci[1]) || ci[0] > ap || ci[1] < ap)))
      throw new Error('Invalid leaderboard score or mAP interval.');
    eligible.push({ name: clean(row.name) || 'Untitled', score, partial, images, ap, ci });
  }
  if (!eligible.length) throw new Error('No scored entries for the current benchmark version.');
  eligible.sort((a, b) => Number(a.partial) - Number(b.partial) || b.score - a.score);
  return { meta, total: rows.length, eligible };
}

const interval = (ci) => (ci ? ci.map(metric).join('–') : '');

export function leaderboard(input, { mode = 'light', narrow = false, palette } = {}) {
  const { meta, total, eligible } = currentEntries(input);
  const rows = labelEntries(eligible.slice(0, MAX_ROWS), narrow);
  const name = clean(meta.name) || 'Unnamed benchmark', version = clean(meta.fingerprint);
  const subtitle = shorten(name, narrow ? 15 : 29) + '  ·  ' + meta.images.toLocaleString('en-US') + (meta.images === 1 ? ' image' : ' images');
  const coverageText = (r) => (r.images == null ? 'Image count unavailable' : `${r.images} of ${meta.images} images`);
  const describe = (r) => [
    r.name, r.partial ? 'partial' : '', 'score ' + scoreText(r.score),
    r.ap == null ? 'mAP unavailable' : 'mAP ' + metric(r.ap), r.ci ? '95% CI ' + interval(r.ci) : '', r.partial ? coverageText(r) : '',
  ].filter(Boolean).join(', ');
  const g = figure({ mode, narrow, palette }, { title: 'Benchmark leaderboard', subtitle, desc: [name, version, ...rows.map(describe)].filter(Boolean).join('. ') });
  const { text, line, rect, point, out, pad, right, top, narrow: mobile } = g;
  const barLeft = mobile ? pad : 244, barEnd = mobile ? 110 : 411, scoreEnd = mobile ? 166 : 474;
  const dotLeft = mobile ? 192 : 510, dotEnd = mobile ? 274 : 638, rowH = mobile ? 77 : 57, origin = top + 30;
  const scoreX = scale(0, 100, barLeft, barEnd), apX = scale(0, 1, dotLeft, dotEnd);
  const header = (x, s) => text(x, top + 10, s, g.tick, g.secondary, 500);
  if (!mobile) header(pad, 'Entry');
  header(barLeft, 'Score / 100'); header(dotLeft, 'mAP50–95  ·  95% CI');
  line(pad, origin, right, origin, g.axis);
  rows.forEach((r, i) => {
    const y = origin + rowH * i, mid = y + (mobile ? 48 : rowH / 2), color = r.partial ? g.context : g.series[0];
    out.push('<g><title>' + escape(describe(r)) + '</title>');
    if (i > 0) line(pad, y, right, y, g.grid);
    if (mobile) {
      text(pad, y + 21, r.lines[0], 15, g.ink, 500);
      if (r.partial) { text(right, y + 21, 'Partial', 13, g.secondary, 500, 'end'); text(pad, y + 69, coverageText(r), 13, g.secondary); }
    } else {
      r.lines.forEach((label, j) => text(pad, y + (r.lines.length === 2 ? 23 : 34) + 21 * j, label, 17, g.ink, 500));
      if (r.partial) text(scoreEnd, y + 46, 'Partial · ' + coverageText(r), 13, g.secondary, 500, 'end');
    }
    const scoreY = r.partial ? mid - (mobile ? 4 : 7) : mid, h = mobile ? 13 : 17;
    rect(barLeft, scoreY - h / 2, barEnd - barLeft, h, g.grid, 2);
    if (r.score > 0) rect(barLeft, scoreY - h / 2, scoreX(r.score) - barLeft, h, color, 2);
    text(scoreEnd, scoreY + 5, scoreText(r.score), mobile ? 15 : 18, g.ink, 600, 'end');
    if (r.ap == null) text(right, mid + 5, '—', g.body, g.secondary, 400, 'end');
    else {
      line(dotLeft, mid, dotEnd, mid, g.grid, 2);
      if (r.ci) g.whisker(apX(r.ci[0]), apX(r.ci[1]), mid, g.secondary, 2, 1.4);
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
  if (rows.some((r) => r.partial)) notes.push(...(mobile ? ['Partial scores omit a metric,', 'condition or image.'] : ['Partial scores omit a metric, condition or image. Complete entries rank first.']));
  return { svg: g.finish(origin + rowH * rows.length, notes.filter(Boolean)), scope, shown: rows.length, eligible: eligible.length, total };
}
