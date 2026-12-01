// Pixel parity of two shoots (writes parity.md, parity.json, diff/<shot>.png; exits 1 on any diff/missing).
//   node scripts/parity.mjs <dirA> <dirB> [--out <dir>] [--only a,b]
//   node scripts/parity.mjs --run [--baseline <shots>] [--only a,b] [--out <dir>] [--dev] [--jobs N] [--retries 1] [--self]
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { basename, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { opt, positionalArgs, serveVite } from './entries.mjs';
import { decodePng, encodePng } from './png.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const VALUED = ['--only', '--out', '--baseline', '--jobs', '--retries'];
const positional = positionalArgs(args, VALUED);
const only = opt(args, '--only');
const onlyParts = only ? only.split(',').map((s) => s.trim()).filter(Boolean) : [];
const picked = (/** @type {string} */ name) => !onlyParts.length || onlyParts.some((p) => name.includes(p));
const started = Date.now();
const DEFAULT_OUT = existsSync('D:/') ? 'D:/folo-build/ui-fast-runtime/parity' : resolve(root, 'shots/parity');
const DEFAULT_BASELINE = 'D:/folo-build/ui-fast-runtime/baseline';
const MAX_RETRY = 150;
const run = args.includes('--run');
const self = args.includes('--self');
const jobsArg = opt(args, '--jobs');
const retries = run ? Number(opt(args, '--retries') ?? 1) : 0;

/** @type {string} */ let dirA;
/** @type {string} */ let dirB;
/** @type {string} */ let outDir;
if (run) {
  outDir = resolve(opt(args, '--out') ?? DEFAULT_OUT);
  dirA = self ? resolve(outDir, 'app-a') : resolve(opt(args, '--baseline') ?? DEFAULT_BASELINE);
  dirB = resolve(outDir, 'app');
  if (!self && !existsSync(dirA)) {
    console.error(`no baseline shoot in ${dirA}: pass --baseline <dir> (a folder of shoot.mjs --exact shots), or --self`);
    process.exit(2);
  }
} else {
  if (positional.length !== 2) {
    console.error('usage: node scripts/parity.mjs <dirA> <dirB> [--out <dir>] [--only a,b]\n       node scripts/parity.mjs --run [--only a,b] [--out <dir>] [--dev] [--baseline <dir>] [--jobs N] [--retries 1] [--self]');
    process.exit(2);
  }
  dirA = resolve(positional[0]);
  dirB = resolve(positional[1]);
  outDir = resolve(opt(args, '--out') ?? dirname(dirB));
}

/** @type {Record<string, number>} */ const shootSecs = {};
/** @type {{ base: string, close(): Promise<void> } | null} */ let served = null;

async function serve() {
  const t0 = Date.now();
  const dev = args.includes('--dev');
  const s = await serveVite({ root, port: 5198, prod: !dev, outDir: resolve(outDir, '.dist') });
  if (!dev) console.log(`built in ${Math.round((Date.now() - t0) / 1000)} s`);
  return s;
}

/** @param {{ app: string, dir: string }[]} jobs @param {string | undefined} filter @param {string} label */
async function shootAll(jobs, filter, label) {
  served ??= await serve();
  const pool = Number(jobsArg) || Math.max(2, Math.min(16, availableParallelism() - 4));
  const each = Math.max(1, Math.floor(pool / jobs.length));
  await Promise.all(
    jobs.map(async ({ app, dir }) => {
      rmSync(dir, { recursive: true, force: true });
      const t = Date.now();
      const code = await new Promise((done) => {
        const child = spawn(
          process.execPath,
          [resolve(root, 'scripts/shoot.mjs'), '--exact', '--base', /** @type {{ base: string }} */ (served).base, '--out', dir, '--jobs', String(each), ...(filter ? ['--only', filter] : [])],
          { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] },
        );
        const tag = (/** @type {Buffer} */ b) => b.toString().split(/\r?\n/).filter(Boolean).map((l) => `[${label} ${app}] ${l}`).join('\n');
        child.stdout.on('data', (b) => console.log(tag(b)));
        child.stderr.on('data', (b) => console.error(tag(b)));
        child.on('close', done);
      });
      shootSecs[`${label} ${basename(dir)}`] = Math.round((Date.now() - t) / 1000);
      if (code !== 0) console.warn(`[${label} ${app}] shoot exited ${code} (failed states are reported as missing)`);
    }),
  );
}

function listShots(/** @type {string} */ dir) {
  const names = existsSync(dir) ? readdirSync(dir).filter((f) => f.endsWith('.png')).map((f) => f.slice(0, -4)) : [];
  const file = resolve(dir, 'shoot.json');
  /** @type {{ failed?: Record<string, string>, missing?: string | null }} */
  const meta = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : {};
  return { names: new Set(names), failed: meta.failed ?? {}, missing: meta.missing ?? null };
}

function comparePngs(/** @type {Buffer} */ a, /** @type {Buffer} */ b, wantDiff = true) {
  const A = decodePng(a), B = decodePng(b);
  const w = Math.max(A.width, B.width), h = Math.max(A.height, B.height);
  const out = wantDiff ? new Uint8Array(w * h * 4) : null;
  const a32 = new Uint32Array(A.data.buffer, A.data.byteOffset, A.width * A.height);
  const b32 = new Uint32Array(B.data.buffer, B.data.byteOffset, B.width * B.height);
  let pixels = 0, x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ia = y * A.width + x;
      const same = x < A.width && y < A.height && x < B.width && y < B.height && a32[ia] === b32[y * B.width + x];
      const o = (y * w + x) * 4;
      if (same) {
        if (out) {
          const p = ia * 4;
          out[o] = out[o + 1] = out[o + 2] = (A.data[p] * 0.299 + A.data[p + 1] * 0.587 + A.data[p + 2] * 0.114) * 0.25 + 24;
          out[o + 3] = 255;
        }
        continue;
      }
      pixels++;
      if (x < x0) x0 = x; if (y < y0) y0 = y; if (x > x1) x1 = x; if (y > y1) y1 = y;
      if (out) [out[o], out[o + 1], out[o + 2], out[o + 3]] = [255, 0, 255, 255];
    }
  }
  return {
    pixels, total: w * h, bbox: pixels ? [x0, y0, x1 - x0 + 1, y1 - y0 + 1] : null,
    sizeA: `${A.width}x${A.height}`, sizeB: `${B.width}x${B.height}`,
    diff: pixels && out ? encodePng({ width: w, height: h, data: out }) : null,
  };
}

function samePixels(/** @type {string} */ da, /** @type {string} */ db, /** @type {string} */ name) {
  const fa = resolve(da, `${name}.png`), fb = resolve(db, `${name}.png`);
  if (!existsSync(fa) || !existsSync(fb)) return false;
  const a = readFileSync(fa), b = readFileSync(fb);
  return a.equals(b) || comparePngs(a, b, false).pixels === 0;
}

function domDiff(/** @type {string} */ a, /** @type {string} */ b) {
  if (a === b) return null;
  const la = a.split('\n'), lb = b.split('\n');
  let i = 0;
  while (i < la.length && i < lb.length && la[i] === lb[i]) i++;
  const depth = (/** @type {string} */ l) => l.length - l.trimStart().length;
  const short = (/** @type {string} */ line) => {
    const t = line.trim();
    if (!t.startsWith('<')) return t.length > 60 ? `${t.slice(0, 57)}…"` : t;
    const tag = t.match(/^<([\w-]+)/)?.[1] ?? '?';
    const id = t.match(/ id="([^"]*)"/)?.[1];
    const cls = t.match(/ class="([^"]*)"/)?.[1]?.split(' ').slice(0, 2).join('.');
    return `${tag}${id ? `#${id}` : ''}${cls ? `.${cls}` : ''}`;
  };
  const path = [];
  for (let k = i - 1, d = depth(la[i] ?? lb[i] ?? ''); k >= 0 && d > 0; k--) {
    if (depth(la[k]) < d) ((path.unshift(short(la[k]))), (d = depth(la[k])));
  }
  const clip = (/** @type {string | undefined} */ l) => (l === undefined ? '(end)' : l.trim().length > 240 ? `${l.trim().slice(0, 240)}…` : l.trim());
  return { line: i + 1, path: path.join(' > '), a: clip(la[i]), b: clip(lb[i]), linesA: la.length, linesB: lb.length };
}

/** @typedef {{ name: string, result: 'identical' | 'differs' | 'size' | 'missing-a' | 'missing-b', pixels?: number, share?: number, bbox?: number[] | null, sizeA?: string, sizeB?: string, why?: string, dom?: ReturnType<typeof domDiff> | 'missing', retried?: 'matched' | 'still differs', legacyFlaky?: boolean }} Row */

const diffDir = resolve(outDir, 'diff');
function compareOne(/** @type {string} */ name, /** @type {ReturnType<typeof listShots>} */ A, /** @type {ReturnType<typeof listShots>} */ B) {
  const inA = A.names.has(name), inB = B.names.has(name);
  /** @type {Row} */ let row;
  if (!inA || !inB) {
    row = { name, result: !inA ? 'missing-a' : 'missing-b', why: (!inA ? A.failed[name] : B.failed[name]) ?? (!inA ? A.missing : B.missing) ?? 'no shot' };
  } else {
    const a = readFileSync(resolve(dirA, `${name}.png`)), b = readFileSync(resolve(dirB, `${name}.png`));
    if (a.equals(b)) row = { name, result: 'identical', pixels: 0 };
    else {
      const c = comparePngs(a, b);
      if (c.diff) writeFileSync(resolve(diffDir, `${name}.png`), c.diff);
      row = { name, result: c.sizeA !== c.sizeB ? 'size' : c.pixels ? 'differs' : 'identical', pixels: c.pixels, share: c.pixels / c.total, bbox: c.bbox, sizeA: c.sizeA, sizeB: c.sizeB };
    }
  }
  const da = resolve(dirA, `${name}.dom.txt`), db = resolve(dirB, `${name}.dom.txt`);
  if (existsSync(da) && existsSync(db)) row.dom = domDiff(readFileSync(da, 'utf8'), readFileSync(db, 'utf8'));
  else if (inA && inB) row.dom = 'missing';
  return row;
}

let A = listShots(dirA), B = listShots(dirB);
/** @type {Row[]} */ let rows = [];
try {
  if (run) await shootAll([...(self ? [{ app: 'app-a', dir: dirA }] : []), { app: 'app', dir: dirB }], only, 'shoot');
  A = listShots(dirA);
  B = listShots(dirB);
  const all = [...new Set([...A.names, ...B.names, ...Object.keys(A.failed), ...Object.keys(B.failed)])].filter(picked).sort();
  rmSync(diffDir, { recursive: true, force: true });
  mkdirSync(diffDir, { recursive: true });
  rows = all.map((name) => compareOne(name, A, B));

  for (let round = 1; round <= retries; round++) {
    const again = rows.filter((r) => r.result === 'differs' || r.result === 'size').map((r) => r.name);
    if (!again.length) break;
    if (again.length > MAX_RETRY) {
      console.log(`${again.length} states differ: not shooting them again (more than ${MAX_RETRY})`);
      break;
    }
    console.log(`shooting the ${again.length} state(s) that differ again (round ${round})`);
    const la = resolve(outDir, `app-a-retry${round}`), nb = resolve(outDir, `app-retry${round}`);
    await shootAll([...(self ? [{ app: 'app-a', dir: la }] : []), { app: 'app', dir: nb }], again.join(','), `retry${round}`);
    const legacyDirs = [dirA, ...(self ? Array.from({ length: round }, (_, i) => resolve(outDir, `app-a-retry${i + 1}`)) : [])];
    const nextDirs = [dirB, ...Array.from({ length: round }, (_, i) => resolve(outDir, `app-retry${i + 1}`))];
    for (const r of rows) {
      if (!again.includes(r.name)) continue;
      const matched = legacyDirs.some((da) => nextDirs.some((db) => samePixels(da, db, r.name)));
      r.retried = matched ? 'matched' : 'still differs';
      r.legacyFlaky = self && !samePixels(dirA, la, r.name);
      if (matched) {
        r.result = 'identical';
        rmSync(resolve(diffDir, `${r.name}.png`), { force: true });
      }
    }
  }
} finally {
  await /** @type {{ close(): Promise<void> } | null} */ (served)?.close();
}

const count = (/** @type {Row['result']} */ r) => rows.filter((x) => x.result === r).length;
const bad = rows.filter((r) => r.result !== 'identical');
const domDiffers = rows.filter((r) => r.dom && r.dom !== 'missing').length;
const flaky = rows.filter((r) => r.legacyFlaky);
const secs = Math.round((Date.now() - started) / 1000);
const summary = {
  a: dirA, b: dirB, only: only ?? null, shots: rows.length,
  identical: count('identical'), differs: count('differs'), size: count('size'), missingA: count('missing-a'), missingB: count('missing-b'),
  domDiffers, matchedOnRetry: rows.filter((r) => r.retried === 'matched').length, legacyFlaky: flaky.map((r) => r.name), secs, shootSecs,
};
writeFileSync(resolve(outDir, 'parity.json'), JSON.stringify({ ...summary, rows }, null, 1));

const fmtBox = (/** @type {number[] | null | undefined} */ b) => (b ? `${b[2]}x${b[3]} at ${b[0]},${b[1]}` : '');
const cell = (/** @type {string} */ s) => s.replace(/\|/g, '\\|').replace(/\n/g, ' ');
const domText = (/** @type {Row} */ r) =>
  r.result.startsWith('missing') ? '' : !r.dom ? 'same' : r.dom === 'missing' ? '(no dump)' : `line ${r.dom.line} in \`${r.dom.path || 'body'}\`: A \`${r.dom.a}\` / B \`${r.dom.b}\``;
const md = [
  '# Parity', '', `A: \`${dirA}\`  `, `B: \`${dirB}\`${only ? `  \nonly: \`${only}\`` : ''}`, '',
  `**${summary.identical} / ${summary.shots} identical**${summary.matchedOnRetry ? ` (${summary.matchedOnRetry} on a second shot)` : ''}; ${summary.differs} differ, ` +
    `${summary.size} differ in size, ${summary.missingA} missing in A, ${summary.missingB} missing in B. DOM differs in ${domDiffers}. ` +
    `${secs} s${Object.keys(shootSecs).length ? ` (shoots: ${Object.entries(shootSecs).map(([k, v]) => `${k} ${v} s`).join(', ')})` : ''}.`, '',
];
if (A.missing) md.push(`Every state missing in A: ${A.missing}`, '');
if (B.missing) md.push(`Every state missing in B: ${B.missing}`, '');
const listed = bad.filter((r) => !(r.result === 'missing-a' && A.missing) && !(r.result === 'missing-b' && B.missing));
if (listed.length) {
  md.push('| shot | result | pixels | box | first DOM difference |', '|---|---|---:|---|---|');
  for (const r of listed) {
    const res = (r.result === 'size' ? `size ${r.sizeA} vs ${r.sizeB}` : r.result.startsWith('missing') ? `${r.result}: ${r.why}` : 'differs') + (r.legacyFlaky ? ' (A differs from itself too)' : '');
    const px = r.pixels ? `${r.pixels} (${((r.share ?? 0) * 100).toFixed(2)}%)` : '';
    md.push(`| ${r.pixels ? `[${r.name}](diff/${r.name}.png)` : r.name} | ${cell(res)} | ${px} | ${fmtBox(r.bbox)} | ${cell(domText(r))} |`);
  }
  md.push('');
}
if (flaky.length) md.push(`A's shots that differ between two shoots (timing residue): ${flaky.map((r) => r.name).join(', ')}`, '');
const domOnly = rows.filter((r) => r.result === 'identical' && r.dom && r.dom !== 'missing');
if (domOnly.length) md.push('Identical pixels, different DOM:', '', ...domOnly.map((r) => `- ${r.name}: ${cell(domText(r))}`), '');
writeFileSync(resolve(outDir, 'parity.md'), md.join('\n'));

if (A.missing) console.log(`  every state missing in ${basename(dirA)}: ${A.missing}`);
if (B.missing) console.log(`  every state missing in ${basename(dirB)}: ${B.missing}`);
for (const r of listed.slice(0, 40)) {
  const what = r.result.startsWith('missing') ? `${r.result} (${r.why})` : r.result === 'size' ? `size ${r.sizeA} vs ${r.sizeB}, ${r.pixels} px` : `${r.pixels} px in ${fmtBox(r.bbox)}`;
  const dom = r.dom && r.dom !== 'missing' ? `\n    DOM line ${r.dom.line} ${r.dom.path}\n      A ${r.dom.a}\n      B ${r.dom.b}` : '';
  console.log(`  ${r.name}: ${what}${r.legacyFlaky ? ' (A differs from itself too)' : ''}${dom}`);
}
if (listed.length > 40) console.log(`  … and ${listed.length - 40} more`);
console.log(
  `parity: ${summary.identical}/${summary.shots} identical${summary.matchedOnRetry ? ` (${summary.matchedOnRetry} on a second shot)` : ''}, ${summary.differs} differ, ${summary.size} size, ` +
    `${summary.missingA} missing in ${basename(dirA)}, ${summary.missingB} missing in ${basename(dirB)}; DOM differs in ${domDiffers} (${secs} s) -> ${resolve(outDir, 'parity.md')}`,
);
if (bad.length) process.exitCode = 1;
