// fw on the js-framework-benchmark operations, in headless Chrome (playwright-core), production build.
//   node framework/bench/run.mjs [--no-build] [--runs 15]
import { execFileSync } from 'node:child_process';
import { createReadStream, existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const here = fileURLToPath(new URL('.', import.meta.url));
const web = join(here, '..', '..');
const dist = join(here, 'dist');
const RUNS = process.argv.includes('--runs') ? Number(process.argv[process.argv.indexOf('--runs') + 1]) : 15;
const WARMUP = 3;
const REPEAT = 400;

if (!process.argv.includes('--no-build')) {
  execFileSync(process.execPath, [join(web, 'node_modules', 'vite', 'bin', 'vite.js'), 'build', '-c', join(here, 'vite.config.ts'), '--logLevel', 'warn'], { cwd: web, stdio: 'inherit' });
}

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
const server = createServer((req, res) => {
  const path = normalize(join(dist, decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname)));
  if (!path.startsWith(dist) || !existsSync(path)) return void res.writeHead(404).end();
  res.writeHead(200, { 'content-type': MIME[extname(path)] ?? 'application/octet-stream' });
  createReadStream(path).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--js-flags=--expose-gc'] }).catch(() => chromium.launch({ headless: true }));

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

async function withPage(setup, fn) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  try {
    const p = await context.newPage();
    await p.goto(`${origin}/framework/bench/fw.html`);
    await p.waitForFunction(() => window.bench !== undefined);
    for (const [n, x] of setup) await p.evaluate(([op, arg]) => (window.bench[op](arg), document.body.offsetHeight), [n, x]);
    return await fn(p, context);
  } finally {
    await context.close();
  }
}

const OPS = [
  ['create 1,000 rows', [], ['run']],
  ['replace all 1,000 rows', [['run']], ['run']],
  ['update every 10th row (1k)', [['run']], ['update']],
  ['select row', [['run']], ['select', 5]],
  ['swap rows', [['run']], ['swapRows']],
  ['remove row', [['run']], ['remove', 10]],
  ['create 10,000 rows', [], ['runLots']],
  ['append 1,000 rows (to 1k)', [['run']], ['add']],
  ['clear 1,000 rows', [['run']], ['clear']],
  ['clear 10,000 rows', [['runLots']], ['clear']],
];

const rows = [];
for (const [name, setup, op] of OPS) {
  const times = [];
  for (let i = 0; i < WARMUP + RUNS; i++) {
    const ms = await withPage(setup, async (p) => {
      await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0))));
      return p.evaluate(([n, x]) => {
        const t0 = performance.now();
        window.bench[n](x);
        const t1 = performance.now();
        void document.body.offsetHeight;
        return [t1 - t0, performance.now() - t0];
      }, op);
    });
    if (i >= WARMUP) times.push(ms);
  }
  const r = [median(times.map((t) => t[1])), median(times.map((t) => t[0]))];
  rows.push([name, r]);
  console.log(`${name.padEnd(28)} ${r[0].toFixed(2).padStart(8)} ms   (script ${r[1].toFixed(2)})`);
}

const repeated = [];
for (const [name, op] of [['swap rows', ['swapRows']], ['select row', ['select', -1]], ['update every 10th row', ['update']], ['remove row', ['remove', 10]]]) {
  const all = [];
  for (let k = 0; k < 6; k++) {
    all.push(
      await withPage([], (p) =>
        p.evaluate(
          ([[n, x], times]) => {
            const arg = (i) => (x === -1 ? i % 1000 : x);
            const run = (layout) => {
              window.bench.run();
              void document.body.offsetHeight;
              const t0 = performance.now();
              for (let i = 0; i < times; i++) {
                window.bench[n](arg(i));
                if (layout) void document.body.offsetHeight;
              }
              return (performance.now() - t0) / times;
            };
            return [run(false), run(true)];
          },
          [op, REPEAT],
        ),
      ),
    );
  }
  const r = [median(all.map((x) => x[0])), median(all.map((x) => x[1]))];
  repeated.push([name, r]);
  console.log(`${name.padEnd(28)} x${REPEAT}: script ${r[0].toFixed(3)} ms; +layout ${r[1].toFixed(3)} ms`);
}

const memory = [];
for (const [name, setup] of [
  ['ready (empty table)', []],
  ['1,000 rows', [['run']]],
  ['10,000 rows', [['runLots']]],
  ['1,000 rows created and cleared 5x', Array.from({ length: 5 }, () => [['run'], ['clear']]).flat()],
]) {
  const f = median(
    await Promise.all(
      [0, 1, 2].map(() =>
        withPage(setup, async (p, ctx) => {
          const cdp = await ctx.newCDPSession(p);
          await cdp.send('HeapProfiler.collectGarbage');
          await cdp.send('HeapProfiler.collectGarbage');
          return (await cdp.send('Runtime.getHeapUsage')).usedSize / 1024 / 1024;
        }),
      ),
    ),
  );
  memory.push([name, f]);
  console.log(`heap ${name.padEnd(34)} ${f.toFixed(2).padStart(6)} MB`);
}

await browser.close();
server.close();

const printTable = (head, list, fmt) => {
  console.log(`\n${head}`);
  for (const [n, v] of list) console.log(`| ${n} | ${fmt(v)} |`);
};
printTable(`| operation (median of ${RUNS}, ms) | total | script |\n|---|---:|---:|`, rows, (f) => `${f[0].toFixed(2)} | ${f[1].toFixed(2)}`);
printTable(`| JS heap after GC (MB) | fw |\n|---|---:|`, memory, (f) => f.toFixed(2));
printTable(`| small operation, mean of ${REPEAT} on 1k rows (ms) | script | + layout |\n|---|---:|---:|`, repeated, (f) => `${f[0].toFixed(3)} | ${f[1].toFixed(3)}`);
