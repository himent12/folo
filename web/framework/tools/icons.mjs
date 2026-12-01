// Checks or updates vendored lucide icons in framework/icons/lucide.json for every `$icons/<name>` import.
//   node framework/tools/icons.mjs        check (exit 1 if any imported icon is missing)
//   node framework/tools/icons.mjs --add  vendor missing icons and drop unused ones from `lucide@LUCIDE`
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const LUCIDE = '1.70.0';
const web = fileURLToPath(new URL('../..', import.meta.url));
const file = resolve(web, 'framework/icons/lucide.json');

function imported() {
  const set = new Set();
  const walk = (d) => {
    for (const name of readdirSync(d)) {
      const p = join(d, name);
      if (statSync(p).isDirectory()) {
        if (name !== 'node_modules' && !name.startsWith('dist')) walk(p);
      } else if (/\.(tsx?|mjs)$/.test(name)) for (const m of readFileSync(p, 'utf8').matchAll(/['"]\$icons\/([a-z0-9-]+)['"]/g)) set.add(m[1]);
    }
  };
  walk(resolve(web, 'src'));
  walk(resolve(web, 'framework'));
  return [...set].sort();
}

const vendored = JSON.parse(readFileSync(file, 'utf8'));
const wanted = imported();
const missing = wanted.filter((n) => !(n in vendored));
const unused = Object.keys(vendored).filter((n) => !wanted.includes(n));

if (!process.argv.includes('--add')) {
  if (missing.length) {
    console.error(`icons imported but not vendored: ${missing.join(', ')}\nrun: node framework/tools/icons.mjs --add`);
    process.exit(1);
  }
  console.log(`${wanted.length} icons, all vendored${unused.length ? ` (${unused.length} vendored and unused: ${unused.join(', ')})` : ''}`);
  process.exit(0);
}

const out = Object.fromEntries(wanted.filter((n) => n in vendored).map((n) => [n, vendored[n]]));
if (missing.length) {
  const tmp = mkdtempSync(join(tmpdir(), 'lucide-'));
  try {
    execFileSync('npm', ['pack', `lucide@${LUCIDE}`, '--silent'], { cwd: tmp, shell: process.platform === 'win32' });
    execFileSync('tar', ['-xzf', `lucide-${LUCIDE}.tgz`], { cwd: tmp });
    const pkg = join(tmp, 'package/dist/esm');
    const aliases = new Map();
    for (const m of readFileSync(join(pkg, 'iconsAndAliases.mjs'), 'utf8').matchAll(/export \{([^}]*)\} from '\.\/icons\/([\w-]+)\.mjs';/g)) {
      for (const part of m[1].split(',')) {
        const as = part.trim().match(/as (\w+)$/);
        if (as) aliases.set(as[1], m[2]);
      }
    }
    const pascal = (k) => k.split('-').map((p) => p[0].toUpperCase() + p.slice(1)).join('');
    for (const n of missing) {
      const canonical = aliases.get(pascal(n));
      if (!canonical) throw new Error(`no lucide icon "${n}" in lucide ${LUCIDE}`);
      const lit = readFileSync(join(pkg, `icons/${canonical}.mjs`), 'utf8').match(/const \w+ = (\[[\s\S]*?\]);\n/)?.[1];
      if (!lit) throw new Error(`no icon data in lucide's icons/${canonical}.mjs`);
      out[n] = { name: canonical, size: 24, node: new Function(`return ${lit}`)() };
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}
const sorted = Object.fromEntries(Object.keys(out).sort().map((k) => [k, out[k]]));
writeFileSync(file, JSON.stringify(sorted, null, 1) + '\n');
console.log(`${Object.keys(sorted).length} icons vendored (${missing.length} added, ${unused.length} dropped)`);
