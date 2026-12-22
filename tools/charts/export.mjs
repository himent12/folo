// Convert a saved Studio leaderboard or folo bench show --json into a standalone figure.
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { leaderboard } from './leaderboard.mjs';

const usage = 'Usage: node tools/charts/export.mjs INPUT.json OUTPUT.svg [--dark] [--narrow]';
try {
  const {
    positionals: [source, output, ...extra],
    values,
  } = parseArgs({
    allowPositionals: true,
    options: { dark: { type: 'boolean' }, narrow: { type: 'boolean' }, help: { type: 'boolean', short: 'h' } },
  });
  if (values.help) {
    console.log(usage);
  } else {
    if (!source || !output?.endsWith('.svg') || extra.length) throw new Error(usage);
    const raw = readFileSync(source);
    // Windows PowerShell 5.1 uses UTF-16LE for native command redirection.
    const json = raw.toString(raw[0] === 0xff && raw[1] === 0xfe ? 'utf16le' : 'utf8').replace(/^\uFEFF/, '');
    const result = leaderboard(JSON.parse(json), { mode: values.dark ? 'dark' : 'light', narrow: values.narrow });
    writeFileSync(output, result.svg, { flag: 'wx' });
    console.log(`Charted ${result.scope} in ${output}`);
  }
} catch (error) {
  console.error(error.code === 'EEXIST' ? 'Output already exists. Choose another .svg filename.' : error.message);
  process.exitCode = 1;
}
