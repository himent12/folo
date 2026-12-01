import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { Model, TrainConfig } from '$lib/api/types';
import { cliServerUrl, quote, serverCommand, trainCommand, weightsRef } from './trainCli';

const base: TrainConfig = {
  name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640,
  device: 'auto', optimizer: 'auto', lr0: 0.01, weights: null,
  augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
  seed: 0,
};
const model = (extra: Partial<Model> = {}) => ({ id: 'm_d849e303', name: 'fasteners-n-best', arch: 'folo-n', ...extra }) as Model;
const ft = (extra: Partial<TrainConfig> = {}): TrainConfig => ({ ...base, name: 'fasteners-n-2', arch: 'folo-n', epochs: 15, weights: 'm_d849e303', ...extra });

/** PowerShell word splitting mirroring `crates/folo-cli/tests/studio_cli.rs`. */
function split(line: string): string[] {
  const out: string[] = [];
  const re = /['‘’‚‛]((?:[^'‘’‚‛]|['‘’‚‛]{2})*)['‘’‚‛]|(\S+)/g;
  for (let m = re.exec(line); m; m = re.exec(line)) out.push(m[1] !== undefined ? m[1].replace(/(['‘’‚‛])['‘’‚‛]/g, '$1') : m[2]!);
  return out;
}

describe('trainCommand (DOGFOOD-3 S1)', () => {
  it('handles fine-tuning paths, placeholders, published weights, and scratch defaults', () => {
    const c = trainCommand(ft({ amp: true }), 'D:/folo-dogfood3/fasteners', model({ path: 'D:/folo/models/fasteners-n-best.folo' }));
    expect(c.line).toBe('folo train --data D:/folo-dogfood3/fasteners --weights D:/folo/models/fasteners-n-best.folo --epochs 15 --batch 16 --imgsz 640 --amp --head o2m --name fasteners-n-2');
    expect(c.argv).not.toContain('--model');
    expect(c.placeholder).toBeNull();

    const ph = trainCommand(ft(), 'D:/fasteners', model());
    expect(ph.line).toContain('--weights <path to fasteners-n-best.folo>');
    expect(ph.line).not.toContain('m_d849e303');
    expect(ph.placeholder).toBe('fasteners-n-best.folo');
    expect(weightsRef('m_x', undefined)).toEqual({ kind: 'placeholder', value: '<path to m_x.folo>', file: 'm_x.folo' });

    const coco = model({ id: 'folo-n-coco', name: 'folo-n-coco', source: 'published', about: 'folo-n trained on COCO' });
    const pub = trainCommand(ft({ weights: 'folo-n-coco' }), 'D:/fasteners', coco);
    expect(pub.line).toBe('folo train --data D:/fasteners --weights folo-n-coco --epochs 15 --batch 16 --imgsz 640 --head o2m --name fasteners-n-2');
    expect(pub.placeholder).toBeNull();
    expect(weightsRef('folo-n-coco', { ...coco, path: 'C:/Users/me/.folo/weights/folo-n-coco.folo' })).toEqual({ kind: 'path', value: 'folo-n-coco' });

    expect(trainCommand(base, 'D:/fasteners').line).toBe('folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s');
  });

  it('carries non-default TrainConfig settings, PowerShell quoting, dash-prefixed values, serverCommand, and autoBatch', () => {
    const custom = trainCommand(
      { ...base, device: 'gpu:1', optimizer: 'adamw', lr0: 0.002, head: 'o2o', seed: 7, augment: { mosaic: 0.5, mixup: 0.1, hsv: [0, 0.5, 0.3], fliplr: 0, scale: 0.25, translate: 0.2, close_mosaic: 5 } },
      'D:/fasteners',
    );
    expect(custom.parts.slice(6)).toEqual([
      '--device gpu:1', '--optimizer adamw', '--lr0 0.002', '--head o2o', '--mosaic 0.5', '--mixup 0.1',
      '--hsv 0 0.5 0.3', '--fliplr 0', '--scale 0.25', '--translate 0.2', '--close-mosaic 5', '--seed 7', '--name fasteners-s',
    ]);

    expect([
      quote('D:/data/fasteners'), quote('D:\\data\\fasteners'), quote('D:/my data/fasteners'),
      quote("D:/O'Brien/data"), quote('D:/O’Brien’s/data'),
    ]).toEqual(['D:/data/fasteners', 'D:\\data\\fasteners', "'D:/my data/fasteners'", "'D:/O''Brien/data'", "'D:/O’’Brien’’s/data'"]);
    for (const w of ['a,b', '@x', '$x', '#x', 'a`b', '(x)', 'a;b', '--%']) expect(quote(w)).toBe(`'${w}'`);

    const spaced = trainCommand(base, 'C:/Users/me/My Datasets/fasteners');
    expect(split(spaced.line).slice(1)).toEqual(spaced.argv);

    const apos = trainCommand(ft({ name: "Bob's fasteners" }), "D:/O'Brien/data", model({ path: "D:/models/O'Brien's best.folo" }));
    expect(apos.line).toBe("folo train --data 'D:/O''Brien/data' --weights 'D:/models/O''Brien''s best.folo' --epochs 15 --batch 16 --imgsz 640 --head o2m --name 'Bob''s fasteners'");
    expect(split(apos.line).slice(1)).toEqual(apos.argv);
    expect(apos.argv).toContain("D:/O'Brien/data");

    const dash = trainCommand({ ...base, name: '--amp' }, 'D:/fasteners');
    expect(dash.argv).toContain('--name=--amp');
    expect(dash.argv).not.toContain('--amp');
    expect(dash.line).toBe('folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name=--amp');
    const dashSpaced = trainCommand({ ...base, name: '-my run' }, 'D:/fasteners');
    expect(dashSpaced.argv.at(-1)).toBe('--name=-my run');
    expect(split(dashSpaced.line).slice(1)).toEqual(dashSpaced.argv);

    expect([serverCommand({ cli: 'folo train --data x' }), serverCommand({}), serverCommand(null)]).toEqual(['folo train --data x', null, null]);

    const ab = trainCommand(base, 'D:/fasteners', undefined, { autoBatch: true });
    expect([ab.argv.slice(-2), ab.parts.at(-1), split(ab.line).slice(1)]).toEqual([['--set', 'auto_batch=true'], '--set auto_batch=true', ab.argv]);
  });

  it('emits cloud flags, --max-preempt-retries, and --server while omitting conflicting local flags', () => {
    const cloudCfg: TrainConfig = { ...base, device: 'gpu:0', compute: { connection_id: 'cc_4d2a', offer_id: 'NVIDIA GeForce RTX 4090@secure', max_hours: 8, disk_gb: 60 } };
    const custom = trainCommand(cloudCfg, 'D:/fasteners', undefined, { autoBatch: true, maxPreemptRetries: 5 });
    expect(custom.argv).not.toContain('--device');
    expect(custom.argv).not.toContain('--set');
    expect(custom.line).toBe("folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s --cloud cc_4d2a --offer 'NVIDIA GeForce RTX 4090@secure' --max-hours 8 --disk-gb 60 --max-preempt-retries 5");
    expect(split(custom.line).slice(1)).toEqual(custom.argv);

    const defaultCfg: TrainConfig = { ...base, compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0', max_hours: 12 } };
    expect(trainCommand(defaultCfg, 'D:/fasteners', undefined, { maxPreemptRetries: 3 }).line).toBe('folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s --cloud cc_4d2a --offer gpu:0');
    const disabled = trainCommand(defaultCfg, 'D:/fasteners', undefined, { maxPreemptRetries: 0 });
    expect(disabled.line).toContain('--max-preempt-retries 0');
    expect(split(disabled.line).slice(1)).toEqual(disabled.argv);
    expect(trainCommand(defaultCfg, 'D:/fasteners', undefined, { maxPreemptRetries: 21 }).argv).not.toContain('--max-preempt-retries');
    expect(trainCommand({ ...base, compute: { connection_id: '', offer_id: 'gpu:0' } }, 'D:/fasteners').argv).not.toContain('--cloud');

    const cloudFt = trainCommand(
      { ...ft({ weights: 'm_saved42' }), compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0' } },
      'D:/fasteners',
      model({ id: 'm_saved42', path: 'D:/folo/models/saved.folo', source: 'run' }),
      { serverUrl: 'http://gpu-box:7878' },
    );
    expect([cloudFt.placeholder, cloudFt.argv[cloudFt.argv.indexOf('--weights') + 1]]).toEqual([null, 'm_saved42']);
    expect(cloudFt.line).not.toContain('saved.folo');
    expect(cloudFt.line).toContain('--server http://gpu-box:7878');
    expect(split(cloudFt.line).slice(1)).toEqual(cloudFt.argv);

    const cloudFtNoPath = trainCommand(
      { ...ft({ weights: 'm_imported' }), compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0' } },
      'D:/fasteners',
      model({ id: 'm_imported', path: undefined }),
    );
    expect([cloudFtNoPath.placeholder, cloudFtNoPath.argv[cloudFtNoPath.argv.indexOf('--weights') + 1]]).toEqual([null, 'm_imported']);

    expect([
      cliServerUrl('http://gpu-box:7878/', 'mock', 'http://localhost:3000'),
      cliServerUrl('https://büro.example/équipe/', 'mock', 'http://localhost:3000'),
      cliServerUrl('', 'live', 'https://studio.example.com/'),
      cliServerUrl('', 'mock', 'http://localhost:3000'),
    ]).toEqual(['http://gpu-box:7878', 'https://xn--bro-hoa.example/%C3%A9quipe', 'https://studio.example.com', null]);
  });
});

// Shared fixture verified by `crates/folo-cli/tests/studio_cli.rs` with the real clap parser.
const FIXTURE = new URL('./trainCli.fixtures.json', import.meta.url);
const withPath = model({ path: 'D:/folo/data/models/fasteners-n-best.folo' });
const cases: { name: string; config: TrainConfig; data: string; model?: Model }[] = [
  { name: 'from scratch', config: base, data: 'D:/folo-dogfood3/fasteners' },
  { name: 'fine-tune from a path', config: ft(), data: 'D:/folo-dogfood3/fasteners', model: withPath },
  { name: 'fine-tune, mixed precision, end to end', config: ft({ amp: true, head: 'o2o', device: 'gpu:0' }), data: 'D:/folo-dogfood3/fasteners', model: withPath },
  { name: 'mixed precision', config: { ...base, amp: true }, data: 'D:/fasteners' },
  { name: 'end to end', config: { ...base, head: 'o2o' }, data: 'D:/fasteners' },
  { name: 'device auto', config: { ...base, device: 'auto' }, data: 'D:/fasteners' },
  { name: 'device cpu', config: { ...base, device: 'cpu' }, data: 'D:/fasteners' },
  { name: 'device gpu:0', config: { ...base, device: 'gpu:0' }, data: 'D:/fasteners' },
  { name: 'device gpu:1', config: { ...base, device: 'gpu:1' }, data: 'D:/fasteners' },
  { name: 'adamw at a custom lr0', config: { ...base, optimizer: 'adamw', lr0: 0.002 }, data: 'D:/fasteners' },
  { name: 'sgd at a custom lr0', config: { ...base, optimizer: 'sgd', lr0: 0.05 }, data: 'D:/fasteners' },
  { name: 'augmentation and seed', config: { ...base, arch: 'folo-m', batch: 8, imgsz: 960, epochs: 300, seed: 42, augment: { mosaic: 0.5, mixup: 0.1, hsv: [0, 0.5, 0.3], fliplr: 0, scale: 0.25, translate: 0.2, close_mosaic: 0 } }, data: 'D:/fasteners' },
  { name: 'a dataset path with spaces', config: { ...base, arch: 'folo-n' }, data: 'C:/Users/me/My Datasets/fasteners' },
  { name: 'a Windows path', config: { ...base, arch: 'folo-l' }, data: 'D:\\data\\shapes' },
  { name: 'an apostrophe in the dataset path and the name', config: { ...base, name: "Bob's fasteners" }, data: "D:/O'Brien/data" },
  { name: 'a name that starts with a dash', config: { ...base, name: '--amp' }, data: 'D:/fasteners' },
  { name: 'an apostrophe in the weights path', config: ft(), data: 'D:/fasteners', model: model({ path: "C:/Users/O'Brien/FOLO models/fasteners-n-best.folo" }) },
  { name: 'fine-tune from published weights', config: ft({ weights: 'folo-n-coco' }), data: 'D:/folo-dogfood3/fasteners', model: model({ id: 'folo-n-coco', name: 'folo-n-coco', source: 'published' }) },
];

describe('the CLI fixture (crates/folo-cli/tests/studio_cli.rs)', () => {
  it('is up to date (rewritten when it is not: commit it)', () => {
    const fixture = cases.map(({ name, config, data, model: m }) => {
      const c = trainCommand(config, data, m);
      expect(c.placeholder).toBeNull();
      expect(split(c.line).slice(1)).toEqual(c.argv);
      return {
        name, command: c.line, argv: c.argv,
        expect: {
          data,
          model: config.weights ? null : config.arch,
          weights: config.weights ? (weightsRef(config.weights, m).value ?? null) : null,
          epochs: config.epochs, batch: config.batch, imgsz: config.imgsz, device: config.device,
          optimizer: config.optimizer, lr0: config.lr0, amp: !!config.amp,
          head: config.head === 'o2o' ? 'o2o' : config.weights ? 'o2m' : null,
          mosaic: config.augment.mosaic, mixup: config.augment.mixup, hsv: config.augment.hsv,
          fliplr: config.augment.fliplr, scale: config.augment.scale, translate: config.augment.translate,
          close_mosaic: config.augment.close_mosaic, seed: config.seed, name: config.name,
        },
      };
    });
    const text = `${JSON.stringify(fixture, null, 2)}\n`;
    let committed = '';
    try { committed = readFileSync(FIXTURE, 'utf8'); } catch { /* first run */ }
    if (committed !== text) writeFileSync(FIXTURE, text);
    expect(committed, 'trainCli.fixtures.json was out of date and has been rewritten: commit it').toBe(text);
  });
});
