// Compiler test suite: JSX templates/expressions/source maps, Svelte 5 CSS scoping, and fw Vite plugin hooks.
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { SourceMapConsumer } from 'source-map-js';
import { fw, scopeCss, transformJsx } from './index';

const compile = (src: string, scope?: string) => transformJsx(src, 'x.tsx', { scope }).code;
const templates = (code: string) => [...code.matchAll(/_\$template\(("(?:[^"\\]|\\.)*")/g)].map((m) => JSON.parse(m[1]!) as string);
const normCss = (s: string) => s.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\s+/g, ' ').replace(/\s*([>+~,()])\s*/g, '$1').trim();
const hasAll = (code: string, parts: (string | RegExp)[]) => { for (const p of parts) typeof p === 'string' ? expect(code).toContain(p) : expect(code).toMatch(p); };

describe('JSX templates & markup', () => {
  it('hoists static HTML with scope class, merges text runs, follows JSX whitespace/entities, handles SVG, and rejects invalid nesting', () => {
    const scoped = compile("import { css } from 'fw'; css`.a{}`; const x = <div class=\"a\" id={id()}><span>hi</span>{n()}</div>;", 'fw-s');
    expect(templates(scoped)).toEqual(['<div class="a fw-s"><span class="fw-s">hi</span></div>']);
    hasAll(scoped, ['_$attr(', '_$insert(']);
    expect(scoped).not.toContain('css`');

    for (const [src, want] of [
      ['const x = <div class="a"><i /></div>;', ['<div class="a"><i></i></div>']],
      ['const x = <p>{a()}{b()}</p>;', ['<p> </p>']],
      ['const x = <p><b />{a()}</p>;', ['<p><b></b></p>']],
      ['const x = <p>a{c() ? <b /> : null}c</p>;', ['<p>a<!>c</p>', '<b></b>']],
      [`const x = <p>\n      a   b\n      <b>c</b> <i>d</i>\n      {' '}e{"&"}{1}\n    </p>;`, ['<p>a   b<b>c</b> <i>d</i> e&amp;1</p>']],
      ['const x = <p title="a &amp; &quot;b&quot;">&lt;x&gt; &nbsp;</p>;', ['<p title="a &amp; &quot;b&quot;">&lt;x&gt; \u00a0</p>']],
    ] as [string, string[]][]) expect(templates(compile(src))).toEqual(want);

    const runCode = compile('const x = <p>Epoch {a()}/{b}</p>;');
    expect(templates(runCode)).toEqual(['<p> </p>']);
    expect(runCode).toContain('_$run(_el$2, ["Epoch ", () => (a()), "/", () => (b)]);');
    expect(compile('const x = <>Save {n()}</>;')).toContain('_$runNode(["Save ", () => (n())])');
    hasAll(compile('const x = <svg>{a() ? <path d="M0" /> : <line />}</svg>; const y = <g><circle /></g>;'), [
      '_$template("<path d=\\"M0\\"></path>", 1)', '_$template("<g><circle></circle></g>", 1)', '_$template("<svg></svg>")',
    ]);
    for (const [src, err] of [
      ['const x = <p>&bogus;</p>;', /unknown HTML entity/],
      ['const x = <table><tr /></table>;', /tbody/],
      ['const x = <p><div /></p>;', /inside <p>/],
    ] as [string, RegExp][]) expect(() => compile(src)).toThrow(err);
  });

  it('deduplicates identical templates per module while keeping HTML and SVG templates distinct', () => {
    const code = compile('const a = <span>{x()}</span>; const b = <span>{y()}</span>; const c = <a href="#">x</a>; const d = <svg>{ok() ? <a href="#">x</a> : null}</svg>;');
    expect(templates(code)).toEqual(['<span></span>', '<a href="#">x</a>', '<svg></svg>', '<a href="#">x</a>']);
    expect([code.match(/const _tmpl\$\d+ = /g)?.length, code.match(/_tmpl\$1\(\)/g)?.length]).toEqual([4, 2]);
    hasAll(code, ['_$template("<a href=\\"#\\">x</a>");', '_$template("<a href=\\"#\\">x</a>", 1);']);
  });
});

describe('JSX expressions, components, directives & source maps', () => {
  it('memoizes conditionals/&&, delegates events, compiles components/spreads/bind/propMemo/propJsx', () => {
    const cond = compile('const x = <div>{a() ? <b /> : c() ? "x" : null}{flag ? 1 : 2}{ok() && <i />}</div>;');
    expect([cond.match(/_\$cond\(/g)?.length, cond.includes('(flag ? 1 : 2)')]).toEqual([3, true]);
    expect(compile('const x = <div>{a() && (b() ? <b /> : <i />)}{c() ? (d() && <span />) : null}</div>;').match(/_\$cond\(/g)?.length).toBe(4);
    hasAll(compile('const x = <div>{n && <i />}{m && label()}</div>;'), [/\(\(n\) \? _tmpl\$\d+\(\) : null\)/, '((m) ? (label()) : null)']);
    hasAll(compile('const x = <div onclick={f} onscroll={g} onkeydowncapture={h} />;'), ['.$$click = (f)', '"scroll", (g)', '"keydown", (h), true', '_$delegateEvents(["click"])']);
    hasAll(compile('const x = <C a="s" b={1} c={d()} e={<i />}>{(v) => v}</C>; const y = <C>text</C>; const z = <C><b /></C>;'), [
      'a: "s"', 'b: (1)', 'get c() { return _$propMemo(this, "c", () => (d())); }', 'get e() { return _$propJsx(this, "e", () => (_tmpl$',
      'children: ((v) => v)', 'children: "text"', /children: \(\) => \(_tmpl\$\d\(\)\)/,
    ]);
    expect(compile('const x = <C a={1} {...rest} bind:open={o} b={b()} {...more()} />;')).toContain(
      '_$mergeProps({ a: (1) }, (rest), _$bound("open", (o)), { get b() { return _$propMemo(this, "b", () => (b())); } }, _$derive(() => (more())))',
    );
    hasAll(compile('const x = <C a={p.x} b={p.y ? null : p.z} c={`${p.w}px`} d={`${n}`} e={f(1)} f={<i />} />;'), [
      'get a() { return (p.x); }', 'get b() { return _$propMemo(this, "b"', 'get c() { return (`${p.w}px`); }', 'd: (`${n}`)',
      'get e() { return _$propMemo(this, "e"', /get f\(\) \{ return _\$propJsx\(this, "f", \(\) => \(_tmpl/,
    ]);
    const condJsx = compile('const x = <C a={flag() ? <b /> : null} b={() => <b />} />;');
    hasAll(condJsx, ['get a() { return _$propJsx(this, "a"', 'b: (() =>']);
    expect(condJsx).not.toContain('propJsx(this, "b"');
  });

  it('compiles attributes, DOM properties, styles, directives, inline fast paths, css escapes, and source maps', () => {
    const bools = compile('const x = <input spellcheck={false} aria-hidden={true} disabled={false} readonly={true} data-x />;');
    expect(templates(bools)).toEqual(['<input data-x>']);
    hasAll(bools, ['_$setAttribute(_el$1, "spellcheck", false)', '_$setAttribute(_el$1, "aria-hidden", true)', '_el$1.readOnly = (true);', '_el$1.disabled = (false);']);

    const propsOnly = compile('const x = <div><input indeterminate={true} /><video muted /><input defaultValue="d" /><option value={1} /><option value="a" /></div>;');
    expect(templates(propsOnly)).toEqual(['<div><input><video></video><input><option></option><option value="a"></option></div>']);
    hasAll(propsOnly, [/_el\$\d+\.indeterminate = \(true\);/, /_el\$\d+\.muted = true;/, /_el\$\d+\.defaultValue = "d";/, /_\$setValue\(_el\$\d+, \(1\)\);/]);

    expect(compile('const x = <div style:top={t()} style={s()} />;')).toMatch(/_\$bindStyle\(_el\$1, _v\$\d+, \(\) => \(\{ "top": _v\$\d+\(\) \}\)\)/);
    const staticStyleDir = compile('const x = <div style="color: red" style:top={t()} style:left="1px" />;');
    expect(templates(staticStyleDir)).toEqual(['<div></div>']);
    expect(staticStyleDir).toMatch(/_\$bindStyle\(_el\$1, "color: red", \(\) => \(\{ "top": _v\$\d+\(\), "left": "1px" \}\)\)/);
    expect(templates(compile('const x = <div style="color: red" />;'))).toEqual(['<div style="color: red"></div>']);

    hasAll(compile('const x = <div class:on={a()} style:top={t()} use:tip={p()} transition:fly={{ y: 8 }} ref={r} bind:value={v} />;'), [
      '_$toggleClass(_el$1, "on", () => (a()))', '_$styleProp(_el$1, "top", () => (t()))', '_$use(_el$1, tip, () => (p()))',
      '_$transition(_el$1, fly, () => ({ y: 8 }), 3)', '_$ref(_el$1, (r))', '_$bindValue(_el$1, (v))',
    ]);
    for (const k of ['toString', 'constructor']) expect(() => compile(`const x = <input bind:${k}={v} />;`)).toThrow(`bind:${k} is not supported`);

    const staticCode = compile('const x = <div class:on={flag} style:color="red" style:opacity={alpha} style:margin="" style:padding={null} />;');
    hasAll(staticCode, ['_el$1.classList.toggle("on", !!(flag));', '_el$1.style.setProperty("color", "red");', '_$setStyleProp(_el$1, "opacity", (alpha));']);
    for (const absent of ['toggleClass', 'bindStyle', 'styleProp(', '"margin"', '"padding"']) expect(staticCode).not.toContain(absent);

    hasAll(compile('const x = <div class={cls()} class:a class:b={flag} class:c={dyn()} />;'), [/const _v\$\d+ = \(flag\);/, /\{ "a": true, "b": _v\$\d+, "c": _v\$\d+\(\) \}/]);
    const dynStyle = compile('const x = <div style:top={t()} style:left={l()} />;');
    hasAll(dynStyle, ['_$styleProp(_el$1, "top", () => (t()));', '_$styleProp(_el$1, "left", () => (l()));']);
    expect(dynStyle).not.toContain('bindStyle');
    const dupStyle = compile('const x = <div style:Color={a()} style:color={b()} />;');
    expect([dupStyle.includes('_$bindStyle('), dupStyle.includes('_$styleProp(')]).toEqual([true, false]);

    expect(transformJsx("import { css } from 'fw'; css`/* \\`x\\` \\${y} */ .a{content:'\\\\201C'}`;", 'x.tsx', { scope: 's' }).css).toBe("/* `x` ${y} */ .a{content:'\\201C'}");

    const mapOut = transformJsx('const a = 1;\nconst x = <div title={value()}>\n  {other()}\n</div>;\n', 'x.tsx', {});
    const lines = mapOut.code.split('\n'), line = lines.findIndex((l) => l.includes('other()'));
    const pos = new SourceMapConsumer(mapOut.map as never).originalPositionFor({ line: line + 1, column: lines[line]!.indexOf('other()') });
    expect([pos.line, pos.column]).toEqual([3, 3]);
  });
});

describe('CSS scoping (verbatim Svelte 5 output)', () => {
  const cases: [string, string][] = [
    ['.a { color: red }', '.a.svelte-h4sh { color: red }'],
    ['.a .b > c::after {}', '.a.svelte-h4sh .b:where(.svelte-h4sh) > c:where(.svelte-h4sh)::after {}'],
    ['* {}', '.svelte-h4sh {}'], [':hover {}', '.svelte-h4sh:hover {}'], ['.danger :global(svg) {}', '.danger.svelte-h4sh svg {}'],
    [":global([data-theme='light']) .primary {}", "[data-theme='light'] .primary.svelte-h4sh {}"],
    ['div :global.x {}', 'div.svelte-h4sh.x {}'], ['.a :global { .b { c: d } }', '.a.svelte-h4sh { .b { c: d } }'],
    [':global { .x { c: d } }', '.x { c: d }'],
    ['.p { .q { c: d } &:hover { e: f } }', '.p.svelte-h4sh { .q:where(.svelte-h4sh) { c: d } &:hover { e: f } }'],
    [".btn:disabled:not(.ghost, [aria-busy='true']) {}", ".btn.svelte-h4sh:disabled:not(.ghost, [aria-busy='true']) {}"],
    ['.x:has(.y) {}', '.x.svelte-h4sh:has(.y:where(.svelte-h4sh)) {}'],
    ['[role=menuitem].danger:is(:hover, :focus-visible) :global(svg) {}', '[role=menuitem].danger.svelte-h4sh:is(:where(.svelte-h4sh):hover, :where(.svelte-h4sh):focus-visible) svg {}'],
    ['@keyframes in { from { opacity: 0 } } .l { animation: in 1s }', '@keyframes svelte-h4sh-in { from { opacity: 0 } } .l.svelte-h4sh { animation: svelte-h4sh-in 1s }'],
    ['@keyframes -global-spin {} .l { animation: spin 1s }', '@keyframes spin {} .l.svelte-h4sh { animation: spin 1s }'],
    ['@media (max-width: 767px) { :global(.cta-row) .btn { a: b } }', '@media (max-width: 767px) { .cta-row .btn.svelte-h4sh { a: b } }'],
    [':root .x {}', ':root .x.svelte-h4sh {}'],
  ];
  it('matches Svelte 5 selector rewriting across all scoping rules', () => {
    for (const [input, expected] of cases) expect(normCss(scopeCss(input, 'svelte-h4sh'))).toBe(normCss(expected));
  });
});

describe('fw Vite plugin', () => {
  const dir = mkdtempSync(join(tmpdir(), 'fw-plugin-'));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, 'field.ts'), 'export {};');
  writeFileSync(join(dir, 'Field.tsx'), 'export {};');
  const plugin = fw();
  const resolveId = plugin.resolveId as unknown as (this: unknown, id: string, importer: string, options: object) => Promise<unknown>;
  const ctx = (resolved: string) => ({ resolve: async () => ({ id: resolved, external: false }), error: (msg: string) => { throw new Error(msg); } });
  const p = (name: string) => join(dir, name).replace(/\\/g, '/');

  it.runIf(existsSync(join(dir, 'FIELD.TS')))('rejects an import that the disk resolves to a file of another case', async () => {
    await expect(resolveId.call(ctx(p('Field.ts')), './Field', p('x.tsx'), {})).rejects.toThrow(/resolves to field\.ts/);
  });

  it('accepts exact-case imports and emits CSS import after module imports', async () => {
    const target = p('Field.tsx'), file = p('Comp.tsx');
    await expect(resolveId.call(ctx(target), './Field.tsx', p('x.tsx'), {})).resolves.toEqual({ id: target, external: false });
    const out = (plugin.transform as unknown as (code: string, id: string) => { code: string }).call({}, "import Child from './Child';\nimport { css } from 'fw';\nexport default () => <Child />;\ncss`.a { color: red }`;\n", file).code;
    expect(out.indexOf("from './Child'")).toBeLessThan(out.indexOf(`${file}.fw.css`));
    expect(out.trimEnd().endsWith(`import ${JSON.stringify(file + '.fw.css')};`)).toBe(true);
  });
});
