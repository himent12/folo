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

describe('JSX templates & markup', () => {
  it('hoists static HTML with scope class, merges text runs, follows JSX whitespace/entities, handles SVG, and rejects invalid nesting', () => {
    const scoped = compile("import { css } from 'fw'; css`.a{}`; const x = <div class=\"a\" id={id()}><span>hi</span>{n()}</div>;", 'fw-s');
    expect(templates(scoped)).toEqual(['<div class="a fw-s"><span class="fw-s">hi</span></div>']);
    expect(scoped).toContain('_$attr(');
    expect(scoped).toContain('_$insert(');
    expect(scoped).not.toContain('css`');
    expect(templates(compile('const x = <div class="a"><i /></div>;'))).toEqual(['<div class="a"><i></i></div>']);

    const runCode = compile('const x = <p>Epoch {a()}/{b}</p>;');
    expect(templates(runCode)).toEqual(['<p> </p>']);
    expect(runCode).toContain('_$run(_el$2, ["Epoch ", () => (a()), "/", () => (b)]);');
    expect(templates(compile('const x = <p>{a()}{b()}</p>;'))).toEqual(['<p> </p>']);
    expect(templates(compile('const x = <p><b />{a()}</p>;'))).toEqual(['<p><b></b></p>']);
    expect(templates(compile('const x = <p>a{c() ? <b /> : null}c</p>;'))).toEqual(['<p>a<!>c</p>', '<b></b>']);
    expect(compile('const x = <>Save {n()}</>;')).toContain('_$runNode(["Save ", () => (n())])');

    expect(templates(compile(`const x = <p>\n      a   b\n      <b>c</b> <i>d</i>\n      {' '}e{"&"}{1}\n    </p>;`))).toEqual(['<p>a   b<b>c</b> <i>d</i> e&amp;1</p>']);
    expect(templates(compile('const x = <p title="a &amp; &quot;b&quot;">&lt;x&gt; &nbsp;</p>;'))).toEqual(['<p title="a &amp; &quot;b&quot;">&lt;x&gt; \u00a0</p>']);
    expect(() => compile('const x = <p>&bogus;</p>;')).toThrow(/unknown HTML entity/);

    const svgCode = compile('const x = <svg>{a() ? <path d="M0" /> : <line />}</svg>; const y = <g><circle /></g>;');
    expect(svgCode).toContain('_$template("<path d=\\"M0\\"></path>", 1)');
    expect(svgCode).toContain('_$template("<g><circle></circle></g>", 1)');
    expect(svgCode).toContain('_$template("<svg></svg>")');

    expect(() => compile('const x = <table><tr /></table>;')).toThrow(/tbody/);
    expect(() => compile('const x = <p><div /></p>;')).toThrow(/inside <p>/);
  });

  it('deduplicates identical templates per module while keeping HTML and SVG templates distinct', () => {
    const code = compile('const a = <span>{x()}</span>; const b = <span>{y()}</span>; const c = <a href="#">x</a>; const d = <svg>{ok() ? <a href="#">x</a> : null}</svg>;');
    expect(templates(code)).toEqual(['<span></span>', '<a href="#">x</a>', '<svg></svg>', '<a href="#">x</a>']);
    expect(code.match(/const _tmpl\$\d+ = /g)?.length).toBe(4);
    expect(code.match(/_tmpl\$1\(\)/g)?.length).toBe(2);
    expect(code).toContain('_$template("<a href=\\"#\\">x</a>");');
    expect(code).toContain('_$template("<a href=\\"#\\">x</a>", 1);');
  });
});

describe('JSX expressions, components, directives & source maps', () => {
  it('memoizes conditionals/&&, delegates events, compiles components/spreads/bind/propMemo/propJsx', () => {
    const cond = compile('const x = <div>{a() ? <b /> : c() ? "x" : null}{flag ? 1 : 2}{ok() && <i />}</div>;');
    expect(cond.match(/_\$cond\(/g)?.length).toBe(3);
    expect(cond).toContain('(flag ? 1 : 2)');

    const nested = compile('const x = <div>{a() && (b() ? <b /> : <i />)}{c() ? (d() && <span />) : null}</div>;');
    expect(nested.match(/_\$cond\(/g)?.length).toBe(4);
    const staticAnd = compile('const x = <div>{n && <i />}{m && label()}</div>;');
    expect(staticAnd).toMatch(/\(\(n\) \? _tmpl\$\d+\(\) : null\)/);
    expect(staticAnd).toContain('((m) ? (label()) : null)');

    const ev = compile('const x = <div onclick={f} onscroll={g} onkeydowncapture={h} />;');
    expect(ev).toContain('.$$click = (f)');
    expect(ev).toContain('"scroll", (g)');
    expect(ev).toContain('"keydown", (h), true');
    expect(ev).toContain('_$delegateEvents(["click"])');

    const comp = compile('const x = <C a="s" b={1} c={d()} e={<i />}>{(v) => v}</C>; const y = <C>text</C>; const z = <C><b /></C>;');
    expect(comp).toContain('a: "s"');
    expect(comp).toContain('b: (1)');
    expect(comp).toContain('get c() { return _$propMemo(this, "c", () => (d())); }');
    expect(comp).toContain('get e() { return _$propJsx(this, "e", () => (_tmpl$');
    expect(comp).toContain('children: ((v) => v)');
    expect(comp).toContain('children: "text"');
    expect(comp).toMatch(/children: \(\) => \(_tmpl\$\d\(\)\)/);

    const bindSpread = compile('const x = <C a={1} {...rest} bind:open={o} b={b()} {...more()} />;');
    expect(bindSpread).toContain('_$mergeProps({ a: (1) }, (rest), _$bound("open", (o)), { get b() { return _$propMemo(this, "b", () => (b())); } }, _$derive(() => (more())))');

    const memoProps = compile('const x = <C a={p.x} b={p.y ? null : p.z} c={`${p.w}px`} d={`${n}`} e={f(1)} f={<i />} />;');
    expect(memoProps).toContain('get a() { return (p.x); }');
    expect(memoProps).toContain('get b() { return _$propMemo(this, "b"');
    expect(memoProps).toContain('get c() { return (`${p.w}px`); }');
    expect(memoProps).toContain('d: (`${n}`)');
    expect(memoProps).toContain('get e() { return _$propMemo(this, "e"');
    expect(memoProps).toMatch(/get f\(\) \{ return _\$propJsx\(this, "f", \(\) => \(_tmpl/);

    const condJsx = compile('const x = <C a={flag() ? <b /> : null} b={() => <b />} />;');
    expect(condJsx).toContain('get a() { return _$propJsx(this, "a"');
    expect(condJsx).toContain('b: (() =>');
    expect(condJsx).not.toContain('propJsx(this, "b"');
  });

  it('compiles attributes, DOM properties, styles, directives, inline fast paths, css escapes, and source maps', () => {
    const bools = compile('const x = <input spellcheck={false} aria-hidden={true} disabled={false} readonly={true} data-x />;');
    expect(templates(bools)).toEqual(['<input data-x>']);
    expect(bools).toContain('_$setAttribute(_el$1, "spellcheck", false)');
    expect(bools).toContain('_$setAttribute(_el$1, "aria-hidden", true)');
    expect(bools).toContain('_el$1.readOnly = (true);');
    expect(bools).toContain('_el$1.disabled = (false);');

    const propsOnly = compile('const x = <div><input indeterminate={true} /><video muted /><input defaultValue="d" /><option value={1} /><option value="a" /></div>;');
    expect(templates(propsOnly)).toEqual(['<div><input><video></video><input><option></option><option value="a"></option></div>']);
    expect(propsOnly).toMatch(/_el\$\d+\.indeterminate = \(true\);/);
    expect(propsOnly).toMatch(/_el\$\d+\.muted = true;/);
    expect(propsOnly).toMatch(/_el\$\d+\.defaultValue = "d";/);
    expect(propsOnly).toMatch(/_\$setValue\(_el\$\d+, \(1\)\);/);

    expect(compile('const x = <div style:top={t()} style={s()} />;')).toMatch(/_\$bindStyle\(_el\$1, _v\$\d+, \(\) => \(\{ "top": _v\$\d+\(\) \}\)\)/);
    const staticStyleDir = compile('const x = <div style="color: red" style:top={t()} style:left="1px" />;');
    expect(templates(staticStyleDir)).toEqual(['<div></div>']);
    expect(staticStyleDir).toMatch(/_\$bindStyle\(_el\$1, "color: red", \(\) => \(\{ "top": _v\$\d+\(\), "left": "1px" \}\)\)/);
    expect(templates(compile('const x = <div style="color: red" />;'))).toEqual(['<div style="color: red"></div>']);

    const dirs = compile('const x = <div class:on={a()} style:top={t()} use:tip={p()} transition:fly={{ y: 8 }} ref={r} bind:value={v} />;');
    expect(dirs).toContain('_$toggleClass(_el$1, "on", () => (a()))');
    expect(dirs).toContain('_$styleProp(_el$1, "top", () => (t()))');
    expect(dirs).toContain('_$use(_el$1, tip, () => (p()))');
    expect(dirs).toContain('_$transition(_el$1, fly, () => ({ y: 8 }), 3)');
    expect(dirs).toContain('_$ref(_el$1, (r))');
    expect(dirs).toContain('_$bindValue(_el$1, (v))');
    expect(() => compile('const x = <input bind:toString={v} />;')).toThrow(/bind:toString is not supported/);
    expect(() => compile('const x = <input bind:constructor={v} />;')).toThrow(/bind:constructor is not supported/);

    const staticCode = compile('const x = <div class:on={flag} style:color="red" style:opacity={alpha} style:margin="" style:padding={null} />;');
    expect(staticCode).toContain('_el$1.classList.toggle("on", !!(flag));');
    expect(staticCode).toContain('_el$1.style.setProperty("color", "red");');
    expect(staticCode).toContain('_$setStyleProp(_el$1, "opacity", (alpha));');
    for (const absent of ['toggleClass', 'bindStyle', 'styleProp(', '"margin"', '"padding"']) expect(staticCode).not.toContain(absent);

    const mixedClass = compile('const x = <div class={cls()} class:a class:b={flag} class:c={dyn()} />;');
    expect(mixedClass).toMatch(/const _v\$\d+ = \(flag\);/);
    expect(mixedClass).toMatch(/\{ "a": true, "b": _v\$\d+, "c": _v\$\d+\(\) \}/);

    const dynStyle = compile('const x = <div style:top={t()} style:left={l()} />;');
    expect(dynStyle).toContain('_$styleProp(_el$1, "top", () => (t()));');
    expect(dynStyle).toContain('_$styleProp(_el$1, "left", () => (l()));');
    expect(dynStyle).not.toContain('bindStyle');

    const dupStyle = compile('const x = <div style:Color={a()} style:color={b()} />;');
    expect(dupStyle).toContain('_$bindStyle(');
    expect(dupStyle).not.toContain('_$styleProp(');

    expect(transformJsx("import { css } from 'fw'; css`/* \\`x\\` \\${y} */ .a{content:'\\\\201C'}`;", 'x.tsx', { scope: 's' }).css)
      .toBe("/* `x` ${y} */ .a{content:'\\201C'}");

    const mapOut = transformJsx('const a = 1;\nconst x = <div title={value()}>\n  {other()}\n</div>;\n', 'x.tsx', {});
    const consumer = new SourceMapConsumer(mapOut.map as never);
    const lines = mapOut.code.split('\n');
    const line = lines.findIndex((l) => l.includes('other()'));
    const pos = consumer.originalPositionFor({ line: line + 1, column: lines[line]!.indexOf('other()') });
    expect([pos.line, pos.column]).toEqual([3, 3]);
  });
});

describe('CSS scoping (verbatim Svelte 5 output)', () => {
  const HASH = 'svelte-h4sh';
  const cases: [string, string][] = [
    ['.a { color: red }', '.a.svelte-h4sh { color: red }'],
    ['.a .b > c::after {}', '.a.svelte-h4sh .b:where(.svelte-h4sh) > c:where(.svelte-h4sh)::after {}'],
    ['* {}', '.svelte-h4sh {}'],
    [':hover {}', '.svelte-h4sh:hover {}'],
    ['.danger :global(svg) {}', '.danger.svelte-h4sh svg {}'],
    [":global([data-theme='light']) .primary {}", "[data-theme='light'] .primary.svelte-h4sh {}"],
    ['div :global.x {}', 'div.svelte-h4sh.x {}'],
    ['.a :global { .b { c: d } }', '.a.svelte-h4sh { .b { c: d } }'],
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
    for (const [input, expected] of cases) expect(normCss(scopeCss(input, HASH))).toBe(normCss(expected));
  });
});

describe('fw Vite plugin', () => {
  const dir = mkdtempSync(join(tmpdir(), 'fw-plugin-'));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, 'field.ts'), 'export {};');
  writeFileSync(join(dir, 'Field.tsx'), 'export {};');
  const caseInsensitive = existsSync(join(dir, 'FIELD.TS'));
  const plugin = fw();
  const resolveId = plugin.resolveId as unknown as (this: unknown, id: string, importer: string, options: object) => Promise<unknown>;
  const ctx = (resolved: string) => ({ resolve: async () => ({ id: resolved, external: false }), error: (msg: string) => { throw new Error(msg); } });

  it.runIf(caseInsensitive)('rejects an import that the disk resolves to a file of another case', async () => {
    const importer = join(dir, 'x.tsx').replace(/\\/g, '/');
    await expect(resolveId.call(ctx(join(dir, 'Field.ts').replace(/\\/g, '/')), './Field', importer, {})).rejects.toThrow(/resolves to field\.ts/);
  });

  it('accepts exact-case imports and emits CSS import after module imports', async () => {
    const importer = join(dir, 'x.tsx').replace(/\\/g, '/');
    const target = join(dir, 'Field.tsx').replace(/\\/g, '/');
    await expect(resolveId.call(ctx(target), './Field.tsx', importer, {})).resolves.toEqual({ id: target, external: false });

    const file = join(dir, 'Comp.tsx').replace(/\\/g, '/');
    const src = "import Child from './Child';\nimport { css } from 'fw';\nexport default () => <Child />;\ncss`.a { color: red }`;\n";
    const out = (plugin.transform as unknown as (code: string, id: string) => { code: string }).call({}, src, file).code;
    expect(out.indexOf("from './Child'")).toBeLessThan(out.indexOf(`${file}.fw.css`));
    expect(out.trimEnd().endsWith(`import ${JSON.stringify(file + '.fw.css')};`)).toBe(true);
  });
});
