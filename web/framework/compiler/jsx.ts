// The JSX transform: module-level cloned HTML templates, firstChild/nextSibling walks, fine-grained bindings,
// component getter props, and magic-string rewriting that preserves original expression spans for exact source maps.

/* eslint-disable @typescript-eslint/no-explicit-any */

import MagicString from 'magic-string';
import { parseSync } from 'oxc-parser';
import {
  analyze, attrName, bare, containsJsx, eachChild, evaluatesJsx, hasCall, isComponentTag, isDynamic,
  isFunctionExpr, isJsx, jsxWithin, literal, memberName, needsDerived, propKey, tagName, type Knowledge,
} from './ast.ts';
import { cleanJsxText, decodeEntities, SVG } from './html.ts';
import { Template } from './templates.ts';

type Node = any;
type Range = { s: number; e: number };
export type Chunk = string | Range;

export interface JsxResult {
  code: string;
  map: ReturnType<MagicString['generateMap']>;
  /** The file's `css\`...\`` content (unscoped), if any. */
  css?: string;
}

export interface JsxOptions {
  /** The file's scope class, when it has styles: added to every element its JSX creates. */
  scope?: string;
  /** Where the runtime's internal entry is imported from. */
  runtime?: string;
}

class CompileError extends Error {}

type RunPart = { text: string } | { node: Node };
type Item = { kind: 'text'; text: string } | { kind: 'el'; node: Node } | { kind: 'dyn'; node: Node } | { kind: 'run'; node: Node; parts: RunPart[] };

const joinChunks = (parts: Chunk[][], sep = ', '): Chunk[] => {
  const out: Chunk[] = [];
  parts.forEach((p, i) => {
    if (i) out.push(sep);
    out.push(...p);
  });
  return out;
};

export class Compiler {
  readonly s: MagicString;
  readonly code: string;
  readonly scope: string | undefined;
  readonly helpers = new Set<string>();
  readonly templates: string[] = [];
  readonly templateIds = new Map<string, string>();
  readonly events = new Set<string>();
  readonly runs = new Map<Node, RunPart[]>();
  readonly runMembers = new Set<Node>();
  readonly known: Knowledge;
  uid = 0;

  constructor(code: string, s: MagicString, scope: string | undefined, known: Knowledge) {
    this.code = code;
    this.s = s;
    this.scope = scope;
    this.known = known;
  }

  /** Whether an expression renders more than text (JSX, local snippet, snippet prop, or conditional containing one). */
  isBlock(n: Node): boolean {
    const b = bare(n);
    if (!b || typeof b !== 'object') return false;
    if (isJsx(b) || jsxWithin(b).length > 0) return true;
    switch (b.type) {
      case 'Identifier':
        return this.known.snippets.has(b.name);
      case 'CallExpression': {
        const callee = bare(b.callee);
        if (callee.type === 'Identifier') return this.known.snippets.has(callee.name);
        const m = memberName(callee);
        return m !== null && this.known.snippetProps.has(m);
      }
      case 'ChainExpression':
        return this.isBlock(b.expression);
      case 'ConditionalExpression':
        return this.isBlock(b.consequent) || this.isBlock(b.alternate);
      case 'LogicalExpression':
        return this.isBlock(b.left) || this.isBlock(b.right);
      case 'SequenceExpression':
        return this.isBlock(b.expressions[b.expressions.length - 1]);
    }
    const m = memberName(b);
    return m !== null && this.known.snippetProps.has(m);
  }

  /** A conditional branch: JSX compiled, nested conditionals/&& delegated, dynamic value wrapped as a function. */
  branchValue(n: Node, svg: boolean): Chunk[] {
    const b = bare(n);
    if (isJsx(b)) return this.jsx(b, svg);
    if (b.type === 'ConditionalExpression' || (b.type === 'LogicalExpression' && b.operator === '&&')) return this.childValue(b, svg);
    return isDynamic(n) ? ['() => ', ...this.paren(n, svg)] : this.paren(n, svg);
  }

  h(name: string): string {
    this.helpers.add(name);
    return `_$${name}`;
  }

  /** Registers (or reuses) a module-level template for `(html, wrapSvg)` and returns its identifier. */
  template(html: string, wrapSvg: boolean): string {
    const key = `${wrapSvg ? '1' : '0'}:${html}`;
    let id = this.templateIds.get(key);
    if (id === undefined) {
      id = `_tmpl$${this.templates.length + 1}`;
      this.templateIds.set(key, id);
      this.templates.push(`const ${id} = /*#__PURE__*/${this.h('template')}(${JSON.stringify(html)}${wrapSvg ? ', 1' : ''});`);
    }
    return id;
  }

  fail(n: Node, msg: string): never {
    const before = this.code.slice(0, n.start);
    throw new CompileError(`${msg} (${before.split('\n').length}:${n.start - before.lastIndexOf('\n')})`);
  }

  /** `n`'s source, with any JSX inside it compiled. */
  expr(n: Node, svg: boolean): Chunk[] {
    if (isJsx(n)) return this.jsx(n, svg);
    const out: Chunk[] = [];
    let pos = n.start;
    for (const j of jsxWithin(n)) {
      if (j.start > pos) out.push({ s: pos, e: j.start });
      out.push(...this.jsx(j, svg));
      pos = j.end;
    }
    if (n.end > pos) out.push({ s: pos, e: n.end });
    return out;
  }

  paren(n: Node, svg: boolean): Chunk[] {
    return ['(', ...this.expr(n, svg), ')'];
  }

  jsx(n: Node, svg: boolean): Chunk[] {
    if (n.type === 'JSXFragment') return this.fragment(n.children, svg);
    const opening = n.openingElement;
    if (isComponentTag(opening.name)) return this.component(n, svg);
    if (opening.name.type !== 'JSXIdentifier') this.fail(n, `<${tagName(opening.name)}> is not supported`);
    return this.element(n, svg);
  }

  /** Children as items, merging adjacent static text and non-block expressions into one text run. */
  items(children: Node[]): Item[] {
    const out: Item[] = [];
    const flat = this.rawItems(children);
    const textLike = (it: Item) => it.kind === 'text' || (it.kind === 'dyn' && it.node.type !== 'JSXElement' && !this.isBlock(it.node));
    for (let i = 0; i < flat.length; ) {
      if (!textLike(flat[i]!)) {
        out.push(flat[i++]!);
        continue;
      }
      let j = i;
      while (j < flat.length && textLike(flat[j]!)) j++;
      const seg = flat.slice(i, j);
      const exprs = seg.filter((it): it is { kind: 'dyn'; node: Node } => it.kind === 'dyn');
      if (seg.length >= 2 && exprs.length > 0) {
        const parts: RunPart[] = seg.map((it) => (it.kind === 'text' ? { text: it.text } : { node: (it as { node: Node }).node }));
        const key = exprs[0]!.node;
        this.runs.set(key, parts);
        for (const e of exprs) this.runMembers.add(e.node);
        out.push({ kind: 'run', node: key, parts });
      } else out.push(...seg);
      i = j;
    }
    return out;
  }

  runParts(parts: RunPart[], svg: boolean): Chunk[] {
    return ['[', ...joinChunks(parts.map((pt) => ('text' in pt ? [JSON.stringify(pt.text)] : ['() => ', ...this.paren(pt.node, svg)]))), ']'];
  }

  rawItems(children: Node[]): Item[] {
    const out: Item[] = [];
    const pushText = (t: string) => {
      const last = out[out.length - 1];
      if (last?.kind === 'text') last.text += t;
      else out.push({ kind: 'text', text: t });
    };
    for (const c of children) {
      if (c.type === 'JSXText') {
        const t = cleanJsxText(c.value);
        if (t) pushText(this.decode(c, t));
      } else if (c.type === 'JSXExpressionContainer') {
        if (c.expression.type === 'JSXEmptyExpression') continue;
        const lit = literal(c.expression);
        if (lit && (typeof lit.value === 'string' || typeof lit.value === 'number')) pushText(String(lit.value));
        else if (!lit) out.push({ kind: 'dyn', node: c.expression });
      } else if (c.type === 'JSXFragment') {
        for (const it of this.rawItems(c.children)) it.kind === 'text' ? pushText(it.text) : out.push(it);
      } else if (c.type === 'JSXElement') {
        out.push({ kind: isComponentTag(c.openingElement.name) ? 'dyn' : 'el', node: c });
      } else if (c.type === 'JSXSpreadChild') this.fail(c, 'spread children are not supported');
    }
    return out;
  }

  decode(n: Node, raw: string): string {
    const bad = raw.match(/&([A-Za-z][A-Za-z0-9]*);/g)?.find((m) => decodeEntities(m) === m);
    if (bad) this.fail(n, `unknown HTML entity ${bad} (write the character, or {'\\u....'})`);
    return decodeEntities(raw);
  }

  /** A child value for `insert` or an array: static as is, dynamic as a function, block conditionals memoized. */
  childValue(n: Node, svg: boolean): Chunk[] {
    const e = bare(n);
    if (isJsx(e)) return this.jsx(e, svg);
    if (e.type === 'ConditionalExpression') {
      if (isDynamic(e.test)) return this.isBlock(e) ? this.conditional(e, svg) : ['() => ', ...this.paren(n, svg)];
      if (this.isBlock(e)) return ['(', ...this.paren(e.test, svg), ' ? ', ...this.childValue(e.consequent, svg), ' : ', ...this.childValue(e.alternate, svg), ')'];
    }
    if (e.type === 'LogicalExpression' && e.operator === '&&') {
      const dynLeft = isDynamic(e.left);
      const block = this.isBlock(e.right);
      if (dynLeft && block) {
        const c = `_c$${++this.uid}`;
        return [`(() => { const ${c} = ${this.h('cond')}(() => `, ...this.paren(e.left, svg), `); return ${this.h('memo')}(() => ${c}() ? `, ...this.branchValue(e.right, svg), ` : null); })()`];
      }
      if (!dynLeft && block) return ['(', ...this.paren(e.left, svg), ' ? ', ...this.childValue(e.right, svg), ' : null)'];
      const prefix = dynLeft || isDynamic(e.right) ? '() => (' : '(';
      return [prefix, ...this.paren(e.left, svg), ' ? ', ...this.paren(e.right, svg), ' : null)'];
    }
    return isDynamic(n) ? ['() => ', ...this.paren(n, svg)] : this.paren(n, svg);
  }

  /** `a ? b : c ? d : e` as a memo that re-creates a branch only when a condition flips. */
  conditional(e: Node, svg: boolean): Chunk[] {
    const lets: string[] = [];
    const first = `_c$${++this.uid}`;
    const branch = (n: Node): Chunk[] => {
      const b = bare(n);
      if (b.type === 'ConditionalExpression' && isDynamic(b.test)) {
        const c = `_c$${++this.uid}`;
        lets.push(c);
        return [`(${c} ??= ${this.h('cond')}(() => `, ...this.paren(b.test, svg), `))() ? `, ...branch(b.consequent), ' : ', ...branch(b.alternate)];
      }
      return this.branchValue(n, svg);
    };
    const head: Chunk[] = [`const ${first} = ${this.h('cond')}(() => `, ...this.paren(e.test, svg), `); return ${this.h('memo')}(() => ${first}() ? `];
    const body: Chunk[] = [...branch(e.consequent), ' : ', ...branch(e.alternate), '); })()'];
    return [`(() => { ${lets.length ? `let ${lets.join(', ')}; ` : ''}`, ...head, ...body];
  }

  fragment(children: Node[], svg: boolean): Chunk[] {
    const parts = this.items(children).map((it): Chunk[] =>
      it.kind === 'text'
        ? [JSON.stringify(it.text)]
        : it.kind === 'el'
          ? this.element(it.node, svg)
          : it.kind === 'run'
            ? [`${this.h('runNode')}(`, ...this.runParts(it.parts, svg), ')']
            : this.childValue(it.node, svg),
    );
    return parts.length === 1 ? parts[0]! : ['[', ...joinChunks(parts), ']'];
  }

  component(n: Node, svg: boolean): Chunk[] {
    const opening = n.openingElement;
    const segments: Chunk[][] = [];
    let obj: Chunk[] | null = null;
    const prop = (chunks: Chunk[]) => {
      obj = obj ? [...obj, ', ', ...chunks] : ['{ ', ...chunks];
    };
    const close = () => {
      if (obj) {
        obj.push(' }');
        segments.push(obj);
        obj = null;
      }
    };
    const name = tagName(opening.name);
    for (const a of opening.attributes) {
      if (a.type === 'JSXSpreadAttribute') {
        close();
        const arg = a.argument;
        if (isDynamic(arg) && hasCall(arg) && !containsJsx(arg)) segments.push([`${this.h('derive')}(() => `, ...this.paren(arg, svg), ')']);
        else segments.push(isDynamic(arg) ? ['() => ', ...this.paren(arg, svg)] : this.paren(arg, svg));
        continue;
      }
      const { ns, name: key } = attrName(a);
      if (ns === 'bind') {
        if (!a.value || a.value.type !== 'JSXExpressionContainer') this.fail(a, 'bind: takes an expression: bind:x={signal}');
        close();
        segments.push([`${this.h('bound')}(${JSON.stringify(key)}, `, ...this.paren(a.value.expression, svg), ')']);
        continue;
      }
      if (ns !== null) this.fail(a, `${ns}:${key} is not supported on a component`);
      if (key === 'children') this.fail(a, 'pass children as JSX children');
      if (key === 'ref' && name !== 'Dynamic') this.fail(a, 'ref is not supported on a component (pass a callback prop)');
      const k = propKey(key);
      if (a.value == null) prop([`${k}: true`]);
      else if (a.value.type === 'Literal' || a.value.type === 'StringLiteral') prop([`${k}: ${JSON.stringify(this.decode(a.value, a.value.value))}`]);
      else if (a.value.type === 'JSXExpressionContainer') {
        const x = a.value.expression;
        if (x.type === 'JSXEmptyExpression') this.fail(a, 'empty attribute expression');
        if (evaluatesJsx(x)) prop([`get ${k}() { return ${this.h('propJsx')}(this, ${JSON.stringify(key)}, () => `, ...this.paren(x, svg), '); }']);
        else if (isDynamic(x) && !containsJsx(x) && needsDerived(x)) prop([`get ${k}() { return ${this.h('propMemo')}(this, ${JSON.stringify(key)}, () => `, ...this.paren(x, svg), '); }']);
        else if (isDynamic(x)) prop([`get ${k}() { return `, ...this.paren(x, svg), '; }']);
        else prop([`${k}: `, ...this.paren(x, svg)]);
      } else if (isJsx(a.value)) prop([`get ${k}() { return ${this.h('propJsx')}(this, ${JSON.stringify(key)}, () => `, ...this.jsx(a.value, svg), '); }']);
    }
    if (name === 'Dynamic' && this.scope) prop([`$$scope: ${JSON.stringify(this.scope)}`]);
    const kids = this.componentChildren(n, svg);
    if (kids) prop(['children: ', ...kids]);
    close();
    const tag: Chunk = { s: opening.name.start, e: opening.name.end };
    const props: Chunk[] =
      segments.length === 0
        ? ['{}']
        : segments.length === 1 && segments[0]![0] === '{ '
          ? segments[0]!
          : [`${this.h('mergeProps')}(`, ...joinChunks(segments), ')'];
    return [`${this.h('createComponent')}(`, tag, ', ', ...props, ')'];
  }

  /** A component's `children` prop: a render function passed through, a static string, else a snippet function. */
  componentChildren(n: Node, svg: boolean): Chunk[] | null {
    const kids = n.children as Node[];
    const meaningful = kids.filter((c) => !(c.type === 'JSXText' && !cleanJsxText(c.value)) && !(c.type === 'JSXExpressionContainer' && c.expression.type === 'JSXEmptyExpression'));
    if (meaningful.length === 0) return null;
    if (meaningful.length === 1 && meaningful[0].type === 'JSXExpressionContainer') {
      const x = bare(meaningful[0].expression);
      if (isFunctionExpr(x) || x.type === 'Identifier') return this.paren(meaningful[0].expression, svg);
    }
    const items = this.items(kids);
    if (items.length === 1 && items[0]!.kind === 'text') return [JSON.stringify(items[0]!.text)];
    return ['() => (', ...this.fragment(kids, svg), ')'];
  }

  element(n: Node, svgCtx: boolean): Chunk[] {
    const tag = n.openingElement.name.name as string;
    const svg = svgCtx || (SVG.has(tag) && tag !== 'svg');
    return new Template(this, svg && tag !== 'svg').build(n, svgCtx || tag === 'svg' || SVG.has(tag));
  }
}

/** Finds `css\`...\`` statements (imported from 'fw'): returns their content and removes them. */
function extractCss(program: Node, code: string, s: MagicString, runtime: string): string | undefined {
  let local: string | null = null;
  for (const st of program.body) {
    if (st.type === 'ImportDeclaration' && (st.source.value === 'fw' || st.source.value === runtime)) {
      for (const sp of st.specifiers) if (sp.type === 'ImportSpecifier' && (sp.imported.name ?? sp.imported.value) === 'css') local = sp.local.name;
    }
  }
  if (local === null) return undefined;
  const parts: string[] = [];
  for (const st of program.body) {
    const e = st.type === 'ExpressionStatement' ? st.expression : null;
    if (e?.type === 'TaggedTemplateExpression' && e.tag.type === 'Identifier' && e.tag.name === local) {
      if (e.quasi.expressions.length) throw new CompileError('css`` cannot contain ${...}');
      parts.push(code.slice(e.quasi.start + 1, e.quasi.end - 1).replace(/\\(`|\\|\$\{)/g, '$1'));
      s.remove(st.start, st.end);
    }
  }
  return parts.length ? parts.join('\n') : undefined;
}

/** Writes chunks over [start, end): kept ranges stay in place, generated text fills the gaps. */
function apply(s: MagicString, start: number, end: number, chunks: Chunk[]): void {
  let pos = start;
  let buf = '';
  const flushSpan = (to: number) => {
    if (to > pos) buf ? s.overwrite(pos, to, buf) : s.remove(pos, to);
    else if (buf) s.appendLeft(to, buf);
    buf = '';
  };
  for (const ch of chunks) {
    if (typeof ch === 'string') {
      buf += ch;
      continue;
    }
    if (ch.s < pos) throw new CompileError('internal: out-of-order chunk');
    flushSpan(ch.s);
    pos = ch.e;
  }
  flushSpan(end);
}

/** Compiles the JSX and `css` tags of a `.tsx` module. */
export function transformJsx(code: string, id: string, options: JsxOptions = {}): JsxResult {
  const runtime = options.runtime ?? 'fw/internal';
  const parsed = parseSync(id, code, { sourceType: 'module', lang: 'tsx' } as any);
  if (parsed.errors.length) throw new CompileError(`${id}: ${(parsed.errors[0] as any).message}`);
  const program = parsed.program as Node;
  const s = new MagicString(code);
  const css = extractCss(program, code, s, runtime);
  const c = new Compiler(code, s, css !== undefined ? options.scope : undefined, analyze(program));
  try {
    const roots: Node[] = [];
    const visit = (n: Node) => (isJsx(n) ? roots.push(n) : eachChild(n, visit));
    eachChild(program, visit);
    for (const r of roots) apply(s, r.start, r.end, c.jsx(r, false));
  } catch (e) {
    if (e instanceof CompileError) throw new Error(`${id}: ${e.message}`);
    throw e;
  }
  const head: string[] = [];
  if (c.helpers.size || c.events.size) {
    if (c.events.size) c.helpers.add('delegateEvents');
    head.push(`import { ${[...c.helpers].sort().map((h) => `${h} as _$${h}`).join(', ')} } from ${JSON.stringify(runtime)};`);
  }
  head.push(...c.templates);
  if (head.length) s.prepend(head.join('\n') + '\n');
  if (c.events.size) s.append(`\n_$delegateEvents(${JSON.stringify([...c.events].sort())});\n`);
  return { code: s.toString(), map: s.generateMap({ hires: true, source: id, includeContent: true }), css };
}
