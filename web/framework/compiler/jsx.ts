// JSX compiler: module-level cloned HTML templates, sibling walks, fine-grained bindings, component getters, and exact source maps.
/* eslint-disable @typescript-eslint/no-explicit-any */

import MagicString from 'magic-string';
import { parseSync } from 'oxc-parser';
import {
  analyze, attrName, bare, cleanJsxText, containsJsx, decodeEntities, eachChild, escapeAttr,
  escapeText, evaluatesJsx, hasCall, IDENT, isComponentTag, isDynamic, isFunctionExpr, isJsx,
  jsxWithin, literal, memberName, needsDerived, propKey, RAW_TEXT, SVG, tagName, VOID, type Knowledge, type Node,
} from './ast.ts';
import { eventOf } from '../runtime/names.ts';

type Range = { s: number; e: number };
type Chunk = string | Range;
type RunPart = { text: string } | { node: Node };
type Item = { kind: 'text'; text: string } | { kind: 'el'; node: Node } | { kind: 'dyn'; node: Node } | { kind: 'run'; node: Node; parts: RunPart[] };
interface TNode { kind: 'el' | 'text' | 'comment'; parent: TNode | null; children: TNode[]; v?: string; jsx?: Node }
interface AttrFlags { hasSpread: boolean; classDyn: boolean; hasClassDir: boolean; hasStyleAttr: boolean; hasStyleDir: boolean; dupStyleDir: boolean; hasValueAttr: boolean; needsGroup: boolean }
type ShapeMap = Map<Node, { t: TNode; markers: Map<Node, TNode | null | undefined>; flags: AttrFlags }>;

export interface JsxResult { code: string; map: ReturnType<MagicString['generateMap']>; css?: string }
export interface JsxOptions { scope?: string; runtime?: string }
class CompileError extends Error {}

const set = (s: string) => new Set(s.split(' ')), J = JSON.stringify;
const DELEGATED = set('beforeinput click change dblclick contextmenu focusin focusout input keydown keyup mousedown mousemove mouseout mouseover mouseup pointerdown pointermove pointerout pointerover pointerup touchend touchmove touchstart');
const PROPS = new Map('allowFullscreen async autofocus autoplay checked controls default disabled formNoValidate indeterminate inert isMap loop multiple muted noModule noValidate open playsInline readOnly required reversed selected value volume defaultValue defaultChecked srcObject innerHTML textContent innerText'.split(' ').map((p) => [p.toLowerCase(), p] as const));
const TEMPLATE_CANNOT_SET = set('indeterminate muted volume defaultValue defaultChecked srcObject innerHTML textContent innerText');
const BOOLEAN_ATTRS = set('allowfullscreen async autofocus autoplay checked controls default disabled formnovalidate indeterminate inert ismap loop multiple muted nomodule novalidate open playsinline readonly required reversed seamless selected webkitdirectory defer disablepictureinpicture disableremoteplayback');
const SIZE_BINDS = set('clientWidth clientHeight offsetWidth offsetHeight');
const BIND_HELPERS = new Map([['this', 'ref'], ['value', 'bindValue'], ['checked', 'bindChecked'], ['open', 'bindOpen']]);
const NOT_IN_P = set('address article aside blockquote details dialog div dl fieldset figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr main menu nav ol p pre section table ul');

const propOnly = (a: Node, name: string, svg: boolean): boolean => {
  const prop = svg ? undefined : PROPS.get(name.toLowerCase());
  return prop !== undefined && (a.value?.type === 'JSXExpressionContainer' || TEMPLATE_CANNOT_SET.has(prop));
};
const cssPropKey = (prop: string) => (prop.startsWith('--') ? prop : prop.toLowerCase());
const dirObj = (list: [string, string][]) => (list.length ? `() => ({ ${list.map(([k, v]) => `${J(k)}: ${v}`).join(', ')} })` : null);
const joinChunks = (parts: Chunk[][], sep = ', '): Chunk[] => parts.flatMap((p, i) => (i ? [sep, ...p] : p));

class Template {
  readonly c: Compiler;
  readonly wrapSvg: boolean;
  html = '';
  readonly decls: string[] = [];
  readonly ops: Chunk[][] = [];
  root!: TNode;
  constructor(c: Compiler, wrapSvg: boolean) { this.c = c; this.wrapSvg = wrapSvg; }

  ref(t: TNode): string {
    if (t.v) return t.v;
    const parent = t.parent!, i = parent.children.indexOf(t);
    this.decls.push(`${(t.v = `_el$${++this.c.uid}`)} = ${i > 0 ? `${this.ref(parent.children[i - 1]!)}.nextSibling` : `${this.ref(parent)}.firstChild`}`);
    return t.v;
  }

  build(n: Node, svg: boolean): Chunk[] {
    const shapes: ShapeMap = new Map();
    this.root = this.shape(n, null, svg, shapes);
    this.root.v = `_el$${++this.c.uid}`;
    const tmpl = this.c.template(this.html, this.wrapSvg);
    this.emit(n, svg, shapes);
    if (this.ops.length === 0) return [`${tmpl}()`];
    return [`(() => { const ${[`${this.root.v} = ${tmpl}()`, ...this.decls].join(', ')}; `, ...this.ops.flatMap((op) => [...op, ' ']), `return ${this.root.v}; })()`];
  }

  scanAttrs(opening: Node): AttrFlags {
    const f: AttrFlags = { hasSpread: false, classDyn: false, hasClassDir: false, hasStyleAttr: false, hasStyleDir: false, dupStyleDir: false, hasValueAttr: false, needsGroup: false };
    const styleKeys = new Set<string>();
    for (const a of opening.attributes) {
      if (a.type === 'JSXSpreadAttribute') { f.hasSpread = true; continue; }
      if (a.type !== 'JSXAttribute') continue;
      const { ns, name } = attrName(a);
      if (ns === null) {
        if ((name === 'class' || name === 'className') && this.staticValue(a) === undefined) f.classDyn = true;
        else if (name === 'style') f.hasStyleAttr = true;
        else if (name === 'value') f.hasValueAttr = true;
      } else if (ns === 'class') f.hasClassDir = true;
      else if (ns === 'style') {
        f.hasStyleDir = true;
        const key = cssPropKey(name.endsWith('|important') ? name.slice(0, -10) : name);
        if (styleKeys.has(key)) f.dupStyleDir = true; else styleKeys.add(key);
      } else if (ns === 'bind' && name === 'group') f.needsGroup = true;
    }
    return f;
  }

  shape(n: Node, parent: TNode | null, svgCtx: boolean, shapes: ShapeMap): TNode {
    const c = this.c, opening = n.openingElement, tag = opening.name.name as string, svg = svgCtx || tag === 'svg';
    const t: TNode = { kind: 'el', parent, children: [], jsx: n };
    if (parent) parent.children.push(t);
    const markers = new Map<Node, TNode | null | undefined>(), flags = this.scanAttrs(opening);
    shapes.set(n, { t, markers, flags });

    let html = `<${tag}`, staticClass: string[] = [], classDynamic = false;
    for (const a of opening.attributes) {
      if (a.type === 'JSXSpreadAttribute') continue;
      const { ns, name } = attrName(a);
      if (ns === 'class') { if (a.value == null || (a.value.type === 'JSXExpressionContainer' && literal(a.value.expression)?.value === true)) staticClass.push(name); continue; }
      if (ns !== null || flags.hasSpread) continue;
      if (name === 'class' || name === 'className') {
        const v = this.staticValue(a);
        if (v === undefined) classDynamic = true;
        else if (v !== null && v !== false) staticClass = [String(v === true ? '' : v), ...staticClass].filter(Boolean);
        continue;
      }
      if (name.startsWith('on') || name === 'ref' || name === 'use' || name === 'key') continue;
      if ((name === 'style' && flags.hasStyleDir) || propOnly(a, name, svg) || ((tag === 'select' || tag === 'textarea') && name === 'value')) continue;
      const v = this.staticValue(a);
      if (v === undefined || v === null || v === false || (v === true && a.value != null && !BOOLEAN_ATTRS.has(name.toLowerCase()))) continue;
      html += v === true ? ` ${name}` : ` ${name}="${escapeAttr(String(v))}"`;
    }
    if (!classDynamic && !flags.hasSpread) { const cls = [...staticClass, ...(c.scope ? [c.scope] : [])].join(' '); if (cls) html += ` class="${escapeAttr(cls)}"`; }
    this.html += `${html}>`;
    if (VOID.has(tag)) { if (n.children.length) c.fail(n, `<${tag}> cannot have children`); return t; }

    const items = c.items(n.children);
    if (RAW_TEXT.has(tag) || tag === 'template') {
      for (const it of items) if (it.kind !== 'text' && (RAW_TEXT.has(tag) || it.kind === 'dyn' || it.kind === 'run')) c.fail(n, `<${tag}> takes static content only`);
    }
    let lastTemplate: TNode | null = null, pending: Node[] = [];
    const place = (node: TNode) => { t.children.push(node); for (const p of pending) markers.set(p, node); pending = []; lastTemplate = node; };
    const sepText = () => { if (lastTemplate?.kind === 'text') { this.html += '<!>'; place({ kind: 'comment', parent: t, children: [] }); } };
    items.forEach((it, i) => {
      if (it.kind === 'text') { sepText(); this.html += tag === 'script' || tag === 'style' ? it.text : escapeText(it.text); place({ kind: 'text', parent: t, children: [] }); }
      else if (it.kind === 'run') { sepText(); this.html += ' '; const node: TNode = { kind: 'text', parent: t, children: [] }; place(node); markers.set(it.node, node); }
      else if (it.kind === 'el') {
        const ctag = it.node.openingElement.name.name as string;
        if (tag === 'table' && ctag === 'tr') c.fail(it.node, '<tr> must be inside <thead>, <tbody> or <tfoot> (the HTML parser inserts one)');
        if (tag === 'p' && NOT_IN_P.has(ctag)) c.fail(it.node, `<${ctag}> cannot be inside <p> (the HTML parser closes the <p>)`);
        if (tag === 'a' && ctag === 'a') c.fail(it.node, '<a> cannot be inside <a>');
        const node = this.shape(it.node, null, svg && tag !== 'foreignObject', shapes);
        node.parent = t; place(node);
      } else if (items.length === 1) markers.set(it.node, undefined);
      else if (items[i + 1] === undefined) markers.set(it.node, null);
      else if (items[i + 1]!.kind === 'dyn' || (items[i + 1]!.kind === 'text' && lastTemplate?.kind === 'text')) {
        this.html += '<!>'; const cm: TNode = { kind: 'comment', parent: t, children: [] }; place(cm); markers.set(it.node, cm);
      } else pending.push(it.node);
    });
    this.html += `</${tag}>`;
    return t;
  }

  staticValue(a: Node): unknown {
    if (a.value == null) return true;
    if (a.value.type === 'Literal' || a.value.type === 'StringLiteral') return this.c.decode(a.value, a.value.value);
    if (a.value.type === 'JSXExpressionContainer') {
      const lit = literal(a.value.expression);
      if (lit && (lit.value === null || ['string', 'number', 'boolean'].includes(typeof lit.value))) return lit.value;
      if (lit && lit.value === undefined) return null;
    }
    return undefined;
  }

  emit(n: Node, svgCtx: boolean, shapes: ShapeMap): void {
    const c = this.c, { t, markers, flags } = shapes.get(n)!, opening = n.openingElement, tag = opening.name.name as string, svg = svgCtx || tag === 'svg';
    const el = () => this.ref(t), op = (chunks: Chunk[]) => this.ops.push(chunks), p = (x: Node) => c.paren(x, svg), h = (k: string) => c.h(k);
    const inlineStyle = !flags.hasSpread && !flags.hasStyleAttr && !flags.dupStyleDir;
    const spreadParts: string[] = [], classDirs: [string, string][] = [], styleDirs: [string, string][] = [], styleImportant: [string, string][] = [];
    let classAccessor: string | null = null, styleAccessor: string | null = null, groupValue: string | null = null, groupSig: string | null = null;
    const accessor = (x: Node) => { const v = `_v$${++c.uid}`; op([`const ${v} = () => `, ...p(x), ';']); return v; };
    const dirValue = (x: Node) => { if (isDynamic(x)) return `${accessor(x)}()`; const v = `_v$${++c.uid}`; op([`const ${v} = `, ...p(x), ';']); return v; };

    for (const a of opening.attributes) {
      if (a.type === 'JSXSpreadAttribute') {
        const v = `_p$${++c.uid}`;
        op([`const ${v} = `, ...(isDynamic(a.argument) ? ['() => ', ...p(a.argument)] : p(a.argument)), ';']);
        spreadParts.push(v); continue;
      }
      const { ns, name } = attrName(a), expr = a.value?.type === 'JSXExpressionContainer' ? a.value.expression : null;
      if (expr?.type === 'JSXEmptyExpression') c.fail(a, 'empty attribute expression');

      if (ns === 'class') {
        const dynClass = flags.hasSpread || flags.classDyn;
        if (a.value == null || (expr && literal(expr)?.value === true)) { if (dynClass) classDirs.push([name, 'true']); continue; }
        if (!expr) c.fail(a, 'class:name takes an expression');
        const lit = literal(expr);
        if (lit && !lit.value) continue;
        if (dynClass) classDirs.push([name, dirValue(expr)]);
        else if (isDynamic(expr)) op([`${h('toggleClass')}(${el()}, ${J(name)}, () => `, ...p(expr), ');']);
        else op([`${el()}.classList.toggle(${J(name)}, !!`, ...p(expr), ');']);
      } else if (ns === 'style') {
        const imp = name.endsWith('|important'), prop = imp ? name.slice(0, -10) : name, sv = expr ? null : this.staticValue(a);
        if (!expr && typeof sv !== 'string') c.fail(a, 'style:prop takes a value: style:prop={expr} or style:prop="..."');
        if (inlineStyle) {
          if (!expr) { if (sv !== '') op([`${el()}.style.setProperty(${J(prop)}, ${J(sv)}${imp ? ', "important"' : ''});`]); }
          else if (isDynamic(expr)) op([`${h('styleProp')}(${el()}, ${J(prop)}, () => `, ...p(expr), `${imp ? ', true' : ''});`]);
          else { const lit = literal(expr); if (!lit || (lit.value != null && lit.value !== '')) op([`${h('setStyleProp')}(${el()}, ${J(prop)}, `, ...p(expr), `${imp ? ', true' : ''});`]); }
        } else (imp ? styleImportant : styleDirs).push([prop, expr ? dirValue(expr) : J(sv)]);
      } else if (ns === 'use' || ns === 'transition' || ns === 'in' || ns === 'out') {
        if (!IDENT.test(name)) c.fail(a, `${ns}:${name}: the ${ns === 'use' ? 'action' : 'transition'} must be an identifier in scope`);
        const f = ns === 'transition' ? ', 3' : ns === 'in' ? ', 1' : ns === 'out' ? ', 2' : '';
        op(expr ? [`${h(ns === 'use' ? 'use' : 'transition')}(${el()}, ${name}, () => `, ...p(expr), `${f});`] : [`${h(ns === 'use' ? 'use' : 'transition')}(${el()}, ${name}${f ? `, undefined${f}` : ''});`]);
      } else if (ns === 'bind') {
        if (!expr) c.fail(a, 'bind:x takes an expression: bind:x={signal}');
        const helper = BIND_HELPERS.get(name);
        if (helper) op([`${h(helper)}(${el()}, `, ...p(expr), ');']);
        else if (name === 'group') { if (!flags.hasValueAttr) c.fail(a, 'bind:group needs a value on the same element'); groupSig = `_g$${++c.uid}`; op([`const ${groupSig} = `, ...p(expr), ';']); }
        else if (SIZE_BINDS.has(name)) op([`${h('bindSize')}(${el()}, ${J(name)}, `, ...p(expr), ');']);
        else c.fail(a, `bind:${name} is not supported on <${tag}>`);
      } else if (ns !== null) c.fail(a, `${ns}:${name} is not supported`);
      else if (name === 'ref') { if (!expr) c.fail(a, 'ref takes an expression'); op([`${h('ref')}(${el()}, `, ...p(expr), ');']); }
      else if (name === 'use') {
        if (!expr) c.fail(a, 'use takes an expression');
        const x = bare(expr);
        if (x.type === 'ArrayExpression' && x.elements.length === 2 && x.elements[0] && x.elements[0].type !== 'ArrayExpression' && x.elements[0].type !== 'SpreadElement' && x.elements[1]?.type !== 'SpreadElement')
          op([`${h('use')}(${el()}, `, ...p(x.elements[0]), ', () => ', ...p(x.elements[1]), ');']);
        else op([`${h('useValue')}(${el()}, `, ...p(expr), ');']);
      } else if (name === 'key') c.fail(a, 'key is not supported (use <For key={...}>)');
      else if (name === 'children') c.fail(a, 'pass children as JSX children');
      else if (flags.hasSpread) {
        const v = `_p$${++c.uid}`, k = propKey(name === 'className' ? 'class' : name);
        op(expr && (isDynamic(expr) || isJsx(bare(expr))) ? [`const ${v} = { get ${k}() { return `, ...p(expr), '; } };']
          : expr ? [`const ${v} = { ${k}: `, ...p(expr), ' };'] : [`const ${v} = { ${k}: ${J(this.staticValue(a))} };`]);
        spreadParts.push(v);
      } else if (name === 'class' || name === 'className') {
        if (this.staticValue(a) === undefined) {
          if (flags.hasClassDir) classAccessor = accessor(expr);
          else op([`${h('className')}(${el()}, () => `, ...p(expr), `${c.scope ? `, ${J(c.scope)}` : ''});`]);
        }
      } else if (name.length > 2 && name.startsWith('on')) {
        const { type, capture } = eventOf(name.slice(2).toLowerCase());
        if (!expr) c.fail(a, `${name} takes a handler`);
        const handler: Chunk[] = isDynamic(expr) ? ['function (e) { const h = ', ...p(expr), '; return h == null ? undefined : h.call(this, e); }'] : p(expr);
        if (!capture && DELEGATED.has(type)) { c.events.add(type); op([`${el()}.$$${type} = `, ...handler, ';']); }
        else op([`${h('setEvent')}(${el()}, ${J(type)}, `, ...handler, `${capture ? ', true' : ''});`]);
      } else if (name === 'style') {
        const sv = this.staticValue(a);
        if (sv === undefined) styleAccessor = accessor(expr);
        else if (flags.hasStyleDir) styleAccessor = sv === null || sv === false ? 'null' : J(String(sv));
      } else if (tag === 'select' && name === 'value') {
        op(expr ? [`${h('selectValue')}(${el()}, () => `, ...p(expr), ');'] : [`${h('selectValue')}(${el()}, () => ${J(this.staticValue(a))});`]);
      } else {
        const sv = this.staticValue(a), prop = !svg ? PROPS.get(name.toLowerCase()) : undefined;
        if (typeof sv === 'boolean' && a.value != null && !BOOLEAN_ATTRS.has(name.toLowerCase())) { op([`${h('setAttribute')}(${el()}, ${J(name)}, ${sv});`]); continue; }
        if (sv !== undefined && !(tag === 'textarea' && name === 'value')) {
          if (flags.needsGroup && name === 'value') groupValue ??= `() => ${J(sv)}`;
          if (!propOnly(a, name, svg)) continue;
        }
        if (flags.needsGroup && name === 'value') { groupValue = accessor(expr); op([`${h('prop')}(${el()}, "value", ${groupValue});`]); continue; }
        const val: Chunk[] = expr ? p(expr) : [J(sv)];
        if (prop) {
          if (expr && isDynamic(expr)) op([`${h('prop')}(${el()}, ${J(prop)}, () => `, ...val, ');']);
          else if (prop === 'value' || prop === 'checked') op([`${h(prop === 'value' ? 'setValue' : 'setChecked')}(${el()}, `, ...val, ');']);
          else op([`${el()}.${prop} = `, ...val, ';']);
        } else if (expr && isDynamic(expr)) op([`${h('attr')}(${el()}, ${J(name)}, () => `, ...val, ');']);
        else op([`${h('setAttribute')}(${el()}, ${J(name)}, `, ...val, ');']);
      }
    }

    if (groupSig !== null) op([`${h('bindGroup')}(${el()}, ${groupSig}, ${groupValue ?? '() => undefined'});`]);
    const dirs = dirObj(classDirs), sdirs = dirObj(styleDirs), simp = dirObj(styleImportant), scopeArg = c.scope ? J(c.scope) : 'undefined';
    if (!spreadParts.length && (styleAccessor !== null || sdirs !== null || simp !== null)) {
      const args = [styleAccessor ?? '""', ...(sdirs !== null || simp !== null ? [sdirs ?? 'undefined'] : []), ...(simp !== null ? [simp] : [])];
      op([`${h('bindStyle')}(${el()}, ${args.join(', ')});`]);
    }
    if (spreadParts.length) {
      const props = spreadParts.length === 1 ? spreadParts[0]! : `${h('mergeProps')}(${spreadParts.join(', ')})`;
      const extra = simp ? `, ${dirs ?? 'undefined'}, ${sdirs ?? 'undefined'}, ${simp}` : sdirs ? `, ${dirs ?? 'undefined'}, ${sdirs}` : dirs ? `, ${dirs}` : '';
      op([`${h('spread')}(${el()}, ${props}, ${scopeArg}${extra});`]);
    } else if (classAccessor !== null || (dirs && flags.classDyn)) {
      op([`${h('className')}(${el()}, ${classAccessor ?? '() => undefined'}, ${scopeArg}${dirs ? `, ${dirs}` : ''});`]);
    }
    for (const child of n.children as Node[]) this.emitChild(child, t, markers, svg && tag !== 'foreignObject', shapes);
  }

  emitChild(child: Node, t: TNode, markers: Map<Node, TNode | null | undefined>, svg: boolean, shapes: ShapeMap): void {
    const c = this.c;
    if (child.type === 'JSXFragment') { for (const x of child.children) this.emitChild(x, t, markers, svg, shapes); return; }
    if (child.type === 'JSXElement' && !isComponentTag(child.openingElement.name)) return void this.emit(child, svg, shapes);
    const node = child.type === 'JSXExpressionContainer' ? child.expression : child, run = c.runs.get(node);
    if (run !== undefined && markers.has(node)) return void this.ops.push([`${c.h('run')}(${this.ref(markers.get(node)!)}, `, ...c.runParts(run, svg), ');']);
    if (c.runMembers.has(node) || !markers.has(node)) return;
    const marker = markers.get(node), value = child.type === 'JSXElement' ? c.jsx(child, svg) : c.childValue(node, svg);
    this.ops.push([`${c.h('insert')}(${this.ref(t)}, `, ...value, `${marker === undefined ? '' : marker === null ? ', null' : `, ${this.ref(marker)}`});`]);
  }
}

class Compiler {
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
  constructor(code: string, scope: string | undefined, known: Knowledge) { this.code = code; this.scope = scope; this.known = known; }

  isBlock(n: Node): boolean {
    const b = bare(n);
    if (!b || typeof b !== 'object') return false;
    if (isJsx(b) || jsxWithin(b).length > 0) return true;
    switch (b.type) {
      case 'Identifier': return this.known.snippets.has(b.name);
      case 'CallExpression': { const cal = bare(b.callee); if (cal.type === 'Identifier') return this.known.snippets.has(cal.name); const m = memberName(cal); return m !== null && this.known.snippetProps.has(m); }
      case 'ChainExpression': return this.isBlock(b.expression);
      case 'ConditionalExpression': return this.isBlock(b.consequent) || this.isBlock(b.alternate);
      case 'LogicalExpression': return this.isBlock(b.left) || this.isBlock(b.right);
      case 'SequenceExpression': return this.isBlock(b.expressions[b.expressions.length - 1]);
    }
    const m = memberName(b);
    return m !== null && this.known.snippetProps.has(m);
  }

  branchValue(n: Node, svg: boolean): Chunk[] {
    const b = bare(n);
    if (isJsx(b)) return this.jsx(b, svg);
    if (b.type === 'ConditionalExpression' || (b.type === 'LogicalExpression' && b.operator === '&&')) return this.childValue(b, svg);
    return isDynamic(n) ? ['() => ', ...this.paren(n, svg)] : this.paren(n, svg);
  }

  h(name: string): string { this.helpers.add(name); return `_$${name}`; }

  template(html: string, wrapSvg: boolean): string {
    const key = `${wrapSvg ? '1' : '0'}:${html}`;
    let id = this.templateIds.get(key);
    if (id === undefined) {
      id = `_tmpl$${this.templates.length + 1}`;
      this.templateIds.set(key, id);
      this.templates.push(`const ${id} = /*#__PURE__*/${this.h('template')}(${J(html)}${wrapSvg ? ', 1' : ''});`);
    }
    return id;
  }

  fail(n: Node, msg: string): never {
    const before = this.code.slice(0, n.start);
    throw new CompileError(`${msg} (${before.split('\n').length}:${n.start - before.lastIndexOf('\n')})`);
  }

  expr(n: Node, svg: boolean): Chunk[] {
    if (isJsx(n)) return this.jsx(n, svg);
    const out: Chunk[] = [];
    let pos = n.start;
    for (const j of jsxWithin(n)) { if (j.start > pos) out.push({ s: pos, e: j.start }); out.push(...this.jsx(j, svg)); pos = j.end; }
    if (n.end > pos) out.push({ s: pos, e: n.end });
    return out;
  }

  paren(n: Node, svg: boolean): Chunk[] { return ['(', ...this.expr(n, svg), ')']; }

  jsx(n: Node, svg: boolean): Chunk[] {
    if (n.type === 'JSXFragment') return this.fragment(n.children, svg);
    const opening = n.openingElement;
    if (isComponentTag(opening.name)) return this.component(n, svg);
    if (opening.name.type !== 'JSXIdentifier') this.fail(n, `<${tagName(opening.name)}> is not supported`);
    return this.element(n, svg);
  }

  items(children: Node[]): Item[] {
    const out: Item[] = [], flat = this.rawItems(children);
    const textLike = (it: Item) => it.kind === 'text' || (it.kind === 'dyn' && it.node.type !== 'JSXElement' && !this.isBlock(it.node));
    for (let i = 0; i < flat.length; ) {
      if (!textLike(flat[i]!)) { out.push(flat[i++]!); continue; }
      let j = i;
      while (j < flat.length && textLike(flat[j]!)) j++;
      const seg = flat.slice(i, j), exprs = seg.filter((it): it is { kind: 'dyn'; node: Node } => it.kind === 'dyn');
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
    return ['[', ...joinChunks(parts.map((pt) => ('text' in pt ? [J(pt.text)] : ['() => ', ...this.paren(pt.node, svg)]))), ']'];
  }

  rawItems(children: Node[]): Item[] {
    const out: Item[] = [];
    const pushText = (t: string) => { const last = out[out.length - 1]; if (last?.kind === 'text') last.text += t; else out.push({ kind: 'text', text: t }); };
    for (const c of children) {
      if (c.type === 'JSXText') { const t = cleanJsxText(c.value); if (t) pushText(this.decode(c, t)); }
      else if (c.type === 'JSXExpressionContainer') {
        if (c.expression.type === 'JSXEmptyExpression') continue;
        const lit = literal(c.expression);
        if (lit && (typeof lit.value === 'string' || typeof lit.value === 'number')) pushText(String(lit.value));
        else if (!lit) out.push({ kind: 'dyn', node: c.expression });
      } else if (c.type === 'JSXFragment') { for (const it of this.rawItems(c.children)) it.kind === 'text' ? pushText(it.text) : out.push(it); }
      else if (c.type === 'JSXElement') out.push({ kind: isComponentTag(c.openingElement.name) ? 'dyn' : 'el', node: c });
      else if (c.type === 'JSXSpreadChild') this.fail(c, 'spread children are not supported');
    }
    return out;
  }

  decode(n: Node, raw: string): string {
    const bad = raw.match(/&([A-Za-z][A-Za-z0-9]*);/g)?.find((m) => decodeEntities(m) === m);
    if (bad) this.fail(n, `unknown HTML entity ${bad} (write the character, or {'\\u....'})`);
    return decodeEntities(raw);
  }

  childValue(n: Node, svg: boolean): Chunk[] {
    const e = bare(n);
    if (isJsx(e)) return this.jsx(e, svg);
    if (e.type === 'ConditionalExpression') {
      if (isDynamic(e.test)) return this.isBlock(e) ? this.conditional(e, svg) : ['() => ', ...this.paren(n, svg)];
      if (this.isBlock(e)) return ['(', ...this.paren(e.test, svg), ' ? ', ...this.childValue(e.consequent, svg), ' : ', ...this.childValue(e.alternate, svg), ')'];
    }
    if (e.type === 'LogicalExpression' && e.operator === '&&') {
      const dynLeft = isDynamic(e.left), block = this.isBlock(e.right);
      if (dynLeft && block) {
        const c = `_c$${++this.uid}`;
        return [`(() => { const ${c} = ${this.h('cond')}(() => `, ...this.paren(e.left, svg), `); return ${this.h('memo')}(() => ${c}() ? `, ...this.branchValue(e.right, svg), ` : null); })()`];
      }
      if (!dynLeft && block) return ['(', ...this.paren(e.left, svg), ' ? ', ...this.childValue(e.right, svg), ' : null)'];
      return [dynLeft || isDynamic(e.right) ? '() => (' : '(', ...this.paren(e.left, svg), ' ? ', ...this.paren(e.right, svg), ' : null)'];
    }
    return isDynamic(n) ? ['() => ', ...this.paren(n, svg)] : this.paren(n, svg);
  }

  conditional(e: Node, svg: boolean): Chunk[] {
    const lets: string[] = [], first = `_c$${++this.uid}`;
    const branch = (n: Node): Chunk[] => {
      const b = bare(n);
      if (b.type === 'ConditionalExpression' && isDynamic(b.test)) {
        const c = `_c$${++this.uid}`; lets.push(c);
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
      it.kind === 'text' ? [J(it.text)] : it.kind === 'el' ? this.element(it.node, svg)
        : it.kind === 'run' ? [`${this.h('runNode')}(`, ...this.runParts(it.parts, svg), ')'] : this.childValue(it.node, svg));
    return parts.length === 1 ? parts[0]! : ['[', ...joinChunks(parts), ']'];
  }

  component(n: Node, svg: boolean): Chunk[] {
    const opening = n.openingElement, segments: Chunk[][] = [], name = tagName(opening.name);
    let obj: Chunk[] | null = null;
    const prop = (chunks: Chunk[]) => { obj = obj ? [...obj, ', ', ...chunks] : ['{ ', ...chunks]; };
    const close = () => { if (obj) { obj.push(' }'); segments.push(obj); obj = null; } };
    for (const a of opening.attributes) {
      if (a.type === 'JSXSpreadAttribute') {
        close(); const arg = a.argument;
        segments.push(isDynamic(arg) && hasCall(arg) && !containsJsx(arg) ? [`${this.h('derive')}(() => `, ...this.paren(arg, svg), ')']
          : isDynamic(arg) ? ['() => ', ...this.paren(arg, svg)] : this.paren(arg, svg));
        continue;
      }
      const { ns, name: key } = attrName(a);
      if (ns === 'bind') {
        if (a.value?.type !== 'JSXExpressionContainer') this.fail(a, 'bind: takes an expression: bind:x={signal}');
        close(); segments.push([`${this.h('bound')}(${J(key)}, `, ...this.paren(a.value.expression, svg), ')']); continue;
      }
      if (ns !== null) this.fail(a, `${ns}:${key} is not supported on a component`);
      if (key === 'children') this.fail(a, 'pass children as JSX children');
      if (key === 'ref' && name !== 'Dynamic') this.fail(a, 'ref is not supported on a component (pass a callback prop)');
      const k = propKey(key);
      if (a.value == null) prop([`${k}: true`]);
      else if (a.value.type === 'Literal' || a.value.type === 'StringLiteral') prop([`${k}: ${J(this.decode(a.value, a.value.value))}`]);
      else if (a.value.type === 'JSXExpressionContainer') {
        const x = a.value.expression;
        if (x.type === 'JSXEmptyExpression') this.fail(a, 'empty attribute expression');
        if (evaluatesJsx(x)) prop([`get ${k}() { return ${this.h('propJsx')}(this, ${J(key)}, () => `, ...this.paren(x, svg), '); }']);
        else if (isDynamic(x) && !containsJsx(x) && needsDerived(x)) prop([`get ${k}() { return ${this.h('propMemo')}(this, ${J(key)}, () => `, ...this.paren(x, svg), '); }']);
        else if (isDynamic(x)) prop([`get ${k}() { return `, ...this.paren(x, svg), '; }']);
        else prop([`${k}: `, ...this.paren(x, svg)]);
      } else if (isJsx(a.value)) prop([`get ${k}() { return ${this.h('propJsx')}(this, ${J(key)}, () => `, ...this.jsx(a.value, svg), '); }']);
    }
    if (name === 'Dynamic' && this.scope) prop([`$$scope: ${J(this.scope)}`]);
    const kids = this.componentChildren(n, svg);
    if (kids) prop(['children: ', ...kids]);
    close();
    const props: Chunk[] = segments.length === 0 ? ['{}'] : segments.length === 1 && segments[0]![0] === '{ ' ? segments[0]! : [`${this.h('mergeProps')}(`, ...joinChunks(segments), ')'];
    return [`${this.h('createComponent')}(`, { s: opening.name.start, e: opening.name.end }, ', ', ...props, ')'];
  }

  componentChildren(n: Node, svg: boolean): Chunk[] | null {
    const kids = n.children as Node[];
    const meaningful = kids.filter((c) => !(c.type === 'JSXText' && !cleanJsxText(c.value)) && !(c.type === 'JSXExpressionContainer' && c.expression.type === 'JSXEmptyExpression'));
    if (meaningful.length === 0) return null;
    if (meaningful.length === 1 && meaningful[0].type === 'JSXExpressionContainer') {
      const x = bare(meaningful[0].expression);
      if (isFunctionExpr(x) || x.type === 'Identifier') return this.paren(meaningful[0].expression, svg);
    }
    const items = this.items(kids);
    return items.length === 1 && items[0]!.kind === 'text' ? [J(items[0]!.text)] : ['() => (', ...this.fragment(kids, svg), ')'];
  }

  element(n: Node, svgCtx: boolean): Chunk[] {
    const tag = n.openingElement.name.name as string, svg = svgCtx || (SVG.has(tag) && tag !== 'svg');
    return new Template(this, svg && tag !== 'svg').build(n, svgCtx || tag === 'svg' || SVG.has(tag));
  }
}

function extractCss(program: Node, code: string, s: MagicString, runtime: string): string | undefined {
  let local: string | null = null;
  for (const st of program.body) {
    if (st.type === 'ImportDeclaration' && (st.source.value === 'fw' || st.source.value === runtime))
      for (const sp of st.specifiers) if (sp.type === 'ImportSpecifier' && (sp.imported.name ?? sp.imported.value) === 'css') local = sp.local.name;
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

function apply(s: MagicString, start: number, end: number, chunks: Chunk[]): void {
  let pos = start, buf = '';
  const flush = (to: number) => { if (to > pos) buf ? s.overwrite(pos, to, buf) : s.remove(pos, to); else if (buf) s.appendLeft(to, buf); buf = ''; };
  for (const ch of chunks) {
    if (typeof ch === 'string') { buf += ch; continue; }
    if (ch.s < pos) throw new CompileError('internal: out-of-order chunk');
    flush(ch.s); pos = ch.e;
  }
  flush(end);
}

/** Compiles the JSX and `css` tags of a `.tsx` module. */
export function transformJsx(code: string, id: string, options: JsxOptions = {}): JsxResult {
  const runtime = options.runtime ?? 'fw/internal';
  const parsed = parseSync(id, code, { sourceType: 'module', lang: 'tsx' } as any);
  if (parsed.errors.length) throw new CompileError(`${id}: ${(parsed.errors[0] as any).message}`);
  const program = parsed.program as Node, s = new MagicString(code), css = extractCss(program, code, s, runtime);
  const c = new Compiler(code, css !== undefined ? options.scope : undefined, analyze(program));
  try {
    const roots: Node[] = [], visit = (n: Node) => (isJsx(n) ? roots.push(n) : eachChild(n, visit));
    eachChild(program, visit);
    for (const r of roots) apply(s, r.start, r.end, c.jsx(r, false));
  } catch (e) { if (e instanceof CompileError) throw new Error(`${id}: ${e.message}`); throw e; }
  const head: string[] = [];
  if (c.helpers.size || c.events.size) {
    if (c.events.size) c.helpers.add('delegateEvents');
    head.push(`import { ${[...c.helpers].sort().map((h) => `${h} as _$${h}`).join(', ')} } from ${J(runtime)};`);
  }
  head.push(...c.templates);
  if (head.length) s.prepend(head.join('\n') + '\n');
  if (c.events.size) s.append(`\n_$delegateEvents(${J([...c.events].sort())});\n`);
  return { code: s.toString(), map: s.generateMap({ hires: true, source: id, includeContent: true }), css };
}
