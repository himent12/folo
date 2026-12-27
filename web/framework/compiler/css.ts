// Scoped CSS with Svelte 5's exact selector rewriting and specificity semantics.
import postcss, { type AtRule, type ChildNode, type Container, type Declaration, type Rule } from 'postcss';
import selectorParser from 'postcss-selector-parser';

type SNode = selectorParser.Node;
type Selector = selectorParser.Selector;
type Pseudo = selectorParser.Pseudo;
interface Rel { comb: selectorParser.Combinator | null; nodes: SNode[]; global: boolean; globalLike: boolean; scoped: boolean }
interface RuleInfo { parent: RuleInfo | null; complexes: { sel: Selector; rels: Rel[] }[]; globalBlock: boolean; hasLocal: boolean; root: selectorParser.Root }

const VIEW_TRANSITION = new Set(['view-transition', 'view-transition-group', 'view-transition-old', 'view-transition-new', 'view-transition-image-pair']);
const SCOPED_PSEUDOS = new Set(['is', 'where', 'has', 'not']), PREFIX = /^-(?:webkit|moz|o|ms)-/;

const isPseudo = (n: SNode): n is Pseudo => n.type === 'pseudo';
const isElement = (n: SNode) => isPseudo(n) && n.value.startsWith('::');
const isPseudoClass = (n: SNode): n is Pseudo => isPseudo(n) && !isElement(n);
const pname = (n: Pseudo) => n.value.replace(/^::?/, '').toLowerCase();
const hasArgs = (n: Pseudo) => n.nodes.length > 0;
const isGlobal = (n: SNode): n is Pseudo => isPseudoClass(n) && pname(n) === 'global';
const isGlobalMarker = (n: SNode): boolean => isGlobal(n) && !hasArgs(n);
const isKeyframes = (n: AtRule): boolean => n.name.replace(PREFIX, '') === 'keyframes';
const parseSelector = (s: string): selectorParser.Root => selectorParser().astSync(s, { lossless: true });
const scopedArgs = (n: SNode): Selector[] | null => (isPseudoClass(n) && hasArgs(n) && SCOPED_PSEUDOS.has(pname(n)) ? (n.nodes as Selector[]) : null);

function split(sel: Selector): Rel[] {
  const rels: Rel[] = [];
  let cur: Rel = { comb: null, nodes: [], global: false, globalLike: false, scoped: false };
  for (const n of sel.nodes) {
    if (n.type === 'comment') continue;
    if (n.type !== 'combinator') { cur.nodes.push(n); continue; }
    if (cur.nodes.length || rels.length || cur.comb) rels.push(cur);
    cur = { comb: n, nodes: [], global: false, globalLike: false, scoped: false };
  }
  return (rels.push(cur), rels.filter((r) => r.nodes.length > 0));
}

function complexRels(sel: Selector): Rel[] {
  return split(sel).map((r) => {
    r.global = relIsGlobal(r, false);
    const f = r.nodes[0];
    if (r.nodes.every(isPseudo) && ((!isElement(f!) && pname(f as Pseudo) === 'host') || (isElement(f!) && VIEW_TRANSITION.has(pname(f as Pseudo))))) r.globalLike = true;
    if (r.nodes.some((s) => isPseudoClass(s) && pname(s) === 'root') && !r.nodes.some((s) => isPseudoClass(s) && pname(s) === 'has')) r.globalLike = true;
    return r;
  });
}

function unscopedPseudoClass(n: SNode): boolean {
  if (!isPseudoClass(n)) return false;
  if (!hasArgs(n)) return true;
  const name = pname(n), args = n.nodes as Selector[];
  if (!SCOPED_PSEUDOS.has(name) || (name === 'not' && args.every((c) => split(c).length === 1))) return true;
  return args.every((c) => complexRels(c).every((r) => r.global));
}
const relIsGlobal = (r: Rel, outer: boolean): boolean => {
  const f = r.nodes[0];
  return !!f && isGlobal(f) && (!hasArgs(f) || r.nodes.every((s) => (outer ? isPseudo(s) : unscopedPseudoClass(s) || isElement(s))));
};
function markScoped(rels: Rel[]): void {
  let i = rels.length - 1;
  while (i >= 0 && (rels[i]!.globalLike || isGlobalMarker(rels[i]!.nodes[0]!) || rels[i]!.global)) i--;
  for (let k = 0; k <= i; k++) if (!relIsGlobal(rels[k]!, true) && !rels[k]!.globalLike) rels[k]!.scoped = true;
}

class Scoper {
  readonly keyframes: string[] = [];
  constructor(readonly hash: string) {}
  modifier(bumped: boolean): SNode {
    const cls = selectorParser.className({ value: this.hash });
    return bumped ? selectorParser.pseudo({ value: ':where', nodes: [selectorParser.selector({ nodes: [cls], value: '' })] }) : cls;
  }
  info(rule: Rule, parent: RuleInfo | null): RuleInfo {
    const root = parseSelector(rule.selector), complexes = root.nodes.map((sel) => ({ sel, rels: complexRels(sel) }));
    let globalBlock = false;
    for (const { rels } of complexes) {
      let after = false;
      for (const r of rels) { if (after) r.globalLike = true; if (r.nodes.findIndex(isGlobalMarker) === 0) globalBlock = after = true; }
    }
    return { parent, complexes, globalBlock, hasLocal: complexes.some(({ rels }) => !rels.every((r) => r.global || r.globalLike)), root };
  }
  run(root: postcss.Root): void {
    const collect = (node: Container, inGlobal: boolean) => node.each((ch: ChildNode) => {
      if (ch.type === 'atrule') {
        if (isKeyframes(ch)) { const n = ch.params.trim(); if (!n.startsWith('-global-') && !inGlobal) this.keyframes.push(n); }
        else if (ch.nodes) collect(ch, inGlobal);
      } else if (ch.type === 'rule') collect(ch, inGlobal || parseSelector(ch.selector).nodes.some((s) => split(s).some((r) => isGlobalMarker(r.nodes[0]!))));
    });
    collect(root, false);
    this.container(root, null, false);
  }
  container(node: Container, parent: RuleInfo | null, inGlobal: boolean): void {
    for (const ch of [...(node.nodes ?? [])]) {
      if (ch.type === 'atrule') {
        if (isKeyframes(ch)) {
          const n = ch.params.trim();
          if (n.startsWith('-global-')) ch.params = ch.params.replace('-global-', '');
          else if (!inGlobal) ch.params = ch.params.replace(n, `${this.hash}-${n}`);
        } else if (ch.nodes) this.container(ch, parent, inGlobal);
      } else if (ch.type === 'rule') this.rule(ch, parent, inGlobal);
      else if (ch.type === 'decl') this.decl(ch);
    }
  }
  decl(node: Declaration): void {
    const prop = node.prop.toLowerCase().replace(PREFIX, '');
    if (prop !== 'animation' && prop !== 'animation-name') return;
    const cut = node.value.search(/[;}]/), head = cut < 0 ? node.value : node.value.slice(0, cut);
    node.value = head.replace(/[^\s,;}]+/g, (w) => (this.keyframes.includes(w) ? `${this.hash}-${w}` : w)) + (cut < 0 ? '' : node.value.slice(cut));
  }
  rule(rule: Rule, parent: RuleInfo | null, inGlobal: boolean): void {
    const info = this.info(rule, parent);
    if (inGlobal) { for (const { rels } of info.complexes) this.stripGlobals(rels); rule.selector = info.root.toString(); return void this.container(rule, info, true); }
    if (info.globalBlock && info.complexes.length === 1 && info.complexes[0]!.rels.length === 1 && info.complexes[0]!.rels[0]!.nodes.length === 1) {
      this.container(rule, info, true); return void rule.replaceWith(...(rule.nodes ?? []));
    }
    let bumped = false;
    for (let r = parent; r !== null; r = r.parent) if (r.hasLocal) bumped = true;
    for (const { sel, rels } of info.complexes) { markScoped(rels); this.complex(sel, rels, { bumped }, parent !== null); }
    rule.selector = info.root.toString();
    this.container(rule, info, info.globalBlock);
  }
  complex(sel: Selector, rels: Rel[], state: { bumped: boolean }, nested: boolean, inNot = false): void {
    const before = state.bumped, pseudos: { args: Selector[]; name: string }[] = [];
    for (const r of rels) for (const n of r.nodes) { const args = scopedArgs(n); if (args) pseudos.push({ args, name: pname(n as Pseudo) }); }
    for (const r of rels) {
      if (r.global) {
        const g = r.nodes[0] as Pseudo;
        if (hasArgs(g)) { this.unwrap(g, sel); continue; }
        if (nested && r.comb === null) g.parent!.insertBefore(g, selectorParser.nesting({ value: '&' }));
        if (r.comb?.value.trim() === '') r.comb.remove();
        g.remove();
        if (r.nodes[1] && !r.comb) r.nodes[1].spaces.before = g.spaces.before;
        continue;
      }
      if (r.scoped && !(r.nodes.length === 1 && isPseudo(r.nodes[0]!) && (pname(r.nodes[0]!) === 'is' || pname(r.nodes[0]!) === 'where')) && !r.nodes.some((n) => n.type === 'nesting')) {
        const mod = this.modifier(state.bumped); state.bumped = true;
        for (let i = r.nodes.length - 1; i >= 0; i--) {
          const n = r.nodes[i]!;
          if (isPseudo(n)) {
            if (i === 0 && pname(n) !== 'root' && pname(n) !== 'host') { mod.spaces.before = n.spaces.before; n.spaces.before = ''; n.parent!.insertBefore(n, mod); }
            continue;
          }
          if (n.type === 'universal' && !(n as { namespace?: unknown }).namespace) { mod.spaces.before = n.spaces.before; mod.spaces.after = n.spaces.after; n.replaceWith(mod); }
          else { mod.spaces.after = n.spaces.after; n.spaces.after = ''; n.parent!.insertAfter(n, mod); }
          break;
        }
      }
      for (const n of [...r.nodes]) if (isGlobal(n) && n.parent) this.unwrap(n, sel);
    }
    for (const { args, name } of pseudos) for (const arg of args) {
      const argRels = complexRels(arg);
      if (!inNot && (name !== 'not' || argRels.length > 1)) markScoped(argRels);
      this.complex(arg, argRels, state, nested, inNot || name === 'not');
    }
    state.bumped = before;
  }
  unwrap(g: Pseudo, sel: Selector): void {
    if (!g.parent) return;
    if (!hasArgs(g)) return void g.remove();
    const args = g.nodes as Selector[];
    if (args.length > 1 && sel.nodes.filter((n) => n.type !== 'comment').length === 1) {
      for (const a of args) sel.parent!.insertBefore(sel, a.clone() as Selector);
      return void sel.remove();
    }
    const inner = args[0]!.nodes.map((n) => n.clone());
    if (inner[0]) inner[0].spaces.before = g.spaces.before;
    if (inner.length) inner[inner.length - 1]!.spaces.after = g.spaces.after;
    let ref: SNode = g;
    for (const n of inner) { g.parent!.insertAfter(ref, n); ref = n; }
    g.remove();
  }
  stripGlobals(rels: Rel[]): void {
    for (const r of rels) {
      for (const n of [...r.nodes]) {
        if (!isGlobal(n) || !n.parent) continue;
        if (!hasArgs(n) && r.comb?.value.trim() === '' && n === r.nodes[0]) r.comb.remove();
        this.unwrap(n, n.parent as Selector);
      }
      for (const n of r.nodes) { const args = scopedArgs(n); if (args) for (const arg of args) this.stripGlobals(complexRels(arg)); }
    }
  }
}

/** Scopes a component's CSS (`css\`\``) with `hash` as Svelte 5 would. */
export function scopeCss(css: string, hash: string): string { const root = postcss.parse(css); new Scoper(hash).run(root); return root.toString(); }
