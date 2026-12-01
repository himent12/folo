// Scoped CSS with Svelte 5's semantics (first scoped compound gets `.scope`, later ones `:where(.scope)`,
// nested local rules `:where(.scope)`, `:global` unscoped, `:is/:where/:has` scoped, complex `:not` scoped,
// `@keyframes` and `animation(-name)` prefixed unless `-global-`).

import postcss, { type AtRule, type ChildNode, type Container, type Declaration, type Rule } from 'postcss';
import selectorParser from 'postcss-selector-parser';

type SNode = selectorParser.Node;
type Selector = selectorParser.Selector;
type Pseudo = selectorParser.Pseudo;
type Spec = [number, number, number];

interface Rel {
  comb: selectorParser.Combinator | null;
  nodes: SNode[];
  global: boolean;
  globalLike: boolean;
  scoped: boolean;
}

interface RuleInfo {
  parent: RuleInfo | null;
  complexes: { sel: Selector; rels: Rel[] }[];
  globalBlock: boolean;
  hasLocal: boolean;
  root: selectorParser.Root;
}

const VIEW_TRANSITION = new Set(['view-transition', 'view-transition-group', 'view-transition-old', 'view-transition-new', 'view-transition-image-pair']);
const SCOPED_PSEUDOS = new Set(['is', 'where', 'has', 'not']);
const SPEC_PSEUDOS = new Set(['is', 'not', 'has', 'matches', 'any', 'nth-child', 'nth-last-child']);
const LEGACY_ELEMENTS = new Set(['before', 'after', 'first-line', 'first-letter']);
const PREFIX = /^-((webkit)|(moz)|(o)|(ms))-/;

const isPseudo = (n: SNode): n is Pseudo => n.type === 'pseudo';
const isElement = (n: SNode) => isPseudo(n) && n.value.startsWith('::');
const isPseudoClass = (n: SNode): n is Pseudo => isPseudo(n) && !isElement(n);
const pname = (n: Pseudo) => n.value.replace(/^::?/, '').toLowerCase();
const hasArgs = (n: Pseudo) => n.nodes.length > 0;
const isGlobalPseudo = (n: SNode): n is Pseudo => isPseudoClass(n) && pname(n) === 'global';
const parseSelector = (s: string): selectorParser.Root => selectorParser().astSync(s, { lossless: true });

/** Splits a complex selector into Svelte's relative selectors (a combinator and a compound). */
function split(sel: Selector): Rel[] {
  const rels: Rel[] = [];
  let cur: Rel = { comb: null, nodes: [], global: false, globalLike: false, scoped: false };
  for (const n of sel.nodes) {
    if (n.type === 'comment') continue;
    if (n.type === 'combinator') {
      if (cur.nodes.length || rels.length || cur.comb) rels.push(cur);
      cur = { comb: n, nodes: [], global: false, globalLike: false, scoped: false };
      continue;
    }
    cur.nodes.push(n);
  }
  rels.push(cur);
  return rels.filter((r) => r.nodes.length > 0);
}

function complexRels(sel: Selector): Rel[] {
  const rels = split(sel);
  for (const r of rels) {
    r.global = relIsGlobal(r, false);
    if (r.nodes.every(isPseudo)) {
      const first = r.nodes[0] as Pseudo;
      if ((!isElement(first) && pname(first) === 'host') || (isElement(first) && VIEW_TRANSITION.has(pname(first)))) r.globalLike = true;
    }
    if (r.nodes.some((s) => isPseudoClass(s) && pname(s) === 'root') && !r.nodes.some((s) => isPseudoClass(s) && pname(s) === 'has')) r.globalLike = true;
  }
  return rels;
}

/** Svelte's `is_unscoped_pseudo_class`. */
function unscopedPseudoClass(n: SNode): boolean {
  if (!isPseudoClass(n)) return false;
  const name = pname(n);
  if (!hasArgs(n)) return true;
  if (name !== 'has' && name !== 'is' && name !== 'where' && (name !== 'not' || (n.nodes as Selector[]).every((c) => split(c).length === 1))) return true;
  return (n.nodes as Selector[]).every((c) => complexRels(c).every((r) => r.global));
}

/** Svelte's `is_global` (`outer = false`) and `is_outer_global` (`outer = true`). */
function relIsGlobal(r: Rel, outer: boolean): boolean {
  const first = r.nodes[0];
  if (!first || !isGlobalPseudo(first)) return false;
  return !hasArgs(first) || r.nodes.every((s) => (outer ? isPseudo(s) : unscopedPseudoClass(s) || isElement(s)));
}

/** Svelte's `truncate`: drops trailing global relatives, then marks remaining local ones scoped. */
function markScoped(rels: Rel[]): void {
  let i = rels.length - 1;
  while (i >= 0) {
    const r = rels[i]!;
    if (!r.globalLike && !(isGlobalPseudo(r.nodes[0]!) && !hasArgs(r.nodes[0]!)) && !r.global) break;
    i--;
  }
  for (let k = 0; k <= i; k++) if (!relIsGlobal(rels[k]!, true) && !rels[k]!.globalLike) rels[k]!.scoped = true;
}

class Scoper {
  readonly hash: string;
  readonly keyframes: string[] = [];
  constructor(hash: string) {
    this.hash = hash;
  }

  modifier(bumped: boolean): SNode {
    const cls = selectorParser.className({ value: this.hash });
    return bumped ? selectorParser.pseudo({ value: ':where', nodes: [selectorParser.selector({ nodes: [cls], value: '' })] }) : cls;
  }

  info(rule: Rule, parent: RuleInfo | null): RuleInfo {
    const root = parseSelector(rule.selector);
    const complexes = root.nodes.map((sel) => ({ sel, rels: complexRels(sel) }));
    let globalBlock = false;
    for (const { rels } of complexes) {
      let afterMarker = false;
      for (const r of rels) {
        if (afterMarker) r.globalLike = true;
        if (r.nodes.findIndex((n) => isGlobalPseudo(n) && !hasArgs(n)) === 0) globalBlock = afterMarker = true;
      }
    }
    const hasLocal = complexes.some(({ rels }) => !rels.every((r) => r.global || r.globalLike));
    return { parent, complexes, globalBlock, hasLocal, root };
  }

  run(root: postcss.Root): void {
    const collect = (node: Container, inGlobal: boolean) => {
      node.each((child: ChildNode) => {
        if (child.type === 'atrule') {
          if (child.name.replace(PREFIX, '') === 'keyframes') {
            const name = child.params.trim();
            if (!name.startsWith('-global-') && !inGlobal) this.keyframes.push(name);
          } else if (child.nodes) collect(child, inGlobal);
        } else if (child.type === 'rule') {
          const block = parseSelector(child.selector).nodes.some((s) => split(s).some((r) => isGlobalPseudo(r.nodes[0]!) && !hasArgs(r.nodes[0]!)));
          collect(child, inGlobal || block);
        }
      });
    };
    collect(root, false);
    this.container(root, null, false);
  }

  container(node: Container, parent: RuleInfo | null, inGlobal: boolean): void {
    for (const child of [...(node.nodes ?? [])]) {
      if (child.type === 'atrule') this.atrule(child, parent, inGlobal);
      else if (child.type === 'rule') this.rule(child, parent, inGlobal);
      else if (child.type === 'decl') this.decl(child);
    }
  }

  atrule(node: AtRule, parent: RuleInfo | null, inGlobal: boolean): void {
    if (node.name.replace(PREFIX, '') === 'keyframes') {
      const name = node.params.trim();
      if (name.startsWith('-global-')) node.params = node.params.replace('-global-', '');
      else if (!inGlobal) node.params = node.params.replace(name, `${this.hash}-${name}`);
    } else if (node.nodes) this.container(node, parent, inGlobal);
  }

  decl(node: Declaration): void {
    const prop = node.prop.toLowerCase().replace(PREFIX, '');
    if (prop !== 'animation' && prop !== 'animation-name') return;
    const value = node.value + ';';
    let out = '';
    let name = '';
    for (let i = 0; i < value.length; i++) {
      const ch = value[i]!;
      if (/^[\s,;}]$/.test(ch)) {
        out += (this.keyframes.includes(name) ? `${this.hash}-` : '') + name;
        if (ch === ';' || ch === '}') {
          out += value.slice(i, -1);
          break;
        }
        out += ch;
        name = '';
      } else name += ch;
    }
    node.value = out;
  }

  rule(rule: Rule, parent: RuleInfo | null, inGlobal: boolean): void {
    const info = this.info(rule, parent);
    if (inGlobal) {
      for (const { rels } of info.complexes) this.stripGlobals(rels);
      rule.selector = info.root.toString();
      this.container(rule, info, true);
      return;
    }
    if (info.globalBlock && info.complexes.length === 1 && info.complexes[0]!.rels.length === 1 && info.complexes[0]!.rels[0]!.nodes.length === 1) {
      this.container(rule, info, true);
      rule.replaceWith(...(rule.nodes ?? []));
      return;
    }
    let bumped = false;
    for (let r = parent; r !== null; r = r.parent) if (r.hasLocal) bumped = true;
    for (const { sel, rels } of info.complexes) {
      markScoped(rels);
      this.complex(sel, rels, { bumped }, parent !== null);
    }
    rule.selector = info.root.toString();
    this.container(rule, info, info.globalBlock);
  }

  /** Svelte's ComplexSelector visitor: modifiers on scoped relatives, `:global` removed, then pseudo arguments. */
  complex(sel: Selector, rels: Rel[], state: { bumped: boolean }, nested: boolean, inNot = false): void {
    const before = state.bumped;
    const pseudos: { p: Pseudo; name: string }[] = [];
    for (const r of rels)
      for (const n of r.nodes) {
        if (isPseudoClass(n) && hasArgs(n) && SCOPED_PSEUDOS.has(pname(n))) pseudos.push({ p: n, name: pname(n) });
      }
    for (const r of rels) {
      if (r.global) {
        const g = r.nodes[0] as Pseudo;
        if (!hasArgs(g)) {
          if (nested && r.comb === null) g.parent!.insertBefore(g, selectorParser.nesting({ value: '&' }));
          if (r.comb && r.comb.value.trim() === '') r.comb.remove();
          g.remove();
          if (r.nodes[1] && !r.comb) r.nodes[1].spaces.before = g.spaces.before;
        } else this.unwrap(g, sel);
        continue;
      }
      if (r.scoped && !(r.nodes.length === 1 && isPseudo(r.nodes[0]!) && (pname(r.nodes[0]!) === 'is' || pname(r.nodes[0]!) === 'where')) && !r.nodes.some((n) => n.type === 'nesting')) {
        const mod = this.modifier(state.bumped);
        state.bumped = true;
        for (let i = r.nodes.length - 1; i >= 0; i--) {
          const n = r.nodes[i]!;
          if (isPseudo(n)) {
            if (i === 0 && pname(n) !== 'root' && pname(n) !== 'host') {
              mod.spaces.before = n.spaces.before;
              n.spaces.before = '';
              n.parent!.insertBefore(n, mod);
            }
            continue;
          }
          if (n.type === 'universal' && !(n as { namespace?: unknown }).namespace) {
            mod.spaces.before = n.spaces.before;
            mod.spaces.after = n.spaces.after;
            n.replaceWith(mod);
          } else {
            mod.spaces.after = n.spaces.after;
            n.spaces.after = '';
            n.parent!.insertAfter(n, mod);
          }
          break;
        }
      }
      for (const n of [...r.nodes]) if (isGlobalPseudo(n) && n.parent) this.unwrap(n, sel);
    }
    for (const { p, name } of pseudos) {
      for (const arg of p.nodes as Selector[]) {
        const argRels = complexRels(arg);
        if (!inNot && (name !== 'not' || argRels.length > 1)) markScoped(argRels);
        this.complex(arg, argRels, state, nested, inNot || name === 'not');
      }
    }
    state.bumped = before;
  }

  /** `:global(x)` → `x` (in place). */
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
    for (const n of inner) {
      g.parent!.insertAfter(ref, n);
      ref = n;
    }
    g.remove();
  }

  stripGlobals(rels: Rel[]): void {
    for (const r of rels) {
      for (const n of [...r.nodes]) {
        if (!isGlobalPseudo(n) || !n.parent) continue;
        if (!hasArgs(n) && r.comb && r.comb.value.trim() === '' && n === r.nodes[0]) r.comb.remove();
        this.unwrap(n, n.parent as Selector);
      }
      for (const n of r.nodes) {
        if (isPseudo(n) && hasArgs(n) && SCOPED_PSEUDOS.has(pname(n))) for (const arg of n.nodes as Selector[]) this.stripGlobals(complexRels(arg));
      }
    }
  }
}

/** Scopes a component's CSS (`css\`\``) with `hash` as Svelte 5 would. */
export function scopeCss(css: string, hash: string): string {
  const root = postcss.parse(css);
  new Scoper(hash).run(root);
  return root.toString();
}

/** Specificity [a, b, c] of one complex selector, per Selectors 4 (`:where` 0, `:is/:not/:has` their most specific). */
export function specificity(selector: string): Spec {
  const of = (sel: Selector): Spec => {
    let a = 0, b = 0, c = 0;
    for (const n of sel.nodes) {
      if (n.type === 'id') a++;
      else if (n.type === 'class' || n.type === 'attribute') b++;
      else if (n.type === 'tag') c++;
      else if (n.type === 'pseudo') {
        const name = pname(n);
        if (isElement(n) || LEGACY_ELEMENTS.has(name)) c++;
        else if (name === 'where') continue;
        else if (SPEC_PSEUDOS.has(name) && hasArgs(n)) {
          let best: Spec = [0, 0, 0];
          if (name.startsWith('nth')) b++;
          else for (const s of n.nodes as Selector[]) {
            const sp = of(s);
            if ((sp[0] - best[0] || sp[1] - best[1] || sp[2] - best[2]) > 0) best = sp;
          }
          a += best[0]; b += best[1]; c += best[2];
        } else b++;
      }
    }
    return [a, b, c];
  };
  return of(parseSelector(selector).nodes[0]!);
}
