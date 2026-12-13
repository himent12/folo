// AST queries (ESTree from oxc-parser) and HTML/SVG/entity helpers for the JSX compiler.
/* eslint-disable @typescript-eslint/no-explicit-any */

export type Node = any;
export interface Knowledge { snippets: Set<string>; snippetProps: Set<string> }

const set = (s: string) => new Set(s.split(' '));
const FUNCTION_TYPES = set('ArrowFunctionExpression FunctionExpression FunctionDeclaration ClassExpression ClassDeclaration');
const DYNAMIC_TYPES = set('CallExpression NewExpression MemberExpression TaggedTemplateExpression ChainExpression ImportExpression AwaitExpression YieldExpression StaticMemberExpression ComputedMemberExpression PrivateFieldExpression');
const CALL_TYPES = set('CallExpression NewExpression TaggedTemplateExpression ImportExpression AwaitExpression');
const WRAPPER_TYPES = set('TSAsExpression TSNonNullExpression TSSatisfiesExpression ParenthesizedExpression TSTypeAssertion');
const LITERAL_TYPES = set('Literal StringLiteral NumericLiteral BooleanLiteral NullLiteral');
const SKIP_KEYS = set('type start end range loc');
const isNode = (x: Node): boolean => !!x && typeof x === 'object' && typeof x.type === 'string';

export const isJsx = (n: Node): boolean => !!n && typeof n === 'object' && (n.type === 'JSXElement' || n.type === 'JSXFragment');
export const isFunctionExpr = (n: Node): boolean => n.type === 'ArrowFunctionExpression' || n.type === 'FunctionExpression';

export function eachChild(n: Node, fn: (c: Node) => void): void {
  for (const key in n) {
    if (SKIP_KEYS.has(key)) continue;
    const v = n[key];
    if (Array.isArray(v)) { for (const x of v) if (isNode(x)) fn(x); }
    else if (isNode(v)) fn(v);
  }
}

function someNode(n: Node, match: (x: Node) => boolean, stop: (x: Node) => boolean): boolean {
  if (!n || typeof n !== 'object') return false;
  if (match(n)) return true;
  if (stop(n)) return false;
  let found = false;
  eachChild(n, (c) => { if (!found && someNode(c, match, stop)) found = true; });
  return found;
}

export function jsxWithin(n: Node): Node[] {
  const out: Node[] = [];
  const visit = (c: Node) => (isJsx(c) ? out.push(c) : eachChild(c, visit));
  eachChild(n, visit);
  return out.sort((a, b) => a.start - b.start);
}

const stopAtBoundary = (x: Node) => FUNCTION_TYPES.has(x.type) || isJsx(x);
export const isDynamic = (n: Node): boolean => someNode(n, (x) => DYNAMIC_TYPES.has(x.type), stopAtBoundary);
export const hasCall = (n: Node): boolean => someNode(n, (x) => CALL_TYPES.has(x.type), stopAtBoundary);
export const containsJsx = (n: Node): boolean => isJsx(bare(n)) || jsxWithin(n).length > 0;
export const evaluatesJsx = (n: Node): boolean => someNode(n, isJsx, (x) => FUNCTION_TYPES.has(x.type));

function patternNames(p: Node, out: string[]): void {
  if (!p || typeof p !== 'object') return;
  if (p.type === 'Identifier') out.push(p.name);
  else if (p.type === 'AssignmentPattern') patternNames(p.left, out);
  else if (p.type === 'RestElement') patternNames(p.argument, out);
  else if (p.type === 'ArrayPattern') for (const e of p.elements) patternNames(e, out);
  else if (p.type === 'ObjectPattern') for (const pr of p.properties) patternNames(pr.type === 'RestElement' ? pr : pr.value, out);
  else if (p.type === 'TSParameterProperty') patternNames(p.parameter, out);
}

function isJsxType(t: Node): boolean {
  if (!t) return false;
  if (t.type === 'TSTypeAnnotation' || t.type === 'TSParenthesizedType') return isJsxType(t.typeAnnotation);
  if (t.type === 'TSTypeReference') { const n = t.typeName; return n.type === 'TSQualifiedName' && n.left.type === 'Identifier' && n.left.name === 'JSX' && n.right.name === 'Element'; }
  if (t.type === 'TSFunctionType') return isJsxType(t.returnType);
  if (t.type === 'TSUnionType') { const r = t.types.filter((x: Node) => x.type !== 'TSUndefinedKeyword' && x.type !== 'TSNullKeyword'); return r.length > 0 && r.every(isJsxType); }
  return false;
}

export function analyze(program: Node): Knowledge {
  const bindings = new Map<string, boolean>(), snippetProps = new Set(['children']);
  const bind = (name: string, s: boolean) => bindings.set(name, (bindings.get(name) ?? true) && s);
  const bindPat = (p: Node, s: boolean) => { const ns: string[] = []; patternNames(p, ns); for (const n of ns) bind(n, s); };
  const isSnippet = (init: Node) => { const b = bare(init); return !!b && (isJsx(b) || (isFunctionExpr(b) && containsJsx(b.body))); };
  const visit = (n: Node) => {
    switch (n.type) {
      case 'VariableDeclarator': bindPat(n.id, n.id.type === 'Identifier' && n.init != null && isSnippet(n.init)); break;
      case 'FunctionDeclaration': if (n.id) bind(n.id.name, jsxWithin(n.body).length > 0); break;
      case 'ClassDeclaration': if (n.id) bind(n.id.name, false); break;
      case 'ImportSpecifier': case 'ImportDefaultSpecifier': case 'ImportNamespaceSpecifier': bind(n.local.name, false); break;
      case 'CatchClause': if (n.param) bindPat(n.param, false); break;
      case 'TSPropertySignature': if (n.key?.type === 'Identifier' && isJsxType(n.typeAnnotation)) snippetProps.add(n.key.name); break;
      case 'TSMethodSignature': if (n.key?.type === 'Identifier' && isJsxType(n.returnType)) snippetProps.add(n.key.name); break;
    }
    if (FUNCTION_TYPES.has(n.type) && Array.isArray(n.params)) for (const p of n.params) bindPat(p, false);
    eachChild(n, visit);
  };
  visit(program);
  return { snippets: new Set([...bindings].filter(([, s]) => s).map(([k]) => k)), snippetProps };
}

export const memberName = (n: Node): string | null =>
  (n.type === 'MemberExpression' || n.type === 'StaticMemberExpression') && !n.computed && n.property?.type === 'Identifier' ? n.property.name : null;

export function needsDerived(x: Node): boolean {
  if (hasCall(x)) return true;
  const b = bare(x);
  if (b.type === 'TemplateLiteral') return b.expressions.some((e: Node) => isDynamic(e) && needsDerived(e));
  return b.type !== 'Identifier' && b.type !== 'MemberExpression';
}

export function bare(n: Node): Node { while (n && WRAPPER_TYPES.has(n.type)) n = n.expression; return n; }

export function literal(n: Node): { value: unknown } | null {
  n = bare(n);
  if (n.type === 'Literal' && (n.regex || n.bigint !== undefined)) return null;
  if (LITERAL_TYPES.has(n.type)) return { value: n.value };
  if (n.type === 'TemplateLiteral' && n.expressions.length === 0) return { value: n.quasis[0].value.cooked };
  if (n.type === 'Identifier' && n.name === 'undefined') return { value: undefined };
  if (n.type === 'UnaryExpression' && n.operator === '-') {
    const arg = literal(n.argument);
    if (arg && typeof arg.value === 'number') return { value: -arg.value };
  }
  return null;
}

export const tagName = (n: Node): string =>
  n.type === 'JSXIdentifier' ? n.name : n.type === 'JSXMemberExpression' ? `${tagName(n.object)}.${n.property.name}`
    : n.type === 'JSXNamespacedName' ? `${n.namespace.name}:${n.name.name}` : '';
export const isComponentTag = (n: Node): boolean =>
  n.type === 'JSXMemberExpression' || (n.type === 'JSXIdentifier' && n.name[0] !== undefined && n.name[0] !== n.name[0].toLowerCase());
export const attrName = (a: Node): { ns: string | null; name: string } =>
  a.name.type === 'JSXNamespacedName' ? { ns: a.name.namespace.name, name: a.name.name.name } : { ns: null, name: a.name.name };
export const IDENT = /^[A-Za-z_$][\w$]*$/;
export const propKey = (k: string) => (IDENT.test(k) ? k : JSON.stringify(k));

// HTML/SVG facts, whitespace, entities, escaping
export const VOID = set('area base br col embed hr img input link meta param source track wbr');
export const RAW_TEXT = set('script style textarea title');
export const SVG = set(
  'svg animate animateMotion animateTransform circle clipPath defs desc ellipse feBlend feColorMatrix feComponentTransfer feComposite feConvolveMatrix feDiffuseLighting feDisplacementMap feDistantLight feDropShadow feFlood feFuncA feFuncB feFuncG feFuncR feGaussianBlur feImage feMerge feMergeNode feMorphology feOffset fePointLight feSpecularLighting feSpotLight feTile feTurbulence filter foreignObject g image line linearGradient marker mask metadata mpath path pattern polygon polyline radialGradient rect set stop switch symbol text textPath tspan use view',
);

export function cleanJsxText(raw: string): string {
  const lines = raw.split(/\r\n|\n|\r/);
  let lastNonEmpty = 0, out = '';
  for (let i = 0; i < lines.length; i++) if (/[^ \t]/.test(lines[i]!)) lastNonEmpty = i;
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i]!.replace(/\t/g, ' ');
    if (i !== 0) line = line.replace(/^[ ]+/, '');
    if (i !== lines.length - 1) line = line.replace(/[ ]+$/, '');
    if (line) out += i !== lastNonEmpty ? `${line} ` : line;
  }
  return out;
}

const ENTITIES: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0', ensp: '\u2002', emsp: '\u2003', thinsp: '\u2009',
  zwnj: '\u200c', zwj: '\u200d', lrm: '\u200e', rlm: '\u200f', shy: '\u00ad', ndash: '–', mdash: '—',
  lsquo: '‘', rsquo: '’', sbquo: '‚', ldquo: '“', rdquo: '”', bdquo: '„', bull: '•', hellip: '…', prime: '′', Prime: '″',
  lsaquo: '‹', rsaquo: '›', laquo: '«', raquo: '»', middot: '·', times: '×', divide: '÷', minus: '−', plusmn: '±',
  deg: '°', micro: 'µ', para: '¶', sect: '§', copy: '©', reg: '®', trade: '™', euro: '€', pound: '£', yen: '¥', cent: '¢',
  larr: '←', uarr: '↑', rarr: '→', darr: '↓', harr: '↔', lArr: '⇐', rArr: '⇒', hArr: '⇔',
  le: '≤', ge: '≥', ne: '≠', asymp: '≈', infin: '∞', sum: '∑', radic: '√', frac12: '½', frac14: '¼', frac34: '¾', sup2: '²', sup3: '³', hearts: '♥', check: '✓',
};

export function decodeEntities(s: string): string {
  if (!s.includes('&')) return s;
  return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[A-Za-z][A-Za-z0-9]*);/g, (m, e: string) => {
    if (e[0] !== '#') return Object.hasOwn(ENTITIES, e) ? ENTITIES[e]! : m;
    const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
    return Number.isFinite(code) ? String.fromCodePoint(code) : m;
  });
}

export const escapeText = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
export const escapeAttr = (s: string): string => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
