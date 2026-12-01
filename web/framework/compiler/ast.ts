// AST queries for the JSX transform (ESTree-shaped nodes from oxc-parser): JSX, reactivity, literals, and snippet analysis.

/* eslint-disable @typescript-eslint/no-explicit-any */

export type Node = any;

export const FUNCTION_TYPES = new Set(['ArrowFunctionExpression', 'FunctionExpression', 'FunctionDeclaration', 'ClassExpression', 'ClassDeclaration']);
const DYNAMIC_TYPES = new Set([
  'CallExpression', 'NewExpression', 'MemberExpression', 'TaggedTemplateExpression', 'ChainExpression',
  'ImportExpression', 'AwaitExpression', 'YieldExpression', 'StaticMemberExpression', 'ComputedMemberExpression',
  'PrivateFieldExpression',
]);
const CALL_TYPES = new Set(['CallExpression', 'NewExpression', 'TaggedTemplateExpression', 'ImportExpression', 'AwaitExpression']);
const WRAPPER_TYPES = new Set(['TSAsExpression', 'TSNonNullExpression', 'TSSatisfiesExpression', 'ParenthesizedExpression', 'TSTypeAssertion']);
const LITERAL_TYPES = new Set(['Literal', 'StringLiteral', 'NumericLiteral', 'BooleanLiteral', 'NullLiteral']);
const SKIP_KEYS = new Set(['type', 'start', 'end', 'range', 'loc']);

export const isJsx = (n: Node): boolean => n !== null && typeof n === 'object' && (n.type === 'JSXElement' || n.type === 'JSXFragment');
export const isFunctionExpr = (n: Node): boolean => n.type === 'ArrowFunctionExpression' || n.type === 'FunctionExpression';

/** Calls `fn` on every child node of `n` (ESTree-shaped objects). */
export function eachChild(n: Node, fn: (c: Node) => void): void {
  for (const key in n) {
    if (SKIP_KEYS.has(key)) continue;
    const v = n[key];
    if (Array.isArray(v)) {
      for (const x of v) if (x && typeof x === 'object' && typeof x.type === 'string') fn(x);
    } else if (v && typeof v === 'object' && typeof v.type === 'string') fn(v);
  }
}

/** Whether any node in `n`'s subtree matches `match` without descending past `stop`. */
function someNode(n: Node, match: (x: Node) => boolean, stop: (x: Node) => boolean): boolean {
  if (!n || typeof n !== 'object') return false;
  if (match(n)) return true;
  if (stop(n)) return false;
  let found = false;
  eachChild(n, (c) => {
    if (!found && someNode(c, match, stop)) found = true;
  });
  return found;
}

/** The outermost JSX nodes under `n` (not `n` itself), in source order. */
export function jsxWithin(n: Node): Node[] {
  const out: Node[] = [];
  const visit = (c: Node) => (isJsx(c) ? out.push(c) : eachChild(c, visit));
  eachChild(n, visit);
  return out.sort((a, b) => a.start - b.start);
}

/** Whether evaluating `n` may read reactive state (calls or property reads, outside nested functions/JSX). */
export const isDynamic = (n: Node): boolean => someNode(n, (x) => DYNAMIC_TYPES.has(x.type), (x) => FUNCTION_TYPES.has(x.type) || isJsx(x));

/** Whether `n` calls something (outside nested functions and JSX): Svelte's `has_call`. */
export const hasCall = (n: Node): boolean => someNode(n, (x) => CALL_TYPES.has(x.type), (x) => FUNCTION_TYPES.has(x.type) || isJsx(x));

export const containsJsx = (n: Node): boolean => isJsx(bare(n)) || jsxWithin(n).length > 0;

/** Whether evaluating `n` directly creates JSX (outside nested function bodies). */
export const evaluatesJsx = (n: Node): boolean => someNode(n, isJsx, (x) => FUNCTION_TYPES.has(x.type));

/** File-level snippet facts: bindings that always hold JSX/snippet functions, and `JSX.Element`-typed props. */
export interface Knowledge {
  snippets: Set<string>;
  snippetProps: Set<string>;
}

export function patternNames(p: Node, out: string[]): void {
  if (!p || typeof p !== 'object') return;
  if (p.type === 'Identifier') out.push(p.name);
  else if (p.type === 'AssignmentPattern') patternNames(p.left, out);
  else if (p.type === 'RestElement') patternNames(p.argument, out);
  else if (p.type === 'ArrayPattern') for (const e of p.elements) patternNames(e, out);
  else if (p.type === 'ObjectPattern') for (const pr of p.properties) patternNames(pr.type === 'RestElement' ? pr : pr.value, out);
  else if (p.type === 'TSParameterProperty') patternNames(p.parameter, out);
}

export function isJsxType(t: Node): boolean {
  if (!t) return false;
  if (t.type === 'TSTypeAnnotation' || t.type === 'TSParenthesizedType') return isJsxType(t.typeAnnotation);
  if (t.type === 'TSTypeReference') {
    const n = t.typeName;
    return n.type === 'TSQualifiedName' && n.left.type === 'Identifier' && n.left.name === 'JSX' && n.right.name === 'Element';
  }
  if (t.type === 'TSFunctionType') return isJsxType(t.returnType);
  if (t.type === 'TSUnionType') {
    const rest = t.types.filter((x: Node) => x.type !== 'TSUndefinedKeyword' && x.type !== 'TSNullKeyword');
    return rest.length > 0 && rest.every(isJsxType);
  }
  return false;
}

export function analyze(program: Node): Knowledge {
  const bindings = new Map<string, boolean>();
  const bindName = (name: string, snippet: boolean) => bindings.set(name, (bindings.get(name) ?? true) && snippet);
  const bindPattern = (p: Node, snippet: boolean) => {
    const names: string[] = [];
    patternNames(p, names);
    for (const name of names) bindName(name, snippet);
  };
  const snippetProps = new Set<string>(['children']);
  const isSnippetValue = (init: Node): boolean => {
    const b = bare(init);
    return !!b && (isJsx(b) || (isFunctionExpr(b) && containsJsx(b.body)));
  };
  const visit = (n: Node) => {
    switch (n.type) {
      case 'VariableDeclarator':
        bindPattern(n.id, n.id.type === 'Identifier' && n.init != null && isSnippetValue(n.init));
        break;
      case 'FunctionDeclaration':
        if (n.id) bindName(n.id.name, jsxWithin(n.body).length > 0);
        break;
      case 'ClassDeclaration':
        if (n.id) bindName(n.id.name, false);
        break;
      case 'ImportSpecifier':
      case 'ImportDefaultSpecifier':
      case 'ImportNamespaceSpecifier':
        bindName(n.local.name, false);
        break;
      case 'CatchClause':
        if (n.param) bindPattern(n.param, false);
        break;
      case 'TSPropertySignature':
        if (n.key?.type === 'Identifier' && isJsxType(n.typeAnnotation)) snippetProps.add(n.key.name);
        break;
      case 'TSMethodSignature':
        if (n.key?.type === 'Identifier' && isJsxType(n.returnType)) snippetProps.add(n.key.name);
        break;
    }
    if (FUNCTION_TYPES.has(n.type) && Array.isArray(n.params)) for (const p of n.params) bindPattern(p, false);
    eachChild(n, visit);
  };
  visit(program);
  const snippets = new Set<string>();
  for (const [name, snippet] of bindings) if (snippet) snippets.add(name);
  return { snippets, snippetProps };
}

export function memberName(n: Node): string | null {
  return (n.type === 'MemberExpression' || n.type === 'StaticMemberExpression') && !n.computed && n.property?.type === 'Identifier' ? n.property.name : null;
}

/** Svelte 5's rule for a component prop: memoized when it calls something or is not a plain identifier/member read. */
export function needsDerived(x: Node): boolean {
  if (hasCall(x)) return true;
  const b = bare(x);
  if (b.type === 'TemplateLiteral') return b.expressions.some((e: Node) => isDynamic(e) && needsDerived(e));
  return b.type !== 'Identifier' && b.type !== 'MemberExpression';
}

/** Unwraps TS-only wrappers and parentheses. */
export function bare(n: Node): Node {
  while (n && WRAPPER_TYPES.has(n.type)) n = n.expression;
  return n;
}

/** A literal's value if `n` is a static literal (string, number, boolean, null, or expressionless template). */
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

export function tagName(n: Node): string {
  if (n.type === 'JSXIdentifier') return n.name;
  if (n.type === 'JSXMemberExpression') return `${tagName(n.object)}.${n.property.name}`;
  if (n.type === 'JSXNamespacedName') return `${n.namespace.name}:${n.name.name}`;
  return '';
}

export function isComponentTag(n: Node): boolean {
  if (n.type === 'JSXMemberExpression') return true;
  if (n.type !== 'JSXIdentifier') return false;
  const c = n.name[0];
  return c !== undefined && c !== c.toLowerCase();
}

export const attrName = (a: Node): { ns: string | null; name: string } =>
  a.name.type === 'JSXNamespacedName' ? { ns: a.name.namespace.name, name: a.name.name.name } : { ns: null, name: a.name.name };

export const IDENT = /^[A-Za-z_$][\w$]*$/;
export const propKey = (k: string) => (IDENT.test(k) ? k : JSON.stringify(k));
