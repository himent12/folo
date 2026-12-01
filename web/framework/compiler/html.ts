// HTML facts the JSX compiler needs: void/SVG tags, JSX whitespace (Babel's rules), entities, escaping.

export const VOID = new Set('area base br col embed hr img input link meta param source track wbr'.split(' '));

/** SVG element names (case as written in JSX); `a`, `title`, `script`, `style` are SVG only inside `<svg>`. */
export const SVG = new Set(
  (
    'svg animate animateMotion animateTransform circle clipPath defs desc ellipse feBlend feColorMatrix ' +
    'feComponentTransfer feComposite feConvolveMatrix feDiffuseLighting feDisplacementMap feDistantLight ' +
    'feDropShadow feFlood feFuncA feFuncB feFuncG feFuncR feGaussianBlur feImage feMerge feMergeNode ' +
    'feMorphology feOffset fePointLight feSpecularLighting feSpotLight feTile feTurbulence filter ' +
    'foreignObject g image line linearGradient marker mask metadata mpath path pattern polygon polyline ' +
    'radialGradient rect set stop switch symbol text textPath tspan use view'
  ).split(' '),
);

/** Elements whose content is raw text: JSX children must be static text. */
export const RAW_TEXT = new Set(['script', 'style', 'textarea', 'title']);

/** JSX text as Babel keeps it: trim inner line edges, drop whitespace-only lines, join with one space. */
export function cleanJsxText(raw: string): string {
  const lines = raw.split(/\r\n|\n|\r/);
  let lastNonEmpty = 0;
  for (let i = 0; i < lines.length; i++) if (/[^ \t]/.test(lines[i]!)) lastNonEmpty = i;
  let out = '';
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i]!.replace(/\t/g, ' ');
    if (i !== 0) line = line.replace(/^[ ]+/, '');
    if (i !== lines.length - 1) line = line.replace(/[ ]+$/, '');
    if (line) out += i !== lastNonEmpty ? `${line} ` : line;
  }
  return out;
}

const ENTITIES: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'",
  nbsp: '\u00a0', ensp: '\u2002', emsp: '\u2003', thinsp: '\u2009',
  zwnj: '\u200c', zwj: '\u200d', lrm: '\u200e', rlm: '\u200f', shy: '\u00ad',
  ndash: '–', mdash: '—', lsquo: '‘', rsquo: '’', sbquo: '‚', ldquo: '“', rdquo: '”', bdquo: '„',
  bull: '•', hellip: '…', prime: '′', Prime: '″', lsaquo: '‹', rsaquo: '›', laquo: '«', raquo: '»',
  middot: '·', times: '×', divide: '÷', minus: '−', plusmn: '±', deg: '°', micro: 'µ', para: '¶',
  sect: '§', copy: '©', reg: '®', trade: '™', euro: '€', pound: '£', yen: '¥', cent: '¢',
  larr: '←', uarr: '↑', rarr: '→', darr: '↓', harr: '↔', lArr: '⇐', rArr: '⇒', hArr: '⇔',
  le: '≤', ge: '≥', ne: '≠', asymp: '≈', infin: '∞', sum: '∑', radic: '√',
  frac12: '½', frac14: '¼', frac34: '¾', sup2: '²', sup3: '³', hearts: '♥', check: '✓',
};

/** Decodes the HTML entities JSX text and attribute strings may hold. Unknown named entities stay as written. */
export function decodeEntities(s: string): string {
  if (!s.includes('&')) return s;
  return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[A-Za-z][A-Za-z0-9]*);/g, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : m;
    }
    return ENTITIES[e] ?? m;
  });
}

/** Escapes text for a template's HTML (from a JS string). */
export const escapeText = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** Escapes an attribute value for a template's HTML (from a JS string). */
export const escapeAttr = (s: string): string => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
