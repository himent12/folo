// Pre-JSON.parse scanner matching Desktop's serde_json limits (design/THEMES.md): max nesting depth,
// no lone surrogate escapes or raw lone surrogates, and no out-of-double-range numbers. Iterative (no recursion).

export const JSON_MAX_DEPTH = 127;

const isHex = (c) => (c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x46) || (c >= 0x61 && c <= 0x66);
const isHigh = (u) => u >= 0xd800 && u <= 0xdbff;
const isLow = (u) => u >= 0xdc00 && u <= 0xdfff;
const isNum = (c) => (c >= 0x30 && c <= 0x39) || c === 0x2d || c === 0x2b || c === 0x2e || c === 0x65 || c === 0x45;

export function jsonProblem(text) {
  const n = text.length;
  for (let depth = 0, i = 0; i < n;) {
    const c = text.charCodeAt(i);
    if (c === 0x22) {
      i++;
      for (let high = false; ;) {
        if (i >= n) return undefined;
        const d = text.charCodeAt(i);
        if (d === 0x5c && text.charCodeAt(i + 1) === 0x75) {
          let u = 0;
          for (let k = i + 2; k < i + 6; k++) {
            const h = text.charCodeAt(k);
            if (!isHex(h)) return undefined;
            u = (u << 4) | parseInt(text[k], 16);
          }
          if (high ? !isLow(u) : isLow(u)) return 'a lone surrogate in a string';
          high = !high && isHigh(u);
          i += 6;
          continue;
        }
        if (high) return 'a lone surrogate in a string';
        if (d === 0x22) break;
        if (d === 0x5c) i += 2;
        else if (isHigh(d) && isLow(text.charCodeAt(i + 1))) i += 2;
        else if (isHigh(d) || isLow(d)) return 'a lone surrogate in a string';
        else i++;
      }
      i++;
    } else if (c === 0x5b || c === 0x7b) {
      if (++depth > JSON_MAX_DEPTH) return 'nested too deep';
      i++;
    } else if (c === 0x5d || c === 0x7d) {
      depth--;
      i++;
    } else if (c === 0x2d || (c >= 0x30 && c <= 0x39)) {
      const start = i;
      while (i < n && isNum(text.charCodeAt(i))) i++;
      const v = Number(text.slice(start, i));
      if (v === Infinity || v === -Infinity) return 'a number out of range';
    } else i++;
  }
  return undefined;
}
