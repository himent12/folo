// js-framework-benchmark's data generator (same word lists, seeded RNG so runs build identical rows).
const A = 'pretty large big small tall short long handsome plain quaint clean elegant easy angry crazy helpful mushy odd unsightly adorable important inexpensive cheap expensive fancy'.split(' ');
const C = 'red yellow blue green pink brown purple brown white black orange'.split(' ');
const N = 'table chair house bbq desk car pony cookie sandwich burger pizza mouse keyboard'.split(' ');

let seed = 1;
const pick = (xs: string[]) => xs[(seed = (seed * 16807) % 2147483647) % xs.length]!;
export const labels = (count: number): string[] => Array.from({ length: count }, () => `${pick(A)} ${pick(C)} ${pick(N)}`);

/** The operations exposed on `window.bench`; each runs synchronously, DOM updated, when it returns. */
export interface Ops { run(): void; runLots(): void; add(): void; update(): void; clear(): void; swapRows(): void; select(i: number): void; remove(i: number): void }
