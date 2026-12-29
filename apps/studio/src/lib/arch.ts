// Architecture family and scale helpers shared across FOLO v1 (`folo-n..x`) and FOLO v2 (`folo2-n..x`).
import type { Arch, ArchFamily, ArchScale, SystemInfo } from '$lib/api/types';

export const FOLO2_FEATURE = 'folo2_arch';
export const V1_ARCHES: readonly Arch[] = ['folo-n', 'folo-s', 'folo-m', 'folo-l', 'folo-x'];
export const V2_ARCHES: readonly Arch[] = ['folo2-n', 'folo2-s', 'folo2-m', 'folo2-l', 'folo2-x'];
export const ALL_ARCHES: readonly Arch[] = [...V1_ARCHES, ...V2_ARCHES];
const ARCH_SET: ReadonlySet<string> = new Set(ALL_ARCHES);
const SCALE_ORDER: readonly ArchScale[] = ['n', 's', 'm', 'l', 'x'];

export const isArch = (v: string | null | undefined): v is Arch => typeof v === 'string' && ARCH_SET.has(v);
export const isFolo2Arch = (arch: string): boolean => arch.startsWith('folo2-');
export const archFamily = (arch: Arch): ArchFamily => (isFolo2Arch(arch) ? 'folo2' : 'folo');
export const archScale = (arch: Arch): ArchScale => arch.slice(arch.lastIndexOf('-') + 1) as ArchScale;
export const archScaleRank = (arch: string): number => { const idx = arch.lastIndexOf('-'); return idx < 0 ? -1 : SCALE_ORDER.indexOf(arch.slice(idx + 1) as ArchScale); };
export const archWithFamily = (arch: Arch, family: ArchFamily): Arch => `${family}-${archScale(arch)}` as Arch;
const stepArch = (arch: Arch, delta: -1 | 1): Arch | undefined => { const list = isFolo2Arch(arch) ? V2_ARCHES : V1_ARCHES, idx = list.indexOf(arch); return idx >= 0 ? list[idx + delta] : undefined; };
export const smallerArchInFamily = (arch: Arch): Arch | undefined => stepArch(arch, -1);
export const biggerArchInFamily = (arch: Arch): Arch | undefined => stepArch(arch, 1);
export const archNameSuffix = (arch: Arch): string => arch.replace(/^folo-/, '');
export const supportsFolo2 = (system: Pick<SystemInfo, 'features'> | null | undefined): boolean => system == null || (system.features?.includes(FOLO2_FEATURE) ?? false);

export function archFromCli(cmd: { argv?: readonly string[] } | null | undefined): Arch | null {
  const argv = cmd?.argv;
  if (!argv) return null;
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i]!, val = tok === '--model' ? argv[i + 1] : tok.startsWith('--model=') ? tok.slice(8) : null;
    if (isArch(val)) return val;
  }
  return null;
}
