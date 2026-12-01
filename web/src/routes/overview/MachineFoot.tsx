/** Live panel footer showing live GPU (only the run's own adapter), CPU, and memory meters for local runs. */
import { computed, css } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Run, SystemInfo } from '$lib/api/types';
import { bytes, pct } from '$lib/format';
import { prefs } from '$lib/prefs';
import Progress from '$lib/ui/Progress';
import { runGpu } from './helpers';

export default function MachineFoot(props: { run: Run; system?: Resource<SystemInfo> }) {
  return <>{props.run.cloud ? null : <LocalMachineFoot run={props.run} system={props.system} />}</>;
}

function Meter(props: { label: string; value?: number | null; text?: string; aria: string; tone?: 'neutral' | 'warning' }) {
  return (
    <span class="meter">
      <span class="m-label">{props.label}</span>
      {props.value != null ? (
        <>
          <span class="m-bar"><Progress value={props.value} size="xs" tone={props.tone ?? 'neutral'} label={props.aria} /></span>
          <span class="m-val num">{props.text}</span>
        </>
      ) : null}
    </span>
  );
}

function LocalMachineFoot(props: { run: Run; system?: Resource<SystemInfo> }) {
  const sys = new Resource((s) => hub.api.system(s), { poll: 2000, startFrom: () => props.system });
  const info = computed(() => (sys.stale === undefined ? sys.data : undefined));
  const gpu = computed(() => (info.get() ? runGpu(props.run, info.get()!.gpus) : null));
  const mem = computed(() => {
    const m = info.get()?.memory;
    return m && m.total_bytes > 0 ? { frac: m.used_bytes / m.total_bytes, text: `${bytes(m.used_bytes, prefs.units)} / ${bytes(m.total_bytes, prefs.units)}` } : null;
  });

  return (
    <>
      {info.get() ? (
        <footer class="foot" aria-label="Machine">
          {gpu.get() ? (
            <Meter
              label={`GPU · ${bytes(gpu.get()!.memory_bytes, prefs.units)}`}
              value={gpu.get()!.util}
              text={gpu.get()!.util !== null ? `${pct(gpu.get()!.util, 0)} load` : undefined}
              aria="GPU load"
              tone={(gpu.get()!.util ?? 0) > 0.95 ? 'warning' : 'neutral'}
            />
          ) : null}
          <Meter label={`CPU · ${info.get()!.cpu.threads} threads`} value={info.get()!.cpu.util} text={pct(info.get()!.cpu.util, 0)} aria="CPU load" />
          {mem.get() ? <Meter label="Memory" value={mem.get()!.frac} text={mem.get()!.text} aria="Memory in use" /> : null}
        </footer>
      ) : null}
    </>
  );
}

css`
  .foot { display: flex; align-items: center; gap: var(--space-6); height: 36px; padding: 0 var(--space-4); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); overflow: hidden; white-space: nowrap; }
  .meter { flex: none; display: inline-flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .m-label { color: var(--text-tertiary); min-width: 0; }
  .m-bar { flex: none; width: 48px; }
  .m-val { color: var(--text-secondary); }
  @media (max-width: 1279px) {
    .foot { flex-wrap: wrap; height: auto; min-height: 36px; gap: var(--space-1) var(--space-5); padding: var(--space-2) var(--space-4); white-space: normal; }
    .meter { white-space: nowrap; }
  }
  @media (max-width: 767px) {
    .foot { gap: var(--space-1) var(--space-4); padding: var(--space-2) var(--space-3); }
    .meter:first-child { flex: 0 1 auto; }
    .m-bar { display: none; }
  }
`;
