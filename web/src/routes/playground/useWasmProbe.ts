// Browser folo-wasm availability probing and local `.folo` weights picker state for Playground.
import { computed, effect, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { sentence } from '$lib/format';
import { hasWebGpu, NO_WASM, probeWasm, servedBy, wasmFromFeatures, wasmFromSystem } from '$lib/inference/browser';
import { looksLikeFolo, type RunOn } from './predict';

export interface BadWeightsFile {
  name: string;
  why: string | null;
}

export interface UseLocalWeightsInput {
  modelAId: () => string | null;
  modelBId: () => string | null;
  isDestroyed: () => boolean;
}

export function useWasmAvailability(runOn: Signal<RunOn>, needRealWasm?: () => boolean) {
  const webgpu = hasWebGpu();
  const system = new Resource((s) => hub.api.system(s));
  const probed = signal<boolean | null>(null);
  const servedHere = computed(() => hub.api.mock || servedBy(hub.serverUrl));
  const fromServer = computed(
    () => wasmFromSystem(system.data, servedHere.get()) ?? (hub.api.mock ? null : wasmFromFeatures(hub.features, servedHere.get())),
  );

  effect(() => {
    if (hub.mode === 'connecting') return;
    if (hub.api.mock ? !needRealWasm?.() : fromServer.get() !== null || (servedHere.get() && system.loading)) return;
    let live = true;
    const ask = () => void probeWasm().then((v) => live && probed.set(v));
    ask();
    window.addEventListener('online', ask);
    return () => { live = false; window.removeEventListener('online', ask); };
  });

  const wasm = computed(() => fromServer.get() ?? (hub.api.mock ? (system.data ? false : null) : probed.get()));
  const browserOff = computed(() => (wasm.get() === false ? NO_WASM : null));
  const trackerBrowserOff = computed(() =>
    browserOff.get() ?? (hub.api.mock && needRealWasm?.() && probed.get() !== true ? NO_WASM : null),
  );

  effect(() => { if (browserOff.get() && untrack(() => runOn.get()) !== 'server') runOn.set('server'); });

  const runOnNote = computed(() => (!browserOff.get() && !webgpu ? 'No WebGPU in this browser' : null));
  const serverPredictOptions = computed(() => {
    if (hub.api.mock || hub.serverMock === true || hub.offline) return false;
    return hub.features !== null ? hub.features.includes('predict_options') : !!system.data?.features?.includes('predict_options');
  });
  return { webgpu, browserOff, trackerBrowserOff, runOnNote, serverPredictOptions };
}

export function useLocalWeights(input: UseLocalWeightsInput) {
  const localWeights = signal(new Map<string, File>());
  const weightsMissing = signal(false);
  const weightsTarget = signal<'a' | 'b'>('a');
  const badFile = signal<BadWeightsFile | null>(null);
  const badFileB = signal<BadWeightsFile | null>(null);
  const weightPickSeq = new Map<string, number>();

  async function pickWeights(e: Event & { currentTarget: HTMLInputElement }) {
    const f = e.currentTarget.files?.[0];
    e.currentTarget.value = '';
    const side = weightsTarget.peek();
    const id = side === 'b' ? input.modelBId() : input.modelAId();
    if (!f || !id) return;
    const seq = (weightPickSeq.get(id) ?? 0) + 1;
    weightPickSeq.set(id, seq);
    const valid = await looksLikeFolo(f);
    if (input.isDestroyed() || weightPickSeq.get(id) !== seq) return;
    const isSame = side === 'b' ? input.modelBId() === id : input.modelAId() === id;
    const targetBad = side === 'b' ? badFileB : badFile;
    if (!valid) { if (isSame) targetBad.set({ name: f.name, why: null }); return; }
    if (isSame) targetBad.set(null);
    localWeights.set(new Map(localWeights.peek()).set(id, f));
  }

  function dropLocal(id: string, f: File, e: unknown, targetBad: Signal<BadWeightsFile | null> = badFile) {
    const cur = localWeights.peek();
    if (cur.get(id) === f) {
      const next = new Map(cur);
      next.delete(id);
      localWeights.set(next);
    }
    targetBad.set({ name: f.name, why: e instanceof Error ? sentence(e.message) : null });
  }

  return { localWeights, weightsMissing, weightsTarget, badFile, badFileB, pickWeights, dropLocal };
}
