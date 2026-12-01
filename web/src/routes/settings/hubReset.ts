// Shared hub connection-reset observer for Settings panels.
import { effect, untrack } from 'fw';
import { hub } from '$lib/api/index';

/** Live check for `hub.mode === 'connecting'` (avoids TypeScript narrowing across `await`). */
export const isHubConnecting = () => hub.mode === 'connecting';

/** Calls `onReset` whenever `hub.epoch` or `hub.mode === 'connecting'` changes after initial mount. */
export function watchHubReset(onReset: (epoch: number, connecting: boolean) => void) {
  let prevEpoch = untrack(() => hub.epoch);
  let prevConnecting = untrack(() => hub.mode === 'connecting');
  effect(() => {
    const ep = hub.epoch;
    const connecting = hub.mode === 'connecting';
    if (ep === prevEpoch && connecting === prevConnecting) return;
    prevEpoch = ep;
    prevConnecting = connecting;
    onReset(ep, connecting);
  });
}
