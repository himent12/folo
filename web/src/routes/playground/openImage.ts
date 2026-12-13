// Temporary file selection for one navigation. Back, forward and a server switch
// must never associate a local file with a different Playground visit.
import { hub } from '$lib/api/index';
import { router, type Route } from '$lib/router';

const picked = new WeakMap<Route, { file: File; epoch: number; server: string }>();

/** Open Playground with the image chosen on Overview. */
export function openPlaygroundImage(file: File) {
  if (router.location.name !== 'overview') return;
  router.go('/playground');
  const to = router.location;
  if (to.name === 'playground') picked.set(to, { file, epoch: hub.epoch, server: hub.server });
}

/** Take the image once the lazy Playground module has loaded. */
export function takePlaygroundImage(): File | null {
  const route = router.route;
  const request = picked.get(route);
  if (!request) return null;
  picked.delete(route);
  return request.epoch === hub.epoch && request.server === hub.server ? request.file : null;
}
