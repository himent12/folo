// Retries lazy-chunk `<link rel="stylesheet">` elements that failed to load (best-effort, in-place to preserve cascade
// order, without blocking subsequent screen or mock loads).

const failed = new Map<string, HTMLLinkElement>();
const retrying = new Map<string, Promise<void>>();

const isSheet = (el: EventTarget | null): el is HTMLLinkElement =>
  el instanceof HTMLLinkElement && el.rel === 'stylesheet' && !!el.href;

/** Watches `doc` for failed stylesheet links and returns a stop/reset function. */
export function watchFailedStyles(doc: Document = document): () => void {
  const onError = (e: Event) => { if (isSheet(e.target)) failed.set(e.target.href, e.target); };
  const onLoad = (e: Event) => { if (isSheet(e.target)) failed.delete(e.target.href); };
  doc.addEventListener('error', onError, true);
  doc.addEventListener('load', onLoad, true);
  return () => {
    doc.removeEventListener('error', onError, true);
    doc.removeEventListener('load', onLoad, true);
    failed.clear();
    retrying.clear();
  };
}

/** Re-requests every failed stylesheet link in place with its attributes; never rejects. */
export function retryFailedStyles(): Promise<void> {
  if (!failed.size) return Promise.resolve();
  return Promise.all(
    [...failed].map(([href, dead]) => {
      let p = retrying.get(href);
      if (p) return p;
      if (!dead.isConnected) {
        failed.delete(href);
        return Promise.resolve();
      }
      p = new Promise<void>((done) => {
        const link = dead.cloneNode(false) as HTMLLinkElement;
        link.addEventListener('load', () => done(), { once: true });
        link.addEventListener('error', () => done(), { once: true });
        dead.replaceWith(link);
      }).finally(() => retrying.delete(href));
      retrying.set(href, p);
      return p;
    }),
  ).then(() => {});
}
