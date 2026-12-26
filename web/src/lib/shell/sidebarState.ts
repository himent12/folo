// Responsive sidebar collapse state: auto-collapses below desktop without overwriting desktop preference.
import { computed, MediaQuery, signal } from 'fw';
import { media } from '$lib/design/tokens';
import { prefs } from '$lib/prefs';

class SidebarState {
  #phone = new MediaQuery(media.phone);
  #narrow = signal(typeof matchMedia !== 'undefined' && matchMedia(media.upToDesktop).matches);
  #opened = signal(false);
  #collapsed = computed(() => (this.narrow ? !this.opened : prefs.sidebarCollapsed));
  get narrow(): boolean { return this.#narrow.get(); }
  set narrow(v: boolean) { this.#narrow.set(v); }
  get opened(): boolean { return this.#opened.get(); }
  set opened(v: boolean) { this.#opened.set(v); }
  get collapsed(): boolean { return this.#collapsed.get(); }
  get visible(): boolean { return !this.#phone.current; }
  constructor() {
    if (typeof matchMedia === 'undefined') return;
    const mq = matchMedia(media.upToDesktop);
    mq.addEventListener('change', () => ((this.narrow = mq.matches), (this.opened = false)));
  }
  toggle() { if (this.narrow) this.opened = !this.opened; else prefs.sidebarCollapsed = !prefs.sidebarCollapsed; }
}

export const sidebar = new SidebarState();
