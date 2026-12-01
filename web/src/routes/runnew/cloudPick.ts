// New run's "Run on" state (docs/CLOUD.md): local machine or a cloud connection, offers, time limit, and spot-retry budget.
import { computed, effect, signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { CloudConnection, CloudProvider, Compute, SystemInfo } from '$lib/api/types';
import { DEFAULT_HOURS, DEFAULT_MAX_PREEMPT_RETRIES, defaultMaxHours, hasCloud, MAX_HOURS, MAX_PREEMPT_RETRIES, MIN_HOURS, pickOffer, providerName, validPreemptRetries } from '$lib/cloud';
import { sentence } from '$lib/format';
import type { CloudDraft } from './draft';

export const LOCAL = 'local';
export type CloudField = 'runon' | 'offer' | 'hours' | 'preempt';

/** Reactive cloud target, GPU offer, time-limit, and spot-retry selector for New run. */
export class CloudPick {
  readonly target = signal<string>(LOCAL);
  readonly offerId = signal<string | null>(null);
  readonly offerChosen = signal(false);
  readonly hours = signal<number | null>(DEFAULT_HOURS);
  readonly hoursEdited = signal(false);
  readonly preemptRetries = signal<number | null>(DEFAULT_MAX_PREEMPT_RETRIES);
  readonly refused = signal<{ field: CloudField; value: string; message: string } | null>(null);
  readonly lost = signal<string | null>(null);

  readonly connections: Resource<CloudConnection[] | null>;
  readonly providers: Resource<CloudProvider[] | null>;
  readonly offers;
  #fresh = false;
  #wanted = signal<{ compute: Compute; gpu: string; draft?: boolean } | null>(null);

  readonly connection = computed(() => (this.target.get() === LOCAL ? undefined : this.connections.data?.find((c) => c.id === this.target.get())));
  readonly offerList = computed(() => (this.offers.data?.id === this.target.get() ? this.offers.data.offers : null));
  readonly offer = computed(() => this.offerList.get()?.find((o) => o.id === this.offerId.get()));
  readonly compute = computed((): Compute | null => {
    const o = this.offer.get();
    const h = this.hours.get();
    return this.cloud && o && h !== null ? { connection_id: this.target.get(), offer_id: o.id, max_hours: h } : null;
  });
  readonly errors = computed((): Record<CloudField, string | null> => {
    const r = this.refused.get();
    const at = (f: CloudField, v: string) => (r && r.field === f && r.value === v ? r.message : null);
    const h = this.hours.get();
    const p = this.preemptRetries.get();
    return {
      runon: at('runon', this.target.get()),
      offer: this.cloud && this.offerList.get() && !this.offer.get() ? 'Pick a GPU.' : at('offer', this.offerId.get() ?? ''),
      hours: !this.cloud ? null : h === null || !(h >= MIN_HOURS && h <= MAX_HOURS) ? `From ${MIN_HOURS} to ${MAX_HOURS} hours.` : at('hours', String(h)),
      preempt: !this.cloud || !this.provisions ? null : !validPreemptRetries(p) ? `A whole number from 0 to ${MAX_PREEMPT_RETRIES}.` : at('preempt', String(p)),
    };
  });

  constructor(system: () => SystemInfo | undefined) {
    const on = () => hasCloud(system());
    this.connections = new Resource((s) => (on() ? hub.api.cloudConnections(s) : Promise.resolve(null)));
    this.providers = new Resource((s) => (on() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
    this.offers = new Resource(async (s) => {
      const id = this.target.get();
      if (!on() || id === LOCAL) return null;
      const fresh = this.#fresh;
      this.#fresh = false;
      return { id, ...(await hub.api.cloudOffers(id, s, fresh)) };
    });

    effect(() => {
      const want = this.#wanted.get();
      const list = this.connections.data;
      if (!want || !list) return;
      const conn = list.find((c) => c.id === want.compute.connection_id);
      if (!conn || conn.status === 'error') {
        const state = conn ? 'not working' : 'gone';
        return this.#drop(
          want.draft
            ? `The cloud connection you picked is ${state}, so this run trains on this machine.`
            : `The run’s cloud connection is ${state}, so this one trains on this machine.`,
        );
      }
      const got = this.offers.data;
      if (!got || got.id !== conn.id) return;
      if (got.offers.some((o) => o.id === want.compute.offer_id)) {
        this.offerId.set(want.compute.offer_id);
        this.offerChosen.set(true);
        this.#wanted.set(null);
      } else if (want.draft) {
        this.#wanted.set(null);
      } else {
        this.#drop(`${conn.name} no longer offers the run’s ${want.gpu}, so this one trains on this machine.`);
      }
    });
  }

  get provider(): string {
    const c = this.connection.get();
    return c ? providerName(c.provider, this.providers.data ?? undefined) : '';
  }
  get provisions(): boolean {
    const c = this.connection.get();
    return !!c && !!this.providers.data?.find((p) => p.id === c.provider)?.provisions;
  }
  get cloud(): boolean {
    return this.target.get() !== LOCAL;
  }
  get draft(): CloudDraft {
    return {
      target: this.target.get(),
      offerId: this.offerId.get(),
      offerChosen: this.offerChosen.get(),
      hours: this.hours.get(),
      hoursEdited: this.hoursEdited.get(),
      preemptRetries: this.preemptRetries.get(),
    };
  }

  choose(target: string) {
    this.target.set(target);
    this.offerId.set(null);
    this.offerChosen.set(false);
    this.lost.set(null);
    this.#wanted.set(null);
  }

  preselect(needBytes: number | null) {
    const list = this.offerList.get();
    if (!list || this.#wanted.get() || (this.offerChosen.get() && this.offer.get())) return;
    this.offerId.set(pickOffer(list, needBytes));
  }

  follow(highSeconds: number | null) {
    if (!this.hoursEdited.get()) this.hours.set(defaultMaxHours(highSeconds));
  }

  editHours(v: number | null) {
    this.hoursEdited.set(true);
    this.hours.set(v);
  }

  prefill(compute: Compute | null | undefined, gpu: string, maxPreemptRetries?: number) {
    if (!compute) return;
    this.choose(compute.connection_id);
    this.#wanted.set({ compute, gpu });
    if (compute.max_hours !== undefined) {
      this.hours.set(compute.max_hours);
      this.hoursEdited.set(true);
    }
    if (validPreemptRetries(maxPreemptRetries)) this.preemptRetries.set(maxPreemptRetries);
  }

  restore(d: CloudDraft) {
    this.hours.set(d.hours);
    this.hoursEdited.set(d.hoursEdited);
    if (d.preemptRetries !== undefined) this.preemptRetries.set(d.preemptRetries);
    if (d.target === LOCAL) return;
    this.choose(d.target);
    this.#wanted.set({ compute: { connection_id: d.target, offer_id: d.offerChosen && d.offerId ? d.offerId : '', max_hours: d.hours ?? undefined }, gpu: 'GPU', draft: true });
  }

  #drop(why: string) {
    this.choose(LOCAL);
    this.lost.set(why);
  }

  refuse(err: unknown): CloudField | null {
    if (!(err instanceof ApiError) || !this.cloud) return null;
    const field: CloudField | null =
      err.code === 'offer_not_found' || err.code === 'cloud_refused'
        ? 'offer'
        : err.code === 'connection_not_found' || err.code === 'cloud_auth_failed'
          ? 'runon'
          : err.code === 'invalid_config' && /max_hours/.test(err.message)
            ? 'hours'
            : err.code === 'invalid_config' && /max_preempt_retries/.test(err.message)
              ? 'preempt'
              : null;
    if (!field) return null;
    const values: Record<CloudField, string> = { offer: this.offerId.get() ?? '', runon: this.target.get(), hours: String(this.hours.get()), preempt: String(this.preemptRetries.get()) };
    this.refused.set({ field, value: values[field], message: sentence(err.message, true) });
    if (field === 'offer') this.retryOffers();
    if (field === 'runon') void this.connections.refresh();
    return field;
  }

  retryOffers() {
    this.#fresh = true;
    void this.offers.refresh();
  }
}
