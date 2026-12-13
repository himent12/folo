// Reactive agent/model/effort/fast selection (`AgentChoice`) and serialized job instructions save queue (`Instructions`).
import { signal } from 'fw';
import { isActive } from '$lib/api/liveLabel';
import type { LabelAgent, LabelAgentId, LabelEffort, LabelJob, StartLabeling } from '$lib/api/types';
import { num } from '$lib/format';
import { INSTRUCTIONS_MAX } from '$lib/label';
import { prefs } from '$lib/prefs';

export class AgentChoice {
  #picked = signal<LabelAgentId | null>(prefs.labelAgent);
  #model = signal('');
  #effort = signal<Partial<Record<LabelAgentId, LabelEffort>>>({});
  #fast = signal<Partial<Record<LabelAgentId, boolean>>>({});

  constructor(readonly agents: () => readonly LabelAgent[] | undefined) {}

  get agent(): LabelAgent | undefined {
    const list = this.agents() ?? [], picked = this.#picked.get();
    return list.find((a) => a.id === picked && a.available) ?? list.find((a) => a.available);
  }
  pick(id: LabelAgentId) { this.#picked.set(id); prefs.labelAgent = id; this.#model.set(''); }

  get model(): string { return this.#model.get() || this.agent?.default_model || ''; }
  set model(id: string) { this.#model.set(id); }

  get effort(): LabelEffort { const a = this.agent; return (a && this.#effort.get()[a.id]) ?? a?.default_effort ?? 'low'; }
  set effort(e: LabelEffort) { const a = this.agent; if (a) this.#effort.set({ ...this.#effort.peek(), [a.id]: e }); }

  get fastOffered(): boolean {
    const a = this.agent;
    if (!a) return false;
    const model = this.model;
    return model ? !!a.models.find((m) => m.id === model)?.fast : !!a.fast;
  }
  get fast(): boolean { const a = this.agent; return !!a && this.fastOffered && !!this.#fast.get()[a.id]; }
  set fast(on: boolean) { const a = this.agent; if (a) this.#fast.set({ ...this.#fast.peek(), [a.id]: on }); }

  request(): Pick<StartLabeling, 'agent' | 'model' | 'effort' | 'fast'> | null {
    const a = this.agent;
    return a ? { agent: a.id, model: this.model || null, effort: this.effort, ...(this.fast ? { fast: true } : {}) } : null;
  }
}

export class Instructions {
  #text = signal('');
  #error = signal<string | null>(null);
  #saved = signal(false);
  #other = signal<string | null>(null);
  #taken = '';
  #source: string | undefined;
  #queue: Promise<boolean> = Promise.resolve(true);

  constructor(readonly job: () => LabelJob | undefined, readonly send: (jobId: string, instructions: string, previous: string) => Promise<unknown>) {}

  get text(): string { return this.#text.get(); }
  set text(v: string) { this.#text.set(v); if (v !== this.#taken) this.#saved.set(false); }
  get saved(): boolean { return this.#saved.get(); }
  get other(): string | null { return this.#other.get(); }
  get error(): string | null { return this.#error.get(); }
  set error(v: string | null) { this.#error.set(v); }

  sync(server: string, source = this.job()?.id) {
    if (source !== this.#source) {
      this.#source = source;
      this.#taken = server; this.text = server;
      this.#other.set(null); this.error = null; this.#saved.set(false);
      return;
    }
    // A remote edit must not silently change the precondition of a dirty draft.
    if (this.#text.peek() === this.#taken || this.#text.peek() === server) {
      this.#taken = server;
      this.text = server;
      this.#other.set(null);
    } else {
      this.#other.set(server === this.#taken ? null : server);
    }
  }
  resolve(keepDraft: boolean) {
    const latest = this.#other.peek();
    if (latest === null) return;
    this.#taken = latest;
    if (!keepDraft) this.text = latest;
    this.#other.set(null); this.error = null; this.#saved.set(false);
  }
  save(): Promise<boolean> {
    const source = this.#source;
    return (this.#queue = this.#queue.then(() => source === this.#source && this.#save(source)));
  }

  async #save(source: string | undefined): Promise<boolean> {
    const job = this.job(), text = this.#text.peek();
    if (this.#other.peek() !== null) return false;
    if (!job || isActive(job) || text === this.#taken) return true;
    if (text.length > INSTRUCTIONS_MAX) { this.error = `At most ${num(INSTRUCTIONS_MAX)} characters (now ${num(text.length)}).`; return false; }
    try {
      await this.send(job.id, text, this.#taken);
      if (source !== this.#source) return false;
      this.#taken = text.trim();
      if (this.#other.peek() === this.#taken) this.#other.set(null);
      if (this.#text.peek() === text) this.text = this.#taken;
      this.error = null; this.#saved.set(this.#text.peek() === this.#taken);
      return this.#other.peek() === null;
    } catch (e) {
      if (source === this.#source && this.#other.peek() === null) this.error = `Not saved: ${e instanceof Error ? e.message : String(e)}`;
      return false;
    }
  }
}
