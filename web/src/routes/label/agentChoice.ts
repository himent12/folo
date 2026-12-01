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
  #taken = '';
  #queue: Promise<boolean> = Promise.resolve(true);

  constructor(readonly job: () => LabelJob | undefined, readonly send: (jobId: string, instructions: string) => Promise<unknown>) {}

  get text(): string { return this.#text.get(); }
  set text(v: string) { this.#text.set(v); if (v !== this.#taken) this.#saved.set(false); }
  get saved(): boolean { return this.#saved.get(); }
  get error(): string | null { return this.#error.get(); }
  set error(v: string | null) { this.#error.set(v); }

  sync(server: string) { if (this.#text.peek() === this.#taken) this.text = server; this.#taken = server; }
  save(): Promise<boolean> { return (this.#queue = this.#queue.then(() => this.#save())); }

  async #save(): Promise<boolean> {
    const job = this.job(), text = this.#text.peek();
    if (!job || isActive(job) || text === this.#taken) return true;
    if (text.length > INSTRUCTIONS_MAX) {
      this.error = `At most ${num(INSTRUCTIONS_MAX)} characters (now ${num(text.length)}).`;
      return false;
    }
    try {
      await this.send(job.id, text);
      this.#taken = text;
      this.error = null;
      this.#saved.set(this.#text.peek() === text);
      return true;
    } catch (e) {
      this.error = `Not saved: ${e instanceof Error ? e.message : String(e)}`;
      return false;
    }
  }
}
