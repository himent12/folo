// Reactive agent/model/effort/fast selection state shared across labeling runs and vision benchmarks.
import { signal } from 'fw';
import type { LabelAgent, LabelAgentId, LabelEffort, StartLabeling } from '$lib/api/types';
import { prefs } from '$lib/prefs';

export class AgentChoice {
  #picked = signal<LabelAgentId | null>(prefs.labelAgent);
  #model = signal('');
  #effort = signal<Partial<Record<LabelAgentId, LabelEffort>>>({});
  #fast = signal<Partial<Record<LabelAgentId, boolean>>>({});

  constructor(readonly agents: () => readonly LabelAgent[] | undefined) {}

  get agent(): LabelAgent | undefined {
    const list = this.agents() ?? [];
    const picked = this.#picked.get();
    return list.find((a) => a.id === picked && a.available) ?? list.find((a) => a.available);
  }

  pick(id: LabelAgentId) {
    this.#picked.set(id);
    prefs.labelAgent = id;
    this.#model.set('');
  }

  get model(): string {
    return this.#model.get() || this.agent?.default_model || '';
  }
  set model(id: string) {
    this.#model.set(id);
  }

  get effort(): LabelEffort {
    const a = this.agent;
    return (a && this.#effort.get()[a.id]) ?? a?.default_effort ?? 'low';
  }
  set effort(e: LabelEffort) {
    const a = this.agent;
    if (a) this.#effort.set({ ...this.#effort.peek(), [a.id]: e });
  }

  get fastOffered(): boolean {
    const a = this.agent;
    if (!a) return false;
    const model = this.model;
    return model ? !!a.models.find((m) => m.id === model)?.fast : !!a.fast;
  }

  get fast(): boolean {
    const a = this.agent;
    return !!a && this.fastOffered && !!this.#fast.get()[a.id];
  }
  set fast(on: boolean) {
    const a = this.agent;
    if (a) this.#fast.set({ ...this.#fast.peek(), [a.id]: on });
  }

  request(): Pick<StartLabeling, 'agent' | 'model' | 'effort' | 'fast'> | null {
    const a = this.agent;
    return a ? { agent: a.id, model: this.model || null, effort: this.effort, ...(this.fast ? { fast: true } : {}) } : null;
  }
}
