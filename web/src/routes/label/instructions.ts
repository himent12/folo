// Serialized save queue and server-sync for a labeling job's agent instructions field.
import { signal } from 'fw';
import { isActive } from '$lib/api/liveLabel';
import type { LabelJob } from '$lib/api/types';
import { num } from '$lib/format';
import { INSTRUCTIONS_MAX } from '$lib/label';

export class Instructions {
  #text = signal('');
  #error = signal<string | null>(null);
  #saved = signal(false);
  #taken = '';
  #queue: Promise<boolean> = Promise.resolve(true);

  constructor(
    readonly job: () => LabelJob | undefined,
    readonly send: (jobId: string, instructions: string) => Promise<unknown>,
  ) {}

  get text(): string { return this.#text.get(); }
  set text(v: string) {
    this.#text.set(v);
    if (v !== this.#taken) this.#saved.set(false);
  }
  get saved(): boolean { return this.#saved.get(); }
  get error(): string | null { return this.#error.get(); }
  set error(v: string | null) { this.#error.set(v); }

  sync(server: string) {
    if (this.#text.peek() === this.#taken) this.text = server;
    this.#taken = server;
  }

  save(): Promise<boolean> {
    return (this.#queue = this.#queue.then(() => this.#save()));
  }

  async #save(): Promise<boolean> {
    const job = this.job();
    const text = this.#text.peek();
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
