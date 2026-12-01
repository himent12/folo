// Pulse and completion-focus counters for a live run's best-epoch chart marker.

/** Counts new best epochs seen while a run is actively training (ignores initial mount state). */
export class BestPulse {
  count = 0;
  #last: number | null | undefined;
  see(best: number | null, running: boolean): number {
    if (this.#last !== undefined && best !== null && best !== this.#last && running) this.count++;
    this.#last = best;
    return this.count;
  }
}

/** Counts transitions from running/stopping to completed (ignores runs already complete on mount). */
export class CompleteFocus {
  count = 0;
  #last: string | undefined;
  see(status: string): number {
    if (status === 'completed' && (this.#last === 'running' || this.#last === 'stopping')) this.count++;
    this.#last = status;
    return this.count;
  }
}
