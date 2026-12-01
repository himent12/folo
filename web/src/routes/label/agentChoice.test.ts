import { describe, expect, it } from 'vitest';
import { mockAgents } from '$lib/api/mock/label';
import { prefs } from '$lib/prefs';
import { AgentChoice } from './agentChoice';

describe('AgentChoice', () => {
  it('defaults per agent, remembers picks, and isolates effort and fast tier per agent/model', () => {
    prefs.labelAgent = null;
    const c = new AgentChoice(() => mockAgents(true));
    expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'low' });

    c.effort = 'high';
    c.pick('codex');
    expect([prefs.labelAgent, c.effort]).toEqual(['codex', 'low']);
    expect(c.request()).toEqual({ agent: 'codex', model: null, effort: 'low' });

    c.pick('antigravity');
    expect([prefs.labelAgent, c.fastOffered]).toEqual(['antigravity', false]);
    expect(c.request()).toEqual({ agent: 'antigravity', model: null, effort: 'low' });
    c.model = 'gemini-4-neon';
    expect(c.request()).toEqual({ agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' });

    c.pick('claude');
    expect([c.effort, c.fastOffered]).toEqual(['high', false]);
    c.fast = true;
    expect(c.fast).toBe(false);
    expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'high' });

    c.pick('codex');
    expect([c.fastOffered, c.fast]).toEqual([true, false]);
    c.fast = true;
    expect(c.request()).toEqual({ agent: 'codex', model: null, effort: 'low', fast: true });
    c.pick('claude');
    expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'high' });
    c.pick('codex');
    expect(c.fast).toBe(true);
    c.fast = false;
    expect(c.request()).toEqual({ agent: 'codex', model: null, effort: 'low' });
  });

  it('offers fast tier only for models that support it and falls back when remembered agent is missing', () => {
    prefs.labelAgent = 'codex';
    const agents = mockAgents(true);
    agents[1]!.models = [{ id: 'quick', label: 'Quick', fast: true }, { id: 'plain', label: 'Plain' }];
    const c = new AgentChoice(() => agents);
    c.fast = true;
    c.model = 'quick';
    expect(c.request()).toEqual({ agent: 'codex', model: 'quick', effort: 'low', fast: true });
    c.model = 'plain';
    expect([c.fastOffered, c.request()]).toEqual([false, { agent: 'codex', model: 'plain', effort: 'low' }]);
    c.model = 'typed-by-hand';
    expect(c.fast).toBe(false);

    expect(new AgentChoice(() => mockAgents(false)).agent?.id).toBe('claude');
    expect(new AgentChoice(() => []).request()).toBeNull();
  });
});
