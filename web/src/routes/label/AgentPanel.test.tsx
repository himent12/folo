// @vitest-environment happy-dom
// AgentPanel failed-run usage display (#320) and long model-id wrapping layout rules (#322).
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { mockAgents } from '$lib/api/mock/label';
import type { LabelJob, LabelUsage } from '$lib/api/types';
import AgentPanel from './AgentPanel';
import { AgentChoice } from './agentChoice';
import { button, qa, useLabelDom } from './testHelpers';

const env = useLabelDom();
const noop = () => {};
const ARN = 'arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0';

async function mountPanel(edit: (job: LabelJob) => LabelJob) {
  const job = edit(await env.api.labelJob('lb_9e44'));
  const agents = mockAgents(true);
  env.mount(() => (
    <AgentPanel
      job={job} agents={agents} agentsError={null} retryAgents={noop} choice={new AgentChoice(() => agents)}
      instructionsError={null} starting={false} startError={null} lost={false}
      onsaveinstructions={noop} onstart={noop} onagain={noop} onstop={noop} onedit={noop}
    />
  ));
}

describe('AgentPanel after a failed run', () => {
  it('shows the calls, tokens and cost the agent reported, with the cause and Try again', async () => {
    const usage: LabelUsage = { calls: 2, input_tokens: 1_200, cached_input_tokens: 0, output_tokens: 200, cost_usd: 0.024 };
    await mountPanel((job) => ({ ...job, run: { ...job.run!, error: 'You have hit your usage limit', hint: null, usage }, usage }));
    expect(env.target.querySelector('[role="alert"]')?.textContent).toMatch(/Claude Code stopped.*usage limit/);
    expect(button('Try again', env.target)).toBeDefined();
    expect(env.target.textContent).toMatch(/Last run/);
    expect(env.target.textContent).toMatch(/2 calls.*1\.2k tokens in.*200 out.*\$0\.02/);
    expect(env.target.textContent).toMatch(/Tokens and cost as reported by the agent/);
  });

  it('shows no cost when the agent reported none', async () => {
    const usage: LabelUsage = { calls: 1, input_tokens: 900, cached_input_tokens: 0, output_tokens: 40, cost_usd: null };
    await mountPanel((job) => ({ ...job, run: { ...job.run!, usage }, usage }));
    expect(env.target.textContent).toMatch(/1 call.*900 tokens in.*40 out/);
    expect(env.target.textContent).not.toMatch(/\$/);
  });
});

describe('AgentPanel with a long model id', () => {
  it.each<[string, (job: LabelJob) => LabelJob]>([
    ['failed', (job) => ({ ...job, run: { ...job.run!, model: ARN } })],
    ['completed', (job) => ({ ...job, run: { ...job.run!, model: ARN, outcome: 'completed', error: null, hint: null } })],
    ['live', (job) => ({ ...job, status: 'running', run: { ...job.run!, model: ARN, outcome: null, finished: null, error: null, hint: null } })],
  ])("shows it whole in the %s run's line, an item that wraps", async (_, edit) => {
    await mountPanel(edit);
    const item = qa<HTMLElement>('.ui-meta > *', env.target).find((e) => e.textContent?.trim() === ARN);
    expect(item?.classList.contains('model')).toBe(true);
    expect(item?.closest('.truncate, [title]')).toBeNull();
    expect(item?.querySelector('.truncate, [title]')).toBeNull();
  });

  it("wraps the id in each line's column, no wider than the rail; the jobs list's Agent cell stays capped", () => {
    const rule = (file: string, selector: string) => {
      const src = readFileSync(resolve(process.cwd(), file), 'utf8');
      const at = src.indexOf(`\n  ${selector} {`);
      return at < 0 ? '' : src.slice(at, src.indexOf('}', at));
    };
    expect(rule('src/routes/label/AgentPanel.tsx', ':global(.ui-meta) > .model')).toContain('white-space: normal');
    expect(rule('src/routes/label/AgentPanel.tsx', '.model > span')).toMatch(/min-width: 0;\s+overflow-wrap: anywhere/);
    expect(rule('src/routes/label/AgentPanel.tsx', '.last')).toContain('grid-template-columns: minmax(0, 1fr)');
    expect(rule('src/routes/label/AgentPanel.tsx', '.progress')).toContain('grid-template-columns: minmax(0, 1fr)');
    expect(rule('src/routes/LabelJobs.tsx', '.name-cell, .agent-cell')).toContain('max-width: 0');
  });
});
