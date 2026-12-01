// Vision benchmark condition catalog, default plan, axis metadata, and deterministic agent plan designer.

import type { BenchAxisInfo, BenchCatalog, BenchCondition, BenchConditionGroup, BenchPlan, BenchPlanCondition, LabelAgentId, LabelUsage } from '../types';
import { AXES, AXIS_NAME, AXIS_WEIGHT, MAX_SEVERITY } from '../../bench/rules';
import { hash } from './rng';
import { claudeCost } from './util';

const cond = (id: string, name: string, group: BenchConditionGroup, description: string): BenchCondition => ({ id, name, group, description });

export const CONDITIONS: BenchCondition[] = [
  cond('low_light', 'Low light', 'light', 'Darkens the scene as a short exposure does and adds the sensor noise that comes with it: dusk, indoors, night.'),
  cond('overexposure', 'Overexposure', 'light', 'Brightens the scene as a long exposure does, clipping highlights to white: glare, a bright sky, a flash too close.'),
  cond('low_contrast', 'Low contrast', 'light', "Pulls every pixel toward the image's mean grey: flat light, an overcast day, a washed-out screen."),
  cond('defocus', 'Defocus', 'blur', 'Blurs the image as a lens out of focus does.'),
  cond('motion_blur', 'Motion blur', 'blur', 'Smears the image along one direction, as a moving camera or subject does during the exposure.'),
  cond('sensor_noise', 'Sensor noise', 'noise', 'Adds grain to every pixel and channel, as a small or hot sensor does.'),
  cond('haze', 'Haze', 'medium', 'Scatters light: blends the scene toward a bright veil and softens detail, as fog, smoke or murky water do.'),
  cond('color_cast', 'Colour cast', 'medium', 'Absorbs red and tints the scene blue-green, as water does with depth (or tinted light).'),
  cond('jpeg', 'JPEG compression', 'digital', 'Re-encodes the image as a low-quality JPEG, with the blocks and smeared colour of strong compression.'),
  cond('low_resolution', 'Low resolution', 'digital', 'Downscales the image and scales it back up, so fine detail is lost: a cheap camera, a digital zoom.'),
  cond('distance', 'Distance', 'geometry', 'Shrinks the whole scene onto a canvas of the same size, so every object is smaller, as if seen from farther away; the true boxes move with it.'),
  cond('occlusion', 'Occlusion', 'geometry', 'Covers part of every object with a flat patch, as something in front of it would; the true boxes stay.'),
];

export const HARDNESS: Record<string, number> = {
  low_light: 0.46, overexposure: 0.3, low_contrast: 0.34, defocus: 0.52, motion_blur: 0.5, sensor_noise: 0.42,
  haze: 0.5, color_cast: 0.22, jpeg: 0.26, low_resolution: 0.44, distance: 0.62, occlusion: 0.48,
};

const AXIS_DESCRIPTION: Record<(typeof AXES)[number], string> = {
  accuracy: 'mAP@0.5:0.95 on the unchanged images.',
  robustness: "The weighted mean, over the plan's conditions, of the accuracy kept.",
  self_labeling: 'The share of all objects it labels by itself while at least 9 in 10 of its labels are right.',
  calibration: 'One minus the expected calibration error of its confidences.',
  localization: 'The mean IoU of its correct detections, rescaled from 0.5–1 to 0–1.',
};

export const AXIS_INFO: BenchAxisInfo[] = AXES.map((axis) => ({ axis, name: AXIS_NAME[axis], weight: AXIS_WEIGHT[axis], description: AXIS_DESCRIPTION[axis] }));

export function catalog(): BenchCatalog {
  return {
    conditions: CONDITIONS.map((x) => ({ ...x })),
    severities: MAX_SEVERITY,
    default_plan: { conditions: CONDITIONS.map((x) => ({ condition: x.id, severities: [1, 3, 5], weight: 1, why: null })), rationale: null, designed_by: null },
    axes: AXIS_INFO.map((a) => ({ ...a })),
  };
}

export const conditionName = (id: string) => CONDITIONS.find((x) => x.id === id)?.name ?? id;

// ---------- agent plan designer ----------

type RuleCond = [id: string, weight: number, severities: number[], why: string];
type Rule = [words: RegExp, scene: string, conditions: RuleCond[]];

const S135 = [1, 3, 5];
const S1_5 = [1, 2, 3, 4, 5];
const S2_5 = [2, 3, 4, 5];

const RULES: Rule[] = [
  [/\b(water|pond|lake|river|fish|koi|aquarium|underwater|murky|tank)\b/i, 'looks through water', [
    ['haze', 3, S2_5, 'Murky water veils everything a little way from the lens: the camera’s everyday condition, at every severity.'],
    ['color_cast', 3, S1_5, 'Water and algae turn the image green, more on some days than others; white balance does not undo it.'],
    ['low_contrast', 2, S135, 'Fish over a muddy bottom differ little in tone from it.'],
    ['occlusion', 2, S135, 'Lily pads and plants hide parts of the fish.'],
    ['motion_blur', 1, [1, 3], 'Fish move, and in dim light the shutter stays open longer; mild severities only.'],
  ]],
  [/\b(night|dark|dim|dusk|dawn|evening|shift|unlit)\b/i, 'works in little light', [
    ['low_light', 3, S2_5, 'Much of the footage is taken in little light: weighted most, at the higher severities.'],
    ['sensor_noise', 2, S135, 'A camera pushing its gain in the dark adds grain.'],
    ['motion_blur', 2, S135, 'Longer exposures in the dark smear whatever moves.'],
  ]],
  [/\b(drone|aerial|far|distance|distant|wide|high up)\b/i, 'sees its objects from far away', [
    ['distance', 3, S1_5, 'Objects are small and get smaller as the camera is farther: the main question here.'],
    ['low_resolution', 2, S135, 'Far objects are few pixels wide, as on a cheaper sensor.'],
  ]],
  [/\b(conveyor|belt|moving|fast|vehicle|traffic|car|cars|sport|running)\b/i, 'watches things that move', [
    ['motion_blur', 3, S1_5, 'Objects pass the camera fast: blur along their movement is the rule, not the exception.'],
  ]],
  [/\b(outdoor|outdoors|sun|sunny|glare|window|snow|beach)\b/i, 'faces bright light', [
    ['overexposure', 2, S135, 'Direct sun and glare clip the highlights.'],
    ['low_contrast', 1, [1, 3], 'Bright haze flattens the tones.'],
  ]],
  [/\b(stream|streams|webcam|cctv|security|rtsp|bandwidth|compressed|wifi)\b/i, 'sends a compressed stream', [
    ['jpeg', 2, S2_5, 'The stream is compressed hard when bandwidth drops.'],
    ['low_resolution', 2, S135, 'A stream falls back to a lower resolution under load.'],
  ]],
  [/\b(fog|foggy|smoke|mist|rain|steam|dust)\b/i, 'sees through fog or smoke', [
    ['haze', 3, S1_5, 'Fog and smoke veil the scene.'],
    ['low_contrast', 2, S135, 'Under a veil, tones crowd towards grey.'],
  ]],
  [/\b(crowd|crowded|cluttered|pile|heap|bin|bins|shelf|shelves|hidden|leaves|overlap\w*)\b/i, 'sees objects in clutter', [
    ['occlusion', 2, S135, 'Objects lie over each other and are seldom seen whole.'],
  ]],
  [/\b(handheld|phone|close|macro|autofocus|focus)\b/i, 'is held or focused by hand', [
    ['defocus', 2, S135, 'A handheld camera often misses its focus.'],
  ]],
];

const FALLBACK: RuleCond[] = [
  ['low_light', 1, S135, 'Most cameras see dim light some of the time.'],
  ['motion_blur', 1, S135, 'Whatever moves blurs a little.'],
  ['sensor_noise', 1, S135, 'Every sensor adds some grain.'],
  ['jpeg', 1, S135, 'Images are usually saved or sent as JPEG.'],
  ['defocus', 1, S135, 'A lens is not always in focus.'],
];

const joinList = (xs: string[]) => (xs.length <= 1 ? (xs[0] ?? '') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);

export function designPlan(text: string, agent: LabelAgentId, model: string | null): BenchPlan {
  const hits = RULES.filter(([words]) => words.test(text));
  const by = new Map<string, BenchPlanCondition>();
  for (const [id, weight, severities, why] of hits.length ? hits.flatMap(([, , cs]) => cs) : FALLBACK) {
    const had = by.get(id);
    if (!had) by.set(id, { condition: id, severities: [...severities], weight, why });
    else {
      const merged = [...new Set([...had.severities, ...severities])].sort((a, b) => a - b);
      if (weight > had.weight) by.set(id, { condition: id, severities: merged, weight, why });
      else had.severities = merged;
    }
  }
  const conditions = CONDITIONS.map((c) => by.get(c.id)).filter((c): c is BenchPlanCondition => !!c);
  const top = [...conditions].sort((a, b) => b.weight - a.weight).filter((c, _, all) => c.weight === all[0]!.weight);
  const inText = (name: string) => name.replace(/^[A-Z][a-z]/, (m) => m.toLowerCase());
  const left = CONDITIONS.filter((c) => !by.has(c.id)).map((c) => inText(c.name));
  const rationale = hits.length
    ? `This camera ${joinList(hits.map(([, scene]) => scene))}. The plan weights ${joinList(top.map((c) => inText(conditionName(c.condition))))} most and runs ${conditions.length} of the catalog's ${CONDITIONS.length} conditions. It leaves out ${left.length <= 5 ? joinList(left) : `${joinList(left.slice(0, 4))} and ${left.length - 4} more`}: not what this camera meets.`
    : 'The description says little about where the camera is, so the plan takes the troubles most cameras meet, at equal weight. Describe the scene (light, distance, what moves) for a sharper plan.';
  return { conditions, rationale, designed_by: { agent, model } };
}

export function designUsage(text: string, agent: LabelAgentId, model: string | null): LabelUsage {
  const input = (agent === 'claude' ? 1_840 : agent === 'antigravity' ? 2_200 : 10_900) + 4 * 1_012 + Math.round(text.length / 4) + (hash(text) % 90);
  const output = 610 + (hash(`${text}:out`) % 240);
  return { calls: 1, input_tokens: input, cached_input_tokens: 0, output_tokens: output, cost_usd: claudeCost(agent, model, input, 0, output) };
}
