//! Runs the independent steps of a forward plan side by side.
//!
//! wgpu puts a barrier before a dispatch whose buffers change use within the compute pass, and every barrier waits for
//! all earlier compute work. A plan that reuses its buffers step by step therefore runs strictly one step at a time.
//! [`schedule`] sorts the steps into levels: a step's level is one more than the highest level it depends on, so the
//! steps of one level never need each other. One barrier per level is then nearly always enough, because
//!
//! - everything the level reads is announced before its first dispatch ([`Level::reads`]), and
//! - its second and later dispatches write buffers the compute pass has not used yet ([`Schedule::lifetimes`]).
//!
//! The exception is a dispatch that changes an existing buffer in place. It goes first in its level, and every further
//! one in the same level adds a barrier of its own.
//!
//! wgpu still tracks every buffer: a wrong guess here costs a barrier. Only a wrong order would change results, and
//! [`Schedule::check`] tests the order against the buffers the steps really bind.

/// One use of a resource by a step. A resource is one lifetime of a plan buffer, an input, a result or a listed tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Use {
    pub(super) res: usize,
    pub(super) writes: bool,
}

/// What a step touches, and whether it is a dispatch (copies and clears end the compute pass).
#[derive(Clone, Debug, Default)]
pub(super) struct StepUses {
    pub(super) uses: Vec<Use>,
    pub(super) dispatch: bool,
}

/// Steps that do not need each other, `order[start..end]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Level {
    pub(super) start: usize,
    pub(super) end: usize,
    /// Position of the level's first dispatch; copies and clears come before it.
    pub(super) first_dispatch: usize,
    /// Resources to announce as read before the first dispatch. Empty when that dispatch's own barrier is enough.
    pub(super) reads: Vec<usize>,
    /// Submit after this level.
    pub(super) submit: bool,
}

pub(super) struct Schedule {
    /// Recorded index of every step, in encoding order.
    pub(super) order: Vec<usize>,
    pub(super) levels: Vec<Level>,
    /// `(first, last)` level in which every resource needs its buffer for itself. Starts with the compute pass for what
    /// a level's second or later dispatch writes, so that dispatch never waits for an earlier use of the buffer.
    pub(super) lifetimes: Vec<(usize, usize)>,
}

/// Level of every step: after the last write of what it reads, and after every earlier use of what it writes.
fn levels_of(steps: &[StepUses], resources: usize) -> Vec<usize> {
    // Per resource, one more than the highest level that wrote it, and that touched it at all.
    let mut written = vec![0usize; resources];
    let mut touched = vec![0usize; resources];
    steps
        .iter()
        .map(|s| {
            let level = s
                .uses
                .iter()
                .map(|u| if u.writes { touched[u.res] } else { written[u.res] })
                .max()
                .unwrap_or(0);
            for u in &s.uses {
                touched[u.res] = touched[u.res].max(level + 1);
                if u.writes {
                    written[u.res] = level + 1;
                }
            }
            level
        })
        .collect()
}

/// Sorts `steps` (in recorded order) into levels. A command buffer ends after the level that reaches `first_submit`
/// dispatches, then twice as many, and so on up to `every`. A level is never split, so it can hold more than that.
pub(super) fn schedule(steps: &[StepUses], resources: usize, first_submit: u32, every: u32) -> Schedule {
    let level_of = levels_of(steps, resources);
    let mut first_touch = vec![usize::MAX; resources];
    for (i, s) in steps.iter().enumerate() {
        for u in &s.uses {
            first_touch[u.res] = first_touch[u.res].min(i);
        }
    }
    // A dispatch that changes an existing buffer gets a barrier of its own, so it goes first in its level.
    let in_place = |i: usize| steps[i].uses.iter().any(|u| u.writes && first_touch[u.res] != i);
    let mut order: Vec<usize> = (0..steps.len()).collect();
    order.sort_by_key(|&i| (level_of[i], steps[i].dispatch, !in_place(i), i));

    let mut levels: Vec<Level> = Vec::new();
    let mut lifetimes = vec![(usize::MAX, 0usize); resources];
    for (i, s) in steps.iter().enumerate() {
        for u in &s.uses {
            let life = &mut lifetimes[u.res];
            *life = (life.0.min(level_of[i]), life.1.max(level_of[i]));
        }
    }
    // Resources written in the current pass and not read since: only their first reader needs a barrier.
    let mut pending = vec![false; resources];
    let (mut pass_start, mut count, mut limit) = (0usize, 0u32, first_submit.min(every).max(1));
    let mut start = 0;
    while start < order.len() {
        let level = levels.len();
        let end = start + order[start..].iter().take_while(|&&i| level_of[i] == level).count();
        let first_dispatch = start + order[start..end].iter().take_while(|&&i| !steps[i].dispatch).count();
        if first_dispatch > start {
            pass_start = level;
            pending.fill(false);
        }
        let mut reads = Vec::new();
        let late = order[(first_dispatch + 1).min(end)..end].iter();
        if late.clone().any(|&i| steps[i].uses.iter().any(|u| !u.writes && pending[u.res])) {
            for &i in &order[first_dispatch..end] {
                for u in steps[i].uses.iter().filter(|u| !u.writes && pending[u.res]) {
                    if !reads.contains(&u.res) {
                        reads.push(u.res);
                    }
                }
            }
        }
        for &i in late {
            for u in steps[i].uses.iter().filter(|u| u.writes && first_touch[u.res] == i) {
                lifetimes[u.res].0 = lifetimes[u.res].0.min(pass_start);
            }
        }
        for &i in &order[first_dispatch..end] {
            for u in &steps[i].uses {
                pending[u.res] = u.writes;
            }
        }
        count += (end - start) as u32;
        let submit = count >= limit;
        if submit {
            count = 0;
            limit = limit.saturating_mul(2).min(every).max(1);
            pass_start = level + 1;
            pending.fill(false);
        }
        levels.push(Level { start, end, first_dispatch, reads, submit });
        start = end;
    }
    Schedule { order, levels, lifetimes }
}

impl Schedule {
    /// Tests the order against the buffers the steps really bind; `buffer_of[r]` holds resource `r`. No step may touch
    /// a buffer another step of its level writes, and every step must find the values it found in the recording.
    pub(super) fn check(&self, steps: &[StepUses], buffer_of: &[usize]) -> Result<(), String> {
        let bound: Vec<Vec<(usize, bool)>> =
            steps.iter().map(|s| s.uses.iter().map(|u| (buffer_of[u.res], u.writes)).collect()).collect();
        let mut seen = vec![false; steps.len()];
        // Buffer -> resource it holds, and the resources that already hold a value.
        let mut holds: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut started = std::collections::HashSet::new();
        for (l, level) in self.levels.iter().enumerate() {
            let members = &self.order[level.start..level.end];
            for (n, &i) in members.iter().enumerate() {
                if std::mem::replace(&mut seen[i], true) {
                    return Err(format!("step {i} is listed twice"));
                }
                for &j in &members[..n] {
                    if let Some((b, _)) =
                        bound[i].iter().find(|(b, w)| bound[j].iter().any(|(c, v)| b == c && (*w || *v)))
                    {
                        return Err(format!(
                            "steps {j} and {i} of level {l} share buffer {b}, which one writes"
                        ));
                    }
                }
            }
            for &i in members {
                for (u, (buf, _)) in steps[i].uses.iter().zip(&bound[i]) {
                    if started.contains(&u.res) && holds.get(buf) != Some(&u.res) {
                        return Err(format!("step {i} uses buffer {buf} after another value replaced it"));
                    }
                }
            }
            for &i in members {
                for (u, (buf, _)) in steps[i].uses.iter().zip(&bound[i]) {
                    holds.insert(*buf, u.res);
                    started.insert(u.res);
                }
            }
        }
        // Within one resource, writes keep their recorded place among all uses.
        let mut position = vec![0usize; steps.len()];
        for (p, &i) in self.order.iter().enumerate() {
            position[i] = p;
        }
        let mut uses: std::collections::HashMap<usize, Vec<(usize, bool)>> = std::collections::HashMap::new();
        for (i, s) in steps.iter().enumerate() {
            for u in &s.uses {
                uses.entry(u.res).or_default().push((i, u.writes));
            }
        }
        for (r, list) in uses {
            for (n, &(j, w)) in list.iter().enumerate() {
                if let Some(&(i, _)) =
                    list[..n].iter().find(|&&(i, v)| (w || v) && i != j && position[i] > position[j])
                {
                    return Err(format!("steps {i} and {j} changed places on resource {r}"));
                }
            }
        }
        match seen.iter().position(|s| !s) {
            Some(i) => Err(format!("step {i} is missing")),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::alias::{LiveInterval, alias_internal_intervals};
    use super::*;
    use folo_core::rng::Rng;

    const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE;

    fn step(reads: &[usize], writes: &[usize]) -> StepUses {
        let uses = reads.iter().map(|&res| Use { res, writes: false });
        let writes = writes.iter().map(|&res| Use { res, writes: true });
        StepUses { uses: uses.chain(writes).collect(), dispatch: true }
    }

    /// Buffers of every resource, as `build_plan` assigns them.
    fn buffers(s: &Schedule, size: impl Fn(usize) -> u64) -> Vec<usize> {
        let interval = |(r, &(first_use, last_use)): (usize, &(usize, usize))| {
            assert!(first_use <= last_use, "every resource is used");
            LiveInterval { size: size(r), usage: USAGE, first_use, last_use }
        };
        alias_internal_intervals(&s.lifetimes.iter().enumerate().map(interval).collect::<Vec<_>>()).0
    }

    fn bound(steps: &[StepUses], slot: &[usize]) -> Vec<Vec<(usize, bool)>> {
        steps.iter().map(|s| s.uses.iter().map(|u| (slot[u.res], u.writes)).collect()).collect()
    }

    /// Barriers with work before them, by wgpu's rule: a dispatch waits if one of its buffers was used differently
    /// since the pass began, or is written and was used at all.
    fn waits(s: &Schedule, bound: &[Vec<(usize, bool)>], slot: &[usize]) -> usize {
        let (mut state, mut work, mut waits) = (std::collections::HashMap::new(), false, 0);
        for l in &s.levels {
            let announce = l.reads.iter().map(|&r| (slot[r], false)).collect::<Vec<_>>();
            for (n, uses) in std::iter::once(&announce)
                .chain(s.order[l.start..l.end].iter().map(|&i| &bound[i]))
                .enumerate()
            {
                let mut barrier = false;
                for &(b, w) in uses {
                    barrier |= state.insert(b, w).is_some_and(|old| old || w);
                }
                waits += usize::from(barrier && work);
                work = (work && !barrier) || n > 0;
            }
            if l.submit {
                state.clear();
                work = false;
            }
        }
        waits
    }

    #[test]
    fn independent_branches_share_their_levels() {
        // 0 -> 1 -> 2 and 0 -> 3 -> 4, joined by the last step.
        let steps = [
            step(&[], &[0]),
            step(&[0], &[1]),
            step(&[1], &[2]),
            step(&[0], &[3]),
            step(&[3], &[4]),
            step(&[2, 4], &[5]),
        ];
        let s = schedule(&steps, 6, 16, 256);
        assert_eq!(levels_of(&steps, 6), [0, 1, 2, 1, 2, 3]);
        assert_eq!(s.order, [0, 1, 3, 2, 4, 5]);
        // The second branch reads what the pass wrote, so both reads are announced together.
        assert_eq!(s.levels[1].reads, [0]);
        assert_eq!(s.levels[2].reads, [1, 3]);
        assert!(s.levels[3].reads.is_empty());
        let slot = buffers(&s, |_| 64);
        let bound = bound(&steps, &slot);
        s.check(&steps, &slot).unwrap();
        assert_eq!(waits(&s, &bound, &slot), 3);
    }

    #[test]
    fn writes_stay_behind_earlier_readers_and_in_place_steps_go_first() {
        // Step 2 changes resource 0 in place after step 1 read it; step 3 is independent of both.
        let steps = [step(&[], &[0]), step(&[0], &[1]), step(&[1], &[0]), step(&[1], &[2]), step(&[0], &[3])];
        assert_eq!(levels_of(&steps, 4), [0, 1, 2, 2, 3]);
        let swapped = [step(&[], &[0]), step(&[0], &[1]), step(&[1], &[2]), step(&[1], &[0])];
        let s = schedule(&swapped, 3, 16, 256);
        assert_eq!(s.order, [0, 1, 3, 2]);
    }

    #[test]
    fn check_finds_a_shared_write_a_lost_value_and_a_swapped_pair() {
        let steps = [step(&[], &[0]), step(&[0], &[1]), step(&[0], &[2]), step(&[1, 2], &[3])];
        let s = schedule(&steps, 4, 16, 256);
        s.check(&steps, &[0, 1, 2, 0]).unwrap();
        assert!(s.check(&steps, &[0, 1, 1, 2]).unwrap_err().contains("share buffer"));
        let chain = [step(&[], &[0]), step(&[0], &[1]), step(&[1], &[2]), step(&[0, 2], &[3])];
        let s = schedule(&chain, 4, 16, 256);
        assert!(s.check(&chain, &[0, 1, 0, 2]).is_err());
        let mut s = schedule(&chain, 4, 16, 256);
        s.order.swap(1, 2);
        assert!(s.check(&chain, &[0, 1, 2, 3]).unwrap_err().contains("changed places"));
    }

    /// Random programs with in-place updates, copies and several sizes: running each level's steps in any order on the
    /// shared buffers gives every step the values it read in the recording.
    #[test]
    fn random_programs_keep_every_value() {
        let mut rng = Rng::seed(20270101);
        let mut below = |n: usize| rng.below(n as u64) as usize;
        for round in 0..400 {
            let n = 2 + below(70);
            let (mut steps, mut live, mut resources): (Vec<StepUses>, Vec<usize>, usize) =
                (Vec::new(), vec![], 0);
            for _ in 0..n {
                let mut reads: Vec<usize> = Vec::new();
                for _ in 0..below(4).min(live.len()) {
                    let r = live[live.len() - 1 - below(live.len().min(6))];
                    if !reads.contains(&r) {
                        reads.push(r);
                    }
                }
                let mut s = match reads.pop_if(|_| below(5) == 0) {
                    Some(r) => step(&reads, &[r]),
                    None => {
                        live.push(resources);
                        resources += 1;
                        step(&reads, &[resources - 1])
                    }
                };
                s.dispatch = below(12) != 0;
                steps.push(s);
            }
            let s = schedule(&steps, resources, 1 + below(20) as u32, 1 + below(64) as u32);
            let slot = buffers(&s, |r| 64 << (r % 3));
            s.check(&steps, &slot).unwrap_or_else(|e| panic!("round {round}: {e}"));

            // A step's value is its index mixed with everything it read; an update also mixes in the old value.
            let value = |i: usize, seen: &[u64]| {
                seen.iter().fold(i as u64 + 1, |h, &v| (h ^ v).wrapping_mul(0x100_0000_01b3).rotate_left(17))
            };
            let fresh = |i: usize, r: usize| !steps[..i].iter().any(|s| s.uses.iter().any(|u| u.res == r));
            let run = |order: &[usize], at: &dyn Fn(usize) -> usize| {
                let (mut mem, mut out) = (vec![0u64; resources.max(1)], vec![0u64; steps.len()]);
                for &i in order {
                    let seen: Vec<u64> = steps[i]
                        .uses
                        .iter()
                        .filter(|u| !(u.writes && fresh(i, u.res)))
                        .map(|u| mem[at(u.res)])
                        .collect();
                    out[i] = value(i, &seen);
                    for u in steps[i].uses.iter().filter(|u| u.writes) {
                        mem[at(u.res)] = out[i];
                    }
                }
                out
            };
            let recorded: Vec<usize> = (0..steps.len()).collect();
            let want = run(&recorded, &|r| r);
            let mut shuffled = s.order.clone();
            for l in &s.levels {
                let part = &mut shuffled[l.start..l.end];
                for k in (1..part.len()).rev() {
                    part.swap(k, below(k + 1));
                }
            }
            assert_eq!(run(&shuffled, &|r| slot[r]), want, "round {round}");
        }
    }
}
