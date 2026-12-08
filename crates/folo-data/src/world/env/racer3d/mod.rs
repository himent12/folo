//! `racer3d` synthetic 3D environment: perspective 3D highway / circuit racer (OutRun / F-Zero style)
//! with curved road segments, rolling elevation hills, alternating red/white rumble curbs, parallax
//! skyline and mountains, depth-sorted rival cars in lanes, glowing boost pads, player chase-car
//! sprite, speed/lap HUD, overtake and lap rewards, and high-speed crash termination.
//!
//! Default action space: 2D continuous (`["steer", "throttle"]` in `[-1.0, 1.0]`); 5-way discrete
//! (`["coast", "accel", "brake", "left", "right"]`) when `cfg.continuous == Some(false)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round rem_euclid`) and
//! `synthetic::math::sin_cos`.

mod render;

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::world::boxes::FrameBox;
use crate::world::env::{EnvConfig, Environment};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::f32::consts::TAU;

pub(super) const ROAD_SEGS: usize = 180;
pub(super) const DRAW_DIST: usize = 44;
pub(super) const NEAR_Z: f32 = 0.6;
pub(super) const CAM_H: f32 = 1.65;
pub(super) const CAM_D: f32 = 1.15;
const BASE_MAX_SPEED: f32 = 1.15;
pub(super) const BOOST_MAX_SPEED: f32 = 1.62;
const INITIAL_HP: u32 = 2;

pub(super) const PLAYER_RGB: [u8; 3] = [245, 75, 45];
const CHECKPOINT_RGB: [u8; 3] = [245, 245, 245];
pub(super) const BOOST_RGB: [u8; 3] = [45, 240, 250];
const RIVAL_PALETTE: [[u8; 3]; 4] = [
    [245, 205, 40], // electric yellow
    [230, 60, 185], // neon magenta
    [75, 225, 95],  // racing lime
    [60, 145, 245], // cobalt blue
];

#[derive(Clone, Copy)]
pub(super) struct RoadSeg {
    pub(super) curve: f32,
    pub(super) elev: f32,
}

#[derive(Clone)]
pub(super) struct Rival {
    pub(super) id: u32,
    pub(super) z: f32,
    pub(super) lane_x: f32,
    pub(super) target_lane: f32,
    pub(super) speed: f32,
    pub(super) color: [u8; 3],
    pub(super) prev_screen: Option<(f32, f32)>,
}

#[derive(Clone)]
pub(super) struct BoostPad {
    pub(super) id: u32,
    pub(super) seg: usize,
    pub(super) lane_x: f32,
    pub(super) cooldown: u32,
    pub(super) occupied: bool,
    pub(super) prev_screen: Option<(f32, f32)>,
}

#[derive(Clone, Copy)]
pub(super) struct ProjSeg {
    pub(super) sx: f32,
    pub(super) sy: f32,
    pub(super) rw: f32,
    pub(super) seg_idx: usize,
}

/// Interactive perspective 3D highway / circuit racer environment.
#[derive(Clone)]
pub struct Racer3dEnv {
    pub(super) cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    pub(super) hp: u32,
    laps: u32,
    last_events: u32,
    done: DoneFlag,
    pub(super) player_x: f32,
    pub(super) player_z: f32,
    prev_player_sx: f32,
    prev_cp_screen: Option<(f32, f32)>,
    pub(super) speed: f32,
    pub(super) last_steer: f32,
    pub(super) last_throttle: f32,
    pub(super) sky_offset: f32,
    pub(super) boost_timer: u32,
    invuln_cd: u32,
    pub(super) hit_flash: u8,
    pub(super) segments: Vec<RoadSeg>,
    pub(super) rivals: Vec<Rival>,
    pub(super) boost_pads: Vec<BoostPad>,
}

impl Racer3dEnv {
    /// Creates a new `racer3d` environment (default: 2D continuous `["steer", "throttle"]`; 5-way discrete if `cfg.continuous == Some(false)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(true);
        let mut env = Racer3dEnv {
            cfg,
            continuous,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            hp: INITIAL_HP,
            laps: 0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            player_x: 0.0,
            player_z: 0.0,
            prev_player_sx: 0.0,
            prev_cp_screen: None,
            speed: 0.45,
            last_steer: 0.0,
            last_throttle: 0.0,
            sky_offset: 0.0,
            boost_timer: 0,
            invuln_cd: 0,
            hit_flash: 0,
            segments: Vec::new(),
            rivals: Vec::new(),
            boost_pads: Vec::new(),
        };
        env.reset(0);
        env
    }

    fn build_track(&mut self) {
        let phase_c1 = self.rng.uniform(0.0, TAU);
        let phase_c2 = self.rng.uniform(0.0, TAU);
        let phase_h1 = self.rng.uniform(0.0, TAU);
        let phase_h2 = self.rng.uniform(0.0, TAU);
        let amp_c1 = self.rng.uniform(0.55, 0.95);
        let amp_c2 = self.rng.uniform(0.25, 0.55);
        let amp_h1 = self.rng.uniform(0.9, 1.6);
        let amp_h2 = self.rng.uniform(0.4, 0.8);

        self.segments.clear();
        self.segments.reserve(ROAD_SEGS);
        for i in 0..ROAD_SEGS {
            let th = TAU * i as f32 / ROAD_SEGS as f32;
            let (s1, _) = math::sin_cos(2.0 * th + phase_c1);
            let (s2, _) = math::sin_cos(3.0 * th + phase_c2);
            let (h1, _) = math::sin_cos(2.0 * th + phase_h1);
            let (_, h2) = math::sin_cos(4.0 * th + phase_h2);
            // Smooth start/finish straight around seg 0.
            let straight_blend = if !(10..=ROAD_SEGS - 10).contains(&i) { 0.25 } else { 1.0 };
            let curve = (amp_c1 * s1 + amp_c2 * s2) * straight_blend;
            let elev = amp_h1 * h1 + amp_h2 * h2;
            self.segments.push(RoadSeg { curve, elev });
        }
    }

    /// Computes forward track distance from `from_z` to `to_z` modulo `ROAD_SEGS` in `[0, ROAD_SEGS)`.
    #[inline]
    pub(super) fn forward_dz(from_z: f32, to_z: f32) -> f32 {
        (to_z - from_z).rem_euclid(ROAD_SEGS as f32)
    }

    /// Shortest signed circular track delta `to_z - from_z` in `[-ROAD_SEGS/2, ROAD_SEGS/2]`.
    #[inline]
    fn signed_dz(from_z: f32, to_z: f32) -> f32 {
        let len = ROAD_SEGS as f32;
        let mut d = (to_z - from_z).rem_euclid(len);
        if d > len * 0.5 {
            d -= len;
        }
        d
    }

    #[inline]
    pub(super) fn player_screen_x(&self) -> f32 {
        let wf = self.cfg.resolution[0] as f32;
        wf * 0.5 + self.last_steer * wf * 0.035
    }

    fn parse_action(&self, action: &Action) -> (f32, f32) {
        match action {
            Action::Continuous(v) => {
                let steer = v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
                let throttle = v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
                (steer, throttle)
            }
            Action::Discrete(a) => match a {
                1 => (0.0, 1.0),   // accel
                2 => (0.0, -0.8),  // brake
                3 => (-0.85, 0.7), // left
                4 => (0.85, 0.7),  // right
                _ => (0.0, 0.0),   // coast
            },
        }
    }
}

impl Environment for Racer3dEnv {
    fn name(&self) -> &'static str {
        "racer3d"
    }

    fn resolution(&self) -> [u32; 2] {
        self.cfg.resolution
    }

    fn fps(&self) -> f32 {
        self.cfg.fps
    }

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            ActionSpace::Continuous {
                dim: 2,
                names: vec!["steer".into(), "throttle".into()],
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
            }
        } else {
            ActionSpace::Discrete {
                names: vec!["coast".into(), "accel".into(), "brake".into(), "left".into(), "right".into()],
            }
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0x8ACE_83D1]);
        self.step_count = 0;
        self.score = 0.0;
        self.hp = INITIAL_HP;
        self.laps = 0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;
        self.player_x = self.rng.uniform(-0.18, 0.18);
        self.player_z = 0.0;
        self.speed = 0.48;
        self.last_steer = 0.0;
        self.last_throttle = 0.0;
        self.prev_player_sx = self.player_screen_x();
        self.prev_cp_screen = None;
        self.sky_offset = self.rng.uniform(0.0, 1.0);
        self.boost_timer = 0;
        self.invuln_cd = 0;
        self.hit_flash = 0;

        self.build_track();

        // Spawn 6 rival cars distributed along the highway across 3 lanes.
        const LANES: [f32; 3] = [-0.62, 0.0, 0.62];
        self.rivals.clear();
        for i in 0..6usize {
            let z = (14.0 + i as f32 * 28.0 + self.rng.uniform(-3.0, 3.0)).rem_euclid(ROAD_SEGS as f32);
            // Put the first rival near center lane so the opening view is immediately lively.
            let lane = if i == 0 { 0.0 } else { LANES[(i + self.rng.below(3)) % 3] };
            let speed = self.rng.uniform(0.42, 0.68);
            self.rivals.push(Rival {
                id: 10 + i as u32,
                z,
                lane_x: lane,
                target_lane: lane,
                speed,
                color: RIVAL_PALETTE[i % RIVAL_PALETTE.len()],
                prev_screen: None,
            });
        }

        // Spawn 5 glowing boost pads along the circuit.
        self.boost_pads.clear();
        for i in 0..5usize {
            let seg = (22 + i * 34 + self.rng.below(6)) % ROAD_SEGS;
            let lane_x = LANES[self.rng.below(LANES.len())];
            self.boost_pads.push(BoostPad {
                id: 20 + i as u32,
                seg,
                lane_x,
                cooldown: 0,
                occupied: false,
                prev_screen: None,
            });
        }

        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        // Snapshot prior clamped screen positions unconditionally so re-entries never emit stale spikes.
        self.prev_player_sx = self.player_screen_x();
        let prev_proj = self.project_road();
        let pz = self.player_z;
        let (w_f, h_f) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let prev_look = prev_proj[7.min(DRAW_DIST)];
        self.prev_cp_screen = Some((prev_look.sx.clamp(0.0, w_f), prev_look.sy.clamp(0.0, h_f)));
        for rv in &mut self.rivals {
            rv.prev_screen = Self::project_on_road_at(pz, &prev_proj, rv.z, rv.lane_x)
                .map(|(sx, sy, _, _, _)| (sx.clamp(0.0, w_f), sy.clamp(0.0, h_f)));
        }
        for bp in &mut self.boost_pads {
            bp.prev_screen = if bp.cooldown == 0 {
                Self::project_on_road_at(pz, &prev_proj, bp.seg as f32, bp.lane_x)
                    .map(|(sx, sy, _, _, _)| (sx.clamp(0.0, w_f), sy.clamp(0.0, h_f)))
            } else {
                None
            };
        }

        let (steer, throttle) = self.parse_action(action);
        self.last_steer = steer;
        self.last_throttle = throttle;

        let mut events = event::NONE;
        let mut reward = 0.0f32;
        let mut done = DoneFlag::Running;

        self.boost_timer = self.boost_timer.saturating_sub(1);
        self.invuln_cd = self.invuln_cd.saturating_sub(1);
        self.hit_flash = self.hit_flash.saturating_sub(1);
        for bp in &mut self.boost_pads {
            bp.cooldown = bp.cooldown.saturating_sub(1);
        }

        let max_spd = if self.boost_timer > 0 { BOOST_MAX_SPEED } else { BASE_MAX_SPEED };
        let accel = if throttle >= 0.0 { throttle * 0.14 } else { throttle * 0.20 };
        self.speed = (self.speed + accel).clamp(0.0, max_spd);
        if self.boost_timer > 0 {
            self.speed = (self.speed + 0.08).min(BOOST_MAX_SPEED);
        }

        let on_road = self.player_x.abs() <= 1.0;
        let drag = if on_road { 0.965 } else { 0.87 };
        self.speed *= drag;
        if !on_road {
            reward -= 0.04;
            events |= event::WALL_BOUNCE;
        }

        // Steering + OutRun centrifugal curve drift.
        let cur_seg = (self.player_z.floor() as usize) % ROAD_SEGS;
        let curve = self.segments[cur_seg].curve;
        let spd_ratio = (self.speed / BASE_MAX_SPEED).clamp(0.0, 1.5);
        let prev_px = self.player_x;
        let steer_delta = steer * 0.165 * (0.40 + 0.60 * spd_ratio.min(1.0));
        let drift = -curve * spd_ratio * spd_ratio * 0.115;
        self.player_x = (self.player_x + steer_delta + drift).clamp(-1.82, 1.82);

        // Parallax skyline scroll driven by road curvature and speed.
        self.sky_offset = (self.sky_offset + curve * self.speed * 0.012).rem_euclid(1.0);

        // Advance forward along circuit and detect lap completion.
        let prev_z = self.player_z;
        let raw_next_z = prev_z + self.speed;
        if raw_next_z >= ROAD_SEGS as f32 {
            self.laps += 1;
            reward += 3.0;
            self.score += 3.0;
            events |= event::GOAL;
        }
        self.player_z = raw_next_z.rem_euclid(ROAD_SEGS as f32);

        if on_road {
            let prog = 0.05 * (self.speed / BASE_MAX_SPEED);
            reward += prog;
            self.score += prog;
        }

        // Boost pad activation: trigger only on fresh entry or swept crossing while moving; require exit to re-arm.
        for bp in &mut self.boost_pads {
            let before_dz = Self::signed_dz(prev_z + NEAR_Z, bp.seg as f32);
            let after_dz = Self::signed_dz(self.player_z + NEAR_Z, bp.seg as f32);
            let in_pad_z = after_dz.abs() <= 1.05;
            let in_pad_x = (self.player_x - bp.lane_x).abs() <= 0.42;
            let in_pad = in_pad_z && in_pad_x;
            let swept = before_dz > 0.0 && after_dz <= 0.0 && before_dz - after_dz < 6.0 && in_pad_x;
            if bp.cooldown == 0 && !bp.occupied && self.speed > 0.05 && (in_pad || swept) {
                bp.cooldown = 20;
                self.boost_timer = 14;
                self.speed = (self.speed + 0.42).min(BOOST_MAX_SPEED);
                reward += 0.6;
                self.score += 0.6;
                events |= event::COLLECT;
            }
            bp.occupied = in_pad;
        }

        // Advance rival traffic, detect clean overtakes and forward/swept collisions (no ghost hits behind camera).
        const LANES: [f32; 3] = [-0.62, 0.0, 0.62];
        for rv in &mut self.rivals {
            let prev_rv_z = rv.z;
            let prev_rv_x = rv.lane_x;
            let before_rel = Self::signed_dz(prev_z + NEAR_Z, prev_rv_z);
            rv.z = (rv.z + rv.speed).rem_euclid(ROAD_SEGS as f32);
            // Smooth occasional lane weaving when far from player.
            let after_rel = Self::signed_dz(self.player_z + NEAR_Z, rv.z);
            if after_rel.abs() > 14.0 && self.rng.chance(0.03) {
                rv.target_lane = LANES[self.rng.below(LANES.len())];
            }
            let dl = rv.target_lane - rv.lane_x;
            rv.lane_x += dl.clamp(-0.04, 0.04);

            // Swept longitudinal crossing at the chase-car plane (`player_z + NEAR_Z`) or forward overlap.
            let crossed_fwd = before_rel > 0.0 && after_rel <= 0.0 && before_rel - after_rel < 12.0;
            let crossed_rev = before_rel < 0.0 && after_rel >= 0.0 && after_rel - before_rel < 12.0;
            let crossed = crossed_fwd || crossed_rev;
            let fwd_overlap = (0.0..0.85).contains(&after_rel);
            let lat_gap = if crossed {
                let denom = (before_rel - after_rel).abs().max(1e-4);
                let t = (before_rel.abs() / denom).clamp(0.0, 1.0);
                let px_t = prev_px + (self.player_x - prev_px) * t;
                let rx_t = prev_rv_x + (rv.lane_x - prev_rv_x) * t;
                (px_t - rx_t).abs()
            } else {
                (self.player_x - rv.lane_x).abs()
            };
            if (fwd_overlap || crossed) && lat_gap < 0.34 {
                if self.invuln_cd == 0 && done == DoneFlag::Running {
                    self.invuln_cd = 6;
                    self.hit_flash = 3;
                    self.speed *= 0.32;
                    self.boost_timer = 0;
                    // Separate rival cleanly ahead of player and clear prior screen pos so no teleport spike emits.
                    rv.z = (self.player_z + NEAR_Z + 2.0).rem_euclid(ROAD_SEGS as f32);
                    rv.prev_screen = None;
                    self.hp = self.hp.saturating_sub(1);
                    events |= event::COLLISION;
                    if self.hp == 0 {
                        reward -= 2.0;
                        self.score -= 2.0;
                        events |= event::MISS;
                        done = DoneFlag::Terminated;
                    } else {
                        reward -= 0.8;
                        self.score -= 0.8;
                    }
                }
            } else if done == DoneFlag::Running && crossed_fwd && self.speed > rv.speed {
                // Clean overtake!
                reward += 0.8;
                self.score += 0.8;
                events |= event::COLLECT;
            }
        }

        if done == DoneFlag::Running && self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        self.last_events = events;
        self.done = done;
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        self.render_frame()
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        self.compute_render_boxes()
    }

    fn state_info(&self) -> StepInfo {
        let w = self.cfg.resolution[0] as f32;
        let h = self.cfg.resolution[1] as f32;
        let proj = self.project_road();
        let mut entities = Vec::with_capacity(2 + self.rivals.len() + self.boost_pads.len());

        // Player chase car with true screen-space displacement velocity.
        let player_sx = self.player_screen_x();
        entities.push(EntityState {
            id: 0,
            kind: "player".into(),
            x: player_sx,
            y: h * 0.86,
            vx: player_sx - self.prev_player_sx,
            vy: 0.0,
            radius: (w * 0.11).max(3.0),
            color_rgb: PLAYER_RGB,
            active: self.hp > 0,
        });

        // Lookahead road centerline checkpoint (7 segments ahead) with true screen-space velocity.
        let look = proj[7.min(DRAW_DIST)];
        let (cp_x, cp_y) = (look.sx.clamp(0.0, w), look.sy.clamp(0.0, h));
        let (cp_vx, cp_vy) = self.prev_cp_screen.map_or((0.0, 0.0), |(px, py)| (cp_x - px, cp_y - py));
        entities.push(EntityState {
            id: 1,
            kind: "checkpoint".into(),
            x: cp_x,
            y: cp_y,
            vx: cp_vx,
            vy: cp_vy,
            radius: (look.rw * 0.35).clamp(2.0, w * 0.5),
            color_rgb: CHECKPOINT_RGB,
            active: true,
        });

        for rv in &self.rivals {
            if let Some((sx, sy, rw, _, _)) = self.project_on_road(&proj, rv.z, rv.lane_x) {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = rv.prev_screen.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                entities.push(EntityState {
                    id: rv.id,
                    kind: "rival".into(),
                    x: cx,
                    y: cy,
                    vx,
                    vy,
                    radius: (rw * 0.17).clamp(1.5, w * 0.35),
                    color_rgb: rv.color,
                    active: true,
                });
            }
        }

        for bp in &self.boost_pads {
            if bp.cooldown == 0
                && let Some((sx, sy, rw, _, _)) = self.project_on_road(&proj, bp.seg as f32, bp.lane_x)
            {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = bp.prev_screen.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                entities.push(EntityState {
                    id: bp.id,
                    kind: "boost".into(),
                    x: cx,
                    y: cy,
                    vx,
                    vy,
                    radius: (rw * 0.22).clamp(1.5, w * 0.35),
                    color_rgb: BOOST_RGB,
                    active: true,
                });
            }
        }

        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}
