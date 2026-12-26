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
use crate::synthetic::math;
use crate::world::boxes::FrameBox;
use crate::world::env::{
    EnvBase, EnvConfig, Environment, continuous_space, discrete_space, entity, impl_env_common,
    parse_car_action, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};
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

#[derive(Clone, Default)]
pub(super) struct RacerState {
    pub(super) hp: u32,
    laps: u32,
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

/// Interactive perspective 3D highway / circuit racer environment.
#[derive(Clone)]
pub struct Racer3dEnv {
    pub(super) base: EnvBase,
    continuous: bool,
    pub(super) s: RacerState,
}

impl Racer3dEnv {
    /// Creates a new `racer3d` environment (default: 2D continuous `["steer", "throttle"]`; 5-way discrete if `cfg.continuous == Some(false)`).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(true);
        let mut env = Racer3dEnv { base: EnvBase::new(cfg), continuous, s: RacerState::default() };
        env.reset(0);
        env
    }

    fn build_track(&mut self) {
        let rng = &mut self.base.rng;
        let (phase_c1, phase_c2, phase_h1, phase_h2) =
            (rng.uniform(0.0, TAU), rng.uniform(0.0, TAU), rng.uniform(0.0, TAU), rng.uniform(0.0, TAU));
        let (amp_c1, amp_c2, amp_h1, amp_h2) =
            (rng.uniform(0.55, 0.95), rng.uniform(0.25, 0.55), rng.uniform(0.9, 1.6), rng.uniform(0.4, 0.8));

        self.s.segments.clear();
        self.s.segments.reserve(ROAD_SEGS);
        for i in 0..ROAD_SEGS {
            let th = TAU * i as f32 / ROAD_SEGS as f32;
            let ((s1, _), (s2, _), (h1, _), (_, h2)) = (
                math::sin_cos(2.0 * th + phase_c1),
                math::sin_cos(3.0 * th + phase_c2),
                math::sin_cos(2.0 * th + phase_h1),
                math::sin_cos(4.0 * th + phase_h2),
            );
            let straight_blend = if !(10..=ROAD_SEGS - 10).contains(&i) { 0.25 } else { 1.0 };
            self.s.segments.push(RoadSeg {
                curve: (amp_c1 * s1 + amp_c2 * s2) * straight_blend,
                elev: amp_h1 * h1 + amp_h2 * h2,
            });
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
        let wf = self.base.cfg.resolution[0] as f32;
        wf * 0.5 + self.s.last_steer * wf * 0.035
    }
}

impl Environment for Racer3dEnv {
    impl_env_common!("racer3d");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["steer", "throttle"], &[-1.0, -1.0], &[1.0, 1.0])
        } else {
            discrete_space(&["coast", "accel", "brake", "left", "right"])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0x8ACE_83D1);
        let player_x = self.base.rng.uniform(-0.18, 0.18);
        let sky_offset = self.base.rng.uniform(0.0, 1.0);
        self.s = RacerState { hp: INITIAL_HP, player_x, speed: 0.48, sky_offset, ..Default::default() };
        self.s.prev_player_sx = self.player_screen_x();
        self.build_track();

        const LANES: [f32; 3] = [-0.62, 0.0, 0.62];
        for i in 0..6usize {
            let z = (14.0 + i as f32 * 28.0 + self.base.rng.uniform(-3.0, 3.0)).rem_euclid(ROAD_SEGS as f32);
            let lane = if i == 0 { 0.0 } else { LANES[(i + self.base.rng.below(3)) % 3] };
            let speed = self.base.rng.uniform(0.42, 0.68);
            self.s.rivals.push(Rival {
                id: 10 + i as u32,
                z,
                lane_x: lane,
                target_lane: lane,
                speed,
                color: RIVAL_PALETTE[i % RIVAL_PALETTE.len()],
                prev_screen: None,
            });
        }
        for i in 0..5usize {
            let seg = (22 + i * 34 + self.base.rng.below(6)) % ROAD_SEGS;
            let lane_x = LANES[self.base.rng.below(LANES.len())];
            self.s.boost_pads.push(BoostPad {
                id: 20 + i as u32,
                seg,
                lane_x,
                cooldown: 0,
                occupied: false,
                prev_screen: None,
            });
        }

        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        let prev_proj = self.project_road();
        let (w_f, h_f) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let prev_player_sx = self.player_screen_x();
        let s = &mut self.s;
        s.prev_player_sx = prev_player_sx;
        let pz = s.player_z;
        let prev_look = prev_proj[7.min(DRAW_DIST)];
        s.prev_cp_screen = Some((prev_look.sx.clamp(0.0, w_f), prev_look.sy.clamp(0.0, h_f)));
        for rv in &mut s.rivals {
            rv.prev_screen = Self::project_on_road_at(pz, &prev_proj, rv.z, rv.lane_x)
                .map(|(sx, sy, _, _, _)| (sx.clamp(0.0, w_f), sy.clamp(0.0, h_f)));
        }
        for bp in &mut s.boost_pads {
            bp.prev_screen = (bp.cooldown == 0)
                .then(|| {
                    Self::project_on_road_at(pz, &prev_proj, bp.seg as f32, bp.lane_x)
                        .map(|(sx, sy, _, _, _)| (sx.clamp(0.0, w_f), sy.clamp(0.0, h_f)))
                })
                .flatten();
        }

        let (steer, throttle) = parse_car_action(action, -0.8, 0.7, true);
        (s.last_steer, s.last_throttle) = (steer, throttle);

        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);
        s.boost_timer = s.boost_timer.saturating_sub(1);
        s.invuln_cd = s.invuln_cd.saturating_sub(1);
        s.hit_flash = s.hit_flash.saturating_sub(1);
        for bp in &mut s.boost_pads {
            bp.cooldown = bp.cooldown.saturating_sub(1);
        }

        let max_spd = if s.boost_timer > 0 { BOOST_MAX_SPEED } else { BASE_MAX_SPEED };
        let accel = if throttle >= 0.0 { throttle * 0.14 } else { throttle * 0.20 };
        s.speed = (s.speed + accel).clamp(0.0, max_spd);
        if s.boost_timer > 0 {
            s.speed = (s.speed + 0.08).min(BOOST_MAX_SPEED);
        }

        let on_road = s.player_x.abs() <= 1.0;
        s.speed *= if on_road { 0.965 } else { 0.87 };
        if !on_road {
            reward -= 0.04;
            events |= event::WALL_BOUNCE;
        }

        let cur_seg = (s.player_z.floor() as usize) % ROAD_SEGS;
        let curve = s.segments[cur_seg].curve;
        let spd_ratio = (s.speed / BASE_MAX_SPEED).clamp(0.0, 1.5);
        let prev_px = s.player_x;
        let steer_delta = steer * 0.165 * (0.40 + 0.60 * spd_ratio.min(1.0));
        let drift = -curve * spd_ratio * spd_ratio * 0.115;
        s.player_x = (s.player_x + steer_delta + drift).clamp(-1.82, 1.82);
        s.sky_offset = (s.sky_offset + curve * s.speed * 0.012).rem_euclid(1.0);

        let prev_z = s.player_z;
        let raw_next_z = prev_z + s.speed;
        if raw_next_z >= ROAD_SEGS as f32 {
            s.laps += 1;
            self.base.award(&mut reward, &mut events, 3.0, event::GOAL);
        }
        s.player_z = raw_next_z.rem_euclid(ROAD_SEGS as f32);

        if on_road {
            self.base.award(&mut reward, &mut events, 0.05 * (s.speed / BASE_MAX_SPEED), event::NONE);
        }

        for bp in &mut s.boost_pads {
            let before_dz = Self::signed_dz(prev_z + NEAR_Z, bp.seg as f32);
            let after_dz = Self::signed_dz(s.player_z + NEAR_Z, bp.seg as f32);
            let in_pad_x = (s.player_x - bp.lane_x).abs() <= 0.42;
            let in_pad = after_dz.abs() <= 1.05 && in_pad_x;
            let swept = before_dz > 0.0 && after_dz <= 0.0 && before_dz - after_dz < 6.0 && in_pad_x;
            if bp.cooldown == 0 && !bp.occupied && s.speed > 0.05 && (in_pad || swept) {
                (bp.cooldown, s.boost_timer) = (20, 14);
                s.speed = (s.speed + 0.42).min(BOOST_MAX_SPEED);
                self.base.award(&mut reward, &mut events, 0.6, event::COLLECT);
            }
            bp.occupied = in_pad;
        }

        const LANES: [f32; 3] = [-0.62, 0.0, 0.62];
        for rv in &mut s.rivals {
            let (prev_rv_z, prev_rv_x) = (rv.z, rv.lane_x);
            let before_rel = Self::signed_dz(prev_z + NEAR_Z, prev_rv_z);
            rv.z = (rv.z + rv.speed).rem_euclid(ROAD_SEGS as f32);
            let after_rel = Self::signed_dz(s.player_z + NEAR_Z, rv.z);
            if after_rel.abs() > 14.0 && self.base.rng.chance(0.03) {
                rv.target_lane = LANES[self.base.rng.below(LANES.len())];
            }
            rv.lane_x += (rv.target_lane - rv.lane_x).clamp(-0.04, 0.04);

            let crossed_fwd = before_rel > 0.0 && after_rel <= 0.0 && before_rel - after_rel < 12.0;
            let crossed_rev = before_rel < 0.0 && after_rel >= 0.0 && after_rel - before_rel < 12.0;
            let crossed = crossed_fwd || crossed_rev;
            let fwd_overlap = (0.0..0.85).contains(&after_rel);
            let lat_gap = if crossed {
                let denom = (before_rel - after_rel).abs().max(1e-4);
                let t = (before_rel.abs() / denom).clamp(0.0, 1.0);
                ((prev_px + (s.player_x - prev_px) * t) - (prev_rv_x + (rv.lane_x - prev_rv_x) * t)).abs()
            } else {
                (s.player_x - rv.lane_x).abs()
            };
            if (fwd_overlap || crossed) && lat_gap < 0.34 {
                if s.invuln_cd == 0 && done == DoneFlag::Running {
                    (s.invuln_cd, s.hit_flash, s.boost_timer) = (6, 3, 0);
                    s.speed *= 0.32;
                    rv.z = (s.player_z + NEAR_Z + 2.0).rem_euclid(ROAD_SEGS as f32);
                    rv.prev_screen = None;
                    s.hp = s.hp.saturating_sub(1);
                    let (pen, ev) = if s.hp == 0 {
                        done = DoneFlag::Terminated;
                        (-2.0, event::COLLISION | event::MISS)
                    } else {
                        (-0.8, event::COLLISION)
                    };
                    self.base.award(&mut reward, &mut events, pen, ev);
                }
            } else if done == DoneFlag::Running && crossed_fwd && s.speed > rv.speed {
                self.base.award(&mut reward, &mut events, 0.8, event::COLLECT);
            }
        }

        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        self.render_frame()
    }

    fn render_boxes(&self) -> Vec<FrameBox> {
        self.compute_render_boxes()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let proj = self.project_road();
        let mut entities = Vec::with_capacity(2 + s.rivals.len() + s.boost_pads.len());

        let player_sx = self.player_screen_x();
        entities.push(entity(
            0,
            "player",
            [player_sx, h * 0.86],
            [player_sx - s.prev_player_sx, 0.0],
            (w * 0.11).max(3.0),
            PLAYER_RGB,
            s.hp > 0,
        ));

        let look = proj[7.min(DRAW_DIST)];
        let (cp_x, cp_y) = (look.sx.clamp(0.0, w), look.sy.clamp(0.0, h));
        let (cp_vx, cp_vy) = s.prev_cp_screen.map_or((0.0, 0.0), |(px, py)| (cp_x - px, cp_y - py));
        entities.push(entity(
            1,
            "checkpoint",
            [cp_x, cp_y],
            [cp_vx, cp_vy],
            (look.rw * 0.35).clamp(2.0, w * 0.5),
            CHECKPOINT_RGB,
            true,
        ));

        let mut push_road = |id, kind, z, lane_x, prev: Option<(f32, f32)>, r_mul: f32, col| {
            if let Some((sx, sy, rw, _, _)) = self.project_on_road(&proj, z, lane_x) {
                let (cx, cy) = (sx.clamp(0.0, w), sy.clamp(0.0, h));
                let (vx, vy) = prev.map_or((0.0, 0.0), |(px, py)| (cx - px, cy - py));
                entities.push(entity(
                    id,
                    kind,
                    [cx, cy],
                    [vx, vy],
                    (rw * r_mul).clamp(1.5, w * 0.35),
                    col,
                    true,
                ));
            }
        };
        for rv in &s.rivals {
            push_road(rv.id, "rival", rv.z, rv.lane_x, rv.prev_screen, 0.17, rv.color);
        }
        for bp in s.boost_pads.iter().filter(|bp| bp.cooldown == 0) {
            push_road(bp.id, "boost", bp.seg as f32, bp.lane_x, bp.prev_screen, 0.22, BOOST_RGB);
        }
        self.base.step_info(entities)
    }
}
