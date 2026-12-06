//! `racer3d` synthetic 3D environment: perspective 3D highway / circuit racer (OutRun / F-Zero style)
//! with curved road segments, rolling elevation hills, alternating red/white rumble curbs, parallax
//! skyline and mountains, depth-sorted rival cars in lanes, glowing boost pads, player chase-car
//! sprite, speed/lap HUD, overtake and lap rewards, and high-speed crash termination.
//!
//! Default action space: 2D continuous (`["steer", "throttle"]` in `[-1.0, 1.0]`); 5-way discrete
//! (`["coast", "accel", "brake", "left", "right"]`) when `cfg.continuous == Some(false)`.
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt floor ceil round rem_euclid`) and
//! `synthetic::math::sin_cos`.

use crate::buffers;
use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::math;
use crate::world::env::{EnvConfig, Environment, fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::f32::consts::TAU;

const ROAD_SEGS: usize = 180;
const DRAW_DIST: usize = 44;
const NEAR_Z: f32 = 0.6;
const CAM_H: f32 = 1.65;
const CAM_D: f32 = 1.15;
const BASE_MAX_SPEED: f32 = 1.15;
const BOOST_MAX_SPEED: f32 = 1.62;
const INITIAL_HP: u32 = 2;

const PLAYER_RGB: [u8; 3] = [245, 75, 45];
const CHECKPOINT_RGB: [u8; 3] = [245, 245, 245];
const BOOST_RGB: [u8; 3] = [45, 240, 250];
const RIVAL_PALETTE: [[u8; 3]; 4] = [
    [245, 205, 40], // electric yellow
    [230, 60, 185], // neon magenta
    [75, 225, 95],  // racing lime
    [60, 145, 245], // cobalt blue
];

#[derive(Clone, Copy)]
struct RoadSeg {
    curve: f32,
    elev: f32,
}

#[derive(Clone)]
struct Rival {
    id: u32,
    z: f32,
    lane_x: f32,
    target_lane: f32,
    speed: f32,
    color: [u8; 3],
    prev_screen: Option<(f32, f32)>,
}

#[derive(Clone)]
struct BoostPad {
    id: u32,
    seg: usize,
    lane_x: f32,
    cooldown: u32,
    occupied: bool,
    prev_screen: Option<(f32, f32)>,
}

#[derive(Clone, Copy)]
struct ProjSeg {
    sx: f32,
    sy: f32,
    rw: f32,
    seg_idx: usize,
}

/// Interactive perspective 3D highway / circuit racer environment.
#[derive(Clone)]
pub struct Racer3dEnv {
    cfg: EnvConfig,
    continuous: bool,
    rng: Rng,
    step_count: u32,
    score: f32,
    hp: u32,
    laps: u32,
    last_events: u32,
    done: DoneFlag,
    player_x: f32,
    player_z: f32,
    prev_player_sx: f32,
    prev_cp_screen: Option<(f32, f32)>,
    speed: f32,
    last_steer: f32,
    last_throttle: f32,
    sky_offset: f32,
    boost_timer: u32,
    invuln_cd: u32,
    hit_flash: u8,
    segments: Vec<RoadSeg>,
    rivals: Vec<Rival>,
    boost_pads: Vec<BoostPad>,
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
    fn forward_dz(from_z: f32, to_z: f32) -> f32 {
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

    fn project_road(&self) -> [ProjSeg; DRAW_DIST + 1] {
        let wf = self.cfg.resolution[0] as f32;
        let hf = self.cfg.resolution[1] as f32;
        let horizon_y = hf * 0.44;
        let base_seg = (self.player_z.floor() as usize) % ROAD_SEGS;
        let seg_frac = self.player_z - self.player_z.floor();
        let next_seg = (base_seg + 1) % ROAD_SEGS;
        let base_elev =
            self.segments[base_seg].elev * (1.0 - seg_frac) + self.segments[next_seg].elev * seg_frac;
        let cam_y = base_elev + CAM_H;

        let mut out = [ProjSeg { sx: wf * 0.5, sy: hf, rw: wf * 0.4, seg_idx: base_seg }; DRAW_DIST + 1];
        let mut x_acc = 0.0f32;
        let mut dx_curve = -self.segments[base_seg].curve * seg_frac * 0.075;

        for (n, slot) in out.iter_mut().enumerate() {
            let seg_idx = (base_seg + n) % ROAD_SEGS;
            let dz = (n as f32 - seg_frac).max(0.22);
            let scale = CAM_D / dz;
            let world_x = x_acc - self.player_x;
            let rel_y = self.segments[seg_idx].elev - cam_y;
            let sx = wf * 0.5 + world_x * scale * wf * 0.46;
            let sy = horizon_y - rel_y * scale * hf * 0.36;
            let rw = scale * wf * 0.46;
            *slot = ProjSeg { sx, sy, rw, seg_idx };
            dx_curve += self.segments[seg_idx].curve * 0.075;
            x_acc += dx_curve;
        }
        out
    }

    /// Projects `(obj_z, lane_x)` onto `(sx, sy, rw, dz, seg_n)` using pre-projected road segments.
    fn project_on_road_at(
        player_z: f32,
        proj: &[ProjSeg; DRAW_DIST + 1],
        obj_z: f32,
        lane_x: f32,
    ) -> Option<(f32, f32, f32, f32, usize)> {
        let dz = Self::forward_dz(player_z, obj_z);
        if dz < NEAR_Z || dz >= (DRAW_DIST - 1) as f32 {
            return None;
        }
        let seg_frac = player_z - player_z.floor();
        let f_idx = dz + seg_frac;
        let i0 = (f_idx.floor() as usize).min(DRAW_DIST - 1);
        let t = (f_idx - i0 as f32).clamp(0.0, 1.0);
        let p0 = proj[i0];
        let p1 = proj[i0 + 1];
        let cx = p0.sx + (p1.sx - p0.sx) * t;
        let sy = p0.sy + (p1.sy - p0.sy) * t;
        let rw = p0.rw + (p1.rw - p0.rw) * t;
        Some((cx + lane_x * rw, sy, rw, dz, i0))
    }

    fn project_on_road(
        &self,
        proj: &[ProjSeg; DRAW_DIST + 1],
        obj_z: f32,
        lane_x: f32,
    ) -> Option<(f32, f32, f32, f32, usize)> {
        Self::project_on_road_at(self.player_z, proj, obj_z, lane_x)
    }

    #[inline]
    fn player_screen_x(&self) -> f32 {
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

fn draw_car_sprite(
    data: &mut [u8],
    dims: [usize; 2],
    rect: [f32; 4],
    clip_y: f32,
    body_col: [u8; 3],
    (braking, boosting): (bool, bool),
) {
    let [w, h] = dims;
    let [cx, bottom_y, car_w, car_h] = rect;
    let x0 = ((cx - car_w * 0.5).floor() as isize).max(0) as usize;
    let x1 = ((cx + car_w * 0.5).ceil() as isize).min(w as isize).max(0) as usize;
    let y_top = bottom_y - car_h;
    let y0 = (y_top.floor() as isize).max(0) as usize;
    let y1 = (bottom_y.min(clip_y).ceil() as isize).min(h as isize).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let dark_body = lerp_rgb([18, 20, 28], body_col, 0.55);
    let glass = [32, 46, 72];
    let tire = [22, 24, 30];
    let tail = if braking { [255, 65, 45] } else { [225, 38, 38] };

    for py in y0..y1 {
        let v = ((py as f32 + 0.5 - y_top) / car_h.max(1.0)).clamp(0.0, 1.0);
        for px in x0..x1 {
            let u = ((px as f32 + 0.5 - (cx - car_w * 0.5)) / car_w.max(1.0)).clamp(0.0, 1.0);
            let ax = (u - 0.5).abs() * 2.0; // [0, 1] from center
            let col = if v < 0.28 {
                // Roof / canopy tapered top.
                if ax > 0.62 {
                    None
                } else if v > 0.08 && ax < 0.46 {
                    Some(glass)
                } else {
                    Some(body_col)
                }
            } else if v < 0.42 {
                // Rear deck & spoiler bar.
                if ax > 0.92 {
                    None
                } else if v < 0.34 {
                    Some(dark_body)
                } else {
                    Some(body_col)
                }
            } else if v < 0.78 {
                // Main lower chassis with glowing taillights.
                if (0.50..0.68).contains(&v) && ax > 0.52 && ax < 0.86 {
                    Some(tail)
                } else if ax > 0.88 {
                    Some(dark_body)
                } else {
                    Some(body_col)
                }
            } else {
                // Tires + rear diffuser + optional booster flames.
                if ax > 0.54 {
                    Some(tire)
                } else if boosting && ax > 0.14 && ax < 0.42 {
                    Some(if v > 0.88 { [255, 240, 115] } else { [65, 240, 255] })
                } else if v < 0.90 {
                    Some([38, 42, 52])
                } else {
                    None
                }
            };
            if let Some(rgb) = col {
                let off = (py * w + px) * 3;
                data[off] = rgb[0];
                data[off + 1] = rgb[1];
                data[off + 2] = rgb[2];
            }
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
        let w = self.cfg.resolution[0] as usize;
        let h = self.cfg.resolution[1] as usize;
        let wf = w as f32;
        let hf = h as f32;
        let horizon_y = (hf * 0.44).round() as usize;
        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("racer3d image size overflow");
        let mut data = buffers::scratch(len);

        // 1. Sunset sky gradient + sun + parallax mountains & skyline.
        for y in 0..h {
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            if y < horizon_y {
                let t = y as f32 / horizon_y.max(1) as f32;
                let col = lerp_rgb([24, 58, 134], [242, 148, 88], t * t);
                for px in row.as_chunks_mut::<3>().0 {
                    *px = col;
                }
            } else {
                // Fallback distant grass below horizon.
                for px in row.as_chunks_mut::<3>().0 {
                    *px = [36, 118, 54];
                }
            }
        }

        // Sun disc near horizon shifted by sky parallax.
        let sun_x = ((0.68 - self.sky_offset).rem_euclid(1.0)) * wf;
        let sun_y = hf * 0.28;
        let sun_r = (wf.min(hf) * 0.085).max(3.0);
        let sx0 = ((sun_x - sun_r).floor() as isize).max(0) as usize;
        let sx1 = ((sun_x + sun_r).ceil() as isize).min(w as isize).max(0) as usize;
        let sy0 = ((sun_y - sun_r).floor() as isize).max(0) as usize;
        let sy1 = ((sun_y + sun_r).ceil() as isize).min(horizon_y as isize).max(0) as usize;
        for py in sy0..sy1 {
            let dy = py as f32 + 0.5 - sun_y;
            for px in sx0..sx1 {
                let dx = px as f32 + 0.5 - sun_x;
                if dx * dx + dy * dy <= sun_r * sun_r {
                    let off = (py * w + px) * 3;
                    data[off] = 255;
                    data[off + 1] = 224;
                    data[off + 2] = 128;
                }
            }
        }

        // Parallax mountain ridges + distant skyline silhouette.
        for x in 0..w {
            let u = (x as f32 / wf + self.sky_offset).rem_euclid(1.0);
            let (m1, _) = math::sin_cos(u * TAU * 3.0);
            let (m2, _) = math::sin_cos(u * TAU * 7.0 + 1.1);
            let peak_h = (hf * (0.09 + 0.045 * m1.abs() + 0.025 * m2.abs())).round() as usize;
            let top = horizon_y.saturating_sub(peak_h);
            for y in top..horizon_y {
                let off = (y * w + x) * 3;
                data[off] = 68;
                data[off + 1] = 56;
                data[off + 2] = 98;
            }
            // Nearer skyline blocks.
            let u2 = (x as f32 / wf + self.sky_offset * 1.8).rem_euclid(1.0);
            let blk = (u2 * 24.0).floor() as usize;
            let spire = if blk.is_multiple_of(5) {
                (hf * 0.055) as usize
            } else if blk.is_multiple_of(3) {
                (hf * 0.038) as usize
            } else {
                (hf * 0.022) as usize
            };
            let s_top = horizon_y.saturating_sub(spire);
            for y in s_top..horizon_y {
                let off = (y * w + x) * 3;
                data[off] = 42;
                data[off + 1] = 38;
                data[off + 2] = 66;
            }
        }

        // 2. Project 3D road segments and rasterize strips bottom-to-top with hill clipping.
        let proj = self.project_road();
        let mut clip_y = [hf; DRAW_DIST + 1];
        let mut max_y = hf;

        for n in 0..DRAW_DIST {
            let p0 = proj[n];
            let p1 = proj[n + 1];
            clip_y[n] = max_y;
            if p1.sy >= max_y || p0.sy <= p1.sy + 0.01 {
                continue;
            }
            let y_top = (p1.sy.ceil() as isize).max(0) as usize;
            let y_bot = (p0.sy.min(max_y).ceil() as isize).min(h as isize).max(0) as usize;
            if y_top >= y_bot {
                max_y = max_y.min(p1.sy);
                continue;
            }

            let seg_idx = p0.seg_idx;
            let band = (seg_idx / 2) & 1 == 0;
            let is_start = seg_idx <= 1;
            let grass_col = if band { [44, 142, 64] } else { [34, 118, 52] };
            let curb_col = if band { [230, 48, 48] } else { [242, 244, 248] };
            let road_col = if band { [62, 66, 76] } else { [52, 56, 66] };
            let pad_on_seg = self.boost_pads.iter().find(|bp| bp.seg == seg_idx && bp.cooldown == 0);

            let dy_span = (p0.sy - p1.sy).max(0.01);
            for y in y_top..y_bot {
                let t = ((p0.sy - (y as f32 + 0.5)) / dy_span).clamp(0.0, 1.0);
                let cx = p0.sx + (p1.sx - p0.sx) * t;
                let rw = (p0.rw + (p1.rw - p0.rw) * t).max(1.0);
                let curb_w = (rw * 0.14).max(1.0);
                let road_l = cx - rw;
                let road_r = cx + rw;
                let curb_l = road_l - curb_w;
                let curb_r = road_r + curb_w;
                let lane_w = (rw * 0.032).max(0.8);
                let row = &mut data[y * w * 3..(y + 1) * w * 3];

                for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let fx = x as f32 + 0.5;
                    *px = if fx < curb_l || fx > curb_r {
                        grass_col
                    } else if fx < road_l || fx > road_r {
                        curb_col
                    } else if is_start {
                        let chk = (((fx - road_l) / (rw * 0.25)).floor() as i32 + (y as i32 / 2)) & 1 == 0;
                        if chk { [242, 244, 248] } else { [26, 28, 34] }
                    } else {
                        let lane_u = (fx - cx) / rw; // [-1, 1]
                        if let Some(bp) = pad_on_seg
                            && (lane_u - bp.lane_x).abs() < 0.24
                        {
                            if ((y as i32) & 1) == 0 { BOOST_RGB } else { [252, 224, 65] }
                        } else if band
                            && ((lane_u + 0.333).abs() * rw < lane_w || (lane_u - 0.333).abs() * rw < lane_w)
                        {
                            [228, 232, 240]
                        } else {
                            road_col
                        }
                    };
                }
            }
            max_y = max_y.min(p1.sy);
        }
        clip_y[DRAW_DIST] = max_y;

        // 3. Roadside corner pylons (back-to-front) for strong 3D speed cues.
        let dims = [w, h];
        for n in (1..DRAW_DIST).rev() {
            let p = proj[n];
            if !p.seg_idx.is_multiple_of(6) || p.sy >= clip_y[n] {
                continue;
            }
            let py_h = (p.rw * 0.26).clamp(2.0, hf * 0.3);
            let py_w = (p.rw * 0.055).clamp(1.0, wf * 0.06);
            let post_col =
                if self.segments[p.seg_idx].curve.abs() > 0.45 { [250, 195, 45] } else { [225, 230, 238] };
            for side in [-1.28f32, 1.28f32] {
                let px_c = p.sx + side * p.rw;
                let x0 = ((px_c - py_w * 0.5).floor() as isize).max(0) as usize;
                let x1 = ((px_c + py_w * 0.5).ceil() as isize).min(w as isize).max(0) as usize;
                let y0 = ((p.sy - py_h).floor() as isize).max(0) as usize;
                let y1 = (p.sy.min(clip_y[n]).ceil() as isize).min(h as isize).max(0) as usize;
                fill_rect(&mut data, dims, [x0, y0, x1, y1], post_col);
            }
        }

        // 4. Depth-sorted rival cars (back-to-front) with exact segment hill clipping (allowing roof peek).
        let mut visible_rivals: Vec<(f32, usize)> = self
            .rivals
            .iter()
            .enumerate()
            .filter_map(|(i, rv)| {
                let dz = Self::forward_dz(self.player_z, rv.z);
                if dz >= NEAR_Z && dz < (DRAW_DIST - 1) as f32 { Some((dz, i)) } else { None }
            })
            .collect();
        visible_rivals.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (_, idx) in visible_rivals {
            let rv = &self.rivals[idx];
            let Some((sx, sy, rw, _, seg_n)) = self.project_on_road(&proj, rv.z, rv.lane_x) else {
                continue;
            };
            let cy_clip = clip_y[seg_n];
            let car_w = (rw * 0.34).clamp(4.0, wf * 0.45);
            let car_h = (car_w * 0.68).clamp(3.0, hf * 0.35);
            if sy - car_h >= cy_clip {
                continue;
            }
            draw_car_sprite(&mut data, dims, [sx, sy, car_w, car_h], cy_clip, rv.color, (false, false));
        }

        // 5. Player chase-car sprite at foreground bottom-center.
        let car_w = (wf * 0.24).max(10.0);
        let car_h = (hf * 0.17).max(7.0);
        let car_cx = self.player_screen_x();
        let car_bot = hf * 0.94;
        draw_car_sprite(
            &mut data,
            dims,
            [car_cx, car_bot, car_w, car_h],
            hf,
            PLAYER_RGB,
            (self.last_throttle < -0.2, self.boost_timer > 0),
        );

        // 6. Minimal top HUD: integrity pips, speed bar, and lap progress bar.
        let (hud_h, pad) = ((h / 16).max(3), (w / 32).max(2));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [12, 16, 26]);
        let pip_w = (w / 16).max(2);
        for i in 0..self.hp as usize {
            let x0 = pad + i * (pip_w + 2);
            fill_rect(&mut data, dims, [x0, 1, x0 + pip_w, hud_h], PLAYER_RGB);
        }

        let (spd_x0, spd_w) = (w / 4, (w / 3).max(6));
        fill_rect(&mut data, dims, [spd_x0, 1, spd_x0 + spd_w, hud_h], [30, 36, 48]);
        let spd_frac = (self.speed / BOOST_MAX_SPEED).clamp(0.0, 1.0);
        let spd_col = if self.boost_timer > 0 {
            BOOST_RGB
        } else if spd_frac > 0.6 {
            [245, 205, 50]
        } else {
            [70, 225, 115]
        };
        let spd_fill = (spd_w as f32 * spd_frac).round() as usize;
        fill_rect(&mut data, dims, [spd_x0, 1, spd_x0 + spd_fill, hud_h], spd_col);

        let lap_x0 = spd_x0 + spd_w + pad;
        let lap_w = w.saturating_sub(lap_x0 + pad);
        if lap_w >= 4 {
            fill_rect(&mut data, dims, [lap_x0, 1, lap_x0 + lap_w, hud_h], [30, 36, 48]);
            let lap_fill =
                (lap_w as f32 * (self.player_z / ROAD_SEGS as f32).clamp(0.0, 1.0)).round() as usize;
            fill_rect(&mut data, dims, [lap_x0, 1, lap_x0 + lap_fill, hud_h], [230, 236, 245]);
        }

        if self.hit_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [235, 50, 50]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [235, 50, 50]);
        }

        Image { width: w as u32, height: h as u32, data }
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
