//! Photometric ([`LightingShift`]) and geometric ([`CameraShift`]) transforms, procedural venue
//! definitions ([`OmniVenueSpec`]), and configuration presets ([`OmniGeneralizationConfig`]) for
//! the zero-shot unseen-venue generalization benchmark.

use std::collections::HashSet;

use folo_data::Image;
use folo_data::world::env::procedural::MAX_PROCEDURAL_STEPS;
use folo_data::world::{
    ActionSpace, ContinuousControlMode, FrameBox, ProceduralBackdrop, ProceduralContactEffect,
    ProceduralContactRule, ProceduralEntitySpec, ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec,
    ProceduralRole, ProceduralRules, ProceduralShape, ProceduralSpawnRegion, ProceduralTheme, ProceduralWall,
};
use serde::{Deserialize, Serialize};

use crate::omni::{OmniBenchError, Result};
use crate::pixels::{bilinear_taps, resample_u8_to_u8, srgb};
use crate::world::config::validate_resolution;

/// Deterministic, zero-`libm` photometric exposure gain and colour-temperature shift.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LightingShift {
    /// Linear-light exposure multiplier in `(0.0, 8.0]` (`1.0` = unchanged).
    pub exposure_gain: f32,
    /// Colour temperature shift in `[-1.0, 1.0]` (`< 0.0` cool blue, `0.0` neutral, `> 0.0` warm amber).
    pub color_temp: f32,
}

impl Default for LightingShift {
    fn default() -> Self {
        Self::identity()
    }
}

impl LightingShift {
    /// Identity photometric transform (exact bit-for-bit passthrough).
    pub const fn identity() -> Self {
        Self { exposure_gain: 1.0, color_temp: 0.0 }
    }

    /// Construct a lighting shift from exposure gain and colour temperature.
    pub const fn new(exposure_gain: f32, color_temp: f32) -> Self {
        Self { exposure_gain, color_temp }
    }

    /// Returns `true` when this transform is the exact identity.
    pub fn is_identity(self) -> bool {
        self.exposure_gain == 1.0 && self.color_temp == 0.0
    }

    /// Validates parameter ranges.
    pub fn validate(self) -> Result<()> {
        if !self.exposure_gain.is_finite() || self.exposure_gain <= 0.0 || self.exposure_gain > 8.0 {
            return Err(OmniBenchError::Config(format!(
                "LightingShift::exposure_gain must be finite in (0.0, 8.0], got {}",
                self.exposure_gain
            )));
        }
        if !self.color_temp.is_finite() || !(-1.0..=1.0).contains(&self.color_temp) {
            return Err(OmniBenchError::Config(format!(
                "LightingShift::color_temp must be finite in [-1.0, 1.0], got {}",
                self.color_temp
            )));
        }
        Ok(())
    }
}

/// Deterministic, zero-`libm` camera framing and aspect-ratio shift applied to frames and boxes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CameraShift {
    /// Identity framing (no crop or aspect change).
    #[default]
    None,
    /// Center zoom-crop by `zoom` in `(1.0, 2.5]` resampled back to the venue resolution.
    ZoomCrop {
        /// Zoom factor (`> 1.0`, `<= 2.5`; e.g. `1.18` crops the central `1 / 1.18` viewport).
        zoom: f32,
    },
    /// Crops to a central 16:9 viewport and resamples back to the venue resolution.
    Aspect16x9,
}

impl CameraShift {
    /// Validates parameter ranges.
    pub fn validate(self) -> Result<()> {
        if let Self::ZoomCrop { zoom } = self
            && (!zoom.is_finite() || zoom <= 1.0 || zoom > 2.5)
        {
            return Err(OmniBenchError::Config(format!(
                "CameraShift::ZoomCrop zoom must be finite in (1.0, 2.5], got {zoom}"
            )));
        }
        Ok(())
    }
}

fn check_frame_buf(frame: &Image) -> Result<(usize, usize, usize)> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let expected = w.checked_mul(h).and_then(|n| n.checked_mul(3)).ok_or_else(|| {
        OmniBenchError::Env(format!("frame size {}x{} overflows RGB buffer", frame.width, frame.height))
    })?;
    if frame.data.len() != expected {
        return Err(OmniBenchError::Env(format!(
            "frame buffer length {} does not match {}x{}x3 ({expected})",
            frame.data.len(),
            w,
            h
        )));
    }
    Ok((w, h, expected))
}

/// Applies deterministic zero-`libm` linear-light exposure gain and colour-temperature shift to `frame`.
pub fn apply_lighting_shift(frame: &Image, shift: LightingShift) -> Result<Image> {
    shift.validate()?;
    let (w, h, expected) = check_frame_buf(frame)?;
    if shift.is_identity() || w == 0 || h == 0 {
        return Ok(frame.clone());
    }
    let tbl = srgb();
    let r_gain = shift.exposure_gain * (1.0 + 0.35 * shift.color_temp);
    let g_gain = shift.exposure_gain * (1.0 + 0.06 * shift.color_temp);
    let b_gain = shift.exposure_gain * (1.0 - 0.35 * shift.color_temp);

    let mut data = Vec::with_capacity(expected);
    for px in frame.data.as_chunks::<3>().0 {
        data.push(tbl.enc(tbl.lin(px[0]) * r_gain));
        data.push(tbl.enc(tbl.lin(px[1]) * g_gain));
        data.push(tbl.enc(tbl.lin(px[2]) * b_gain));
    }
    Ok(Image { width: frame.width, height: frame.height, data })
}

/// Applies deterministic zero-`libm` [`CameraShift`] consistently to both `frame` and normalized `boxes`.
///
/// Boxes that fall completely outside the cropped viewport are dropped; partially visible boxes
/// are clipped and remapped to `[0, 1]` coordinates in the resampled output frame.
/// Applies a deterministic camera crop/aspect shift and remaps normalized `[0, 1]` bounding boxes
/// into the cropped viewport, clipping partially visible boxes and dropping slivers whose remapped
/// normalized width or height is `<= 1e-4`.
pub fn apply_camera_shift(
    frame: &Image,
    boxes: &[FrameBox],
    shift: CameraShift,
) -> Result<(Image, Vec<FrameBox>)> {
    shift.validate()?;
    let (w, h, _) = check_frame_buf(frame)?;
    if w == 0 || h == 0 {
        return Ok((frame.clone(), boxes.to_vec()));
    }
    let (x0, y0, cw, ch) = match shift {
        CameraShift::None => return Ok((frame.clone(), boxes.to_vec())),
        CameraShift::ZoomCrop { zoom } => {
            let cw = ((w as f64 / zoom as f64).round() as usize).clamp(8.min(w), w);
            let ch = ((h as f64 / zoom as f64).round() as usize).clamp(8.min(h), h);
            ((w - cw) / 2, (h - ch) / 2, cw, ch)
        }
        CameraShift::Aspect16x9 => {
            if (w as u64) * 9 <= (h as u64) * 16 {
                let ch = ((w as f64 * 9.0 / 16.0).round() as usize).clamp(8.min(h), h);
                (0, (h - ch) / 2, w, ch)
            } else {
                let cw = ((h as f64 * 16.0 / 9.0).round() as usize).clamp(8.min(w), w);
                ((w - cw) / 2, 0, cw, h)
            }
        }
    };
    if x0 == 0 && y0 == 0 && cw == w && ch == h {
        return Ok((frame.clone(), boxes.to_vec()));
    }

    let mut cropped = Vec::with_capacity(cw * ch * 3);
    for y in y0..y0 + ch {
        let row_start = (y * w + x0) * 3;
        cropped.extend_from_slice(&frame.data[row_start..row_start + cw * 3]);
    }
    let xt = bilinear_taps(cw, w);
    let yt = bilinear_taps(ch, h);
    let data = resample_u8_to_u8(&cropped, cw, ch, w, h, &xt, &yt);

    let (fx0, fy0) = (x0 as f64 / w as f64, y0 as f64 / h as f64);
    let (fw, fh) = (cw as f64 / w as f64, ch as f64 / h as f64);
    let mut mapped_boxes = Vec::with_capacity(boxes.len());
    for b in boxes {
        if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite())
            || b.w <= 0.0
            || b.h <= 0.0
        {
            continue;
        }
        let bx1 = (b.cx - b.w * 0.5) as f64;
        let by1 = (b.cy - b.h * 0.5) as f64;
        let bx2 = (b.cx + b.w * 0.5) as f64;
        let by2 = (b.cy + b.h * 0.5) as f64;
        let nx1 = ((bx1 - fx0) / fw).clamp(0.0, 1.0);
        let ny1 = ((by1 - fy0) / fh).clamp(0.0, 1.0);
        let nx2 = ((bx2 - fx0) / fw).clamp(0.0, 1.0);
        let ny2 = ((by2 - fy0) / fh).clamp(0.0, 1.0);
        let nw = nx2 - nx1;
        let nh = ny2 - ny1;
        if nw > 1e-4 && nh > 1e-4 {
            mapped_boxes.push(FrameBox {
                class_id: b.class_id,
                cx: ((nx1 + nx2) * 0.5) as f32,
                cy: ((ny1 + ny2) * 0.5) as f32,
                w: nw as f32,
                h: nh as f32,
            });
        }
    }
    Ok((Image { width: frame.width, height: frame.height, data }, mapped_boxes))
}

pub(super) fn transform_venue_observation(
    frame: &Image,
    boxes: &[FrameBox],
    lighting: LightingShift,
    camera: CameraShift,
) -> Result<(Image, Vec<FrameBox>)> {
    let lit = apply_lighting_shift(frame, lighting)?;
    apply_camera_shift(&lit, boxes, camera)
}

/// Complete specification of one procedural venue (in-domain room or strictly unseen test room).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniVenueSpec {
    /// Human-readable venue identifier (unique within an [`OmniGeneralizationConfig`]).
    pub venue_name: String,
    /// Underlying deterministic procedural room specification.
    pub env_spec: ProceduralEnvSpec,
    /// Photometric exposure & colour-temperature shift applied to rendered frames.
    #[serde(default)]
    pub lighting: LightingShift,
    /// Camera framing / aspect shift applied consistently to frames and ground-truth boxes.
    #[serde(default)]
    pub camera: CameraShift,
}

impl OmniVenueSpec {
    /// Validates venue name, procedural spec, lighting shift, and camera shift.
    pub fn validate(&self) -> Result<()> {
        if self.venue_name.trim().is_empty() {
            return Err(OmniBenchError::Config("OmniVenueSpec::venue_name must be non-empty".into()));
        }
        validate_resolution(self.env_spec.resolution).map_err(OmniBenchError::Config)?;
        self.env_spec.validate().map_err(|e| OmniBenchError::Config(e.to_string()))?;
        self.lighting.validate()?;
        self.camera.validate()?;
        Ok(())
    }
}

/// Configuration for [`super::evaluate_omni_generalization`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniGeneralizationConfig {
    /// Base in-domain training room used as the reference anchor for generalization gaps.
    pub in_domain: OmniVenueSpec,
    /// One or more strictly unseen zero-shot test rooms (novel backdrop, walls, palette, lighting/camera).
    pub unseen_venues: Vec<OmniVenueSpec>,
    /// Number of ground-truth episodes evaluated per venue (`>= 1`; default `2`).
    pub episodes_per_venue: usize,
    /// Number of clean warm-up context frames before rollout begins (`>= 1`; default `4`).
    pub context_len: usize,
    /// Autoregressive rollout horizon in steps (`>= 1`; default `4`).
    pub horizon: usize,
    /// Master deterministic RNG seed (default `0`).
    pub seed: u64,
}

impl Default for OmniGeneralizationConfig {
    fn default() -> Self {
        Self::default_rooms()
    }
}

fn base_room_action_space() -> ActionSpace {
    ActionSpace::Discrete {
        names: vec!["stay".into(), "up".into(), "down".into(), "left".into(), "right".into()],
    }
}

fn base_room_rules() -> ProceduralRules {
    ProceduralRules {
        step_reward: 0.0,
        approach_class: Some("target".into()),
        approach_weight: 0.5,
        avoid_class: Some("hazard".into()),
        avoid_min_dist: 0.18,
        avoid_penalty: 0.25,
        align_class: None,
        align_axis: None,
        align_weight: 0.0,
        contacts: vec![
            ProceduralContactRule {
                with_class: "target".into(),
                reward: 1.0,
                effect: ProceduralContactEffect::CollectRespawn,
            },
            ProceduralContactRule {
                with_class: "hazard".into(),
                reward: -1.0,
                effect: ProceduralContactEffect::Damage,
            },
        ],
        goal_score: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_room_spec(
    name: &str,
    description: &str,
    theme: ProceduralTheme,
    walls: Vec<ProceduralWall>,
    player_color: [u8; 3],
    target_color: [u8; 3],
    hazard_color: [u8; 3],
    spawn_region: ProceduralSpawnRegion,
) -> ProceduralEnvSpec {
    ProceduralEnvSpec {
        name: name.into(),
        description: description.into(),
        resolution: [64, 64],
        fps: 15.0,
        max_steps: 128,
        action_space: base_room_action_space(),
        action_bindings: Vec::new(),
        continuous_mode: ContinuousControlMode::VelocityXy,
        theme,
        domain_rand: None,
        player: ProceduralPlayerSpec {
            class_name: "player".into(),
            shape: ProceduralShape::Circle,
            color: player_color,
            radius: 0.055,
            speed: 0.045,
            start_pos: [0.5, 0.5],
            hp: 5,
        },
        walls,
        entities: vec![
            ProceduralEntitySpec {
                class_name: "target".into(),
                role: ProceduralRole::Target,
                shape: ProceduralShape::Diamond,
                color: target_color,
                radius: 0.05,
                count: 2,
                respawn: true,
                motion: ProceduralMotion::Static,
                speed: 0.0,
                spawn_region,
            },
            ProceduralEntitySpec {
                class_name: "hazard".into(),
                role: ProceduralRole::Hazard,
                shape: ProceduralShape::Triangle,
                color: hazard_color,
                radius: 0.05,
                count: 2,
                respawn: true,
                motion: ProceduralMotion::Patrol,
                speed: 0.028,
                spawn_region,
            },
        ],
        rules: base_room_rules(),
    }
}

impl OmniGeneralizationConfig {
    /// Default zero-shot unseen-venue generalization suite:
    /// - 1 base training room (`train_grid_room`: cool slate grid, horizontal bars, neutral lighting)
    /// - 3 strictly unseen test rooms sharing the exact semantic class set (`player`, `target`, `hazard`)
    ///   and action space, varying backdrop style, wall topology, warm/cool RGB palette, lighting,
    ///   and camera framing (`unseen_warm_corridor`, `unseen_cool_arena_zoom`, `unseen_space_lab_16x9`).
    pub fn default_rooms() -> Self {
        let in_domain = OmniVenueSpec {
            venue_name: "train_grid_room".into(),
            env_spec: make_room_spec(
                "train_grid_room",
                "Base training room with Cartesian grid and two horizontal dividers",
                ProceduralTheme {
                    background: [20, 24, 34],
                    accent: [54, 72, 102],
                    wall_color: [90, 104, 126],
                    style: ProceduralBackdrop::Grid,
                },
                vec![
                    ProceduralWall { x: 0.14, y: 0.24, w: 0.28, h: 0.06, solid: true, deadly: false },
                    ProceduralWall { x: 0.58, y: 0.70, w: 0.28, h: 0.06, solid: true, deadly: false },
                ],
                [35, 220, 245],
                [250, 210, 40],
                [235, 65, 85],
                ProceduralSpawnRegion::Anywhere,
            ),
            lighting: LightingShift::identity(),
            camera: CameraShift::None,
        };

        let unseen_warm_corridor = OmniVenueSpec {
            venue_name: "unseen_warm_corridor".into(),
            env_spec: make_room_spec(
                "unseen_warm_corridor",
                "Unseen warm sandstone corridor with vertical baffle walls",
                ProceduralTheme {
                    background: [56, 36, 26],
                    accent: [124, 84, 58],
                    wall_color: [158, 114, 82],
                    style: ProceduralBackdrop::Corridor,
                },
                vec![
                    ProceduralWall { x: 0.28, y: 0.12, w: 0.06, h: 0.34, solid: true, deadly: false },
                    ProceduralWall { x: 0.66, y: 0.54, w: 0.06, h: 0.34, solid: true, deadly: false },
                ],
                [65, 235, 195],
                [255, 185, 55],
                [225, 85, 55],
                ProceduralSpawnRegion::Anywhere,
            ),
            lighting: LightingShift::new(1.22, 0.55),
            camera: CameraShift::None,
        };

        let unseen_cool_arena_zoom = OmniVenueSpec {
            venue_name: "unseen_cool_arena_zoom".into(),
            env_spec: make_room_spec(
                "unseen_cool_arena_zoom",
                "Unseen nocturnal teal arena with four corner pillars and zoomed camera",
                ProceduralTheme {
                    background: [12, 34, 42],
                    accent: [34, 96, 110],
                    wall_color: [68, 126, 138],
                    style: ProceduralBackdrop::Arena,
                },
                vec![
                    ProceduralWall { x: 0.14, y: 0.14, w: 0.10, h: 0.10, solid: true, deadly: false },
                    ProceduralWall { x: 0.76, y: 0.14, w: 0.10, h: 0.10, solid: true, deadly: false },
                    ProceduralWall { x: 0.14, y: 0.76, w: 0.10, h: 0.10, solid: true, deadly: false },
                    ProceduralWall { x: 0.76, y: 0.76, w: 0.10, h: 0.10, solid: true, deadly: false },
                ],
                [90, 215, 255],
                [215, 240, 85],
                [245, 75, 145],
                ProceduralSpawnRegion::Center,
            ),
            lighting: LightingShift::new(0.74, -0.58),
            camera: CameraShift::ZoomCrop { zoom: 1.18 },
        };

        let unseen_space_lab_16x9 = OmniVenueSpec {
            venue_name: "unseen_space_lab_16x9".into(),
            env_spec: make_room_spec(
                "unseen_space_lab_16x9",
                "Unseen violet space lab with offset alcoves and 16:9 camera framing",
                ProceduralTheme {
                    background: [26, 18, 44],
                    accent: [88, 66, 138],
                    wall_color: [118, 96, 162],
                    style: ProceduralBackdrop::Space,
                },
                vec![
                    ProceduralWall { x: 0.20, y: 0.34, w: 0.08, h: 0.32, solid: true, deadly: false },
                    ProceduralWall { x: 0.72, y: 0.34, w: 0.08, h: 0.32, solid: true, deadly: false },
                ],
                [75, 245, 220],
                [255, 225, 90],
                [245, 90, 110],
                ProceduralSpawnRegion::Center,
            ),
            lighting: LightingShift::new(0.86, 0.35),
            camera: CameraShift::Aspect16x9,
        };

        Self {
            in_domain,
            unseen_venues: vec![unseen_warm_corridor, unseen_cool_arena_zoom, unseen_space_lab_16x9],
            episodes_per_venue: 2,
            context_len: 4,
            horizon: 4,
            seed: 0,
        }
    }

    /// Validates all venues, shared semantic class/action compatibility, and episode budgets.
    pub fn validate(&self) -> Result<()> {
        self.in_domain.validate()?;
        if self.unseen_venues.is_empty() {
            return Err(OmniBenchError::Config(
                "OmniGeneralizationConfig requires at least one unseen venue".into(),
            ));
        }
        if self.episodes_per_venue == 0 || self.context_len == 0 || self.horizon == 0 {
            return Err(OmniBenchError::Config(
                "episodes_per_venue, context_len, and horizon must each be at least 1".into(),
            ));
        }
        let needed_steps = self
            .context_len
            .saturating_sub(1)
            .checked_add(self.horizon)
            .and_then(|s| u32::try_from(s).ok())
            .ok_or_else(|| OmniBenchError::Config("context_len + horizon overflows u32".into()))?;
        if needed_steps > MAX_PROCEDURAL_STEPS {
            return Err(OmniBenchError::Config(format!(
                "context_len - 1 + horizon ({needed_steps}) exceeds MAX_PROCEDURAL_STEPS ({MAX_PROCEDURAL_STEPS})"
            )));
        }
        let base_classes = self.in_domain.env_spec.class_names();
        let mut names = HashSet::with_capacity(1 + self.unseen_venues.len());
        names.insert(self.in_domain.venue_name.clone());
        for venue in &self.unseen_venues {
            venue.validate()?;
            if !names.insert(venue.venue_name.clone()) {
                return Err(OmniBenchError::Config(format!(
                    "duplicate venue_name {:?} in OmniGeneralizationConfig",
                    venue.venue_name
                )));
            }
            if venue.env_spec.class_names() != base_classes {
                return Err(OmniBenchError::Config(format!(
                    "unseen venue {:?} classes {:?} do not match in_domain classes {base_classes:?}",
                    venue.venue_name,
                    venue.env_spec.class_names()
                )));
            }
            if venue.env_spec.action_space != self.in_domain.env_spec.action_space {
                return Err(OmniBenchError::Config(format!(
                    "unseen venue {:?} action_space does not match in_domain action_space",
                    venue.venue_name
                )));
            }
        }
        Ok(())
    }

    /// Returns an iterator over `in_domain` followed by all `unseen_venues`.
    pub fn all_venues(&self) -> impl Iterator<Item = &OmniVenueSpec> {
        std::iter::once(&self.in_domain).chain(self.unseen_venues.iter())
    }
}
