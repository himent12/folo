//! Real-world integration tests for FOLO-Omni.

#[path = "../common/mod.rs"]
pub mod common;

mod causal_autonomous;
mod detect_tta;
mod diverse_futures;
mod generalization_invariance;
mod multi_future;
mod nonsquare_aspect;
mod omni_tracker;
mod resolution_scaling;
mod risk_averse_planner;
mod sample_efficiency;
mod scene_cut_guard;
mod teacher_distill;
mod temporal_memory;
mod tiled_detect;
mod uncertainty;
mod venue_adapt;
