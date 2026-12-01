//! folo-ui: FOLO Desktop's own UI framework (`ui/DESIGN.md`). GPUI's API for the subset the app uses,
//! rendered on the CPU in tiles, with Win32, winit and headless platforms.
//!
//! Everything public is re-exported flat from the crate root (and `prelude`), as GPUI does (`ui/README.md`).

mod action;
mod app;
mod assets;
mod color;
mod easing;
mod element;
mod elements;
mod executor;
mod geometry;
mod headless_app;
mod image;
mod input_events;
mod interactive;
mod keymap;
mod keystroke;
mod opacity;
mod path_builder;
mod path_cache;
mod platform;
pub mod prelude;
pub mod raster;
mod scene;
mod shared_string;
mod style;
mod styled;
mod svg;
pub mod text;
mod view;
mod window;

pub use action::*;
pub use app::*;
pub use assets::*;
pub use color::*;
pub use easing::*;
pub use element::*;
pub use elements::*;
pub use executor::*;
pub use geometry::*;
pub use headless_app::*;
pub use image::*;
pub use input_events::*;
pub use interactive::*;
pub use keymap::*;
pub use keystroke::*;
pub use opacity::OpacityGroup;
pub use path_builder::*;
pub use platform::*;
pub use scene::*;
pub use shared_string::*;
pub use style::*;
pub use styled::*;
pub use svg::*;
pub use text::*;
pub use view::*;
pub use window::*;
