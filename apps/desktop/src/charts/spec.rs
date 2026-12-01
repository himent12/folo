//! Line chart specification: series, vertical markers, and layout/formatting options.

use std::rc::Rc;
use std::sync::Arc;

use folo_ui::{Hsla, SharedString};

use super::HoverFn;
use super::axis::format_tick;
use super::marks::End;

#[derive(Clone)]
pub struct Series {
    pub name: SharedString,
    pub color: Hsla,
    pub points: Arc<Vec<(f32, f32)>>,
    pub smooth: f32,
    pub area: bool,
    pub width: f32,
    pub dashed: bool,
    pub dotted: bool,
    pub end: End,
    pub end_label: Option<Hsla>,
}

impl Series {
    pub fn new(name: impl Into<SharedString>, color: Hsla, points: Arc<Vec<(f32, f32)>>) -> Self {
        Self {
            name: name.into(),
            color,
            points,
            smooth: 0.0,
            area: false,
            width: 1.5,
            dashed: false,
            dotted: false,
            end: End::None,
            end_label: None,
        }
    }

    pub fn dashed(mut self) -> Self {
        self.dashed = true;
        self
    }

    pub fn dotted(mut self) -> Self {
        self.dotted = true;
        self
    }

    pub fn smooth(mut self, w: f32) -> Self {
        self.smooth = w;
        self
    }

    pub fn area(mut self) -> Self {
        self.area = true;
        self
    }

    pub fn live(mut self, live: bool) -> Self {
        if live {
            self.end = End::Live;
        }
        self
    }

    pub fn end(mut self, end: End) -> Self {
        self.end = end;
        self
    }

    pub fn end_label(mut self, ink: Hsla) -> Self {
        self.end_label = Some(ink);
        self
    }

    pub fn width(mut self, w: f32) -> Self {
        self.width = w;
        self
    }
}

#[derive(Clone)]
pub struct Marker {
    pub x: f32,
    pub label: SharedString,
    pub color: Hsla,
    pub lane: Option<usize>,
}

pub struct LineChart {
    pub id: SharedString,
    pub series: Vec<Series>,
    pub x_range: Option<(f32, f32)>,
    pub y_range: Option<(f32, f32)>,
    pub y_fmt: Option<fn(f32) -> String>,
    pub x_fmt: fn(f32) -> String,
    pub cursor_fmt: Option<Rc<dyn Fn(f32) -> String>>,
    pub value_fmt: Option<fn(f32) -> String>,
    pub x_name: &'static str,
    pub markers: Vec<Marker>,
    pub hover: Option<f32>,
    pub on_hover: Option<HoverFn>,
    pub height: f32,
    pub y_ticks: usize,
    pub y_tick_values: Option<Vec<f32>>,
    pub log_y: bool,
    pub axis_titles: Option<(&'static str, &'static str)>,
    pub min_lanes: usize,
    pub x_int: bool,
    pub readout: bool,
    pub x_ticks: Option<usize>,
    pub ease_key: u64,
    pub pow_caption: bool,
    pub future: Option<(f32, SharedString)>,
    pub dots: Vec<(f32, f32, Hsla)>,
    pub best: Option<(f32, f32)>,
    pub unit_max: Option<f32>,
    pub end_labels: bool,
}

impl LineChart {
    pub fn new(id: impl Into<SharedString>, series: Vec<Series>) -> Self {
        Self {
            id: id.into(),
            series,
            x_range: None,
            y_range: None,
            y_tick_values: None,
            y_fmt: None,
            x_fmt: format_tick,
            cursor_fmt: None,
            value_fmt: None,
            x_name: "",
            markers: Vec::new(),
            hover: None,
            on_hover: None,
            height: 180.,
            y_ticks: 4,
            log_y: false,
            axis_titles: None,
            min_lanes: 0,
            x_int: false,
            readout: true,
            x_ticks: None,
            future: None,
            ease_key: 0,
            pow_caption: true,
            dots: Vec::new(),
            best: None,
            unit_max: None,
            end_labels: false,
        }
    }
}
