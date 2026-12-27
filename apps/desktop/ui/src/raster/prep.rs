//! Preparing items that dirty tiles draw (cached masks and tables) and drawing one item into a tile.

use super::{
    Target,
    blend::{Src, Tint, alpha16, fill_rect, rgba},
    cache::ByteCache,
    gradient::{GradientSpan, Paint, ShadowKey, ShadowMask, ShadowShape, draw_shadow},
    image::{ImageCopy, ImageDraw, ImageKey},
    items::{IRect, bounds_rect, finish, mix, mix_f4, raster_span, shadow_bounds},
    path::{PathMask, PathPaint, draw as draw_path, draw_underline},
    quad::{QuadPrep, QuadShader, is_plain_quad},
    sprite::{AlphaLut, Axis, draw_color, draw_glyph, draw_svg},
    tiles::Pool,
};
use crate::{
    Background, BackgroundTag, GlyphBlend, Hsla, Image, Path, PathData, Primitive, RenderImage, Shadow,
    SpriteKind,
};
use std::sync::{Arc, OnceLock};

pub(crate) enum Prep {
    Quad(Box<QuadPrep>),
    Shadow { mask: Arc<ShadowMask>, origin: (i32, i32), tint: Tint, alpha: u32 },
    Image(Box<ImageDraw>),
    Path { mask: Arc<PathMask>, paint: Box<PathPaint> },
}

const BUDGETS: [usize; 5] = [24 << 20, 16 << 20, 64 << 20, 2 << 20, 2 << 20];
const MAX_IDLE: u64 = 3600;
const MAX_FULL_COPY: u64 = 4 << 20;

pub(crate) struct Caches {
    pub shadows: ByteCache<ShadowKey, Arc<ShadowMask>>,
    pub paths: ByteCache<(u64, IRect), Arc<PathMask>>,
    pub images: ByteCache<ImageKey, Arc<ImageCopy>>,
    pub luts: ByteCache<[u32; 10], Arc<AlphaLut>>,
    pub gradients: ByteCache<u64, Arc<[Src]>>,
}

impl Caches {
    pub fn new() -> Self {
        Self {
            shadows: ByteCache::new(BUDGETS[0], MAX_IDLE),
            paths: ByteCache::new(BUDGETS[1], MAX_IDLE),
            images: ByteCache::new(BUDGETS[2], MAX_IDLE),
            luts: ByteCache::new(BUDGETS[3], MAX_IDLE),
            gradients: ByteCache::new(BUDGETS[4], MAX_IDLE),
        }
    }

    pub fn end_frame(&mut self) {
        self.shadows.end_frame();
        self.paths.end_frame();
        self.images.end_frame();
        self.luts.end_frame();
        self.gradients.end_frame();
    }

    pub fn set_budget(&mut self, total: usize) {
        let sum: u128 = BUDGETS.iter().map(|&b| b as u128).sum();
        let part = |i: usize| (total as u128 * BUDGETS[i] as u128 / sum) as usize;
        self.shadows.set_budget(part(0));
        self.paths.set_budget(part(1));
        self.images.set_budget(part(2));
        self.luts.set_budget(part(3));
        self.gradients.set_budget(part(4));
    }

    pub fn bytes(&self) -> usize {
        self.shadows.bytes()
            + self.paths.bytes()
            + self.images.bytes()
            + self.luts.bytes()
            + self.gradients.bytes()
    }

    fn gradient(&mut self, bg: &Background, p: &Paint) -> GradientSpan {
        let h = bg.colors.iter().fold(mix(0x6ad1, bg.color_space as u64), |h, s| {
            mix_f4(h, s.color.h, s.color.s, s.color.l, s.color.a)
        });
        let lut = self.gradients.get_or_insert_with(&finish(h), || {
            let t: Arc<[Src]> = GradientSpan::table(p).into();
            let bytes = t.len() * std::mem::size_of::<Src>() + 64;
            (t, bytes)
        });
        GradientSpan::new(p, lut)
    }
}

#[derive(Default)]
pub(crate) struct GlyphTables {
    pub tables: Vec<(Arc<AlphaLut>, Tint)>,
    colors: Vec<Hsla>,
    last: Option<(Hsla, u32)>,
}

impl GlyphTables {
    pub fn clear(&mut self) {
        self.tables.clear();
        self.colors.clear();
        self.last = None;
    }

    fn index(&mut self, caches: &mut Caches, color: Hsla, blend: &GlyphBlend) -> u32 {
        if let Some((c, i)) = self.last
            && c == color
        {
            return i;
        }
        let i = self.colors.iter().position(|c| *c == color).map_or_else(
            || {
                let (c, g) = (rgba(color), blend.gamma_ratios);
                let key = [
                    c[0].to_bits(),
                    c[1].to_bits(),
                    c[2].to_bits(),
                    c[3].to_bits(),
                    g[0].to_bits(),
                    g[1].to_bits(),
                    g[2].to_bits(),
                    g[3].to_bits(),
                    blend.grayscale_enhanced_contrast.to_bits(),
                    blend.apply as u32,
                ];
                let lut = caches.luts.get_or_insert_with(&key, || {
                    (Arc::new(AlphaLut::glyph(c, blend)), std::mem::size_of::<AlphaLut>() + 64)
                });
                self.tables.push((lut, Tint::new(c)));
                self.colors.push(color);
                self.tables.len() as u32 - 1
            },
            |i| i as u32,
        );
        self.last = Some((color, i));
        i
    }
}

fn origin_of(b: &crate::Bounds<crate::ScaledPixels>) -> (i32, i32) {
    (raster_span(b.origin.x.0, 0.).0, raster_span(b.origin.y.0, 0.).0)
}

pub(crate) enum Prepared {
    Lazy,
    Glyph(u32),
    Quad,
    Item(Prep),
    Pending(Job),
}

#[derive(Clone, Copy)]
pub(crate) enum Use<'a> {
    Lazy,
    Glyph(&'a (Arc<AlphaLut>, Tint)),
    Prep(&'a Prep),
    Quad(&'a OnceLock<QuadPrep>),
}

pub(crate) enum Job {
    Shadow(ShadowKey, ShadowShape, (i32, i32)),
    Image(ImageKey, Arc<RenderImage>, usize, bool, [f32; 4], (i32, i32)),
    Path((u64, IRect), Arc<PathData>, [f32; 4]),
}

pub(crate) enum Made {
    Shadow(Arc<ShadowMask>),
    Image(Arc<ImageCopy>),
    Path(Arc<PathMask>),
}

impl Job {
    /// Only color resampling uses the row pool. Other images can run as independent jobs.
    pub fn parallel_image_pixels(&self) -> u64 {
        match self {
            Self::Image(key, image, frame, false, dst, _) if key.h >= 16 && *frame < image.frame_count() => {
                let sz = image.size(*frame);
                let source = [sz.width.0.max(0) as usize, sz.height.0.max(0) as usize];
                let size = [key.w.max(0) as usize, key.h as usize];
                if ImageCopy::exact_copy(source, size, *dst, key.crop) {
                    0
                } else {
                    size[0] as u64 * size[1] as u64
                }
            }
            _ => 0,
        }
    }

    pub fn run(&self) -> Made {
        self.run_with_pool(None)
    }

    pub fn run_with_pool(&self, pool: Option<&Pool>) -> Made {
        match self {
            Self::Shadow(_, shape, _) => Made::Shadow(Arc::new(shape.render())),
            Self::Image(key, image, frame, grayscale, dst, _) => Made::Image(Arc::new(
                ImageCopy::new_with_pool(image, *frame, *grayscale, key.w, key.h, *dst, key.crop, pool),
            )),
            Self::Path(key, path, clip) => Made::Path(Arc::new(PathMask::new(path, key.1, *clip))),
        }
    }

    pub fn finish(self, made: Made, prim: &Primitive, caches: &mut Caches) -> Prep {
        match (self, made, prim) {
            (Self::Shadow(key, _, origin), Made::Shadow(mask), Primitive::Shadow(s)) => {
                caches.shadows.insert(key, mask.clone(), mask.bytes());
                shadow_prep(s, mask, origin)
            }
            (Self::Image(key, .., origin), Made::Image(copy), Primitive::Image(m)) => {
                caches.images.insert(key, copy.clone(), copy.bytes());
                Prep::Image(Box::new(ImageDraw::new(copy, origin, m)))
            }
            (Self::Path(key, ..), Made::Path(mask), Primitive::Path(p)) => {
                caches.paths.insert(key, mask.clone(), mask.bytes());
                path_prep(p, mask, caches)
            }
            _ => unreachable!("a job finishes with what it made, for its own primitive"),
        }
    }
}

fn shadow_shape(s: &Shadow, frame: IRect) -> ((i32, i32), ShadowShape) {
    let m = bounds_rect(&shadow_bounds(&s.bounds, s.blur_radius.0)).intersect(&frame);
    let half = [s.bounds.size.width.0 / 2., s.bounds.size.height.0 / 2.];
    let center = [s.bounds.origin.x.0 + half[0], s.bounds.origin.y.0 + half[1]];
    let r = &s.corner_radii;
    (
        (m.x0, m.y0),
        ShadowShape {
            half,
            radii: [r.top_left.0, r.top_right.0, r.bottom_right.0, r.bottom_left.0],
            blur: s.blur_radius.0,
            offset: [m.x0 as f32 - center[0], m.y0 as f32 - center[1]],
            w: m.width(),
            h: m.height(),
        },
    )
}

fn shadow_prep(s: &Shadow, mask: Arc<ShadowMask>, origin: (i32, i32)) -> Prep {
    let c = rgba(s.color);
    Prep::Shadow { mask, origin, tint: Tint::new(c), alpha: alpha16(c[3]) }
}

fn image_key(m: &Image, frame: IRect) -> ((i32, i32), ImageKey, [f32; 4]) {
    let b = &m.bounds;
    let full = bounds_rect(b);
    let area = full.width().max(0) as u64 * full.height().max(0) as u64;
    let c =
        if area <= MAX_FULL_COPY { full } else { full.intersect(&bounds_rect(&m.clip)).intersect(&frame) };
    // Anchor `dst` to `full` so cropping to `clip`/`frame` shifts only integer sample indices (`crop`),
    // preserving exact fixed-point UV phase across clip changes while keeping scroll cache hits for
    // uncropped images (`crop == [0, 0]`).
    let dst = [b.origin.x.0 - full.x0 as f32, b.origin.y.0 - full.y0 as f32, b.size.width.0, b.size.height.0];
    let crop = [c.x0 as i64 - full.x0 as i64, c.y0 as i64 - full.y0 as i64];
    let key = ImageKey {
        id: m.image.id.0,
        frame: m.frame,
        grayscale: m.grayscale,
        w: c.width().max(0),
        h: c.height().max(0),
        crop,
        bits: dst.map(f32::to_bits),
    };
    ((c.x0, c.y0), key, dst)
}

fn path_prep(p: &Path, mask: Arc<PathMask>, caches: &mut Caches) -> Prep {
    let paint = if p.paint.tag == BackgroundTag::LinearGradient {
        let cb = p.bounds.intersect(&p.clip);
        let paint = Paint::new(&p.paint, [cb.origin.x.0, cb.origin.y.0], [cb.size.width.0, cb.size.height.0]);
        PathPaint::Gradient(caches.gradient(&p.paint, &paint))
    } else {
        let c = rgba(p.paint.solid);
        let tint = Tint::new(c);
        PathPaint::Solid(Box::new(super::path::sample_lut(c[3], &tint)), tint)
    };
    Prep::Path { mask, paint: Box::new(paint) }
}

pub(crate) fn prepare(
    prim: &Primitive,
    caches: &mut Caches,
    glyphs: &mut GlyphTables,
    blend: &GlyphBlend,
    frame: IRect,
) -> Prepared {
    match prim {
        Primitive::Quad(q) => match q.background.tag {
            BackgroundTag::LinearGradient => {
                let sh = QuadShader::new(q);
                let grad = caches.gradient(&q.background, &sh.paint);
                Prepared::Item(Prep::Quad(Box::new(QuadPrep::new(sh, Some(grad)))))
            }
            BackgroundTag::Solid if is_plain_quad(q) => Prepared::Lazy,
            _ => Prepared::Quad,
        },
        Primitive::Shadow(s) => {
            let (origin, shape) = shadow_shape(s, frame);
            let key = shape.key();
            caches.shadows.get(&key).map_or_else(
                || Prepared::Pending(Job::Shadow(key, shape, origin)),
                |mask| Prepared::Item(shadow_prep(s, mask, origin)),
            )
        }
        Primitive::MonoSprite(s) => Prepared::Glyph(glyphs.index(caches, s.color, blend)),
        Primitive::ColorSprite(_) | Primitive::Underline(_) => Prepared::Lazy,
        Primitive::Image(m) => {
            let (origin, key, dst) = image_key(m, frame);
            caches.images.get(&key).map_or_else(
                || Prepared::Pending(Job::Image(key, m.image.clone(), m.frame, m.grayscale, dst, origin)),
                |copy| Prepared::Item(Prep::Image(Box::new(ImageDraw::new(copy, origin, m)))),
            )
        }
        Primitive::Path(p) => {
            let c = &p.clip;
            let clip =
                [c.origin.x.0, c.origin.y.0, c.origin.x.0 + c.size.width.0, c.origin.y.0 + c.size.height.0];
            let key = (
                finish(mix_f4(p.path.geometry_hash(), clip[0], clip[1], clip[2], clip[3])),
                bounds_rect(&p.bounds).intersect(&frame),
            );
            caches.paths.get(&key).map_or_else(
                || Prepared::Pending(Job::Path(key, p.path.clone(), clip)),
                |mask| Prepared::Item(path_prep(p, mask, caches)),
            )
        }
    }
}

pub(crate) fn draw(t: &mut Target, prim: &Primitive, used: Use, r: IRect) {
    match (used, prim) {
        (Use::Prep(Prep::Quad(q)), _) => q.draw(t, r),
        (Use::Prep(Prep::Shadow { mask, origin, tint, alpha }), _) => {
            draw_shadow(t, mask, *origin, tint, *alpha, r);
        }
        (Use::Prep(Prep::Image(d)), _) => d.draw(t, r),
        (Use::Prep(Prep::Path { mask, paint }), _) => {
            let r = r.intersect(&mask.rect);
            if !r.is_empty() {
                draw_path(t, mask, paint, r);
            }
        }
        (Use::Quad(cell), Primitive::Quad(q)) => {
            cell.get_or_init(|| QuadPrep::new(QuadShader::new(q), None)).draw(t, r);
        }
        (Use::Lazy, Primitive::Quad(q)) if is_plain_quad(q) && q.background.tag == BackgroundTag::Solid => {
            fill_rect(t, &Src::new(rgba(q.background.solid)), r);
        }
        (Use::Lazy, Primitive::Quad(q)) => QuadPrep::new(QuadShader::new(q), None).draw(t, r),
        (Use::Glyph((lut, tint)), Primitive::MonoSprite(s)) => match s.kind {
            SpriteKind::Glyph => draw_glyph(t, &s.mask, origin_of(&s.bounds), lut, tint, r),
            SpriteKind::Svg => {
                let b = &s.bounds;
                let ax = Axis::new(b.origin.x.0, b.size.width.0, s.mask.size.width.0);
                let ay = Axis::new(b.origin.y.0, b.size.height.0, s.mask.size.height.0);
                draw_svg(t, &s.mask, &ax, &ay, lut, tint, r);
            }
        },
        (Use::Lazy, Primitive::ColorSprite(s)) => {
            draw_color(t, &s.mask, origin_of(&s.bounds), alpha16(s.opacity), r)
        }
        (Use::Lazy, Primitive::Underline(u)) => draw_underline(t, u, rgba(u.color), r),
        _ => {}
    }
}
