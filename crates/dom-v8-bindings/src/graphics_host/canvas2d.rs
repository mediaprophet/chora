//! Canvas2D (`CanvasRenderingContext2D`, `Path2D`, `ImageData`, `TextMetrics`,
//! `CanvasGradient`, `CanvasPattern`) backed by `render_vello_etalon::VelloDrawTarget` (`ATP-9C-2`).

use std::f64::consts::PI;

use browser_abi::gpu::VelloRenderState;
use browser_abi::layout::LayoutRect;
use browser_abi::style::RgbaColor;
use render_vello_etalon::{
    VelloDrawTarget, aligned_bytes_per_row, encode_rgba8_png, to_kurbo_rect, to_peniko_color,
};

use crate::bridge::{
    TemplateRegistry, allocate_and_wrap, create_uint8_array_from_slice,
    read_array_buffer_view_bytes,
};
use crate::graphics_host::runtime::{
    GraphicsHostRegistryHandle, encode_base64, get_graphics_template, get_obj_prop,
    get_obj_prop_string, illegal_constructor_callback, register_weak_slot, set_accessor_ro,
    set_accessor_rw, set_method, throw_dom_exception, throw_type_error, v8_str,
};
use crate::graphics_host_webidl::{
    CanvasGradientState, CanvasPatternState, CanvasRenderingContext2DState, IMAGE_DATA_GC_TAG,
    ImageDataState, ImageDataWrapper, PATH2_D_GC_TAG, Path2DState, Path2DWrapper, TextMetricsState,
    install_canvas_gradient_template, install_canvas_pattern_template,
    install_canvas_rendering_context2_d_template, install_image_data_template,
    install_path2_d_template, install_text_metrics_template, with_canvas_gradient_state,
    with_canvas_pattern_state, with_canvas_rendering_context2_d_state, with_image_data_state,
    with_path2_d_state, wrap_new_canvas_gradient_with_template,
    wrap_new_canvas_pattern_with_template, wrap_new_canvas_rendering_context2_d_with_template,
    wrap_new_image_data_with_template, wrap_new_text_metrics_with_template,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine2D {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    pub fn is_identity(&self) -> bool {
        (self.a - 1.0).abs() < 1e-9
            && self.b.abs() < 1e-9
            && self.c.abs() < 1e-9
            && (self.d - 1.0).abs() < 1e-9
            && self.e.abs() < 1e-9
            && self.f.abs() < 1e-9
    }

    pub fn transform_point(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PathSegment {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    Close,
}

#[derive(Clone, Debug, Default)]
pub struct Path2DData {
    pub segments: Vec<PathSegment>,
    pub start_x: f64,
    pub start_y: f64,
    pub cur_x: f64,
    pub cur_y: f64,
    pub has_point: bool,
}

impl Path2DData {
    pub fn move_to(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        self.segments.push(PathSegment::MoveTo(x, y));
        self.start_x = x;
        self.start_y = y;
        self.cur_x = x;
        self.cur_y = y;
        self.has_point = true;
    }

    pub fn line_to(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        if !self.has_point {
            self.move_to(x, y);
            return;
        }
        self.segments.push(PathSegment::LineTo(x, y));
        self.cur_x = x;
        self.cur_y = y;
    }

    pub fn close_path(&mut self) {
        if self.has_point {
            self.segments.push(PathSegment::Close);
            self.cur_x = self.start_x;
            self.cur_y = self.start_y;
        }
    }

    pub fn quadratic_curve_to(&mut self, cpx: f64, cpy: f64, x: f64, y: f64) {
        if ![cpx, cpy, x, y].iter().all(|v| v.is_finite()) {
            return;
        }
        if !self.has_point {
            self.move_to(cpx, cpy);
        }
        let (x0, y0) = (self.cur_x, self.cur_y);
        let steps = 24;
        for i in 1..=steps {
            let t = f64::from(i) / f64::from(steps);
            let mt = 1.0 - t;
            let px = mt * mt * x0 + 2.0 * mt * t * cpx + t * t * x;
            let py = mt * mt * y0 + 2.0 * mt * t * cpy + t * t * y;
            self.line_to(px, py);
        }
    }

    pub fn bezier_curve_to(&mut self, cp1x: f64, cp1y: f64, cp2x: f64, cp2y: f64, x: f64, y: f64) {
        if ![cp1x, cp1y, cp2x, cp2y, x, y].iter().all(|v| v.is_finite()) {
            return;
        }
        if !self.has_point {
            self.move_to(cp1x, cp1y);
        }
        let (x0, y0) = (self.cur_x, self.cur_y);
        let steps = 32;
        for i in 1..=steps {
            let t = f64::from(i) / f64::from(steps);
            let mt = 1.0 - t;
            let px = mt * mt * mt * x0
                + 3.0 * mt * mt * t * cp1x
                + 3.0 * mt * t * t * cp2x
                + t * t * t * x;
            let py = mt * mt * mt * y0
                + 3.0 * mt * mt * t * cp1y
                + 3.0 * mt * t * t * cp2y
                + t * t * t * y;
            self.line_to(px, py);
        }
    }

    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) {
            return;
        }
        self.move_to(x, y);
        self.line_to(x + w, y);
        self.line_to(x + w, y + h);
        self.line_to(x, y + h);
        self.close_path();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ellipse(
        &mut self,
        x: f64,
        y: f64,
        rx: f64,
        ry: f64,
        rotation: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    ) {
        if ![x, y, rx, ry, rotation, start_angle, end_angle]
            .iter()
            .all(|v| v.is_finite())
            || rx < 0.0
            || ry < 0.0
        {
            return;
        }
        let mut sweep = end_angle - start_angle;
        if ccw {
            if sweep >= 0.0 {
                sweep = (sweep % (2.0 * PI)) - 2.0 * PI;
            } else if sweep < -2.0 * PI {
                sweep = -2.0 * PI;
            }
        } else if sweep <= 0.0 {
            sweep = (sweep % (2.0 * PI)) + 2.0 * PI;
        } else if sweep > 2.0 * PI {
            sweep = 2.0 * PI;
        }
        let steps = ((sweep.abs() / (2.0 * PI)) * 64.0).ceil().clamp(8.0, 128.0) as u32;
        let cos_r = rotation.cos();
        let sin_r = rotation.sin();
        for i in 0..=steps {
            let theta = start_angle + sweep * (f64::from(i) / f64::from(steps));
            let lx = rx * theta.cos();
            let ly = ry * theta.sin();
            let px = x + lx * cos_r - ly * sin_r;
            let py = y + lx * sin_r + ly * cos_r;
            if i == 0 {
                if !self.has_point {
                    self.move_to(px, py);
                } else {
                    self.line_to(px, py);
                }
            } else {
                self.line_to(px, py);
            }
        }
    }

    pub fn arc(
        &mut self,
        x: f64,
        y: f64,
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    ) {
        self.ellipse(x, y, radius, radius, 0.0, start_angle, end_angle, ccw);
    }

    pub fn arc_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, radius: f64) {
        if ![x1, y1, x2, y2, radius].iter().all(|v| v.is_finite()) || radius < 0.0 {
            return;
        }
        if !self.has_point {
            self.move_to(x1, y1);
            return;
        }
        let (x0, y0) = (self.cur_x, self.cur_y);
        let dx1 = x0 - x1;
        let dy1 = y0 - y1;
        let dx2 = x2 - x1;
        let dy2 = y2 - y1;
        let len1 = (dx1 * dx1 + dy1 * dy1).sqrt();
        let len2 = (dx2 * dx2 + dy2 * dy2).sqrt();
        if len1 < 1e-9 || len2 < 1e-9 || radius == 0.0 {
            self.line_to(x1, y1);
            return;
        }
        let ux1 = dx1 / len1;
        let uy1 = dy1 / len1;
        let ux2 = dx2 / len2;
        let uy2 = dy2 / len2;
        let cross = ux1 * uy2 - uy1 * ux2;
        if cross.abs() < 1e-9 {
            self.line_to(x1, y1);
            return;
        }
        let dot = (ux1 * ux2 + uy1 * uy2).clamp(-1.0, 1.0);
        let half_angle = dot.acos() * 0.5;
        let tan_dist = radius / half_angle.tan();
        let t1x = x1 + ux1 * tan_dist;
        let t1y = y1 + uy1 * tan_dist;
        let t2x = x1 + ux2 * tan_dist;
        let t2y = y1 + uy2 * tan_dist;
        let sign = if cross > 0.0 { 1.0 } else { -1.0 };
        let cx = t1x - uy1 * radius * sign;
        let cy = t1y + ux1 * radius * sign;
        let a1 = (t1y - cy).atan2(t1x - cx);
        let a2 = (t2y - cy).atan2(t2x - cx);
        self.line_to(t1x, t1y);
        self.arc(cx, cy, radius, a1, a2, cross > 0.0);
    }

    pub fn to_polylines(&self, transform: &Affine2D) -> Vec<Vec<(f64, f64)>> {
        let mut polys: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut cur: Vec<(f64, f64)> = Vec::new();
        for seg in &self.segments {
            match *seg {
                PathSegment::MoveTo(x, y) => {
                    if !cur.is_empty() {
                        polys.push(std::mem::take(&mut cur));
                    }
                    cur.push(transform.transform_point(x, y));
                }
                PathSegment::LineTo(x, y) => {
                    cur.push(transform.transform_point(x, y));
                }
                PathSegment::Close => {
                    if let Some(&first) = cur.first() {
                        if cur.last().copied() != Some(first) {
                            cur.push(first);
                        }
                        polys.push(std::mem::take(&mut cur));
                    }
                }
            }
        }
        if !cur.is_empty() {
            polys.push(cur);
        }
        polys
    }
}

#[derive(Clone, Debug)]
pub struct ImageDataRecord {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    pub color_space: String,
}

#[derive(Clone, Debug)]
pub enum GradientKind {
    Linear {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    },
    Radial {
        x0: f64,
        y0: f64,
        r0: f64,
        x1: f64,
        y1: f64,
        r1: f64,
    },
}

#[derive(Clone, Debug)]
pub struct CanvasGradientData {
    pub kind: GradientKind,
    pub stops: Vec<(f64, [u8; 4])>,
}

impl CanvasGradientData {
    pub fn sample(&self, px: f64, py: f64) -> [u8; 4] {
        if self.stops.is_empty() {
            return [0, 0, 0, 0];
        }
        let t = match self.kind {
            GradientKind::Linear { x0, y0, x1, y1 } => {
                let dx = x1 - x0;
                let dy = y1 - y0;
                let denom = dx * dx + dy * dy;
                if denom < 1e-12 {
                    0.0
                } else {
                    (((px - x0) * dx + (py - y0) * dy) / denom).clamp(0.0, 1.0)
                }
            }
            GradientKind::Radial {
                x0,
                y0,
                r0,
                x1,
                y1,
                r1,
            } => {
                let d0 = ((px - x0).hypot(py - y0) - r0).max(0.0);
                let span = (r1 - r0).abs().max(1e-6);
                let _ = (x1, y1);
                (d0 / span).clamp(0.0, 1.0)
            }
        };
        let mut sorted = self.stops.clone();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        if t <= sorted[0].0 {
            return sorted[0].1;
        }
        for pair in sorted.windows(2) {
            let (t0, c0) = pair[0];
            let (t1, c1) = pair[1];
            if t <= t1 {
                let span = (t1 - t0).max(1e-9);
                let f = (t - t0) / span;
                return [
                    (f64::from(c0[0]) + (f64::from(c1[0]) - f64::from(c0[0])) * f).round() as u8,
                    (f64::from(c0[1]) + (f64::from(c1[1]) - f64::from(c0[1])) * f).round() as u8,
                    (f64::from(c0[2]) + (f64::from(c1[2]) - f64::from(c0[2])) * f).round() as u8,
                    (f64::from(c0[3]) + (f64::from(c1[3]) - f64::from(c0[3])) * f).round() as u8,
                ];
            }
        }
        sorted.last().map(|s| s.1).unwrap_or([0, 0, 0, 0])
    }
}

#[derive(Clone, Debug)]
pub struct CanvasPatternData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub repeat_x: bool,
    pub repeat_y: bool,
}

impl CanvasPatternData {
    pub fn sample(&self, px: i32, py: i32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 || self.rgba.is_empty() {
            return [0, 0, 0, 0];
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let x = if self.repeat_x {
            px.rem_euclid(w)
        } else if px >= 0 && px < w {
            px
        } else {
            return [0, 0, 0, 0];
        };
        let y = if self.repeat_y {
            py.rem_euclid(h)
        } else if py >= 0 && py < h {
            py
        } else {
            return [0, 0, 0, 0];
        };
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ]
    }
}

#[derive(Clone, Debug)]
pub enum CanvasPaint {
    Color([u8; 4]),
    Gradient(CanvasGradientData),
    Pattern(CanvasPatternData),
}

impl Default for CanvasPaint {
    fn default() -> Self {
        Self::Color([0, 0, 0, 255])
    }
}

#[derive(Clone, Debug)]
pub struct ClipMask {
    pub polys: Vec<Vec<(f64, f64)>>,
    pub even_odd: bool,
}

#[derive(Clone, Debug)]
pub struct DrawingState {
    pub transform: Affine2D,
    pub fill_style: CanvasPaint,
    pub fill_style_str: String,
    pub stroke_style: CanvasPaint,
    pub stroke_style_str: String,
    pub global_alpha: f64,
    pub global_composite: String,
    pub line_width: f64,
    pub line_cap: String,
    pub line_join: String,
    pub miter_limit: f64,
    pub line_dash: Vec<f64>,
    pub line_dash_offset: f64,
    pub font: String,
    pub text_align: String,
    pub text_baseline: String,
    pub shadow_blur: f64,
    pub shadow_color: String,
    pub shadow_offset_x: f64,
    pub shadow_offset_y: f64,
    pub image_smoothing_enabled: bool,
    pub clips: Vec<ClipMask>,
}

impl Default for DrawingState {
    fn default() -> Self {
        Self {
            transform: Affine2D::IDENTITY,
            fill_style: CanvasPaint::Color([0, 0, 0, 255]),
            fill_style_str: "#000000".to_string(),
            stroke_style: CanvasPaint::Color([0, 0, 0, 255]),
            stroke_style_str: "#000000".to_string(),
            global_alpha: 1.0,
            global_composite: "source-over".to_string(),
            line_width: 1.0,
            line_cap: "butt".to_string(),
            line_join: "miter".to_string(),
            miter_limit: 10.0,
            line_dash: Vec::new(),
            line_dash_offset: 0.0,
            font: "10px sans-serif".to_string(),
            text_align: "start".to_string(),
            text_baseline: "alphabetic".to_string(),
            shadow_blur: 0.0,
            shadow_color: "rgba(0, 0, 0, 0)".to_string(),
            shadow_offset_x: 0.0,
            shadow_offset_y: 0.0,
            image_smoothing_enabled: true,
            clips: Vec::new(),
        }
    }
}

pub struct HtmlCanvasState {
    pub width: u32,
    pub height: u32,
    pub ctx_slot_id: Option<u64>,
}

/// Rich Canvas2D state pairing [`render_vello_etalon::VelloDrawTarget`] with clip/path/gradient/composite rasterization.
pub struct Canvas2DContextState {
    pub width: u32,
    pub height: u32,
    pub target: VelloDrawTarget,
    pub pixels: Vec<u8>,
    pub vello_has_unsynced_draws: bool,
    pub state: DrawingState,
    pub stack: Vec<DrawingState>,
    pub path: Path2DData,
}

impl Canvas2DContextState {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            target: VelloDrawTarget::new(w, h),
            pixels: vec![0_u8; (w as usize) * (h as usize) * 4],
            vello_has_unsynced_draws: false,
            state: DrawingState::default(),
            stack: Vec::new(),
            path: Path2DData::default(),
        }
    }

    pub fn vello_state(&self) -> VelloRenderState {
        self.target.state()
    }

    fn sync_vello_into_pixels(&mut self) {
        if self.vello_has_unsynced_draws {
            let snap = self.target.snapshot();
            if snap.len() == self.pixels.len() {
                self.pixels.copy_from_slice(&snap);
            }
            self.vello_has_unsynced_draws = false;
        }
    }

    fn can_use_vello_fast_path(&self) -> bool {
        self.state.clips.is_empty()
            && self.state.transform.is_identity()
            && self.state.global_composite == "source-over"
            && (self.state.global_alpha - 1.0).abs() < 1e-6
            && matches!(self.state.fill_style, CanvasPaint::Color(_))
    }

    pub fn save(&mut self) {
        self.stack.push(self.state.clone());
    }

    pub fn restore(&mut self) {
        if let Some(prev) = self.stack.pop() {
            self.state = prev;
        }
    }

    pub fn reset(&mut self) {
        self.state = DrawingState::default();
        self.stack.clear();
        self.path = Path2DData::default();
        self.target.clear_rect(to_kurbo_rect(LayoutRect::new(
            0.0,
            0.0,
            self.width as f32,
            self.height as f32,
        )));
        self.pixels.fill(0);
        self.vello_has_unsynced_draws = false;
    }

    pub fn clear_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
            return;
        }
        let full_viewport = self.state.clips.is_empty()
            && self.state.transform.is_identity()
            && x <= 0.0
            && y <= 0.0
            && x + w >= f64::from(self.width)
            && y + h >= f64::from(self.height);

        if full_viewport {
            self.target.clear_rect(to_kurbo_rect(LayoutRect::new(
                x as f32, y as f32, w as f32, h as f32,
            )));
            self.pixels.fill(0);
            self.vello_has_unsynced_draws = false;
            return;
        }

        self.target.ensure_drawing();
        self.sync_vello_into_pixels();
        let mut path = Path2DData::default();
        path.rect(x, y, w, h);
        let polys = path.to_polylines(&self.state.transform);
        self.rasterize_polys_clear(&polys);
    }

    pub fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
            return;
        }
        self.target.ensure_drawing();
        if self.can_use_vello_fast_path()
            && let CanvasPaint::Color(rgba) = self.state.fill_style
        {
            self.target.fill_rect(
                to_kurbo_rect(LayoutRect::new(x as f32, y as f32, w as f32, h as f32)),
                to_peniko_color(RgbaColor::new(rgba[0], rgba[1], rgba[2], rgba[3])),
            );
            // Keep `pixels` in sync as well if earlier software draws occurred.
            let mut path = Path2DData::default();
            path.rect(x, y, w, h);
            let polys = path.to_polylines(&self.state.transform);
            let paint = self.state.fill_style.clone();
            self.rasterize_polys_fill(&polys, false, &paint);
            self.vello_has_unsynced_draws = false;
            return;
        }

        self.sync_vello_into_pixels();
        let mut path = Path2DData::default();
        path.rect(x, y, w, h);
        let polys = path.to_polylines(&self.state.transform);
        let paint = self.state.fill_style.clone();
        self.rasterize_polys_fill(&polys, false, &paint);
    }

    pub fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) {
            return;
        }
        self.target.ensure_drawing();
        self.sync_vello_into_pixels();
        let mut path = Path2DData::default();
        path.rect(x, y, w, h);
        let polys = path.to_polylines(&self.state.transform);
        let paint = self.state.stroke_style.clone();
        self.rasterize_polys_stroke(&polys, &paint);
    }

    pub fn fill(&mut self, even_odd: bool) {
        self.target.ensure_drawing();
        self.sync_vello_into_pixels();
        let polys = self.path.to_polylines(&self.state.transform);
        let paint = self.state.fill_style.clone();
        self.rasterize_polys_fill(&polys, even_odd, &paint);
    }

    pub fn stroke(&mut self) {
        self.target.ensure_drawing();
        self.sync_vello_into_pixels();
        let polys = self.path.to_polylines(&self.state.transform);
        let paint = self.state.stroke_style.clone();
        self.rasterize_polys_stroke(&polys, &paint);
    }

    pub fn clip(&mut self, even_odd: bool) {
        self.target.ensure_drawing();
        let polys = self.path.to_polylines(&self.state.transform);
        self.state.clips.push(ClipMask { polys, even_odd });
    }

    pub fn is_point_in_path(&self, x: f64, y: f64, even_odd: bool) -> bool {
        let polys = self.path.to_polylines(&self.state.transform);
        point_in_polys(x, y, &polys, even_odd)
    }

    pub fn snapshot_rgba8(&mut self) -> Vec<u8> {
        if self.vello_has_unsynced_draws {
            self.sync_vello_into_pixels();
        } else {
            // Ensure VelloDrawTarget executes its state transition to RenderedToBuffer.
            let _ = self.target.render_to_buffer();
        }
        self.pixels.clone()
    }

    fn point_clipped(&self, x: f64, y: f64) -> bool {
        for clip in &self.state.clips {
            if !point_in_polys(x, y, &clip.polys, clip.even_odd) {
                return false;
            }
        }
        true
    }

    fn blend_pixel(&mut self, x: u32, y: u32, src: [u8; 4]) {
        if src[3] == 0 {
            return;
        }
        let alpha_scaled = ((f64::from(src[3]) * self.state.global_alpha.clamp(0.0, 1.0)).round()
            as i32)
            .clamp(0, 255) as u8;
        if alpha_scaled == 0 && self.state.global_composite == "source-over" {
            return;
        }
        let s = [src[0], src[1], src[2], alpha_scaled];
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let dst = [
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ];
        let out = composite_canvas_pixel(&self.state.global_composite, dst, s);
        self.pixels[idx..idx + 4].copy_from_slice(&out);
    }

    fn rasterize_polys_clear(&mut self, polys: &[Vec<(f64, f64)>]) {
        let Some((min_x, min_y, max_x, max_y)) = polys_bbox(polys, self.width, self.height) else {
            return;
        };
        for y in min_y..=max_y {
            let py = f64::from(y) + 0.5;
            for x in min_x..=max_x {
                let px = f64::from(x) + 0.5;
                if self.point_clipped(px, py) && point_in_polys(px, py, polys, false) {
                    let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
                    self.pixels[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
    }

    fn rasterize_polys_fill(
        &mut self,
        polys: &[Vec<(f64, f64)>],
        even_odd: bool,
        paint: &CanvasPaint,
    ) {
        let Some((min_x, min_y, max_x, max_y)) = polys_bbox(polys, self.width, self.height) else {
            return;
        };
        for y in min_y..=max_y {
            let py = f64::from(y) + 0.5;
            for x in min_x..=max_x {
                let px = f64::from(x) + 0.5;
                if self.point_clipped(px, py) && point_in_polys(px, py, polys, even_odd) {
                    let c = sample_paint(paint, px, py);
                    self.blend_pixel(x, y, c);
                }
            }
        }
    }

    fn rasterize_polys_stroke(&mut self, polys: &[Vec<(f64, f64)>], paint: &CanvasPaint) {
        let half_w = (self.state.line_width * 0.5).max(0.5);
        for poly in polys {
            if poly.len() < 2 {
                continue;
            }
            for seg in poly.windows(2) {
                let (x0, y0) = seg[0];
                let (x1, y1) = seg[1];
                let min_x = (x0.min(x1) - half_w - 1.0).floor().max(0.0) as u32;
                let max_x = (x0.max(x1) + half_w + 1.0)
                    .ceil()
                    .min(f64::from(self.width.saturating_sub(1)))
                    as u32;
                let min_y = (y0.min(y1) - half_w - 1.0).floor().max(0.0) as u32;
                let max_y = (y0.max(y1) + half_w + 1.0)
                    .ceil()
                    .min(f64::from(self.height.saturating_sub(1)))
                    as u32;
                for y in min_y..=max_y {
                    let py = f64::from(y) + 0.5;
                    for x in min_x..=max_x {
                        let px = f64::from(x) + 0.5;
                        if dist_to_segment(px, py, x0, y0, x1, y1) <= half_w
                            && self.point_clipped(px, py)
                        {
                            let c = sample_paint(paint, px, py);
                            self.blend_pixel(x, y, c);
                        }
                    }
                }
            }
        }
    }
}

fn sample_paint(paint: &CanvasPaint, x: f64, y: f64) -> [u8; 4] {
    match paint {
        CanvasPaint::Color(c) => *c,
        CanvasPaint::Gradient(g) => g.sample(x, y),
        CanvasPaint::Pattern(p) => p.sample(x.floor() as i32, y.floor() as i32),
    }
}

fn blend_channel(mode: &str, b: f64, s: f64) -> f64 {
    match mode {
        "multiply" => b * s,
        "screen" => b + s - b * s,
        "overlay" => {
            if b <= 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        "darken" => b.min(s),
        "lighten" => b.max(s),
        "color-dodge" => {
            if b == 0.0 {
                0.0
            } else if s >= 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }
        "color-burn" => {
            if b >= 1.0 {
                1.0
            } else if s <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }
        "hard-light" => {
            if s <= 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        "soft-light" => {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 {
                    ((16.0 * b - 12.0) * b + 4.0) * b
                } else {
                    b.sqrt()
                };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }
        "difference" => (b - s).abs(),
        "exclusion" => b + s - 2.0 * b * s,
        _ => s,
    }
}

fn composite_canvas_pixel(mode: &str, dst: [u8; 4], src: [u8; 4]) -> [u8; 4] {
    let sa = f64::from(src[3]) / 255.0;
    let da = f64::from(dst[3]) / 255.0;
    let (sr, sg, sb) = (
        f64::from(src[0]) / 255.0,
        f64::from(src[1]) / 255.0,
        f64::from(src[2]) / 255.0,
    );
    let (dr, dg, db) = (
        f64::from(dst[0]) / 255.0,
        f64::from(dst[1]) / 255.0,
        f64::from(dst[2]) / 255.0,
    );

    if matches!(
        mode,
        "multiply"
            | "screen"
            | "overlay"
            | "darken"
            | "lighten"
            | "color-dodge"
            | "color-burn"
            | "hard-light"
            | "soft-light"
            | "difference"
            | "exclusion"
    ) {
        let out_a = (sa + da * (1.0 - sa)).clamp(0.0, 1.0);
        if out_a < 1e-6 {
            return [0, 0, 0, 0];
        }
        let cr = blend_channel(mode, dr, sr);
        let cg = blend_channel(mode, dg, sg);
        let cb = blend_channel(mode, db, sb);
        let r = ((1.0 - da) * sa * sr + (1.0 - sa) * da * dr + sa * da * cr) / out_a;
        let g = ((1.0 - da) * sa * sg + (1.0 - sa) * da * dg + sa * da * cg) / out_a;
        let b = ((1.0 - da) * sa * sb + (1.0 - sa) * da * db + sa * da * cb) / out_a;
        return [
            (r * 255.0).round().clamp(0.0, 255.0) as u8,
            (g * 255.0).round().clamp(0.0, 255.0) as u8,
            (b * 255.0).round().clamp(0.0, 255.0) as u8,
            (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
        ];
    }

    let (fa, fb) = match mode {
        "copy" => (1.0, 0.0),
        "source-in" => (da, 0.0),
        "source-out" => (1.0 - da, 0.0),
        "source-atop" => (da, 1.0 - sa),
        "destination-over" => (1.0 - da, 1.0),
        "destination-in" => (0.0, sa),
        "destination-out" => (0.0, 1.0 - sa),
        "destination-atop" => (1.0 - da, sa),
        "lighter" => (1.0, 1.0),
        "xor" => (1.0 - da, 1.0 - sa),
        _ => (1.0, 1.0 - sa), // source-over
    };
    let out_a = (sa * fa + da * fb).clamp(0.0, 1.0);
    if out_a < 1e-6 {
        return [0, 0, 0, 0];
    }
    let out_r = ((sr * sa * fa + dr * da * fb) / out_a).clamp(0.0, 1.0);
    let out_g = ((sg * sa * fa + dg * da * fb) / out_a).clamp(0.0, 1.0);
    let out_b = ((sb * sa * fa + db * da * fb) / out_a).clamp(0.0, 1.0);
    [
        (out_r * 255.0).round() as u8,
        (out_g * 255.0).round() as u8,
        (out_b * 255.0).round() as u8,
        (out_a * 255.0).round() as u8,
    ]
}

fn polys_bbox(polys: &[Vec<(f64, f64)>], width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for poly in polys {
        for &(x, y) in poly {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if !min_x.is_finite() || width == 0 || height == 0 {
        return None;
    }
    let x0 = min_x.floor().max(0.0) as u32;
    let y0 = min_y.floor().max(0.0) as u32;
    let x1 = max_x.ceil().min(f64::from(width - 1)) as u32;
    let y1 = max_y.ceil().min(f64::from(height - 1)) as u32;
    if x0 > x1 || y0 > y1 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

fn point_in_polys(px: f64, py: f64, polys: &[Vec<(f64, f64)>], even_odd: bool) -> bool {
    let mut winding: i32 = 0;
    let mut parity = false;
    for poly in polys {
        if poly.len() < 2 {
            continue;
        }
        let n = poly.len();
        for i in 0..n {
            let (x0, y0) = poly[i];
            let (x1, y1) = poly[(i + 1) % n];
            if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
                let vt = (py - y0) / (y1 - y0);
                let x_intersect = x0 + vt * (x1 - x0);
                if px < x_intersect {
                    parity = !parity;
                }
            }
            if y0 <= py {
                if y1 > py && ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) > 0.0 {
                    winding += 1;
                }
            } else if y1 <= py && ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) < 0.0 {
                winding -= 1;
            }
        }
    }
    if even_odd { parity } else { winding != 0 }
}

fn dist_to_segment(px: f64, py: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return (px - x0).hypot(py - y0);
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    (px - proj_x).hypot(py - proj_y)
}

pub fn parse_css_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(hex) = s.strip_prefix('#') {
        return match hex.len() {
            3 => {
                let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
                let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
                let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
                Some([r, g, b, 255])
            }
            4 => {
                let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
                let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
                let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
                let a = u8::from_str_radix(&hex[3..4], 16).ok()? * 17;
                Some([r, g, b, a])
            }
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                Some([r, g, b, 255])
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                Some([r, g, b, a])
            }
            _ => None,
        };
    }
    if let Some(inner) = s
        .strip_prefix("rgba(")
        .or_else(|| s.strip_prefix("rgb("))
        .and_then(|t| t.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner
            .split([',', '/'])
            .flat_map(|p| p.split_whitespace())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() >= 3 {
            let r = parts[0].parse::<f64>().ok()?.round().clamp(0.0, 255.0) as u8;
            let g = parts[1].parse::<f64>().ok()?.round().clamp(0.0, 255.0) as u8;
            let b = parts[2].parse::<f64>().ok()?.round().clamp(0.0, 255.0) as u8;
            let a = if parts.len() >= 4 {
                let av = parts[3].parse::<f64>().ok()?;
                (av * 255.0).round().clamp(0.0, 255.0) as u8
            } else {
                255
            };
            return Some([r, g, b, a]);
        }
    }
    match s.as_str() {
        "black" => Some([0, 0, 0, 255]),
        "white" => Some([255, 255, 255, 255]),
        "red" => Some([255, 0, 0, 255]),
        "green" => Some([0, 128, 0, 255]),
        "lime" => Some([0, 255, 0, 255]),
        "blue" => Some([0, 0, 255, 255]),
        "yellow" => Some([255, 255, 0, 255]),
        "cyan" | "aqua" => Some([0, 255, 255, 255]),
        "magenta" | "fuchsia" => Some([255, 0, 255, 255]),
        "gray" | "grey" => Some([128, 128, 128, 255]),
        "orange" => Some([255, 165, 0, 255]),
        "purple" => Some([128, 0, 128, 255]),
        "transparent" => Some([0, 0, 0, 0]),
        _ => None,
    }
}

pub fn install(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    // 1. Path2D
    let path_tmpl = install_path2_d_template(scope);
    let path_ctor = v8::FunctionTemplate::new(scope, path2d_constructor);
    path_ctor.set_class_name(v8_str(scope, "Path2D"));
    let path_proto = path_ctor.prototype_template(scope);
    let _ = path_tmpl;
    install_path2d_proto(scope, path_proto);
    reg.register(scope, "Path2D", path_ctor);
    if let Some(f) = path_ctor.get_function(scope) {
        let k = v8_str(scope, "Path2D");
        global.set(scope, k.into(), f.into());
    }

    // 2. ImageData
    let img_tmpl = install_image_data_template(scope);
    let _ = img_tmpl;
    let img_ctor = v8::FunctionTemplate::new(scope, image_data_constructor);
    img_ctor.set_class_name(v8_str(scope, "ImageData"));
    let img_proto = img_ctor.prototype_template(scope);
    set_accessor_ro(scope, img_proto, "width", image_data_get_width);
    set_accessor_ro(scope, img_proto, "height", image_data_get_height);
    set_accessor_ro(scope, img_proto, "data", image_data_get_data);
    set_accessor_ro(scope, img_proto, "colorSpace", image_data_get_color_space);
    reg.register(scope, "ImageData", img_ctor);
    if let Some(f) = img_ctor.get_function(scope) {
        let k = v8_str(scope, "ImageData");
        global.set(scope, k.into(), f.into());
    }

    // 3. TextMetrics
    let tm_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    tm_tmpl.set_class_name(v8_str(scope, "TextMetrics"));
    let tm_proto = tm_tmpl.prototype_template(scope);
    set_accessor_ro(scope, tm_proto, "width", text_metrics_get_width);
    reg.register(scope, "TextMetrics", tm_tmpl);
    if let Some(f) = tm_tmpl.get_function(scope) {
        let k = v8_str(scope, "TextMetrics");
        global.set(scope, k.into(), f.into());
    }

    // 4. CanvasGradient
    let grad_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    grad_tmpl.set_class_name(v8_str(scope, "CanvasGradient"));
    let grad_proto = grad_tmpl.prototype_template(scope);
    set_method(scope, grad_proto, "addColorStop", gradient_add_color_stop);
    reg.register(scope, "CanvasGradient", grad_tmpl);
    if let Some(f) = grad_tmpl.get_function(scope) {
        let k = v8_str(scope, "CanvasGradient");
        global.set(scope, k.into(), f.into());
    }

    // 5. CanvasPattern
    let pat_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    pat_tmpl.set_class_name(v8_str(scope, "CanvasPattern"));
    let pat_proto = pat_tmpl.prototype_template(scope);
    set_method(scope, pat_proto, "setTransform", pattern_set_transform);
    reg.register(scope, "CanvasPattern", pat_tmpl);
    if let Some(f) = pat_tmpl.get_function(scope) {
        let k = v8_str(scope, "CanvasPattern");
        global.set(scope, k.into(), f.into());
    }

    // 6. CanvasRenderingContext2D
    let ctx_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ctx_tmpl.set_class_name(v8_str(scope, "CanvasRenderingContext2D"));
    let ctx_proto = ctx_tmpl.prototype_template(scope);
    install_ctx2d_proto(scope, ctx_proto);
    reg.register(scope, "CanvasRenderingContext2D", ctx_tmpl);
    if let Some(f) = ctx_tmpl.get_function(scope) {
        let k = v8_str(scope, "CanvasRenderingContext2D");
        global.set(scope, k.into(), f.into());
    }

    // 7. Attach getContext / toDataURL to live Element.prototype as well as HTMLCanvasElement
    // so DOM <canvas> nodes returned by document.getElementById / querySelector / createElement
    // expose Canvas2D & WebGPU contexts even after Element was instantiated by core_dom.
    if let Some(elem_tmpl) = reg.get(scope, "Element") {
        let elem_proto = elem_tmpl.prototype_template(scope);
        set_method(scope, elem_proto, "getContext", canvas_element_get_context);
        set_method(scope, elem_proto, "toDataURL", canvas_element_to_data_url);
    }
    let elem_k = v8_str(scope, "Element");
    let proto_k = v8_str(scope, "prototype");
    if let Some(elem_ctor_v) = global.get(scope, elem_k.into())
        && let Ok(elem_ctor) = v8::Local::<v8::Object>::try_from(elem_ctor_v)
        && let Some(elem_proto_v) = elem_ctor.get(scope, proto_k.into())
        && let Ok(elem_proto_obj) = v8::Local::<v8::Object>::try_from(elem_proto_v)
    {
        if let Some(gc_fn) = v8::Function::new(scope, canvas_element_get_context) {
            let k = v8_str(scope, "getContext");
            elem_proto_obj.set(scope, k.into(), gc_fn.into());
        }
        if let Some(tdu_fn) = v8::Function::new(scope, canvas_element_to_data_url) {
            let k = v8_str(scope, "toDataURL");
            elem_proto_obj.set(scope, k.into(), tdu_fn.into());
        }
    }
    if let Some(html_canvas_tmpl) = reg.get(scope, "HTMLCanvasElement") {
        let proto = html_canvas_tmpl.prototype_template(scope);
        set_method(scope, proto, "getContext", canvas_element_get_context);
        set_method(scope, proto, "toDataURL", canvas_element_to_data_url);
    } else {
        let ctor = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
        ctor.set_class_name(v8_str(scope, "HTMLCanvasElement"));
        if let Some(elem_tmpl) = reg.get(scope, "Element") {
            ctor.inherit(elem_tmpl);
        }
        let proto = ctor.prototype_template(scope);
        set_accessor_rw(
            scope,
            proto,
            "width",
            canvas_element_get_width,
            canvas_element_set_width,
        );
        set_accessor_rw(
            scope,
            proto,
            "height",
            canvas_element_get_height,
            canvas_element_set_height,
        );
        set_method(scope, proto, "getContext", canvas_element_get_context);
        set_method(scope, proto, "toDataURL", canvas_element_to_data_url);
        reg.register(scope, "HTMLCanvasElement", ctor);
        if let Some(f) = ctor.get_function(scope) {
            let k = v8_str(scope, "HTMLCanvasElement");
            global.set(scope, k.into(), f.into());
        }
    }
}

fn install_path2d_proto(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
) {
    set_method(scope, proto, "addPath", path2d_add_path);
    set_method(scope, proto, "closePath", path2d_close_path);
    set_method(scope, proto, "moveTo", path2d_move_to);
    set_method(scope, proto, "lineTo", path2d_line_to);
    set_method(scope, proto, "quadraticCurveTo", path2d_quadratic_curve_to);
    set_method(scope, proto, "bezierCurveTo", path2d_bezier_curve_to);
    set_method(scope, proto, "arcTo", path2d_arc_to);
    set_method(scope, proto, "rect", path2d_rect);
    set_method(scope, proto, "roundRect", path2d_round_rect);
    set_method(scope, proto, "arc", path2d_arc);
    set_method(scope, proto, "ellipse", path2d_ellipse);
}

fn install_ctx2d_proto(scope: &mut v8::PinScope<'_, '_>, proto: v8::Local<'_, v8::ObjectTemplate>) {
    set_accessor_rw(
        scope,
        proto,
        "fillStyle",
        ctx_get_fill_style,
        ctx_set_fill_style,
    );
    set_accessor_rw(
        scope,
        proto,
        "strokeStyle",
        ctx_get_stroke_style,
        ctx_set_stroke_style,
    );
    set_accessor_rw(
        scope,
        proto,
        "globalAlpha",
        ctx_get_global_alpha,
        ctx_set_global_alpha,
    );
    set_accessor_rw(
        scope,
        proto,
        "globalCompositeOperation",
        ctx_get_global_composite,
        ctx_set_global_composite,
    );
    set_accessor_rw(
        scope,
        proto,
        "lineWidth",
        ctx_get_line_width,
        ctx_set_line_width,
    );
    set_accessor_rw(scope, proto, "lineCap", ctx_get_line_cap, ctx_set_line_cap);
    set_accessor_rw(
        scope,
        proto,
        "lineJoin",
        ctx_get_line_join,
        ctx_set_line_join,
    );
    set_accessor_rw(
        scope,
        proto,
        "miterLimit",
        ctx_get_miter_limit,
        ctx_set_miter_limit,
    );
    set_accessor_rw(scope, proto, "font", ctx_get_font, ctx_set_font);
    set_accessor_rw(
        scope,
        proto,
        "textAlign",
        ctx_get_text_align,
        ctx_set_text_align,
    );
    set_accessor_rw(
        scope,
        proto,
        "textBaseline",
        ctx_get_text_baseline,
        ctx_set_text_baseline,
    );

    set_method(scope, proto, "save", ctx_save);
    set_method(scope, proto, "restore", ctx_restore);
    set_method(scope, proto, "reset", ctx_reset);
    set_method(scope, proto, "isContextLost", ctx_is_context_lost);
    set_method(scope, proto, "scale", ctx_scale);
    set_method(scope, proto, "rotate", ctx_rotate);
    set_method(scope, proto, "translate", ctx_translate);
    set_method(scope, proto, "transform", ctx_transform);
    set_method(scope, proto, "setTransform", ctx_set_transform);
    set_method(scope, proto, "resetTransform", ctx_reset_transform);
    set_method(scope, proto, "clearRect", ctx_clear_rect);
    set_method(scope, proto, "fillRect", ctx_fill_rect);
    set_method(scope, proto, "strokeRect", ctx_stroke_rect);
    set_method(scope, proto, "beginPath", ctx_begin_path);
    set_method(scope, proto, "closePath", ctx_close_path);
    set_method(scope, proto, "moveTo", ctx_move_to);
    set_method(scope, proto, "lineTo", ctx_line_to);
    set_method(scope, proto, "quadraticCurveTo", ctx_quadratic_curve_to);
    set_method(scope, proto, "bezierCurveTo", ctx_bezier_curve_to);
    set_method(scope, proto, "arcTo", ctx_arc_to);
    set_method(scope, proto, "rect", ctx_rect);
    set_method(scope, proto, "roundRect", ctx_round_rect);
    set_method(scope, proto, "arc", ctx_arc);
    set_method(scope, proto, "ellipse", ctx_ellipse);
    set_method(scope, proto, "fill", ctx_fill);
    set_method(scope, proto, "stroke", ctx_stroke);
    set_method(scope, proto, "clip", ctx_clip);
    set_method(scope, proto, "isPointInPath", ctx_is_point_in_path);
    set_method(scope, proto, "isPointInStroke", ctx_is_point_in_stroke);
    set_method(scope, proto, "setLineDash", ctx_set_line_dash);
    set_method(scope, proto, "getLineDash", ctx_get_line_dash);
    set_method(scope, proto, "fillText", ctx_fill_text);
    set_method(scope, proto, "strokeText", ctx_stroke_text);
    set_method(scope, proto, "measureText", ctx_measure_text);
    set_method(scope, proto, "createImageData", ctx_create_image_data);
    set_method(scope, proto, "getImageData", ctx_get_image_data);
    set_method(scope, proto, "putImageData", ctx_put_image_data);
    set_method(
        scope,
        proto,
        "createLinearGradient",
        ctx_create_linear_gradient,
    );
    set_method(
        scope,
        proto,
        "createRadialGradient",
        ctx_create_radial_gradient,
    );
    set_method(scope, proto, "createPattern", ctx_create_pattern);
    set_method(scope, proto, "drawImage", ctx_draw_image);
}

/// Creates a standalone `CanvasRenderingContext2D` JS object backed by a `VelloDrawTarget`.
pub fn create_canvas2d_context<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    width: u32,
    height: u32,
    canvas_obj: Option<v8::Local<'_, v8::Object>>,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_tmpl = get_graphics_template(scope, "CanvasRenderingContext2D")
        .unwrap_or_else(|| install_canvas_rendering_context2_d_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.canvas2d
            .insert(id, Canvas2DContextState::new(width, height));
        id
    };
    let mut state = CanvasRenderingContext2DState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    if let Some(c) = canvas_obj {
        state.canvas.reset(scope, Some(c.into()));
    }
    let obj = wrap_new_canvas_rendering_context2_d_with_template(scope, reg_tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    Some(obj)
}

fn canvas_private_ctx_key<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Private> {
    let k = v8_str(scope, "__canvas_2d_ctx__");
    v8::Private::for_api(scope, Some(k))
}

fn get_canvas_dimensions(
    scope: &mut v8::PinScope<'_, '_>,
    canvas: v8::Local<'_, v8::Object>,
) -> (u32, u32) {
    let w = get_obj_prop(scope, canvas, "width")
        .and_then(|v| v.uint32_value(scope))
        .unwrap_or(300)
        .max(1);
    let h = get_obj_prop(scope, canvas, "height")
        .and_then(|v| v.uint32_value(scope))
        .unwrap_or(150)
        .max(1);
    (w, h)
}

fn canvas_element_get_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let pk_str = v8_str(scope, "__canvas_width__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    let w = this
        .get_private(scope, pk)
        .and_then(|v| v.uint32_value(scope))
        .unwrap_or(300);
    rv.set(v8::Integer::new_from_unsigned(scope, w).into());
}

fn canvas_element_set_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let w = args.get(0).uint32_value(scope).unwrap_or(300);
    let pk_str = v8_str(scope, "__canvas_width__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    let val = v8::Integer::new_from_unsigned(scope, w).into();
    this.set_private(scope, pk, val);
}

fn canvas_element_get_height(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let pk_str = v8_str(scope, "__canvas_height__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    let h = this
        .get_private(scope, pk)
        .and_then(|v| v.uint32_value(scope))
        .unwrap_or(150);
    rv.set(v8::Integer::new_from_unsigned(scope, h).into());
}

fn canvas_element_set_height(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let h = args.get(0).uint32_value(scope).unwrap_or(150);
    let pk_str = v8_str(scope, "__canvas_height__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    let val = v8::Integer::new_from_unsigned(scope, h).into();
    this.set_private(scope, pk, val);
}

pub fn canvas_element_get_context(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let kind = args.get(0).to_rust_string_lossy(scope);
    if kind == "2d" {
        let pk = canvas_private_ctx_key(scope);
        if let Some(existing) = this.get_private(scope, pk)
            && !existing.is_undefined()
            && !existing.is_null()
        {
            rv.set(existing);
            return;
        }
        let (w, h) = get_canvas_dimensions(scope, this);
        if let Some(ctx) = create_canvas2d_context(scope, w, h, Some(this)) {
            this.set_private(scope, pk, ctx.into());
            rv.set(ctx.into());
            return;
        }
    } else if kind == "webgpu"
        && let Some(ctx) = crate::graphics_host::webgpu_create_canvas_context(scope, this)
    {
        rv.set(ctx.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn canvas_element_to_data_url(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let pk = canvas_private_ctx_key(scope);
    let (w, h, rgba) = if let Some(ctx_val) = this.get_private(scope, pk)
        && let Ok(ctx_obj) = v8::Local::<v8::Object>::try_from(ctx_val)
        && let Some(slot_id) = ctx_slot_id(scope, ctx_obj)
    {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut r = reg.0.borrow_mut();
        if let Some(c) = r.canvas2d.get_mut(&slot_id) {
            (c.width, c.height, c.snapshot_rgba8())
        } else {
            let (w, h) = get_canvas_dimensions(scope, this);
            (w, h, vec![0_u8; (w as usize) * (h as usize) * 4])
        }
    } else {
        let (w, h) = get_canvas_dimensions(scope, this);
        (w, h, vec![0_u8; (w as usize) * (h as usize) * 4])
    };
    let png_bytes = encode_rgba8_png(w, h, &rgba).unwrap_or_default();
    let url = format!("data:image/png;base64,{}", encode_base64(&png_bytes));
    rv.set(v8_str(scope, &url).into());
}

fn ctx_slot_id(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> Option<u64> {
    with_canvas_rendering_context2_d_state(scope, obj, |s| s.gc_slot_id)
}

fn with_ctx_mut<R>(
    scope: &mut v8::PinScope<'_, '_>,
    args: &v8::FunctionCallbackArguments,
    f: impl FnOnce(&mut Canvas2DContextState) -> R,
) -> Option<R> {
    let slot_id = ctx_slot_id(scope, args.this())?;
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut r = reg.0.borrow_mut();
    r.canvas2d.get_mut(&slot_id).map(f)
}

fn ctx_get_fill_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.fill_style_str.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_fill_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let val = args.get(0);
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(val) {
        if let Some(gid) = with_canvas_gradient_state(scope, obj, |s| s.gc_slot_id) {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            let grad = reg.0.borrow().gradients.get(&gid).cloned();
            if let Some(g) = grad {
                with_ctx_mut(scope, &args, |c| {
                    c.state.fill_style = CanvasPaint::Gradient(g)
                });
            }
            return;
        }
        if let Some(pid) = with_canvas_pattern_state(scope, obj, |s| s.gc_slot_id) {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            let pat = reg.0.borrow().patterns.get(&pid).cloned();
            if let Some(p) = pat {
                with_ctx_mut(scope, &args, |c| {
                    c.state.fill_style = CanvasPaint::Pattern(p)
                });
            }
            return;
        }
    }
    let s = val.to_rust_string_lossy(scope);
    if let Some(rgba) = parse_css_color(&s) {
        with_ctx_mut(scope, &args, |c| {
            c.state.fill_style = CanvasPaint::Color(rgba);
            c.state.fill_style_str = s;
        });
    }
}

fn ctx_get_stroke_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.stroke_style_str.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_stroke_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    if let Some(rgba) = parse_css_color(&s) {
        with_ctx_mut(scope, &args, |c| {
            c.state.stroke_style = CanvasPaint::Color(rgba);
            c.state.stroke_style_str = s;
        });
    }
}

fn ctx_get_global_alpha(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(a) = with_ctx_mut(scope, &args, |c| c.state.global_alpha) {
        rv.set(v8::Number::new(scope, a).into());
    }
}

fn ctx_set_global_alpha(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(n) = args.get(0).number_value(scope)
        && n.is_finite()
        && (0.0..=1.0).contains(&n)
    {
        with_ctx_mut(scope, &args, |c| c.state.global_alpha = n);
    }
}

fn ctx_get_global_composite(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.global_composite.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_global_composite(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    with_ctx_mut(scope, &args, |c| c.state.global_composite = s);
}

fn ctx_get_line_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(w) = with_ctx_mut(scope, &args, |c| c.state.line_width) {
        rv.set(v8::Number::new(scope, w).into());
    }
}

fn ctx_set_line_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(n) = args.get(0).number_value(scope)
        && n.is_finite()
        && n > 0.0
    {
        with_ctx_mut(scope, &args, |c| c.state.line_width = n);
    }
}

fn ctx_get_line_cap(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.line_cap.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_line_cap(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    if matches!(s.as_str(), "butt" | "round" | "square") {
        with_ctx_mut(scope, &args, |c| c.state.line_cap = s);
    }
}

fn ctx_get_line_join(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.line_join.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_line_join(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    if matches!(s.as_str(), "round" | "bevel" | "miter") {
        with_ctx_mut(scope, &args, |c| c.state.line_join = s);
    }
}

fn ctx_get_miter_limit(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(m) = with_ctx_mut(scope, &args, |c| c.state.miter_limit) {
        rv.set(v8::Number::new(scope, m).into());
    }
}

fn ctx_set_miter_limit(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(n) = args.get(0).number_value(scope)
        && n.is_finite()
        && n > 0.0
    {
        with_ctx_mut(scope, &args, |c| c.state.miter_limit = n);
    }
}

fn ctx_get_font(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.font.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_font(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    with_ctx_mut(scope, &args, |c| c.state.font = s);
}

fn ctx_get_text_align(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.text_align.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_text_align(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    with_ctx_mut(scope, &args, |c| c.state.text_align = s);
}

fn ctx_get_text_baseline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(s) = with_ctx_mut(scope, &args, |c| c.state.text_baseline.clone()) {
        rv.set(v8_str(scope, &s).into());
    }
}

fn ctx_set_text_baseline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = args.get(0).to_rust_string_lossy(scope);
    with_ctx_mut(scope, &args, |c| c.state.text_baseline = s);
}

fn ctx_save(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.save());
}

fn ctx_restore(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.restore());
}

fn ctx_reset(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.reset());
}

fn ctx_is_context_lost(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Boolean::new(_scope, false).into());
}

fn ctx_scale(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let sx = args.get(0).number_value(scope).unwrap_or(1.0);
    let sy = args.get(1).number_value(scope).unwrap_or(1.0);
    if sx.is_finite() && sy.is_finite() {
        with_ctx_mut(scope, &args, |c| {
            c.state.transform = c.state.transform.mul(&Affine2D {
                a: sx,
                b: 0.0,
                c: 0.0,
                d: sy,
                e: 0.0,
                f: 0.0,
            });
        });
    }
}

fn ctx_rotate(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let angle = args.get(0).number_value(scope).unwrap_or(0.0);
    if angle.is_finite() {
        let (s, c_val) = angle.sin_cos();
        with_ctx_mut(scope, &args, |c| {
            c.state.transform = c.state.transform.mul(&Affine2D {
                a: c_val,
                b: s,
                c: -s,
                d: c_val,
                e: 0.0,
                f: 0.0,
            });
        });
    }
}

fn ctx_translate(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let tx = args.get(0).number_value(scope).unwrap_or(0.0);
    let ty = args.get(1).number_value(scope).unwrap_or(0.0);
    if tx.is_finite() && ty.is_finite() {
        with_ctx_mut(scope, &args, |c| {
            c.state.transform = c.state.transform.mul(&Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: tx,
                f: ty,
            });
        });
    }
}

fn ctx_transform(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let m = Affine2D {
        a: args.get(0).number_value(scope).unwrap_or(1.0),
        b: args.get(1).number_value(scope).unwrap_or(0.0),
        c: args.get(2).number_value(scope).unwrap_or(0.0),
        d: args.get(3).number_value(scope).unwrap_or(1.0),
        e: args.get(4).number_value(scope).unwrap_or(0.0),
        f: args.get(5).number_value(scope).unwrap_or(0.0),
    };
    with_ctx_mut(scope, &args, |c| {
        c.state.transform = c.state.transform.mul(&m);
    });
}

fn ctx_set_transform(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let m = Affine2D {
        a: args.get(0).number_value(scope).unwrap_or(1.0),
        b: args.get(1).number_value(scope).unwrap_or(0.0),
        c: args.get(2).number_value(scope).unwrap_or(0.0),
        d: args.get(3).number_value(scope).unwrap_or(1.0),
        e: args.get(4).number_value(scope).unwrap_or(0.0),
        f: args.get(5).number_value(scope).unwrap_or(0.0),
    };
    with_ctx_mut(scope, &args, |c| c.state.transform = m);
}

fn ctx_reset_transform(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.state.transform = Affine2D::IDENTITY);
}

fn ctx_clear_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.clear_rect(x, y, w, h));
}

fn ctx_fill_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.fill_rect(x, y, w, h));
}

fn ctx_stroke_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.stroke_rect(x, y, w, h));
}

fn ctx_begin_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.path = Path2DData::default());
}

fn ctx_close_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_ctx_mut(scope, &args, |c| c.path.close_path());
}

fn ctx_move_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.path.move_to(x, y));
}

fn ctx_line_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.path.line_to(x, y));
}

fn ctx_quadratic_curve_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let cpx = args.get(0).number_value(scope).unwrap_or(0.0);
    let cpy = args.get(1).number_value(scope).unwrap_or(0.0);
    let x = args.get(2).number_value(scope).unwrap_or(0.0);
    let y = args.get(3).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.path.quadratic_curve_to(cpx, cpy, x, y));
}

fn ctx_bezier_curve_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let cp1x = args.get(0).number_value(scope).unwrap_or(0.0);
    let cp1y = args.get(1).number_value(scope).unwrap_or(0.0);
    let cp2x = args.get(2).number_value(scope).unwrap_or(0.0);
    let cp2y = args.get(3).number_value(scope).unwrap_or(0.0);
    let x = args.get(4).number_value(scope).unwrap_or(0.0);
    let y = args.get(5).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| {
        c.path.bezier_curve_to(cp1x, cp1y, cp2x, cp2y, x, y);
    });
}

fn ctx_arc_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x1 = args.get(0).number_value(scope).unwrap_or(0.0);
    let y1 = args.get(1).number_value(scope).unwrap_or(0.0);
    let x2 = args.get(2).number_value(scope).unwrap_or(0.0);
    let y2 = args.get(3).number_value(scope).unwrap_or(0.0);
    let r = args.get(4).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.path.arc_to(x1, y1, x2, y2, r));
}

fn ctx_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_ctx_mut(scope, &args, |c| c.path.rect(x, y, w, h));
}

fn ctx_round_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    let r = args
        .get(4)
        .number_value(scope)
        .unwrap_or(0.0)
        .clamp(0.0, (w.abs() * 0.5).min(h.abs() * 0.5));
    with_ctx_mut(scope, &args, |c| {
        if r <= 0.0 {
            c.path.rect(x, y, w, h);
        } else {
            c.path.move_to(x + r, y);
            c.path.line_to(x + w - r, y);
            c.path.arc(x + w - r, y + r, r, -PI * 0.5, 0.0, false);
            c.path.line_to(x + w, y + h - r);
            c.path.arc(x + w - r, y + h - r, r, 0.0, PI * 0.5, false);
            c.path.line_to(x + r, y + h);
            c.path.arc(x + r, y + h - r, r, PI * 0.5, PI, false);
            c.path.line_to(x, y + r);
            c.path.arc(x + r, y + r, r, PI, PI * 1.5, false);
            c.path.close_path();
        }
    });
}

fn ctx_arc(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let r = args.get(2).number_value(scope).unwrap_or(0.0);
    let start = args.get(3).number_value(scope).unwrap_or(0.0);
    let end = args.get(4).number_value(scope).unwrap_or(0.0);
    let ccw = args.get(5).boolean_value(scope);
    with_ctx_mut(scope, &args, |c| c.path.arc(x, y, r, start, end, ccw));
}

fn ctx_ellipse(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let rx = args.get(2).number_value(scope).unwrap_or(0.0);
    let ry = args.get(3).number_value(scope).unwrap_or(0.0);
    let rot = args.get(4).number_value(scope).unwrap_or(0.0);
    let start = args.get(5).number_value(scope).unwrap_or(0.0);
    let end = args.get(6).number_value(scope).unwrap_or(0.0);
    let ccw = args.get(7).boolean_value(scope);
    with_ctx_mut(scope, &args, |c| {
        c.path.ellipse(x, y, rx, ry, rot, start, end, ccw);
    });
}

fn extract_optional_path2d_and_rule(
    scope: &mut v8::PinScope<'_, '_>,
    args: &v8::FunctionCallbackArguments,
) -> (Option<Path2DData>, bool) {
    let arg0 = args.get(0);
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(arg0)
        && let Some(pid) = with_path2_d_state(scope, obj, |s| s.gc_slot_id)
    {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let p = reg.0.borrow().path2d.get(&pid).cloned();
        let even_odd = args.get(1).to_rust_string_lossy(scope) == "evenodd";
        return (p, even_odd);
    }
    let even_odd = !arg0.is_undefined() && arg0.to_rust_string_lossy(scope) == "evenodd";
    (None, even_odd)
}

fn ctx_fill(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let (ext_path, even_odd) = extract_optional_path2d_and_rule(scope, &args);
    with_ctx_mut(scope, &args, |c| {
        if let Some(p) = ext_path {
            c.target.ensure_drawing();
            c.sync_vello_into_pixels();
            let polys = p.to_polylines(&c.state.transform);
            let paint = c.state.fill_style.clone();
            c.rasterize_polys_fill(&polys, even_odd, &paint);
        } else {
            c.fill(even_odd);
        }
    });
}

fn ctx_stroke(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let (ext_path, _) = extract_optional_path2d_and_rule(scope, &args);
    with_ctx_mut(scope, &args, |c| {
        if let Some(p) = ext_path {
            c.target.ensure_drawing();
            c.sync_vello_into_pixels();
            let polys = p.to_polylines(&c.state.transform);
            let paint = c.state.stroke_style.clone();
            c.rasterize_polys_stroke(&polys, &paint);
        } else {
            c.stroke();
        }
    });
}

fn ctx_clip(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let (ext_path, even_odd) = extract_optional_path2d_and_rule(scope, &args);
    with_ctx_mut(scope, &args, |c| {
        if let Some(p) = ext_path {
            c.target.ensure_drawing();
            let polys = p.to_polylines(&c.state.transform);
            c.state.clips.push(ClipMask { polys, even_odd });
        } else {
            c.clip(even_odd);
        }
    });
}

fn ctx_is_point_in_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let even_odd = args.get(2).to_rust_string_lossy(scope) == "evenodd";
    let hit = with_ctx_mut(scope, &args, |c| c.is_point_in_path(x, y, even_odd)).unwrap_or(false);
    rv.set(v8::Boolean::new(scope, hit).into());
}

fn ctx_is_point_in_stroke(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let hit = with_ctx_mut(scope, &args, |c| {
        let half_w = (c.state.line_width * 0.5).max(0.5);
        let polys = c.path.to_polylines(&c.state.transform);
        polys.iter().any(|poly| {
            poly.windows(2)
                .any(|seg| dist_to_segment(x, y, seg[0].0, seg[0].1, seg[1].0, seg[1].1) <= half_w)
        })
    })
    .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, hit).into());
}

fn ctx_set_line_dash(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(arr) = v8::Local::<v8::Array>::try_from(args.get(0)) else {
        return;
    };
    let mut vals = Vec::with_capacity(arr.length() as usize);
    for i in 0..arr.length() {
        if let Some(v) = arr.get_index(scope, i).and_then(|v| v.number_value(scope))
            && v.is_finite()
            && v >= 0.0
        {
            vals.push(v);
        }
    }
    if vals.len() % 2 == 1 {
        let copy = vals.clone();
        vals.extend(copy);
    }
    with_ctx_mut(scope, &args, |c| c.state.line_dash = vals);
}

fn ctx_get_line_dash(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let dash = with_ctx_mut(scope, &args, |c| c.state.line_dash.clone()).unwrap_or_default();
    let arr = v8::Array::new(scope, dash.len() as i32);
    for (i, d) in dash.iter().enumerate() {
        let n = v8::Number::new(scope, *d);
        arr.set_index(scope, i as u32, n.into());
    }
    rv.set(arr.into());
}

fn parse_font_size_px(font: &str) -> f64 {
    for tok in font.split_whitespace() {
        if let Some(num) = tok.strip_suffix("px")
            && let Ok(px) = num.parse::<f64>()
        {
            return px.max(1.0);
        }
    }
    10.0
}

fn ctx_fill_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let text = args.get(0).to_rust_string_lossy(scope);
    let x = args.get(1).number_value(scope).unwrap_or(0.0);
    let y = args.get(2).number_value(scope).unwrap_or(0.0);
    if text.is_empty() || !x.is_finite() || !y.is_finite() {
        return;
    }
    with_ctx_mut(scope, &args, |c| {
        let px = parse_font_size_px(&c.state.font);
        let w = (text.chars().count() as f64) * px * 0.55;
        let h = px * 0.72;
        c.fill_rect(x, y - h, w, h);
    });
}

fn ctx_stroke_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let text = args.get(0).to_rust_string_lossy(scope);
    let x = args.get(1).number_value(scope).unwrap_or(0.0);
    let y = args.get(2).number_value(scope).unwrap_or(0.0);
    if text.is_empty() || !x.is_finite() || !y.is_finite() {
        return;
    }
    with_ctx_mut(scope, &args, |c| {
        let px = parse_font_size_px(&c.state.font);
        let w = (text.chars().count() as f64) * px * 0.55;
        let h = px * 0.72;
        c.stroke_rect(x, y - h, w, h);
    });
}

fn text_metrics_get_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(w) =
        crate::graphics_host_webidl::with_text_metrics_state(scope, args.this(), |s| s.width)
    {
        rv.set(v8::Number::new(scope, w).into());
    }
}

fn ctx_measure_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let text = args.get(0).to_rust_string_lossy(scope);
    let font_px = with_ctx_mut(scope, &args, |c| parse_font_size_px(&c.state.font)).unwrap_or(10.0);
    let width = (text.chars().count() as f64) * font_px * 0.55;
    let tmpl = get_graphics_template(scope, "TextMetrics")
        .unwrap_or_else(|| install_text_metrics_template(scope));
    let state = TextMetricsState {
        width,
        actual_bounding_box_left: 0.0,
        actual_bounding_box_right: width,
        font_bounding_box_ascent: font_px * 0.8,
        font_bounding_box_descent: font_px * 0.2,
        actual_bounding_box_ascent: font_px * 0.75,
        actual_bounding_box_descent: font_px * 0.15,
        ..Default::default()
    };
    let obj = wrap_new_text_metrics_with_template(scope, tmpl, state, None);
    rv.set(obj.into());
}

fn make_image_data_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    width: u32,
    height: u32,
    bytes: Vec<u8>,
    color_space: String,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "ImageData")
        .unwrap_or_else(|| install_image_data_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.image_data.insert(
            id,
            ImageDataRecord {
                width,
                height,
                data: bytes,
                color_space: color_space.clone(),
            },
        );
        id
    };
    let state = ImageDataState {
        gc_slot_id: slot_id,
        width,
        height,
        ..Default::default()
    };
    let obj = wrap_new_image_data_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn ctx_create_image_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let sw = args.get(0).int32_value(scope).unwrap_or(0).unsigned_abs();
    let sh = args.get(1).int32_value(scope).unwrap_or(0).unsigned_abs();
    if sw == 0 || sh == 0 {
        throw_dom_exception(
            scope,
            "IndexSizeError",
            "createImageData dimensions must be non-zero",
        );
        return;
    }
    let bytes = vec![0_u8; (sw as usize) * (sh as usize) * 4];
    let obj = make_image_data_object(scope, sw, sh, bytes, "srgb".to_string());
    rv.set(obj.into());
}

fn ctx_get_image_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let sx = args.get(0).int32_value(scope).unwrap_or(0);
    let sy = args.get(1).int32_value(scope).unwrap_or(0);
    let sw = args.get(2).int32_value(scope).unwrap_or(0);
    let sh = args.get(3).int32_value(scope).unwrap_or(0);
    if sw == 0 || sh == 0 {
        throw_dom_exception(
            scope,
            "IndexSizeError",
            "getImageData width and height must be non-zero",
        );
        return;
    }
    let w = sw.unsigned_abs();
    let h = sh.unsigned_abs();
    let x0 = if sw < 0 { sx + sw } else { sx };
    let y0 = if sh < 0 { sy + sh } else { sy };

    let Some((cw, ch, snap)) =
        with_ctx_mut(scope, &args, |c| (c.width, c.height, c.snapshot_rgba8()))
    else {
        return;
    };
    let mut out = vec![0_u8; (w as usize) * (h as usize) * 4];
    for row in 0..h {
        let src_y = y0 + (row as i32);
        if src_y < 0 || src_y >= (ch as i32) {
            continue;
        }
        for col in 0..w {
            let src_x = x0 + (col as i32);
            if src_x < 0 || src_x >= (cw as i32) {
                continue;
            }
            let src_idx = ((src_y as usize) * (cw as usize) + (src_x as usize)) * 4;
            let dst_idx = ((row as usize) * (w as usize) + (col as usize)) * 4;
            out[dst_idx..dst_idx + 4].copy_from_slice(&snap[src_idx..src_idx + 4]);
        }
    }
    let obj = make_image_data_object(scope, w, h, out, "srgb".to_string());
    rv.set(obj.into());
}

fn ctx_put_image_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(img_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "putImageData requires an ImageData argument");
        return;
    };
    let dx = args.get(1).int32_value(scope).unwrap_or(0);
    let dy = args.get(2).int32_value(scope).unwrap_or(0);

    let Some(img_slot) = with_image_data_state(scope, img_obj, |s| s.gc_slot_id) else {
        throw_type_error(scope, "Invalid ImageData object");
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let img_rec = reg.0.borrow().image_data.get(&img_slot).cloned();
    let Some(img) = img_rec else {
        return;
    };

    with_ctx_mut(scope, &args, |c| {
        c.target.ensure_drawing();
        c.sync_vello_into_pixels();
        for row in 0..img.height {
            let dst_y = dy + (row as i32);
            if dst_y < 0 || dst_y >= (c.height as i32) {
                continue;
            }
            for col in 0..img.width {
                let dst_x = dx + (col as i32);
                if dst_x < 0 || dst_x >= (c.width as i32) {
                    continue;
                }
                let src_idx = ((row as usize) * (img.width as usize) + (col as usize)) * 4;
                let dst_idx = ((dst_y as usize) * (c.width as usize) + (dst_x as usize)) * 4;
                if src_idx + 4 <= img.data.len() && dst_idx + 4 <= c.pixels.len() {
                    c.pixels[dst_idx..dst_idx + 4].copy_from_slice(&img.data[src_idx..src_idx + 4]);
                }
            }
        }
    });
}

fn ctx_create_linear_gradient(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let x0 = args.get(0).number_value(scope).unwrap_or(0.0);
    let y0 = args.get(1).number_value(scope).unwrap_or(0.0);
    let x1 = args.get(2).number_value(scope).unwrap_or(0.0);
    let y1 = args.get(3).number_value(scope).unwrap_or(0.0);
    let tmpl = get_graphics_template(scope, "CanvasGradient")
        .unwrap_or_else(|| install_canvas_gradient_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.gradients.insert(
            id,
            CanvasGradientData {
                kind: GradientKind::Linear { x0, y0, x1, y1 },
                stops: Vec::new(),
            },
        );
        id
    };
    let state = CanvasGradientState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_canvas_gradient_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn ctx_create_radial_gradient(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let x0 = args.get(0).number_value(scope).unwrap_or(0.0);
    let y0 = args.get(1).number_value(scope).unwrap_or(0.0);
    let r0 = args.get(2).number_value(scope).unwrap_or(0.0);
    let x1 = args.get(3).number_value(scope).unwrap_or(0.0);
    let y1 = args.get(4).number_value(scope).unwrap_or(0.0);
    let r1 = args.get(5).number_value(scope).unwrap_or(0.0);
    if r0 < 0.0 || r1 < 0.0 {
        throw_dom_exception(
            scope,
            "IndexSizeError",
            "Radial gradient radii must be non-negative",
        );
        return;
    }
    let tmpl = get_graphics_template(scope, "CanvasGradient")
        .unwrap_or_else(|| install_canvas_gradient_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.gradients.insert(
            id,
            CanvasGradientData {
                kind: GradientKind::Radial {
                    x0,
                    y0,
                    r0,
                    x1,
                    y1,
                    r1,
                },
                stops: Vec::new(),
            },
        );
        id
    };
    let state = CanvasGradientState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_canvas_gradient_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn gradient_add_color_stop(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let offset = args.get(0).number_value(scope).unwrap_or(-1.0);
    if !offset.is_finite() || !(0.0..=1.0).contains(&offset) {
        throw_dom_exception(scope, "IndexSizeError", "addColorStop offset out of [0, 1]");
        return;
    }
    let color_str = args.get(1).to_rust_string_lossy(scope);
    let Some(rgba) = parse_css_color(&color_str) else {
        throw_dom_exception(scope, "SyntaxError", "Invalid color string in addColorStop");
        return;
    };
    if let Some(gid) = with_canvas_gradient_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(g) = reg.0.borrow_mut().gradients.get_mut(&gid) {
            g.stops.push((offset, rgba));
        }
    }
}

fn ctx_create_pattern(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let rep = args.get(1).to_rust_string_lossy(scope);
    let (repeat_x, repeat_y) = match rep.as_str() {
        "" | "repeat" => (true, true),
        "repeat-x" => (true, false),
        "repeat-y" => (false, true),
        "no-repeat" => (false, false),
        _ => {
            throw_dom_exception(scope, "SyntaxError", "Invalid repetition argument");
            return;
        }
    };
    let (w, h, rgba) = if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        if let Some(img_id) = with_image_data_state(scope, obj, |s| s.gc_slot_id) {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            if let Some(rec) = reg.0.borrow().image_data.get(&img_id).cloned() {
                (rec.width, rec.height, rec.data)
            } else {
                (1, 1, vec![0, 0, 0, 0])
            }
        } else {
            (1, 1, vec![0, 0, 0, 0])
        }
    } else {
        (1, 1, vec![0, 0, 0, 0])
    };
    let tmpl = get_graphics_template(scope, "CanvasPattern")
        .unwrap_or_else(|| install_canvas_pattern_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.patterns.insert(
            id,
            CanvasPatternData {
                width: w,
                height: h,
                rgba,
                repeat_x,
                repeat_y,
            },
        );
        id
    };
    let state = CanvasPatternState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_canvas_pattern_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn pattern_set_transform(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

fn ctx_draw_image(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(src_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        return;
    };
    let dx = args.get(1).number_value(scope).unwrap_or(0.0) as i32;
    let dy = args.get(2).number_value(scope).unwrap_or(0.0) as i32;

    let pk = canvas_private_ctx_key(scope);
    let src_data: Option<(u32, u32, Vec<u8>)> = if let Some(ctx_val) =
        src_obj.get_private(scope, pk)
        && let Ok(ctx_obj) = v8::Local::<v8::Object>::try_from(ctx_val)
        && let Some(sid) = ctx_slot_id(scope, ctx_obj)
    {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut r = reg.0.borrow_mut();
        r.canvas2d
            .get_mut(&sid)
            .map(|c| (c.width, c.height, c.snapshot_rgba8()))
    } else if let Some(img_id) = with_image_data_state(scope, src_obj, |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        reg.0
            .borrow()
            .image_data
            .get(&img_id)
            .map(|rec| (rec.width, rec.height, rec.data.clone()))
    } else {
        None
    };

    if let Some((sw, sh, sbytes)) = src_data {
        with_ctx_mut(scope, &args, |c| {
            c.target.ensure_drawing();
            c.sync_vello_into_pixels();
            for row in 0..sh {
                let py = dy + (row as i32);
                if py < 0 || py >= (c.height as i32) {
                    continue;
                }
                for col in 0..sw {
                    let px = dx + (col as i32);
                    if px < 0 || px >= (c.width as i32) {
                        continue;
                    }
                    let sidx = ((row as usize) * (sw as usize) + (col as usize)) * 4;
                    let pixel = [
                        sbytes[sidx],
                        sbytes[sidx + 1],
                        sbytes[sidx + 2],
                        sbytes[sidx + 3],
                    ];
                    c.blend_pixel(px as u32, py as u32, pixel);
                }
            }
        });
    }
}

fn path2d_constructor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Constructor Path2D requires 'new'");
        return;
    }
    let this = args.this();
    let mut initial = Path2DData::default();
    if let Ok(other) = v8::Local::<v8::Object>::try_from(args.get(0))
        && let Some(oid) = with_path2_d_state(scope, other, |s| s.gc_slot_id)
    {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(d) = reg.0.borrow().path2d.get(&oid) {
            initial = d.clone();
        }
    }
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.path2d.insert(id, initial);
        id
    };
    let mut state = Path2DState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = Path2DWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: None,
    };
    allocate_and_wrap::<PATH2_D_GC_TAG, Path2DWrapper>(scope, this, wrapper);
    register_weak_slot(scope, this, slot_id);
    rv.set(this.into());
}

fn with_path2d_mut(
    scope: &mut v8::PinScope<'_, '_>,
    args: &v8::FunctionCallbackArguments,
    f: impl FnOnce(&mut Path2DData),
) {
    if let Some(sid) = with_path2_d_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(p) = reg.0.borrow_mut().path2d.get_mut(&sid) {
            f(p);
        }
    }
}

fn path2d_add_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(other) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        return;
    };
    let Some(oid) = with_path2_d_state(scope, other, |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let segs = reg.0.borrow().path2d.get(&oid).map(|p| p.segments.clone());
    if let Some(s) = segs {
        with_path2d_mut(scope, &args, |p| p.segments.extend(s));
    }
}

fn path2d_close_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    with_path2d_mut(scope, &args, |p| p.close_path());
}

fn path2d_move_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.move_to(x, y));
}

fn path2d_line_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.line_to(x, y));
}

fn path2d_quadratic_curve_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let cpx = args.get(0).number_value(scope).unwrap_or(0.0);
    let cpy = args.get(1).number_value(scope).unwrap_or(0.0);
    let x = args.get(2).number_value(scope).unwrap_or(0.0);
    let y = args.get(3).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.quadratic_curve_to(cpx, cpy, x, y));
}

fn path2d_bezier_curve_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let cp1x = args.get(0).number_value(scope).unwrap_or(0.0);
    let cp1y = args.get(1).number_value(scope).unwrap_or(0.0);
    let cp2x = args.get(2).number_value(scope).unwrap_or(0.0);
    let cp2y = args.get(3).number_value(scope).unwrap_or(0.0);
    let x = args.get(4).number_value(scope).unwrap_or(0.0);
    let y = args.get(5).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| {
        p.bezier_curve_to(cp1x, cp1y, cp2x, cp2y, x, y);
    });
}

fn path2d_arc_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x1 = args.get(0).number_value(scope).unwrap_or(0.0);
    let y1 = args.get(1).number_value(scope).unwrap_or(0.0);
    let x2 = args.get(2).number_value(scope).unwrap_or(0.0);
    let y2 = args.get(3).number_value(scope).unwrap_or(0.0);
    let r = args.get(4).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.arc_to(x1, y1, x2, y2, r));
}

fn path2d_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.rect(x, y, w, h));
}

fn path2d_round_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    with_path2d_mut(scope, &args, |p| p.rect(x, y, w, h));
}

fn path2d_arc(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let r = args.get(2).number_value(scope).unwrap_or(0.0);
    let s = args.get(3).number_value(scope).unwrap_or(0.0);
    let e = args.get(4).number_value(scope).unwrap_or(0.0);
    let ccw = args.get(5).boolean_value(scope);
    with_path2d_mut(scope, &args, |p| p.arc(x, y, r, s, e, ccw));
}

fn path2d_ellipse(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let rx = args.get(2).number_value(scope).unwrap_or(0.0);
    let ry = args.get(3).number_value(scope).unwrap_or(0.0);
    let rot = args.get(4).number_value(scope).unwrap_or(0.0);
    let s = args.get(5).number_value(scope).unwrap_or(0.0);
    let e = args.get(6).number_value(scope).unwrap_or(0.0);
    let ccw = args.get(7).boolean_value(scope);
    with_path2d_mut(scope, &args, |p| p.ellipse(x, y, rx, ry, rot, s, e, ccw));
}

fn image_data_constructor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Constructor ImageData requires 'new'");
        return;
    }
    let this = args.this();
    let (w, h, bytes, color_space) =
        if let Some(raw_bytes) = read_array_buffer_view_bytes(scope, args.get(0)) {
            let sw = args.get(1).uint32_value(scope).unwrap_or(0);
            if sw == 0 || raw_bytes.len() % 4 != 0 || (raw_bytes.len() / 4) % (sw as usize) != 0 {
                throw_dom_exception(scope, "IndexSizeError", "Invalid ImageData data/width");
                return;
            }
            let sh = args
                .get(2)
                .uint32_value(scope)
                .unwrap_or((raw_bytes.len() / 4 / (sw as usize)) as u32);
            let cs = v8::Local::<v8::Object>::try_from(args.get(3))
                .ok()
                .and_then(|o| get_obj_prop_string(scope, o, "colorSpace"))
                .unwrap_or_else(|| "srgb".to_string());
            (sw, sh, raw_bytes, cs)
        } else {
            let sw = args.get(0).uint32_value(scope).unwrap_or(0);
            let sh = args.get(1).uint32_value(scope).unwrap_or(0);
            if sw == 0 || sh == 0 {
                throw_dom_exception(
                    scope,
                    "IndexSizeError",
                    "ImageData width and height must be non-zero",
                );
                return;
            }
            let cs = v8::Local::<v8::Object>::try_from(args.get(2))
                .ok()
                .and_then(|o| get_obj_prop_string(scope, o, "colorSpace"))
                .unwrap_or_else(|| "srgb".to_string());
            (sw, sh, vec![0_u8; (sw as usize) * (sh as usize) * 4], cs)
        };

    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.image_data.insert(
            id,
            ImageDataRecord {
                width: w,
                height: h,
                data: bytes,
                color_space,
            },
        );
        id
    };
    let mut state = ImageDataState {
        gc_slot_id: slot_id,
        width: w,
        height: h,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = ImageDataWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: None,
    };
    allocate_and_wrap::<IMAGE_DATA_GC_TAG, ImageDataWrapper>(scope, this, wrapper);
    register_weak_slot(scope, this, slot_id);
    rv.set(this.into());
}

fn image_data_get_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(w) = with_image_data_state(scope, args.this(), |s| s.width) {
        rv.set(v8::Integer::new_from_unsigned(scope, w).into());
    }
}

fn image_data_get_height(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(h) = with_image_data_state(scope, args.this(), |s| s.height) {
        rv.set(v8::Integer::new_from_unsigned(scope, h).into());
    }
}

fn image_data_get_color_space(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_image_data_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let cs = reg
            .0
            .borrow()
            .image_data
            .get(&sid)
            .map(|r| r.color_space.clone())
            .unwrap_or_else(|| "srgb".to_string());
        rv.set(v8_str(scope, &cs).into());
    }
}

fn image_data_get_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let pk_str = v8_str(scope, "__image_data_u8c__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    if let Some(cached) = this.get_private(scope, pk)
        && !cached.is_undefined()
        && !cached.is_null()
    {
        rv.set(cached);
        return;
    }
    let Some(sid) = with_image_data_state(scope, this, |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let bytes = reg
        .0
        .borrow()
        .image_data
        .get(&sid)
        .map(|r| r.data.clone())
        .unwrap_or_default();
    if let Some(u8_arr) = create_uint8_array_from_slice(scope, &bytes) {
        let ab = u8_arr.buffer(scope).expect("Uint8Array buffer");
        if let Some(u8c) = v8::Uint8ClampedArray::new(scope, ab, 0, bytes.len()) {
            this.set_private(scope, pk, u8c.into());
            rv.set(u8c.into());
        }
    }
}

/// Helper used by Canvas2D tests to inspect the underlying `VelloDrawTarget` state & alignment.
pub fn inspect_canvas2d_vello_state(
    scope: &mut v8::PinScope<'_, '_>,
    ctx_obj: v8::Local<'_, v8::Object>,
) -> Option<(VelloRenderState, u32, usize)> {
    let sid = ctx_slot_id(scope, ctx_obj)?;
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let r = reg.0.borrow();
    r.canvas2d.get(&sid).map(|c| {
        (
            c.vello_state(),
            aligned_bytes_per_row(c.width),
            c.state.clips.len(),
        )
    })
}
