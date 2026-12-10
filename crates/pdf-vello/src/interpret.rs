use std::sync::Arc;

use browser_abi::layout::{
    BoxEdges, DisplayItem, DisplayList, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::style::RgbaColor;
use hayro_interpret::font::{Glyph, GlyphRun};
use hayro_interpret::hayro_cmap::BfString;
use hayro_interpret::hayro_syntax::Pdf;
use hayro_interpret::util::Float64Ext;
use hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, FillRule, Image, ImageData,
    ImageDrawProps, InterpreterCache, InterpreterSettings, Paint, SoftMask, interpret_page,
};
use kurbo::{Affine, BezPath, PathEl, Rect, Shape, Stroke};
use peniko::{
    BlendMode as PenikoBlendMode, Blob, Color, Compose, Extend, Fill, ImageAlphaType,
    ImageBrushRef, ImageData as PenikoImageData, ImageFormat, ImageQuality, ImageSampler, Mix,
};
use thiserror::Error;
use vello::Scene;

/// Fail-closed limits for PDF interpretation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdfInterpretLimits {
    pub max_pages: usize,
    pub max_recursion_depth: u32,
    pub max_image_bytes: usize,
}

impl Default for PdfInterpretLimits {
    fn default() -> Self {
        Self {
            max_pages: 256,
            max_recursion_depth: 32,
            max_image_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Error)]
pub enum PdfInterpretError {
    #[error("failed to parse PDF: {0}")]
    Parse(String),
    #[error("PDF page count {count} exceeds limit {limit}")]
    TooManyPages { count: usize, limit: usize },
    #[error("page index {index} out of range (total pages: {total})")]
    PageOutOfRange { index: usize, total: usize },
    #[error("PDF transparency/clip nesting depth exceeded {limit}")]
    RecursionLimit { limit: u32 },
}

/// Result of interpreting a single PDF page into both a [`vello::Scene`] and a [`DisplayList`].
pub struct PdfPageScene {
    pub width: f32,
    pub height: f32,
    pub vello_scene: Scene,
    pub display_list: DisplayList,
}

/// `hayro_interpret::Device` implementation converting PDF drawing instructions into
/// `vello::Scene` AND `browser_abi::layout::DisplayList`.
pub struct PdfVectorInterpreter {
    limits: PdfInterpretLimits,
    scene: Scene,
    items: Vec<DisplayItem>,
    clip_depth: u32,
    group_depth: u32,
    failed_limit: Option<PdfInterpretError>,
}

impl PdfVectorInterpreter {
    pub fn new(limits: PdfInterpretLimits) -> Self {
        Self {
            limits,
            scene: Scene::new(),
            items: Vec::new(),
            clip_depth: 0,
            group_depth: 0,
            failed_limit: None,
        }
    }

    fn to_peniko_fill(rule: FillRule) -> Fill {
        match rule {
            FillRule::NonZero => Fill::NonZero,
            FillRule::EvenOdd => Fill::EvenOdd,
        }
    }

    fn to_peniko_blend(mode: BlendMode) -> PenikoBlendMode {
        let mix = match mode {
            BlendMode::Normal => Mix::Normal,
            BlendMode::Multiply => Mix::Multiply,
            BlendMode::Screen => Mix::Screen,
            BlendMode::Overlay => Mix::Overlay,
            BlendMode::Darken => Mix::Darken,
            BlendMode::Lighten => Mix::Lighten,
            BlendMode::ColorDodge => Mix::ColorDodge,
            BlendMode::ColorBurn => Mix::ColorBurn,
            BlendMode::HardLight => Mix::HardLight,
            BlendMode::SoftLight => Mix::SoftLight,
            BlendMode::Difference => Mix::Difference,
            BlendMode::Exclusion => Mix::Exclusion,
            BlendMode::Hue => Mix::Hue,
            BlendMode::Saturation => Mix::Saturation,
            BlendMode::Color => Mix::Color,
            BlendMode::Luminosity => Mix::Luminosity,
        };
        PenikoBlendMode::new(mix, Compose::SrcOver)
    }

    fn paint_to_rgba8(paint: &Paint<'_>) -> RgbaColor {
        match paint {
            Paint::Color(c) => {
                let [r, g, b, a] = c.to_rgba().to_rgba8();
                RgbaColor::new(r, g, b, a)
            }
            Paint::Pattern(_) => RgbaColor::new(0, 0, 0, 255),
        }
    }

    fn color_to_peniko(c: RgbaColor) -> Color {
        Color::from_rgba8(c.r, c.g, c.b, c.a)
    }

    fn try_axis_aligned_rect(path: &BezPath, transform: Affine) -> Option<LayoutRect> {
        let transformed = transform * path;
        let bbox = transformed.bounding_box();
        if bbox.width() <= 0.0 || bbox.height() <= 0.0 {
            return None;
        }
        // Check if path elements form an axis-aligned rectangle (MoveTo, 3x LineTo, ClosePath).
        let els = transformed.elements();
        let is_rect = matches!(
            els,
            [
                PathEl::MoveTo(_),
                PathEl::LineTo(_),
                PathEl::LineTo(_),
                PathEl::LineTo(_),
                PathEl::ClosePath
            ] | [
                PathEl::MoveTo(_),
                PathEl::LineTo(_),
                PathEl::LineTo(_),
                PathEl::LineTo(_),
                PathEl::LineTo(_),
                PathEl::ClosePath
            ]
        );
        if is_rect {
            Some(LayoutRect::new(
                bbox.x0 as f32,
                bbox.y0 as f32,
                bbox.width() as f32,
                bbox.height() as f32,
            ))
        } else {
            None
        }
    }

    fn emit_path(&mut self, path: &BezPath, props: &DrawProps<'_>, draw_mode: &DrawMode) {
        if self.failed_limit.is_some() {
            return;
        }
        let rgba = Self::paint_to_rgba8(&props.paint);
        let peniko_color = Self::color_to_peniko(rgba);

        match draw_mode {
            DrawMode::Invisible => {}
            DrawMode::Fill(rule) => {
                self.scene.fill(
                    Self::to_peniko_fill(*rule),
                    props.transform,
                    peniko_color,
                    None,
                    path,
                );
                if let Some(rect) = Self::try_axis_aligned_rect(path, props.transform) {
                    self.items
                        .push(DisplayItem::SolidRect { rect, color: rgba });
                }
            }
            DrawMode::Stroke(stroke_props) => {
                let stroke = Stroke::new(f64::from(stroke_props.line_width))
                    .with_caps(stroke_props.line_cap)
                    .with_join(stroke_props.line_join)
                    .with_miter_limit(f64::from(stroke_props.miter_limit));
                self.scene
                    .stroke(&stroke, props.transform, peniko_color, None, path);
                if let Some(rect) = Self::try_axis_aligned_rect(path, props.transform) {
                    let w = stroke_props.line_width.max(0.0);
                    self.items.push(DisplayItem::Border {
                        rect,
                        widths: BoxEdges {
                            top: w,
                            right: w,
                            bottom: w,
                            left: w,
                        },
                        color: rgba,
                    });
                }
            }
            DrawMode::FillAndStroke(rule, stroke_props) => {
                self.scene.fill(
                    Self::to_peniko_fill(*rule),
                    props.transform,
                    peniko_color,
                    None,
                    path,
                );
                let stroke = Stroke::new(f64::from(stroke_props.line_width))
                    .with_caps(stroke_props.line_cap)
                    .with_join(stroke_props.line_join)
                    .with_miter_limit(f64::from(stroke_props.miter_limit));
                self.scene
                    .stroke(&stroke, props.transform, peniko_color, None, path);
                if let Some(rect) = Self::try_axis_aligned_rect(path, props.transform) {
                    self.items
                        .push(DisplayItem::SolidRect { rect, color: rgba });
                }
            }
        }
    }
}

impl<'a> Device<'a> for PdfVectorInterpreter {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode) {
        self.emit_path(path, &props, draw_mode);
    }

    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, draw_mode: &DrawMode) {
        let path = rect.to_path(0.1);
        self.emit_path(&path, &props, draw_mode);
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        if self.failed_limit.is_some() {
            return;
        }
        self.clip_depth += 1;
        if self.clip_depth > self.limits.max_recursion_depth {
            self.failed_limit = Some(PdfInterpretError::RecursionLimit {
                limit: self.limits.max_recursion_depth,
            });
            return;
        }
        self.scene.push_clip_layer(
            Self::to_peniko_fill(clip_path.fill),
            Affine::IDENTITY,
            &clip_path.path,
        );
        let bbox = clip_path.path.bounding_box();
        self.items.push(DisplayItem::ClipPush {
            rect: LayoutRect::new(
                bbox.x0 as f32,
                bbox.y0 as f32,
                bbox.width().max(0.0) as f32,
                bbox.height().max(0.0) as f32,
            ),
        });
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        _mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        _isolated: bool,
        _knockout: bool,
    ) {
        if self.failed_limit.is_some() {
            return;
        }
        self.group_depth += 1;
        if self.group_depth > self.limits.max_recursion_depth {
            self.failed_limit = Some(PdfInterpretError::RecursionLimit {
                limit: self.limits.max_recursion_depth,
            });
            return;
        }
        let bounds = Rect::new(0.0, 0.0, 4096.0, 4096.0);
        self.scene.push_layer(
            Fill::NonZero,
            Self::to_peniko_blend(blend_mode),
            opacity.clamp(0.0, 1.0),
            Affine::IDENTITY,
            &bounds,
        );
        self.items.push(DisplayItem::StackingContextPush {
            z_index: 0,
            bounds: LayoutRect::new(0.0, 0.0, 4096.0, 4096.0),
            opacity: opacity.clamp(0.0, 1.0),
        });
    }

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        if self.failed_limit.is_some() || matches!(draw_mode, DrawMode::Invisible) {
            return;
        }
        let rgba = Self::paint_to_rgba8(&props.paint);
        let peniko_color = Self::color_to_peniko(rgba);
        let mut extracted_text = String::new();
        let mut first_origin: Option<LayoutPoint> = None;
        let mut est_font_size = 12.0_f32;

        for pos_glyph in glyph_run.glyphs() {
            let full_tf = props.transform * pos_glyph.transform();
            let coeffs = full_tf.as_coeffs();
            if first_origin.is_none() {
                first_origin = Some(LayoutPoint {
                    x: coeffs[4] as f32,
                    y: coeffs[5] as f32,
                });
                let scale_y = (coeffs[2] * coeffs[2] + coeffs[3] * coeffs[3]).sqrt();
                if scale_y > 0.1 {
                    est_font_size = (scale_y * 1000.0).clamp(1.0, 512.0) as f32;
                }
            }
            if let Some(uni) = pos_glyph.as_unicode() {
                match uni {
                    BfString::Char(c) => extracted_text.push(c),
                    BfString::String(s) => extracted_text.push_str(&s),
                }
            }
            match &**pos_glyph {
                Glyph::Outline(outline) => {
                    let path = outline.outline();
                    if !path.is_empty() {
                        match draw_mode {
                            DrawMode::Fill(rule) => {
                                self.scene.fill(
                                    Self::to_peniko_fill(*rule),
                                    full_tf,
                                    peniko_color,
                                    None,
                                    &path,
                                );
                            }
                            DrawMode::Stroke(sp) => {
                                let stroke = Stroke::new(f64::from(sp.line_width));
                                self.scene
                                    .stroke(&stroke, full_tf, peniko_color, None, &path);
                            }
                            DrawMode::FillAndStroke(rule, sp) => {
                                self.scene.fill(
                                    Self::to_peniko_fill(*rule),
                                    full_tf,
                                    peniko_color,
                                    None,
                                    &path,
                                );
                                let stroke = Stroke::new(f64::from(sp.line_width));
                                self.scene
                                    .stroke(&stroke, full_tf, peniko_color, None, &path);
                            }
                            DrawMode::Invisible => {}
                        }
                    }
                }
                Glyph::Type3(t3) => {
                    t3.interpret(self, props.transform, pos_glyph.transform(), &props.paint);
                }
            }
        }

        if !extracted_text.is_empty()
            && let Some(origin) = first_origin
        {
            self.items.push(DisplayItem::GlyphRun {
                origin,
                text: extracted_text,
                font_size_px: est_font_size,
                color: rgba,
            });
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        if self.failed_limit.is_some() {
            return;
        }
        let max_bytes = self.limits.max_image_bytes;
        match image {
            Image::Raster(raster) => {
                raster.with_rgba(
                    |img_data, alpha| {
                        let (w, h) = (img_data.width(), img_data.height());
                        let rgba_len = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                        if w == 0 || h == 0 || rgba_len > max_bytes {
                            return;
                        }
                        let mut rgba = Vec::with_capacity(rgba_len);
                        match img_data {
                            ImageData::Rgb(rgb) => {
                                for (idx, px) in rgb.data.as_chunks::<3>().0.iter().enumerate() {
                                    let a = alpha
                                        .as_ref()
                                        .and_then(|al| al.data.get(idx).copied())
                                        .unwrap_or(255);
                                    rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
                                }
                            }
                            ImageData::Luma(luma) => {
                                for (idx, &g) in luma.data.iter().enumerate() {
                                    let a = alpha
                                        .as_ref()
                                        .and_then(|al| al.data.get(idx).copied())
                                        .unwrap_or(255);
                                    rgba.extend_from_slice(&[g, g, g, a]);
                                }
                            }
                        }
                        if rgba.len() == rgba_len {
                            let peniko_img = PenikoImageData {
                                data: Blob::from(rgba),
                                format: ImageFormat::Rgba8,
                                alpha_type: ImageAlphaType::Alpha,
                                width: w,
                                height: h,
                            };
                            let brush = ImageBrushRef {
                                image: &peniko_img,
                                sampler: ImageSampler {
                                    x_extend: Extend::Pad,
                                    y_extend: Extend::Pad,
                                    quality: ImageQuality::Medium,
                                    alpha: 1.0,
                                },
                            };
                            self.scene.draw_image(brush, props.transform);
                        }
                    },
                    None,
                );
            }
            Image::Stencil(stencil) => {
                stencil.with_stencil(
                    |luma, paint| {
                        let (w, h) = (luma.width, luma.height);
                        let rgba_len = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                        if w == 0 || h == 0 || rgba_len > max_bytes {
                            return;
                        }
                        let c = Self::paint_to_rgba8(paint);
                        let mut rgba = Vec::with_capacity(rgba_len);
                        for &mask in &luma.data {
                            let a = ((u16::from(c.a) * u16::from(mask)) / 255) as u8;
                            rgba.extend_from_slice(&[c.r, c.g, c.b, a]);
                        }
                        let peniko_img = PenikoImageData {
                            data: Blob::from(rgba),
                            format: ImageFormat::Rgba8,
                            alpha_type: ImageAlphaType::Alpha,
                            width: w,
                            height: h,
                        };
                        let brush = ImageBrushRef {
                            image: &peniko_img,
                            sampler: ImageSampler {
                                x_extend: Extend::Pad,
                                y_extend: Extend::Pad,
                                quality: ImageQuality::Medium,
                                alpha: 1.0,
                            },
                        };
                        self.scene.draw_image(brush, props.transform);
                    },
                    None,
                );
            }
        }
    }

    fn pop_clip(&mut self) {
        if self.clip_depth > 0 {
            self.clip_depth -= 1;
            if self.failed_limit.is_none() {
                self.scene.pop_layer();
                self.items.push(DisplayItem::ClipPop);
            }
        }
    }

    fn pop_transparency_group(&mut self) {
        if self.group_depth > 0 {
            self.group_depth -= 1;
            if self.failed_limit.is_none() {
                self.scene.pop_layer();
                self.items.push(DisplayItem::StackingContextPop);
            }
        }
    }
}

/// Interprets page `page_index` of `pdf_bytes` into a [`PdfPageScene`] (`vello::Scene` + `DisplayList`).
pub fn interpret_pdf_page(
    pdf_bytes: &[u8],
    page_index: usize,
    limits: PdfInterpretLimits,
) -> Result<PdfPageScene, PdfInterpretError> {
    let data = Arc::new(pdf_bytes.to_vec());
    let pdf = Pdf::new(data).map_err(|e| PdfInterpretError::Parse(e.to_string()))?;
    let pages = pdf.pages();
    if pages.len() > limits.max_pages {
        return Err(PdfInterpretError::TooManyPages {
            count: pages.len(),
            limit: limits.max_pages,
        });
    }
    let page = pages
        .get(page_index)
        .ok_or(PdfInterpretError::PageOutOfRange {
            index: page_index,
            total: pages.len(),
        })?;

    let (width, height) = page.render_dimensions();
    let initial_transform = Affine::new(page.initial_transform(true).as_coeffs());
    let bbox = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));

    let settings = InterpreterSettings::default();
    let cache = InterpreterCache::new();
    let mut context = Context::new(initial_transform, bbox, &cache, page.xref(), settings);
    let mut device = PdfVectorInterpreter::new(limits);
    interpret_page(page, &mut context, &mut device);

    if let Some(err) = device.failed_limit {
        return Err(err);
    }

    while device.clip_depth > 0 {
        device.pop_clip();
    }
    while device.group_depth > 0 {
        device.pop_transparency_group();
    }

    let _ = f64::from(width).is_nearly_zero();

    Ok(PdfPageScene {
        width,
        height,
        vello_scene: device.scene,
        display_list: DisplayList {
            items: device.items,
            viewport: LayoutSize { width, height },
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_pdf_and_out_of_range_page() {
        assert!(matches!(
            interpret_pdf_page(b"not-a-pdf", 0, PdfInterpretLimits::default()),
            Err(PdfInterpretError::Parse(_))
        ));

        let dl = DisplayList {
            viewport: LayoutSize {
                width: 100.0,
                height: 100.0,
            },
            items: vec![],
        };
        let pdf = crate::writer::DisplayListPdfWriter::write_display_list(
            &dl,
            &crate::writer::PdfPrintOptions::default(),
        );
        assert!(matches!(
            interpret_pdf_page(&pdf, 5, PdfInterpretLimits::default()),
            Err(PdfInterpretError::PageOutOfRange { index: 5, total: 1 })
        ));
    }
}
