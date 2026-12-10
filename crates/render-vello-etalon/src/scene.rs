use std::collections::BTreeMap;

use anyrender::{ImageRenderer, PaintScene};
use anyrender_vello::VelloScenePainter;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect};
use browser_abi::style::RgbaColor;
use etalon::TextureUsages;
use etalon_context::{BufferRenderer, BufferRendererConfig, EtalonContext};
use kurbo::{Affine, Rect, Vec2};
use peniko::{
    BlendMode as PenikoBlendMode, Color, Compose, Fill, FontData, ImageAlphaType, ImageBrushRef,
    ImageData, ImageQuality, ImageSampler, Mix, StyleRef,
};
use raster_blend_operators::{BlendMode as RasterBlendMode, composite as raster_composite};
use thiserror::Error;
use vello::{AaConfig, AaSupport, RenderParams, Renderer as VelloRenderer, RendererOptions, Scene};

/// Policy governing whether scene rendering uses the Etalon GPU backend or CPU fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RenderBackendPolicy {
    #[default]
    AutoGpuWithCpuFallback,
    CpuOnly,
    GpuOnly,
}

/// Active backend that executed a render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveRenderBackend {
    EtalonGpu,
    VelloCpu,
}

/// Shaped font run passed into [`PaintScene::draw_glyphs`] when rendering [`DisplayItem::GlyphRun`].
#[derive(Clone, Debug)]
pub struct ShapedFontRun {
    pub font: FontData,
    pub font_size: f32,
    pub normalized_coords: Vec<i16>,
    pub glyphs: Vec<anyrender::Glyph>,
}

/// Optional text shaper interface used to convert `DisplayItem::GlyphRun` strings into positioned glyphs.
pub trait GlyphRunShaper {
    fn shape_run(&mut self, text: &str, font_size_px: f32) -> Vec<ShapedFontRun>;
}

/// Output frame produced by [`CompositorRenderer::render_display_list`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub backend: ActiveRenderBackend,
}

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("invalid viewport dimensions ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error(
        "GPU backend requested exclusively but no compatible Etalon adapter/device is available: {0}"
    )]
    GpuUnavailable(String),
    #[error("GPU render execution failed: {0}")]
    GpuRenderFailed(String),
}

/// Converts a `browser_abi::style::RgbaColor` into a `peniko::Color`.
#[inline]
pub fn to_peniko_color(color: RgbaColor) -> Color {
    Color::from_rgba8(color.r, color.g, color.b, color.a)
}

/// Converts a `LayoutRect` into a `kurbo::Rect`.
#[inline]
pub fn to_kurbo_rect(rect: LayoutRect) -> Rect {
    Rect::new(
        f64::from(rect.origin.x),
        f64::from(rect.origin.y),
        f64::from(rect.origin.x + rect.size.width.max(0.0)),
        f64::from(rect.origin.y + rect.size.height.max(0.0)),
    )
}

/// Maps `raster_blend_operators::BlendMode` (16 W3C/PDF blend modes) to `peniko::BlendMode`.
#[inline]
pub fn to_peniko_blend_mode(mode: RasterBlendMode) -> PenikoBlendMode {
    let mix = match mode {
        RasterBlendMode::Normal => Mix::Normal,
        RasterBlendMode::Darken => Mix::Darken,
        RasterBlendMode::Multiply => Mix::Multiply,
        RasterBlendMode::ColorBurn => Mix::ColorBurn,
        RasterBlendMode::Lighten => Mix::Lighten,
        RasterBlendMode::Screen => Mix::Screen,
        RasterBlendMode::ColorDodge => Mix::ColorDodge,
        RasterBlendMode::Overlay => Mix::Overlay,
        RasterBlendMode::SoftLight => Mix::SoftLight,
        RasterBlendMode::HardLight => Mix::HardLight,
        RasterBlendMode::Difference => Mix::Difference,
        RasterBlendMode::Exclusion => Mix::Exclusion,
        RasterBlendMode::Hue => Mix::Hue,
        RasterBlendMode::Saturation => Mix::Saturation,
        RasterBlendMode::Color => Mix::Color,
        RasterBlendMode::Luminosity => Mix::Luminosity,
    };
    PenikoBlendMode::new(mix, Compose::SrcOver)
}

/// Composites a straight-alpha RGBA8 `source` pixel onto `backdrop` using `raster-blend-operators`.
pub fn composite_rgba8_blend(mode: RasterBlendMode, backdrop: [u8; 4], source: [u8; 4]) -> [u8; 4] {
    let norm = |px: [u8; 4]| {
        [
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
            f32::from(px[3]) / 255.0,
        ]
    };
    let out = raster_composite(mode, norm(backdrop), norm(source));
    out.map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8)
}

/// Translates a `browser_abi::layout::DisplayList` into any [`anyrender::PaintScene`].
pub fn paint_display_list<'s>(
    dl: &DisplayList,
    scene: &mut impl PaintScene,
    mut shaper: Option<&mut (dyn GlyphRunShaper + 's)>,
    gpu_layers: Option<&BTreeMap<u64, ImageData>>,
) {
    let viewport_rect = Rect::new(
        0.0,
        0.0,
        f64::from(dl.viewport.width.max(1.0)),
        f64::from(dl.viewport.height.max(1.0)),
    );
    let mut layer_depth: usize = 0;

    for item in &dl.items {
        match item {
            DisplayItem::SolidRect { rect, color } => {
                if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
                    continue;
                }
                scene.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    to_peniko_color(*color),
                    None,
                    &to_kurbo_rect(*rect),
                );
            }
            DisplayItem::Border {
                rect,
                widths,
                color,
            } => {
                if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
                    continue;
                }
                let peniko_color = to_peniko_color(*color);
                let x = f64::from(rect.origin.x);
                let y = f64::from(rect.origin.y);
                let w = f64::from(rect.size.width);
                let h = f64::from(rect.size.height);
                let top = f64::from(widths.top.max(0.0)).min(h);
                let bottom = f64::from(widths.bottom.max(0.0)).min((h - top).max(0.0));
                let left = f64::from(widths.left.max(0.0)).min(w);
                let right = f64::from(widths.right.max(0.0)).min((w - left).max(0.0));
                let mid_h = (h - top - bottom).max(0.0);

                if top > 0.0 {
                    scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        peniko_color,
                        None,
                        &Rect::new(x, y, x + w, y + top),
                    );
                }
                if bottom > 0.0 {
                    scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        peniko_color,
                        None,
                        &Rect::new(x, y + h - bottom, x + w, y + h),
                    );
                }
                if left > 0.0 && mid_h > 0.0 {
                    scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        peniko_color,
                        None,
                        &Rect::new(x, y + top, x + left, y + top + mid_h),
                    );
                }
                if right > 0.0 && mid_h > 0.0 {
                    scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        peniko_color,
                        None,
                        &Rect::new(x + w - right, y + top, x + w, y + top + mid_h),
                    );
                }
            }
            DisplayItem::GlyphRun {
                origin,
                text,
                font_size_px,
                color,
            } => {
                if text.is_empty() || color.a == 0 {
                    continue;
                }
                let brush_color = to_peniko_color(*color);
                let transform = Affine::translate((f64::from(origin.x), f64::from(origin.y)));

                if let Some(shaper_ref) = shaper.as_deref_mut() {
                    let runs = shaper_ref.shape_run(text, *font_size_px);
                    for run in runs {
                        if run.glyphs.is_empty() {
                            continue;
                        }
                        scene.draw_glyphs(
                            &run.font,
                            run.font_size,
                            true,
                            &run.normalized_coords,
                            Vec2::ZERO,
                            StyleRef::Fill(Fill::NonZero),
                            brush_color,
                            1.0,
                            transform,
                            None,
                            run.glyphs.iter().copied(),
                        );
                    }
                } else {
                    // Deterministic fallback bar when no font shaper is attached.
                    let char_count = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
                    let w = f64::from(font_size_px.max(1.0)) * 0.55 * (char_count as f64);
                    let h = f64::from(font_size_px.max(1.0)) * 0.72;
                    scene.fill(
                        Fill::NonZero,
                        transform,
                        brush_color,
                        None,
                        &Rect::new(0.0, -h, w, 0.0),
                    );
                }
            }
            DisplayItem::ClipPush { rect } => {
                scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &to_kurbo_rect(*rect));
                layer_depth += 1;
            }
            DisplayItem::ClipPop | DisplayItem::StackingContextPop => {
                if layer_depth > 0 {
                    scene.pop_layer();
                    layer_depth -= 1;
                }
            }
            DisplayItem::StackingContextPush {
                z_index: _,
                bounds: _,
                opacity,
            } => {
                // Keep viewport bounds so overflow:visible children inside stacking contexts are not clipped.
                scene.push_layer(
                    Fill::NonZero,
                    to_peniko_blend_mode(RasterBlendMode::Normal),
                    opacity.clamp(0.0, 1.0),
                    Affine::IDENTITY,
                    &viewport_rect,
                    None,
                    None,
                );
                layer_depth += 1;
            }
            DisplayItem::GpuCanvasLayer { rect, surface_id } => {
                if rect.size.width <= 0.0 || rect.size.height <= 0.0 {
                    continue;
                }
                if let Some(image) = gpu_layers.and_then(|map| map.get(surface_id)) {
                    let sx = f64::from(rect.size.width) / f64::from(image.width.max(1));
                    let sy = f64::from(rect.size.height) / f64::from(image.height.max(1));
                    let transform =
                        Affine::translate((f64::from(rect.origin.x), f64::from(rect.origin.y)))
                            * Affine::scale_non_uniform(sx, sy);
                    let local_rect =
                        Rect::new(0.0, 0.0, f64::from(image.width), f64::from(image.height));
                    let brush = ImageBrushRef {
                        image,
                        sampler: ImageSampler {
                            x_extend: peniko::Extend::Pad,
                            y_extend: peniko::Extend::Pad,
                            quality: ImageQuality::Medium,
                            alpha: 1.0,
                        },
                    };
                    scene.fill(Fill::NonZero, transform, brush, None, &local_rect);
                } else {
                    scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        Color::from_rgba8(24, 32, 48, 255),
                        None,
                        &to_kurbo_rect(*rect),
                    );
                }
            }
        }
    }

    while layer_depth > 0 {
        scene.pop_layer();
        layer_depth -= 1;
    }
}

/// Translates a `DisplayList` directly into a `vello::Scene` via `anyrender_vello::VelloScenePainter`.
pub fn display_list_to_vello_scene<'s>(
    dl: &DisplayList,
    shaper: Option<&mut (dyn GlyphRunShaper + 's)>,
    gpu_layers: Option<&BTreeMap<u64, ImageData>>,
) -> Scene {
    let mut scene = Scene::new();
    let mut painter = VelloScenePainter::new(&mut scene);
    paint_display_list(dl, &mut painter, shaper, gpu_layers);
    scene
}

struct GpuBackendState {
    buffer_renderer: BufferRenderer,
    vello_renderer: VelloRenderer,
    scene: Scene,
}

/// Compositor rendering `DisplayList`s to premultiplied/unpremultiplied RGBA8 buffers via Etalon GPU
/// (`vector-gpu-render-adapter` + `gpu-device-context`) or deterministic CPU (`vector-cpu-render-adapter`).
pub struct CompositorRenderer {
    policy: RenderBackendPolicy,
    gpu: Option<GpuBackendState>,
    cpu: Option<VelloCpuImageRenderer>,
}

impl CompositorRenderer {
    pub fn new(policy: RenderBackendPolicy) -> Self {
        Self {
            policy,
            gpu: None,
            cpu: None,
        }
    }

    fn ensure_gpu(&mut self, width: u32, height: u32) -> Result<&mut GpuBackendState, RenderError> {
        if let Some(ref mut gpu) = self.gpu {
            let sz = gpu.buffer_renderer.size();
            if sz.width != width || sz.height != height {
                gpu.buffer_renderer.resize(width, height);
            }
            return Ok(self.gpu.as_mut().expect("gpu initialized"));
        }

        let mut context = EtalonContext::new();
        let buffer_renderer =
            pollster::block_on(context.create_buffer_renderer(BufferRendererConfig {
                width,
                height,
                usage: TextureUsages::STORAGE_BINDING,
            }))
            .map_err(|e| RenderError::GpuUnavailable(e.to_string()))?;

        let vello_renderer = VelloRenderer::new(
            buffer_renderer.device(),
            RendererOptions {
                use_cpu: false,
                num_init_threads: None,
                antialiasing_support: AaSupport::area_only(),
                pipeline_cache: None,
            },
        )
        .map_err(|e| RenderError::GpuUnavailable(e.to_string()))?;

        self.gpu = Some(GpuBackendState {
            buffer_renderer,
            vello_renderer,
            scene: Scene::new(),
        });
        Ok(self.gpu.as_mut().expect("gpu initialized"))
    }

    fn render_cpu<'s>(
        &mut self,
        dl: &DisplayList,
        width: u32,
        height: u32,
        shaper: Option<&mut (dyn GlyphRunShaper + 's)>,
        gpu_layers: Option<&BTreeMap<u64, ImageData>>,
    ) -> Vec<u8> {
        let cpu = self
            .cpu
            .get_or_insert_with(|| VelloCpuImageRenderer::new(width, height));
        cpu.resize(width, height);
        cpu.reset();
        let mut out = Vec::new();
        cpu.render_to_vec(
            |painter| {
                paint_display_list(dl, painter, shaper, gpu_layers);
            },
            &mut out,
        );
        unpremultiply_rgba8(&mut out);
        out
    }

    /// Renders `dl` into straight-alpha RGBA8 bytes according to the configured [`RenderBackendPolicy`].
    pub fn render_display_list<'s>(
        &mut self,
        dl: &DisplayList,
        mut shaper: Option<&mut (dyn GlyphRunShaper + 's)>,
        gpu_layers: Option<&BTreeMap<u64, ImageData>>,
    ) -> Result<RenderedFrame, RenderError> {
        let width = dl.viewport.width.ceil().max(1.0) as u32;
        let height = dl.viewport.height.ceil().max(1.0) as u32;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }

        match self.policy {
            RenderBackendPolicy::CpuOnly => {
                let rgba = self.render_cpu(dl, width, height, shaper, gpu_layers);
                Ok(RenderedFrame {
                    width,
                    height,
                    rgba,
                    backend: ActiveRenderBackend::VelloCpu,
                })
            }
            RenderBackendPolicy::GpuOnly => {
                let gpu = self.ensure_gpu(width, height)?;
                gpu.scene.reset();
                {
                    let mut painter = VelloScenePainter::new(&mut gpu.scene);
                    paint_display_list(dl, &mut painter, shaper, gpu_layers);
                }
                let size = gpu.buffer_renderer.size();
                gpu.vello_renderer
                    .render_to_texture(
                        gpu.buffer_renderer.device(),
                        gpu.buffer_renderer.queue(),
                        &gpu.scene,
                        &gpu.buffer_renderer.target_texture_view(),
                        &RenderParams {
                            base_color: Color::TRANSPARENT,
                            width: size.width,
                            height: size.height,
                            antialiasing_method: AaConfig::Area,
                        },
                    )
                    .map_err(|e| RenderError::GpuRenderFailed(e.to_string()))?;
                let mut rgba = vec![0_u8; (size.width * size.height * 4) as usize];
                gpu.buffer_renderer.copy_texture_to_buffer(&mut rgba);
                Ok(RenderedFrame {
                    width,
                    height,
                    rgba,
                    backend: ActiveRenderBackend::EtalonGpu,
                })
            }
            RenderBackendPolicy::AutoGpuWithCpuFallback => {
                if let Ok(gpu) = self.ensure_gpu(width, height) {
                    gpu.scene.reset();
                    {
                        let mut painter = VelloScenePainter::new(&mut gpu.scene);
                        paint_display_list(dl, &mut painter, shaper.as_deref_mut(), gpu_layers);
                    }
                    let size = gpu.buffer_renderer.size();
                    if gpu
                        .vello_renderer
                        .render_to_texture(
                            gpu.buffer_renderer.device(),
                            gpu.buffer_renderer.queue(),
                            &gpu.scene,
                            &gpu.buffer_renderer.target_texture_view(),
                            &RenderParams {
                                base_color: Color::TRANSPARENT,
                                width: size.width,
                                height: size.height,
                                antialiasing_method: AaConfig::Area,
                            },
                        )
                        .is_ok()
                    {
                        let mut rgba = vec![0_u8; (size.width * size.height * 4) as usize];
                        gpu.buffer_renderer.copy_texture_to_buffer(&mut rgba);
                        return Ok(RenderedFrame {
                            width,
                            height,
                            rgba,
                            backend: ActiveRenderBackend::EtalonGpu,
                        });
                    }
                }
                let rgba = self.render_cpu(dl, width, height, shaper, gpu_layers);
                Ok(RenderedFrame {
                    width,
                    height,
                    rgba,
                    backend: ActiveRenderBackend::VelloCpu,
                })
            }
        }
    }
}

/// Converts premultiplied RGBA8 pixels (from `vello_cpu`) into straight-alpha RGBA8.
pub fn unpremultiply_rgba8(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a > 0 && a < 255 {
            let af = f32::from(a) / 255.0;
            px[0] = (f32::from(px[0]) / af).round().clamp(0.0, 255.0) as u8;
            px[1] = (f32::from(px[1]) / af).round().clamp(0.0, 255.0) as u8;
            px[2] = (f32::from(px[2]) / af).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Builds a `peniko::ImageData` from straight-alpha RGBA8 pixels.
pub fn rgba8_to_image_data(width: u32, height: u32, rgba: Vec<u8>) -> ImageData {
    ImageData {
        data: peniko::Blob::from(rgba),
        format: peniko::ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, LayoutPoint, LayoutSize};

    fn pixel_at(frame: &RenderedFrame, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * frame.width + x) * 4) as usize;
        [
            frame.rgba[idx],
            frame.rgba[idx + 1],
            frame.rgba[idx + 2],
            frame.rgba[idx + 3],
        ]
    }

    #[test]
    fn renders_rects_borders_opacity_and_clips() {
        let dl = DisplayList {
            viewport: LayoutSize {
                width: 100.0,
                height: 80.0,
            },
            items: vec![
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(0.0, 0.0, 100.0, 80.0),
                    color: RgbaColor::WHITE,
                },
                DisplayItem::Border {
                    rect: LayoutRect::new(10.0, 10.0, 40.0, 30.0),
                    widths: BoxEdges {
                        top: 4.0,
                        right: 4.0,
                        bottom: 4.0,
                        left: 4.0,
                    },
                    color: RgbaColor::new(200, 20, 20, 255),
                },
                DisplayItem::ClipPush {
                    rect: LayoutRect::new(60.0, 10.0, 20.0, 20.0),
                },
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(50.0, 0.0, 50.0, 50.0),
                    color: RgbaColor::new(10, 40, 220, 255),
                },
                DisplayItem::ClipPop,
                DisplayItem::StackingContextPush {
                    z_index: 1,
                    bounds: LayoutRect::new(10.0, 50.0, 30.0, 20.0),
                    opacity: 0.5,
                },
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(10.0, 50.0, 30.0, 20.0),
                    color: RgbaColor::new(0, 0, 0, 255),
                },
                DisplayItem::StackingContextPop,
            ],
        };

        let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
        let frame = compositor.render_display_list(&dl, None, None).unwrap();
        assert_eq!(frame.width, 100);
        assert_eq!(frame.height, 80);
        assert_eq!(frame.rgba.len(), 100 * 80 * 4);

        // Background is white
        assert_eq!(pixel_at(&frame, 2, 2), [255, 255, 255, 255]);
        // Red border edge at (12, 12)
        let border_px = pixel_at(&frame, 12, 12);
        assert!(border_px[0] > 180 && border_px[1] < 40);
        // Inside border hollow center at (25, 25) remains white
        assert_eq!(pixel_at(&frame, 25, 25), [255, 255, 255, 255]);
        // Inside clip at (70, 20) is blue; outside clip at (55, 20) stays white
        let inside_clip = pixel_at(&frame, 70, 20);
        assert!(inside_clip[2] > 200 && inside_clip[0] < 30);
        assert_eq!(pixel_at(&frame, 55, 20), [255, 255, 255, 255]);
        // 50% opacity black over white is ~128 gray
        let semi_px = pixel_at(&frame, 20, 60);
        assert!((110..=145).contains(&semi_px[0]), "got {:?}", semi_px);
    }

    #[test]
    fn blend_modes_and_gpu_canvas_layer_render() {
        let blended = composite_rgba8_blend(
            RasterBlendMode::Multiply,
            [255, 128, 64, 255],
            [128, 255, 128, 255],
        );
        assert_eq!(blended[3], 255);
        assert!(blended[0] < 140 && blended[1] <= 130);

        let mut layers = BTreeMap::new();
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            pixels.extend_from_slice(&[0, 200, 100, 255]);
        }
        layers.insert(42_u64, rgba8_to_image_data(4, 4, pixels));

        let dl = DisplayList {
            viewport: LayoutSize {
                width: 20.0,
                height: 20.0,
            },
            items: vec![
                DisplayItem::GpuCanvasLayer {
                    rect: LayoutRect::new(2.0, 2.0, 10.0, 10.0),
                    surface_id: 42,
                },
                DisplayItem::GlyphRun {
                    origin: LayoutPoint { x: 2.0, y: 18.0 },
                    text: "Hi".to_string(),
                    font_size_px: 12.0,
                    color: RgbaColor::BLACK,
                },
            ],
        };

        let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
        let frame = compositor
            .render_display_list(&dl, None, Some(&layers))
            .unwrap();
        let gpu_px = pixel_at(&frame, 6, 6);
        assert!(gpu_px[1] > 180 && gpu_px[2] > 80);
    }
}
