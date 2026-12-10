use anyrender::{ImageRenderer, PaintScene, Scene as AnyScene};
use anyrender_vello::VelloScenePainter;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use browser_abi::gpu::VelloRenderState;
use etalon::COPY_BYTES_PER_ROW_ALIGNMENT;
use kurbo::{Affine, BezPath, Rect, Shape, Stroke};
use peniko::{
    BlendMode, Color, Compose, Fill, ImageBrushRef, ImageData, ImageQuality, ImageSampler, Mix,
};
use vello::{AaConfig, RenderParams, Renderer as VelloRenderer, Scene as VelloScene};

use crate::scene::{rgba8_to_image_data, unpremultiply_rgba8};

/// Computes byte stride aligned to `etalon::COPY_BYTES_PER_ROW_ALIGNMENT` (256 bytes).
#[inline]
pub const fn aligned_bytes_per_row(width: u32) -> u32 {
    let raw = width.saturating_mul(4);
    let align = COPY_BYTES_PER_ROW_ALIGNMENT;
    let rem = raw % align;
    if rem == 0 {
        raw
    } else {
        raw.saturating_add(align - rem)
    }
}

#[derive(Clone, Debug)]
struct ClipEntry {
    fill: Fill,
    transform: Affine,
    path: BezPath,
}

/// Vello 2D Canvas Target implementing the 3-state machine (`Drawing`, `RenderedToTexture`,
/// `RenderedToBuffer`) with clip-stack preservation, `clear_rect` fast-path, and
/// `COPY_BYTES_PER_ROW_ALIGNMENT` readback (Spec 01 §7.2).
pub struct VelloDrawTarget {
    width: u32,
    height: u32,
    state: VelloRenderState,
    scene: AnyScene,
    clips: Vec<ClipEntry>,
    cpu_renderer: VelloCpuImageRenderer,
    last_rgba8: Vec<u8>,
    override_image: Option<ImageData>,
    gpu_renderer: Option<VelloRenderer>,
    gpu_override_handle: Option<ImageData>,
}

impl VelloDrawTarget {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            state: VelloRenderState::Drawing,
            scene: AnyScene::new(),
            clips: Vec::new(),
            cpu_renderer: VelloCpuImageRenderer::new(w, h),
            last_rgba8: vec![0_u8; (w as usize) * (h as usize) * 4],
            override_image: None,
            gpu_renderer: None,
            gpu_override_handle: None,
        }
    }

    /// Returns the excluded GL backends flag per Spec 01 §7.2 (`Backends::from_env() - Backends::GL`).
    pub fn preferred_etalon_backends() -> etalon::Backends {
        etalon::Backends::from_env().unwrap_or(etalon::Backends::all()) - etalon::Backends::GL
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn state(&self) -> VelloRenderState {
        self.state
    }

    pub fn clip_depth(&self) -> usize {
        self.clips.len()
    }

    /// Ensures the target is in [`VelloRenderState::Drawing`].
    ///
    /// If transitioning from `RenderedToTexture` or `RenderedToBuffer`, resets the scene,
    /// draws the prior rendered `override_image` unclipped as background, re-pushes active
    /// clip layers, and enters `Drawing`.
    pub fn ensure_drawing(&mut self) {
        if self.state == VelloRenderState::Drawing {
            return;
        }
        self.scene.reset();
        if let Some(ref img) = self.override_image {
            let rect = Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height));
            let brush = ImageBrushRef {
                image: img,
                sampler: ImageSampler {
                    x_extend: peniko::Extend::Pad,
                    y_extend: peniko::Extend::Pad,
                    quality: ImageQuality::Low,
                    alpha: 1.0,
                },
            };
            self.scene
                .fill(Fill::NonZero, Affine::IDENTITY, brush, None, &rect);
        }
        for clip in &self.clips {
            self.scene
                .push_clip_layer(clip.fill, clip.transform, &clip.path);
        }
        self.state = VelloRenderState::Drawing;
    }

    pub fn push_clip(&mut self, fill: Fill, transform: Affine, shape: &impl Shape) {
        self.ensure_drawing();
        let path = shape.into_path(0.1);
        self.scene.push_clip_layer(fill, transform, &path);
        self.clips.push(ClipEntry {
            fill,
            transform,
            path,
        });
    }

    pub fn pop_clip(&mut self) {
        if !self.clips.is_empty() {
            self.ensure_drawing();
            self.scene.pop_layer();
            self.clips.pop();
        }
    }

    pub fn fill_rect(&mut self, rect: Rect, color: Color) {
        self.ensure_drawing();
        self.scene
            .fill(Fill::NonZero, Affine::IDENTITY, color, None, &rect);
    }

    pub fn stroke_path(
        &mut self,
        style: &Stroke,
        transform: Affine,
        color: Color,
        shape: &impl Shape,
    ) {
        self.ensure_drawing();
        self.scene.stroke(style, transform, color, None, shape);
    }

    pub fn fill_path(&mut self, fill: Fill, transform: Affine, color: Color, path: &BezPath) {
        self.ensure_drawing();
        self.scene.fill(fill, transform, color, None, path);
    }

    /// Clears `rect`; if unclipped and covering the full viewport, resets the scene without
    /// replaying the prior background (Spec 01 §7.2 fast-path).
    pub fn clear_rect(&mut self, rect: Rect) {
        let covers_viewport = self.clips.is_empty()
            && rect.x0 <= 0.0
            && rect.y0 <= 0.0
            && rect.x1 >= f64::from(self.width)
            && rect.y1 >= f64::from(self.height);

        if covers_viewport {
            self.scene.reset();
            self.clips.clear();
            self.last_rgba8.fill(0);
            self.override_image = None;
            self.state = VelloRenderState::Drawing;
            return;
        }

        self.ensure_drawing();
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::new(Mix::Normal, Compose::Clear),
            1.0,
            Affine::IDENTITY,
            &rect,
            None,
            None,
        );
        self.scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::TRANSPARENT,
            None,
            &rect,
        );
        self.scene.pop_layer();
    }

    /// Materializes the pending `anyrender::Scene` into a `vello::Scene` for GPU execution.
    pub fn to_vello_scene(&self) -> VelloScene {
        let mut vscene = VelloScene::new();
        let mut painter = VelloScenePainter::new(&mut vscene);
        painter.append_scene(self.scene.clone(), Affine::IDENTITY);
        for _ in 0..self.clips.len() {
            painter.pop_layer();
        }
        vscene
    }

    /// Executes rendering into the backing texture/surface (`Drawing -> RenderedToTexture`),
    /// resets the pending scene, and re-pushes the active clip stack.
    pub fn render_to_texture(&mut self) {
        if self.state == VelloRenderState::RenderedToTexture {
            return;
        }
        let w = self.width;
        let h = self.height;
        let clip_depth = self.clips.len();
        let mut frame = Vec::new();
        self.cpu_renderer.resize(w, h);
        self.cpu_renderer.reset();
        self.cpu_renderer.render_to_vec(
            |painter| {
                painter.append_scene(self.scene.clone(), Affine::IDENTITY);
                for _ in 0..clip_depth {
                    painter.pop_layer();
                }
            },
            &mut frame,
        );
        unpremultiply_rgba8(&mut frame);
        self.last_rgba8 = frame.clone();
        self.override_image = Some(rgba8_to_image_data(w, h, frame));

        // Reset scene and re-push active clip stack per Spec 01 §7.2.
        self.scene.reset();
        for clip in &self.clips {
            self.scene
                .push_clip_layer(clip.fill, clip.transform, &clip.path);
        }
        self.state = VelloRenderState::RenderedToTexture;
    }

    /// Copies the rendered texture into the `COPY_BYTES_PER_ROW_ALIGNMENT`-aligned staging buffer
    /// (`RenderedToTexture -> RenderedToBuffer`).
    pub fn render_to_buffer(&mut self) -> Vec<u8> {
        if self.state == VelloRenderState::Drawing {
            self.render_to_texture();
        }
        let stride = aligned_bytes_per_row(self.width) as usize;
        let row_bytes = (self.width as usize) * 4;
        let mut aligned = vec![0_u8; stride * (self.height as usize)];
        for (row, src) in self.last_rgba8.chunks_exact(row_bytes).enumerate() {
            let dst_start = row * stride;
            aligned[dst_start..dst_start + row_bytes].copy_from_slice(src);
        }
        self.state = VelloRenderState::RenderedToBuffer;
        aligned
    }

    /// Returns unpremultiplied RGBA8 snapshot bytes (`width * height * 4`).
    pub fn snapshot(&mut self) -> Vec<u8> {
        let aligned = self.render_to_buffer();
        let stride = aligned_bytes_per_row(self.width) as usize;
        let row_bytes = (self.width as usize) * 4;
        let mut tight = Vec::with_capacity(row_bytes * (self.height as usize));
        for row in 0..(self.height as usize) {
            let start = row * stride;
            tight.extend_from_slice(&aligned[start..start + row_bytes]);
        }
        tight
    }

    pub fn render_params(&self) -> RenderParams {
        RenderParams {
            base_color: Color::TRANSPARENT,
            width: self.width,
            height: self.height,
            antialiasing_method: AaConfig::Area,
        }
    }
}

impl Drop for VelloDrawTarget {
    fn drop(&mut self) {
        if let (Some(renderer), Some(handle)) =
            (self.gpu_renderer.as_mut(), self.gpu_override_handle.take())
        {
            renderer.override_image(&handle, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * w + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    }

    #[test]
    fn three_state_machine_preserves_clips_prior_frame_and_fast_clear() {
        let mut target = VelloDrawTarget::new(32, 32);
        assert_eq!(target.state(), VelloRenderState::Drawing);
        assert_eq!(aligned_bytes_per_row(32), 256);

        // Draw red background, push a clip, transition to RenderedToTexture
        target.fill_rect(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Color::from_rgba8(220, 20, 20, 255),
        );
        target.push_clip(
            Fill::NonZero,
            Affine::IDENTITY,
            &Rect::new(8.0, 8.0, 24.0, 24.0),
        );
        target.render_to_texture();
        assert_eq!(target.state(), VelloRenderState::RenderedToTexture);
        assert_eq!(target.clip_depth(), 1);

        // Subsequent draw triggers ensure_drawing() keeping red background + active clip
        target.fill_rect(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Color::from_rgba8(20, 40, 220, 255),
        );
        assert_eq!(target.state(), VelloRenderState::Drawing);

        let snap = target.snapshot();
        assert_eq!(target.state(), VelloRenderState::RenderedToBuffer);
        // Outside clip at (2, 2) remains red; inside clip at (16, 16) is blue
        assert!(px(&snap, 32, 2, 2)[0] > 200);
        assert!(px(&snap, 32, 16, 16)[2] > 200);

        // Pop clip and clear full viewport via fast-path
        target.pop_clip();
        target.clear_rect(Rect::new(0.0, 0.0, 32.0, 32.0));
        assert_eq!(target.state(), VelloRenderState::Drawing);
        assert_eq!(target.clip_depth(), 0);
        let cleared = target.snapshot();
        assert_eq!(px(&cleared, 32, 16, 16), [0, 0, 0, 0]);
    }
}
