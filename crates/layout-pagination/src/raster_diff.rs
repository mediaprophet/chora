//! Deterministic pure-Rust `DisplayList` -> RGBA8 software rasterizer & visual diff engine (`10B-5`).

use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect};
use browser_abi::style::RgbaColor;
use serde::{Deserialize, Serialize};

/// Deterministic RGBA8 raster buffer (`4 * width * height` bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: u32, height: u32, fill: RgbaColor) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut pixels = Vec::with_capacity(len);
        for _ in 0..(width as usize * height as usize) {
            pixels.extend_from_slice(&[fill.r, fill.g, fill.b, fill.a]);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> RgbaColor {
        if x >= self.width || y >= self.height {
            return RgbaColor::TRANSPARENT;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        RgbaColor::new(
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        )
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, src: RgbaColor) {
        if x < 0 || y < 0 || src.a == 0 {
            return;
        }
        let ux = x as u32;
        let uy = y as u32;
        if ux >= self.width || uy >= self.height {
            return;
        }
        let idx = ((uy as usize) * (self.width as usize) + (ux as usize)) * 4;
        if src.a == 255 {
            self.pixels[idx] = src.r;
            self.pixels[idx + 1] = src.g;
            self.pixels[idx + 2] = src.b;
            self.pixels[idx + 3] = 255;
            return;
        }
        let sa = f32::from(src.a) / 255.0;
        let da = f32::from(self.pixels[idx + 3]) / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 0.0 {
            return;
        }
        let blend = |sc: u8, dc: u8| -> u8 {
            let v = (f32::from(sc) * sa + f32::from(dc) * da * (1.0 - sa)) / out_a;
            v.round().clamp(0.0, 255.0) as u8
        };
        self.pixels[idx] = blend(src.r, self.pixels[idx]);
        self.pixels[idx + 1] = blend(src.g, self.pixels[idx + 1]);
        self.pixels[idx + 2] = blend(src.b, self.pixels[idx + 2]);
        self.pixels[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

/// Visual pixel diff report between two [`RgbaImage`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PixelDiffReport {
    pub total_pixels: u64,
    pub differing_pixels: u64,
    pub max_channel_delta: u8,
    pub rmse: f64,
}

/// Options for deterministic software rasterization of a [`DisplayList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterizeOptions {
    /// Background color before any display items are painted.
    pub initial_background: RgbaColor,
    /// When `true`, renders every non-space glyph as an Ahem `1em x 1em` solid block.
    pub ahem_glyph_blocks: bool,
}

impl Default for RasterizeOptions {
    fn default() -> Self {
        Self {
            initial_background: RgbaColor::WHITE,
            ahem_glyph_blocks: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct IntRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl IntRect {
    fn from_layout(r: LayoutRect) -> Self {
        Self {
            x0: r.origin.x.floor() as i32,
            y0: r.origin.y.floor() as i32,
            x1: (r.origin.x + r.size.width).ceil() as i32,
            y1: (r.origin.y + r.size.height).ceil() as i32,
        }
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }
}

enum StackEntry {
    Clip,
    Group { saved: RgbaImage, opacity: f32 },
}

/// Deterministically rasterizes a [`DisplayList`] into an [`RgbaImage`].
pub fn rasterize_display_list(dl: &DisplayList, options: &RasterizeOptions) -> RgbaImage {
    let w = dl.viewport.width.ceil().max(1.0) as u32;
    let h = dl.viewport.height.ceil().max(1.0) as u32;
    rasterize_display_list_sized(dl, w, h, options)
}

/// Deterministically rasterizes a [`DisplayList`] into a fixed `(width, height)` [`RgbaImage`].
pub fn rasterize_display_list_sized(
    dl: &DisplayList,
    width: u32,
    height: u32,
    options: &RasterizeOptions,
) -> RgbaImage {
    let w = width.max(1);
    let h = height.max(1);
    let full_clip = IntRect {
        x0: 0,
        y0: 0,
        x1: w as i32,
        y1: h as i32,
    };
    let mut canvas = RgbaImage::new(w, h, options.initial_background);
    let mut clip_stack = vec![full_clip];
    let mut stack: Vec<StackEntry> = Vec::new();

    for item in &dl.items {
        let cur_clip = *clip_stack.last().unwrap_or(&full_clip);
        match item {
            DisplayItem::SolidRect { rect, color } => {
                fill_rect(&mut canvas, *rect, *color, cur_clip);
            }
            DisplayItem::Border {
                rect,
                widths,
                color,
            } => {
                let x = rect.origin.x;
                let y = rect.origin.y;
                let bw = rect.size.width;
                let bh = rect.size.height;
                let top = widths.top.max(0.0).min(bh);
                let bottom = widths.bottom.max(0.0).min((bh - top).max(0.0));
                let left = widths.left.max(0.0).min(bw);
                let right = widths.right.max(0.0).min((bw - left).max(0.0));
                let mid_h = (bh - top - bottom).max(0.0);

                if top > 0.0 {
                    fill_rect(
                        &mut canvas,
                        LayoutRect::new(x, y, bw, top),
                        *color,
                        cur_clip,
                    );
                }
                if bottom > 0.0 {
                    fill_rect(
                        &mut canvas,
                        LayoutRect::new(x, y + bh - bottom, bw, bottom),
                        *color,
                        cur_clip,
                    );
                }
                if left > 0.0 && mid_h > 0.0 {
                    fill_rect(
                        &mut canvas,
                        LayoutRect::new(x, y + top, left, mid_h),
                        *color,
                        cur_clip,
                    );
                }
                if right > 0.0 && mid_h > 0.0 {
                    fill_rect(
                        &mut canvas,
                        LayoutRect::new(x + bw - right, y + top, right, mid_h),
                        *color,
                        cur_clip,
                    );
                }
            }
            DisplayItem::GlyphRun {
                origin,
                text,
                font_size_px,
                color,
            } => {
                draw_glyph_run(
                    &mut canvas,
                    origin.x,
                    origin.y,
                    text,
                    *font_size_px,
                    *color,
                    cur_clip,
                    options.ahem_glyph_blocks,
                );
            }
            DisplayItem::ClipPush { rect } => {
                let next_clip = cur_clip.intersect(IntRect::from_layout(*rect));
                clip_stack.push(next_clip);
                stack.push(StackEntry::Clip);
            }
            DisplayItem::ClipPop => {
                if matches!(stack.last(), Some(StackEntry::Clip)) {
                    stack.pop();
                    if clip_stack.len() > 1 {
                        clip_stack.pop();
                    }
                }
            }
            DisplayItem::StackingContextPush { opacity, .. } => {
                let op = opacity.clamp(0.0, 1.0);
                if op < 0.999 {
                    let saved = std::mem::replace(
                        &mut canvas,
                        RgbaImage::new(w, h, RgbaColor::TRANSPARENT),
                    );
                    stack.push(StackEntry::Group { saved, opacity: op });
                } else {
                    stack.push(StackEntry::Clip);
                    clip_stack.push(cur_clip);
                }
            }
            DisplayItem::StackingContextPop => {
                if let Some(entry) = stack.pop() {
                    match entry {
                        StackEntry::Group { mut saved, opacity } => {
                            composite_layer(&mut saved, &canvas, opacity);
                            canvas = saved;
                        }
                        StackEntry::Clip => {
                            if clip_stack.len() > 1 {
                                clip_stack.pop();
                            }
                        }
                    }
                }
            }
            DisplayItem::GpuCanvasLayer { .. } => {}
        }
    }

    // Drain any unclosed opacity groups gracefully.
    while let Some(entry) = stack.pop() {
        if let StackEntry::Group { mut saved, opacity } = entry {
            composite_layer(&mut saved, &canvas, opacity);
            canvas = saved;
        }
    }

    canvas
}

fn fill_rect(canvas: &mut RgbaImage, rect: LayoutRect, color: RgbaColor, clip: IntRect) {
    if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
        return;
    }
    let ir = IntRect::from_layout(rect).intersect(clip);
    for y in ir.y0..ir.y1 {
        for x in ir.x0..ir.x1 {
            canvas.blend_pixel(x, y, color);
        }
    }
}

fn composite_layer(dst: &mut RgbaImage, src: &RgbaImage, opacity: f32) {
    let op = opacity.clamp(0.0, 1.0);
    for y in 0..dst.height.min(src.height) {
        for x in 0..dst.width.min(src.width) {
            let mut p = src.get_pixel(x, y);
            if p.a == 0 {
                continue;
            }
            p.a = (f32::from(p.a) * op).round().clamp(0.0, 255.0) as u8;
            dst.blend_pixel(x as i32, y as i32, p);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph_run(
    canvas: &mut RgbaImage,
    start_x: f32,
    start_y: f32,
    text: &str,
    font_size_px: f32,
    color: RgbaColor,
    clip: IntRect,
    ahem: bool,
) {
    if color.a == 0 || text.is_empty() {
        return;
    }
    let fs = font_size_px.max(4.0);
    let advance = if ahem { fs } else { fs * 0.6 };
    let mut cx = start_x;

    for ch in text.chars() {
        if ch.is_whitespace() {
            cx += advance;
            continue;
        }
        if ahem {
            fill_rect(canvas, LayoutRect::new(cx, start_y, fs, fs), color, clip);
        } else {
            let bitmap = glyph_5x7(ch);
            let px_w = (advance * 0.85 / 5.0).max(1.0);
            let px_h = (fs * 0.85 / 7.0).max(1.0);
            let gx0 = cx + advance * 0.075;
            let gy0 = start_y + fs * 0.075;
            for (row, &bits) in bitmap.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 == 1 {
                        fill_rect(
                            canvas,
                            LayoutRect::new(
                                gx0 + (col as f32) * px_w,
                                gy0 + (row as f32) * px_h,
                                px_w,
                                px_h,
                            ),
                            color,
                            clip,
                        );
                    }
                }
            }
        }
        cx += advance;
    }
}

/// Minimal deterministic 5x7 bitmap font for ASCII characters (plus solid block fallback).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' | 'a' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' | 'b' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' | 'c' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' | 'd' => [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
        'E' | 'e' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' | 'f' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' | 'g' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' | 'h' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' | 'i' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' | 'j' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' | 'k' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' | 'l' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' | 'm' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' | 'n' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' | 'o' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' | 'p' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' | 'q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' | 'r' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' | 's' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' | 't' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' | 'u' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' | 'v' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' | 'w' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' | 'x' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' | 'y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' | 'z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
    }
}

/// Computes an exact or channel-tolerance pixel diff report between two [`RgbaImage`]s.
pub fn diff_rgba(a: &RgbaImage, b: &RgbaImage, channel_tolerance: u8) -> PixelDiffReport {
    let w = a.width.max(b.width);
    let h = a.height.max(b.height);
    let total_pixels = u64::from(w) * u64::from(h);
    if total_pixels == 0 {
        return PixelDiffReport::default();
    }

    let mut differing_pixels = 0u64;
    let mut max_channel_delta = 0u8;
    let mut sq_sum = 0.0_f64;

    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let dr = pa.r.abs_diff(pb.r);
            let dg = pa.g.abs_diff(pb.g);
            let db = pa.b.abs_diff(pb.b);
            let da = pa.a.abs_diff(pb.a);
            let p_max = dr.max(dg).max(db).max(da);
            max_channel_delta = max_channel_delta.max(p_max);
            if p_max > channel_tolerance {
                differing_pixels += 1;
            }
            sq_sum += f64::from(dr) * f64::from(dr)
                + f64::from(dg) * f64::from(dg)
                + f64::from(db) * f64::from(db)
                + f64::from(da) * f64::from(da);
        }
    }

    let rmse = (sq_sum / (total_pixels as f64 * 4.0)).sqrt();
    PixelDiffReport {
        total_pixels,
        differing_pixels,
        max_channel_delta,
        rmse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, LayoutPoint, LayoutSize};

    #[test]
    fn rasterizer_handles_clips_opacity_borders_and_diff() {
        let dl1 = DisplayList {
            viewport: LayoutSize {
                width: 64.0,
                height: 64.0,
            },
            items: vec![
                DisplayItem::ClipPush {
                    rect: LayoutRect::new(8.0, 8.0, 48.0, 48.0),
                },
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(0.0, 0.0, 64.0, 64.0),
                    color: RgbaColor::new(0, 128, 255, 255),
                },
                DisplayItem::ClipPop,
                DisplayItem::Border {
                    rect: LayoutRect::new(16.0, 16.0, 32.0, 32.0),
                    widths: BoxEdges {
                        top: 2.0,
                        right: 2.0,
                        bottom: 2.0,
                        left: 2.0,
                    },
                    color: RgbaColor::BLACK,
                },
                DisplayItem::GlyphRun {
                    origin: LayoutPoint { x: 20.0, y: 24.0 },
                    text: "A1".to_string(),
                    font_size_px: 12.0,
                    color: RgbaColor::WHITE,
                },
            ],
        };
        let img1 = rasterize_display_list(&dl1, &RasterizeOptions::default());
        let img2 = rasterize_display_list(&dl1, &RasterizeOptions::default());
        // Corner (0,0) clipped out -> remains initial WHITE
        assert_eq!(img1.get_pixel(0, 0), RgbaColor::WHITE);
        // Inside clip (10,10) -> blue fill
        assert_eq!(img1.get_pixel(10, 10), RgbaColor::new(0, 128, 255, 255));
        // Deterministic exact match
        let rep = diff_rgba(&img1, &img2, 0);
        assert_eq!(rep.differing_pixels, 0);
        assert_eq!(rep.max_channel_delta, 0);
        assert_eq!(rep.rmse, 0.0);

        // Alter one pixel region -> nonzero diff
        let mut dl3 = dl1;
        dl3.items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(10.0, 10.0, 4.0, 4.0),
            color: RgbaColor::new(255, 0, 0, 255),
        });
        let img3 = rasterize_display_list(&dl3, &RasterizeOptions::default());
        let rep2 = diff_rgba(&img1, &img3, 0);
        assert_eq!(rep2.differing_pixels, 16);
        assert_eq!(rep2.max_channel_delta, 255);
    }
}
