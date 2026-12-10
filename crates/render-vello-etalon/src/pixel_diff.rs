use std::io::Cursor;

use crate::images::{ImageDecodeError, decode_png};

/// Result of comparing two same-sized RGBA8 buffers pixel-by-pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelDiffReport {
    pub total_pixels: u64,
    pub differing_pixels: u64,
    pub max_channel_delta: u8,
    pub rmse: f64,
}

impl PixelDiffReport {
    /// Returns `true` when `differing_pixels == 0` and `max_channel_delta == 0`.
    pub fn is_exact_match(&self) -> bool {
        self.differing_pixels == 0 && self.max_channel_delta == 0
    }

    /// Returns `true` when `max_channel_delta <= max_delta` and `rmse <= max_rmse`.
    pub fn within_tolerance(&self, max_delta: u8, max_rmse: f64) -> bool {
        self.max_channel_delta <= max_delta && self.rmse <= max_rmse
    }
}

/// Encodes straight-alpha RGBA8 pixels into PNG bytes using `png 0.18.1`.
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, ImageDecodeError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        return Err(ImageDecodeError::Png(format!(
            "RGBA length {} does not match {}x{} ({} bytes)",
            rgba.len(),
            width,
            height,
            expected
        )));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(Cursor::new(&mut out), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| ImageDecodeError::Png(e.to_string()))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| ImageDecodeError::Png(e.to_string()))?;
    }
    Ok(out)
}

/// Computes deterministic per-pixel difference metrics between two RGBA8 frames.
pub fn diff_rgba8(
    width: u32,
    height: u32,
    actual: &[u8],
    expected: &[u8],
) -> Result<PixelDiffReport, String> {
    let needed = (width as usize) * (height as usize) * 4;
    if actual.len() != needed || expected.len() != needed {
        return Err(format!(
            "buffer size mismatch for {}x{}: actual={}, expected={}",
            width,
            height,
            actual.len(),
            expected.len()
        ));
    }

    let total_pixels = u64::from(width) * u64::from(height);
    let mut differing_pixels = 0_u64;
    let mut max_channel_delta = 0_u8;
    let mut sum_sq = 0_u64;

    for (a, b) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
    {
        let mut diff_px = false;
        for c in 0..4 {
            let d = a[c].abs_diff(b[c]);
            if d > 0 {
                diff_px = true;
                max_channel_delta = max_channel_delta.max(d);
                let du = u64::from(d);
                sum_sq += du * du;
            }
        }
        if diff_px {
            differing_pixels += 1;
        }
    }

    let total_channels = (total_pixels * 4).max(1) as f64;
    let rmse = ((sum_sq as f64) / total_channels).sqrt();
    Ok(PixelDiffReport {
        total_pixels,
        differing_pixels,
        max_channel_delta,
        rmse,
    })
}

/// Compares rendered RGBA8 bytes against a golden PNG byte slice.
pub fn compare_rgba_against_golden_png(
    width: u32,
    height: u32,
    actual_rgba: &[u8],
    golden_png_bytes: &[u8],
) -> Result<PixelDiffReport, String> {
    let golden = decode_png(golden_png_bytes).map_err(|e| e.to_string())?;
    if golden.width != width || golden.height != height {
        return Err(format!(
            "golden PNG dimensions {}x{} do not match {}x{}",
            golden.width, golden.height, width, height
        ));
    }
    diff_rgba8(width, height, actual_rgba, &golden.rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{CompositorRenderer, RenderBackendPolicy};
    use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect, LayoutSize};
    use browser_abi::style::RgbaColor;

    #[test]
    fn headless_png_encode_decode_and_pixel_diff_golden_roundtrip() {
        let dl = DisplayList {
            viewport: LayoutSize {
                width: 24.0,
                height: 24.0,
            },
            items: vec![
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(0.0, 0.0, 24.0, 24.0),
                    color: RgbaColor::WHITE,
                },
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(4.0, 4.0, 16.0, 16.0),
                    color: RgbaColor::new(30, 144, 255, 255),
                },
            ],
        };

        let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
        let frame = compositor.render_display_list(&dl, None, None).unwrap();
        let golden_png = encode_rgba8_png(frame.width, frame.height, &frame.rgba).unwrap();

        let report =
            compare_rgba_against_golden_png(frame.width, frame.height, &frame.rgba, &golden_png)
                .unwrap();
        assert!(report.is_exact_match());
        assert_eq!(report.total_pixels, 576);
        assert_eq!(report.rmse, 0.0);

        // Mutating one pixel produces exact delta and non-zero RMSE
        let mut mutated = frame.rgba.clone();
        mutated[0] = mutated[0].saturating_sub(10);
        let diff = diff_rgba8(frame.width, frame.height, &mutated, &frame.rgba).unwrap();
        assert_eq!(diff.differing_pixels, 1);
        assert_eq!(diff.max_channel_delta, 10);
        assert!(diff.rmse > 0.0);
    }
}
