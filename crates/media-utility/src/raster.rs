//! Bounded raster image decoding (`png 0.18.1`, `zune-jpeg 0.5.15`, `image-webp 0.2.5`, `gif 0.14.2`)
//! gated by `browser_abi::ipc::checked_frame_layout` (`MAX_FRAME_BYTES = 16 MiB`).

use std::io::Cursor;

use browser_abi::ipc::{ProtocolError, checked_frame_layout};
use serde::{Deserialize, Serialize};

use crate::UtilityError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RasterFormat {
    Png,
    Jpeg,
    WebP,
    Gif,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedRasterImage {
    pub format: RasterFormat,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub frame_delay_ms: Option<u32>,
}

const MAX_RASTER_INPUT_BYTES: usize = 32 * 1024 * 1024;

/// Sniff raster format by magic bytes and decode to bounded straight-alpha RGBA8.
pub fn decode_raster_auto(bytes: &[u8]) -> Result<DecodedRasterImage, UtilityError> {
    if bytes.is_empty() || bytes.len() > MAX_RASTER_INPUT_BYTES {
        return Err(UtilityError::Protocol(ProtocolError::TooLarge));
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes)
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        decode_webp(bytes)
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        decode_gif_first_frame(bytes)
    } else {
        Err(UtilityError::Raster(
            "unrecognized raster image magic bytes".to_string(),
        ))
    }
}

pub fn decode_png(bytes: &[u8]) -> Result<DecodedRasterImage, UtilityError> {
    let limits = png::Limits {
        bytes: browser_abi::ipc::MAX_FRAME_BYTES * 2,
    };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| UtilityError::Raster(format!("PNG header: {e}")))?;
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    let layout = checked_frame_layout(width, height)?;

    let out_len = reader
        .output_buffer_size()
        .ok_or_else(|| UtilityError::Raster("PNG output size overflow".to_string()))?;
    if out_len > layout.readback_reservation_bytes {
        return Err(UtilityError::Protocol(ProtocolError::TooLarge));
    }
    let mut raw = vec![0u8; out_len];
    let out_info = reader
        .next_frame(&mut raw)
        .map_err(|e| UtilityError::Raster(format!("PNG frame: {e}")))?;
    let used = &raw[..out_info.buffer_size()];
    let rgba = expand_to_rgba8(used, out_info.color_type, width, height)?;

    Ok(DecodedRasterImage {
        format: RasterFormat::Png,
        width,
        height,
        rgba,
        frame_delay_ms: None,
    })
}

fn expand_to_rgba8(
    src: &[u8],
    color_type: png::ColorType,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UtilityError> {
    let pixel_count = (width as usize) * (height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match color_type {
        png::ColorType::Rgba => {
            if src.len() < pixel_count * 4 {
                return Err(UtilityError::Raster("truncated RGBA PNG".to_string()));
            }
            rgba.extend_from_slice(&src[..pixel_count * 4]);
        }
        png::ColorType::Rgb => {
            if src.len() < pixel_count * 3 {
                return Err(UtilityError::Raster("truncated RGB PNG".to_string()));
            }
            for px in src[..pixel_count * 3].as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            if src.len() < pixel_count {
                return Err(UtilityError::Raster("truncated Grayscale PNG".to_string()));
            }
            for &g in &src[..pixel_count] {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            if src.len() < pixel_count * 2 {
                return Err(UtilityError::Raster(
                    "truncated GrayscaleAlpha PNG".to_string(),
                ));
            }
            for px in src[..pixel_count * 2].as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        png::ColorType::Indexed => {
            return Err(UtilityError::Raster(
                "indexed PNG was not expanded".to_string(),
            ));
        }
    }
    Ok(rgba)
}

pub fn decode_jpeg(bytes: &[u8]) -> Result<DecodedRasterImage, UtilityError> {
    let mut decoder = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
    decoder
        .decode_headers()
        .map_err(|e| UtilityError::Raster(format!("JPEG headers: {e:?}")))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| UtilityError::Raster("missing JPEG dimensions".to_string()))?;
    let width = u32::try_from(w).map_err(|_| UtilityError::Protocol(ProtocolError::TooLarge))?;
    let height = u32::try_from(h).map_err(|_| UtilityError::Protocol(ProtocolError::TooLarge))?;
    let _layout = checked_frame_layout(width, height)?;

    let decoded = decoder
        .decode()
        .map_err(|e| UtilityError::Raster(format!("JPEG decode: {e:?}")))?;
    let pixel_count = (width as usize) * (height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    if decoded.len() == pixel_count * 4 {
        rgba.extend_from_slice(&decoded);
    } else if decoded.len() == pixel_count * 3 {
        for px in decoded.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    } else if decoded.len() == pixel_count {
        for &g in &decoded {
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
    } else {
        return Err(UtilityError::Raster(
            "unexpected JPEG output channel count".to_string(),
        ));
    }

    Ok(DecodedRasterImage {
        format: RasterFormat::Jpeg,
        width,
        height,
        rgba,
        frame_delay_ms: None,
    })
}

pub fn decode_webp(bytes: &[u8]) -> Result<DecodedRasterImage, UtilityError> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes))
        .map_err(|e| UtilityError::Raster(format!("WebP header: {e}")))?;
    let (width, height) = decoder.dimensions();
    let _layout = checked_frame_layout(width, height)?;

    let out_size = decoder
        .output_buffer_size()
        .ok_or_else(|| UtilityError::Raster("WebP output buffer overflow".to_string()))?;
    let mut buf = vec![0u8; out_size];
    decoder
        .read_image(&mut buf)
        .map_err(|e| UtilityError::Raster(format!("WebP decode: {e}")))?;

    let pixel_count = (width as usize) * (height as usize);
    let rgba = if decoder.has_alpha() {
        if buf.len() < pixel_count * 4 {
            return Err(UtilityError::Raster("truncated RGBA WebP".to_string()));
        }
        buf[..pixel_count * 4].to_vec()
    } else {
        if buf.len() < pixel_count * 3 {
            return Err(UtilityError::Raster("truncated RGB WebP".to_string()));
        }
        let mut out = Vec::with_capacity(pixel_count * 4);
        for px in buf[..pixel_count * 3].as_chunks::<3>().0 {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        out
    };

    Ok(DecodedRasterImage {
        format: RasterFormat::WebP,
        width,
        height,
        rgba,
        frame_delay_ms: None,
    })
}

pub fn decode_gif_first_frame(bytes: &[u8]) -> Result<DecodedRasterImage, UtilityError> {
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut reader = opts
        .read_info(Cursor::new(bytes))
        .map_err(|e| UtilityError::Raster(format!("GIF header: {e}")))?;
    let width = u32::from(reader.width());
    let height = u32::from(reader.height());
    let layout = checked_frame_layout(width, height)?;

    let frame = reader
        .read_next_frame()
        .map_err(|e| UtilityError::Raster(format!("GIF frame: {e}")))?
        .ok_or_else(|| UtilityError::Raster("GIF contains no frames".to_string()))?;

    let mut rgba = vec![0u8; layout.rgba_bytes];
    let fw = usize::from(frame.width);
    let fh = usize::from(frame.height);
    let fx = usize::from(frame.left);
    let fy = usize::from(frame.top);
    let cw = width as usize;
    let ch = height as usize;

    for row in 0..fh {
        let dst_y = fy + row;
        if dst_y >= ch {
            break;
        }
        for col in 0..fw {
            let dst_x = fx + col;
            if dst_x >= cw {
                break;
            }
            let src_i = (row * fw + col) * 4;
            let dst_i = (dst_y * cw + dst_x) * 4;
            if src_i + 4 <= frame.buffer.len() && dst_i + 4 <= rgba.len() {
                rgba[dst_i..dst_i + 4].copy_from_slice(&frame.buffer[src_i..src_i + 4]);
            }
        }
    }

    Ok(DecodedRasterImage {
        format: RasterFormat::Gif,
        width,
        height,
        rgba,
        frame_delay_ms: Some(u32::from(frame.delay).saturating_mul(10)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch_png_ihdr_dimensions(png_bytes: &mut [u8], width: u32, height: u32) {
        // PNG signature (8) + IHDR len (4) + "IHDR" (4) = offset 16
        png_bytes[16..20].copy_from_slice(&width.to_be_bytes());
        png_bytes[20..24].copy_from_slice(&height.to_be_bytes());
        // Recompute CRC over IHDR type + data (bytes 12..29)
        let crc = crc32_ieee(&png_bytes[12..29]);
        png_bytes[29..33].copy_from_slice(&crc.to_be_bytes());
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn decodes_png_webp_gif_jpeg_error_and_rejects_decompression_bomb() {
        // 1. PNG round-trip
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 128,
            ])
            .unwrap();
        }
        let decoded_png = decode_raster_auto(&png_bytes).unwrap();
        assert_eq!(decoded_png.format, RasterFormat::Png);
        assert_eq!((decoded_png.width, decoded_png.height), (2, 2));
        assert_eq!(&decoded_png.rgba[0..4], &[255, 0, 0, 255]);

        // 2. Decompression bomb (4096 x 4096 x 4 = 64 MiB > MAX_FRAME_BYTES 16 MiB)
        let mut bomb_png = png_bytes.clone();
        patch_png_ihdr_dimensions(&mut bomb_png, 4096, 4096);
        assert!(matches!(
            decode_raster_auto(&bomb_png),
            Err(UtilityError::Protocol(ProtocolError::TooLarge))
        ));

        // 3. WebP round-trip
        let mut webp_bytes = Vec::new();
        {
            let webp_enc = image_webp::WebPEncoder::new(&mut webp_bytes);
            webp_enc
                .encode(
                    &[20, 40, 60, 255, 80, 100, 120, 255],
                    2,
                    1,
                    image_webp::ColorType::Rgba8,
                )
                .unwrap();
        }
        let decoded_webp = decode_raster_auto(&webp_bytes).unwrap();
        assert_eq!(decoded_webp.format, RasterFormat::WebP);
        assert_eq!(&decoded_webp.rgba[0..4], &[20, 40, 60, 255]);

        // 4. GIF round-trip
        let mut gif_bytes = Vec::new();
        {
            let color_map = &[0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00];
            let mut enc = gif::Encoder::new(&mut gif_bytes, 2, 2, color_map).unwrap();
            let frame = gif::Frame {
                width: 2,
                height: 2,
                delay: 10,
                buffer: std::borrow::Cow::Borrowed(&[0, 1, 1, 0]),
                ..gif::Frame::default()
            };
            enc.write_frame(&frame).unwrap();
        }
        let decoded_gif = decode_raster_auto(&gif_bytes).unwrap();
        assert_eq!(decoded_gif.format, RasterFormat::Gif);
        assert_eq!(decoded_gif.frame_delay_ms, Some(100));
        assert_eq!(&decoded_gif.rgba[0..4], &[255, 0, 0, 255]);

        // 5. Corrupt JPEG fails closed
        assert!(matches!(
            decode_raster_auto(&[0xFF, 0xD8, 0xFF, 0x00]),
            Err(UtilityError::Raster(_))
        ));
    }
}
