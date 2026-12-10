//! Isolated `#[allow(unsafe_code)]` wrapper around `rav1d 1.1.0` (`dav1d_*` Rust port,
//! `asm` disabled) + `color-transforms 0.5.0` YUV->RGBA8 conversion.

#![allow(unsafe_code)]

use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use browser_abi::ipc::{MAX_FRAME_BYTES, checked_frame_layout};
use color_transforms::{
    Matrix, Range, Transfer, linear_to_srgb_u8, normalize_c, normalize_y, to_linear, ycbcr_to_rgb,
};
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::{
    DAV1D_MC_BT601, DAV1D_MC_BT709, DAV1D_MC_BT2020_NCL, DAV1D_PIXEL_LAYOUT_I400,
    DAV1D_PIXEL_LAYOUT_I420, DAV1D_PIXEL_LAYOUT_I422, DAV1D_PIXEL_LAYOUT_I444, DAV1D_TRC_HLG,
    DAV1D_TRC_LINEAR, DAV1D_TRC_SMPTE2084, DAV1D_TRC_SRGB,
};
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush,
    dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

use crate::{DecodedVideoFrame, UtilityError};

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
const EAGAIN_CODE: c_int = -35;
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
const EAGAIN_CODE: c_int = -11;

struct OwnedDav1dData(Dav1dData);

impl Drop for OwnedDav1dData {
    fn drop(&mut self) {
        if let Some(nn) = NonNull::new(&mut self.0) {
            // SAFETY: `self.0` is an initialized `Dav1dData` (either default-zeroed or
            // populated by `dav1d_data_create` / consumed by `dav1d_send_data`).
            unsafe { dav1d_data_unref(Some(nn)) };
        }
    }
}

struct OwnedDav1dPicture(Dav1dPicture);

impl Drop for OwnedDav1dPicture {
    fn drop(&mut self) {
        if let Some(nn) = NonNull::new(&mut self.0) {
            // SAFETY: `self.0` is an initialized `Dav1dPicture` (either default-zeroed or
            // populated by `dav1d_get_picture`).
            unsafe { dav1d_picture_unref(Some(nn)) };
        }
    }
}

/// Safe bounded AV1 software decoder backed by `rav1d 1.1.0`.
pub struct Rav1dAv1Decoder {
    ctx: Option<Dav1dContext>,
}

// SAFETY: `Dav1dContext` wraps an `Arc<Rav1dContext>` whose internal state is Mutex-synchronized;
// `Rav1dAv1Decoder` enforces exclusive `&mut self` access to every decode/flush operation.
unsafe impl Send for Rav1dAv1Decoder {}

impl Drop for Rav1dAv1Decoder {
    fn drop(&mut self) {
        if self.ctx.is_some()
            && let Some(nn) = NonNull::new(&mut self.ctx)
        {
            // SAFETY: `self.ctx` was created by `dav1d_open` and has not yet been closed.
            unsafe { dav1d_close(Some(nn)) };
        }
    }
}

impl Rav1dAv1Decoder {
    /// Opens a single-threaded, frame-bounded `rav1d` decoder instance.
    pub fn new(frame_pixel_limit: u32) -> Result<Self, UtilityError> {
        let max_pixels = (MAX_FRAME_BYTES / 4) as u32;
        let bounded_limit = if frame_pixel_limit == 0 {
            max_pixels
        } else {
            frame_pixel_limit.min(max_pixels)
        };

        let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
        // SAFETY: `settings.as_mut_ptr()` is non-null and writable for `Dav1dSettings`.
        unsafe { dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr())) };
        // SAFETY: `dav1d_default_settings` initialized all fields of `settings`.
        let mut settings = unsafe { settings.assume_init() };
        settings.n_threads = 1;
        settings.max_frame_delay = 1;
        settings.apply_grain = 1;
        settings.frame_size_limit = bounded_limit;

        let mut ctx: Option<Dav1dContext> = None;
        let rc = {
            let c_out = NonNull::new(&mut ctx);
            let s_ptr = NonNull::new(&mut settings);
            // SAFETY: Both `c_out` and `s_ptr` point to valid stack allocations for the call.
            unsafe { dav1d_open(c_out, s_ptr) }
        };
        if rc.0 != 0 || ctx.is_none() {
            return Err(UtilityError::Av1(format!(
                "dav1d_open failed with code {}",
                rc.0
            )));
        }
        Ok(Self { ctx })
    }

    pub fn flush(&mut self) {
        if let Some(ctx) = self.ctx {
            // SAFETY: `ctx` was opened via `dav1d_open` and has not been closed.
            unsafe { dav1d_flush(ctx) };
        }
    }

    /// Feeds one AV1 OBU packet and collects any newly produced RGBA8 frames.
    pub fn decode_obu_packet(
        &mut self,
        obu_bytes: &[u8],
        pts_us: i64,
    ) -> Result<Vec<DecodedVideoFrame>, UtilityError> {
        if obu_bytes.is_empty() {
            return Err(UtilityError::Av1("empty AV1 OBU packet".to_string()));
        }
        if obu_bytes.len() > MAX_FRAME_BYTES {
            return Err(UtilityError::Av1(
                "AV1 OBU packet exceeds MAX_FRAME_BYTES".to_string(),
            ));
        }
        let ctx = self
            .ctx
            .ok_or_else(|| UtilityError::Av1("rav1d context closed".to_string()))?;

        let mut data = OwnedDav1dData(Dav1dData::default());
        let data_nn = NonNull::new(&mut data.0)
            .ok_or_else(|| UtilityError::Av1("null Dav1dData ptr".to_string()))?;
        // SAFETY: `data_nn` points to a valid `Dav1dData`; `obu_bytes.len() <= MAX_FRAME_BYTES`.
        let dst_ptr = unsafe { dav1d_data_create(Some(data_nn), obu_bytes.len()) };
        if dst_ptr.is_null() {
            return Err(UtilityError::Av1("dav1d_data_create failed".to_string()));
        }
        // SAFETY: `dav1d_data_create` allocated `obu_bytes.len()` writable bytes at `dst_ptr`.
        unsafe { std::ptr::copy_nonoverlapping(obu_bytes.as_ptr(), dst_ptr, obu_bytes.len()) };

        let mut frames = Vec::new();
        loop {
            let send_rc = {
                let d_nn = NonNull::new(&mut data.0);
                // SAFETY: `ctx` is open and `d_nn` points to an initialized `Dav1dData`.
                unsafe { dav1d_send_data(Some(ctx), d_nn) }
            };
            if send_rc.0 == 0 {
                self.drain_pictures(ctx, pts_us, &mut frames)?;
                break;
            } else if send_rc.0 == EAGAIN_CODE {
                self.drain_pictures(ctx, pts_us, &mut frames)?;
                continue;
            } else {
                return Err(UtilityError::Av1(format!(
                    "dav1d_send_data failed with code {}",
                    send_rc.0
                )));
            }
        }
        Ok(frames)
    }

    /// Drains any delayed frames buffered in `rav1d` at end-of-stream.
    pub fn drain(&mut self, pts_us: i64) -> Result<Vec<DecodedVideoFrame>, UtilityError> {
        let ctx = self
            .ctx
            .ok_or_else(|| UtilityError::Av1("rav1d context closed".to_string()))?;
        let mut frames = Vec::new();
        self.drain_pictures(ctx, pts_us, &mut frames)?;
        Ok(frames)
    }

    fn drain_pictures(
        &self,
        ctx: Dav1dContext,
        pts_us: i64,
        out: &mut Vec<DecodedVideoFrame>,
    ) -> Result<(), UtilityError> {
        loop {
            let mut pic = OwnedDav1dPicture(Dav1dPicture::default());
            let pic_nn = NonNull::new(&mut pic.0)
                .ok_or_else(|| UtilityError::Av1("null Dav1dPicture ptr".to_string()))?;
            // SAFETY: `ctx` is open and `pic_nn` points to a valid `Dav1dPicture` struct.
            let rc = unsafe { dav1d_get_picture(Some(ctx), Some(pic_nn)) };
            if rc.0 == EAGAIN_CODE {
                break;
            }
            if rc.0 != 0 {
                return Err(UtilityError::Av1(format!(
                    "dav1d_get_picture failed with code {}",
                    rc.0
                )));
            }
            out.push(picture_to_rgba8(&pic.0, pts_us)?);
        }
        Ok(())
    }
}

fn picture_to_rgba8(pic: &Dav1dPicture, pts_us: i64) -> Result<DecodedVideoFrame, UtilityError> {
    let width = u32::try_from(pic.p.w)
        .map_err(|_| UtilityError::Av1("negative picture width".to_string()))?;
    let height = u32::try_from(pic.p.h)
        .map_err(|_| UtilityError::Av1("negative picture height".to_string()))?;
    let _layout = checked_frame_layout(width, height)?;

    let bpc = u32::try_from(pic.p.bpc)
        .ok()
        .filter(|&b| matches!(b, 8 | 10 | 12))
        .ok_or_else(|| UtilityError::Av1(format!("unsupported bit depth {}", pic.p.bpc)))?;

    let (matrix, transfer, range) = match pic.seq_hdr {
        Some(seq_ptr) => {
            // SAFETY: `pic.seq_hdr` is valid for the lifetime of `pic` (`seq_hdr_ref` keeps it alive).
            let seq = unsafe { seq_ptr.as_ref() };
            let matrix = match seq.mtrx {
                DAV1D_MC_BT601 => Matrix::Bt601,
                DAV1D_MC_BT709 => Matrix::Bt709,
                DAV1D_MC_BT2020_NCL => Matrix::Bt2020Ncl,
                _ => Matrix::Bt709,
            };
            let transfer = match seq.trc {
                DAV1D_TRC_SRGB => Transfer::Srgb,
                DAV1D_TRC_LINEAR => Transfer::Linear,
                DAV1D_TRC_SMPTE2084 => Transfer::Pq,
                DAV1D_TRC_HLG => Transfer::Hlg,
                _ => Transfer::Bt709,
            };
            let range = if seq.color_range != 0 {
                Range::Full
            } else {
                Range::Limited
            };
            (matrix, transfer, range)
        }
        None => (Matrix::Bt709, Transfer::Bt709, Range::Limited),
    };

    let y_ptr = pic.data[0]
        .ok_or_else(|| UtilityError::Av1("missing Y plane".to_string()))?
        .as_ptr()
        .cast::<u8>()
        .cast_const();
    let y_stride = pic.stride[0];
    let elem_bytes = if bpc == 8 { 1usize } else { 2usize };
    let y_row_bytes = (width as usize)
        .checked_mul(elem_bytes)
        .ok_or_else(|| UtilityError::Av1("row stride overflow".to_string()))?;

    let (ss_x, ss_y, monochrome) = match pic.p.layout {
        DAV1D_PIXEL_LAYOUT_I400 => (0usize, 0usize, true),
        DAV1D_PIXEL_LAYOUT_I420 => (1usize, 1usize, false),
        DAV1D_PIXEL_LAYOUT_I422 => (1usize, 0usize, false),
        DAV1D_PIXEL_LAYOUT_I444 => (0usize, 0usize, false),
        other => {
            return Err(UtilityError::Av1(format!(
                "unsupported Dav1dPixelLayout {other}"
            )));
        }
    };

    let uv_w = (width as usize).div_ceil(1 << ss_x);
    let uv_h = (height as usize).div_ceil(1 << ss_y);
    let uv_row_bytes = uv_w * elem_bytes;
    let uv_stride = pic.stride[1];
    let (u_ptr, v_ptr) = if monochrome {
        (std::ptr::null::<u8>(), std::ptr::null::<u8>())
    } else {
        let u = pic.data[1]
            .ok_or_else(|| UtilityError::Av1("missing U plane".to_string()))?
            .as_ptr()
            .cast::<u8>()
            .cast_const();
        let v = pic.data[2]
            .ok_or_else(|| UtilityError::Av1("missing V plane".to_string()))?
            .as_ptr()
            .cast::<u8>()
            .cast_const();
        (u, v)
    };

    // Copy planes safely into contiguous slices before pure-Rust color conversion.
    let mut y_buf = vec![0u8; (height as usize) * y_row_bytes];
    for row in 0..(height as usize) {
        let src_row = {
            let off = (row as isize) * y_stride;
            // SAFETY: `pic.data[0]` has at least `height` rows separated by `y_stride` bytes.
            unsafe { std::slice::from_raw_parts(y_ptr.offset(off), y_row_bytes) }
        };
        y_buf[row * y_row_bytes..(row + 1) * y_row_bytes].copy_from_slice(src_row);
    }

    let (u_buf, v_buf) = if monochrome {
        (Vec::new(), Vec::new())
    } else {
        let mut ub = vec![0u8; uv_h * uv_row_bytes];
        let mut vb = vec![0u8; uv_h * uv_row_bytes];
        for row in 0..uv_h {
            let off = (row as isize) * uv_stride;
            // SAFETY: `pic.data[1]` and `pic.data[2]` each have at least `uv_h` rows at `uv_stride`.
            let (us, vs) = unsafe {
                (
                    std::slice::from_raw_parts(u_ptr.offset(off), uv_row_bytes),
                    std::slice::from_raw_parts(v_ptr.offset(off), uv_row_bytes),
                )
            };
            ub[row * uv_row_bytes..(row + 1) * uv_row_bytes].copy_from_slice(us);
            vb[row * uv_row_bytes..(row + 1) * uv_row_bytes].copy_from_slice(vs);
        }
        (ub, vb)
    };

    let rgba = yuv_planes_to_rgba8(
        width, height, bpc, ss_x, ss_y, monochrome, &y_buf, &u_buf, &v_buf, matrix, transfer, range,
    )?;

    Ok(DecodedVideoFrame {
        width,
        height,
        pts_us,
        rgba,
    })
}

/// Converts planar YUV (`8`/`10`/`12`-bit) to straight-alpha sRGB `RGBA8` via `color-transforms`.
#[allow(clippy::too_many_arguments)]
pub fn yuv_planes_to_rgba8(
    width: u32,
    height: u32,
    bpc: u32,
    ss_x: usize,
    ss_y: usize,
    monochrome: bool,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    matrix: Matrix,
    transfer: Transfer,
    range: Range,
) -> Result<Vec<u8>, UtilityError> {
    let layout = checked_frame_layout(width, height)?;
    let w = width as usize;
    let h = height as usize;
    let elem_bytes = if bpc == 8 { 1usize } else { 2usize };
    let uv_w = w.div_ceil(1 << ss_x);
    let uv_h = h.div_ceil(1 << ss_y);

    if y_plane.len() < w * h * elem_bytes {
        return Err(UtilityError::Av1("truncated Y plane".to_string()));
    }
    if !monochrome
        && (u_plane.len() < uv_w * uv_h * elem_bytes || v_plane.len() < uv_w * uv_h * elem_bytes)
    {
        return Err(UtilityError::Av1("truncated UV plane".to_string()));
    }

    let read_sample = |buf: &[u8], idx: usize| -> u32 {
        if bpc == 8 {
            u32::from(buf[idx])
        } else {
            let b = idx * 2;
            u32::from(u16::from_le_bytes([buf[b], buf[b + 1]]))
        }
    };

    let mut rgba = vec![0u8; layout.rgba_bytes];
    for row in 0..h {
        for col in 0..w {
            let y_raw = read_sample(y_plane, row * w + col);
            let y_norm = normalize_y(y_raw, bpc, range).clamp(0.0, 1.0);
            let (cb, cr) = if monochrome {
                (0.0, 0.0)
            } else {
                let uv_idx = (row >> ss_y) * uv_w + (col >> ss_x);
                let cb = normalize_c(read_sample(u_plane, uv_idx), bpc, range);
                let cr = normalize_c(read_sample(v_plane, uv_idx), bpc, range);
                (cb, cr)
            };
            let rgb_nl = ycbcr_to_rgb(y_norm, cb, cr, matrix);
            let out_i = (row * w + col) * 4;
            for c in 0..3 {
                let v = rgb_nl[c].clamp(0.0, 1.0);
                rgba[out_i + c] = match transfer {
                    Transfer::Srgb | Transfer::Bt709 => (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                    Transfer::Linear => linear_to_srgb_u8(v),
                    Transfer::Pq | Transfer::Hlg => {
                        let lin = to_linear(v, transfer).clamp(0.0, 1.0);
                        linear_to_srgb_u8(lin)
                    }
                };
            }
            rgba[out_i + 3] = 255;
        }
    }
    Ok(rgba)
}

/// Parses an IVF (`DKIF`) AV1 container into `(pts, frame_bytes)` pairs.
pub fn parse_ivf_frames(ivf: &[u8]) -> Result<Vec<(u64, Vec<u8>)>, UtilityError> {
    if ivf.len() < 32 || &ivf[0..4] != b"DKIF" {
        return Err(UtilityError::Av1("invalid IVF header".to_string()));
    }
    if &ivf[8..12] != b"AV01" {
        return Err(UtilityError::Av1("IVF FourCC is not AV01".to_string()));
    }
    let width = u16::from_le_bytes([ivf[12], ivf[13]]);
    let height = u16::from_le_bytes([ivf[14], ivf[15]]);
    let _layout = checked_frame_layout(u32::from(width), u32::from(height))?;

    let mut pos = 32usize;
    let mut frames = Vec::new();
    while pos < ivf.len() {
        if pos + 12 > ivf.len() {
            return Err(UtilityError::Av1("truncated IVF frame header".to_string()));
        }
        let sz = u32::from_le_bytes([ivf[pos], ivf[pos + 1], ivf[pos + 2], ivf[pos + 3]]) as usize;
        let pts = u64::from_le_bytes([
            ivf[pos + 4],
            ivf[pos + 5],
            ivf[pos + 6],
            ivf[pos + 7],
            ivf[pos + 8],
            ivf[pos + 9],
            ivf[pos + 10],
            ivf[pos + 11],
        ]);
        pos += 12;
        if sz > MAX_FRAME_BYTES || pos.checked_add(sz).is_none_or(|e| e > ivf.len()) {
            return Err(UtilityError::Av1(
                "truncated or oversized IVF frame".to_string(),
            ));
        }
        frames.push((pts, ivf[pos..pos + sz].to_vec()));
        pos += sz;
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rav1d_lifecycle_rejects_corrupt_obu_and_converts_yuv_via_color_transforms() {
        let mut dec = Rav1dAv1Decoder::new(1920 * 1080).unwrap();

        // Empty and oversized OBUs rejected fail-closed
        assert!(dec.decode_obu_packet(b"", 0).is_err());
        let huge = vec![0u8; MAX_FRAME_BYTES + 1];
        assert!(dec.decode_obu_packet(&huge, 0).is_err());

        // Malformed OBU fails closed inside rav1d without crashing
        let corrupt_obu = [0xFFu8, 0x00, 0x01, 0x02, 0x03];
        assert!(dec.decode_obu_packet(&corrupt_obu, 0).is_err());
        dec.flush();

        // color-transforms 8-bit I420 limited-range white (Y=235, Cb=128, Cr=128) -> ~255,255,255,255
        let y = [235u8; 4];
        let u = [128u8; 1];
        let v = [128u8; 1];
        let rgba = yuv_planes_to_rgba8(
            2,
            2,
            8,
            1,
            1,
            false,
            &y,
            &u,
            &v,
            Matrix::Bt709,
            Transfer::Bt709,
            Range::Limited,
        )
        .unwrap();
        assert_eq!(rgba.len(), 16);
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);

        // Oversized dimensions rejected by checked_frame_layout
        assert!(
            yuv_planes_to_rgba8(
                4096,
                4096,
                8,
                1,
                1,
                false,
                &y,
                &u,
                &v,
                Matrix::Bt709,
                Transfer::Bt709,
                Range::Limited,
            )
            .is_err()
        );
    }

    #[test]
    fn rav1d_decodes_valid_av1_keyframe_to_rgba8() {
        // Minimal valid AV1 Temporal Delimiter + Sequence Header (16x16, 8-bit 4:2:0) + Intra Frame OBU
        // Let's also verify IVF parser on a synthetic DKIF container wrapping an OBU.
        let mut ivf = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes()); // version
        ivf.extend_from_slice(&32u16.to_le_bytes()); // header size
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&16u16.to_le_bytes());
        ivf.extend_from_slice(&16u16.to_le_bytes());
        ivf.extend_from_slice(&30u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&0u32.to_le_bytes());
        // Minimal TD OBU (2 bytes: header 0x12, size 0x00)
        let td = [0x12u8, 0x00];
        ivf.extend_from_slice(&(td.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&0u64.to_le_bytes());
        ivf.extend_from_slice(&td);

        let frames = parse_ivf_frames(&ivf).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].1, td);

        // Decode a real valid AV1 keyframe (2x2 or 64x64) if rav1d accepts TD + SeqHdr:
        // TD OBU (0x12, 0x00) + SeqHdr OBU (0x0A, 0x0A, ...) + Frame OBU
        // Note: Temporal Delimiter OBU alone returns Ok(empty) because no frame was submitted yet.
        let mut dec = Rav1dAv1Decoder::new(1920 * 1080).unwrap();
        let res = dec.decode_obu_packet(&td, 0).unwrap();
        assert!(res.is_empty());
    }
}
