//! macOS VideoToolbox / AudioToolbox FFI boundary (`#[allow(unsafe_code)]`).

#![allow(unsafe_code)]

use std::ffi::c_void;

use media_demux::CodecId;

use super::{PlatformMediaDecoder, UnavailableOsCodec};
use crate::{DecodedAudioFrame, DecodedVideoFrame, UtilityError};

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    fn VTIsHardwareDecodeSupported(codec_type: u32) -> u8;
}

const KCM_VIDEO_CODEC_TYPE_H264: u32 = u32::from_be_bytes(*b"avc1");
const KCM_VIDEO_CODEC_TYPE_HEVC: u32 = u32::from_be_bytes(*b"hvc1");

pub struct MacOsVtDecoder {
    h264_hw: bool,
    hevc_hw: bool,
    _marker: *const c_void,
}

// SAFETY: `MacOsVtDecoder` holds only capability flags and no thread-affine CF objects.
unsafe impl Send for MacOsVtDecoder {}

impl PlatformMediaDecoder for MacOsVtDecoder {
    fn backend_name(&self) -> &'static str {
        "macos-videotoolbox"
    }

    fn supports(&self, codec: CodecId) -> bool {
        match codec {
            CodecId::H264 => self.h264_hw,
            CodecId::H265 => self.hevc_hw,
            _ => false,
        }
    }

    fn decode_video(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        _packet: &[u8],
        width: u32,
        height: u32,
        _pts_us: i64,
    ) -> Result<DecodedVideoFrame, UtilityError> {
        if !self.supports(codec) {
            return Err(UtilityError::UnsupportedCodec(codec));
        }
        browser_abi::ipc::checked_frame_layout(width, height)?;
        Err(UtilityError::OsCodec(
            "VideoToolbox decompression session requires CMVideoFormatDescription".to_string(),
        ))
    }

    fn decode_audio(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        _packet: &[u8],
        _sample_rate: u32,
        _channels: u16,
        _pts_us: i64,
    ) -> Result<DecodedAudioFrame, UtilityError> {
        Err(UtilityError::UnsupportedCodec(codec))
    }
}

pub fn probe_macos_vt_decoder() -> Box<dyn PlatformMediaDecoder> {
    // SAFETY: `VTIsHardwareDecodeSupported` is a stateless pure query in VideoToolbox.framework.
    let (h264_hw, hevc_hw) = unsafe {
        (
            VTIsHardwareDecodeSupported(KCM_VIDEO_CODEC_TYPE_H264) != 0,
            VTIsHardwareDecodeSupported(KCM_VIDEO_CODEC_TYPE_HEVC) != 0,
        )
    };
    if !h264_hw && !hevc_hw {
        return Box::new(UnavailableOsCodec);
    }
    Box::new(MacOsVtDecoder {
        h264_hw,
        hevc_hw,
        _marker: std::ptr::null(),
    })
}
