//! Linux VA-API / V4L2 probe boundary (`#[allow(unsafe_code)]`).

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void};

use media_demux::CodecId;

use super::{PlatformMediaDecoder, UnavailableOsCodec};
use crate::{DecodedAudioFrame, DecodedVideoFrame, UtilityError};

const RTLD_LAZY: c_int = 1;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub struct LinuxVaapiDecoder {
    libva_handle: *mut c_void,
}

// SAFETY: `libva_handle` is closed once on Drop and not shared across threads unsynchronized.
unsafe impl Send for LinuxVaapiDecoder {}

impl Drop for LinuxVaapiDecoder {
    fn drop(&mut self) {
        if !self.libva_handle.is_null() {
            // SAFETY: `libva_handle` was obtained from `dlopen` and has not been closed yet.
            unsafe { dlclose(self.libva_handle) };
            self.libva_handle = std::ptr::null_mut();
        }
    }
}

impl PlatformMediaDecoder for LinuxVaapiDecoder {
    fn backend_name(&self) -> &'static str {
        "linux-vaapi"
    }

    fn supports(&self, codec: CodecId) -> bool {
        !self.libva_handle.is_null() && matches!(codec, CodecId::H264 | CodecId::H265)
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
            "VA-API surface decode requires DRM render node display initialization".to_string(),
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

pub fn probe_linux_vaapi_decoder() -> Box<dyn PlatformMediaDecoder> {
    if !std::path::Path::new("/dev/dri/renderD128").exists() {
        return Box::new(UnavailableOsCodec);
    }
    // SAFETY: Null-terminated ASCII shared-object name passed to `dlopen`.
    let handle = unsafe { dlopen(c"libva.so.2".as_ptr(), RTLD_LAZY) };
    if handle.is_null() {
        return Box::new(UnavailableOsCodec);
    }
    Box::new(LinuxVaapiDecoder {
        libva_handle: handle,
    })
}
