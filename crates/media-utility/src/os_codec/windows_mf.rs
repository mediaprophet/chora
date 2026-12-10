//! Windows Media Foundation (`mfplat.dll`) FFI probe boundary (`#[allow(unsafe_code)]`).

#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};

use media_demux::CodecId;

use super::{PlatformMediaDecoder, UnavailableOsCodec};
use crate::{DecodedAudioFrame, DecodedVideoFrame, UtilityError};

type HModule = *mut c_void;
type FarProc = *const c_void;
type HResult = i32;

const MF_VERSION: u32 = 0x0002_0070;
const MFSTARTUP_LITE: u32 = 0x1;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> HModule;
    fn GetProcAddress(h_module: HModule, lp_proc_name: *const c_char) -> FarProc;
    fn FreeLibrary(h_lib_module: HModule) -> i32;
}

/// Windows Media Foundation `IMFTransform` host adapter.
///
/// Probes `mfplat.dll` (`MFStartup` / `MFShutdown`) dynamically inside the isolated utility
/// process and fails closed if hardware/platform MFT session setup is not active for raw frames.
pub struct WindowsMfDecoder {
    mfplat: HModule,
    mf_shutdown: unsafe extern "system" fn() -> HResult,
    started: bool,
}

// SAFETY: `mfplat` module handle and `MFShutdown` function pointer are process-wide and
// synchronized via `Drop` when `WindowsMfDecoder` moves onto the utility worker thread.
unsafe impl Send for WindowsMfDecoder {}

impl Drop for WindowsMfDecoder {
    fn drop(&mut self) {
        if self.started {
            // SAFETY: `self.mf_shutdown` was resolved from `mfplat.dll` and `MFStartup` succeeded.
            unsafe { (self.mf_shutdown)() };
            self.started = false;
        }
        if !self.mfplat.is_null() {
            // SAFETY: `self.mfplat` was returned by `LoadLibraryA` and has not been freed yet.
            unsafe { FreeLibrary(self.mfplat) };
            self.mfplat = std::ptr::null_mut();
        }
    }
}

impl PlatformMediaDecoder for WindowsMfDecoder {
    fn backend_name(&self) -> &'static str {
        "windows-media-foundation"
    }

    fn supports(&self, codec: CodecId) -> bool {
        self.started && matches!(codec, CodecId::H264 | CodecId::H265 | CodecId::Aac)
    }

    fn decode_video(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        packet: &[u8],
        width: u32,
        height: u32,
        _pts_us: i64,
    ) -> Result<DecodedVideoFrame, UtilityError> {
        if !self.supports(codec) {
            return Err(UtilityError::UnsupportedCodec(codec));
        }
        browser_abi::ipc::checked_frame_layout(width, height)?;
        if packet.is_empty() {
            return Err(UtilityError::OsCodec(
                "empty packet passed to Media Foundation".to_string(),
            ));
        }
        Err(UtilityError::OsCodec(
            "Media Foundation IMFTransform session requires active COM STA + sample allocator"
                .to_string(),
        ))
    }

    fn decode_audio(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        packet: &[u8],
        sample_rate: u32,
        channels: u16,
        _pts_us: i64,
    ) -> Result<DecodedAudioFrame, UtilityError> {
        if !self.supports(codec) {
            return Err(UtilityError::UnsupportedCodec(codec));
        }
        if packet.is_empty() || sample_rate == 0 || channels == 0 {
            return Err(UtilityError::OsCodec(
                "invalid AAC parameters passed to Media Foundation".to_string(),
            ));
        }
        Err(UtilityError::OsCodec(
            "Media Foundation AAC IMFTransform requires configured IMFMediaType".to_string(),
        ))
    }
}

pub fn probe_windows_mf_decoder() -> Box<dyn PlatformMediaDecoder> {
    // SAFETY: Null-terminated ASCII DLL and symbol names passed to `LoadLibraryA` / `GetProcAddress`.
    unsafe {
        let mfplat = LoadLibraryA(c"mfplat.dll".as_ptr());
        if mfplat.is_null() {
            return Box::new(UnavailableOsCodec);
        }
        let startup_ptr = GetProcAddress(mfplat, c"MFStartup".as_ptr());
        let shutdown_ptr = GetProcAddress(mfplat, c"MFShutdown".as_ptr());
        if startup_ptr.is_null() || shutdown_ptr.is_null() {
            FreeLibrary(mfplat);
            return Box::new(UnavailableOsCodec);
        }
        let mf_startup: unsafe extern "system" fn(u32, u32) -> HResult =
            std::mem::transmute(startup_ptr);
        let mf_shutdown: unsafe extern "system" fn() -> HResult = std::mem::transmute(shutdown_ptr);
        let hr = mf_startup(MF_VERSION, MFSTARTUP_LITE);
        if hr < 0 {
            FreeLibrary(mfplat);
            return Box::new(UnavailableOsCodec);
        }
        Box::new(WindowsMfDecoder {
            mfplat,
            mf_shutdown,
            started: true,
        })
    }
}
