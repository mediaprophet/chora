//! Isolated OS-native H.264 / H.265 (HEVC) / AAC decoder FFI boundary (`ATP-7B-5`).
//!
//! All platform FFI lives strictly inside `os_codec/` inside the sandboxed Media Utility Process.

#[cfg(target_os = "linux")]
pub mod linux_vaapi;
#[cfg(target_os = "macos")]
pub mod macos_vt;
#[cfg(target_os = "windows")]
pub mod windows_mf;

use browser_abi::ipc::checked_frame_layout;
use media_demux::CodecId;

use crate::{DecodedAudioFrame, DecodedVideoFrame, UtilityError};

/// Safe trait implemented by OS-native and test-injectable hardware/platform codec backends.
pub trait PlatformMediaDecoder: Send {
    fn backend_name(&self) -> &'static str;
    fn supports(&self, codec: CodecId) -> bool;

    fn decode_video(
        &mut self,
        codec: CodecId,
        extra_data: &[u8],
        packet: &[u8],
        width: u32,
        height: u32,
        pts_us: i64,
    ) -> Result<DecodedVideoFrame, UtilityError>;

    fn decode_audio(
        &mut self,
        codec: CodecId,
        extra_data: &[u8],
        packet: &[u8],
        sample_rate: u32,
        channels: u16,
        pts_us: i64,
    ) -> Result<DecodedAudioFrame, UtilityError>;
}

/// Fail-closed backend used when no qualified OS codec / hardware driver is available.
#[derive(Debug, Default)]
pub struct UnavailableOsCodec;

impl PlatformMediaDecoder for UnavailableOsCodec {
    fn backend_name(&self) -> &'static str {
        "unavailable-os-codec"
    }

    fn supports(&self, _codec: CodecId) -> bool {
        false
    }

    fn decode_video(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        _packet: &[u8],
        _width: u32,
        _height: u32,
        _pts_us: i64,
    ) -> Result<DecodedVideoFrame, UtilityError> {
        Err(UtilityError::UnsupportedCodec(codec))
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

/// Deterministic mock OS codec backend for CI and utility-process crash/restart isolation tests.
#[derive(Debug, Clone)]
pub struct MockOsCodecBackend {
    pub allow_h264: bool,
    pub allow_h265: bool,
    pub allow_aac: bool,
    pub crash_on_magic: Option<Vec<u8>>,
    pub decode_calls: u64,
}

impl Default for MockOsCodecBackend {
    fn default() -> Self {
        Self {
            allow_h264: true,
            allow_h265: true,
            allow_aac: true,
            crash_on_magic: None,
            decode_calls: 0,
        }
    }
}

impl PlatformMediaDecoder for MockOsCodecBackend {
    fn backend_name(&self) -> &'static str {
        "mock-os-codec"
    }

    fn supports(&self, codec: CodecId) -> bool {
        match codec {
            CodecId::H264 => self.allow_h264,
            CodecId::H265 => self.allow_h265,
            CodecId::Aac => self.allow_aac,
            _ => false,
        }
    }

    fn decode_video(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        packet: &[u8],
        width: u32,
        height: u32,
        pts_us: i64,
    ) -> Result<DecodedVideoFrame, UtilityError> {
        if !self.supports(codec) {
            return Err(UtilityError::UnsupportedCodec(codec));
        }
        if packet.is_empty() {
            return Err(UtilityError::OsCodec("empty video packet".to_string()));
        }
        if let Some(ref magic) = self.crash_on_magic
            && packet.starts_with(magic)
        {
            return Err(UtilityError::ChildCrashed("simulated OS codec child crash"));
        }
        let layout = checked_frame_layout(width, height)?;
        // Validate NAL boundaries with bitstream-codec when Annex-B start codes are present.
        if packet.starts_with(&[0, 0, 1]) || packet.starts_with(&[0, 0, 0, 1]) {
            let nals = bitstream_codec::annexb_nals(packet);
            if nals.is_empty() {
                return Err(UtilityError::OsCodec("no Annex-B NAL units".to_string()));
            }
        }
        self.decode_calls += 1;
        let fill = packet[0];
        let mut rgba = vec![fill; layout.rgba_bytes];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        Ok(DecodedVideoFrame {
            width,
            height,
            pts_us,
            rgba,
        })
    }

    fn decode_audio(
        &mut self,
        codec: CodecId,
        _extra_data: &[u8],
        packet: &[u8],
        sample_rate: u32,
        channels: u16,
        pts_us: i64,
    ) -> Result<DecodedAudioFrame, UtilityError> {
        if !self.supports(codec) {
            return Err(UtilityError::UnsupportedCodec(codec));
        }
        if packet.is_empty() || sample_rate == 0 || channels == 0 || channels > 8 {
            return Err(UtilityError::OsCodec("invalid AAC frame input".to_string()));
        }
        if let Some(ref magic) = self.crash_on_magic
            && packet.starts_with(magic)
        {
            return Err(UtilityError::ChildCrashed("simulated OS audio codec crash"));
        }
        self.decode_calls += 1;
        let amp = f32::from(packet[0]) / 255.0 * 0.25;
        let planes = vec![vec![amp; 1024]; usize::from(channels)];
        Ok(DecodedAudioFrame {
            sample_rate,
            channels: usize::from(channels),
            pts_us,
            planes,
        })
    }
}

/// Probes the host OS media decoder or falls back fail-closed to [`UnavailableOsCodec`].
pub fn default_platform_decoder() -> Box<dyn PlatformMediaDecoder> {
    #[cfg(target_os = "windows")]
    {
        return windows_mf::probe_windows_mf_decoder();
    }
    #[cfg(target_os = "macos")]
    {
        return macos_vt::probe_macos_vt_decoder();
    }
    #[cfg(target_os = "linux")]
    {
        return linux_vaapi::probe_linux_vaapi_decoder();
    }
    #[allow(unreachable_code)]
    Box::new(UnavailableOsCodec)
}
