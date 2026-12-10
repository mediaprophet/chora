//! Clean-room bounded container sniffer and ISOBMFF / Matroska / WebM / Ogg demuxer (`WP-7`).
//!
//! Zero `unsafe`, zero custom container parsers (`iso-bmff`, `matroska-demuxer`, `webm-iterable`,
//! and `media-ogg` are wrapped with fail-closed [`DemuxLimits`] enforcement).

#![forbid(unsafe_code)]

pub mod isobmff;
pub mod matroska;
pub mod ogg;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Detected container format from magic-byte sniffing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContainerFormat {
    IsoBmff,
    Matroska,
    WebM,
    Ogg,
}

/// Normalized track kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackKind {
    Video,
    Audio,
    Subtitle,
    Unknown,
}

/// Normalized codec identifier across ISOBMFF, Matroska/WebM, and Ogg.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CodecId {
    Av1,
    H264,
    H265,
    Vp8,
    Vp9,
    Opus,
    Vorbis,
    Aac,
    Pcm,
    Flac,
    Theora,
    WebVtt,
    Tx3g,
    Unknown,
}

/// Fail-closed resource and structural bounds enforced across all demuxers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemuxLimits {
    pub max_input_bytes: usize,
    pub max_tracks: usize,
    pub max_packets: usize,
    pub max_packet_bytes: usize,
    pub max_cue_entries: usize,
    pub max_extra_data_bytes: usize,
    pub max_box_depth: usize,
}

impl Default for DemuxLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 128 * 1024 * 1024,
            max_tracks: 32,
            max_packets: 200_000,
            max_packet_bytes: 16 * 1024 * 1024,
            max_cue_entries: 65_536,
            max_extra_data_bytes: 1024 * 1024,
            max_box_depth: 16,
        }
    }
}

/// Demuxer error surface (always fail-closed on malformed/oversized inputs).
#[derive(Debug, Error)]
pub enum DemuxError {
    #[error("empty media input")]
    EmptyInput,
    #[error("unsupported or unrecognized container magic bytes")]
    UnsupportedContainer,
    #[error("demux limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("malformed or truncated container: {0}")]
    Malformed(&'static str),
    #[error("ISOBMFF demux failed: {0}")]
    IsoBmff(String),
    #[error("Matroska/WebM demux failed: {0}")]
    Matroska(String),
    #[error("Ogg demux failed: {0}")]
    Ogg(String),
}

/// Normalized color metadata attached to a video track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorMetadata {
    pub matrix_coefficients: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub primaries: Option<u8>,
    pub full_range: Option<bool>,
    pub bits_per_channel: Option<u8>,
}

/// Video track properties.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub alpha_mode: bool,
    pub color: Option<ColorMetadata>,
}

/// Audio track properties.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: Option<u8>,
    pub pre_skip_samples: u32,
    pub codec_delay_ns: u64,
    pub seek_pre_roll_ns: u64,
}

/// Normalized track metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemuxedTrack {
    pub id: u32,
    pub kind: TrackKind,
    pub codec: CodecId,
    pub timescale_num: u64,
    pub timescale_den: u32,
    pub video: Option<VideoInfo>,
    pub audio: Option<AudioInfo>,
    pub extra_data: Vec<u8>,
}

/// Normalized elementary-stream packet emitted by any container demuxer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemuxedPacket {
    pub track_id: u32,
    pub pts_us: i64,
    pub dts_us: i64,
    pub duration_us: u64,
    pub sample_index: u64,
    pub keyframe: bool,
    pub discard: bool,
    pub data: Vec<u8>,
}

/// Complete demuxed container output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemuxedMedia {
    pub format: ContainerFormat,
    pub duration_us: Option<u64>,
    pub tracks: Vec<DemuxedTrack>,
    pub packets: Vec<DemuxedPacket>,
    pub warnings: Vec<String>,
}

/// Sniff container format from leading magic bytes.
#[must_use]
pub fn sniff_container(head: &[u8]) -> Option<ContainerFormat> {
    if media_ogg::sniff(head) {
        return Some(ContainerFormat::Ogg);
    }
    if head.len() >= 4 && head[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        // Scan up to the first 128 bytes for the EBML DocType "webm".
        let probe_len = head.len().min(128);
        if head[..probe_len].windows(4).any(|w| w == b"webm") {
            return Some(ContainerFormat::WebM);
        }
        return Some(ContainerFormat::Matroska);
    }
    if head.len() >= 12 {
        let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let fourcc = &head[4..8];
        if (size32 == 1 || size32 >= 8)
            && matches!(fourcc, b"ftyp" | b"moov" | b"styp" | b"sidx" | b"moof")
        {
            return Some(ContainerFormat::IsoBmff);
        }
    }
    None
}

/// Sniff and demux an entire container byte buffer under `limits`.
pub fn demux_bytes(bytes: &[u8], limits: &DemuxLimits) -> Result<DemuxedMedia, DemuxError> {
    if bytes.is_empty() {
        return Err(DemuxError::EmptyInput);
    }
    if bytes.len() > limits.max_input_bytes {
        return Err(DemuxError::LimitExceeded("max_input_bytes"));
    }
    match sniff_container(bytes).ok_or(DemuxError::UnsupportedContainer)? {
        ContainerFormat::IsoBmff => isobmff::demux_isobmff(bytes, limits),
        ContainerFormat::Matroska | ContainerFormat::WebM => {
            matroska::demux_matroska(bytes, limits)
        }
        ContainerFormat::Ogg => ogg::demux_ogg(bytes, limits),
    }
}

pub(crate) fn scale_ticks_to_us(ticks: i64, num: u64, den: u32) -> i64 {
    if den == 0 || num == 0 {
        return 0;
    }
    let scaled = (i128::from(ticks) * i128::from(num) * 1_000_000) / i128::from(den);
    i64::try_from(scaled).unwrap_or(if scaled < 0 { i64::MIN } else { i64::MAX })
}

pub(crate) fn scale_u64_ticks_to_us(ticks: u64, num: u64, den: u32) -> u64 {
    if den == 0 || num == 0 {
        return 0;
    }
    let scaled = (u128::from(ticks) * u128::from(num) * 1_000_000) / u128::from(den);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_known_containers_and_rejects_unknown_or_empty() {
        assert_eq!(sniff_container(b""), None);
        assert_eq!(sniff_container(b"RIFF\x00\x00\x00\x00WEBP"), None);

        let mut ftyp = vec![0, 0, 0, 20];
        ftyp.extend_from_slice(b"ftypisom\x00\x00\x02\x00isom");
        assert_eq!(sniff_container(&ftyp), Some(ContainerFormat::IsoBmff));

        let mut webm = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x82, 0x84];
        webm.extend_from_slice(b"webm");
        assert_eq!(sniff_container(&webm), Some(ContainerFormat::WebM));

        let mut mkv = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x82, 0x88];
        mkv.extend_from_slice(b"matroska");
        assert_eq!(sniff_container(&mkv), Some(ContainerFormat::Matroska));

        let mut ogg = vec![0u8; 27];
        ogg[..5].copy_from_slice(b"OggS\x00");
        assert_eq!(sniff_container(&ogg), Some(ContainerFormat::Ogg));

        assert!(matches!(
            demux_bytes(b"", &DemuxLimits::default()),
            Err(DemuxError::EmptyInput)
        ));
        assert!(matches!(
            demux_bytes(b"NOT_MEDIA_123456", &DemuxLimits::default()),
            Err(DemuxError::UnsupportedContainer)
        ));
    }
}
