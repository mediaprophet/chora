//! Isolated Media Utility Process (`WP-7`):
//! - Fail-closed sandbox re-validation (`validate_sandbox_request`) and `PeerGuard`/`RouteStamp` IPC framing
//! - Safe software AV1 (`rav1d 1.1.0` with `asm` disabled) + `color-transforms` YUV->RGBA8
//! - Pure-Rust Opus (`audio-opus-codec 0.5.0`)
//! - Bounded raster image decoding (`png`, `zune-jpeg`, `image-webp`, `gif`)
//! - OS-native H.264 / H.265 / AAC decoder boundary (`os_codec/`)

#![deny(unsafe_code)]

pub mod av1_rav1d;
pub mod opus_decode;
pub mod os_codec;
pub mod raster;
pub mod worker;

use browser_abi::ipc::ProtocolError;
use browser_abi::sandbox::SandboxPolicyError;
use media_demux::{CodecId, DemuxError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unified error surface for the isolated Media Utility Process.
#[derive(Debug, Error)]
pub enum UtilityError {
    #[error("sandbox admission failed: {0}")]
    Sandbox(#[from] SandboxPolicyError),
    #[error("IPC protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("demux error: {0}")]
    Demux(#[from] DemuxError),
    #[error("AV1 decode error: {0}")]
    Av1(String),
    #[error("Opus decode error: {0}")]
    Opus(String),
    #[error("raster decode error: {0}")]
    Raster(String),
    #[error("OS codec error: {0}")]
    OsCodec(String),
    #[error("unsupported codec: {0:?}")]
    UnsupportedCodec(CodecId),
    #[error("utility worker child crashed: {0}")]
    ChildCrashed(&'static str),
}

/// Decoded RGBA8 video frame bounded by `browser_abi::ipc::MAX_FRAME_BYTES` (16 MiB).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub pts_us: i64,
    pub rgba: Vec<u8>,
}

/// Decoded planar f32 PCM audio frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodedAudioFrame {
    pub sample_rate: u32,
    pub channels: usize,
    pub pts_us: i64,
    pub planes: Vec<Vec<f32>>,
}
