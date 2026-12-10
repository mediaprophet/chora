//! Clean-room W3C WebAudio 128-sample render quantum engine (`WP-7`).
//!
//! Zero `unsafe`, zero custom HRTF/spatial/filter/FFT DSP kernels (`qualia-audio` +
//! `etalon-signal` supply all signal primitives; `audio-device-cpal` supplies optional
//! native host playback).

#![forbid(unsafe_code)]

pub mod context;
pub mod graph;
pub mod nodes;
pub mod param;
pub mod sink;
pub mod spatial;

pub use context::{AudioContext, OfflineAudioContext};
pub use graph::{AudioGraph, AudioNodeId};
pub use nodes::{
    AnalyserNode, AudioBuffer, AudioBufferSourceNode, AudioNodeKind, BiquadFilterNode,
    BiquadFilterType, ChannelMergerNode, ChannelSplitterNode, DelayNode, DynamicsCompressorNode,
    GainNode, OscillatorNode, OscillatorType,
};
pub use param::{AudioParam, ParamEvent};
pub use sink::AudioRingBuffer;
pub use spatial::{PannerDistanceModel, PannerNode, PanningModel};

use thiserror::Error;

/// W3C WebAudio render quantum size (128 sample frames per block).
pub const RENDER_QUANTUM_FRAMES: usize = 128;

/// Maximum graph nodes permitted in one WebAudio graph (DoS safety bound).
pub const MAX_GRAPH_NODES: usize = 1024;

/// Unified WebAudio error surface.
#[derive(Debug, Error)]
pub enum WebAudioError {
    #[error("invalid WebAudio parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("non-finite audio value")]
    NonFinite,
    #[error("graph node limit exceeded")]
    TooManyNodes,
    #[error("unknown node id {0:?}")]
    UnknownNode(AudioNodeId),
    #[error("cycle detected in audio graph")]
    CycleDetected,
    #[error("signal DSP error: {0}")]
    Signal(String),
    #[error("audio sink error: {0}")]
    Sink(String),
}
