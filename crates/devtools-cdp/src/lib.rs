#![forbid(unsafe_code)]
//! Clean-room Chrome DevTools Protocol (`CDP`) router and multi-domain inspector
//! (`DOM`, `CSS`, `Debugger`, `Runtime`, `Profiler`, `HeapProfiler`, `Network`,
//! `Etalon`, `WebNN`, and `Qualia`).

pub mod dom_css;
pub mod etalon_gpu;
pub mod network;
pub mod ports;
pub mod protocol;
pub mod qualia;
pub mod v8_debug;
pub mod webnn;

pub use etalon_gpu::{LiveEtalonGpuDebugAdapter, WgslInspectionReport, inspect_wgsl_source};
pub use network::InMemoryNetworkTraceCollector;
pub use protocol::{
    CDP_CAPABILITY_DENIED, CdpEvent, CdpHostBackend, CdpRequest, CdpResponse, CdpRouter,
    CdpRpcError, CdpSessionState, JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST, JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR, LoopbackEndpoint,
    LoopbackTransportError,
};
pub use qualia::SanctuaryQualiaInspectorAdapter;
pub use v8_debug::JsV8ScriptDebugAdapter;
pub use webnn::InMemoryWebNnInspector;
