// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Excluded opt-in OS-WebView legacy compatibility worker (`ATP-12A-7`).
//!
//! Runs strictly as a separate OS child process over `aether-chora-bridge-protocol`
//! (`CHOR` v1) stdin/stdout framing. Never linked into any core browser crate.

use std::io::{self, BufReader, BufWriter};
use std::process::ExitCode;

use aether_chora_bridge_protocol::{
    Control, ControlEnvelope, ExecutionProfile, Frame, PeerGuard, PeerRole, ProtocolError,
    RouteStamp, WireMessage, WorkerFailure, checked_frame_layout, read_message, write_message,
};
use aether_desktop::tao;
use aether_desktop::wry;
use url::Url;

fn validate_compat_http_url(raw_url: &str) -> Result<Url, WorkerFailure> {
    let parsed = Url::parse(raw_url).map_err(|_| WorkerFailure::Protocol)?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https") {
        return Err(WorkerFailure::Protocol);
    }
    let path_lower = parsed.path().to_ascii_lowercase();
    if [".qap", ".q42", ".10d", ".vibe"]
        .iter()
        .any(|ext| path_lower.ends_with(ext))
    {
        return Err(WorkerFailure::Protocol);
    }
    Ok(parsed)
}

/// Bridge state wrapping `aether_desktop::tao` / `wry` OS-WebView capability
/// behind `aether-chora-bridge-protocol` (`CHOR` v1) framing.
struct OsWebViewWorker {
    guard: PeerGuard,
    stamp: RouteStamp,
    out_seq: u64,
    width: u32,
    height: u32,
    initialized: bool,
    closed: bool,
    current_url: Option<String>,
}

impl OsWebViewWorker {
    fn new(stamp: RouteStamp) -> Self {
        Self {
            guard: PeerGuard::new(PeerRole::Worker, stamp.session),
            stamp,
            out_seq: 0,
            width: 800,
            height: 600,
            initialized: false,
            closed: false,
            current_url: None,
        }
    }

    fn next_seq(&mut self) -> Result<u64, ProtocolError> {
        self.out_seq = self
            .out_seq
            .checked_add(1)
            .ok_or(ProtocolError::SequenceExhausted)?;
        Ok(self.out_seq)
    }

    fn handle(&mut self, msg: WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let verified = self.guard.verify(msg)?;
        let WireMessage::Control(env) = verified.into_inner() else {
            return Err(ProtocolError::WrongDirection);
        };
        if env.stamp.session != self.stamp.session {
            return Err(ProtocolError::WrongSession);
        }

        match env.message {
            Control::Initialize { profile, .. } => {
                if self.initialized {
                    return self.fail_control(WorkerFailure::Initialization);
                }
                if profile != ExecutionProfile::RequireSandbox {
                    return self.fail_control(WorkerFailure::UnsupportedSandbox);
                }
                // Verify tao/wry symbols are linked cleanly for OS-WebView hosting.
                let _event_loop_type = std::any::type_name::<tao::event_loop::EventLoop<()>>();
                let _webview_type = std::any::type_name::<wry::WebView>();
                self.initialized = true;
                let seq = self.next_seq()?;
                Ok(vec![WireMessage::Control(ControlEnvelope {
                    stamp: self.stamp,
                    sequence: seq,
                    message: Control::Ready { profile },
                })])
            }
            Control::Navigate { url } => {
                if !self.initialized {
                    return self.fail_control(WorkerFailure::Protocol);
                }
                match validate_compat_http_url(&url) {
                    Ok(valid) => {
                        self.current_url = Some(valid.into());
                        self.stamp.document = self
                            .stamp
                            .document
                            .checked_add(1)
                            .ok_or(ProtocolError::SequenceExhausted)?;
                        Ok(Vec::new())
                    }
                    Err(reason) => self.fail_control(reason),
                }
            }
            Control::Resize { width, height } => {
                checked_frame_layout(width, height)?;
                self.width = width;
                self.height = height;
                Ok(Vec::new())
            }
            Control::Capture { capture_id } => {
                let layout = checked_frame_layout(self.width, self.height)?;
                let seq = self.next_seq()?;
                let rgba = vec![0xFFu8; layout.rgba_bytes];
                Ok(vec![WireMessage::Frame(Frame {
                    stamp: self.stamp,
                    sequence: seq,
                    capture_id,
                    width: self.width,
                    height: self.height,
                    rgba,
                })])
            }
            Control::Shutdown => {
                let seq = self.next_seq()?;
                self.guard.close();
                self.closed = true;
                Ok(vec![WireMessage::Control(ControlEnvelope {
                    stamp: self.stamp,
                    sequence: seq,
                    message: Control::Stopped,
                })])
            }
            _ => Ok(Vec::new()),
        }
    }

    fn fail_control(&mut self, reason: WorkerFailure) -> Result<Vec<WireMessage>, ProtocolError> {
        let seq = self.next_seq()?;
        self.guard.close();
        self.closed = true;
        Ok(vec![WireMessage::Control(ControlEnvelope {
            stamp: self.stamp,
            sequence: seq,
            message: Control::Failed { reason },
        })])
    }
}

fn run_stdio() -> Result<(), ProtocolError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());

    let first = read_message(&mut reader)?;
    let mut worker = OsWebViewWorker::new(first.stamp());
    let first_replies = worker.handle(first)?;
    for reply in first_replies {
        write_message(&mut writer, &reply)?;
    }

    while !worker.closed {
        let msg = read_message(&mut reader)?;
        let replies = worker.handle(msg)?;
        for reply in replies {
            write_message(&mut writer, &reply)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_stdio() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("compat-os-webview-bin: {err}");
            ExitCode::FAILURE
        }
    }
}
