// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Parent-side multiprocess supervisor spawning `compat-tab-helper` via
//! `os-sandbox` + `ipc-broker` (`IpcOneShotBroker`, `CHOR` v1, `PeerGuard`, `FrameMailbox`).

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::time::Duration;

use browser_abi::ipc::{
    Control, ExecutionProfile, Frame, FrameMailbox, Nonce, ProtocolError, RouteStamp, WireMessage,
    WorkerFailure, checked_frame_layout,
};
use browser_abi::sandbox::{SandboxPolicyError, SandboxProfileSpec, validate_sandbox_request};
use ipc_broker::transport::{BrokerEndpoint, IpcOneShotBroker};
use os_sandbox::{
    CHILD_PROCESS_ARG, ChildSandboxBootstrap, ContentProcessRole, SandboxError,
    SandboxResourceLimits, SandboxedChild, SandboxedSpawnConfig, UnprivilegedContentConfig,
    platform_supports_sandbox, spawn_sandboxed_process,
};
use thiserror::Error;

use crate::driver::{CompatInputEvent, validate_compat_http_url};

/// Errors returned by [`CompatHelperSupervisor`].
#[derive(Debug, Error)]
pub enum CompatSupervisorError {
    #[error("sandbox policy rejected launch: {0}")]
    SandboxPolicy(#[from] SandboxPolicyError),
    #[error("sandbox error: {0}")]
    Sandbox(#[from] SandboxError),
    #[error("IPC protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("compat URL rejected (HTTP/HTTPS only): {0}")]
    ForbiddenUrl(String),
    #[error("worker reported failure: {0:?}")]
    WorkerFailed(WorkerFailure),
    #[error("unexpected worker response")]
    UnexpectedResponse,
    #[error("child bootstrap failed: {0}")]
    BootstrapFailed(String),
    #[error("shutdown deadline exceeded")]
    ShutdownTimeout,
}

/// Launch configuration for spawning an isolated `compat-tab-helper` child process.
#[derive(Clone, Debug)]
pub struct CompatHelperConfig {
    pub executable: PathBuf,
    pub sandbox: bool,
    pub multiprocess: bool,
    pub multiprocess_compiled: bool,
    pub profile: SandboxProfileSpec,
    pub limits: SandboxResourceLimits,
    pub execution_profile: ExecutionProfile,
    pub stamp: RouteStamp,
    pub startup_timeout: Duration,
}

impl CompatHelperConfig {
    pub fn new(executable: PathBuf, stamp: RouteStamp) -> Self {
        Self {
            executable,
            sandbox: true,
            multiprocess: true,
            multiprocess_compiled: true,
            profile: SandboxProfileSpec::default(),
            limits: SandboxResourceLimits::default(),
            execution_profile: ExecutionProfile::RequireSandbox,
            stamp,
            startup_timeout: Duration::from_secs(10),
        }
    }
}

pub fn encode_nonce_hex(nonce: Nonce) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in nonce {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn decode_nonce_hex(raw: &str) -> Result<Nonce, String> {
    if raw.len() != 32 {
        return Err("expected 32 hex chars for 16-byte Nonce".to_string());
    }
    let mut out = [0u8; 16];
    let bytes = raw.as_bytes();
    for i in 0..16 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex byte {b}")),
    }
}

/// Parent-side supervisor owning the sandboxed child process, `BrokerEndpoint`,
/// active `RouteStamp`, and `FrameMailbox`.
pub struct CompatHelperSupervisor {
    child: SandboxedChild,
    endpoint: BrokerEndpoint,
    stamp: RouteStamp,
    mailbox: FrameMailbox,
    execution_profile: ExecutionProfile,
}

impl CompatHelperSupervisor {
    /// Validates sandbox admission fail-closed, spawns the child helper process via `os-sandbox`,
    /// completes the one-shot bootstrap ack, and connects the `CHOR` v1 `BrokerEndpoint`.
    pub fn spawn(config: CompatHelperConfig) -> Result<Self, CompatSupervisorError> {
        validate_sandbox_request(
            config.sandbox,
            config.multiprocess,
            config.multiprocess_compiled,
            platform_supports_sandbox(),
        )?;

        let unpriv = UnprivilegedContentConfig {
            sandbox: config.sandbox,
            multiprocess: config.multiprocess,
            profile: config.profile.clone(),
            role: ContentProcessRole::ScriptEventLoop,
        };
        let bootstrap = ChildSandboxBootstrap::prepare(unpriv, config.multiprocess_compiled)?;
        let broker = IpcOneShotBroker::new(config.stamp.session)?;

        let profile_arg = match config.execution_profile {
            ExecutionProfile::TrustedEmbedding => "trusted",
            ExecutionProfile::RequireSandbox => "sandbox",
        };
        let args = vec![
            OsString::from(CHILD_PROCESS_ARG),
            OsString::from(bootstrap.token()),
            OsString::from("--ipc-server"),
            OsString::from(broker.server_name()),
            OsString::from("--session-hex"),
            OsString::from(encode_nonce_hex(config.stamp.session)),
            OsString::from("--view"),
            OsString::from(config.stamp.view.to_string()),
            OsString::from("--generation"),
            OsString::from(config.stamp.generation.to_string()),
            OsString::from("--document"),
            OsString::from(config.stamp.document.to_string()),
            OsString::from("--viewport"),
            OsString::from(config.stamp.viewport.to_string()),
            OsString::from("--profile"),
            OsString::from(profile_arg),
        ];

        // Spawn inside KILL_ON_JOB_CLOSE Job Object; child connects one-shot IPC channels
        // before `ChildSandboxBootstrap::child_connect_and_enter` enters the OS sandbox.
        let spawn_cfg = SandboxedSpawnConfig {
            executable: config.executable,
            args,
            env: Vec::new(),
            profile: config.profile,
            limits: config.limits,
            app_container_name: "CleanRoomBrowser.WP12.CompatHelper".to_string(),
        };
        let child = spawn_sandboxed_process(
            false,
            config.multiprocess,
            config.multiprocess_compiled,
            &spawn_cfg,
        )?;

        let ack_rx = bootstrap.accept_and_dispatch()?;
        let ack = ack_rx
            .recv()
            .map_err(|e| CompatSupervisorError::BootstrapFailed(e.to_string()))?;
        if let Some(err) = ack.error {
            return Err(CompatSupervisorError::BootstrapFailed(err));
        }
        if ack.sandbox_entered != config.sandbox {
            return Err(CompatSupervisorError::BootstrapFailed(
                "worker sandbox_entered mismatch".to_string(),
            ));
        }

        let endpoint = broker.accept()?;
        Ok(Self {
            child,
            endpoint,
            stamp: config.stamp,
            mailbox: FrameMailbox::new(config.stamp),
            execution_profile: config.execution_profile,
        })
    }

    pub fn pid(&self) -> u32 {
        self.child.pid()
    }

    pub fn stamp(&self) -> RouteStamp {
        self.stamp
    }

    pub fn endpoint_mut(&mut self) -> &mut BrokerEndpoint {
        &mut self.endpoint
    }

    /// Sends `Control::Initialize` and waits for `Control::Ready`.
    pub fn initialize(
        &mut self,
        private_browsing: bool,
    ) -> Result<ExecutionProfile, CompatSupervisorError> {
        self.endpoint.send_control(
            self.stamp,
            Control::Initialize {
                profile: self.execution_profile,
                private_browsing,
            },
        )?;
        match self.endpoint.recv_verified()?.into_inner() {
            WireMessage::Control(env) => match env.message {
                Control::Ready { profile } => Ok(profile),
                Control::Failed { reason } => Err(CompatSupervisorError::WorkerFailed(reason)),
                _ => Err(CompatSupervisorError::UnexpectedResponse),
            },
            _ => Err(CompatSupervisorError::UnexpectedResponse),
        }
    }

    /// Validates `url` is strictly HTTP(S) (never Qualia/Solid) and sends `Control::Navigate`.
    pub fn navigate(&mut self, url: &str) -> Result<RouteStamp, CompatSupervisorError> {
        if validate_compat_http_url(url).is_err() {
            return Err(CompatSupervisorError::ForbiddenUrl(url.to_string()));
        }
        self.endpoint.send_control(
            self.stamp,
            Control::Navigate {
                url: url.to_string(),
            },
        )?;
        self.stamp = self.stamp.next_document()?;
        self.mailbox.invalidate(self.stamp);
        Ok(self.stamp)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), CompatSupervisorError> {
        checked_frame_layout(width, height)?;
        self.endpoint
            .send_control(self.stamp, Control::Resize { width, height })?;
        Ok(())
    }

    pub fn send_input(&mut self, event: CompatInputEvent) -> Result<(), CompatSupervisorError> {
        let msg = match event {
            CompatInputEvent::Pointer(e) => Control::InputPointer(e),
            CompatInputEvent::Wheel(e) => Control::InputWheel(e),
            CompatInputEvent::Key(e) => Control::InputKey(e),
            CompatInputEvent::Ime(e) => Control::InputIme(e),
        };
        self.endpoint.send_control(self.stamp, msg)?;
        Ok(())
    }

    pub fn set_focus(&mut self, focused: bool) -> Result<(), CompatSupervisorError> {
        self.endpoint
            .send_control(self.stamp, Control::SetFocus { focused })?;
        Ok(())
    }

    /// Requests a frame capture and verifies it against the parent `FrameMailbox` & `RouteStamp`.
    pub fn capture_frame(&mut self, capture_id: u64) -> Result<Frame, CompatSupervisorError> {
        self.mailbox.begin_capture(capture_id)?;
        self.endpoint
            .send_control(self.stamp, Control::Capture { capture_id })?;
        match self.endpoint.recv_verified()?.into_inner() {
            WireMessage::Frame(frame) => {
                self.mailbox.publish(frame)?;
                self.mailbox
                    .take()
                    .ok_or(CompatSupervisorError::UnexpectedResponse)
            }
            WireMessage::Control(env) => match env.message {
                Control::Failed { reason } => Err(CompatSupervisorError::WorkerFailed(reason)),
                _ => Err(CompatSupervisorError::UnexpectedResponse),
            },
            WireMessage::ZeroCopySurface(_) => Err(CompatSupervisorError::UnexpectedResponse),
        }
    }

    /// Sends `Control::Shutdown`, awaits `Control::Stopped`, and waits for clean child exit.
    pub fn shutdown(mut self, timeout: Duration) -> Result<ExitStatus, CompatSupervisorError> {
        self.endpoint.send_control(self.stamp, Control::Shutdown)?;
        match self.endpoint.recv_verified()?.into_inner() {
            WireMessage::Control(env) => match env.message {
                Control::Stopped => {}
                Control::Failed { reason } => {
                    return Err(CompatSupervisorError::WorkerFailed(reason));
                }
                _ => return Err(CompatSupervisorError::UnexpectedResponse),
            },
            _ => return Err(CompatSupervisorError::UnexpectedResponse),
        }
        self.endpoint.close();
        self.mailbox.close();

        match self.child.wait_with_timeout(timeout)? {
            Some(status) => Ok(status),
            None => {
                let _ = self.child.kill();
                Err(CompatSupervisorError::ShutdownTimeout)
            }
        }
    }
}
