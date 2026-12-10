// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Fail-closed sandbox admission and one-shot child bootstrap handshake (100% safe Rust).

use crate::{SandboxError, enter_sandbox, platform_supports_sandbox, validate_profile_paths};
use browser_abi::sandbox::{SandboxPolicyError, SandboxProfileSpec, validate_sandbox_request};
use ipc_channel::ipc::{self, IpcOneShotServer, IpcReceiver, IpcSender};
use serde::{Deserialize, Serialize};
use std::io;

/// Command-line flag passed to a spawned content/service-worker process.
pub const CHILD_PROCESS_ARG: &str = "--content-process";

/// Converts a `SandboxPolicyError` into `std::io::Error` with `ErrorKind::Unsupported`
/// matching Spec 06 §1.1.
pub fn policy_error_to_io(error: SandboxPolicyError) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, error)
}

/// Role of the unprivileged child process receiving bootstrap options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentProcessRole {
    ScriptEventLoop,
    ServiceWorker,
}

/// Configuration transferred over the one-shot IPC channel during child startup.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnprivilegedContentConfig {
    pub sandbox: bool,
    pub multiprocess: bool,
    pub profile: SandboxProfileSpec,
    pub role: ContentProcessRole,
}

/// Parent-to-child one-shot bootstrap packet.
#[derive(Debug, Serialize, Deserialize)]
pub struct ChildBootstrapPacket {
    pub config: UnprivilegedContentConfig,
    pub ack_sender: Option<IpcSender<ChildBootstrapAck>>,
}

/// Child-to-parent acknowledgment emitted only after child re-validation and OS sandbox entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildBootstrapAck {
    pub sandbox_entered: bool,
    pub error: Option<String>,
}

/// One-shot `ipc-channel` bootstrapper implementing Spec 06 §2.3.
pub struct ChildSandboxBootstrap {
    server: IpcOneShotServer<IpcSender<ChildBootstrapPacket>>,
    token: String,
    config: UnprivilegedContentConfig,
}

impl ChildSandboxBootstrap {
    /// Evaluates fail-closed admission BEFORE creating any IPC server or spawning a child.
    pub fn prepare(
        config: UnprivilegedContentConfig,
        multiprocess_compiled: bool,
    ) -> Result<Self, SandboxError> {
        validate_sandbox_request(
            config.sandbox,
            config.multiprocess,
            multiprocess_compiled,
            platform_supports_sandbox(),
        )?;
        validate_profile_paths(&config.profile)?;

        let (server, token) = IpcOneShotServer::new().map_err(SandboxError::Spawn)?;
        Ok(Self {
            server,
            token,
            config,
        })
    }

    /// Returns the `--content-process <token>` argument pair to pass to the child process.
    pub fn child_args(&self) -> [&str; 2] {
        [CHILD_PROCESS_ARG, &self.token]
    }

    /// Returns the one-shot IPC server name token.
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Accepts the child's one-shot connection, transmits `UnprivilegedContentConfig`,
    /// and returns a receiver for the child's post-sandbox acknowledgment.
    pub fn accept_and_dispatch(self) -> Result<IpcReceiver<ChildBootstrapAck>, SandboxError> {
        let (_rx, child_tx) = self
            .server
            .accept()
            .map_err(|e| SandboxError::Ipc(e.to_string()))?;
        let (ack_tx, ack_rx) = ipc::channel().map_err(SandboxError::Spawn)?;
        let packet = ChildBootstrapPacket {
            config: self.config,
            ack_sender: Some(ack_tx),
        };
        child_tx
            .send(packet)
            .map_err(|e| SandboxError::Ipc(e.to_string()))?;
        Ok(ack_rx)
    }

    /// Child-side one-shot handshake: connects to `token`, receives `UnprivilegedContentConfig`,
    /// **re-validates** `validate_sandbox_request`, enters the OS sandbox if `sandbox == true`,
    /// and sends `ChildBootstrapAck` before returning control to the content runtime.
    pub fn child_connect_and_enter(
        token: &str,
        multiprocess_compiled: bool,
    ) -> Result<UnprivilegedContentConfig, SandboxError> {
        let server_tx: IpcSender<IpcSender<ChildBootstrapPacket>> =
            IpcSender::connect(token.to_string()).map_err(SandboxError::Spawn)?;
        let (tx, rx) = ipc::channel().map_err(SandboxError::Spawn)?;
        server_tx
            .send(tx)
            .map_err(|e| SandboxError::Ipc(e.to_string()))?;

        let packet = rx.recv().map_err(|e| SandboxError::Ipc(e.to_string()))?;
        let cfg = packet.config;

        let check = (|| -> Result<(), SandboxError> {
            validate_sandbox_request(
                cfg.sandbox,
                cfg.multiprocess,
                multiprocess_compiled,
                platform_supports_sandbox(),
            )?;
            validate_profile_paths(&cfg.profile)?;
            if cfg.sandbox {
                enter_sandbox(&cfg.profile)?;
            }
            Ok(())
        })();

        if let Err(err) = check {
            if let Some(ack) = packet.ack_sender {
                let _ = ack.send(ChildBootstrapAck {
                    sandbox_entered: false,
                    error: Some(err.to_string()),
                });
            }
            return Err(err);
        }

        if let Some(ack) = packet.ack_sender {
            ack.send(ChildBootstrapAck {
                sandbox_entered: cfg.sandbox,
                error: None,
            })
            .map_err(|e| SandboxError::Ipc(e.to_string()))?;
        }
        Ok(cfg)
    }
}
