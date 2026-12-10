// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Parent-side `CompatTabClient` launching the isolated `compat-tab-helper` child binary
//! strictly over `os-sandbox` + `ipc-broker` (`CHOR` v1), with zero Cargo linkage to
//! `compat-tab-helper`, `aether-desktop`, `wry`, or `tao` (`ATP-12A-6`).

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::time::Duration;

use browser_abi::ipc::{
    Control, ExecutionProfile, Frame, FrameMailbox, Nonce, RouteStamp, WireMessage,
    checked_frame_layout,
};
use browser_abi::sandbox::{SandboxProfileSpec, validate_sandbox_request};
use ipc_broker::transport::{BrokerEndpoint, IpcOneShotBroker};
use os_sandbox::{
    CHILD_PROCESS_ARG, ChildSandboxBootstrap, ContentProcessRole, SandboxResourceLimits,
    SandboxedChild, SandboxedSpawnConfig, UnprivilegedContentConfig, platform_supports_sandbox,
    spawn_sandboxed_process,
};

use crate::router::{CompatAllowlist, RouterError, validate_compat_target};

fn encode_nonce_hex(nonce: Nonce) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in nonce {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Launch configuration for spawning an external `compat-tab-helper` process.
#[derive(Clone, Debug)]
pub struct CompatClientConfig {
    pub helper_executable: PathBuf,
    pub sandbox: bool,
    pub multiprocess: bool,
    pub multiprocess_compiled: bool,
    pub profile: SandboxProfileSpec,
    pub limits: SandboxResourceLimits,
    pub execution_profile: ExecutionProfile,
    pub stamp: RouteStamp,
}

impl CompatClientConfig {
    pub fn new(helper_executable: PathBuf, stamp: RouteStamp) -> Self {
        Self {
            helper_executable,
            sandbox: true,
            multiprocess: true,
            multiprocess_compiled: true,
            profile: SandboxProfileSpec::default(),
            limits: SandboxResourceLimits::default(),
            execution_profile: ExecutionProfile::RequireSandbox,
            stamp,
        }
    }
}

/// Parent-side isolated compatibility tab handle communicating exclusively over `CHOR` v1 pipes.
pub struct CompatTabClient {
    child: SandboxedChild,
    endpoint: BrokerEndpoint,
    stamp: RouteStamp,
    mailbox: FrameMailbox,
    shut_down: bool,
}

impl CompatTabClient {
    /// Launches `compat-tab-helper` for an explicit allowlisted `http(s)` target URL.
    ///
    /// Fails closed with [`RouterError::ForbiddenCompatScheme`] on any non-HTTP(S) scheme
    /// or Qualia/Solid artifact before touching OS handles or IPC.
    pub fn launch(
        config: CompatClientConfig,
        initial_url: &str,
        compat_overrides: &CompatAllowlist,
        private_browsing: bool,
    ) -> Result<Self, RouterError> {
        let override_rule = validate_compat_target(initial_url, None, compat_overrides)?;

        validate_sandbox_request(
            config.sandbox,
            config.multiprocess,
            config.multiprocess_compiled,
            platform_supports_sandbox(),
        )
        .map_err(|e| RouterError::Compat(e.to_string()))?;

        let unpriv = UnprivilegedContentConfig {
            sandbox: config.sandbox,
            multiprocess: config.multiprocess,
            profile: config.profile.clone(),
            role: ContentProcessRole::ScriptEventLoop,
        };
        let bootstrap = ChildSandboxBootstrap::prepare(unpriv, config.multiprocess_compiled)
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        let broker = IpcOneShotBroker::new(config.stamp.session)
            .map_err(|e| RouterError::Compat(e.to_string()))?;

        let profile_arg = match override_rule.profile {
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

        let spawn_cfg = SandboxedSpawnConfig {
            executable: config.helper_executable,
            args,
            env: Vec::new(),
            profile: config.profile,
            limits: config.limits,
            app_container_name: "CleanRoomBrowser.WP12.CompatClient".to_string(),
        };
        let child = spawn_sandboxed_process(
            false,
            config.multiprocess,
            config.multiprocess_compiled,
            &spawn_cfg,
        )
        .map_err(|e| RouterError::Compat(e.to_string()))?;

        let ack_rx = bootstrap
            .accept_and_dispatch()
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        let ack = ack_rx
            .recv()
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        if let Some(err) = ack.error {
            return Err(RouterError::Compat(format!(
                "child bootstrap failed: {err}"
            )));
        }
        if ack.sandbox_entered != config.sandbox {
            return Err(RouterError::Compat(
                "worker sandbox_entered mismatch".to_string(),
            ));
        }

        let mut endpoint = broker
            .accept()
            .map_err(|e| RouterError::Compat(e.to_string()))?;

        endpoint
            .send_control(
                config.stamp,
                Control::Initialize {
                    profile: override_rule.profile,
                    private_browsing,
                },
            )
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        match endpoint
            .recv_verified()
            .map_err(|e| RouterError::Compat(e.to_string()))?
            .into_inner()
        {
            WireMessage::Control(env) if matches!(env.message, Control::Ready { .. }) => {}
            other => {
                return Err(RouterError::Compat(format!(
                    "expected Ready from compat worker, got {other:?}"
                )));
            }
        }

        let mut client = Self {
            child,
            endpoint,
            stamp: config.stamp,
            mailbox: FrameMailbox::new(config.stamp),
            shut_down: false,
        };
        client.navigate(initial_url, compat_overrides)?;
        Ok(client)
    }

    pub fn pid(&self) -> u32 {
        self.child.pid()
    }

    pub fn stamp(&self) -> RouteStamp {
        self.stamp
    }

    pub fn navigate(
        &mut self,
        url: &str,
        compat_overrides: &CompatAllowlist,
    ) -> Result<RouteStamp, RouterError> {
        let _ = validate_compat_target(url, None, compat_overrides)?;
        self.endpoint
            .send_control(
                self.stamp,
                Control::Navigate {
                    url: url.to_string(),
                },
            )
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        self.stamp = self
            .stamp
            .next_document()
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        self.mailbox.invalidate(self.stamp);
        Ok(self.stamp)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RouterError> {
        checked_frame_layout(width, height).map_err(|e| RouterError::Compat(e.to_string()))?;
        self.endpoint
            .send_control(self.stamp, Control::Resize { width, height })
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        Ok(())
    }

    pub fn capture_frame(&mut self, capture_id: u64) -> Result<Frame, RouterError> {
        self.mailbox
            .begin_capture(capture_id)
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        self.endpoint
            .send_control(self.stamp, Control::Capture { capture_id })
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        match self
            .endpoint
            .recv_verified()
            .map_err(|e| RouterError::Compat(e.to_string()))?
            .into_inner()
        {
            WireMessage::Frame(frame) => {
                self.mailbox
                    .publish(frame)
                    .map_err(|e| RouterError::Compat(e.to_string()))?;
                self.mailbox
                    .take()
                    .ok_or_else(|| RouterError::Compat("missing frame after publish".to_string()))
            }
            other => Err(RouterError::Compat(format!(
                "expected Frame from compat worker, got {other:?}"
            ))),
        }
    }

    pub fn shutdown(mut self, timeout: Duration) -> Result<ExitStatus, RouterError> {
        self.endpoint
            .send_control(self.stamp, Control::Shutdown)
            .map_err(|e| RouterError::Compat(e.to_string()))?;
        match self
            .endpoint
            .recv_verified()
            .map_err(|e| RouterError::Compat(e.to_string()))?
            .into_inner()
        {
            WireMessage::Control(env) if matches!(env.message, Control::Stopped) => {}
            other => {
                return Err(RouterError::Compat(format!(
                    "expected Stopped from compat worker, got {other:?}"
                )));
            }
        }
        self.endpoint.close();
        self.mailbox.close();
        self.shut_down = true;
        match self
            .child
            .wait_with_timeout(timeout)
            .map_err(|e| RouterError::Compat(e.to_string()))?
        {
            Some(status) => Ok(status),
            None => {
                let _ = self.child.kill();
                Err(RouterError::Compat(
                    "compat-tab-helper shutdown deadline exceeded".to_string(),
                ))
            }
        }
    }
}

impl Drop for CompatTabClient {
    fn drop(&mut self) {
        if !self.shut_down {
            self.endpoint.close();
            self.mailbox.close();
            let _ = self.child.kill();
        }
    }
}
