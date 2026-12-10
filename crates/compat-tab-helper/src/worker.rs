// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Out-of-process worker event loop enforcing `validate_sandbox_request`, `PeerGuard`,
//! `RouteStamp` epoch validation, `FrameMailbox` (`MAX_FRAME_BYTES = 16 MiB`), and
//! fail-closed `Control` dispatch (`ATP-12A-5`).

use std::io::{Read, Write};

use browser_abi::ipc::{
    Control, ControlEnvelope, ExecutionProfile, Frame, FrameMailbox, PeerGuard, PeerRole,
    ProtocolError, RouteStamp, Sequence, WireMessage, WorkerFailure, checked_frame_layout,
};
use browser_abi::sandbox::{SandboxPolicyError, validate_sandbox_request};
use ipc_broker::protocol_bridge::{read_chor_message, write_chor_message};
use ipc_broker::transport::BrokerEndpoint;
use thiserror::Error;

use crate::driver::{CompatInputEvent, CompatWebViewDriver, validate_compat_http_url};

/// Startup error when sandbox preconditions cannot be satisfied (fail-closed).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WorkerStartupError {
    #[error("sandbox policy rejected startup: {0}")]
    Sandbox(#[from] SandboxPolicyError),
}

/// Configuration validated fail-closed before admitting any worker IPC traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompatWorkerConfig {
    pub sandbox: bool,
    pub multiprocess: bool,
    pub multiprocess_compiled: bool,
    pub platform_supported: bool,
    pub expected_profile: ExecutionProfile,
    pub initial_stamp: RouteStamp,
}

/// Bounded, `PeerGuard`-protected worker session driving a [`CompatWebViewDriver`].
pub struct CompatWorkerSession<D: CompatWebViewDriver> {
    config: CompatWorkerConfig,
    driver: D,
    guard: PeerGuard,
    out_seq: Sequence,
    stamp: RouteStamp,
    mailbox: FrameMailbox,
    width: u32,
    height: u32,
    initialized: bool,
    stopped: bool,
}

impl<D: CompatWebViewDriver> CompatWorkerSession<D> {
    /// Creates a worker session after enforcing [`validate_sandbox_request`] fail-closed.
    pub fn new(config: CompatWorkerConfig, driver: D) -> Result<Self, WorkerStartupError> {
        validate_sandbox_request(
            config.sandbox,
            config.multiprocess,
            config.multiprocess_compiled,
            config.platform_supported,
        )?;
        Ok(Self {
            config,
            driver,
            guard: PeerGuard::new(PeerRole::Worker, config.initial_stamp.session),
            out_seq: Sequence::default(),
            stamp: config.initial_stamp,
            mailbox: FrameMailbox::new(config.initial_stamp),
            width: 320,
            height: 240,
            initialized: false,
            stopped: false,
        })
    }

    pub fn is_closed(&self) -> bool {
        self.guard.is_closed() || self.stopped
    }

    pub fn current_stamp(&self) -> RouteStamp {
        self.stamp
    }

    pub fn driver(&self) -> &D {
        &self.driver
    }

    fn next_control(&mut self, message: Control) -> Result<WireMessage, ProtocolError> {
        let sequence = self.out_seq.next()?;
        Ok(WireMessage::Control(ControlEnvelope {
            stamp: self.stamp,
            sequence,
            message,
        }))
    }

    fn fail_terminal(&mut self, reason: WorkerFailure) -> Result<Vec<WireMessage>, ProtocolError> {
        let env = self.next_control(Control::Failed { reason })?;
        self.guard.close();
        self.mailbox.close();
        self.stopped = true;
        Ok(vec![env])
    }

    fn validate_incoming_stamp(&mut self, incoming: RouteStamp) -> Result<(), ProtocolError> {
        if incoming.session != self.stamp.session {
            self.guard.close();
            self.mailbox.close();
            return Err(ProtocolError::WrongSession);
        }
        if incoming.view != self.stamp.view
            || incoming.generation != self.stamp.generation
            || incoming.viewport != self.stamp.viewport
            || incoming.document < self.stamp.document
        {
            self.guard.close();
            self.mailbox.close();
            return Err(ProtocolError::StaleFrame);
        }
        Ok(())
    }

    /// Processes one inbound [`WireMessage`] through `PeerGuard` + `RouteStamp` + `FrameMailbox`
    /// and returns zero or more outbound [`WireMessage`] replies.
    pub fn handle_wire_message(
        &mut self,
        raw: WireMessage,
    ) -> Result<Vec<WireMessage>, ProtocolError> {
        if self.stopped {
            return Err(ProtocolError::Closed);
        }
        let verified = match self.guard.verify(raw) {
            Ok(v) => v,
            Err(err) => {
                self.mailbox.close();
                self.stopped = true;
                return Err(err);
            }
        };
        let msg = verified.into_inner();
        self.validate_incoming_stamp(msg.stamp())?;

        let WireMessage::Control(env) = msg else {
            self.guard.close();
            self.mailbox.close();
            self.stopped = true;
            return Err(ProtocolError::WrongDirection);
        };

        match env.message {
            Control::Initialize {
                profile,
                private_browsing,
            } => {
                if self.initialized {
                    return self.fail_terminal(WorkerFailure::Initialization);
                }
                if self.config.expected_profile == ExecutionProfile::RequireSandbox
                    && profile != ExecutionProfile::RequireSandbox
                {
                    return self.fail_terminal(WorkerFailure::UnsupportedSandbox);
                }
                if let Err(reason) = self.driver.initialize(profile, private_browsing) {
                    return self.fail_terminal(reason);
                }
                self.initialized = true;
                Ok(vec![self.next_control(Control::Ready { profile })?])
            }
            Control::Navigate { url } => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if validate_compat_http_url(&url).is_err() {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.navigate(&url) {
                    return self.fail_terminal(reason);
                }
                self.stamp = self.stamp.next_document()?;
                self.mailbox.invalidate(self.stamp);
                Ok(Vec::new())
            }
            Control::Resize { width, height } => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                checked_frame_layout(width, height)?;
                if let Err(reason) = self.driver.resize(width, height) {
                    return self.fail_terminal(reason);
                }
                self.width = width;
                self.height = height;
                Ok(Vec::new())
            }
            Control::Capture { capture_id } => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Rendering);
                }
                self.mailbox.begin_capture(capture_id)?;
                let rgba = match self.driver.capture_frame(self.width, self.height) {
                    Ok(bytes) => bytes,
                    Err(reason) => {
                        self.mailbox.cancel_capture();
                        return self.fail_terminal(reason);
                    }
                };
                let sequence = self.out_seq.next()?;
                let frame = Frame {
                    stamp: self.stamp,
                    sequence,
                    capture_id,
                    width: self.width,
                    height: self.height,
                    rgba,
                };
                self.mailbox.publish(frame)?;
                let published = self.mailbox.take().ok_or(ProtocolError::StaleFrame)?;
                Ok(vec![WireMessage::Frame(published)])
            }
            Control::InputPointer(e) => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.dispatch_input(CompatInputEvent::Pointer(e)) {
                    return self.fail_terminal(reason);
                }
                Ok(Vec::new())
            }
            Control::InputWheel(e) => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.dispatch_input(CompatInputEvent::Wheel(e)) {
                    return self.fail_terminal(reason);
                }
                Ok(Vec::new())
            }
            Control::InputKey(e) => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.dispatch_input(CompatInputEvent::Key(e)) {
                    return self.fail_terminal(reason);
                }
                Ok(Vec::new())
            }
            Control::InputIme(e) => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.dispatch_input(CompatInputEvent::Ime(e)) {
                    return self.fail_terminal(reason);
                }
                Ok(Vec::new())
            }
            Control::SetFocus { focused } => {
                if !self.initialized {
                    return self.fail_terminal(WorkerFailure::Protocol);
                }
                if let Err(reason) = self.driver.set_focus(focused) {
                    return self.fail_terminal(reason);
                }
                Ok(Vec::new())
            }
            Control::Shutdown => {
                let _ = self.driver.shutdown();
                let stopped = self.next_control(Control::Stopped)?;
                self.guard.close();
                self.mailbox.close();
                self.stopped = true;
                Ok(vec![stopped])
            }
            Control::Cancel { .. } | Control::PageReply { .. } => Ok(Vec::new()),
            Control::Ready { .. }
            | Control::PageRequest { .. }
            | Control::Invalidate { .. }
            | Control::Stopped
            | Control::Failed { .. } => {
                self.guard.close();
                self.mailbox.close();
                self.stopped = true;
                Err(ProtocolError::WrongDirection)
            }
        }
    }

    /// Runs the fail-closed worker loop over an `ipc_broker::BrokerEndpoint`.
    pub fn run_on_broker(&mut self, endpoint: &mut BrokerEndpoint) -> Result<(), ProtocolError> {
        while !self.is_closed() {
            let msg = endpoint.recv_verified()?.into_inner();
            let replies = self.handle_wire_message(msg)?;
            for reply in replies {
                endpoint.send_wire(&reply)?;
            }
        }
        Ok(())
    }

    /// Runs the fail-closed worker loop over `CHOR` v1 `Read`/`Write` byte streams.
    pub fn run_on_chor_streams<R: Read, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<(), ProtocolError> {
        while !self.is_closed() {
            let msg = read_chor_message(reader)?;
            let replies = self.handle_wire_message(msg)?;
            for reply in replies {
                write_chor_message(writer, &reply)?;
            }
            writer.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::HeadlessCompatDriver;

    fn test_stamp() -> RouteStamp {
        RouteStamp {
            session: [0x5A; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        }
    }

    fn test_config() -> CompatWorkerConfig {
        CompatWorkerConfig {
            sandbox: true,
            multiprocess: true,
            multiprocess_compiled: true,
            platform_supported: true,
            expected_profile: ExecutionProfile::RequireSandbox,
            initial_stamp: test_stamp(),
        }
    }

    #[test]
    fn worker_rejects_invalid_sandbox_admission_fail_closed() {
        let mut cfg = test_config();
        cfg.multiprocess = false;
        assert!(matches!(
            CompatWorkerSession::new(cfg, HeadlessCompatDriver::new()),
            Err(WorkerStartupError::Sandbox(
                SandboxPolicyError::MultiprocessDisabled
            ))
        ));

        cfg.multiprocess = true;
        cfg.multiprocess_compiled = false;
        assert!(matches!(
            CompatWorkerSession::new(cfg, HeadlessCompatDriver::new()),
            Err(WorkerStartupError::Sandbox(
                SandboxPolicyError::MultiprocessNotCompiled
            ))
        ));
    }

    #[test]
    fn worker_enforces_profile_downgrade_non_http_rejection_replay_and_capture() {
        // Profile downgrade fails closed
        let mut s1 = CompatWorkerSession::new(test_config(), HeadlessCompatDriver::new()).unwrap();
        let out = s1
            .handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: test_stamp(),
                sequence: 1,
                message: Control::Initialize {
                    profile: ExecutionProfile::TrustedEmbedding,
                    private_browsing: false,
                },
            }))
            .unwrap();
        assert!(matches!(
            out.as_slice(),
            [WireMessage::Control(ControlEnvelope {
                message: Control::Failed {
                    reason: WorkerFailure::UnsupportedSandbox
                },
                ..
            })]
        ));
        assert!(s1.is_closed());

        // Normal Initialize -> Navigate -> Capture -> Shutdown
        let mut s2 = CompatWorkerSession::new(test_config(), HeadlessCompatDriver::new()).unwrap();
        let ready = s2
            .handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: test_stamp(),
                sequence: 1,
                message: Control::Initialize {
                    profile: ExecutionProfile::RequireSandbox,
                    private_browsing: false,
                },
            }))
            .unwrap();
        assert!(matches!(
            ready.as_slice(),
            [WireMessage::Control(ControlEnvelope {
                message: Control::Ready {
                    profile: ExecutionProfile::RequireSandbox
                },
                ..
            })]
        ));

        assert!(
            s2.handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: test_stamp(),
                sequence: 2,
                message: Control::Navigate {
                    url: "https://legacy.example/app".into(),
                },
            }))
            .unwrap()
            .is_empty()
        );
        let stamp2 = s2.current_stamp();
        assert_eq!(stamp2.document, 2);

        let frames = s2
            .handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: stamp2,
                sequence: 3,
                message: Control::Capture { capture_id: 99 },
            }))
            .unwrap();
        assert!(matches!(
            frames.as_slice(),
            [WireMessage::Frame(Frame {
                capture_id: 99,
                width: 320,
                height: 240,
                ..
            })]
        ));

        // Replay sequence 3 fails closed terminally
        assert!(matches!(
            s2.handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: stamp2,
                sequence: 3,
                message: Control::Shutdown,
            })),
            Err(ProtocolError::Replay)
        ));
        assert!(s2.is_closed());

        // Non-HTTP(S) navigation fails closed
        let mut s3 = CompatWorkerSession::new(test_config(), HeadlessCompatDriver::new()).unwrap();
        s3.handle_wire_message(WireMessage::Control(ControlEnvelope {
            stamp: test_stamp(),
            sequence: 1,
            message: Control::Initialize {
                profile: ExecutionProfile::RequireSandbox,
                private_browsing: false,
            },
        }))
        .unwrap();
        let failed = s3
            .handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: test_stamp(),
                sequence: 2,
                message: Control::Navigate {
                    url: "qualia://poet/secret".into(),
                },
            }))
            .unwrap();
        assert!(matches!(
            failed.as_slice(),
            [WireMessage::Control(ControlEnvelope {
                message: Control::Failed {
                    reason: WorkerFailure::Protocol
                },
                ..
            })]
        ));
        assert!(s3.is_closed());
    }

    #[test]
    fn worker_rejects_oversized_resize_and_wrong_session() {
        let mut s = CompatWorkerSession::new(test_config(), HeadlessCompatDriver::new()).unwrap();
        s.handle_wire_message(WireMessage::Control(ControlEnvelope {
            stamp: test_stamp(),
            sequence: 1,
            message: Control::Initialize {
                profile: ExecutionProfile::RequireSandbox,
                private_browsing: false,
            },
        }))
        .unwrap();

        // > 16 MiB frame layout rejected
        let err = s
            .handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: test_stamp(),
                sequence: 2,
                message: Control::Resize {
                    width: 4096,
                    height: 4096,
                },
            }))
            .unwrap_err();
        assert!(matches!(err, ProtocolError::TooLarge));
        assert!(s.is_closed());

        // Wrong session fails closed
        let mut s2 = CompatWorkerSession::new(test_config(), HeadlessCompatDriver::new()).unwrap();
        let mut bad_stamp = test_stamp();
        bad_stamp.session = [0x99; 16];
        assert!(matches!(
            s2.handle_wire_message(WireMessage::Control(ControlEnvelope {
                stamp: bad_stamp,
                sequence: 1,
                message: Control::Shutdown,
            })),
            Err(ProtocolError::WrongSession)
        ));
        assert!(s2.is_closed());
    }
}
