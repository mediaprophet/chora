//! Frozen Ring-B / out-of-process IPC framing, route-stamp epoch, and frame mailbox contracts.

use crate::gpu::ZeroCopyGpuHandle;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type Nonce = [u8; 16];

pub const MAX_CONTROL_BYTES: usize = 128 * 1024;
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CHANNEL_BYTES: usize = 128;
pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024;
pub const MAX_REPLY_BYTES: usize = 64 * 1024;
pub const MAX_PENDING: usize = 64;
pub const MAX_DEADLINE_SECS: u64 = 30;
pub const MAX_ID_BYTES: usize = 128;
pub const MAX_ORIGIN_BYTES: usize = 2048;
pub const MAX_URL_BYTES: usize = 8192;
pub const MAX_KEY_BYTES: usize = 64;
pub const FRAME_HEADER_BYTES: usize = 72;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ExecutionProfile {
    TrustedEmbedding,
    RequireSandbox,
}

/// Parent-generated private-channel routing stamp binding worker frames and control messages.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RouteStamp {
    pub session: Nonce,
    pub view: u64,
    pub generation: u64,
    pub document: u64,
    pub viewport: u64,
}

impl RouteStamp {
    pub fn next_generation(self) -> Result<Self, ProtocolError> {
        Ok(Self {
            generation: self
                .generation
                .checked_add(1)
                .ok_or(ProtocolError::SequenceExhausted)?,
            ..self
        })
    }

    pub fn next_document(self) -> Result<Self, ProtocolError> {
        Ok(Self {
            document: self
                .document
                .checked_add(1)
                .ok_or(ProtocolError::SequenceExhausted)?,
            ..self
        })
    }

    pub fn next_viewport(self) -> Result<Self, ProtocolError> {
        Ok(Self {
            viewport: self
                .viewport
                .checked_add(1)
                .ok_or(ProtocolError::SequenceExhausted)?,
            ..self
        })
    }

    pub const fn accepts_worker_invalidation(self, incoming: Self) -> bool {
        let mut i = 0;
        while i < 16 {
            if incoming.session[i] != self.session[i] {
                return false;
            }
            i += 1;
        }
        incoming.view == self.view
            && incoming.generation == self.generation
            && incoming.viewport == self.viewport
            && incoming.document >= self.document
    }
}

/// Engine-supplied caller metadata; deserialization never grants trust.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CallerContext {
    pub engine_instance: Nonce,
    pub webview: String,
    pub pipeline: String,
    pub navigation_epoch: Nonce,
    pub origin: String,
    pub private_browsing: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ReplyError {
    Denied,
    Cancelled,
    TimedOut,
    Unavailable,
    TooLarge,
    InvalidContext,
    Busy,
}

impl ReplyError {
    /// Canonical error message defined in Spec 05 §4.1.
    pub const fn canonical_message(self) -> &'static str {
        match self {
            Self::Denied => "host denied the message",
            Self::Cancelled => "message route was cancelled",
            Self::TimedOut => "host message timed out",
            Self::Unavailable => "host messaging is unavailable",
            Self::TooLarge => "host message exceeds its size limit",
            Self::InvalidContext => "document is not eligible for host messaging",
            Self::Busy => "too many pending host messages",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum WorkerFailure {
    UnsupportedSandbox,
    Initialization,
    Rendering,
    Protocol,
    ShutdownDeadline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointerAction {
    Move,
    Down,
    Up,
    Leave,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointerButton {
    Main,
    Auxiliary,
    Secondary,
    Fourth,
    Fifth,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputModifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub meta: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WirePointerEvent {
    pub action: PointerAction,
    pub x_px: f32,
    pub y_px: f32,
    pub button: Option<PointerButton>,
    pub buttons: u8,
    pub modifiers: InputModifiers,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireWheelEvent {
    pub delta_x: f64,
    pub delta_y: f64,
    pub delta_is_lines: bool,
    pub x_px: f32,
    pub y_px: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireKeyState {
    Down,
    Up,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireKeyEvent {
    pub state: WireKeyState,
    pub key: String,
    pub code: String,
    pub location: u8,
    pub modifiers: InputModifiers,
    pub repeat: bool,
    pub is_composing: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WireImeEvent {
    Preedit {
        text: String,
        cursor_start: Option<u32>,
        cursor_end: Option<u32>,
    },
    Commit {
        text: String,
    },
    Dismiss,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", content = "data", deny_unknown_fields)]
pub enum Control {
    Initialize {
        profile: ExecutionProfile,
        private_browsing: bool,
    },
    Ready {
        profile: ExecutionProfile,
    },
    Navigate {
        url: String,
    },
    Resize {
        width: u32,
        height: u32,
    },
    Capture {
        capture_id: u64,
    },
    PageRequest {
        id: Nonce,
        caller: CallerContext,
        channel: String,
        payload: String,
    },
    PageReply {
        id: Nonce,
        result: Result<String, ReplyError>,
    },
    Cancel {
        id: Nonce,
        reason: ReplyError,
    },
    Invalidate {
        reason: ReplyError,
    },
    InputPointer(WirePointerEvent),
    InputWheel(WireWheelEvent),
    InputKey(WireKeyEvent),
    InputIme(WireImeEvent),
    SetFocus {
        focused: bool,
    },
    Shutdown,
    Stopped,
    Failed {
        reason: WorkerFailure,
    },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ControlEnvelope {
    pub stamp: RouteStamp,
    pub sequence: u64,
    pub message: Control,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub stamp: RouteStamp,
    pub sequence: u64,
    pub capture_id: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Zero-copy cross-process GPU surface publication matching `FrameMailbox` epoch semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ZeroCopySurfaceFrame {
    pub stamp: RouteStamp,
    pub sequence: u64,
    pub capture_id: u64,
    pub handle: ZeroCopyGpuHandle,
}

#[derive(Debug, PartialEq)]
pub enum WireMessage {
    Control(ControlEnvelope),
    Frame(Frame),
    ZeroCopySurface(ZeroCopySurfaceFrame),
}

impl WireMessage {
    pub fn stamp(&self) -> RouteStamp {
        match self {
            Self::Control(c) => c.stamp,
            Self::Frame(f) => f.stamp,
            Self::ZeroCopySurface(z) => z.stamp,
        }
    }

    pub fn sequence(&self) -> u64 {
        match self {
            Self::Control(c) => c.sequence,
            Self::Frame(f) => f.sequence,
            Self::ZeroCopySurface(z) => z.sequence,
        }
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.sequence() == 0 {
            return Err(ProtocolError::Replay);
        }
        match self {
            Self::Control(c) => c.validate(),
            Self::Frame(f) => {
                let layout = checked_frame_layout(f.width, f.height)?;
                if layout.rgba_bytes != f.rgba.len() {
                    return Err(ProtocolError::InvalidDimensions);
                }
                Ok(())
            }
            Self::ZeroCopySurface(z) => {
                let (w, h) = match z.handle {
                    ZeroCopyGpuHandle::DxgiSharedHandle { width, height, .. }
                    | ZeroCopyGpuHandle::DmaBuf { width, height, .. }
                    | ZeroCopyGpuHandle::IoSurface { width, height, .. }
                    | ZeroCopyGpuHandle::CpuFallbackStaging { width, height, .. } => {
                        (width, height)
                    }
                };
                checked_frame_layout(w, h)?;
                Ok(())
            }
        }
    }
}

/// Validates a `HostMessaging` channel name per Spec 05 §2.
pub fn validate_channel_name(channel: &str) -> Result<(), ReplyError> {
    if channel.is_empty() {
        return Err(ReplyError::Denied);
    }
    if channel.len() > MAX_CHANNEL_BYTES {
        return Err(ReplyError::TooLarge);
    }
    if !channel
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ReplyError::Denied);
    }
    Ok(())
}

impl ControlEnvelope {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        match &self.message {
            Control::Navigate { url } if url.is_empty() || url.len() > MAX_URL_BYTES => {
                return Err(ProtocolError::TooLarge);
            }
            Control::Resize { width, height } => {
                checked_frame_layout(*width, *height)?;
            }
            Control::PageRequest {
                caller,
                channel,
                payload,
                ..
            } => {
                if channel.len() > MAX_CHANNEL_BYTES
                    || payload.len() > MAX_PAYLOAD_BYTES
                    || caller.webview.len() > MAX_ID_BYTES
                    || caller.pipeline.len() > MAX_ID_BYTES
                    || caller.origin.len() > MAX_ORIGIN_BYTES
                {
                    return Err(ProtocolError::TooLarge);
                }
                if caller.webview.is_empty()
                    || caller.pipeline.is_empty()
                    || caller.origin.is_empty()
                    || validate_channel_name(channel).is_err()
                {
                    return Err(ProtocolError::InvalidMessage);
                }
            }
            Control::PageReply {
                result: Ok(body), ..
            } if body.len() > MAX_REPLY_BYTES => return Err(ProtocolError::TooLarge),
            Control::InputPointer(event) => {
                if !event.x_px.is_finite()
                    || !event.y_px.is_finite()
                    || event.buttons & !0b1_1111 != 0
                    || (matches!(event.action, PointerAction::Down | PointerAction::Up)
                        && event.button.is_none())
                {
                    return Err(ProtocolError::InvalidMessage);
                }
            }
            Control::InputWheel(event) => {
                if !event.delta_x.is_finite()
                    || !event.delta_y.is_finite()
                    || !event.x_px.is_finite()
                    || !event.y_px.is_finite()
                {
                    return Err(ProtocolError::InvalidMessage);
                }
            }
            Control::InputKey(event) => {
                if event.key.len() > MAX_KEY_BYTES || event.code.len() > MAX_KEY_BYTES {
                    return Err(ProtocolError::TooLarge);
                }
                if event.location > 3
                    || event.key.is_empty()
                    || event.code.is_empty()
                    || event.key.bytes().any(|b| b == 0)
                    || event.code.bytes().any(|b| b == 0)
                {
                    return Err(ProtocolError::InvalidMessage);
                }
            }
            Control::InputIme(event) => match event {
                WireImeEvent::Dismiss => {}
                WireImeEvent::Commit { text } => {
                    if text.len() > MAX_PAYLOAD_BYTES {
                        return Err(ProtocolError::TooLarge);
                    }
                }
                WireImeEvent::Preedit {
                    text,
                    cursor_start,
                    cursor_end,
                } => {
                    if text.len() > MAX_PAYLOAD_BYTES {
                        return Err(ProtocolError::TooLarge);
                    }
                    match (cursor_start, cursor_end) {
                        (None, None) => {}
                        (Some(start), Some(end))
                            if start <= end
                                && text.is_char_boundary(*start as usize)
                                && text.is_char_boundary(*end as usize) => {}
                        _ => return Err(ProtocolError::InvalidMessage),
                    }
                }
            },
            _ => {}
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameLayout {
    pub rgba_bytes: usize,
    pub readback_reservation_bytes: usize,
}

/// Validates dimensions against `MAX_FRAME_BYTES` and reserves 4x scratch without overflow.
pub fn checked_frame_layout(width: u32, height: u32) -> Result<FrameLayout, ProtocolError> {
    if width == 0 || height == 0 {
        return Err(ProtocolError::InvalidDimensions);
    }
    let rgba_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|n| *n <= MAX_FRAME_BYTES)
        .ok_or(ProtocolError::TooLarge)?;
    let readback_reservation_bytes = rgba_bytes.checked_mul(4).ok_or(ProtocolError::TooLarge)?;
    Ok(FrameLayout {
        rgba_bytes,
        readback_reservation_bytes,
    })
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("private channel I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid control JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid protocol header")]
    InvalidHeader,
    #[error("invalid control message")]
    InvalidMessage,
    #[error("transport limit exceeded")]
    TooLarge,
    #[error("transport allocation failed")]
    Allocation,
    #[error("invalid frame dimensions")]
    InvalidDimensions,
    #[error("wrong worker session")]
    WrongSession,
    #[error("unexpected message direction")]
    WrongDirection,
    #[error("out-of-order message")]
    Replay,
    #[error("worker route closed")]
    Closed,
    #[error("bounded slot is occupied")]
    Busy,
    #[error("stale frame")]
    StaleFrame,
    #[error("sequence exhausted")]
    SequenceExhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PeerRole {
    Parent,
    Worker,
}

#[derive(Debug, Default)]
pub struct Sequence(u64);

impl Sequence {
    /// Exhaustion is terminal; sequence zero is never issued.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<u64, ProtocolError> {
        self.0 = self
            .0
            .checked_add(1)
            .ok_or(ProtocolError::SequenceExhausted)?;
        Ok(self.0)
    }
}

/// Session-bound, direction-checked, and strictly monotonic verified message.
#[derive(Debug)]
pub struct VerifiedMessage(WireMessage);

impl VerifiedMessage {
    pub fn message(&self) -> &WireMessage {
        &self.0
    }

    pub fn into_inner(self) -> WireMessage {
        self.0
    }
}

/// Fail-closed protocol guard enforcing session binding, directionality, and monotonic sequence.
pub struct PeerGuard {
    role: PeerRole,
    session: Nonce,
    received: u64,
    closed: bool,
}

impl PeerGuard {
    pub fn new(role: PeerRole, session: Nonce) -> Self {
        Self {
            role,
            session,
            received: 0,
            closed: false,
        }
    }

    pub fn verify(&mut self, message: WireMessage) -> Result<VerifiedMessage, ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if let Err(err) = self.check(&message) {
            self.closed = true;
            return Err(err);
        }
        self.received = message.sequence();
        Ok(VerifiedMessage(message))
    }

    fn check(&self, message: &WireMessage) -> Result<(), ProtocolError> {
        message.validate()?;
        if message.stamp().session != self.session {
            return Err(ProtocolError::WrongSession);
        }
        if message.sequence() <= self.received {
            return Err(ProtocolError::Replay);
        }
        let from_parent = match message {
            WireMessage::Frame(_) | WireMessage::ZeroCopySurface(_) => false,
            WireMessage::Control(c) => matches!(
                c.message,
                Control::Initialize { .. }
                    | Control::Navigate { .. }
                    | Control::Resize { .. }
                    | Control::Capture { .. }
                    | Control::PageReply { .. }
                    | Control::InputPointer(_)
                    | Control::InputWheel(_)
                    | Control::InputKey(_)
                    | Control::InputIme(_)
                    | Control::SetFocus { .. }
                    | Control::Shutdown
            ),
        };
        let cancel = matches!(
            message,
            WireMessage::Control(ControlEnvelope {
                message: Control::Cancel { .. },
                ..
            })
        );
        if !cancel && from_parent != (self.role == PeerRole::Worker) {
            return Err(ProtocolError::WrongDirection);
        }
        Ok(())
    }

    pub fn close(&mut self) {
        self.closed = true;
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

/// Latest presented frame held by `FrameMailbox` (either bounded CPU RGBA or zero-copy GPU surface).
#[derive(Debug, Eq, PartialEq)]
pub enum FrameSlotPayload {
    Rgba(Frame),
    ZeroCopySurface(ZeroCopySurfaceFrame),
}

/// Single-slot capture & presentation mailbox bound to the active `RouteStamp`.
pub struct FrameMailbox {
    stamp: RouteStamp,
    capture: Option<u64>,
    latest: Option<FrameSlotPayload>,
    closed: bool,
}

impl FrameMailbox {
    pub fn new(stamp: RouteStamp) -> Self {
        Self {
            stamp,
            capture: None,
            latest: None,
            closed: false,
        }
    }

    pub fn begin_capture(&mut self, id: u64) -> Result<(), ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if self.capture.is_some() {
            return Err(ProtocolError::Busy);
        }
        self.capture = Some(id);
        Ok(())
    }

    pub fn publish(&mut self, frame: Frame) -> Result<(), ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if frame.stamp != self.stamp || self.capture != Some(frame.capture_id) {
            return Err(ProtocolError::StaleFrame);
        }
        let layout = checked_frame_layout(frame.width, frame.height)?;
        if frame.sequence == 0 {
            return Err(ProtocolError::Replay);
        }
        if layout.rgba_bytes != frame.rgba.len() {
            return Err(ProtocolError::InvalidDimensions);
        }
        self.capture = None;
        self.latest = Some(FrameSlotPayload::Rgba(frame));
        Ok(())
    }

    pub fn publish_zero_copy(&mut self, frame: ZeroCopySurfaceFrame) -> Result<(), ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if frame.stamp != self.stamp || self.capture != Some(frame.capture_id) {
            return Err(ProtocolError::StaleFrame);
        }
        if frame.sequence == 0 {
            return Err(ProtocolError::Replay);
        }
        WireMessage::ZeroCopySurface(frame).validate()?;
        self.capture = None;
        self.latest = Some(FrameSlotPayload::ZeroCopySurface(frame));
        Ok(())
    }

    pub fn take(&mut self) -> Option<Frame> {
        match self.latest.take() {
            Some(FrameSlotPayload::Rgba(frame)) => Some(frame),
            Some(other) => {
                self.latest = Some(other);
                None
            }
            None => None,
        }
    }

    pub fn take_payload(&mut self) -> Option<FrameSlotPayload> {
        self.latest.take()
    }

    pub fn invalidate(&mut self, stamp: RouteStamp) {
        self.stamp = stamp;
        self.capture = None;
        self.latest = None;
    }

    pub fn cancel_capture(&mut self) {
        self.capture = None;
    }

    pub fn close(&mut self) {
        self.closed = true;
        self.capture = None;
        self.latest = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::SurfacePixelFormat;

    fn stamp(session: Nonce) -> RouteStamp {
        RouteStamp {
            session,
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        }
    }

    #[test]
    fn peer_guard_rejects_replay_wrong_session_and_wrong_direction_terminally() {
        let session = [0x11; 16];
        let mut parent_guard = PeerGuard::new(PeerRole::Parent, session);

        // Sequence 1 from Worker (Ready) succeeds
        let ok_msg = WireMessage::Control(ControlEnvelope {
            stamp: stamp(session),
            sequence: 1,
            message: Control::Ready {
                profile: ExecutionProfile::RequireSandbox,
            },
        });
        assert!(parent_guard.verify(ok_msg).is_ok());

        // Replay sequence 1 closes guard permanently
        let replay = WireMessage::Control(ControlEnvelope {
            stamp: stamp(session),
            sequence: 1,
            message: Control::Stopped,
        });
        assert!(matches!(
            parent_guard.verify(replay),
            Err(ProtocolError::Replay)
        ));
        assert!(parent_guard.is_closed());
        let after_close = WireMessage::Control(ControlEnvelope {
            stamp: stamp(session),
            sequence: 2,
            message: Control::Stopped,
        });
        assert!(matches!(
            parent_guard.verify(after_close),
            Err(ProtocolError::Closed)
        ));

        // Wrong session fails closed
        let mut guard2 = PeerGuard::new(PeerRole::Parent, session);
        let wrong_sess = WireMessage::Control(ControlEnvelope {
            stamp: stamp([0x22; 16]),
            sequence: 1,
            message: Control::Stopped,
        });
        assert!(matches!(
            guard2.verify(wrong_sess),
            Err(ProtocolError::WrongSession)
        ));
        assert!(guard2.is_closed());

        // Wrong direction (Parent-only Navigate arriving at Parent role) fails closed
        let mut guard3 = PeerGuard::new(PeerRole::Parent, session);
        let wrong_dir = WireMessage::Control(ControlEnvelope {
            stamp: stamp(session),
            sequence: 1,
            message: Control::Navigate {
                url: "https://example.com".to_string(),
            },
        });
        assert!(matches!(
            guard3.verify(wrong_dir),
            Err(ProtocolError::WrongDirection)
        ));
        assert!(guard3.is_closed());

        // Cancel is permitted in either direction
        let mut guard4 = PeerGuard::new(PeerRole::Parent, session);
        let cancel = WireMessage::Control(ControlEnvelope {
            stamp: stamp(session),
            sequence: 1,
            message: Control::Cancel {
                id: [0x33; 16],
                reason: ReplyError::Cancelled,
            },
        });
        assert!(guard4.verify(cancel).is_ok());
    }

    #[test]
    fn frame_mailbox_enforces_single_slot_and_stale_stamp_rejection() {
        let s1 = stamp([0xAA; 16]);
        let mut mailbox = FrameMailbox::new(s1);
        mailbox.begin_capture(10).unwrap();
        assert!(matches!(
            mailbox.begin_capture(11),
            Err(ProtocolError::Busy)
        ));

        // Stale stamp rejected
        let stale = Frame {
            stamp: s1.next_generation().unwrap(),
            sequence: 1,
            capture_id: 10,
            width: 2,
            height: 2,
            rgba: vec![0; 16],
        };
        assert!(matches!(
            mailbox.publish(stale),
            Err(ProtocolError::StaleFrame)
        ));

        // Valid zero-copy surface accepted
        let zc = ZeroCopySurfaceFrame {
            stamp: s1,
            sequence: 2,
            capture_id: 10,
            handle: ZeroCopyGpuHandle::DxgiSharedHandle {
                handle: 0xDEAD,
                width: 128,
                height: 64,
                format: SurfacePixelFormat::Bgra8Unorm,
            },
        };
        mailbox.publish_zero_copy(zc).unwrap();
        assert_eq!(
            mailbox.take_payload(),
            Some(FrameSlotPayload::ZeroCopySurface(zc))
        );
        assert_eq!(mailbox.take_payload(), None);
    }

    #[test]
    fn checked_frame_layout_rejects_zero_overflow_and_oversized() {
        assert!(matches!(
            checked_frame_layout(0, 10),
            Err(ProtocolError::InvalidDimensions)
        ));
        assert!(matches!(
            checked_frame_layout(u32::MAX, u32::MAX),
            Err(ProtocolError::TooLarge)
        ));
        // 2049 * 2049 * 4 > 16 MiB
        assert!(matches!(
            checked_frame_layout(2049, 2049),
            Err(ProtocolError::TooLarge)
        ));
        let ok = checked_frame_layout(100, 50).unwrap();
        assert_eq!(ok.rgba_bytes, 20_000);
        assert_eq!(ok.readback_reservation_bytes, 80_000);
    }

    #[test]
    fn channel_validation_and_reply_error_messages_match_spec() {
        assert!(validate_channel_name("qualia.host_v1-rpc").is_ok());
        assert_eq!(validate_channel_name(""), Err(ReplyError::Denied));
        assert_eq!(validate_channel_name("bad:chan"), Err(ReplyError::Denied));
        assert_eq!(validate_channel_name("bad chan"), Err(ReplyError::Denied));
        assert_eq!(
            validate_channel_name(&"a".repeat(MAX_CHANNEL_BYTES + 1)),
            Err(ReplyError::TooLarge)
        );
        assert_eq!(
            ReplyError::InvalidContext.canonical_message(),
            "document is not eligible for host messaging"
        );
    }
}
