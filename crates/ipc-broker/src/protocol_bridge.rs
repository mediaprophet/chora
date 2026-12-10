// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Adapter bridging `aether-chora-bridge-protocol` (`CHOR` v1) to `browser_abi::ipc`.

use aether_chora_bridge_protocol as bridge;
use browser_abi::ipc as abi;
use std::io::{Read, Write};

pub fn to_bridge_stamp(s: abi::RouteStamp) -> bridge::RouteStamp {
    bridge::RouteStamp {
        session: s.session,
        view: s.view,
        generation: s.generation,
        document: s.document,
        viewport: s.viewport,
    }
}

pub fn from_bridge_stamp(s: bridge::RouteStamp) -> abi::RouteStamp {
    abi::RouteStamp {
        session: s.session,
        view: s.view,
        generation: s.generation,
        document: s.document,
        viewport: s.viewport,
    }
}

pub fn to_bridge_profile(p: abi::ExecutionProfile) -> bridge::ExecutionProfile {
    match p {
        abi::ExecutionProfile::TrustedEmbedding => bridge::ExecutionProfile::TrustedEmbedding,
        abi::ExecutionProfile::RequireSandbox => bridge::ExecutionProfile::RequireSandbox,
    }
}

pub fn from_bridge_profile(p: bridge::ExecutionProfile) -> abi::ExecutionProfile {
    match p {
        bridge::ExecutionProfile::TrustedEmbedding => abi::ExecutionProfile::TrustedEmbedding,
        bridge::ExecutionProfile::RequireSandbox => abi::ExecutionProfile::RequireSandbox,
    }
}

pub fn to_bridge_caller(c: &abi::CallerContext) -> bridge::CallerContext {
    bridge::CallerContext {
        engine_instance: c.engine_instance,
        webview: c.webview.clone(),
        pipeline: c.pipeline.clone(),
        navigation_epoch: c.navigation_epoch,
        origin: c.origin.clone(),
        private_browsing: c.private_browsing,
    }
}

pub fn from_bridge_caller(c: bridge::CallerContext) -> abi::CallerContext {
    abi::CallerContext {
        engine_instance: c.engine_instance,
        webview: c.webview,
        pipeline: c.pipeline,
        navigation_epoch: c.navigation_epoch,
        origin: c.origin,
        private_browsing: c.private_browsing,
    }
}

pub fn to_bridge_reply_error(e: abi::ReplyError) -> bridge::ReplyError {
    match e {
        abi::ReplyError::Denied => bridge::ReplyError::Denied,
        abi::ReplyError::Cancelled => bridge::ReplyError::Cancelled,
        abi::ReplyError::TimedOut => bridge::ReplyError::TimedOut,
        abi::ReplyError::Unavailable => bridge::ReplyError::Unavailable,
        abi::ReplyError::TooLarge => bridge::ReplyError::TooLarge,
        abi::ReplyError::InvalidContext => bridge::ReplyError::InvalidContext,
        abi::ReplyError::Busy => bridge::ReplyError::Busy,
    }
}

pub fn from_bridge_reply_error(e: bridge::ReplyError) -> abi::ReplyError {
    match e {
        bridge::ReplyError::Denied => abi::ReplyError::Denied,
        bridge::ReplyError::Cancelled => abi::ReplyError::Cancelled,
        bridge::ReplyError::TimedOut => abi::ReplyError::TimedOut,
        bridge::ReplyError::Unavailable => abi::ReplyError::Unavailable,
        bridge::ReplyError::TooLarge => abi::ReplyError::TooLarge,
        bridge::ReplyError::InvalidContext => abi::ReplyError::InvalidContext,
        bridge::ReplyError::Busy => abi::ReplyError::Busy,
    }
}

pub fn to_bridge_worker_failure(w: abi::WorkerFailure) -> bridge::WorkerFailure {
    match w {
        abi::WorkerFailure::UnsupportedSandbox => bridge::WorkerFailure::UnsupportedSandbox,
        abi::WorkerFailure::Initialization => bridge::WorkerFailure::Initialization,
        abi::WorkerFailure::Rendering => bridge::WorkerFailure::Rendering,
        abi::WorkerFailure::Protocol => bridge::WorkerFailure::Protocol,
        abi::WorkerFailure::ShutdownDeadline => bridge::WorkerFailure::ShutdownDeadline,
    }
}

pub fn from_bridge_worker_failure(w: bridge::WorkerFailure) -> abi::WorkerFailure {
    match w {
        bridge::WorkerFailure::UnsupportedSandbox => abi::WorkerFailure::UnsupportedSandbox,
        bridge::WorkerFailure::Initialization => abi::WorkerFailure::Initialization,
        bridge::WorkerFailure::Rendering => abi::WorkerFailure::Rendering,
        bridge::WorkerFailure::Protocol => abi::WorkerFailure::Protocol,
        bridge::WorkerFailure::ShutdownDeadline => abi::WorkerFailure::ShutdownDeadline,
    }
}

fn to_bridge_modifiers(m: abi::InputModifiers) -> bridge::InputModifiers {
    bridge::InputModifiers {
        shift: m.shift,
        ctrl: m.ctrl,
        alt: m.alt,
        meta: m.meta,
    }
}

fn from_bridge_modifiers(m: bridge::InputModifiers) -> abi::InputModifiers {
    abi::InputModifiers {
        shift: m.shift,
        ctrl: m.ctrl,
        alt: m.alt,
        meta: m.meta,
    }
}

fn to_bridge_pointer(e: &abi::WirePointerEvent) -> bridge::WirePointerEvent {
    bridge::WirePointerEvent {
        action: match e.action {
            abi::PointerAction::Move => bridge::PointerAction::Move,
            abi::PointerAction::Down => bridge::PointerAction::Down,
            abi::PointerAction::Up => bridge::PointerAction::Up,
            abi::PointerAction::Leave => bridge::PointerAction::Leave,
            abi::PointerAction::Cancel => bridge::PointerAction::Cancel,
        },
        x_px: e.x_px,
        y_px: e.y_px,
        button: e.button.map(|b| match b {
            abi::PointerButton::Main => bridge::PointerButton::Main,
            abi::PointerButton::Auxiliary => bridge::PointerButton::Auxiliary,
            abi::PointerButton::Secondary => bridge::PointerButton::Secondary,
            abi::PointerButton::Fourth => bridge::PointerButton::Fourth,
            abi::PointerButton::Fifth => bridge::PointerButton::Fifth,
        }),
        buttons: e.buttons,
        modifiers: to_bridge_modifiers(e.modifiers),
    }
}

fn from_bridge_pointer(e: bridge::WirePointerEvent) -> abi::WirePointerEvent {
    abi::WirePointerEvent {
        action: match e.action {
            bridge::PointerAction::Move => abi::PointerAction::Move,
            bridge::PointerAction::Down => abi::PointerAction::Down,
            bridge::PointerAction::Up => abi::PointerAction::Up,
            bridge::PointerAction::Leave => abi::PointerAction::Leave,
            bridge::PointerAction::Cancel => abi::PointerAction::Cancel,
        },
        x_px: e.x_px,
        y_px: e.y_px,
        button: e.button.map(|b| match b {
            bridge::PointerButton::Main => abi::PointerButton::Main,
            bridge::PointerButton::Auxiliary => abi::PointerButton::Auxiliary,
            bridge::PointerButton::Secondary => abi::PointerButton::Secondary,
            bridge::PointerButton::Fourth => abi::PointerButton::Fourth,
            bridge::PointerButton::Fifth => abi::PointerButton::Fifth,
        }),
        buttons: e.buttons,
        modifiers: from_bridge_modifiers(e.modifiers),
    }
}

pub fn to_bridge_control(c: &abi::Control) -> bridge::Control {
    match c {
        abi::Control::Initialize {
            profile,
            private_browsing,
        } => bridge::Control::Initialize {
            profile: to_bridge_profile(*profile),
            private_browsing: *private_browsing,
        },
        abi::Control::Ready { profile } => bridge::Control::Ready {
            profile: to_bridge_profile(*profile),
        },
        abi::Control::Navigate { url } => bridge::Control::Navigate { url: url.clone() },
        abi::Control::Resize { width, height } => bridge::Control::Resize {
            width: *width,
            height: *height,
        },
        abi::Control::Capture { capture_id } => bridge::Control::Capture {
            capture_id: *capture_id,
        },
        abi::Control::PageRequest {
            id,
            caller,
            channel,
            payload,
        } => bridge::Control::PageRequest {
            id: *id,
            caller: to_bridge_caller(caller),
            channel: channel.clone(),
            payload: payload.clone(),
        },
        abi::Control::PageReply { id, result } => bridge::Control::PageReply {
            id: *id,
            result: result.clone().map_err(to_bridge_reply_error),
        },
        abi::Control::Cancel { id, reason } => bridge::Control::Cancel {
            id: *id,
            reason: to_bridge_reply_error(*reason),
        },
        abi::Control::Invalidate { reason } => bridge::Control::Invalidate {
            reason: to_bridge_reply_error(*reason),
        },
        abi::Control::InputPointer(e) => bridge::Control::InputPointer(to_bridge_pointer(e)),
        abi::Control::InputWheel(e) => bridge::Control::InputWheel(bridge::WireWheelEvent {
            delta_x: e.delta_x,
            delta_y: e.delta_y,
            delta_is_lines: e.delta_is_lines,
            x_px: e.x_px,
            y_px: e.y_px,
        }),
        abi::Control::InputKey(e) => bridge::Control::InputKey(bridge::WireKeyEvent {
            state: match e.state {
                abi::WireKeyState::Down => bridge::WireKeyState::Down,
                abi::WireKeyState::Up => bridge::WireKeyState::Up,
            },
            key: e.key.clone(),
            code: e.code.clone(),
            location: e.location,
            modifiers: to_bridge_modifiers(e.modifiers),
            repeat: e.repeat,
            is_composing: e.is_composing,
        }),
        abi::Control::InputIme(e) => bridge::Control::InputIme(match e {
            abi::WireImeEvent::Preedit {
                text,
                cursor_start,
                cursor_end,
            } => bridge::WireImeEvent::Preedit {
                text: text.clone(),
                cursor_start: *cursor_start,
                cursor_end: *cursor_end,
            },
            abi::WireImeEvent::Commit { text } => {
                bridge::WireImeEvent::Commit { text: text.clone() }
            }
            abi::WireImeEvent::Dismiss => bridge::WireImeEvent::Dismiss,
        }),
        abi::Control::SetFocus { focused } => bridge::Control::SetFocus { focused: *focused },
        abi::Control::Shutdown => bridge::Control::Shutdown,
        abi::Control::Stopped => bridge::Control::Stopped,
        abi::Control::Failed { reason } => bridge::Control::Failed {
            reason: to_bridge_worker_failure(*reason),
        },
    }
}

pub fn from_bridge_control(c: bridge::Control) -> abi::Control {
    match c {
        bridge::Control::Initialize {
            profile,
            private_browsing,
        } => abi::Control::Initialize {
            profile: from_bridge_profile(profile),
            private_browsing,
        },
        bridge::Control::Ready { profile } => abi::Control::Ready {
            profile: from_bridge_profile(profile),
        },
        bridge::Control::Navigate { url } => abi::Control::Navigate { url },
        bridge::Control::Resize { width, height } => abi::Control::Resize { width, height },
        bridge::Control::Capture { capture_id } => abi::Control::Capture { capture_id },
        bridge::Control::PageRequest {
            id,
            caller,
            channel,
            payload,
        } => abi::Control::PageRequest {
            id,
            caller: from_bridge_caller(caller),
            channel,
            payload,
        },
        bridge::Control::PageReply { id, result } => abi::Control::PageReply {
            id,
            result: result.map_err(from_bridge_reply_error),
        },
        bridge::Control::Cancel { id, reason } => abi::Control::Cancel {
            id,
            reason: from_bridge_reply_error(reason),
        },
        bridge::Control::Invalidate { reason } => abi::Control::Invalidate {
            reason: from_bridge_reply_error(reason),
        },
        bridge::Control::InputPointer(e) => abi::Control::InputPointer(from_bridge_pointer(e)),
        bridge::Control::InputWheel(e) => abi::Control::InputWheel(abi::WireWheelEvent {
            delta_x: e.delta_x,
            delta_y: e.delta_y,
            delta_is_lines: e.delta_is_lines,
            x_px: e.x_px,
            y_px: e.y_px,
        }),
        bridge::Control::InputKey(e) => abi::Control::InputKey(abi::WireKeyEvent {
            state: match e.state {
                bridge::WireKeyState::Down => abi::WireKeyState::Down,
                bridge::WireKeyState::Up => abi::WireKeyState::Up,
            },
            key: e.key,
            code: e.code,
            location: e.location,
            modifiers: from_bridge_modifiers(e.modifiers),
            repeat: e.repeat,
            is_composing: e.is_composing,
        }),
        bridge::Control::InputIme(e) => abi::Control::InputIme(match e {
            bridge::WireImeEvent::Preedit {
                text,
                cursor_start,
                cursor_end,
            } => abi::WireImeEvent::Preedit {
                text,
                cursor_start,
                cursor_end,
            },
            bridge::WireImeEvent::Commit { text } => abi::WireImeEvent::Commit { text },
            bridge::WireImeEvent::Dismiss => abi::WireImeEvent::Dismiss,
        }),
        bridge::Control::SetFocus { focused } => abi::Control::SetFocus { focused },
        bridge::Control::Shutdown => abi::Control::Shutdown,
        bridge::Control::Stopped => abi::Control::Stopped,
        bridge::Control::Failed { reason } => abi::Control::Failed {
            reason: from_bridge_worker_failure(reason),
        },
    }
}

pub fn from_bridge_error(err: bridge::ProtocolError) -> abi::ProtocolError {
    match err {
        bridge::ProtocolError::Io(e) => abi::ProtocolError::Io(e),
        bridge::ProtocolError::Json(e) => abi::ProtocolError::Json(e),
        bridge::ProtocolError::InvalidHeader => abi::ProtocolError::InvalidHeader,
        bridge::ProtocolError::InvalidMessage => abi::ProtocolError::InvalidMessage,
        bridge::ProtocolError::TooLarge => abi::ProtocolError::TooLarge,
        bridge::ProtocolError::Allocation => abi::ProtocolError::Allocation,
        bridge::ProtocolError::InvalidDimensions => abi::ProtocolError::InvalidDimensions,
        bridge::ProtocolError::WrongSession => abi::ProtocolError::WrongSession,
        bridge::ProtocolError::WrongDirection => abi::ProtocolError::WrongDirection,
        bridge::ProtocolError::Replay => abi::ProtocolError::Replay,
        bridge::ProtocolError::Closed => abi::ProtocolError::Closed,
        bridge::ProtocolError::Busy => abi::ProtocolError::Busy,
        bridge::ProtocolError::StaleFrame => abi::ProtocolError::StaleFrame,
        bridge::ProtocolError::SequenceExhausted => abi::ProtocolError::SequenceExhausted,
    }
}

pub fn to_bridge_wire_message(
    message: &abi::WireMessage,
) -> Result<bridge::WireMessage, abi::ProtocolError> {
    message.validate()?;
    match message {
        abi::WireMessage::Control(env) => {
            Ok(bridge::WireMessage::Control(bridge::ControlEnvelope {
                stamp: to_bridge_stamp(env.stamp),
                sequence: env.sequence,
                message: to_bridge_control(&env.message),
            }))
        }
        abi::WireMessage::Frame(f) => Ok(bridge::WireMessage::Frame(bridge::Frame {
            stamp: to_bridge_stamp(f.stamp),
            sequence: f.sequence,
            capture_id: f.capture_id,
            width: f.width,
            height: f.height,
            rgba: f.rgba.clone(),
        })),
        abi::WireMessage::ZeroCopySurface(_) => Err(abi::ProtocolError::InvalidMessage),
    }
}

pub fn from_bridge_wire_message(message: bridge::WireMessage) -> abi::WireMessage {
    match message {
        bridge::WireMessage::Control(env) => abi::WireMessage::Control(abi::ControlEnvelope {
            stamp: from_bridge_stamp(env.stamp),
            sequence: env.sequence,
            message: from_bridge_control(env.message),
        }),
        bridge::WireMessage::Frame(f) => abi::WireMessage::Frame(abi::Frame {
            stamp: from_bridge_stamp(f.stamp),
            sequence: f.sequence,
            capture_id: f.capture_id,
            width: f.width,
            height: f.height,
            rgba: f.rgba,
        }),
    }
}

/// Encodes a `browser_abi::ipc::WireMessage` (`Control` or RGBA8 `Frame`) using
/// `aether-chora-bridge-protocol`'s bounded 12-byte `CHOR` v1 binary pipe codec.
pub fn write_chor_message(
    writer: &mut impl Write,
    message: &abi::WireMessage,
) -> Result<(), abi::ProtocolError> {
    let bridged = to_bridge_wire_message(message)?;
    bridge::write_message(writer, &bridged).map_err(from_bridge_error)
}

/// Decodes a `CHOR` v1 pipe frame via `aether-chora-bridge-protocol` and lifts it
/// into `browser_abi::ipc::WireMessage`.
pub fn read_chor_message(reader: &mut impl Read) -> Result<abi::WireMessage, abi::ProtocolError> {
    let bridged = bridge::read_message(reader).map_err(from_bridge_error)?;
    let abi_msg = from_bridge_wire_message(bridged);
    abi_msg.validate()?;
    Ok(abi_msg)
}
