// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Real multiprocess IPC isolation tests for `compat-tab-helper` (`ATP-12A-6`).

use std::path::PathBuf;
use std::time::Duration;

use browser_abi::ipc::{
    Control, ControlEnvelope, ExecutionProfile, InputModifiers, PointerAction, PointerButton,
    ProtocolError, RouteStamp, WireMessage, WirePointerEvent, WorkerFailure,
};
use browser_abi::sandbox::SandboxPolicyError;
use compat_tab_helper::driver::CompatInputEvent;
use compat_tab_helper::supervisor::{
    CompatHelperConfig, CompatHelperSupervisor, CompatSupervisorError,
};

fn helper_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_compat-tab-helper"))
}

fn test_stamp(session_byte: u8) -> RouteStamp {
    RouteStamp {
        session: [session_byte; 16],
        view: 7,
        generation: 1,
        document: 1,
        viewport: 1,
    }
}

#[test]
fn multiprocess_spawn_navigate_input_capture_and_clean_shutdown() {
    let cfg = CompatHelperConfig::new(helper_bin(), test_stamp(0x42));
    let mut sup = CompatHelperSupervisor::spawn(cfg).expect("spawn sandboxed compat helper");
    assert_ne!(sup.pid(), 0);

    let profile = sup.initialize(false).expect("initialize worker");
    assert_eq!(profile, ExecutionProfile::RequireSandbox);

    let stamp2 = sup
        .navigate("https://legacy.example/portal")
        .expect("navigate http(s)");
    assert_eq!(stamp2.document, 2);

    sup.resize(128, 64).expect("resize");
    sup.set_focus(true).expect("focus");
    sup.send_input(CompatInputEvent::Pointer(WirePointerEvent {
        action: PointerAction::Down,
        x_px: 12.5,
        y_px: 24.0,
        button: Some(PointerButton::Main),
        buttons: 1,
        modifiers: InputModifiers::default(),
    }))
    .expect("pointer input");

    let frame1 = sup.capture_frame(1).expect("capture frame 1");
    assert_eq!(frame1.stamp, stamp2);
    assert_eq!(frame1.capture_id, 1);
    assert_eq!(frame1.width, 128);
    assert_eq!(frame1.height, 64);
    assert_eq!(frame1.rgba.len(), 128 * 64 * 4);
    assert_eq!(frame1.rgba[3], 0xff); // focused flag encoded by HeadlessCompatDriver

    // Navigate again and confirm FrameMailbox / RouteStamp updates
    let stamp3 = sup
        .navigate("https://legacy.example/page2")
        .expect("navigate page2");
    assert_eq!(stamp3.document, 3);
    let frame2 = sup.capture_frame(2).expect("capture frame 2");
    assert_eq!(frame2.stamp, stamp3);
    assert_ne!(frame1.rgba, frame2.rgba);

    let status = sup
        .shutdown(Duration::from_secs(5))
        .expect("clean worker shutdown");
    assert!(status.success(), "child exited with {status:?}");
}

#[test]
fn supervisor_rejects_sandbox_downgrade_and_non_http_urls_before_or_on_wire() {
    let mut bad_cfg = CompatHelperConfig::new(helper_bin(), test_stamp(0x11));
    bad_cfg.multiprocess = false;
    assert!(matches!(
        CompatHelperSupervisor::spawn(bad_cfg),
        Err(CompatSupervisorError::SandboxPolicy(
            SandboxPolicyError::MultiprocessDisabled
        ))
    ));

    let cfg = CompatHelperConfig::new(helper_bin(), test_stamp(0x55));
    let mut sup = CompatHelperSupervisor::spawn(cfg).expect("spawn worker");
    sup.initialize(true).expect("init private mode");

    // Supervisor rejects Qualia/Solid URLs fail-closed before sending
    assert!(matches!(
        sup.navigate("qualia://poet/canvas"),
        Err(CompatSupervisorError::ForbiddenUrl(_))
    ));

    // Even if raw wire message attempts to force qualia:// into worker, worker fails closed terminally
    let stamp = sup.stamp();
    sup.endpoint_mut()
        .send_control(
            stamp,
            Control::Navigate {
                url: "qualia://poet/canvas".to_string(),
            },
        )
        .expect("send raw control");
    let reply = sup
        .endpoint_mut()
        .recv_verified()
        .expect("receive Failed reply")
        .into_inner();
    assert!(matches!(
        reply,
        WireMessage::Control(ControlEnvelope {
            message: Control::Failed {
                reason: WorkerFailure::Protocol
            },
            ..
        })
    ));
}

#[test]
fn peer_guard_wrong_session_terminates_worker_channel() {
    let cfg = CompatHelperConfig::new(helper_bin(), test_stamp(0x77));
    let mut sup = CompatHelperSupervisor::spawn(cfg).expect("spawn worker");
    sup.initialize(false).expect("init");

    let mut wrong_stamp = sup.stamp();
    wrong_stamp.session = [0x88; 16];
    let raw_wrong = WireMessage::Control(ControlEnvelope {
        stamp: wrong_stamp,
        sequence: 99,
        message: Control::Shutdown,
    });
    sup.endpoint_mut()
        .send_wire(&raw_wrong)
        .expect("send wrong-session envelope");

    // Worker PeerGuard closes channel terminally and exits without sending Stopped
    let res = sup.endpoint_mut().recv_verified();
    assert!(matches!(
        res,
        Err(ProtocolError::Io(_)) | Err(ProtocolError::Closed)
    ));
}
