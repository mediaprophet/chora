// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

use ipc_broker::{
    ActiveRouteSnapshot, BrokerEndpoint, CallerContext, ChannelHandlerRegistry, Control,
    ControlEnvelope, ExecutionProfile, Frame, FrameSlotPayload, HostMessageRequestHandle,
    HostMessageSubmission, HostMessagingBroker, HostMessagingEligibility, HostMessagingService,
    IpcOneShotBroker, MAX_CHANNEL_BYTES, MAX_DEADLINE_SECS, MAX_FRAME_BYTES, MAX_PAYLOAD_BYTES,
    MAX_PENDING, MAX_REPLY_BYTES, Nonce, PendingRequests, ProtocolError, ReplyError, RouteStamp,
    SurfaceMailbox, SurfacePixelFormat, WireMessage, ZeroCopyGpuHandle, ZeroCopySurfaceFrame,
    read_chor_message, write_chor_message,
};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CHILD_ARG: &str = "--ipc-broker-child";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == CHILD_ARG {
        run_ipc_worker_child(&args[2]);
        return;
    }

    test_chor_v1_codec_bounds_and_round_trip();
    test_peer_guard_anti_replay_direction_and_terminal_close();
    test_frame_mailbox_and_zero_copy_surface();
    test_host_messaging_default_deny_parity_and_lifecycle();
    test_pending_requests_reused_lifecycle();
    test_real_multiprocess_ipc_channel_handshake_and_host_messaging();

    println!("ipc-broker: all ATP-8B-4..ATP-8B-5 assertions passed");
}

fn stamp(session: Nonce) -> RouteStamp {
    RouteStamp {
        session,
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    }
}

fn valid_eligibility() -> HostMessagingEligibility {
    HostMessagingEligibility {
        is_window: true,
        is_top_level: true,
        is_fully_active: true,
        sandboxing_flags_empty: true,
        url_scheme: "https".to_string(),
        origin_scheme: "https".to_string(),
        script_reported_origin: "https://app.example:443".to_string(),
        authoritative_origin: "https://app.example:443".to_string(),
    }
}

fn caller_for(epoch: Nonce) -> CallerContext {
    CallerContext {
        engine_instance: [0x42; 16],
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        navigation_epoch: epoch,
        origin: "https://app.example:443".to_string(),
        private_browsing: false,
    }
}

fn test_chor_v1_codec_bounds_and_round_trip() {
    let s = stamp([0x11; 16]);
    let ctrl = WireMessage::Control(ControlEnvelope {
        stamp: s,
        sequence: 1,
        message: Control::Ready {
            profile: ExecutionProfile::RequireSandbox,
        },
    });
    let frame = WireMessage::Frame(Frame {
        stamp: s,
        sequence: 2,
        capture_id: 9,
        width: 2,
        height: 1,
        rgba: vec![1, 2, 3, 4, 5, 6, 7, 8],
    });

    let mut wire = Vec::new();
    write_chor_message(&mut wire, &ctrl).unwrap();
    write_chor_message(&mut wire, &frame).unwrap();
    let mut reader = wire.as_slice();
    assert_eq!(read_chor_message(&mut reader).unwrap(), ctrl);
    assert_eq!(read_chor_message(&mut reader).unwrap(), frame);
    assert!(reader.is_empty());

    // Invalid CHOR headers fail closed.
    for bad in [
        b"NOPE\x01\x00\x01\x00\x01\x00\x00\x00".as_slice(),
        b"CHOR\x02\x00\x01\x00\x01\x00\x00\x00",
        b"CHOR\x01\x00\x01\x01\x01\x00\x00\x00",
        b"CHOR\x01\x00\x01\x00\x00\x00\x00\x00",
        b"CHOR\x01\x00\x01\x00\xff\xff\xff\xff",
    ] {
        assert!(matches!(
            read_chor_message(&mut &bad[..]),
            Err(ProtocolError::InvalidHeader | ProtocolError::TooLarge)
        ));
    }

    // JSON escaping overflow is rejected before writing pipe bytes.
    let overflow_reply = WireMessage::Control(ControlEnvelope {
        stamp: s,
        sequence: 3,
        message: Control::PageReply {
            id: [1; 16],
            result: Ok("\0".repeat(MAX_REPLY_BYTES)),
        },
    });
    let mut out = Vec::new();
    assert!(matches!(
        write_chor_message(&mut out, &overflow_reply),
        Err(ProtocolError::TooLarge)
    ));
    assert!(out.is_empty());

    // ZeroCopySurface is rejected by strict CHOR v1 stream codec (handled via ipc-channel TransportPacket).
    let zc = WireMessage::ZeroCopySurface(ZeroCopySurfaceFrame {
        stamp: s,
        sequence: 4,
        capture_id: 1,
        handle: ZeroCopyGpuHandle::DxgiSharedHandle {
            handle: 0x1234,
            width: 64,
            height: 64,
            format: SurfacePixelFormat::Bgra8Unorm,
        },
    });
    assert!(matches!(
        write_chor_message(&mut Vec::new(), &zc),
        Err(ProtocolError::InvalidMessage)
    ));
}

fn test_peer_guard_anti_replay_direction_and_terminal_close() {
    let session = [0xAA; 16];
    let s = stamp(session);
    let (mut parent, mut worker) = BrokerEndpoint::pair(session).unwrap();

    // Parent -> Worker Initialize (seq 1)
    let seq1 = parent
        .send_control(
            s,
            Control::Initialize {
                profile: ExecutionProfile::RequireSandbox,
                private_browsing: false,
            },
        )
        .unwrap();
    assert_eq!(seq1, 1);
    let msg = worker.recv_verified().unwrap();
    assert!(matches!(
        msg.message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Initialize { .. },
            ..
        })
    ));

    // Worker -> Parent Ready (seq 1)
    worker
        .send_control(
            s,
            Control::Ready {
                profile: ExecutionProfile::RequireSandbox,
            },
        )
        .unwrap();
    assert!(parent.recv_verified().is_ok());

    // Replay sequence 1 from worker -> parent must fail with Replay and close guard permanently.
    parent
        .send_wire(&WireMessage::Control(ControlEnvelope {
            stamp: s,
            sequence: 2,
            message: Control::Navigate {
                url: "https://example.com".to_string(),
            },
        }))
        .unwrap();
    assert!(worker.recv_verified().is_ok());

    let (mut parent2, mut worker2) = BrokerEndpoint::pair(session).unwrap();
    worker2
        .send_wire(&WireMessage::Control(ControlEnvelope {
            stamp: s,
            sequence: 5,
            message: Control::Stopped,
        }))
        .unwrap();
    assert!(parent2.recv_verified().is_ok());

    // Inject replay (sequence 5 again) -> Replay, then Closed forever.
    worker2
        .send_wire(&WireMessage::Control(ControlEnvelope {
            stamp: s,
            sequence: 5,
            message: Control::Stopped,
        }))
        .unwrap();
    assert!(matches!(
        parent2.recv_verified(),
        Err(ProtocolError::Replay)
    ));
    assert!(parent2.is_closed());
    assert!(matches!(
        parent2.recv_verified(),
        Err(ProtocolError::Closed)
    ));

    // Sequence 0 rejected as Replay and closes guard permanently.
    let (mut parent1b, worker1b) = BrokerEndpoint::pair(session).unwrap();
    let zero_seq = WireMessage::Control(ControlEnvelope {
        stamp: s,
        sequence: 0,
        message: Control::Stopped,
    });
    assert!(matches!(
        parent1b.send_wire(&zero_seq),
        Err(ProtocolError::Replay)
    ));
    drop(worker1b);

    // Wrong session fails closed.
    let (mut parent3, mut worker3) = BrokerEndpoint::pair(session).unwrap();
    worker3
        .send_wire(&WireMessage::Control(ControlEnvelope {
            stamp: stamp([0xBB; 16]),
            sequence: 1,
            message: Control::Stopped,
        }))
        .unwrap();
    assert!(matches!(
        parent3.recv_verified(),
        Err(ProtocolError::WrongSession)
    ));
    assert!(parent3.is_closed());

    // Wrong direction (Worker-only Ready sent to Worker) fails closed.
    let (mut parent4, mut worker4) = BrokerEndpoint::pair(session).unwrap();
    parent4
        .send_wire(&WireMessage::Control(ControlEnvelope {
            stamp: s,
            sequence: 1,
            message: Control::Ready {
                profile: ExecutionProfile::TrustedEmbedding,
            },
        }))
        .unwrap();
    assert!(matches!(
        worker4.recv_verified(),
        Err(ProtocolError::WrongDirection)
    ));
    assert!(worker4.is_closed());

    // Cancel is accepted in either direction.
    let (mut parent5, mut worker5) = BrokerEndpoint::pair(session).unwrap();
    parent5
        .send_control(
            s,
            Control::Cancel {
                id: [0x01; 16],
                reason: ReplyError::Cancelled,
            },
        )
        .unwrap();
    assert!(worker5.recv_verified().is_ok());
}

fn test_frame_mailbox_and_zero_copy_surface() {
    let s1 = stamp([0x33; 16]);
    let mut mailbox = SurfaceMailbox::new(s1);

    assert!(matches!(
        SurfaceMailbox::reserve_readback_layout(0, 10),
        Err(ProtocolError::InvalidDimensions)
    ));
    assert!(matches!(
        SurfaceMailbox::reserve_readback_layout(2049, 2049),
        Err(ProtocolError::TooLarge)
    ));
    let layout = SurfaceMailbox::reserve_readback_layout(2048, 2048).unwrap();
    assert_eq!(layout.rgba_bytes, MAX_FRAME_BYTES);

    mailbox.begin_capture(7).unwrap();
    assert!(matches!(mailbox.begin_capture(8), Err(ProtocolError::Busy)));

    // Stale RouteStamp rejected.
    let stale_frame = Frame {
        stamp: s1.next_generation().unwrap(),
        sequence: 1,
        capture_id: 7,
        width: 2,
        height: 2,
        rgba: vec![0; 16],
    };
    assert!(matches!(
        mailbox.publish_rgba(stale_frame),
        Err(ProtocolError::StaleFrame)
    ));

    // Valid ZeroCopyGpuHandle accepted & taken.
    let handle = ZeroCopyGpuHandle::DxgiSharedHandle {
        handle: 0xCAFE,
        width: 1280,
        height: 720,
        format: SurfacePixelFormat::Bgra8Unorm,
    };
    mailbox.publish_gpu_handle(1, 7, handle).unwrap();
    assert_eq!(
        mailbox.take_payload(),
        Some(FrameSlotPayload::ZeroCopySurface(ZeroCopySurfaceFrame {
            stamp: s1,
            sequence: 1,
            capture_id: 7,
            handle,
        }))
    );
    assert_eq!(mailbox.take_payload(), None);

    // Worker invalidation accepted only for same generation/viewport and >= document.
    let next_doc = s1.next_document().unwrap();
    assert!(mailbox.accept_worker_invalidation(next_doc).is_ok());
    let next_gen = next_doc.next_generation().unwrap();
    assert!(matches!(
        mailbox.accept_worker_invalidation(next_gen),
        Err(ProtocolError::StaleFrame)
    ));

    mailbox.close();
    assert!(matches!(
        mailbox.begin_capture(9),
        Err(ProtocolError::Closed)
    ));
}

fn test_host_messaging_default_deny_parity_and_lifecycle() {
    let mut broker = HostMessagingBroker::new();
    let t0 = Instant::now();
    let snap1 = ActiveRouteSnapshot {
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        url: "https://app.example/home".to_string(),
    };
    assert!(broker.sync_routes(&[snap1]).is_empty());
    let epoch1 = broker.active_epoch("wv-1").unwrap();
    let caller = caller_for(epoch1);
    let elig = valid_eligibility();

    // WPT default-deny parity 1: unhandled request / body text spoofing origin grants nothing -> Denied.
    let registry = ChannelHandlerRegistry::new();
    assert_eq!(
        registry.invoke(
            &caller,
            "test.echo",
            r#"{"origin":"https://spoof.invalid"}"#
        ),
        Err(ReplyError::Denied)
    );
    assert_eq!(
        ReplyError::Denied.canonical_message(),
        "host denied the message"
    );

    type ReplyLog = Arc<Mutex<Vec<(Nonce, Result<String, ReplyError>)>>>;
    let log: ReplyLog = Arc::new(Mutex::new(Vec::new()));
    let id1 = [1u8; 16];
    let log1 = Arc::clone(&log);
    {
        let _dropped_handle: HostMessageRequestHandle = broker
            .dispatch_request(
                HostMessageSubmission {
                    id: id1,
                    caller: &caller,
                    eligibility: &elig,
                    channel: "test.echo",
                    payload: r#"{"origin":"https://spoof.invalid"}"#,
                    now: t0,
                },
                Box::new(move |id, res| log1.lock().unwrap().push((id, res))),
            )
            .unwrap();
    }
    assert_eq!(
        log.lock().unwrap().as_slice(),
        &[(id1, Err(ReplyError::Denied))]
    );
    // Reclaim pending slot after handle drop so capacity stays accurate.
    assert!(broker.cancel(id1, ReplyError::Denied));

    // WPT default-deny parity 2: oversized payload (> 16384) -> TooLarge before dispatch.
    let oversized = "x".repeat(MAX_PAYLOAD_BYTES + 1);
    assert_eq!(
        broker
            .submit([2u8; 16], &caller, &elig, "test.echo", &oversized, t0)
            .err(),
        Some(ReplyError::TooLarge)
    );
    assert_eq!(
        ReplyError::TooLarge.canonical_message(),
        "host message exceeds its size limit"
    );

    // Oversized channel name -> TooLarge; invalid chars -> Denied.
    assert_eq!(
        broker
            .submit(
                [3u8; 16],
                &caller,
                &elig,
                &"a".repeat(MAX_CHANNEL_BYTES + 1),
                "{}",
                t0
            )
            .err(),
        Some(ReplyError::TooLarge)
    );
    assert_eq!(
        broker
            .submit([4u8; 16], &caller, &elig, "bad:chan", "{}", t0)
            .err(),
        Some(ReplyError::Denied)
    );

    // WPT default-deny parity 3: subframe, sandboxed, blob:, origin mismatch -> InvalidContext.
    let mut subframe = elig.clone();
    subframe.is_top_level = false;
    assert_eq!(
        broker
            .submit([5u8; 16], &caller, &subframe, "test.echo", "child", t0)
            .err(),
        Some(ReplyError::InvalidContext)
    );
    assert_eq!(
        ReplyError::InvalidContext.canonical_message(),
        "document is not eligible for host messaging"
    );

    let mut sandboxed = elig.clone();
    sandboxed.sandboxing_flags_empty = false;
    assert_eq!(
        broker
            .submit([6u8; 16], &caller, &sandboxed, "test.echo", "child", t0)
            .err(),
        Some(ReplyError::InvalidContext)
    );

    let mut spoofed_caller = caller.clone();
    spoofed_caller.origin = "https://evil.example".to_string();
    assert_eq!(
        broker
            .submit([7u8; 16], &spoofed_caller, &elig, "test.echo", "{}", t0)
            .err(),
        Some(ReplyError::InvalidContext)
    );

    // Non-Window, inactive, and non-HTTP(S) schemes (blob:, data:, about:) fail with InvalidContext.
    let mut worker_ctx = elig.clone();
    worker_ctx.is_window = false;
    assert_eq!(
        broker
            .submit([8u8; 16], &caller, &worker_ctx, "test.echo", "{}", t0)
            .err(),
        Some(ReplyError::InvalidContext)
    );
    let mut inactive_ctx = elig.clone();
    inactive_ctx.is_fully_active = false;
    assert_eq!(
        broker
            .submit([9u8; 16], &caller, &inactive_ctx, "test.echo", "{}", t0)
            .err(),
        Some(ReplyError::InvalidContext)
    );
    for bad_scheme in ["blob", "data", "about"] {
        let mut scheme_ctx = elig.clone();
        scheme_ctx.url_scheme = bad_scheme.to_string();
        assert_eq!(
            broker
                .submit([0x0A; 16], &caller, &scheme_ctx, "test.echo", "{}", t0)
                .err(),
            Some(ReplyError::InvalidContext)
        );
    }

    // 64-request cap -> 65th fails with Busy.
    let mut tokens = Vec::new();
    for i in 0..MAX_PENDING {
        let mut id = [0u8; 16];
        id[0] = (i + 10) as u8;
        let tok = broker
            .submit(id, &caller, &elig, "test.echo", "{}", t0)
            .unwrap();
        tokens.push(tok);
    }
    assert_eq!(broker.pending_count(), MAX_PENDING);
    assert_eq!(
        broker
            .submit([0xFD; 16], &caller, &elig, "test.echo", "{}", t0)
            .err(),
        Some(ReplyError::Busy)
    );

    // Same-document pushState/fragment URL change rotates epoch and cancels all in-flight.
    let snap2 = ActiveRouteSnapshot {
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        url: "https://app.example/home#frag".to_string(),
    };
    let cancelled = broker.sync_routes(&[snap2]);
    assert_eq!(cancelled.len(), MAX_PENDING);
    assert!(cancelled.iter().all(|(_, r)| *r == ReplyError::Cancelled));
    assert!(tokens.iter().all(|tok| tok.is_cancelled()));
    let epoch2 = broker.active_epoch("wv-1").unwrap();
    assert_ne!(epoch1, epoch2);

    // 30-second deadline expiration.
    let caller2 = caller_for(epoch2);
    let cb_log: ReplyLog = Arc::new(Mutex::new(Vec::new()));
    let cb_log_clone = Arc::clone(&cb_log);
    let timeout_id = [0xEE; 16];
    let tok_timeout = broker
        .submit_with_callback(
            HostMessageSubmission {
                id: timeout_id,
                caller: &caller2,
                eligibility: &elig,
                channel: "test.echo",
                payload: "{}",
                now: t0,
            },
            Box::new(move |id, res| cb_log_clone.lock().unwrap().push((id, res))),
        )
        .unwrap();
    assert_eq!(
        broker.next_wait_duration(t0 + Duration::from_secs(10)),
        Some(Duration::from_secs(MAX_DEADLINE_SECS - 10))
    );
    assert!(broker.expire(t0 + Duration::from_secs(29)).is_empty());
    assert_eq!(
        broker.expire(t0 + Duration::from_secs(MAX_DEADLINE_SECS)),
        vec![(timeout_id, ReplyError::TimedOut)]
    );
    assert!(tok_timeout.is_cancelled());
    assert_eq!(
        cb_log.lock().unwrap().as_slice(),
        &[(timeout_id, Err(ReplyError::TimedOut))]
    );

    // Reply > 64 KiB -> TooLarge.
    let big_id = [0xEF; 16];
    let big_log: ReplyLog = Arc::new(Mutex::new(Vec::new()));
    let big_log_clone = Arc::clone(&big_log);
    broker
        .submit_with_callback(
            HostMessageSubmission {
                id: big_id,
                caller: &caller2,
                eligibility: &elig,
                channel: "test.echo",
                payload: "{}",
                now: t0,
            },
            Box::new(move |id, res| big_log_clone.lock().unwrap().push((id, res))),
        )
        .unwrap();
    assert!(broker.respond(big_id, Ok("y".repeat(MAX_REPLY_BYTES + 1))));
    assert_eq!(
        big_log.lock().unwrap().as_slice(),
        &[(big_id, Err(ReplyError::TooLarge))]
    );

    // Shutdown cancels remaining requests with Unavailable and rejects future calls.
    let shut_id = [0xF0; 16];
    let _tok_shut = broker
        .submit(shut_id, &caller2, &elig, "test.echo", "{}", t0)
        .unwrap();
    assert_eq!(broker.shutdown(), vec![(shut_id, ReplyError::Unavailable)]);
    assert!(broker.is_shutting_down());
    assert_eq!(
        broker
            .submit([0xF1; 16], &caller2, &elig, "test.echo", "{}", t0)
            .err(),
        Some(ReplyError::Unavailable)
    );
}

fn test_pending_requests_reused_lifecycle() {
    let now = Instant::now();
    let mut pending = PendingRequests::new(2, Duration::from_secs(30));
    pending.insert(1u64, "r1", "a", now).unwrap();
    pending.insert(2u64, "r2", "b", now).unwrap();
    assert_eq!(pending.insert(3u64, "r3", "c", now), Err("c"));
    assert_eq!(pending.len(), 2);
    assert_eq!(pending.take(1).unwrap().responder, "a");
    assert_eq!(pending.cancel_where(|r| *r == "r2").len(), 1);
    assert!(pending.is_empty());
}

fn test_real_multiprocess_ipc_channel_handshake_and_host_messaging() {
    let session = [0x77; 16];
    let oneshot = IpcOneShotBroker::new(session).expect("create IpcOneShotBroker");
    let server_name = oneshot.server_name().to_string();

    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(&exe)
        .args([CHILD_ARG, &server_name])
        .spawn()
        .expect("spawn ipc-broker child");

    let mut parent = oneshot.accept().expect("accept worker ipc-channel");
    let mut s = stamp(session);

    // 1. Expect Worker Ready.
    let ready = parent.recv_verified().unwrap();
    assert!(matches!(
        ready.message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Ready {
                profile: ExecutionProfile::RequireSandbox
            },
            ..
        })
    ));

    // 2. Parent sends Initialize + Navigate + Capture.
    parent
        .send_control(
            s,
            Control::Initialize {
                profile: ExecutionProfile::RequireSandbox,
                private_browsing: false,
            },
        )
        .unwrap();
    s = s.next_generation().unwrap();
    parent
        .send_control(
            s,
            Control::Navigate {
                url: "https://app.example/start".to_string(),
            },
        )
        .unwrap();
    parent
        .send_control(s, Control::Capture { capture_id: 42 })
        .unwrap();

    // 3. Configure HostMessagingBroker & ChannelHandlerRegistry on parent.
    let mut broker = HostMessagingBroker::new();
    let mut registry = ChannelHandlerRegistry::new();
    registry.register("qualia.echo", |_caller, payload| {
        Ok(format!("ack:{payload}"))
    });
    broker.sync_routes(&[ActiveRouteSnapshot {
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        url: "https://app.example/start".to_string(),
    }]);
    let epoch = broker.active_epoch("wv-1").unwrap();
    let elig = valid_eligibility();

    // 4. Expect Worker PageRequest over real OS ipc-channel, validate via HostMessagingBroker, reply.
    let req_msg = parent.recv_verified().unwrap();
    match req_msg.into_inner() {
        WireMessage::Control(ControlEnvelope {
            message:
                Control::PageRequest {
                    id,
                    mut caller,
                    channel,
                    payload,
                },
            ..
        }) => {
            // Engine/broker supplies authoritative epoch & validates eligibility.
            caller.navigation_epoch = epoch;
            let t0 = Instant::now();
            broker
                .submit(id, &caller, &elig, &channel, &payload, t0)
                .expect("admit page request");
            let reply = registry.invoke(&caller, &channel, &payload);
            assert!(broker.respond(id, reply.clone()));
            parent
                .send_control(s, Control::PageReply { id, result: reply })
                .unwrap();
        }
        other => panic!("expected PageRequest, got {other:?}"),
    }

    // 5. Expect Worker ZeroCopySurfaceFrame into SurfaceMailbox.
    let mut mailbox = SurfaceMailbox::new(s);
    mailbox.begin_capture(42).unwrap();
    let frame_msg = parent.recv_verified().unwrap();
    match frame_msg.into_inner() {
        WireMessage::ZeroCopySurface(z) => {
            mailbox.publish_zero_copy(z).unwrap();
            assert!(matches!(
                mailbox.take_payload(),
                Some(FrameSlotPayload::ZeroCopySurface(_))
            ));
        }
        other => panic!("expected ZeroCopySurface, got {other:?}"),
    }

    // 6. Shutdown handshake.
    parent.send_control(s, Control::Shutdown).unwrap();
    let stopped = parent.recv_verified().unwrap();
    assert!(matches!(
        stopped.message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Stopped,
            ..
        })
    ));

    let status = child.wait().expect("wait ipc child");
    assert!(status.success(), "ipc child failed: {status:?}");
}

fn run_ipc_worker_child(server_name: &str) {
    let session = [0x77; 16];
    let mut worker =
        IpcOneShotBroker::connect_worker(server_name, session).expect("worker connect");
    let mut s = stamp(session);

    // Send Ready.
    worker
        .send_control(
            s,
            Control::Ready {
                profile: ExecutionProfile::RequireSandbox,
            },
        )
        .unwrap();

    // Receive Initialize, Navigate, Capture.
    assert!(matches!(
        worker.recv_verified().unwrap().message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Initialize { .. },
            ..
        })
    ));
    let nav = worker.recv_verified().unwrap();
    s = nav.message().stamp();
    assert!(matches!(
        worker.recv_verified().unwrap().message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Capture { capture_id: 42 },
            ..
        })
    ));

    // Send PageRequest.
    let req_id = [0x99; 16];
    let caller = caller_for([0; 16]);
    worker
        .send_control(
            s,
            Control::PageRequest {
                id: req_id,
                caller,
                channel: "qualia.echo".to_string(),
                payload: r#"{"hello":"world"}"#.to_string(),
            },
        )
        .unwrap();

    // Expect PageReply.
    let reply = worker.recv_verified().unwrap();
    assert!(matches!(
        reply.message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::PageReply {
                id,
                result: Ok(body),
            },
            ..
        }) if *id == req_id && body == r#"ack:{"hello":"world"}"#
    ));

    // Publish ZeroCopySurfaceFrame.
    worker
        .send_zero_copy_surface(ZeroCopySurfaceFrame {
            stamp: s,
            sequence: 0, // overwritten by send_zero_copy_surface
            capture_id: 42,
            handle: ZeroCopyGpuHandle::DxgiSharedHandle {
                handle: 0xABCD,
                width: 800,
                height: 600,
                format: SurfacePixelFormat::Bgra8Unorm,
            },
        })
        .unwrap();

    // Expect Shutdown -> send Stopped.
    assert!(matches!(
        worker.recv_verified().unwrap().message(),
        WireMessage::Control(ControlEnvelope {
            message: Control::Shutdown,
            ..
        })
    ));
    worker.send_control(s, Control::Stopped).unwrap();
}
