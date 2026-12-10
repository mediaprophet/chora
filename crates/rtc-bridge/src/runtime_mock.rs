// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Deterministic virtual-clock (`Instant`) and in-memory packet pump for sans-I/O `rtc 0.21.3`
//! loopback tests (zero real UDP sockets, zero wall-clock sleeps).

use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::{Duration, Instant};

use bytes::BytesMut;
use rtc::peer_connection::RTCPeerConnection;
use rtc::peer_connection::event::RTCPeerConnectionEvent;
use rtc::peer_connection::message::{RTCMessage, TaggedRTCMessage};
use rtc::peer_connection::transport::{
    CandidateConfig, CandidateHostConfig, RTCIceCandidate, RTCIceCandidateInit,
};
use rtc::sansio::Protocol;
use rtc::shared::{TaggedBytesMut, TransportContext, TransportProtocol};

/// Deterministic virtual clock advancing `Instant` without sleeping.
#[derive(Clone, Debug)]
pub struct VirtualClock {
    now: Instant,
}

impl VirtualClock {
    pub fn new() -> Self {
        Self {
            now: Instant::now(),
        }
    }

    pub fn now(&self) -> Instant {
        self.now
    }

    pub fn advance(&mut self, delta: Duration) -> Instant {
        self.now += delta;
        self.now
    }

    pub fn advance_to(&mut self, target: Instant) -> Instant {
        if target > self.now {
            self.now = target;
        }
        self.now
    }
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds a synthetic UDP host ICE candidate for in-memory loopback routing.
pub fn virtual_host_candidate(
    addr: SocketAddr,
) -> Result<RTCIceCandidateInit, rtc::shared::error::Error> {
    let candidate = CandidateHostConfig {
        base_config: CandidateConfig {
            network: "udp".to_owned(),
            address: addr.ip().to_string(),
            port: addr.port(),
            component: 1,
            ..Default::default()
        },
        ..Default::default()
    }
    .new_candidate_host()?;
    RTCIceCandidate::from(&candidate).to_json()
}

/// Default virtual socket addresses for two-peer in-memory loopback.
pub const OFFERER_VIRTUAL_ADDR: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 50001);
pub const ANSWERER_VIRTUAL_ADDR: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 50002);

/// Drains `poll_write`, `poll_event`, `poll_read`, and `poll_timeout` across two peers
/// connected purely via in-memory packet queues.
pub fn step_virtual_loopback(
    clock: &mut VirtualClock,
    offer_pc: &mut RTCPeerConnection,
    answer_pc: &mut RTCPeerConnection,
    offer_events: &mut Vec<RTCPeerConnectionEvent>,
    answer_events: &mut Vec<RTCPeerConnectionEvent>,
    offer_messages: &mut Vec<(usize, Vec<u8>)>,
    answer_messages: &mut Vec<(usize, Vec<u8>)>,
) -> Result<(), rtc::shared::error::Error> {
    let mut to_answer: VecDeque<TaggedBytesMut> = VecDeque::new();
    let mut to_offer: VecDeque<TaggedBytesMut> = VecDeque::new();

    // Flush outgoing packets from both peers
    while let Some(pkt) = offer_pc.poll_write() {
        to_answer.push_back(TaggedBytesMut {
            now: clock.now(),
            transport: TransportContext {
                local_addr: ANSWERER_VIRTUAL_ADDR,
                peer_addr: OFFERER_VIRTUAL_ADDR,
                ecn: None,
                transport_protocol: TransportProtocol::UDP,
            },
            message: BytesMut::from(&pkt.message[..]),
        });
    }
    while let Some(pkt) = answer_pc.poll_write() {
        to_offer.push_back(TaggedBytesMut {
            now: clock.now(),
            transport: TransportContext {
                local_addr: OFFERER_VIRTUAL_ADDR,
                peer_addr: ANSWERER_VIRTUAL_ADDR,
                ecn: None,
                transport_protocol: TransportProtocol::UDP,
            },
            message: BytesMut::from(&pkt.message[..]),
        });
    }

    // Deliver queued packets
    while let Some(pkt) = to_answer.pop_front() {
        answer_pc.handle_read(pkt)?;
    }
    while let Some(pkt) = to_offer.pop_front() {
        offer_pc.handle_read(pkt)?;
    }

    // Drain events & application messages
    while let Some(ev) = offer_pc.poll_event() {
        offer_events.push(ev);
    }
    while let Some(ev) = answer_pc.poll_event() {
        answer_events.push(ev);
    }
    while let Some(TaggedRTCMessage {
        message: RTCMessage::DataChannelMessage(id, msg),
        ..
    }) = offer_pc.poll_read()
    {
        offer_messages.push((id, msg.data.to_vec()));
    }
    while let Some(TaggedRTCMessage {
        message: RTCMessage::DataChannelMessage(id, msg),
        ..
    }) = answer_pc.poll_read()
    {
        answer_messages.push((id, msg.data.to_vec()));
    }

    // Advance virtual clock to next timeout (bounded step) and drive timeouts
    let next_offer = offer_pc.poll_timeout();
    let next_answer = answer_pc.poll_timeout();
    let next_deadline = match (next_offer, next_answer) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    if let Some(deadline) = next_deadline {
        let cap = clock.now() + Duration::from_millis(20);
        clock.advance_to(deadline.min(cap));
    } else {
        clock.advance(Duration::from_millis(5));
    }
    offer_pc.handle_timeout(clock.now())?;
    answer_pc.handle_timeout(clock.now())?;

    Ok(())
}
