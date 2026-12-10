// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room sans-I/O WebRTC bridge (`rtc 0.21.3` with `crypto-aws-lc-rs`, zero `ring`)
//! implementing `host_capabilities::net_storage::WebRtcCapability`.

#![forbid(unsafe_code)]

pub mod runtime_mock;

use std::collections::BTreeMap;
use std::time::Instant;

use browser_abi::ipc::CallerContext;
use bytes::BytesMut;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    PermissionCapability, PermissionDecision, PermissionKind, WebRtcCapability,
};
use rtc::data_channel::{RTCDataChannelId, RTCDataChannelInit};
use rtc::media_stream::MediaStreamTrack;
use rtc::peer_connection::configuration::RTCConfigurationBuilder;
use rtc::peer_connection::configuration::setting_engine::SettingEngineBuilder;
use rtc::peer_connection::sdp::RTCSessionDescription;
use rtc::peer_connection::transport::{RTCDtlsRole, RTCIceCandidateInit};
use rtc::peer_connection::{RTCPeerConnection, RTCPeerConnectionBuilder};
use rtc::rtp_transceiver::RTCRtpSenderId;
use rtc::sansio::Protocol;
use thiserror::Error;

/// Media capture direction requiring explicit host `Camera` / `Microphone` permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaCaptureKind {
    AudioMicrophone,
    VideoCamera,
}

impl MediaCaptureKind {
    pub const fn required_permission(self) -> PermissionKind {
        match self {
            Self::AudioMicrophone => PermissionKind::Microphone,
            Self::VideoCamera => PermissionKind::Camera,
        }
    }
}

/// Errors emitted by `RtcBridgeHost`.
#[derive(Debug, Error)]
pub enum RtcBridgeError {
    #[error("unknown peer connection id {0}")]
    UnknownPeer(u64),
    #[error("permission denied for {0:?}")]
    PermissionDenied(PermissionKind),
    #[error("rtc error: {0}")]
    Rtc(#[from] rtc::shared::error::Error),
}

/// Origin-scoped peer entry owned by `RtcBridgeHost`.
pub struct PeerEntry {
    pub origin: String,
    pub private_browsing: bool,
    pub pc: RTCPeerConnection,
}

/// Host WebRTC manager enforcing origin scoping, `PermissionKind::{Camera, Microphone}` gates,
/// and sans-I/O `rtc::peer_connection::RTCPeerConnection` lifecycle.
pub struct RtcBridgeHost<P: PermissionCapability> {
    permissions: P,
    next_peer_id: u64,
    peers: BTreeMap<u64, PeerEntry>,
    max_peers_per_origin: usize,
}

impl<P: PermissionCapability> RtcBridgeHost<P> {
    pub fn new(permissions: P) -> Self {
        Self {
            permissions,
            next_peer_id: 1,
            peers: BTreeMap::new(),
            max_peers_per_origin: 64,
        }
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn peer_origin(&self, peer_id: u64) -> Option<&str> {
        self.peers.get(&peer_id).map(|e| e.origin.as_str())
    }

    pub fn peer_mut(&mut self, peer_id: u64) -> Result<&mut RTCPeerConnection, CapabilityError> {
        self.peers
            .get_mut(&peer_id)
            .map(|e| &mut e.pc)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown peer_id {peer_id}")))
    }

    /// Creates a peer connection with an explicit DTLS answering role and virtual `now` timestamp.
    pub fn create_peer_connection_with_role(
        &mut self,
        caller: &CallerContext,
        dtls_role: RTCDtlsRole,
        now: Instant,
    ) -> Result<u64, CapabilityError> {
        validate_caller(caller)?;
        let origin_count = self
            .peers
            .values()
            .filter(|e| e.origin == caller.origin && e.private_browsing == caller.private_browsing)
            .count();
        if origin_count >= self.max_peers_per_origin {
            return Err(CapabilityError::Busy);
        }

        let setting_engine = SettingEngineBuilder::new()
            .with_answering_dtls_role(dtls_role)
            .build();
        let pc = RTCPeerConnectionBuilder::new()
            .with_configuration(RTCConfigurationBuilder::new().build())
            .with_setting_engine(setting_engine)
            .build(now)
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;

        let peer_id = self.next_peer_id;
        self.next_peer_id = self
            .next_peer_id
            .checked_add(1)
            .ok_or_else(|| CapabilityError::Operation("peer id space exhausted".to_string()))?;
        self.peers.insert(
            peer_id,
            PeerEntry {
                origin: caller.origin.clone(),
                private_browsing: caller.private_browsing,
                pc,
            },
        );
        Ok(peer_id)
    }

    /// Adds a local media track only if `PermissionCapability` grants `Camera` or `Microphone`.
    pub fn add_media_track(
        &mut self,
        peer_id: u64,
        caller: &CallerContext,
        kind: MediaCaptureKind,
        track: MediaStreamTrack,
    ) -> Result<RTCRtpSenderId, CapabilityError> {
        let entry = self
            .peers
            .get_mut(&peer_id)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown peer_id {peer_id}")))?;
        if entry.origin != caller.origin || entry.private_browsing != caller.private_browsing {
            return Err(CapabilityError::InvalidContext);
        }
        let perm = kind.required_permission();
        if self.permissions.query_permission(caller, perm) != PermissionDecision::Granted {
            return Err(CapabilityError::Denied);
        }
        entry
            .pc
            .add_track(track)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn create_offer(&mut self, peer_id: u64) -> Result<RTCSessionDescription, CapabilityError> {
        self.peer_mut(peer_id)?
            .create_offer(None)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn create_answer(
        &mut self,
        peer_id: u64,
    ) -> Result<RTCSessionDescription, CapabilityError> {
        self.peer_mut(peer_id)?
            .create_answer(None)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn set_local_description(
        &mut self,
        peer_id: u64,
        now: Instant,
        desc: RTCSessionDescription,
    ) -> Result<(), CapabilityError> {
        self.peer_mut(peer_id)?
            .set_local_description(now, desc)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn set_remote_description(
        &mut self,
        peer_id: u64,
        now: Instant,
        desc: RTCSessionDescription,
    ) -> Result<(), CapabilityError> {
        self.peer_mut(peer_id)?
            .set_remote_description(now, desc)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn add_local_candidate(
        &mut self,
        peer_id: u64,
        candidate: RTCIceCandidateInit,
    ) -> Result<(), CapabilityError> {
        self.peer_mut(peer_id)?
            .add_local_candidate(candidate)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn add_remote_candidate(
        &mut self,
        peer_id: u64,
        candidate: RTCIceCandidateInit,
    ) -> Result<(), CapabilityError> {
        self.peer_mut(peer_id)?
            .add_remote_candidate(candidate)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn create_data_channel(
        &mut self,
        peer_id: u64,
        label: &str,
        init: Option<RTCDataChannelInit>,
    ) -> Result<RTCDataChannelId, CapabilityError> {
        let dc = self
            .peer_mut(peer_id)?
            .create_data_channel(label, init)
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;
        Ok(dc.id())
    }

    pub fn send_data_channel_text(
        &mut self,
        peer_id: u64,
        channel_id: RTCDataChannelId,
        now: Instant,
        text: &str,
    ) -> Result<(), CapabilityError> {
        let pc = self.peer_mut(peer_id)?;
        let mut dc = pc
            .data_channel(channel_id)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown channel {channel_id}")))?;
        dc.send_text(now, text)
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn send_data_channel_bytes(
        &mut self,
        peer_id: u64,
        channel_id: RTCDataChannelId,
        now: Instant,
        data: &[u8],
    ) -> Result<(), CapabilityError> {
        let pc = self.peer_mut(peer_id)?;
        let mut dc = pc
            .data_channel(channel_id)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown channel {channel_id}")))?;
        dc.send(now, BytesMut::from(data))
            .map_err(|e| CapabilityError::Operation(e.to_string()))
    }

    pub fn get_two_peers_mut(
        &mut self,
        id_a: u64,
        id_b: u64,
    ) -> Result<(&mut RTCPeerConnection, &mut RTCPeerConnection), CapabilityError> {
        if id_a == id_b {
            return Err(CapabilityError::InvalidContext);
        }
        // Remove and reinsert safely without unsafe split-borrow tricks.
        let mut a = self
            .peers
            .remove(&id_a)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown peer_id {id_a}")))?;
        let Some(mut b) = self.peers.remove(&id_b) else {
            self.peers.insert(id_a, a);
            return Err(CapabilityError::Operation(format!(
                "unknown peer_id {id_b}"
            )));
        };
        let _ = (&mut a, &mut b);
        self.peers.insert(id_a, a);
        self.peers.insert(id_b, b);
        // Use split traversal over BTreeMap::iter_mut() (`#![forbid(unsafe_code)]`)
        let mut ptr_a: Option<&mut RTCPeerConnection> = None;
        let mut ptr_b: Option<&mut RTCPeerConnection> = None;
        for (&k, v) in &mut self.peers {
            if k == id_a {
                ptr_a = Some(&mut v.pc);
            } else if k == id_b {
                ptr_b = Some(&mut v.pc);
            }
        }
        Ok((ptr_a.expect("id_a present"), ptr_b.expect("id_b present")))
    }
}

impl<P: PermissionCapability> WebRtcCapability for RtcBridgeHost<P> {
    fn create_peer_connection(&mut self, caller: &CallerContext) -> Result<u64, CapabilityError> {
        self.create_peer_connection_with_role(caller, RTCDtlsRole::Auto, Instant::now())
    }

    fn close_peer_connection(&mut self, peer_id: u64) -> Result<(), CapabilityError> {
        let mut entry = self
            .peers
            .remove(&peer_id)
            .ok_or_else(|| CapabilityError::Operation(format!("unknown peer_id {peer_id}")))?;
        entry
            .pc
            .close()
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;
        Ok(())
    }
}

fn validate_caller(caller: &CallerContext) -> Result<(), CapabilityError> {
    if caller.origin.is_empty() || caller.webview.is_empty() || caller.pipeline.is_empty() {
        return Err(CapabilityError::InvalidContext);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_mock::{
        ANSWERER_VIRTUAL_ADDR, OFFERER_VIRTUAL_ADDR, VirtualClock, step_virtual_loopback,
        virtual_host_candidate,
    };
    use rtc::media_stream::MediaStreamTrack;
    use rtc::peer_connection::event::{RTCDataChannelEvent, RTCPeerConnectionEvent};
    use rtc::peer_connection::state::RTCPeerConnectionState;
    use rtc::rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
    };

    struct StaticPermissions {
        camera: PermissionDecision,
        mic: PermissionDecision,
    }

    impl PermissionCapability for StaticPermissions {
        fn query_permission(
            &self,
            _caller: &CallerContext,
            kind: PermissionKind,
        ) -> PermissionDecision {
            match kind {
                PermissionKind::Camera => self.camera,
                PermissionKind::Microphone => self.mic,
                _ => PermissionDecision::Denied,
            }
        }

        fn request_permission(
            &mut self,
            caller: &CallerContext,
            kind: PermissionKind,
        ) -> Result<PermissionDecision, CapabilityError> {
            Ok(self.query_permission(caller, kind))
        }
    }

    fn caller(origin: &str) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-rtc".into(),
            pipeline: "pipe-rtc".into(),
            navigation_epoch: [2; 16],
            origin: origin.into(),
            private_browsing: false,
        }
    }

    fn dummy_video_track() -> MediaStreamTrack {
        MediaStreamTrack::new(
            "stream-1".into(),
            "video-1".into(),
            "camera".into(),
            RtpCodecKind::Video,
            vec![RTCRtpEncodingParameters {
                rtp_coding_parameters: RTCRtpCodingParameters {
                    ssrc: Some(1001),
                    ..Default::default()
                },
                codec: RTCRtpCodec {
                    mime_type: "video/VP8".into(),
                    clock_rate: 90000,
                    channels: 0,
                    sdp_fmtp_line: String::new(),
                    rtcp_feedback: vec![],
                },
                ..Default::default()
            }],
        )
    }

    #[test]
    fn enforces_camera_and_microphone_permissions_and_origin_cleanup() {
        let mut host = RtcBridgeHost::new(StaticPermissions {
            camera: PermissionDecision::Denied,
            mic: PermissionDecision::Granted,
        });
        let c = caller("https://meet.example");
        let peer_id = host.create_peer_connection(&c).unwrap();
        assert_eq!(host.peer_origin(peer_id), Some("https://meet.example"));

        // Camera denied -> fail closed
        assert_eq!(
            host.add_media_track(
                peer_id,
                &c,
                MediaCaptureKind::VideoCamera,
                dummy_video_track()
            ),
            Err(CapabilityError::Denied)
        );

        // Cross-origin caller rejected
        let other = caller("https://evil.example");
        assert_eq!(
            host.add_media_track(
                peer_id,
                &other,
                MediaCaptureKind::AudioMicrophone,
                dummy_video_track()
            ),
            Err(CapabilityError::InvalidContext)
        );

        host.close_peer_connection(peer_id).unwrap();
        assert_eq!(host.peer_count(), 0);
    }

    #[test]
    fn virtual_clock_loopback_exchanges_ordered_and_unordered_datachannels_without_sockets() {
        let mut clock = VirtualClock::new();
        let mut host = RtcBridgeHost::new(StaticPermissions {
            camera: PermissionDecision::Granted,
            mic: PermissionDecision::Granted,
        });
        let offer_caller = caller("https://offer.example");
        let answer_caller = caller("https://answer.example");

        let offer_id = host
            .create_peer_connection_with_role(&offer_caller, RTCDtlsRole::Server, clock.now())
            .unwrap();
        let answer_id = host
            .create_peer_connection_with_role(&answer_caller, RTCDtlsRole::Client, clock.now())
            .unwrap();

        // Create both an ordered channel and an unordered negotiated channel
        let ordered_init = RTCDataChannelInit {
            ordered: true,
            negotiated: Some(1),
            ..Default::default()
        };
        let unordered_init = RTCDataChannelInit {
            ordered: false,
            max_retransmits: Some(0),
            negotiated: Some(2),
            ..Default::default()
        };

        let offer_ord = host
            .create_data_channel(offer_id, "ordered", Some(ordered_init.clone()))
            .unwrap();
        let answer_ord = host
            .create_data_channel(answer_id, "ordered", Some(ordered_init))
            .unwrap();
        let offer_unord = host
            .create_data_channel(offer_id, "unordered", Some(unordered_init.clone()))
            .unwrap();
        let answer_unord = host
            .create_data_channel(answer_id, "unordered", Some(unordered_init))
            .unwrap();

        // Add virtual host ICE candidates before SDP exchange
        let offer_cand = virtual_host_candidate(OFFERER_VIRTUAL_ADDR).unwrap();
        let answer_cand = virtual_host_candidate(ANSWERER_VIRTUAL_ADDR).unwrap();
        host.add_local_candidate(offer_id, offer_cand.clone())
            .unwrap();
        host.add_local_candidate(answer_id, answer_cand.clone())
            .unwrap();

        let offer = host.create_offer(offer_id).unwrap();
        host.set_local_description(offer_id, clock.now(), offer.clone())
            .unwrap();
        host.set_remote_description(answer_id, clock.now(), offer)
            .unwrap();

        let answer = host.create_answer(answer_id).unwrap();
        host.set_local_description(answer_id, clock.now(), answer.clone())
            .unwrap();
        host.set_remote_description(offer_id, clock.now(), answer)
            .unwrap();

        host.add_remote_candidate(offer_id, answer_cand).unwrap();
        host.add_remote_candidate(answer_id, offer_cand).unwrap();

        let mut offer_connected = false;
        let mut answer_connected = false;
        let mut offer_open_ord = false;
        let mut offer_open_unord = false;
        let mut answer_open_ord = false;
        let mut answer_open_unord = false;
        let mut sent = false;
        let mut offer_msgs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut answer_msgs: Vec<(usize, Vec<u8>)> = Vec::new();

        for _ in 0..400 {
            let mut o_ev = Vec::new();
            let mut a_ev = Vec::new();
            {
                let (offer_pc, answer_pc) = host.get_two_peers_mut(offer_id, answer_id).unwrap();
                step_virtual_loopback(
                    &mut clock,
                    offer_pc,
                    answer_pc,
                    &mut o_ev,
                    &mut a_ev,
                    &mut offer_msgs,
                    &mut answer_msgs,
                )
                .unwrap();
            }

            for ev in o_ev {
                match ev {
                    RTCPeerConnectionEvent::OnConnectionStateChangeEvent(
                        RTCPeerConnectionState::Connected,
                    ) => offer_connected = true,
                    RTCPeerConnectionEvent::OnDataChannel(RTCDataChannelEvent::OnOpen(id)) => {
                        if id == offer_ord {
                            offer_open_ord = true;
                        } else if id == offer_unord {
                            offer_open_unord = true;
                        }
                    }
                    _ => {}
                }
            }
            for ev in a_ev {
                match ev {
                    RTCPeerConnectionEvent::OnConnectionStateChangeEvent(
                        RTCPeerConnectionState::Connected,
                    ) => answer_connected = true,
                    RTCPeerConnectionEvent::OnDataChannel(RTCDataChannelEvent::OnOpen(id)) => {
                        if id == answer_ord {
                            answer_open_ord = true;
                        } else if id == answer_unord {
                            answer_open_unord = true;
                        }
                    }
                    _ => {}
                }
            }

            if !sent
                && offer_connected
                && answer_connected
                && offer_open_ord
                && offer_open_unord
                && answer_open_ord
                && answer_open_unord
            {
                host.send_data_channel_text(offer_id, offer_ord, clock.now(), "ordered-ping")
                    .unwrap();
                host.send_data_channel_bytes(offer_id, offer_unord, clock.now(), b"unordered-ping")
                    .unwrap();
                host.send_data_channel_text(answer_id, answer_ord, clock.now(), "ordered-pong")
                    .unwrap();
                sent = true;
            }

            if answer_msgs.len() >= 2 && !offer_msgs.is_empty() {
                break;
            }
        }

        assert!(
            offer_connected && answer_connected,
            "DTLS/ICE did not connect"
        );
        assert!(
            answer_msgs
                .iter()
                .any(|(id, data)| *id == answer_ord && data == b"ordered-ping")
        );
        assert!(
            answer_msgs
                .iter()
                .any(|(id, data)| *id == answer_unord && data == b"unordered-ping")
        );
        assert!(
            offer_msgs
                .iter()
                .any(|(id, data)| *id == offer_ord && data == b"ordered-pong")
        );
    }
}
