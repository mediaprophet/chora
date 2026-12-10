// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Bounded multiprocess `ipc-channel` transport + `CHOR` v1 `PeerGuard` framing.

use crate::protocol_bridge::{read_chor_message, write_chor_message};
use browser_abi::ipc::{
    Control, ControlEnvelope, Frame, Nonce, PeerGuard, PeerRole, ProtocolError, RouteStamp,
    Sequence, VerifiedMessage, WireMessage, ZeroCopySurfaceFrame,
};
use ipc_channel::ipc::{self, IpcOneShotServer, IpcReceiver, IpcSender};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

/// Wire packet transmitted over `ipc-channel`.
///
/// Control and RGBA8 frames are serialized strictly as `CHOR` v1 binary/JSON payloads
/// via `aether-chora-bridge-protocol::codec`. `ZeroCopySurfaceFrame` uses bounded
/// direct serialization and is validated identically through `PeerGuard`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransportPacket {
    ChorV1(Vec<u8>),
    ZeroCopySurface(ZeroCopySurfaceFrame),
}

/// Bootstrap handshake payload sent from worker to parent over `IpcOneShotServer`.
#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerChannelConnect {
    pub worker_to_parent: IpcReceiver<TransportPacket>,
    pub parent_to_worker: IpcSender<TransportPacket>,
}

/// Full-duplex `ipc-channel` endpoint protected by `PeerGuard` and `Sequence`.
pub struct BrokerEndpoint {
    tx: IpcSender<TransportPacket>,
    rx: IpcReceiver<TransportPacket>,
    guard: PeerGuard,
    seq: Sequence,
}

impl BrokerEndpoint {
    /// Creates an in-process connected `(parent, worker)` endpoint pair backed by `ipc-channel`.
    pub fn pair(session: Nonce) -> Result<(Self, Self), ProtocolError> {
        let (p2w_tx, p2w_rx) = ipc::channel()?;
        let (w2p_tx, w2p_rx) = ipc::channel()?;
        Ok((
            Self {
                tx: p2w_tx,
                rx: w2p_rx,
                guard: PeerGuard::new(PeerRole::Parent, session),
                seq: Sequence::default(),
            },
            Self {
                tx: w2p_tx,
                rx: p2w_rx,
                guard: PeerGuard::new(PeerRole::Worker, session),
                seq: Sequence::default(),
            },
        ))
    }

    pub fn next_sequence(&mut self) -> Result<u64, ProtocolError> {
        self.seq.next()
    }

    pub fn is_closed(&self) -> bool {
        self.guard.is_closed()
    }

    pub fn close(&mut self) {
        self.guard.close();
    }

    /// Encodes and sends a control message with the next monotonic sequence number.
    pub fn send_control(
        &mut self,
        stamp: RouteStamp,
        message: Control,
    ) -> Result<u64, ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        let sequence = self.seq.next()?;
        let wire = WireMessage::Control(ControlEnvelope {
            stamp,
            sequence,
            message,
        });
        self.send_wire(&wire)?;
        Ok(sequence)
    }

    /// Encodes and sends an RGBA8 frame with the next monotonic sequence number.
    pub fn send_frame(&mut self, mut frame: Frame) -> Result<u64, ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        let sequence = self.seq.next()?;
        frame.sequence = sequence;
        let wire = WireMessage::Frame(frame);
        self.send_wire(&wire)?;
        Ok(sequence)
    }

    /// Sends a zero-copy GPU surface handle with the next monotonic sequence number.
    pub fn send_zero_copy_surface(
        &mut self,
        mut frame: ZeroCopySurfaceFrame,
    ) -> Result<u64, ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        let sequence = self.seq.next()?;
        frame.sequence = sequence;
        let wire = WireMessage::ZeroCopySurface(frame);
        self.send_wire(&wire)?;
        Ok(sequence)
    }

    /// Encodes `message` (`CHOR` v1 for `Control`/`Frame`, bounded packet for `ZeroCopySurface`)
    /// and transmits it over `ipc-channel`.
    pub fn send_wire(&mut self, message: &WireMessage) -> Result<(), ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        message.validate()?;
        let packet = match message {
            WireMessage::Control(_) | WireMessage::Frame(_) => {
                let mut buf = Vec::new();
                write_chor_message(&mut buf, message)?;
                TransportPacket::ChorV1(buf)
            }
            WireMessage::ZeroCopySurface(z) => TransportPacket::ZeroCopySurface(*z),
        };
        self.tx
            .send(packet)
            .map_err(|e| ProtocolError::Io(std::io::Error::new(std::io::ErrorKind::BrokenPipe, e)))
    }

    /// Receives the next packet, decodes `CHOR` v1 if applicable, and verifies it
    /// fail-closed through `PeerGuard` (poisoning the endpoint on any violation).
    pub fn recv_verified(&mut self) -> Result<VerifiedMessage, ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        let packet = match self.rx.recv() {
            Ok(p) => p,
            Err(e) => {
                self.guard.close();
                return Err(ProtocolError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    e.to_string(),
                )));
            }
        };
        self.verify_packet(packet)
    }

    /// Non-blocking receive & verify.
    pub fn try_recv_verified(&mut self) -> Result<Option<VerifiedMessage>, ProtocolError> {
        if self.guard.is_closed() {
            return Err(ProtocolError::Closed);
        }
        match self.rx.try_recv() {
            Ok(packet) => self.verify_packet(packet).map(Some),
            Err(ipc_channel::TryRecvError::Empty) => Ok(None),
            Err(err) => {
                self.guard.close();
                Err(ProtocolError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    err.to_string(),
                )))
            }
        }
    }

    fn verify_packet(&mut self, packet: TransportPacket) -> Result<VerifiedMessage, ProtocolError> {
        let msg = match packet {
            TransportPacket::ChorV1(bytes) => {
                let mut cursor = Cursor::new(&bytes);
                match read_chor_message(&mut cursor) {
                    Ok(m) if (cursor.position() as usize) == bytes.len() => m,
                    Ok(_) => {
                        self.guard.close();
                        return Err(ProtocolError::InvalidHeader);
                    }
                    Err(e) => {
                        self.guard.close();
                        return Err(e);
                    }
                }
            }
            TransportPacket::ZeroCopySurface(z) => WireMessage::ZeroCopySurface(z),
        };
        self.guard.verify(msg)
    }
}

/// Parent-side one-shot `ipc-channel` server establishing a `BrokerEndpoint`.
pub struct IpcOneShotBroker {
    server: IpcOneShotServer<WorkerChannelConnect>,
    server_name: String,
    session: Nonce,
}

impl IpcOneShotBroker {
    pub fn new(session: Nonce) -> Result<Self, ProtocolError> {
        let (server, server_name) = IpcOneShotServer::new()?;
        Ok(Self {
            server,
            server_name,
            session,
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Accepts the worker connection and returns a parent `BrokerEndpoint`.
    pub fn accept(self) -> Result<BrokerEndpoint, ProtocolError> {
        let (_rx, connect) = self.server.accept().map_err(|e| {
            ProtocolError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                e.to_string(),
            ))
        })?;
        Ok(BrokerEndpoint {
            tx: connect.parent_to_worker,
            rx: connect.worker_to_parent,
            guard: PeerGuard::new(PeerRole::Parent, self.session),
            seq: Sequence::default(),
        })
    }

    /// Worker-side connect establishing the peer `BrokerEndpoint`.
    pub fn connect_worker(
        server_name: &str,
        session: Nonce,
    ) -> Result<BrokerEndpoint, ProtocolError> {
        let server_tx: IpcSender<WorkerChannelConnect> =
            IpcSender::connect(server_name.to_string())?;
        let (p2w_tx, p2w_rx) = ipc::channel()?;
        let (w2p_tx, w2p_rx) = ipc::channel()?;
        server_tx
            .send(WorkerChannelConnect {
                worker_to_parent: w2p_rx,
                parent_to_worker: p2w_tx,
            })
            .map_err(|e| {
                ProtocolError::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    e.to_string(),
                ))
            })?;
        Ok(BrokerEndpoint {
            tx: w2p_tx,
            rx: p2w_rx,
            guard: PeerGuard::new(PeerRole::Worker, session),
            seq: Sequence::default(),
        })
    }
}
