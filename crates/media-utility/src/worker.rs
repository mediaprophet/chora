//! Sandboxed Media Utility Process worker loop, IPC `PeerGuard`/`RouteStamp`/`FrameMailbox`
//! verification, and parent-side crash/restart isolation supervisor (`ATP-7B-3`, `ATP-7B-5`).

use browser_abi::ipc::{
    Control, ControlEnvelope, ExecutionProfile, Frame, FrameMailbox, Nonce, PeerGuard, PeerRole,
    ProtocolError, RouteStamp, Sequence, WireMessage, checked_frame_layout,
};
use browser_abi::sandbox::validate_sandbox_request;
use media_demux::CodecId;

use crate::av1_rav1d::Rav1dAv1Decoder;
use crate::opus_decode::OpusUtilityDecoder;
use crate::os_codec::{PlatformMediaDecoder, default_platform_decoder};
use crate::raster::{DecodedRasterImage, decode_raster_auto};
use crate::{DecodedAudioFrame, DecodedVideoFrame, UtilityError};

/// Sandbox admission configuration passed to the Media Utility Process on startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxAdmissionConfig {
    pub sandbox: bool,
    pub multiprocess: bool,
    pub multiprocess_compiled: bool,
    pub platform_supported: bool,
}

impl Default for SandboxAdmissionConfig {
    fn default() -> Self {
        Self {
            sandbox: true,
            multiprocess: true,
            multiprocess_compiled: true,
            platform_supported: true,
        }
    }
}

/// Media decode request dispatched across the isolated utility boundary.
#[derive(Clone, Debug)]
pub enum MediaDecodeRequest {
    Raster {
        capture_id: u64,
        bytes: Vec<u8>,
    },
    VideoPacket {
        capture_id: u64,
        codec: CodecId,
        width: u32,
        height: u32,
        pts_us: i64,
        extra_data: Vec<u8>,
        packet: Vec<u8>,
    },
    AudioPacket {
        codec: CodecId,
        sample_rate: u32,
        channels: u16,
        pts_us: i64,
        extra_data: Vec<u8>,
        packet: Vec<u8>,
    },
}

/// Decoded media payload emitted by [`MediaUtilityWorker`].
#[derive(Clone, Debug)]
pub enum MediaDecodeOutput {
    Raster(DecodedRasterImage),
    VideoFrames(Vec<DecodedVideoFrame>),
    AudioFrame(DecodedAudioFrame),
}

/// Isolated Media Utility Process worker state.
pub struct MediaUtilityWorker {
    stamp: RouteStamp,
    worker_guard: PeerGuard,
    worker_seq: Sequence,
    av1: Option<Rav1dAv1Decoder>,
    opus: Option<OpusUtilityDecoder>,
    os_codec: Box<dyn PlatformMediaDecoder>,
}

impl MediaUtilityWorker {
    /// Initializes a utility worker after fail-closed sandbox admission re-validation.
    pub fn start(
        admission: SandboxAdmissionConfig,
        stamp: RouteStamp,
        init_envelope: WireMessage,
        os_codec: Option<Box<dyn PlatformMediaDecoder>>,
    ) -> Result<(Self, WireMessage), UtilityError> {
        validate_sandbox_request(
            admission.sandbox,
            admission.multiprocess,
            admission.multiprocess_compiled,
            admission.platform_supported,
        )?;

        let mut worker_guard = PeerGuard::new(PeerRole::Worker, stamp.session);
        let verified = worker_guard.verify(init_envelope)?;
        let profile = match verified.message() {
            WireMessage::Control(ControlEnvelope {
                message: Control::Initialize { profile, .. },
                ..
            }) => *profile,
            _ => return Err(UtilityError::Protocol(ProtocolError::InvalidMessage)),
        };

        let mut worker_seq = Sequence::default();
        let ready = WireMessage::Control(ControlEnvelope {
            stamp,
            sequence: worker_seq.next()?,
            message: Control::Ready { profile },
        });

        Ok((
            Self {
                stamp,
                worker_guard,
                worker_seq,
                av1: None,
                opus: None,
                os_codec: os_codec.unwrap_or_else(default_platform_decoder),
            },
            ready,
        ))
    }

    pub fn os_backend_name(&self) -> &'static str {
        self.os_codec.backend_name()
    }

    /// Processes a parent control envelope (e.g. `Capture`) + decode request, binding
    /// any produced video/raster frame into a `WireMessage::Frame` with `RouteStamp`.
    pub fn handle_capture_and_decode(
        &mut self,
        parent_control: WireMessage,
        request: MediaDecodeRequest,
    ) -> Result<(MediaDecodeOutput, Option<WireMessage>), UtilityError> {
        let verified = self.worker_guard.verify(parent_control)?;
        if verified.message().stamp() != self.stamp {
            return Err(UtilityError::Protocol(ProtocolError::StaleFrame));
        }
        let capture_id = match verified.message() {
            WireMessage::Control(ControlEnvelope {
                message: Control::Capture { capture_id },
                ..
            }) => *capture_id,
            _ => return Err(UtilityError::Protocol(ProtocolError::InvalidMessage)),
        };

        let output = self.decode_inner(request)?;
        let frame_msg = match &output {
            MediaDecodeOutput::Raster(img) => {
                checked_frame_layout(img.width, img.height)?;
                Some(WireMessage::Frame(Frame {
                    stamp: self.stamp,
                    sequence: self.worker_seq.next()?,
                    capture_id,
                    width: img.width,
                    height: img.height,
                    rgba: img.rgba.clone(),
                }))
            }
            MediaDecodeOutput::VideoFrames(frames) => {
                if let Some(first) = frames.first() {
                    checked_frame_layout(first.width, first.height)?;
                    Some(WireMessage::Frame(Frame {
                        stamp: self.stamp,
                        sequence: self.worker_seq.next()?,
                        capture_id,
                        width: first.width,
                        height: first.height,
                        rgba: first.rgba.clone(),
                    }))
                } else {
                    None
                }
            }
            MediaDecodeOutput::AudioFrame(_) => None,
        };

        Ok((output, frame_msg))
    }

    fn decode_inner(
        &mut self,
        request: MediaDecodeRequest,
    ) -> Result<MediaDecodeOutput, UtilityError> {
        match request {
            MediaDecodeRequest::Raster { bytes, .. } => {
                Ok(MediaDecodeOutput::Raster(decode_raster_auto(&bytes)?))
            }
            MediaDecodeRequest::VideoPacket {
                codec,
                width,
                height,
                pts_us,
                extra_data,
                packet,
                ..
            } => match codec {
                CodecId::Av1 => {
                    checked_frame_layout(width, height)?;
                    if self.av1.is_none() {
                        self.av1 = Some(Rav1dAv1Decoder::new(width.saturating_mul(height))?);
                    }
                    let dec = self
                        .av1
                        .as_mut()
                        .ok_or_else(|| UtilityError::Av1("missing AV1 decoder".to_string()))?;
                    let frames = dec.decode_obu_packet(&packet, pts_us)?;
                    Ok(MediaDecodeOutput::VideoFrames(frames))
                }
                CodecId::H264 | CodecId::H265 => {
                    let frame = self.os_codec.decode_video(
                        codec,
                        &extra_data,
                        &packet,
                        width,
                        height,
                        pts_us,
                    )?;
                    Ok(MediaDecodeOutput::VideoFrames(vec![frame]))
                }
                other => Err(UtilityError::UnsupportedCodec(other)),
            },
            MediaDecodeRequest::AudioPacket {
                codec,
                sample_rate,
                channels,
                pts_us,
                extra_data,
                packet,
            } => match codec {
                CodecId::Opus => {
                    if self.opus.is_none() {
                        let dec = if extra_data.starts_with(b"OpusHead") {
                            OpusUtilityDecoder::from_opus_head(&extra_data)?
                        } else if extra_data.len() >= 11 {
                            OpusUtilityDecoder::from_dops(&extra_data)?
                        } else {
                            OpusUtilityDecoder::simple(
                                if sample_rate == 0 {
                                    48_000
                                } else {
                                    sample_rate
                                },
                                usize::from(channels.max(1)),
                            )?
                        };
                        self.opus = Some(dec);
                    }
                    let dec = self
                        .opus
                        .as_mut()
                        .ok_or_else(|| UtilityError::Opus("missing Opus decoder".to_string()))?;
                    let pkt = if packet.is_empty() {
                        None
                    } else {
                        Some(packet.as_slice())
                    };
                    Ok(MediaDecodeOutput::AudioFrame(
                        dec.decode_packet(pkt, pts_us)?,
                    ))
                }
                CodecId::Aac => {
                    let frame = self.os_codec.decode_audio(
                        codec,
                        &extra_data,
                        &packet,
                        sample_rate,
                        channels,
                        pts_us,
                    )?;
                    Ok(MediaDecodeOutput::AudioFrame(frame))
                }
                other => Err(UtilityError::UnsupportedCodec(other)),
            },
        }
    }
}

/// Parent-side supervisor isolating child media worker crashes/panics and restarting
/// with a fresh `RouteStamp` generation, `PeerGuard`, and `FrameMailbox`.
pub struct IsolatedUtilitySupervisor {
    admission: SandboxAdmissionConfig,
    stamp: RouteStamp,
    parent_seq: Sequence,
    parent_guard: PeerGuard,
    mailbox: FrameMailbox,
    capture_seq: u64,
    restart_count: u64,
    worker: Option<MediaUtilityWorker>,
    backend_factory: Box<dyn FnMut() -> Box<dyn PlatformMediaDecoder> + Send>,
}

impl IsolatedUtilitySupervisor {
    pub fn new(
        admission: SandboxAdmissionConfig,
        session: Nonce,
        backend_factory: Box<dyn FnMut() -> Box<dyn PlatformMediaDecoder> + Send>,
    ) -> Result<Self, UtilityError> {
        let stamp = RouteStamp {
            session,
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        };
        let mut sup = Self {
            admission,
            stamp,
            parent_seq: Sequence::default(),
            parent_guard: PeerGuard::new(PeerRole::Parent, session),
            mailbox: FrameMailbox::new(stamp),
            capture_seq: 0,
            restart_count: 0,
            worker: None,
            backend_factory,
        };
        sup.spawn_worker()?;
        Ok(sup)
    }

    pub fn generation(&self) -> u64 {
        self.stamp.generation
    }

    pub fn restart_count(&self) -> u64 {
        self.restart_count
    }

    fn spawn_worker(&mut self) -> Result<(), UtilityError> {
        let init_msg = WireMessage::Control(ControlEnvelope {
            stamp: self.stamp,
            sequence: self.parent_seq.next()?,
            message: Control::Initialize {
                profile: if self.admission.sandbox {
                    ExecutionProfile::RequireSandbox
                } else {
                    ExecutionProfile::TrustedEmbedding
                },
                private_browsing: false,
            },
        });
        let os_codec = (self.backend_factory)();
        let (worker, ready_msg) =
            MediaUtilityWorker::start(self.admission, self.stamp, init_msg, Some(os_codec))?;
        self.parent_guard.verify(ready_msg)?;
        self.worker = Some(worker);
        Ok(())
    }

    /// Executes one decode request inside an isolated OS thread boundary; if the child
    /// returns `ChildCrashed` or panics, restarts the worker with a bumped `RouteStamp` generation.
    pub fn decode_isolated(
        &mut self,
        request: MediaDecodeRequest,
    ) -> Result<MediaDecodeOutput, UtilityError> {
        let Some(mut worker) = self.worker.take() else {
            return Err(UtilityError::ChildCrashed("no active worker"));
        };
        self.capture_seq += 1;
        let capture_id = self.capture_seq;
        let needs_mailbox = matches!(
            request,
            MediaDecodeRequest::Raster { .. } | MediaDecodeRequest::VideoPacket { .. }
        );
        if needs_mailbox {
            self.mailbox.begin_capture(capture_id)?;
        }

        let ctrl = WireMessage::Control(ControlEnvelope {
            stamp: self.stamp,
            sequence: self.parent_seq.next()?,
            message: Control::Capture { capture_id },
        });

        let handle = std::thread::spawn(move || {
            let res = worker.handle_capture_and_decode(ctrl, request);
            (worker, res)
        });

        match handle.join() {
            Ok((worker_back, Ok((output, frame_opt)))) => {
                self.worker = Some(worker_back);
                if let Some(frame_msg) = frame_opt {
                    let verified = self.parent_guard.verify(frame_msg)?;
                    if let WireMessage::Frame(frame) = verified.into_inner() {
                        self.mailbox.publish(frame)?;
                        let _taken = self.mailbox.take();
                    }
                } else if needs_mailbox {
                    self.mailbox.cancel_capture();
                }
                Ok(output)
            }
            Ok((_dead_worker, Err(err))) => {
                if needs_mailbox {
                    self.mailbox.cancel_capture();
                }
                if matches!(err, UtilityError::ChildCrashed(_)) {
                    self.recover_after_crash()?;
                } else {
                    self.worker = Some(_dead_worker);
                }
                Err(err)
            }
            Err(_panic) => {
                if needs_mailbox {
                    self.mailbox.cancel_capture();
                }
                self.recover_after_crash()?;
                Err(UtilityError::ChildCrashed("worker thread panicked"))
            }
        }
    }

    pub fn take_published_frame(&mut self) -> Option<Frame> {
        self.mailbox.take()
    }

    fn recover_after_crash(&mut self) -> Result<(), UtilityError> {
        self.restart_count += 1;
        self.stamp = self.stamp.next_generation()?;
        self.parent_seq = Sequence::default();
        self.parent_guard = PeerGuard::new(PeerRole::Parent, self.stamp.session);
        self.mailbox.invalidate(self.stamp);
        self.spawn_worker()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::sandbox::SandboxPolicyError;

    use crate::os_codec::{MockOsCodecBackend, UnavailableOsCodec};

    fn test_stamp(session: Nonce) -> RouteStamp {
        RouteStamp {
            session,
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        }
    }

    #[test]
    fn worker_revalidates_sandbox_and_rejects_replay_and_wrong_session() {
        let session = [0xAA; 16];
        let stamp = test_stamp(session);
        let make_init = || {
            WireMessage::Control(ControlEnvelope {
                stamp,
                sequence: 1,
                message: Control::Initialize {
                    profile: ExecutionProfile::RequireSandbox,
                    private_browsing: false,
                },
            })
        };

        // Fail-closed sandbox admission check
        let bad_admission = SandboxAdmissionConfig {
            sandbox: true,
            multiprocess: false,
            multiprocess_compiled: true,
            platform_supported: true,
        };
        assert!(matches!(
            MediaUtilityWorker::start(bad_admission, stamp, make_init(), None),
            Err(UtilityError::Sandbox(
                SandboxPolicyError::MultiprocessDisabled
            ))
        ));

        // Valid startup
        let (mut worker, ready) = MediaUtilityWorker::start(
            SandboxAdmissionConfig::default(),
            stamp,
            make_init(),
            Some(Box::new(UnavailableOsCodec)),
        )
        .unwrap();
        assert_eq!(ready.sequence(), 1);

        // Replay sequence=1 fails closed
        let replay = WireMessage::Control(ControlEnvelope {
            stamp,
            sequence: 1,
            message: Control::Capture { capture_id: 1 },
        });
        assert!(matches!(
            worker.handle_capture_and_decode(
                replay,
                MediaDecodeRequest::Raster {
                    capture_id: 1,
                    bytes: vec![]
                }
            ),
            Err(UtilityError::Protocol(ProtocolError::Replay))
        ));

        // Stale/wrong session fails closed
        let mut wrong_stamp = stamp;
        wrong_stamp.session = [0xBB; 16];
        let wrong_init = WireMessage::Control(ControlEnvelope {
            stamp: wrong_stamp,
            sequence: 1,
            message: Control::Initialize {
                profile: ExecutionProfile::RequireSandbox,
                private_browsing: false,
            },
        });
        assert!(matches!(
            MediaUtilityWorker::start(
                SandboxAdmissionConfig::default(),
                stamp,
                wrong_init,
                Some(Box::new(UnavailableOsCodec)),
            ),
            Err(UtilityError::Protocol(ProtocolError::WrongSession))
        ));
    }

    #[test]
    fn os_codec_routing_fail_closed_and_crash_restart_isolation() {
        let session = [0x42; 16];

        // 1. UnavailableOsCodec fails closed on H.264 / H.265 / AAC
        let mut sup_unavail = IsolatedUtilitySupervisor::new(
            SandboxAdmissionConfig::default(),
            session,
            Box::new(|| Box::new(UnavailableOsCodec)),
        )
        .unwrap();
        assert!(matches!(
            sup_unavail.decode_isolated(MediaDecodeRequest::VideoPacket {
                capture_id: 1,
                codec: CodecId::H264,
                width: 16,
                height: 16,
                pts_us: 0,
                extra_data: vec![],
                packet: vec![0, 0, 0, 1, 0x65, 0x88],
            }),
            Err(UtilityError::UnsupportedCodec(CodecId::H264))
        ));

        // 2. MockOsCodecBackend routes H.264 / H.265 / AAC and isolates simulated crashes
        let mut sup = IsolatedUtilitySupervisor::new(
            SandboxAdmissionConfig::default(),
            session,
            Box::new(|| {
                Box::new(MockOsCodecBackend {
                    crash_on_magic: Some(b"CRASH".to_vec()),
                    ..MockOsCodecBackend::default()
                })
            }),
        )
        .unwrap();
        assert_eq!(sup.generation(), 1);
        assert_eq!(sup.restart_count(), 0);

        // Valid H.264 Annex-B decode
        let out = sup
            .decode_isolated(MediaDecodeRequest::VideoPacket {
                capture_id: 1,
                codec: CodecId::H264,
                width: 4,
                height: 4,
                pts_us: 1000,
                extra_data: vec![],
                packet: vec![0, 0, 0, 1, 0x65, 0x88],
            })
            .unwrap();
        assert!(matches!(out, MediaDecodeOutput::VideoFrames(ref f) if f.len() == 1));

        // Valid AAC decode
        let aac_out = sup
            .decode_isolated(MediaDecodeRequest::AudioPacket {
                codec: CodecId::Aac,
                sample_rate: 48_000,
                channels: 2,
                pts_us: 2000,
                extra_data: vec![0x11, 0x90],
                packet: vec![0x80, 0x10, 0x20],
            })
            .unwrap();
        assert!(matches!(aac_out, MediaDecodeOutput::AudioFrame(ref a) if a.channels == 2));

        // Simulated child crash triggers automatic isolated restart & generation bump
        let crash = sup.decode_isolated(MediaDecodeRequest::VideoPacket {
            capture_id: 2,
            codec: CodecId::H265,
            width: 4,
            height: 4,
            pts_us: 3000,
            extra_data: vec![],
            packet: b"CRASH_PAYLOAD".to_vec(),
        });
        assert!(matches!(crash, Err(UtilityError::ChildCrashed(_))));
        assert_eq!(sup.restart_count(), 1);
        assert_eq!(sup.generation(), 2);

        // Subsequent H.265 decode succeeds seamlessly on the restarted child worker
        let recovered = sup
            .decode_isolated(MediaDecodeRequest::VideoPacket {
                capture_id: 3,
                codec: CodecId::H265,
                width: 4,
                height: 4,
                pts_us: 4000,
                extra_data: vec![],
                packet: vec![0, 0, 0, 1, 0x26, 0x01],
            })
            .unwrap();
        assert!(matches!(recovered, MediaDecodeOutput::VideoFrames(ref f) if f.len() == 1));
    }
}
