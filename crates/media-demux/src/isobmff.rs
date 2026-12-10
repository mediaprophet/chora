//! Bounded ISOBMFF / MP4 / fMP4 demuxer adapter over `iso-bmff 0.1.3`.

use crate::{
    AudioInfo, CodecId, ContainerFormat, DemuxError, DemuxLimits, DemuxedMedia, DemuxedPacket,
    DemuxedTrack, TrackKind, VideoInfo, scale_ticks_to_us, scale_u64_ticks_to_us,
};
use iso_bmff::Demuxer;
use iso_bmff::isobmff::parse_header;

const CONTAINER_BOXES: [&[u8; 4]; 8] = [
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"moof", b"traf",
];

/// Pre-validates ISOBMFF box framing fail-closed so truncated, zero-length, or
/// excessively nested/oversized boxes are rejected before sample extraction.
fn validate_boxes(
    data: &[u8],
    depth: usize,
    limits: &DemuxLimits,
    saw_moov: &mut bool,
    saw_trak: &mut usize,
) -> Result<(), DemuxError> {
    if depth > limits.max_box_depth {
        return Err(DemuxError::LimitExceeded("max_box_depth"));
    }
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 8 > data.len() {
            return Err(DemuxError::Malformed("truncated ISOBMFF box header"));
        }
        let hdr =
            parse_header(&data[pos..]).ok_or(DemuxError::Malformed("invalid ISOBMFF box size"))?;
        if hdr.size < hdr.header_len {
            return Err(DemuxError::Malformed(
                "ISOBMFF box size smaller than header",
            ));
        }
        let end = pos
            .checked_add(hdr.size)
            .ok_or(DemuxError::Malformed("ISOBMFF box offset overflow"))?;
        if end > data.len() {
            return Err(DemuxError::Malformed("truncated ISOBMFF box payload"));
        }
        if hdr.size > limits.max_input_bytes {
            return Err(DemuxError::LimitExceeded("max_input_bytes"));
        }
        let payload = &data[pos + hdr.header_len..end];
        match &hdr.typ.0 {
            b"moov" => *saw_moov = true,
            b"trak" => {
                *saw_trak = saw_trak
                    .checked_add(1)
                    .ok_or(DemuxError::LimitExceeded("max_tracks"))?;
                if *saw_trak > limits.max_tracks {
                    return Err(DemuxError::LimitExceeded("max_tracks"));
                }
            }
            b"stsz" => {
                // FullBox (4) + sample_size (4) + sample_count (4)
                if payload.len() < 12 {
                    return Err(DemuxError::Malformed("truncated stsz box"));
                }
                let sample_count =
                    u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;
                if sample_count > limits.max_packets {
                    return Err(DemuxError::LimitExceeded("max_packets"));
                }
            }
            b"trun" => {
                // FullBox (4) + sample_count (4)
                if payload.len() < 8 {
                    return Err(DemuxError::Malformed("truncated trun box"));
                }
                let sample_count =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                if sample_count > limits.max_packets {
                    return Err(DemuxError::LimitExceeded("max_packets"));
                }
            }
            _ => {}
        }
        if CONTAINER_BOXES.contains(&&hdr.typ.0) {
            validate_boxes(payload, depth + 1, limits, saw_moov, saw_trak)?;
        }
        pos = end;
    }
    Ok(())
}

fn map_codec(codec: iso_bmff::Codec) -> (TrackKind, CodecId) {
    match codec {
        iso_bmff::Codec::Av1 => (TrackKind::Video, CodecId::Av1),
        iso_bmff::Codec::H264 => (TrackKind::Video, CodecId::H264),
        iso_bmff::Codec::Hevc => (TrackKind::Video, CodecId::H265),
        iso_bmff::Codec::Vp9 => (TrackKind::Video, CodecId::Vp9),
        iso_bmff::Codec::Aac => (TrackKind::Audio, CodecId::Aac),
        iso_bmff::Codec::Opus => (TrackKind::Audio, CodecId::Opus),
        iso_bmff::Codec::WebVtt => (TrackKind::Subtitle, CodecId::WebVtt),
        iso_bmff::Codec::Tx3g => (TrackKind::Subtitle, CodecId::Tx3g),
        _ => (TrackKind::Unknown, CodecId::Unknown),
    }
}

/// Demuxes an ISOBMFF / MP4 / fMP4 byte slice under `limits`.
pub fn demux_isobmff(bytes: &[u8], limits: &DemuxLimits) -> Result<DemuxedMedia, DemuxError> {
    if bytes.is_empty() {
        return Err(DemuxError::EmptyInput);
    }
    if bytes.len() > limits.max_input_bytes {
        return Err(DemuxError::LimitExceeded("max_input_bytes"));
    }

    let mut saw_moov = false;
    let mut saw_trak = 0usize;
    validate_boxes(bytes, 0, limits, &mut saw_moov, &mut saw_trak)?;
    if !saw_moov {
        return Err(DemuxError::Malformed("missing moov box"));
    }

    let mut demuxer = Demuxer::new();
    demuxer.push_bytes(bytes);

    let streams = demuxer.streams();
    if streams.is_empty() {
        return Err(DemuxError::Malformed("no valid tracks in moov"));
    }
    if streams.len() > limits.max_tracks {
        return Err(DemuxError::LimitExceeded("max_tracks"));
    }

    let mut tracks = Vec::with_capacity(streams.len());
    for t in streams {
        if t.extra_data.len() > limits.max_extra_data_bytes {
            return Err(DemuxError::LimitExceeded("max_extra_data_bytes"));
        }
        let (kind, codec) = map_codec(t.codec);
        let video = if kind == TrackKind::Video {
            Some(VideoInfo {
                width: t.width,
                height: t.height,
                alpha_mode: false,
                color: None,
            })
        } else {
            None
        };
        let audio = if kind == TrackKind::Audio {
            let sr = if t.time_base.den > 0 {
                t.time_base.den
            } else {
                48_000
            };
            Some(AudioInfo {
                sample_rate: sr,
                channels: 2,
                bit_depth: None,
                pre_skip_samples: 0,
                codec_delay_ns: 0,
                seek_pre_roll_ns: 0,
            })
        } else {
            None
        };
        tracks.push(DemuxedTrack {
            id: t.id,
            kind,
            codec,
            timescale_num: t.time_base.num,
            timescale_den: t.time_base.den,
            video,
            audio,
            extra_data: t.extra_data.to_vec(),
        });
    }

    let mut packets = Vec::new();
    let mut max_end_us: u64 = 0;
    let mut sample_idx_per_track = vec![0u64; tracks.len()];
    while let Some(sample) = demuxer.poll_packet() {
        if packets.len() >= limits.max_packets {
            return Err(DemuxError::LimitExceeded("max_packets"));
        }
        if sample.payload.len() > limits.max_packet_bytes {
            return Err(DemuxError::LimitExceeded("max_packet_bytes"));
        }
        let track_pos = tracks
            .iter()
            .position(|tr| tr.id == sample.stream_id)
            .ok_or(DemuxError::Malformed("sample references unknown track"))?;
        let tr = &tracks[track_pos];
        let pts_us = scale_ticks_to_us(sample.pts, tr.timescale_num, tr.timescale_den);
        let dts_us = scale_ticks_to_us(sample.dts, tr.timescale_num, tr.timescale_den);
        let duration_us =
            scale_u64_ticks_to_us(sample.duration, tr.timescale_num, tr.timescale_den);
        if pts_us >= 0 {
            max_end_us = max_end_us.max((pts_us as u64).saturating_add(duration_us));
        }
        let sidx = sample_idx_per_track[track_pos];
        sample_idx_per_track[track_pos] += 1;
        packets.push(DemuxedPacket {
            track_id: sample.stream_id,
            pts_us,
            dts_us,
            duration_us,
            sample_index: sidx,
            keyframe: sample.is_keyframe,
            discard: sample.is_discard,
            data: sample.payload.to_vec(),
        });
    }

    Ok(DemuxedMedia {
        format: ContainerFormat::IsoBmff,
        duration_us: (max_end_us > 0).then_some(max_end_us),
        tracks,
        packets,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContainerFormat, DemuxLimits, demux_bytes};

    fn write_box(buf: &mut Vec<u8>, tag: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
        let start = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(tag);
        body(buf);
        let sz = u32::try_from(buf.len() - start).unwrap();
        buf[start..start + 4].copy_from_slice(&sz.to_be_bytes());
    }

    fn write_full_box(
        buf: &mut Vec<u8>,
        tag: &[u8; 4],
        version: u8,
        flags: u32,
        body: impl FnOnce(&mut Vec<u8>),
    ) {
        write_box(buf, tag, |b| {
            let vf = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
            b.extend_from_slice(&vf.to_be_bytes());
            body(b);
        });
    }

    fn build_minimal_av1_mp4(sample_payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        write_box(&mut out, b"ftyp", |b| {
            b.extend_from_slice(b"isom");
            b.extend_from_slice(&512u32.to_be_bytes());
            b.extend_from_slice(b"isomiso2av01mp41");
        });

        let mdat_header_pos = out.len();
        write_box(&mut out, b"mdat", |b| {
            b.extend_from_slice(sample_payload);
        });
        let sample_offset = (mdat_header_pos + 8) as u32;

        write_box(&mut out, b"moov", |b| {
            write_full_box(b, b"mvhd", 0, 0, |m| {
                m.extend_from_slice(&0u32.to_be_bytes()); // creation
                m.extend_from_slice(&0u32.to_be_bytes()); // mod
                m.extend_from_slice(&1000u32.to_be_bytes()); // timescale
                m.extend_from_slice(&1000u32.to_be_bytes()); // duration
                m.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
                m.extend_from_slice(&0x0100u16.to_be_bytes()); // volume
                m.extend_from_slice(&[0u8; 10]);
                for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    m.extend_from_slice(&v.to_be_bytes());
                }
                m.extend_from_slice(&[0u8; 24]);
                m.extend_from_slice(&2u32.to_be_bytes()); // next track id
            });
            write_box(b, b"trak", |tr| {
                write_full_box(tr, b"tkhd", 0, 3, |tk| {
                    tk.extend_from_slice(&0u32.to_be_bytes());
                    tk.extend_from_slice(&0u32.to_be_bytes());
                    tk.extend_from_slice(&1u32.to_be_bytes()); // track_id
                    tk.extend_from_slice(&0u32.to_be_bytes());
                    tk.extend_from_slice(&1000u32.to_be_bytes());
                    tk.extend_from_slice(&[0u8; 8]);
                    tk.extend_from_slice(&0u16.to_be_bytes());
                    tk.extend_from_slice(&0u16.to_be_bytes());
                    tk.extend_from_slice(&0u16.to_be_bytes());
                    tk.extend_from_slice(&0u16.to_be_bytes());
                    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                        tk.extend_from_slice(&v.to_be_bytes());
                    }
                    tk.extend_from_slice(&(64u32 << 16).to_be_bytes());
                    tk.extend_from_slice(&(64u32 << 16).to_be_bytes());
                });
                write_box(tr, b"mdia", |md| {
                    write_full_box(md, b"mdhd", 0, 0, |mh| {
                        mh.extend_from_slice(&0u32.to_be_bytes());
                        mh.extend_from_slice(&0u32.to_be_bytes());
                        mh.extend_from_slice(&30u32.to_be_bytes()); // timescale 30Hz
                        mh.extend_from_slice(&30u32.to_be_bytes());
                        mh.extend_from_slice(&0x55C4u16.to_be_bytes());
                        mh.extend_from_slice(&0u16.to_be_bytes());
                    });
                    write_full_box(md, b"hdlr", 0, 0, |hd| {
                        hd.extend_from_slice(&0u32.to_be_bytes());
                        hd.extend_from_slice(b"vide");
                        hd.extend_from_slice(&[0u8; 12]);
                        hd.extend_from_slice(b"VideoHandler\0");
                    });
                    write_box(md, b"minf", |mf| {
                        write_box(mf, b"stbl", |sb| {
                            write_full_box(sb, b"stsd", 0, 0, |sd| {
                                sd.extend_from_slice(&1u32.to_be_bytes());
                                write_box(sd, b"av01", |av| {
                                    av.extend_from_slice(&[0u8; 6]);
                                    av.extend_from_slice(&1u16.to_be_bytes()); // data_ref_idx
                                    av.extend_from_slice(&[0u8; 16]);
                                    av.extend_from_slice(&64u16.to_be_bytes());
                                    av.extend_from_slice(&64u16.to_be_bytes());
                                    av.extend_from_slice(&0x0048_0000u32.to_be_bytes());
                                    av.extend_from_slice(&0x0048_0000u32.to_be_bytes());
                                    av.extend_from_slice(&0u32.to_be_bytes());
                                    av.extend_from_slice(&1u16.to_be_bytes());
                                    av.extend_from_slice(&[0u8; 32]);
                                    av.extend_from_slice(&0x0018u16.to_be_bytes());
                                    av.extend_from_slice(&(-1i16).to_be_bytes());
                                    write_box(av, b"av1C", |c| {
                                        c.extend_from_slice(&[0x81, 0x08, 0x0C, 0x00]);
                                    });
                                });
                            });
                            write_full_box(sb, b"stts", 0, 0, |ts| {
                                ts.extend_from_slice(&1u32.to_be_bytes());
                                ts.extend_from_slice(&1u32.to_be_bytes());
                                ts.extend_from_slice(&1u32.to_be_bytes());
                            });
                            write_full_box(sb, b"stsc", 0, 0, |sc| {
                                sc.extend_from_slice(&1u32.to_be_bytes());
                                sc.extend_from_slice(&1u32.to_be_bytes());
                                sc.extend_from_slice(&1u32.to_be_bytes());
                                sc.extend_from_slice(&1u32.to_be_bytes());
                            });
                            write_full_box(sb, b"stsz", 0, 0, |sz| {
                                sz.extend_from_slice(&(sample_payload.len() as u32).to_be_bytes());
                                sz.extend_from_slice(&1u32.to_be_bytes());
                            });
                            write_full_box(sb, b"stco", 0, 0, |co| {
                                co.extend_from_slice(&1u32.to_be_bytes());
                                co.extend_from_slice(&sample_offset.to_be_bytes());
                            });
                            write_full_box(sb, b"stss", 0, 0, |ss| {
                                ss.extend_from_slice(&1u32.to_be_bytes());
                                ss.extend_from_slice(&1u32.to_be_bytes());
                            });
                        });
                    });
                });
            });
        });
        out
    }

    #[test]
    fn demuxes_synthetic_isobmff_av1_and_rejects_truncated_and_oversized_boxes() {
        let payload = b"\x12\x00\x0A\x0Aobu_payload";
        let mp4 = build_minimal_av1_mp4(payload);
        let media = demux_bytes(&mp4, &DemuxLimits::default()).unwrap();
        assert_eq!(media.format, ContainerFormat::IsoBmff);
        assert_eq!(media.tracks.len(), 1);
        assert_eq!(media.tracks[0].codec, CodecId::Av1);
        assert_eq!(media.tracks[0].kind, TrackKind::Video);
        assert_eq!(media.tracks[0].video.as_ref().unwrap().width, 64);
        assert_eq!(media.tracks[0].video.as_ref().unwrap().height, 64);
        assert_eq!(media.packets.len(), 1);
        assert_eq!(media.packets[0].data, payload);
        assert!(media.packets[0].keyframe);
        assert_eq!(media.packets[0].duration_us, 33_333);

        // Truncated moov box fails closed
        let truncated = &mp4[..mp4.len() - 4];
        assert!(matches!(
            demux_bytes(truncated, &DemuxLimits::default()),
            Err(DemuxError::Malformed(_))
        ));

        // Oversized packet fails closed against DemuxLimits
        let tight = DemuxLimits {
            max_packet_bytes: 4,
            ..DemuxLimits::default()
        };
        assert!(matches!(
            demux_bytes(&mp4, &tight),
            Err(DemuxError::LimitExceeded("max_packet_bytes"))
        ));

        // Zero-length / malformed box size (< header_len) fails closed
        let mut bad_box = mp4.clone();
        let moov_pos = mp4.windows(4).position(|w| w == b"moov").unwrap() - 4;
        bad_box[moov_pos..moov_pos + 4].copy_from_slice(&4u32.to_be_bytes());
        assert!(matches!(
            demux_bytes(&bad_box, &DemuxLimits::default()),
            Err(DemuxError::Malformed(_))
        ));
    }
}
