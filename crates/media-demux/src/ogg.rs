//! Bounded Ogg demuxer adapter over `media-ogg 0.5.0` with RFC 7845 `OpusTiming`.

use crate::{
    AudioInfo, CodecId, ContainerFormat, DemuxError, DemuxLimits, DemuxedMedia, DemuxedPacket,
    DemuxedTrack, TrackKind,
};
use media_ogg::strict_opus::{OpusLimits, open_bounded_opus};
use media_ogg::{Codec, OggFile, OpusTiming, VorbisInfo, open};

fn parse_opus_head_pre_skip_channels_rate(head: &[u8]) -> Option<(u32, u16, u32)> {
    if head.len() < 19 || !head.starts_with(b"OpusHead") {
        return None;
    }
    let channels = u16::from(head[9]);
    let pre_skip = u32::from(u16::from_le_bytes([head[10], head[11]]));
    let _input_rate = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    // RFC 7845 Opus output sample rate is always 48 kHz.
    Some((pre_skip, channels, 48_000))
}

fn samples_48k_to_us(samples: i64) -> i64 {
    let scaled = (i128::from(samples) * 1_000_000) / 48_000;
    i64::try_from(scaled).unwrap_or(0)
}

fn ogg_file_to_demuxed(
    bytes: &[u8],
    file: OggFile,
    limits: &DemuxLimits,
) -> Result<DemuxedMedia, DemuxError> {
    if file.streams.len() > limits.max_tracks {
        return Err(DemuxError::LimitExceeded("max_tracks"));
    }

    let mut tracks = Vec::with_capacity(file.streams.len());
    let mut packets = Vec::new();
    let mut max_duration_us = 0u64;

    for (stream_idx, stream) in file.streams.iter().enumerate() {
        let track_id = stream.serial;
        let (kind, codec) = match stream.codec {
            Codec::Opus => (TrackKind::Audio, CodecId::Opus),
            Codec::Vorbis => (TrackKind::Audio, CodecId::Vorbis),
            Codec::Flac => (TrackKind::Audio, CodecId::Flac),
            Codec::Theora => (TrackKind::Video, CodecId::Theora),
            Codec::Speex | Codec::Unknown => (TrackKind::Unknown, CodecId::Unknown),
        };

        let first_hdr = stream.headers.first().map(Vec::as_slice).unwrap_or(&[]);
        if first_hdr.len() > limits.max_extra_data_bytes {
            return Err(DemuxError::LimitExceeded("max_extra_data_bytes"));
        }

        let (audio, opus_timing) = match stream.codec {
            Codec::Opus => {
                let (pre_skip, channels, sr) = parse_opus_head_pre_skip_channels_rate(first_hdr)
                    .ok_or(DemuxError::Malformed("invalid OpusHead in Ogg stream"))?;
                let timing = OpusTiming::of(stream, pre_skip);
                let total_us = samples_48k_to_us(timing.total).max(0) as u64;
                max_duration_us = max_duration_us.max(total_us);
                (
                    Some(AudioInfo {
                        sample_rate: sr,
                        channels,
                        bit_depth: None,
                        pre_skip_samples: pre_skip,
                        codec_delay_ns: u64::from(pre_skip) * 1_000_000_000 / 48_000,
                        seek_pre_roll_ns: 80_000_000, // RFC 7845 80ms default pre-roll
                    }),
                    Some(timing),
                )
            }
            Codec::Vorbis => {
                let info = VorbisInfo::parse(first_hdr)
                    .ok_or(DemuxError::Malformed("invalid Vorbis info header"))?;
                (
                    Some(AudioInfo {
                        sample_rate: info.sample_rate,
                        channels: u16::from(info.channels),
                        bit_depth: None,
                        pre_skip_samples: 0,
                        codec_delay_ns: 0,
                        seek_pre_roll_ns: 0,
                    }),
                    None,
                )
            }
            _ => (None, None),
        };

        tracks.push(DemuxedTrack {
            id: track_id,
            kind,
            codec,
            timescale_num: 1,
            timescale_den: 48_000,
            video: None,
            audio,
            extra_data: first_hdr.to_vec(),
        });

        for (pkt_idx, pkt) in stream.packets.iter().enumerate() {
            if packets.len() >= limits.max_packets {
                return Err(DemuxError::LimitExceeded("max_packets"));
            }
            if pkt.size as usize > limits.max_packet_bytes {
                return Err(DemuxError::LimitExceeded("max_packet_bytes"));
            }
            let data = file
                .read_packet(bytes, stream_idx, pkt_idx)
                .map_err(|e| DemuxError::Ogg(e.to_string()))?;

            let (pts_us, duration_us, discard) = if let Some(ref timing) = opus_timing {
                let start_samples = timing.starts.get(pkt_idx).copied().unwrap_or(0);
                let dur_samples = timing.durations.get(pkt_idx).copied().unwrap_or(0);
                let end_samples = start_samples.saturating_add(i64::from(dur_samples));
                let discard = end_samples <= 0 || start_samples >= timing.total;
                (
                    samples_48k_to_us(start_samples),
                    samples_48k_to_us(i64::from(dur_samples)).max(0) as u64,
                    discard,
                )
            } else {
                let pts = pkt.granule.map(samples_48k_to_us).unwrap_or(0);
                (pts, 0, false)
            };

            packets.push(DemuxedPacket {
                track_id,
                pts_us,
                dts_us: pts_us,
                duration_us,
                sample_index: pkt_idx as u64,
                keyframe: true,
                discard,
                data,
            });
        }
    }

    Ok(DemuxedMedia {
        format: ContainerFormat::Ogg,
        duration_us: (max_duration_us > 0).then_some(max_duration_us),
        tracks,
        packets,
        warnings: file.warnings,
    })
}

/// Demuxes an Ogg container under `limits`.
pub fn demux_ogg(bytes: &[u8], limits: &DemuxLimits) -> Result<DemuxedMedia, DemuxError> {
    if bytes.is_empty() {
        return Err(DemuxError::EmptyInput);
    }
    if bytes.len() > limits.max_input_bytes {
        return Err(DemuxError::LimitExceeded("max_input_bytes"));
    }
    let file = open(bytes).map_err(|e| DemuxError::Ogg(e.to_string()))?;
    if file.streams.is_empty() {
        return Err(DemuxError::Malformed("Ogg file contains no streams"));
    }
    ogg_file_to_demuxed(bytes, file, limits)
}

/// Strict RFC 7845 single-stream Ogg Opus admission via `media_ogg::strict_opus::open_bounded_opus`.
pub fn demux_ogg_strict_opus(
    bytes: &[u8],
    limits: &DemuxLimits,
) -> Result<DemuxedMedia, DemuxError> {
    let opus_limits = OpusLimits {
        input_bytes: limits.max_input_bytes,
        pages: limits.max_packets.saturating_add(4).max(3),
        packets: limits.max_packets.saturating_add(3).max(3),
        packet_bytes: limits.max_packet_bytes.max(1),
    };
    let file = open_bounded_opus(bytes, opus_limits).map_err(DemuxError::Ogg)?;
    ogg_file_to_demuxed(bytes, file, limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DemuxLimits, demux_bytes};
    use media_ogg::crc32;

    fn ogg_page(out: &mut Vec<u8>, flags: u8, granule: i64, seq: u32, packet: &[u8]) {
        assert!(packet.len() < 255);
        let start = out.len();
        out.extend_from_slice(b"OggS");
        out.push(0);
        out.push(flags);
        out.extend_from_slice(&granule.to_le_bytes());
        out.extend_from_slice(&7u32.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.push(1);
        out.push(packet.len() as u8);
        out.extend_from_slice(packet);
        let crc = crc32(&out[start..]);
        out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
    }

    fn build_sample_ogg_opus() -> Vec<u8> {
        let mut ogg = Vec::new();
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, 1]); // v1, mono
        head.extend_from_slice(&312u16.to_le_bytes()); // pre_skip = 312
        head.extend_from_slice(&48_000u32.to_le_bytes());
        head.extend_from_slice(&[0, 0, 0]);
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&[0u8; 8]);
        // 20ms CELT packet (config 31 -> 960 samples @ 48kHz)
        let pkt1 = [0xF8, 0xFF, 0xFE];
        // Second packet on EOS page trimmed from 1920 to 1512 (312 pre-skip + 1200 playable)
        let pkt2 = [0xF8, 0xFF, 0xFE];
        ogg_page(&mut ogg, 0x02, 0, 0, &head);
        ogg_page(&mut ogg, 0x00, 0, 1, &tags);
        ogg_page(&mut ogg, 0x00, 960, 2, &pkt1);
        ogg_page(&mut ogg, 0x04, 1512, 3, &pkt2);
        ogg
    }

    #[test]
    fn demuxes_ogg_opus_with_rfc7845_timing_and_strict_rejection() {
        let ogg = build_sample_ogg_opus();
        let media = demux_bytes(&ogg, &DemuxLimits::default()).unwrap();
        assert_eq!(media.format, ContainerFormat::Ogg);
        assert_eq!(media.tracks.len(), 1);
        assert_eq!(media.tracks[0].codec, CodecId::Opus);
        assert_eq!(
            media.tracks[0].audio.as_ref().unwrap().pre_skip_samples,
            312
        );
        assert_eq!(media.duration_us, Some(25_000)); // 1200 / 48000 = 25ms
        assert_eq!(media.packets.len(), 2);
        // Packet 0 starts at -312 samples (-6500 us), duration 960 samples (20000 us)
        assert_eq!(media.packets[0].pts_us, -6_500);
        assert_eq!(media.packets[0].duration_us, 20_000);
        // Packet 1 starts at 648 samples (13500 us)
        assert_eq!(media.packets[1].pts_us, 13_500);

        // Strict Opus also accepts valid complete stream, and rejects trailing corruption
        assert!(demux_ogg_strict_opus(&ogg, &DemuxLimits::default()).is_ok());
        let mut corrupt = ogg.clone();
        *corrupt.last_mut().unwrap() ^= 0xFF;
        assert!(demux_ogg_strict_opus(&corrupt, &DemuxLimits::default()).is_err());
    }
}
