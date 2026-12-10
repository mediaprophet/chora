//! Bounded Matroska / WebM demuxer adapter over `webm-iterable 0.7.1` + `matroska-demuxer 0.8.1`.

use std::collections::HashMap;
use std::io::Cursor;

use matroska_demuxer::{
    Frame, MatrixCoefficients, MatroskaFile, Range as MkvRange, TrackType, TransferCharacteristics,
};
use webm_iterable::WebmIterator;
use webm_iterable::matroska_spec::{Master, MatroskaSpec};

use crate::{
    AudioInfo, CodecId, ColorMetadata, ContainerFormat, DemuxError, DemuxLimits, DemuxedMedia,
    DemuxedPacket, DemuxedTrack, TrackKind, VideoInfo,
};

fn validate_ebml_stream(bytes: &[u8], limits: &DemuxLimits) -> Result<ContainerFormat, DemuxError> {
    let mut cursor = Cursor::new(bytes);
    let iter = WebmIterator::new(&mut cursor, &[]);
    let mut format = ContainerFormat::Matroska;
    let mut track_count = 0usize;
    let mut cue_count = 0usize;
    let mut block_count = 0usize;

    for tag_res in iter {
        let tag = tag_res.map_err(|e| DemuxError::Matroska(e.to_string()))?;
        match tag {
            MatroskaSpec::DocType(dt) => {
                if dt.trim_end_matches('\0') == "webm" {
                    format = ContainerFormat::WebM;
                }
            }
            MatroskaSpec::TrackEntry(Master::Start) => {
                track_count += 1;
                if track_count > limits.max_tracks {
                    return Err(DemuxError::LimitExceeded("max_tracks"));
                }
            }
            MatroskaSpec::CuePoint(Master::Start) => {
                cue_count += 1;
                if cue_count > limits.max_cue_entries {
                    return Err(DemuxError::LimitExceeded("max_cue_entries"));
                }
            }
            MatroskaSpec::CodecPrivate(data) => {
                if data.len() > limits.max_extra_data_bytes {
                    return Err(DemuxError::LimitExceeded("max_extra_data_bytes"));
                }
            }
            MatroskaSpec::SimpleBlock(data) | MatroskaSpec::Block(data) => {
                block_count += 1;
                if block_count > limits.max_packets {
                    return Err(DemuxError::LimitExceeded("max_packets"));
                }
                if data.len() > limits.max_packet_bytes {
                    return Err(DemuxError::LimitExceeded("max_packet_bytes"));
                }
            }
            _ => {}
        }
    }
    Ok(format)
}

fn map_mkv_codec(codec_id: &str) -> CodecId {
    match codec_id {
        "V_AV1" => CodecId::Av1,
        "V_VP8" => CodecId::Vp8,
        "V_VP9" => CodecId::Vp9,
        "V_MPEG4/ISO/AVC" => CodecId::H264,
        "V_MPEGH/ISO/HEVC" => CodecId::H265,
        "A_OPUS" => CodecId::Opus,
        "A_VORBIS" => CodecId::Vorbis,
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => CodecId::Aac,
        "A_PCM/INT/LIT" | "A_PCM/FLOAT/IEEE" => CodecId::Pcm,
        "A_FLAC" => CodecId::Flac,
        "S_TEXT/WEBVTT" => CodecId::WebVtt,
        _ => CodecId::Unknown,
    }
}

fn map_mkv_matrix(m: MatrixCoefficients) -> Option<u8> {
    match m {
        MatrixCoefficients::Identity => Some(0),
        MatrixCoefficients::Bt709 => Some(1),
        MatrixCoefficients::Bt470bg => Some(5),
        MatrixCoefficients::Smpte170 => Some(6),
        MatrixCoefficients::Bt2020Ncl => Some(9),
        _ => None,
    }
}

fn map_mkv_transfer(t: TransferCharacteristics) -> Option<u8> {
    match t {
        TransferCharacteristics::Bt709 => Some(1),
        TransferCharacteristics::Linear => Some(8),
        TransferCharacteristics::Iec61966_2_1 => Some(13),
        TransferCharacteristics::Bt2100 => Some(16),
        TransferCharacteristics::Hlg => Some(18),
        _ => None,
    }
}

/// Demuxes a Matroska or WebM container under `limits`.
pub fn demux_matroska(bytes: &[u8], limits: &DemuxLimits) -> Result<DemuxedMedia, DemuxError> {
    if bytes.is_empty() {
        return Err(DemuxError::EmptyInput);
    }
    if bytes.len() > limits.max_input_bytes {
        return Err(DemuxError::LimitExceeded("max_input_bytes"));
    }

    let format = validate_ebml_stream(bytes, limits)?;
    let mut mkv =
        MatroskaFile::open(Cursor::new(bytes)).map_err(|e| DemuxError::Matroska(e.to_string()))?;

    if mkv.tracks().is_empty() {
        return Err(DemuxError::Malformed("Matroska/WebM contains no tracks"));
    }
    if mkv.tracks().len() > limits.max_tracks {
        return Err(DemuxError::LimitExceeded("max_tracks"));
    }

    let timestamp_scale_ns = mkv.info().timestamp_scale().get();
    let duration_us = mkv.info().duration().map(|d| {
        let ns = d * (timestamp_scale_ns as f64);
        (ns / 1_000.0).max(0.0) as u64
    });

    let mut tracks = Vec::with_capacity(mkv.tracks().len());
    let mut track_meta_by_num: HashMap<u64, (u32, u64)> = HashMap::new();
    for entry in mkv.tracks() {
        let track_num = entry.track_number().get();
        let track_id = u32::try_from(track_num)
            .map_err(|_| DemuxError::Malformed("Matroska track number exceeds u32"))?;
        let extra = entry.codec_private().unwrap_or(&[]);
        if extra.len() > limits.max_extra_data_bytes {
            return Err(DemuxError::LimitExceeded("max_extra_data_bytes"));
        }
        let kind = match entry.track_type() {
            TrackType::Video => TrackKind::Video,
            TrackType::Audio => TrackKind::Audio,
            TrackType::Subtitle => TrackKind::Subtitle,
            _ => TrackKind::Unknown,
        };
        let codec = map_mkv_codec(entry.codec_id());
        let video = entry.video().map(|v| {
            let color = v.colour().map(|c| ColorMetadata {
                matrix_coefficients: c.matrix_coefficients().and_then(map_mkv_matrix),
                transfer_characteristics: c.transfer_characteristics().and_then(map_mkv_transfer),
                primaries: c.primaries().map(|p| match p {
                    matroska_demuxer::Primaries::Bt709 => 1,
                    matroska_demuxer::Primaries::Bt601 => 5,
                    matroska_demuxer::Primaries::Smpte170 => 6,
                    matroska_demuxer::Primaries::Bt2020 => 9,
                    _ => 2,
                }),
                full_range: c.range().map(|r| matches!(r, MkvRange::Full)),
                bits_per_channel: c.bits_per_channel().and_then(|b| u8::try_from(b).ok()),
            });
            VideoInfo {
                width: u32::try_from(v.pixel_width().get()).unwrap_or(u32::MAX),
                height: u32::try_from(v.pixel_height().get()).unwrap_or(u32::MAX),
                alpha_mode: v.alpha_mode() == Some(1),
                color,
            }
        });
        let codec_delay_ns = entry.codec_delay().unwrap_or(0);
        let audio = entry.audio().map(|a| AudioInfo {
            sample_rate: a
                .output_sampling_frequency()
                .unwrap_or_else(|| a.sampling_frequency())
                .round() as u32,
            channels: u16::try_from(a.channels().get()).unwrap_or(u16::MAX),
            bit_depth: a.bit_depth().and_then(|b| u8::try_from(b.get()).ok()),
            pre_skip_samples: 0,
            codec_delay_ns,
            seek_pre_roll_ns: entry.seek_pre_roll().unwrap_or(0),
        });

        track_meta_by_num.insert(track_num, (track_id, codec_delay_ns));
        tracks.push(DemuxedTrack {
            id: track_id,
            kind,
            codec,
            timescale_num: timestamp_scale_ns,
            timescale_den: 1_000_000_000,
            video,
            audio,
            extra_data: extra.to_vec(),
        });
    }

    let mut packets = Vec::new();
    let mut frame = Frame::default();
    let mut sample_counts: HashMap<u32, u64> = HashMap::new();
    while mkv
        .next_frame(&mut frame)
        .map_err(|e| DemuxError::Matroska(e.to_string()))?
    {
        if packets.len() >= limits.max_packets {
            return Err(DemuxError::LimitExceeded("max_packets"));
        }
        if frame.data.len() > limits.max_packet_bytes {
            return Err(DemuxError::LimitExceeded("max_packet_bytes"));
        }
        let &(track_id, codec_delay_ns) = track_meta_by_num
            .get(&frame.track)
            .ok_or(DemuxError::Malformed("Matroska frame for unknown track"))?;
        let ts_ns = i128::from(frame.timestamp) * i128::from(timestamp_scale_ns)
            - i128::from(codec_delay_ns);
        let pts_us = i64::try_from(ts_ns / 1_000).unwrap_or(0);
        let duration_us = frame
            .duration
            .map(|d| ((u128::from(d) * u128::from(timestamp_scale_ns)) / 1_000) as u64)
            .unwrap_or(0);
        let sidx = sample_counts.entry(track_id).or_insert(0);
        let cur_idx = *sidx;
        *sidx += 1;

        packets.push(DemuxedPacket {
            track_id,
            pts_us,
            dts_us: pts_us,
            duration_us,
            sample_index: cur_idx,
            keyframe: frame.is_keyframe.unwrap_or(true),
            discard: frame.is_discardable.unwrap_or(false) || frame.is_invisible,
            data: std::mem::take(&mut frame.data),
        });
    }

    Ok(DemuxedMedia {
        format,
        duration_us,
        tracks,
        packets,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContainerFormat, DemuxLimits, demux_bytes};
    use webm_iterable::WebmWriter;
    use webm_iterable::matroska_spec::{Block, Master, MatroskaSpec, SimpleBlock};

    fn build_minimal_webm_av1(frame_payload: &[u8]) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let mut writer = WebmWriter::new(&mut out);
        let mut block_bytes = Vec::new();
        // Track 1 (VINT 0x81), relative ts 0 (i16 BE), flags 0x80 (keyframe)
        block_bytes.push(0x81);
        block_bytes.extend_from_slice(&0i16.to_be_bytes());
        block_bytes.push(0x80);
        block_bytes.extend_from_slice(frame_payload);
        let _: Result<SimpleBlock, _> = block_bytes.as_slice().try_into();
        let _: Result<Block, _> = block_bytes.as_slice().try_into();

        let tags = vec![
            MatroskaSpec::Ebml(Master::Full(vec![
                MatroskaSpec::EbmlVersion(1),
                MatroskaSpec::EbmlReadVersion(1),
                MatroskaSpec::EbmlMaxIdLength(4),
                MatroskaSpec::EbmlMaxSizeLength(8),
                MatroskaSpec::DocType("webm".to_string()),
                MatroskaSpec::DocTypeVersion(4),
                MatroskaSpec::DocTypeReadVersion(2),
            ])),
            MatroskaSpec::Segment(Master::Start),
            MatroskaSpec::Info(Master::Full(vec![
                MatroskaSpec::TimestampScale(1_000_000),
                MatroskaSpec::MuxingApp("clean-room-test".to_string()),
                MatroskaSpec::WritingApp("clean-room-test".to_string()),
            ])),
            MatroskaSpec::Tracks(Master::Full(vec![MatroskaSpec::TrackEntry(Master::Full(
                vec![
                    MatroskaSpec::TrackNumber(1),
                    MatroskaSpec::TrackUID(1001),
                    MatroskaSpec::TrackType(1),
                    MatroskaSpec::CodecID("V_AV1".to_string()),
                    MatroskaSpec::Video(Master::Full(vec![
                        MatroskaSpec::PixelWidth(32),
                        MatroskaSpec::PixelHeight(32),
                    ])),
                ],
            ))])),
            MatroskaSpec::Cluster(Master::Full(vec![
                MatroskaSpec::Timestamp(10),
                MatroskaSpec::SimpleBlock(block_bytes),
            ])),
            MatroskaSpec::Segment(Master::End),
        ];
        for t in tags {
            writer.write(&t).unwrap();
        }
        out.into_inner()
    }

    #[test]
    fn demuxes_synthetic_webm_av1_and_rejects_corrupt_or_oversized() {
        let frame_data = b"\x12\x00\x0A\x08test_av1";
        let webm = build_minimal_webm_av1(frame_data);
        let media = demux_bytes(&webm, &DemuxLimits::default()).unwrap();
        assert_eq!(media.format, ContainerFormat::WebM);
        assert_eq!(media.tracks.len(), 1);
        assert_eq!(media.tracks[0].codec, CodecId::Av1);
        assert_eq!(media.tracks[0].video.as_ref().unwrap().width, 32);
        assert_eq!(media.packets.len(), 1);
        assert_eq!(media.packets[0].pts_us, 10_000);
        assert!(media.packets[0].keyframe);
        assert_eq!(media.packets[0].data, frame_data);

        // Reject packet size exceeding limit
        let tight = DemuxLimits {
            max_packet_bytes: 4,
            ..DemuxLimits::default()
        };
        assert!(matches!(
            demux_bytes(&webm, &tight),
            Err(DemuxError::LimitExceeded("max_packet_bytes"))
        ));

        // Corrupt EBML header fails closed
        let mut corrupt = webm.clone();
        corrupt[10..20].fill(0xFF);
        assert!(demux_bytes(&corrupt, &DemuxLimits::default()).is_err());
    }
}
