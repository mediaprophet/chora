//! End-to-end `ATP-7B-7` verification:
//! - Binaural HRTF & HOA panning asymmetry (`qualia-audio` + `etalon-signal`)
//! - `AudioRingBuffer` sink push/pop
//! - Full `media-demux` -> `media-utility` -> `webaudio` playback pipeline (Ogg/Opus & WebM/AV1)

use media_demux::{CodecId, ContainerFormat, DemuxLimits, demux_bytes};
use media_utility::os_codec::UnavailableOsCodec;
use media_utility::worker::{
    IsolatedUtilitySupervisor, MediaDecodeOutput, MediaDecodeRequest, SandboxAdmissionConfig,
};
use webaudio::{
    AudioBuffer, AudioBufferSourceNode, AudioContext, AudioNodeKind, AudioRingBuffer,
    OfflineAudioContext, PannerNode, PanningModel,
};

fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn ogg_page(out: &mut Vec<u8>, flags: u8, granule: i64, seq: u32, packet: &[u8]) {
    let start = out.len();
    out.extend_from_slice(b"OggS");
    out.push(0);
    out.push(flags);
    out.extend_from_slice(&granule.to_le_bytes());
    out.extend_from_slice(&99u32.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    out.push(1);
    out.push(packet.len() as u8);
    out.extend_from_slice(packet);
    let crc = ogg_crc32(&out[start..]);
    out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
}

fn build_ogg_opus_fixture() -> Vec<u8> {
    let mut ogg = Vec::new();
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, 1]); // v1, mono
    head.extend_from_slice(&0u16.to_le_bytes()); // pre_skip = 0
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&[0, 0, 0]);
    let mut tags = b"OpusTags".to_vec();
    tags.extend_from_slice(&[0u8; 8]);
    let pkt = [0xF8u8, 0xFF, 0xFE]; // 20ms mono CELT packet (960 samples)
    ogg_page(&mut ogg, 0x02, 0, 0, &head);
    ogg_page(&mut ogg, 0x00, 0, 1, &tags);
    ogg_page(&mut ogg, 0x04, 960, 2, &pkt);
    ogg
}

fn ebml_vint_size(len: usize) -> Vec<u8> {
    if len < 127 {
        vec![0x80 | (len as u8)]
    } else {
        let mut out = vec![0x40 | (((len >> 8) & 0x3F) as u8), (len & 0xFF) as u8];
        if len >= 16_383 {
            out.clear();
        }
        out
    }
}

fn ebml_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint_size(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn build_webm_av1_fixture() -> Vec<u8> {
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x86], &[1])); // EBMLVersion
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF7], &[1])); // EBMLReadVersion
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF2], &[4])); // EBMLMaxIdLength
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF3], &[8])); // EBMLMaxSizeLength
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x82], b"webm")); // DocType
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x87], &[4])); // DocTypeVersion
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x85], &[2])); // DocTypeReadVersion

    let mut info_body = Vec::new();
    info_body.extend_from_slice(&ebml_elem(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()));
    info_body.extend_from_slice(&ebml_elem(&[0x4D, 0x80], b"webaudio-e2e"));
    info_body.extend_from_slice(&ebml_elem(&[0x57, 0x41], b"webaudio-e2e"));

    let mut video_body = Vec::new();
    video_body.extend_from_slice(&ebml_elem(&[0xB0], &[16])); // PixelWidth
    video_body.extend_from_slice(&ebml_elem(&[0xBA], &[16])); // PixelHeight

    let mut track_entry = Vec::new();
    track_entry.extend_from_slice(&ebml_elem(&[0xD7], &[1])); // TrackNumber
    track_entry.extend_from_slice(&ebml_elem(&[0x73, 0xC5], &[1])); // TrackUID
    track_entry.extend_from_slice(&ebml_elem(&[0x83], &[1])); // TrackType=Video
    track_entry.extend_from_slice(&ebml_elem(&[0x86], b"V_AV1")); // CodecID
    track_entry.extend_from_slice(&ebml_elem(&[0xE0], &video_body));

    let tracks_body = ebml_elem(&[0xAE], &track_entry);

    let block = [0x81, 0x00, 0x00, 0x80, 0x12, 0x00]; // track 1, ts 0, keyframe, TD OBU
    let mut cluster_body = Vec::new();
    cluster_body.extend_from_slice(&ebml_elem(&[0xE7], &[0])); // Timestamp
    cluster_body.extend_from_slice(&ebml_elem(&[0xA3], &block)); // SimpleBlock

    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body));
    seg_body.extend_from_slice(&ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body));
    seg_body.extend_from_slice(&ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body));

    let mut out = Vec::new();
    out.extend_from_slice(&ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body));
    out.extend_from_slice(&ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body));
    out
}

#[test]
fn binaural_hrtf_and_hoa_panning_produce_directional_asymmetry() {
    let sr = 48_000.0;
    let render_side = |x: f32, use_hoa: bool| -> (f32, f32, usize, usize) {
        let mut ctx = OfflineAudioContext::new(2, 256, sr).unwrap();
        let mut impulse = vec![0.0f32; 256];
        impulse[0] = 1.0;
        let buf = AudioBuffer::from_planes(sr, vec![impulse]).unwrap();
        let src = ctx
            .add_node(AudioNodeKind::BufferSource(AudioBufferSourceNode::new(
                Some(buf),
            )))
            .unwrap();
        let mut panner = PannerNode::new(PanningModel::Hrtf);
        panner.set_position(x, 0.0, -1.0);
        panner.use_hoa_scene_bus = use_hoa;
        let pan_id = ctx.add_node(AudioNodeKind::Panner(panner)).unwrap();
        ctx.connect(src, pan_id).unwrap();
        ctx.connect(pan_id, ctx.destination()).unwrap();
        let rendered = ctx.start_rendering().unwrap();

        let energy_l: f32 = rendered.channels[0].iter().map(|s| s * s).sum();
        let energy_r: f32 = rendered.channels[1].iter().map(|s| s * s).sum();
        let onset_l = rendered.channels[0]
            .iter()
            .position(|&s| s.abs() > 1e-4)
            .unwrap_or(usize::MAX);
        let onset_r = rendered.channels[1]
            .iter()
            .position(|&s| s.abs() > 1e-4)
            .unwrap_or(usize::MAX);
        (energy_l, energy_r, onset_l, onset_r)
    };

    // HRTF right (+3m): right ear louder and arrives earlier than left ear
    let (el_r, er_r, ol_r, or_r) = render_side(3.0, false);
    assert!(
        er_r > el_r,
        "right source should favor right ear: L={el_r}, R={er_r}"
    );
    assert!(
        or_r <= ol_r,
        "right ear onset ({or_r}) <= left ear onset ({ol_r})"
    );

    // HRTF left (-3m): left ear louder and arrives earlier than right ear
    let (el_l, er_l, ol_l, or_l) = render_side(-3.0, false);
    assert!(
        el_l > er_l,
        "left source should favor left ear: L={el_l}, R={er_l}"
    );
    assert!(
        ol_l <= or_l,
        "left ear onset ({ol_l}) <= right ear onset ({or_l})"
    );

    // HOA QacHoaSceneBus mode also preserves directional asymmetry
    let (hoa_el, hoa_er, _, _) = render_side(-3.0, true);
    assert!(
        hoa_el > hoa_er,
        "HOA left source should favor left ear: L={hoa_el}, R={hoa_er}"
    );
}

#[test]
fn e2e_ogg_opus_and_webm_av1_demux_decode_webaudio_pipeline() {
    // 1. Demux Ogg/Opus
    let ogg_bytes = build_ogg_opus_fixture();
    let ogg_media = demux_bytes(&ogg_bytes, &DemuxLimits::default()).unwrap();
    assert_eq!(ogg_media.format, ContainerFormat::Ogg);
    assert_eq!(ogg_media.tracks[0].codec, CodecId::Opus);
    let audio_track = &ogg_media.tracks[0];
    let audio_info = audio_track.audio.as_ref().unwrap();

    // 2. Decode Opus packet inside isolated Media Utility supervisor
    let mut supervisor = IsolatedUtilitySupervisor::new(
        SandboxAdmissionConfig::default(),
        [0x7B; 16],
        Box::new(|| Box::new(UnavailableOsCodec)),
    )
    .unwrap();

    let mut decoded_planes = vec![Vec::new(); usize::from(audio_info.channels)];
    for pkt in &ogg_media.packets {
        let out = supervisor
            .decode_isolated(MediaDecodeRequest::AudioPacket {
                codec: audio_track.codec,
                sample_rate: audio_info.sample_rate,
                channels: audio_info.channels,
                pts_us: pkt.pts_us,
                extra_data: audio_track.extra_data.clone(),
                packet: pkt.data.clone(),
            })
            .unwrap();
        match out {
            MediaDecodeOutput::AudioFrame(frame) => {
                assert_eq!(frame.sample_rate, 48_000);
                for (c, plane) in frame.planes.iter().enumerate() {
                    decoded_planes[c].extend_from_slice(plane);
                }
            }
            _ => panic!("expected decoded audio frame"),
        }
    }
    assert_eq!(decoded_planes[0].len(), 960);

    // 3. Render decoded AudioBuffer through WebAudio PannerNode -> AudioContext + AudioRingBuffer
    let audio_buf = AudioBuffer::from_planes(48_000.0, decoded_planes).unwrap();
    let mut ctx = AudioContext::new(48_000.0, 2).unwrap();
    let src = ctx
        .add_node(AudioNodeKind::BufferSource(AudioBufferSourceNode::new(
            Some(audio_buf),
        )))
        .unwrap();
    let mut panner = PannerNode::new(PanningModel::Hrtf);
    panner.set_position(2.0, 0.0, -1.0);
    let pan = ctx.add_node(AudioNodeKind::Panner(panner)).unwrap();
    ctx.connect(src, pan).unwrap();
    ctx.connect(pan, ctx.destination()).unwrap();

    let ring = AudioRingBuffer::new(1024, 2).unwrap();
    let quantum = ctx.render_next_quantum().unwrap();
    assert_eq!(quantum.len(), 2);
    assert_eq!(quantum[0].len(), 128);
    let pushed = ring.push_planar(&quantum);
    assert_eq!(pushed, 128);
    assert_eq!(ring.len(), 256);

    let mut popped = vec![0.0f32; 256];
    assert_eq!(ring.pop_into(&mut popped), 256);
    assert!(ring.is_empty());

    // 4. Demux WebM/AV1 & route through isolated MediaUtility rav1d boundary
    let webm_bytes = build_webm_av1_fixture();
    let webm_media = demux_bytes(&webm_bytes, &DemuxLimits::default()).unwrap();
    assert_eq!(webm_media.format, ContainerFormat::WebM);
    assert_eq!(webm_media.tracks[0].codec, CodecId::Av1);
    let vtrack = &webm_media.tracks[0];
    let vinfo = vtrack.video.as_ref().unwrap();
    let vout = supervisor
        .decode_isolated(MediaDecodeRequest::VideoPacket {
            capture_id: 1,
            codec: vtrack.codec,
            width: vinfo.width,
            height: vinfo.height,
            pts_us: webm_media.packets[0].pts_us,
            extra_data: vtrack.extra_data.clone(),
            packet: webm_media.packets[0].data.clone(),
        })
        .unwrap();
    assert!(matches!(vout, MediaDecodeOutput::VideoFrames(_)));
}
