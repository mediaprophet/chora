//! Pure-Rust Opus decoder adapter wrapping `audio-opus-codec 0.5.0`.

use audio_opus_codec::{Decoder, OpusHead};

use crate::{DecodedAudioFrame, UtilityError};

/// Bounded pure-Rust Opus decoder producing planar `f32` at 48 kHz (or configured rate).
pub struct OpusUtilityDecoder {
    inner: Decoder,
    max_samples_per_packet: usize,
}

impl OpusUtilityDecoder {
    /// Creates an Opus decoder from an `OpusHead` header (`Ogg` / `Matroska` `CodecPrivate`).
    pub fn from_opus_head(opus_head: &[u8]) -> Result<Self, UtilityError> {
        let mut inner = Decoder::new(opus_head).map_err(|e| UtilityError::Opus(e.to_string()))?;
        inner.set_trim_pre_skip(true);
        Ok(Self {
            inner,
            max_samples_per_packet: 5760,
        })
    }

    /// Creates an Opus decoder from an ISOBMFF `dOps` box payload.
    pub fn from_dops(dops: &[u8]) -> Result<Self, UtilityError> {
        let head = OpusHead::from_dops(dops).map_err(|e| UtilityError::Opus(e.to_string()))?;
        let mut inner =
            Decoder::from_head(head, 48_000).map_err(|e| UtilityError::Opus(e.to_string()))?;
        inner.set_trim_pre_skip(true);
        Ok(Self {
            inner,
            max_samples_per_packet: 5760,
        })
    }

    /// Creates a family-0 simple Opus decoder (1 or 2 channels).
    pub fn simple(sample_rate: u32, channels: usize) -> Result<Self, UtilityError> {
        let inner = Decoder::simple(sample_rate, channels)
            .map_err(|e| UtilityError::Opus(e.to_string()))?;
        Ok(Self {
            inner,
            max_samples_per_packet: (sample_rate as usize * 120) / 1000,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    pub fn channels(&self) -> usize {
        self.inner.channels()
    }

    pub fn pre_skip(&self) -> usize {
        self.inner.pre_skip()
    }

    /// Decodes one Opus packet (or conceals a lost packet when `packet == None`).
    pub fn decode_packet(
        &mut self,
        packet: Option<&[u8]>,
        pts_us: i64,
    ) -> Result<DecodedAudioFrame, UtilityError> {
        if let Some(pkt) = packet
            && pkt.len() > 64 * 1024
        {
            return Err(UtilityError::Opus(
                "Opus packet exceeds 64 KiB safety bound".to_string(),
            ));
        }
        let planes = self
            .inner
            .decode(packet)
            .map_err(|e| UtilityError::Opus(e.to_string()))?;
        if let Some(first) = planes.first()
            && first.len() > self.max_samples_per_packet
        {
            return Err(UtilityError::Opus(
                "decoded Opus packet exceeds 120ms bound".to_string(),
            ));
        }
        Ok(DecodedAudioFrame {
            sample_rate: self.inner.sample_rate(),
            channels: self.inner.channels(),
            pts_us,
            planes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_opus_head_and_silence_packet_and_rejects_oversized_packet() {
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, 2]); // version 1, stereo
        head.extend_from_slice(&0u16.to_le_bytes()); // pre_skip = 0
        head.extend_from_slice(&48_000u32.to_le_bytes());
        head.extend_from_slice(&[0, 0, 0]); // gain=0, family=0

        let mut dec = OpusUtilityDecoder::from_opus_head(&head).unwrap();
        assert_eq!(dec.sample_rate(), 48_000);
        assert_eq!(dec.channels(), 2);

        // RFC 6716 20ms CELT stereo frame (config 31, stereo bit, 1 frame)
        let frame = dec.decode_packet(Some(&[0xFC, 0xFF, 0xFE]), 0).unwrap();
        assert_eq!(frame.channels, 2);
        assert_eq!(frame.planes.len(), 2);
        assert_eq!(frame.planes[0].len(), 960);
        assert_eq!(frame.planes[1].len(), 960);

        // Pre-skip trimming test
        let mut head_skip = b"OpusHead".to_vec();
        head_skip.extend_from_slice(&[1, 1]);
        head_skip.extend_from_slice(&120u16.to_le_bytes());
        head_skip.extend_from_slice(&48_000u32.to_le_bytes());
        head_skip.extend_from_slice(&[0, 0, 0]);
        let mut dec_skip = OpusUtilityDecoder::from_opus_head(&head_skip).unwrap();
        let trimmed = dec_skip
            .decode_packet(Some(&[0xF8, 0xFF, 0xFE]), 0)
            .unwrap();
        assert_eq!(trimmed.planes[0].len(), 960 - 120);

        // Oversized packet rejected fail-closed
        let huge = vec![0xF8u8; 65 * 1024];
        assert!(dec.decode_packet(Some(&huge), 0).is_err());

        // dOps box config works
        let dops = [0u8, 2, 0x01, 0x38, 0, 0, 0xBB, 0x80, 0, 0, 0];
        let dec_dops = OpusUtilityDecoder::from_dops(&dops).unwrap();
        assert_eq!(dec_dops.pre_skip(), 312);
    }
}
