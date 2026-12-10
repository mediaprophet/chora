//! Bounded audio ring-buffer sink + optional `cpal-output` (`audio-device-cpal` `cpal 0.15.3`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::WebAudioError;

/// Thread-safe bounded PCM sample ring buffer bridging `AudioContext` quanta to audio device callbacks.
#[derive(Clone, Debug)]
pub struct AudioRingBuffer {
    capacity_samples: usize,
    buf: Arc<Mutex<VecDeque<f32>>>,
}

impl AudioRingBuffer {
    pub fn new(capacity_frames: usize, channels: usize) -> Result<Self, WebAudioError> {
        if capacity_frames == 0 || channels == 0 {
            return Err(WebAudioError::InvalidParameter("AudioRingBuffer"));
        }
        let capacity_samples = capacity_frames
            .checked_mul(channels)
            .ok_or(WebAudioError::InvalidParameter("AudioRingBuffer overflow"))?;
        Ok(Self {
            capacity_samples,
            buf: Arc::new(Mutex::new(VecDeque::with_capacity(capacity_samples))),
        })
    }

    pub fn push_interleaved(&self, samples: &[f32]) -> usize {
        let Ok(mut guard) = self.buf.lock() else {
            return 0;
        };
        let avail = self.capacity_samples.saturating_sub(guard.len());
        let to_push = samples.len().min(avail);
        for &s in &samples[..to_push] {
            guard.push_back(s);
        }
        to_push
    }

    /// Pushes planar WebAudio channels (e.g. 2 x 128) interleaved into the ring buffer.
    pub fn push_planar(&self, planes: &[Vec<f32>]) -> usize {
        let n_ch = planes.len();
        if n_ch == 0 {
            return 0;
        }
        let n_frames = planes.iter().map(Vec::len).min().unwrap_or(0);
        let Ok(mut guard) = self.buf.lock() else {
            return 0;
        };
        let mut pushed_frames = 0usize;
        for f in 0..n_frames {
            if guard.len() + n_ch > self.capacity_samples {
                break;
            }
            for plane in planes {
                guard.push_back(plane[f]);
            }
            pushed_frames += 1;
        }
        pushed_frames
    }

    pub fn pop_into(&self, out: &mut [f32]) -> usize {
        let Ok(mut guard) = self.buf.lock() else {
            out.fill(0.0);
            return 0;
        };
        let to_pop = out.len().min(guard.len());
        for slot in &mut out[..to_pop] {
            *slot = guard.pop_front().unwrap_or(0.0);
        }
        out[to_pop..].fill(0.0);
        to_pop
    }

    pub fn len(&self) -> usize {
        self.buf.lock().map_or(0, |g| g.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(feature = "cpal-output")]
pub mod cpal_sink {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    use super::AudioRingBuffer;
    use crate::WebAudioError;

    /// Active native audio output stream backed by `audio-device-cpal` (`cpal 0.15.3`).
    pub struct CpalAudioSink {
        _stream: cpal::Stream,
        pub sample_rate: u32,
        pub channels: u16,
    }

    impl CpalAudioSink {
        pub fn open_default(ring: AudioRingBuffer) -> Result<Self, WebAudioError> {
            let host = cpal::default_host();
            let device = host
                .default_output_device()
                .ok_or_else(|| WebAudioError::Sink("no default CPAL output device".to_string()))?;
            let config = device
                .default_output_config()
                .map_err(|e| WebAudioError::Sink(format!("CPAL default_output_config: {e}")))?;
            let sample_rate = config.sample_rate().0;
            let channels = config.channels();
            let stream = device
                .build_output_stream(
                    &config.into(),
                    move |data: &mut [f32], _| {
                        let _ = ring.pop_into(data);
                    },
                    |_err| {},
                    None,
                )
                .map_err(|e| WebAudioError::Sink(format!("CPAL build_output_stream: {e}")))?;
            stream
                .play()
                .map_err(|e| WebAudioError::Sink(format!("CPAL play: {e}")))?;
            Ok(Self {
                _stream: stream,
                sample_rate,
                channels,
            })
        }
    }
}
