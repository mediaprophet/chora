//! `AudioContext` and deterministic `OfflineAudioContext` (`ATP-7B-6`).

use crate::graph::{AudioGraph, AudioNodeId};
use crate::nodes::{AudioBuffer, AudioNodeKind};
use crate::{RENDER_QUANTUM_FRAMES, WebAudioError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioContextState {
    Suspended,
    Running,
    Closed,
}

/// Real-time-capable WebAudio context wrapper driven in 128-sample quanta.
pub struct AudioContext {
    pub sample_rate: f32,
    pub channel_count: usize,
    pub state: AudioContextState,
    pub current_sample_frame: usize,
    pub graph: AudioGraph,
}

impl AudioContext {
    pub fn new(sample_rate: f32, channel_count: usize) -> Result<Self, WebAudioError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 || channel_count == 0 {
            return Err(WebAudioError::InvalidParameter("AudioContext"));
        }
        Ok(Self {
            sample_rate,
            channel_count,
            state: AudioContextState::Running,
            current_sample_frame: 0,
            graph: AudioGraph::new(),
        })
    }

    pub fn current_time(&self) -> f64 {
        (self.current_sample_frame as f64) / f64::from(self.sample_rate)
    }

    pub fn destination(&self) -> AudioNodeId {
        self.graph.destination()
    }

    pub fn add_node(&mut self, kind: AudioNodeKind) -> Result<AudioNodeId, WebAudioError> {
        self.graph.add_node(kind)
    }

    pub fn connect(&mut self, src: AudioNodeId, dst: AudioNodeId) -> Result<(), WebAudioError> {
        self.graph.connect(src, dst)
    }

    pub fn resume(&mut self) {
        if self.state != AudioContextState::Closed {
            self.state = AudioContextState::Running;
        }
    }

    pub fn suspend(&mut self) {
        if self.state != AudioContextState::Closed {
            self.state = AudioContextState::Suspended;
        }
    }

    pub fn close(&mut self) {
        self.state = AudioContextState::Closed;
    }

    /// Renders one 128-sample quantum if `Running`.
    pub fn render_next_quantum(&mut self) -> Result<Vec<Vec<f32>>, WebAudioError> {
        if self.state != AudioContextState::Running {
            return Ok(vec![vec![0.0; RENDER_QUANTUM_FRAMES]; self.channel_count]);
        }
        let t = self.current_time();
        let out = self
            .graph
            .render_quantum(t, self.sample_rate, self.channel_count)?;
        self.current_sample_frame += RENDER_QUANTUM_FRAMES;
        Ok(out)
    }
}

/// Deterministic `OfflineAudioContext` rendering exact frame counts in CI with zero audio hardware.
pub struct OfflineAudioContext {
    pub number_of_channels: usize,
    pub length: usize,
    pub sample_rate: f32,
    pub graph: AudioGraph,
}

impl OfflineAudioContext {
    pub fn new(
        number_of_channels: usize,
        length: usize,
        sample_rate: f32,
    ) -> Result<Self, WebAudioError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 || number_of_channels == 0 {
            return Err(WebAudioError::InvalidParameter("OfflineAudioContext"));
        }
        Ok(Self {
            number_of_channels,
            length,
            sample_rate,
            graph: AudioGraph::new(),
        })
    }

    pub fn destination(&self) -> AudioNodeId {
        self.graph.destination()
    }

    pub fn add_node(&mut self, kind: AudioNodeKind) -> Result<AudioNodeId, WebAudioError> {
        self.graph.add_node(kind)
    }

    pub fn connect(&mut self, src: AudioNodeId, dst: AudioNodeId) -> Result<(), WebAudioError> {
        self.graph.connect(src, dst)
    }

    /// Renders the full `[0..length)` frame buffer deterministically in 128-sample quanta.
    pub fn start_rendering(&mut self) -> Result<AudioBuffer, WebAudioError> {
        let mut rendered = vec![Vec::with_capacity(self.length); self.number_of_channels];
        let mut frame = 0usize;
        while frame < self.length {
            let t = (frame as f64) / f64::from(self.sample_rate);
            let quantum =
                self.graph
                    .render_quantum(t, self.sample_rate, self.number_of_channels)?;
            let take = (self.length - frame).min(RENDER_QUANTUM_FRAMES);
            for (c, ch_buf) in rendered.iter_mut().enumerate() {
                ch_buf.extend_from_slice(&quantum[c][..take]);
            }
            frame += take;
        }
        AudioBuffer::from_planes(self.sample_rate, rendered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::{
        AnalyserNode, AudioBufferSourceNode, BiquadFilterNode, BiquadFilterType, DelayNode,
        DynamicsCompressorNode, GainNode, OscillatorNode, OscillatorType,
    };

    #[test]
    fn offline_context_gain_ramp_delay_biquad_comp_and_analyser_match_tolerance() {
        let sr = 48_000.0;
        let len = 512;

        // 1. Constant buffer * GainNode linearRamp (0.0 -> 1.0 over 512 samples)
        let mut ctx = OfflineAudioContext::new(1, len, sr).unwrap();
        let buf = AudioBuffer::from_planes(sr, vec![vec![1.0; len]]).unwrap();
        let src = ctx
            .add_node(AudioNodeKind::BufferSource(AudioBufferSourceNode::new(
                Some(buf),
            )))
            .unwrap();
        let mut gain = GainNode::new(0.0);
        gain.gain.set_value_at_time(0.0, 0.0).unwrap();
        gain.gain
            .linear_ramp_to_value_at_time(1.0, f64::from(len as u32) / f64::from(sr))
            .unwrap();
        let gain_id = ctx.add_node(AudioNodeKind::Gain(gain)).unwrap();
        ctx.connect(src, gain_id).unwrap();
        ctx.connect(gain_id, ctx.destination()).unwrap();

        let out = ctx.start_rendering().unwrap();
        for i in 0..len {
            let expected = (i as f32) / (len as f32);
            assert!(
                (out.channels[0][i] - expected).abs() < 1e-5,
                "gain ramp mismatch at {i}: got {}, expected {expected}",
                out.channels[0][i]
            );
        }

        // 2. DelayNode exact integer sample delay (10 samples)
        let mut dctx = OfflineAudioContext::new(1, 256, sr).unwrap();
        let mut impulse = vec![0.0f32; 256];
        impulse[0] = 1.0;
        let dbuf = AudioBuffer::from_planes(sr, vec![impulse]).unwrap();
        let dsrc = dctx
            .add_node(AudioNodeKind::BufferSource(AudioBufferSourceNode::new(
                Some(dbuf),
            )))
            .unwrap();
        let dnode = dctx
            .add_node(AudioNodeKind::Delay(
                DelayNode::new(10.0 / sr, 1.0).unwrap(),
            ))
            .unwrap();
        dctx.connect(dsrc, dnode).unwrap();
        dctx.connect(dnode, dctx.destination()).unwrap();
        let dout = dctx.start_rendering().unwrap();
        for i in 0..256 {
            let expected = if i == 10 { 1.0 } else { 0.0 };
            assert!((dout.channels[0][i] - expected).abs() < 1e-5);
        }

        // 3. BiquadFilterNode lowpass attenuates 12kHz Nyquist-ish tone vs 200Hz bass
        let run_sine_through_lp = |freq_hz: f32| -> f32 {
            let mut bctx = OfflineAudioContext::new(1, 1024, sr).unwrap();
            let osc = bctx
                .add_node(AudioNodeKind::Oscillator(OscillatorNode::new(
                    OscillatorType::Sine,
                    freq_hz,
                )))
                .unwrap();
            let lp = bctx
                .add_node(AudioNodeKind::BiquadFilter(BiquadFilterNode::new(
                    BiquadFilterType::Lowpass,
                    1_000.0,
                    0.707,
                    0.0,
                )))
                .unwrap();
            bctx.connect(osc, lp).unwrap();
            bctx.connect(lp, bctx.destination()).unwrap();
            let buf = bctx.start_rendering().unwrap();
            let tail = &buf.channels[0][512..];
            (tail.iter().map(|s| s * s).sum::<f32>() / tail.len() as f32).sqrt()
        };
        assert!(run_sine_through_lp(200.0) > 0.6);
        assert!(run_sine_through_lp(12_000.0) < 0.05);

        // 4. DynamicsCompressorNode reduces hot signal + AnalyserNode captures FFT spectrum
        let mut cctx = OfflineAudioContext::new(1, 512, sr).unwrap();
        let osc = cctx
            .add_node(AudioNodeKind::Oscillator(OscillatorNode::new(
                OscillatorType::Sine,
                1_000.0,
            )))
            .unwrap();
        let comp = cctx
            .add_node(AudioNodeKind::DynamicsCompressor(
                DynamicsCompressorNode::new(-20.0, 12.0),
            ))
            .unwrap();
        let an = cctx
            .add_node(AudioNodeKind::Analyser(AnalyserNode::new(256).unwrap()))
            .unwrap();
        cctx.connect(osc, comp).unwrap();
        cctx.connect(comp, an).unwrap();
        cctx.connect(an, cctx.destination()).unwrap();
        let cout = cctx.start_rendering().unwrap();
        let peak = cout.channels[0][256..]
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            peak < 0.8,
            "compressor should attenuate 0dBFS sine: peak={peak}"
        );

        if let AudioNodeKind::Analyser(analyser) = cctx.graph.node_mut(an).unwrap() {
            let mut db = vec![0.0f32; analyser.frequency_bin_count()];
            analyser.get_float_frequency_data(&mut db).unwrap();
            assert!(db.iter().all(|v| v.is_finite()));
        } else {
            panic!("expected AnalyserNode");
        }
    }
}
