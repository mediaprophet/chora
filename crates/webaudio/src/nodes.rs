//! W3C WebAudio nodes backed by `qualia-audio::production` and `etalon-signal`.

use etalon_signal::{
    BiquadCoeffs, BiquadDf2t, blackman_window, fft_radix2_interleaved_f32, rbj_bandpass,
    rbj_high_shelf, rbj_highpass, rbj_low_shelf, rbj_lowpass, rbj_notch, rbj_peaking_eq,
    resample_linear_mono_into,
};
use qualia_audio::production::{DelayLine, apply_comp_sample};

use crate::param::AudioParam;
use crate::spatial::PannerNode;
use crate::{RENDER_QUANTUM_FRAMES, WebAudioError};

/// Decoded multi-channel PCM audio buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: f32,
    pub channels: Vec<Vec<f32>>,
}

impl AudioBuffer {
    pub fn new(
        sample_rate: f32,
        channel_count: usize,
        length: usize,
    ) -> Result<Self, WebAudioError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 || channel_count == 0 {
            return Err(WebAudioError::InvalidParameter("AudioBuffer"));
        }
        Ok(Self {
            sample_rate,
            channels: vec![vec![0.0; length]; channel_count],
        })
    }

    pub fn from_planes(sample_rate: f32, planes: Vec<Vec<f32>>) -> Result<Self, WebAudioError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 || planes.is_empty() {
            return Err(WebAudioError::InvalidParameter("AudioBuffer::from_planes"));
        }
        Ok(Self {
            sample_rate,
            channels: planes,
        })
    }

    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    pub fn frame_len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Resamples each channel to `target_rate` using `etalon_signal::resample_linear_mono_into`.
    pub fn resampled(&self, target_rate: f32) -> Result<Self, WebAudioError> {
        if !target_rate.is_finite() || target_rate <= 0.0 {
            return Err(WebAudioError::InvalidParameter("target_rate"));
        }
        if (self.sample_rate - target_rate).abs() < 1e-3 {
            return Ok(self.clone());
        }
        let in_len = self.frame_len();
        if in_len == 0 {
            return Ok(Self {
                sample_rate: target_rate,
                channels: vec![Vec::new(); self.channels.len()],
            });
        }
        let out_len = ((in_len as f64) * f64::from(target_rate) / f64::from(self.sample_rate))
            .round()
            .max(1.0) as usize;
        let src_sr = self.sample_rate.round().max(1.0) as u32;
        let dst_sr = target_rate.round().max(1.0) as u32;
        let mut out_channels = Vec::with_capacity(self.channels.len());
        for ch in &self.channels {
            let mut dst = vec![0.0f32; out_len];
            let written = resample_linear_mono_into(ch, src_sr, dst_sr, &mut dst);
            dst.truncate(written.max(1).min(out_len));
            out_channels.push(dst);
        }
        Ok(Self {
            sample_rate: target_rate,
            channels: out_channels,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OscillatorType {
    Sine,
    Square,
    Sawtooth,
    Triangle,
}

/// W3C `OscillatorNode`.
#[derive(Clone, Debug)]
pub struct OscillatorNode {
    pub waveform: OscillatorType,
    pub frequency: AudioParam,
    pub detune: AudioParam,
    pub start_time: Option<f64>,
    pub stop_time: Option<f64>,
    phase: f64,
}

impl Default for OscillatorNode {
    fn default() -> Self {
        Self::new(OscillatorType::Sine, 440.0)
    }
}

impl OscillatorNode {
    pub fn new(waveform: OscillatorType, freq_hz: f32) -> Self {
        Self {
            waveform,
            frequency: AudioParam::new(freq_hz, -24_000.0, 24_000.0),
            detune: AudioParam::new(0.0, -4800.0, 4800.0),
            start_time: Some(0.0),
            stop_time: None,
            phase: 0.0,
        }
    }

    pub fn start(&mut self, when: f64) {
        self.start_time = Some(when.max(0.0));
    }

    pub fn stop(&mut self, when: f64) {
        self.stop_time = Some(when.max(0.0));
    }

    pub fn process_quantum(
        &mut self,
        start_time_s: f64,
        sample_rate: f32,
        out_mono: &mut [f32; RENDER_QUANTUM_FRAMES],
    ) {
        let mut freq_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        let mut detune_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        self.frequency
            .fill_quantum(start_time_s, sample_rate, &mut freq_buf);
        self.detune
            .fill_quantum(start_time_s, sample_rate, &mut detune_buf);
        let sr = f64::from(sample_rate.max(1.0));
        let start = self.start_time.unwrap_or(0.0);

        for i in 0..RENDER_QUANTUM_FRAMES {
            let t = start_time_s + (i as f64) / sr;
            if t < start || self.stop_time.is_some_and(|st| t >= st) {
                out_mono[i] = 0.0;
                continue;
            }
            let f = f64::from(freq_buf[i]) * 2.0f64.powf(f64::from(detune_buf[i]) / 1200.0);
            let p = self.phase;
            let sample = match self.waveform {
                OscillatorType::Sine => (std::f64::consts::TAU * p).sin() as f32,
                OscillatorType::Square => {
                    if p < 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                OscillatorType::Sawtooth => (2.0 * p - 1.0) as f32,
                OscillatorType::Triangle => {
                    if p < 0.25 {
                        (4.0 * p) as f32
                    } else if p < 0.75 {
                        (2.0 - 4.0 * p) as f32
                    } else {
                        (4.0 * p - 4.0) as f32
                    }
                }
            };
            out_mono[i] = sample;
            self.phase = (self.phase + f / sr).rem_euclid(1.0);
        }
    }
}

/// W3C `AudioBufferSourceNode`.
#[derive(Clone, Debug)]
pub struct AudioBufferSourceNode {
    pub buffer: Option<AudioBuffer>,
    pub playback_rate: AudioParam,
    pub loop_enabled: bool,
    pub start_time: Option<f64>,
    pub stop_time: Option<f64>,
    cursor: f64,
}

impl Default for AudioBufferSourceNode {
    fn default() -> Self {
        Self::new(None)
    }
}

impl AudioBufferSourceNode {
    pub fn new(buffer: Option<AudioBuffer>) -> Self {
        Self {
            buffer,
            playback_rate: AudioParam::new(1.0, 0.0, 16.0),
            loop_enabled: false,
            start_time: Some(0.0),
            stop_time: None,
            cursor: 0.0,
        }
    }

    pub fn start(&mut self, when: f64) {
        self.start_time = Some(when.max(0.0));
        self.cursor = 0.0;
    }

    pub fn stop(&mut self, when: f64) {
        self.stop_time = Some(when.max(0.0));
    }

    pub fn process_quantum(
        &mut self,
        start_time_s: f64,
        context_rate: f32,
        out_channels: &mut Vec<Vec<f32>>,
    ) {
        let Some(ref buf) = self.buffer else {
            out_channels.resize_with(1, || vec![0.0; RENDER_QUANTUM_FRAMES]);
            for ch in out_channels.iter_mut() {
                ch.resize(RENDER_QUANTUM_FRAMES, 0.0);
                ch.fill(0.0);
            }
            return;
        };
        let n_ch = buf.channel_count();
        let n_frames = buf.frame_len();
        out_channels.resize_with(n_ch, || vec![0.0; RENDER_QUANTUM_FRAMES]);
        for ch in out_channels.iter_mut() {
            ch.resize(RENDER_QUANTUM_FRAMES, 0.0);
            ch.fill(0.0);
        }
        if n_frames == 0 {
            return;
        }

        let mut rate_buf = [1.0f32; RENDER_QUANTUM_FRAMES];
        self.playback_rate
            .fill_quantum(start_time_s, context_rate, &mut rate_buf);
        let sr = f64::from(context_rate.max(1.0));
        let ratio = f64::from(buf.sample_rate) / sr;
        let start = self.start_time.unwrap_or(0.0);

        for i in 0..RENDER_QUANTUM_FRAMES {
            let t = start_time_s + (i as f64) / sr;
            if t < start || self.stop_time.is_some_and(|st| t >= st) {
                continue;
            }
            if !self.loop_enabled && self.cursor >= n_frames as f64 {
                break;
            }
            let pos = if self.loop_enabled {
                self.cursor.rem_euclid(n_frames as f64)
            } else {
                self.cursor
            };
            let idx0 = pos.floor() as usize;
            let frac = (pos - (idx0 as f64)) as f32;
            let idx1 = if idx0 + 1 < n_frames {
                idx0 + 1
            } else if self.loop_enabled {
                0
            } else {
                idx0
            };
            for (c, ch_buf) in buf.channels.iter().enumerate() {
                let s0 = ch_buf[idx0];
                let s1 = ch_buf[idx1];
                out_channels[c][i] = s0 + (s1 - s0) * frac;
            }
            self.cursor += f64::from(rate_buf[i]) * ratio;
        }
    }
}

/// W3C `GainNode`.
#[derive(Clone, Debug)]
pub struct GainNode {
    pub gain: AudioParam,
}

impl GainNode {
    pub fn new(initial_gain: f32) -> Self {
        Self {
            gain: AudioParam::new(initial_gain, -1e6, 1e6),
        }
    }

    pub fn process_quantum(&self, start_time_s: f64, sample_rate: f32, channels: &mut [Vec<f32>]) {
        let mut g_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        self.gain
            .fill_quantum(start_time_s, sample_rate, &mut g_buf);
        for ch in channels.iter_mut() {
            for (s, &g) in ch.iter_mut().zip(g_buf.iter()) {
                *s *= g;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiquadFilterType {
    Lowpass,
    Highpass,
    Bandpass,
    Lowshelf,
    Highshelf,
    Peaking,
    Notch,
}

/// W3C `BiquadFilterNode` backed by `etalon_signal::BiquadDf2t` and RBJ cookbook designers.
#[derive(Clone, Debug)]
pub struct BiquadFilterNode {
    pub filter_type: BiquadFilterType,
    pub frequency: AudioParam,
    pub q: AudioParam,
    pub gain_db: AudioParam,
    filters: Vec<BiquadDf2t>,
}

impl BiquadFilterNode {
    pub fn new(filter_type: BiquadFilterType, frequency_hz: f32, q: f32, gain_db: f32) -> Self {
        Self {
            filter_type,
            frequency: AudioParam::new(frequency_hz, 1.0, 24_000.0),
            q: AudioParam::new(q, 0.0001, 1000.0),
            gain_db: AudioParam::new(gain_db, -40.0, 40.0),
            filters: Vec::new(),
        }
    }

    fn design_coeffs(
        filter_type: BiquadFilterType,
        sample_rate: f32,
        freq: f32,
        q: f32,
        gain_db: f32,
    ) -> BiquadCoeffs {
        let sr = f64::from(sample_rate.max(1.0));
        let f = f64::from(freq).clamp(1.0, sr * 0.495);
        let qv = f64::from(q).max(1e-4);
        let g = f64::from(gain_db);
        match filter_type {
            BiquadFilterType::Lowpass => rbj_lowpass(sr, f, qv),
            BiquadFilterType::Highpass => rbj_highpass(sr, f, qv),
            BiquadFilterType::Bandpass => rbj_bandpass(sr, f, qv),
            BiquadFilterType::Notch => rbj_notch(sr, f, qv),
            BiquadFilterType::Peaking => rbj_peaking_eq(sr, f, qv, g),
            BiquadFilterType::Lowshelf => rbj_low_shelf(sr, f, qv, g),
            BiquadFilterType::Highshelf => rbj_high_shelf(sr, f, qv, g),
        }
        .unwrap_or(BiquadCoeffs::IDENTITY)
    }

    pub fn process_quantum(
        &mut self,
        start_time_s: f64,
        sample_rate: f32,
        channels: &mut [Vec<f32>],
    ) {
        if self.filters.len() < channels.len() {
            self.filters
                .resize_with(channels.len(), BiquadDf2t::default);
        }
        let mut f_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        let mut q_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        let mut g_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        self.frequency
            .fill_quantum(start_time_s, sample_rate, &mut f_buf);
        self.q.fill_quantum(start_time_s, sample_rate, &mut q_buf);
        self.gain_db
            .fill_quantum(start_time_s, sample_rate, &mut g_buf);

        let ftype = self.filter_type;
        for (i, ch) in channels.iter_mut().enumerate() {
            let flt = &mut self.filters[i];
            for s_idx in 0..ch.len().min(RENDER_QUANTUM_FRAMES) {
                let coeffs = Self::design_coeffs(
                    ftype,
                    sample_rate,
                    f_buf[s_idx],
                    q_buf[s_idx],
                    g_buf[s_idx],
                );
                let _ = flt.set_coeffs(coeffs);
                ch[s_idx] = flt.tick_f32(ch[s_idx]);
            }
        }
    }
}

/// W3C `DelayNode` (clean fractional/integer delay line + optional `qualia_audio::production::DelayLine` feedback mode).
#[derive(Clone, Debug)]
pub struct DelayNode {
    pub delay_time: AudioParam,
    pub max_delay_time: f32,
    pub feedback_mode: bool,
    buffers: Vec<Vec<f32>>,
    write_pos: Vec<usize>,
    qualia_lines: Vec<DelayLine>,
}

impl DelayNode {
    pub fn new(delay_seconds: f32, max_delay_seconds: f32) -> Result<Self, WebAudioError> {
        if !max_delay_seconds.is_finite() || max_delay_seconds <= 0.0 || max_delay_seconds > 180.0 {
            return Err(WebAudioError::InvalidParameter("max_delay_time"));
        }
        Ok(Self {
            delay_time: AudioParam::new(
                delay_seconds.clamp(0.0, max_delay_seconds),
                0.0,
                max_delay_seconds,
            ),
            max_delay_time: max_delay_seconds,
            feedback_mode: false,
            buffers: Vec::new(),
            write_pos: Vec::new(),
            qualia_lines: Vec::new(),
        })
    }

    pub fn process_quantum(
        &mut self,
        start_time_s: f64,
        sample_rate: f32,
        channels: &mut [Vec<f32>],
    ) {
        let cap = ((self.max_delay_time * sample_rate).ceil() as usize + 2).max(4);
        if self.buffers.len() < channels.len() {
            self.buffers.resize_with(channels.len(), || vec![0.0; cap]);
            self.write_pos.resize(channels.len(), 0);
            self.qualia_lines
                .resize_with(channels.len(), || DelayLine::new(cap));
        }

        let mut d_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        self.delay_time
            .fill_quantum(start_time_s, sample_rate, &mut d_buf);

        for (c, ch) in channels.iter_mut().enumerate() {
            let ring = &mut self.buffers[c];
            if ring.len() != cap {
                ring.resize(cap, 0.0);
                self.write_pos[c] = 0;
            }
            for s_idx in 0..ch.len().min(RENDER_QUANTUM_FRAMES) {
                let d_samples = (d_buf[s_idx] * sample_rate).clamp(0.0, (cap - 2) as f32);
                if self.feedback_mode {
                    ch[s_idx] =
                        self.qualia_lines[c].process(ch[s_idx], d_samples.round() as usize, 1.0);
                    continue;
                }
                let wp = self.write_pos[c];
                ring[wp] = ch[s_idx];
                let d_int = d_samples.floor() as usize;
                let frac = d_samples - (d_int as f32);
                let r0 = (wp + cap - d_int) % cap;
                let r1 = (wp + cap - (d_int + 1)) % cap;
                ch[s_idx] = ring[r0] * (1.0 - frac) + ring[r1] * frac;
                self.write_pos[c] = (wp + 1) % cap;
            }
        }
    }
}

/// W3C `DynamicsCompressorNode` backed by `qualia_audio::production::apply_comp_sample`.
#[derive(Clone, Debug)]
pub struct DynamicsCompressorNode {
    pub threshold_db: AudioParam,
    pub ratio: AudioParam,
    env: Vec<f32>,
}

impl Default for DynamicsCompressorNode {
    fn default() -> Self {
        Self::new(-24.0, 12.0)
    }
}

impl DynamicsCompressorNode {
    pub fn new(threshold_db: f32, ratio: f32) -> Self {
        Self {
            threshold_db: AudioParam::new(threshold_db, -100.0, 0.0),
            ratio: AudioParam::new(ratio, 1.0, 20.0),
            env: Vec::new(),
        }
    }

    pub fn process_quantum(
        &mut self,
        start_time_s: f64,
        sample_rate: f32,
        channels: &mut [Vec<f32>],
    ) {
        if self.env.len() < channels.len() {
            self.env.resize(channels.len(), 0.0);
        }
        let mut t_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        let mut r_buf = [0.0f32; RENDER_QUANTUM_FRAMES];
        self.threshold_db
            .fill_quantum(start_time_s, sample_rate, &mut t_buf);
        self.ratio
            .fill_quantum(start_time_s, sample_rate, &mut r_buf);

        for (c, ch) in channels.iter_mut().enumerate() {
            for s_idx in 0..ch.len().min(RENDER_QUANTUM_FRAMES) {
                let thresh_lin = 10f32.powf(t_buf[s_idx] / 20.0);
                ch[s_idx] =
                    apply_comp_sample(ch[s_idx], thresh_lin, r_buf[s_idx], &mut self.env[c]);
            }
        }
    }
}

/// W3C `ChannelSplitterNode`.
#[derive(Clone, Debug)]
pub struct ChannelSplitterNode {
    pub outputs: usize,
}

/// W3C `ChannelMergerNode`.
#[derive(Clone, Debug)]
pub struct ChannelMergerNode {
    pub inputs: usize,
}

/// W3C `AnalyserNode` backed by `etalon_signal::{blackman_window, fft_radix2_interleaved_f32}`.
#[derive(Clone, Debug)]
pub struct AnalyserNode {
    fft_size: usize,
    history: Vec<f32>,
    write_idx: usize,
    pub min_decibels: f32,
    pub max_decibels: f32,
    pub smoothing_time_constant: f32,
    prev_magnitudes: Vec<f32>,
}

impl Default for AnalyserNode {
    fn default() -> Self {
        Self::new(256).expect("256 is valid power-of-two FFT size")
    }
}

impl AnalyserNode {
    pub fn new(fft_size: usize) -> Result<Self, WebAudioError> {
        if !fft_size.is_power_of_two() || !(32..=32_768).contains(&fft_size) {
            return Err(WebAudioError::InvalidParameter("fft_size"));
        }
        Ok(Self {
            fft_size,
            history: vec![0.0; fft_size],
            write_idx: 0,
            min_decibels: -100.0,
            max_decibels: -30.0,
            smoothing_time_constant: 0.8,
            prev_magnitudes: vec![0.0; fft_size / 2],
        })
    }

    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    pub fn frequency_bin_count(&self) -> usize {
        self.fft_size / 2
    }

    pub fn push_mono(&mut self, samples: &[f32]) {
        for &s in samples {
            self.history[self.write_idx] = s;
            self.write_idx = (self.write_idx + 1) % self.fft_size;
        }
    }

    pub fn get_float_time_domain_data(&self, out: &mut [f32]) {
        let n = out.len().min(self.fft_size);
        for (i, slot) in out.iter_mut().take(n).enumerate() {
            *slot = self.history[(self.write_idx + i) % self.fft_size];
        }
    }

    pub fn get_float_frequency_data(&mut self, out_db: &mut [f32]) -> Result<(), WebAudioError> {
        let n = self.fft_size;
        let mut time_buf = vec![0.0f32; n];
        self.get_float_time_domain_data(&mut time_buf);
        let mut win = vec![0.0f32; n];
        blackman_window(&mut win).map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;

        let mut interleaved = vec![0.0f32; n * 2];
        for i in 0..n {
            interleaved[2 * i] = time_buf[i] * win[i];
        }
        fft_radix2_interleaved_f32(&mut interleaved, false)
            .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;

        let bins = n / 2;
        let alpha = self.smoothing_time_constant.clamp(0.0, 0.9999);
        for k in 0..bins {
            let re = interleaved[2 * k] / (n as f32);
            let im = interleaved[2 * k + 1] / (n as f32);
            let mag = (re * re + im * im).sqrt();
            let smoothed = alpha * self.prev_magnitudes[k] + (1.0 - alpha) * mag;
            self.prev_magnitudes[k] = smoothed;
            if k < out_db.len() {
                out_db[k] = 20.0 * smoothed.max(1e-12).log10();
            }
        }
        Ok(())
    }
}

/// Polymorphic node enum stored inside [`crate::AudioGraph`].
#[derive(Clone, Debug)]
pub enum AudioNodeKind {
    Destination,
    Oscillator(OscillatorNode),
    BufferSource(AudioBufferSourceNode),
    Gain(GainNode),
    BiquadFilter(BiquadFilterNode),
    Delay(DelayNode),
    DynamicsCompressor(DynamicsCompressorNode),
    ChannelSplitter(ChannelSplitterNode),
    ChannelMerger(ChannelMergerNode),
    Analyser(AnalyserNode),
    Panner(PannerNode),
}
