//! W3C WebAudio `PannerNode` backed by `qualia-audio::{spatial, qac_spatial}` and `etalon-signal`.

use etalon_signal::{
    DEFAULT_HEAD_RADIUS_M, DEFAULT_SPEED_OF_SOUND_M_S, head_relative_position, spherical_ild_db,
    synthesize_hrir_into, woodworth_itd_seconds,
};
use qualia_audio::qac_spatial::{
    HoaNormalization, HoaOrder, QacHoaSceneBus, convolve_stereo_hrir_with_additional_delays_into,
};
use qualia_audio::spatial::{
    DistanceModel, SpatialEmitter, SpatialListener, mix_spatial_voice_into,
};

use crate::{RENDER_QUANTUM_FRAMES, WebAudioError};

const HRIR_TAPS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PanningModel {
    EqualPower,
    #[default]
    Hrtf,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PannerDistanceModel {
    Linear {
        ref_distance: f32,
        max_distance: f32,
        rolloff_factor: f32,
    },
    Inverse {
        ref_distance: f32,
        max_distance: f32,
        rolloff_factor: f32,
    },
    Exponential {
        ref_distance: f32,
        max_distance: f32,
        rolloff_factor: f32,
    },
}

impl Default for PannerDistanceModel {
    fn default() -> Self {
        Self::Inverse {
            ref_distance: 1.0,
            max_distance: 10_000.0,
            rolloff_factor: 1.0,
        }
    }
}

impl From<PannerDistanceModel> for DistanceModel {
    fn from(value: PannerDistanceModel) -> Self {
        match value {
            PannerDistanceModel::Linear {
                ref_distance,
                max_distance,
                rolloff_factor,
            } => Self::Linear {
                ref_distance,
                max_distance,
                rolloff_factor,
            },
            PannerDistanceModel::Inverse {
                ref_distance,
                max_distance,
                rolloff_factor,
            } => Self::Inverse {
                ref_distance,
                max_distance,
                rolloff_factor,
            },
            PannerDistanceModel::Exponential {
                ref_distance,
                max_distance,
                rolloff_factor,
            } => Self::Exponential {
                ref_distance,
                max_distance,
                rolloff_factor,
            },
        }
    }
}

/// W3C `PannerNode` using `qualia-audio` (`SpatialEmitter`, `SpatialListener`,
/// `QacHoaSceneBus`, `convolve_stereo_hrir_with_additional_delays_into`) + `etalon-signal`.
#[derive(Clone, Debug)]
pub struct PannerNode {
    pub panning_model: PanningModel,
    pub position: [f32; 3],
    pub orientation: [f32; 3],
    pub velocity: [f32; 3],
    pub distance_model: PannerDistanceModel,
    pub cone_inner_angle_deg: f32,
    pub cone_outer_angle_deg: f32,
    pub cone_outer_gain: f32,
    pub use_hoa_scene_bus: bool,
    overlap_l: Vec<f32>,
    overlap_r: Vec<f32>,
}

impl Default for PannerNode {
    fn default() -> Self {
        Self {
            panning_model: PanningModel::Hrtf,
            position: [0.0, 0.0, -1.0],
            orientation: [0.0, 0.0, 1.0],
            velocity: [0.0, 0.0, 0.0],
            distance_model: PannerDistanceModel::default(),
            cone_inner_angle_deg: 360.0,
            cone_outer_angle_deg: 360.0,
            cone_outer_gain: 0.0,
            use_hoa_scene_bus: false,
            overlap_l: vec![0.0; HRIR_TAPS],
            overlap_r: vec![0.0; HRIR_TAPS],
        }
    }
}

impl PannerNode {
    pub fn new(panning_model: PanningModel) -> Self {
        Self {
            panning_model,
            ..Self::default()
        }
    }

    pub fn set_position(&mut self, x: f32, y: f32, z: f32) {
        self.position = [x, y, z];
    }

    /// Processes a mono/stereo input quantum into stereo output given `listener` and `sample_rate`.
    pub fn process_quantum(
        &mut self,
        listener: &SpatialListener,
        sample_rate: f32,
        input_channels: &[Vec<f32>],
        out_stereo: &mut Vec<Vec<f32>>,
    ) -> Result<(), WebAudioError> {
        out_stereo.resize_with(2, || vec![0.0; RENDER_QUANTUM_FRAMES]);
        for ch in out_stereo.iter_mut() {
            ch.resize(RENDER_QUANTUM_FRAMES, 0.0);
            ch.fill(0.0);
        }

        let mut mono = [0.0f32; RENDER_QUANTUM_FRAMES];
        if input_channels.len() == 1 {
            let n = input_channels[0].len().min(RENDER_QUANTUM_FRAMES);
            mono[..n].copy_from_slice(&input_channels[0][..n]);
        } else if input_channels.len() >= 2 {
            let n = input_channels[0]
                .len()
                .min(input_channels[1].len())
                .min(RENDER_QUANTUM_FRAMES);
            for (i, slot) in mono[..n].iter_mut().enumerate() {
                *slot = 0.5 * (input_channels[0][i] + input_channels[1][i]);
            }
        }

        let emitter = SpatialEmitter {
            position: self.position,
            velocity: self.velocity,
            gain: 1.0,
            distance_model: self.distance_model.into(),
            direction: self.orientation,
            inner_cone_angle: self.cone_inner_angle_deg.to_radians(),
            outer_cone_angle: self.cone_outer_angle_deg.to_radians(),
            outer_cone_gain: self.cone_outer_gain,
            speed_of_sound: DEFAULT_SPEED_OF_SOUND_M_S,
        };
        let params = emitter.evaluate_spatial(listener);
        let net_gain = (params.gain_left * params.gain_left
            + params.gain_right * params.gain_right)
            .sqrt()
            .clamp(0.0, 2.0);

        let fwd = listener.forward;
        let up = listener.up;
        let right = [
            up[1] * fwd[2] - up[2] * fwd[1],
            up[2] * fwd[0] - up[0] * fwd[2],
            up[0] * fwd[1] - up[1] * fwd[0],
        ];
        let rel = [
            self.position[0] - listener.position[0],
            self.position[1] - listener.position[1],
            self.position[2] - listener.position[2],
        ];
        let yaw = fwd[0].atan2(fwd[2]);
        let hr = head_relative_position(rel, yaw);
        let right_proj = hr[0];
        let up_proj = hr[1];
        let fwd_proj = hr[2];

        if self.use_hoa_scene_bus {
            let bus = QacHoaSceneBus::new(HoaOrder::Order1, HoaNormalization::Sn3d, 1000.0)
                .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;
            // Ambisonics convention: +X forward, +Y left, +Z up.
            let hoa_dir = [fwd_proj, -right_proj, up_proj];
            let mut hoa_buf = [0.0f32; RENDER_QUANTUM_FRAMES * 4];
            let mut rot_buf = [0.0f32; RENDER_QUANTUM_FRAMES * 4];
            let mut stereo_pairs = [[0.0f32; 2]; RENDER_QUANTUM_FRAMES];
            bus.encode_rotate_and_render_binaural_into(
                &mono,
                hoa_dir,
                net_gain,
                &mut hoa_buf,
                &mut rot_buf,
                &mut stereo_pairs,
            )
            .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;
            for (i, pair) in stereo_pairs.iter().enumerate() {
                out_stereo[0][i] = pair[0];
                out_stereo[1][i] = pair[1];
            }
            return Ok(());
        }

        match self.panning_model {
            PanningModel::EqualPower => {
                let mut interleaved = [[0.0f32; 2]; RENDER_QUANTUM_FRAMES];
                mix_spatial_voice_into(&mono, &params, &mut interleaved);
                for (i, pair) in interleaved.iter().enumerate() {
                    out_stereo[0][i] = pair[0];
                    out_stereo[1][i] = pair[1];
                }
            }
            PanningModel::Hrtf => {
                // Listener-frame right/forward projection (positive azimuth = right ear).
                let r_comp = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
                let f_comp = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
                let azimuth = r_comp.atan2(f_comp);
                let itd_s = woodworth_itd_seconds(
                    azimuth,
                    DEFAULT_HEAD_RADIUS_M,
                    DEFAULT_SPEED_OF_SOUND_M_S,
                )
                .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;
                let ild_db = spherical_ild_db(azimuth, 2_000.0)
                    .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;
                let half_ild = 10f32.powf((ild_db * 0.5) / 20.0);
                let gain_l = (net_gain / half_ild).clamp(0.0, 2.0);
                let gain_r = (net_gain * half_ild).clamp(0.0, 2.0);
                let shadow_alpha =
                    (1.0 - 0.5 * azimuth.abs() / std::f32::consts::FRAC_PI_2).clamp(0.25, 1.0);

                let mut left_ir = [0.0f32; HRIR_TAPS];
                let mut right_ir = [0.0f32; HRIR_TAPS];
                synthesize_hrir_into(
                    gain_l,
                    gain_r,
                    itd_s,
                    sample_rate.max(1.0),
                    shadow_alpha,
                    &mut left_ir,
                    &mut right_ir,
                )
                .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;

                let mut conv_l = [0.0f32; RENDER_QUANTUM_FRAMES + HRIR_TAPS];
                let mut conv_r = [0.0f32; RENDER_QUANTUM_FRAMES + HRIR_TAPS];
                let (nl, nr) = convolve_stereo_hrir_with_additional_delays_into(
                    &mono,
                    &left_ir,
                    &right_ir,
                    [0, 0],
                    &mut conv_l,
                    &mut conv_r,
                )
                .map_err(|e| WebAudioError::Signal(format!("{e:?}")))?;

                if self.overlap_l.len() != HRIR_TAPS {
                    self.overlap_l.resize(HRIR_TAPS, 0.0);
                }
                if self.overlap_r.len() != HRIR_TAPS {
                    self.overlap_r.resize(HRIR_TAPS, 0.0);
                }
                for i in 0..RENDER_QUANTUM_FRAMES {
                    let tail_l = if i < HRIR_TAPS {
                        self.overlap_l[i]
                    } else {
                        0.0
                    };
                    let tail_r = if i < HRIR_TAPS {
                        self.overlap_r[i]
                    } else {
                        0.0
                    };
                    out_stereo[0][i] = conv_l[i] + tail_l;
                    out_stereo[1][i] = conv_r[i] + tail_r;
                }
                self.overlap_l.fill(0.0);
                self.overlap_r.fill(0.0);
                let rem_l = nl.saturating_sub(RENDER_QUANTUM_FRAMES).min(HRIR_TAPS);
                let rem_r = nr.saturating_sub(RENDER_QUANTUM_FRAMES).min(HRIR_TAPS);
                self.overlap_l[..rem_l]
                    .copy_from_slice(&conv_l[RENDER_QUANTUM_FRAMES..RENDER_QUANTUM_FRAMES + rem_l]);
                self.overlap_r[..rem_r]
                    .copy_from_slice(&conv_r[RENDER_QUANTUM_FRAMES..RENDER_QUANTUM_FRAMES + rem_r]);
            }
        }
        Ok(())
    }
}
