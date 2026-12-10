//! W3C WebAudio `AudioParam` a-rate / k-rate automation timeline.

use crate::{RENDER_QUANTUM_FRAMES, WebAudioError};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamEvent {
    SetValueAtTime {
        value: f32,
        start_time: f64,
    },
    LinearRampToValueAtTime {
        value: f32,
        end_time: f64,
    },
    ExponentialRampToValueAtTime {
        value: f32,
        end_time: f64,
    },
    SetTargetAtTime {
        target: f32,
        start_time: f64,
        time_constant: f64,
    },
}

impl ParamEvent {
    fn time(&self) -> f64 {
        match *self {
            Self::SetValueAtTime { start_time, .. }
            | Self::LinearRampToValueAtTime {
                end_time: start_time,
                ..
            }
            | Self::ExponentialRampToValueAtTime {
                end_time: start_time,
                ..
            }
            | Self::SetTargetAtTime { start_time, .. } => start_time,
        }
    }
}

/// W3C WebAudio `AudioParam` with deterministic timeline evaluation.
#[derive(Clone, Debug)]
pub struct AudioParam {
    pub default_value: f32,
    pub min_value: f32,
    pub max_value: f32,
    value: f32,
    events: Vec<ParamEvent>,
}

impl AudioParam {
    pub fn new(default_value: f32, min_value: f32, max_value: f32) -> Self {
        let clamped = default_value.clamp(min_value, max_value);
        Self {
            default_value,
            min_value,
            max_value,
            value: clamped,
            events: Vec::new(),
        }
    }

    pub fn value(&self) -> f32 {
        self.value
    }

    pub fn set_value(&mut self, v: f32) -> Result<(), WebAudioError> {
        if !v.is_finite() {
            return Err(WebAudioError::NonFinite);
        }
        self.value = v.clamp(self.min_value, self.max_value);
        Ok(())
    }

    pub fn set_value_at_time(&mut self, value: f32, start_time: f64) -> Result<(), WebAudioError> {
        if !value.is_finite() || !start_time.is_finite() || start_time < 0.0 {
            return Err(WebAudioError::InvalidParameter("setValueAtTime"));
        }
        self.insert_event(ParamEvent::SetValueAtTime { value, start_time });
        Ok(())
    }

    pub fn linear_ramp_to_value_at_time(
        &mut self,
        value: f32,
        end_time: f64,
    ) -> Result<(), WebAudioError> {
        if !value.is_finite() || !end_time.is_finite() || end_time < 0.0 {
            return Err(WebAudioError::InvalidParameter("linearRampToValueAtTime"));
        }
        self.insert_event(ParamEvent::LinearRampToValueAtTime { value, end_time });
        Ok(())
    }

    pub fn exponential_ramp_to_value_at_time(
        &mut self,
        value: f32,
        end_time: f64,
    ) -> Result<(), WebAudioError> {
        if !value.is_finite() || value == 0.0 || !end_time.is_finite() || end_time < 0.0 {
            return Err(WebAudioError::InvalidParameter(
                "exponentialRampToValueAtTime",
            ));
        }
        self.insert_event(ParamEvent::ExponentialRampToValueAtTime { value, end_time });
        Ok(())
    }

    pub fn set_target_at_time(
        &mut self,
        target: f32,
        start_time: f64,
        time_constant: f64,
    ) -> Result<(), WebAudioError> {
        if !target.is_finite()
            || !start_time.is_finite()
            || !time_constant.is_finite()
            || start_time < 0.0
            || time_constant < 0.0
        {
            return Err(WebAudioError::InvalidParameter("setTargetAtTime"));
        }
        self.insert_event(ParamEvent::SetTargetAtTime {
            target,
            start_time,
            time_constant,
        });
        Ok(())
    }

    pub fn cancel_scheduled_values(&mut self, cancel_time: f64) {
        self.events.retain(|e| e.time() < cancel_time);
    }

    fn insert_event(&mut self, ev: ParamEvent) {
        let t = ev.time();
        let pos = self
            .events
            .iter()
            .position(|existing| existing.time() > t)
            .unwrap_or(self.events.len());
        self.events.insert(pos, ev);
    }

    /// Evaluates the parameter at exact time `t` seconds.
    pub fn sample_at(&self, t: f64) -> f32 {
        if self.events.is_empty() {
            return self.value.clamp(self.min_value, self.max_value);
        }

        let mut cur_val = f64::from(self.value);
        let mut cur_t = 0.0f64;

        for (i, ev) in self.events.iter().enumerate() {
            let ev_t = ev.time();
            if t < ev_t {
                // Check if `ev` is a ramp starting from `(cur_t, cur_val)` to `(ev_t, target)`.
                match *ev {
                    ParamEvent::LinearRampToValueAtTime { value, end_time } => {
                        let span = (end_time - cur_t).max(1e-12);
                        let alpha = ((t - cur_t) / span).clamp(0.0, 1.0);
                        let res = cur_val + (f64::from(value) - cur_val) * alpha;
                        return (res as f32).clamp(self.min_value, self.max_value);
                    }
                    ParamEvent::ExponentialRampToValueAtTime { value, end_time } => {
                        let v0 = cur_val;
                        let v1 = f64::from(value);
                        if v0 != 0.0 && v0.signum() == v1.signum() {
                            let span = (end_time - cur_t).max(1e-12);
                            let alpha = ((t - cur_t) / span).clamp(0.0, 1.0);
                            let res = v0 * (v1 / v0).powf(alpha);
                            return (res as f32).clamp(self.min_value, self.max_value);
                        }
                        return (v0 as f32).clamp(self.min_value, self.max_value);
                    }
                    _ => {
                        return (cur_val as f32).clamp(self.min_value, self.max_value);
                    }
                }
            }

            match *ev {
                ParamEvent::SetValueAtTime { value, start_time } => {
                    cur_val = f64::from(value);
                    cur_t = start_time;
                }
                ParamEvent::LinearRampToValueAtTime { value, end_time }
                | ParamEvent::ExponentialRampToValueAtTime { value, end_time } => {
                    cur_val = f64::from(value);
                    cur_t = end_time;
                }
                ParamEvent::SetTargetAtTime {
                    target,
                    start_time,
                    time_constant,
                } => {
                    let next_ev_t = self.events.get(i + 1).map(ParamEvent::time);
                    let eval_t = match next_ev_t {
                        Some(nt) if t >= nt => nt,
                        _ => t,
                    };
                    if time_constant <= 0.0 {
                        cur_val = f64::from(target);
                    } else {
                        let dt = (eval_t - start_time).max(0.0);
                        cur_val = f64::from(target)
                            + (cur_val - f64::from(target)) * (-dt / time_constant).exp();
                    }
                    cur_t = eval_t;
                    if next_ev_t.is_none_or(|nt| t < nt) {
                        return (cur_val as f32).clamp(self.min_value, self.max_value);
                    }
                }
            }
        }
        (cur_val as f32).clamp(self.min_value, self.max_value)
    }

    /// Fills one 128-sample render quantum at `sample_rate`.
    pub fn fill_quantum(
        &self,
        start_time_s: f64,
        sample_rate: f32,
        out: &mut [f32; RENDER_QUANTUM_FRAMES],
    ) {
        if self.events.is_empty() {
            out.fill(self.value.clamp(self.min_value, self.max_value));
            return;
        }
        let sr = f64::from(sample_rate.max(1.0));
        for (i, slot) in out.iter_mut().enumerate() {
            let t = start_time_s + (i as f64) / sr;
            *slot = self.sample_at(t);
        }
    }
}
