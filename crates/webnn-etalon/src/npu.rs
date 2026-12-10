//! Optional feature-gated NPU adapters (`directml` on Windows, `coreml` / AMX on Apple).
//! Fail-closed to `CapabilityError::Unavailable` when the feature is disabled or hardware is absent.

use host_capabilities::CapabilityError;
use webnn_core::BackendError;

/// Probe result for host NPU acceleration (`DirectML` or `CoreML`/AMX).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuProbeResult {
    pub available: bool,
    pub backend_name: Option<String>,
}

/// Non-falsifying probe for NPU hardware availability.
pub struct NpuProbe;

impl NpuProbe {
    pub fn available() -> bool {
        Self::probe().available
    }

    pub fn probe() -> NpuProbeResult {
        #[cfg(all(feature = "directml", target_os = "windows"))]
        {
            match etalon_inference::backends::directml::DmlDevice::new() {
                Ok(dev) => {
                    return NpuProbeResult {
                        available: true,
                        backend_name: Some(format!("DirectML ({})", dev.adapter_desc)),
                    };
                }
                Err(_) => {
                    return NpuProbeResult {
                        available: false,
                        backend_name: None,
                    };
                }
            }
        }
        #[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
        {
            return NpuProbeResult {
                available: true,
                backend_name: Some("Apple Accelerate AMX / CoreML".to_string()),
            };
        }
        #[allow(unreachable_code)]
        NpuProbeResult {
            available: false,
            backend_name: None,
        }
    }
}

#[cfg(all(feature = "directml", target_os = "windows"))]
enum DmlCmd {
    Gemm {
        m: u32,
        k: u32,
        n: u32,
        a: Vec<f32>,
        b: Vec<f32>,
        reply: std::sync::mpsc::Sender<Result<Vec<f32>, BackendError>>,
    },
}

/// Feature-gated NPU execution adapter (`Send + Sync`).
pub struct NpuAdapter {
    #[cfg(all(feature = "directml", target_os = "windows"))]
    dml_tx: std::sync::Mutex<std::sync::mpsc::Sender<DmlCmd>>,
    backend_name: String,
}

impl std::fmt::Debug for NpuAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NpuAdapter")
            .field("backend_name", &self.backend_name)
            .finish()
    }
}

impl NpuAdapter {
    /// Attempts to open an NPU adapter; fails closed with `CapabilityError::Unavailable`
    /// if the NPU feature is not enabled or hardware is absent.
    pub fn try_open() -> Result<Self, BackendError> {
        #[cfg(all(feature = "directml", target_os = "windows"))]
        {
            let (init_tx, init_rx) = std::sync::mpsc::channel();
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<DmlCmd>();
            std::thread::Builder::new()
                .name("webnn-dml-npu".to_string())
                .spawn(move || {
                    let dev = match etalon_inference::backends::directml::DmlDevice::new() {
                        Ok(d) => {
                            let _ = init_tx.send(Ok(d.adapter_desc.clone()));
                            d
                        }
                        Err(_) => {
                            let _ = init_tx
                                .send(Err(BackendError::Capability(CapabilityError::Unavailable)));
                            return;
                        }
                    };
                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            DmlCmd::Gemm {
                                m,
                                k,
                                n,
                                a,
                                b,
                                reply,
                            } => {
                                let op =
                                    etalon_inference::backends::directml::DmlGemmOp { m, k, n };
                                let res = op.execute(&dev, &a, &b).map_err(|err| {
                                    BackendError::Execution(format!("DirectML GEMM failed: {err}"))
                                });
                                let _ = reply.send(res);
                            }
                        }
                    }
                })
                .map_err(|_| BackendError::Capability(CapabilityError::Unavailable))?;

            let desc = init_rx
                .recv()
                .map_err(|_| BackendError::Capability(CapabilityError::Unavailable))??;
            return Ok(Self {
                dml_tx: std::sync::Mutex::new(cmd_tx),
                backend_name: format!("DirectML ({desc})"),
            });
        }
        #[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
        {
            return Ok(Self {
                backend_name: "Apple Accelerate AMX / CoreML".to_string(),
            });
        }
        #[allow(unreachable_code)]
        Err(BackendError::Capability(CapabilityError::Unavailable))
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Executes dense `C[m x n] = A[m x k] * B[k x n]` on the NPU adapter.
    pub fn gemm_f32(
        &self,
        m: u32,
        k: u32,
        n: u32,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let expected_a = (m as usize).saturating_mul(k as usize);
        let expected_b = (k as usize).saturating_mul(n as usize);
        if a.len() != expected_a || b.len() != expected_b {
            return Err(BackendError::Execution(format!(
                "NPU GEMM shape mismatch: a.len()={} (expected {expected_a}), b.len()={} (expected {expected_b})",
                a.len(),
                b.len()
            )));
        }

        #[cfg(all(feature = "directml", target_os = "windows"))]
        {
            let (reply_tx, reply_rx) = std::sync::mpsc::channel();
            {
                let guard = self.dml_tx.lock().map_err(|_| {
                    BackendError::Execution("DirectML NPU thread lock poisoned".to_string())
                })?;
                guard
                    .send(DmlCmd::Gemm {
                        m,
                        k,
                        n,
                        a: a.to_vec(),
                        b: b.to_vec(),
                        reply: reply_tx,
                    })
                    .map_err(|_| {
                        BackendError::Execution("DirectML NPU worker thread exited".to_string())
                    })?;
            }
            return reply_rx.recv().map_err(|_| {
                BackendError::Execution("DirectML NPU reply channel closed".to_string())
            })?;
        }

        #[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
        {
            return Ok(
                etalon_inference::backends::native_accelerate::accelerate_sgemm(
                    m as usize, k as usize, n as usize, a, b,
                ),
            );
        }

        #[allow(unreachable_code)]
        Err(BackendError::Capability(CapabilityError::Unavailable))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_probe_and_open_fail_closed_when_absent() {
        let probe = NpuProbe::probe();
        let res = NpuAdapter::try_open();
        if probe.available {
            assert!(res.is_ok());
        } else {
            assert!(matches!(
                res,
                Err(BackendError::Capability(CapabilityError::Unavailable))
            ));
        }
    }
}
