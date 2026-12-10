use host_capabilities::CapabilityError;
use thiserror::Error;

/// Unified error surface for `host-keystore` cryptographic and admission operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KeystoreCryptoError {
    #[error("malformed cryptographic input")]
    Malformed,
    #[error("truncated cryptographic input")]
    Truncated,
    #[error("cryptographic operation or verification failed")]
    CryptoFailure,
    #[error("invalid caller or admission context")]
    InvalidContext,
    #[error("parameter out of range")]
    Range,
    #[error("operation not supported")]
    Unsupported,
    #[error("capability denied")]
    Denied,
}

impl From<KeystoreCryptoError> for CapabilityError {
    fn from(value: KeystoreCryptoError) -> Self {
        match value {
            KeystoreCryptoError::Malformed
            | KeystoreCryptoError::Truncated
            | KeystoreCryptoError::CryptoFailure
            | KeystoreCryptoError::Range => Self::Operation(value.to_string()),
            KeystoreCryptoError::InvalidContext => Self::InvalidContext,
            KeystoreCryptoError::Unsupported => Self::NotSupported,
            KeystoreCryptoError::Denied => Self::Denied,
        }
    }
}
