use kvpool_proto::{ErrorCode, FrameError, WireError};

/// Errors the SDK reports. Transient conditions (timeouts, disconnection,
/// Busy) are not errors of cache calls: those return a miss with a
/// [`crate::CallStatus`]. `SdkError` is for configuration problems and for
/// calls that cannot answer with a miss (connect, flush on a closed session).
#[derive(Debug, thiserror::Error)]
pub enum SdkError {
    #[error("configuration: {0}")]
    Config(String),
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
    #[error("deadline passed")]
    Timeout,
    #[error("session detached; reconnecting")]
    Detached,
    #[error("closed")]
    Closed,
    #[error("no candidate replica to fall back to")]
    NoCandidates,
}

impl SdkError {
    pub fn code(&self) -> ErrorCode {
        match self {
            SdkError::Config(_) | SdkError::NoCandidates => ErrorCode::BadRequest,
            SdkError::Wire(w) => w.code(),
            SdkError::Frame(_) | SdkError::Io(_) => ErrorCode::Internal,
            SdkError::Timeout => ErrorCode::Timeout,
            SdkError::Detached => ErrorCode::Detached,
            SdkError::Closed => ErrorCode::Closed,
        }
    }
}
