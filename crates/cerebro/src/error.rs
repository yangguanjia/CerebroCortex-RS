#![forbid(unsafe_code)]

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CerebroError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("invalid embedding dimension: expected {expected}, got {actual}")]
    DimMismatch { expected: usize, actual: usize },
    #[error("zero or non-finite vector rejected")]
    InvalidVector,
    #[error("model profile not found or load failed: {0}")]
    Embedder(String),
    #[error("lock poisoned in {0}")]
    LockPoisoned(&'static str),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid state: {0}")]
    InvalidState(String),
}

pub type CerebroResult<T> = Result<T, CerebroError>;
