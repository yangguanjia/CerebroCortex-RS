#![forbid(unsafe_code)]

//! HOPE nested-learning temporal clock, novelty/PE surprise gate, wait-free
//! Titans fast-weight associative memory matrix, multi-frequency CMS blocks,
//! idle curiosity scanning, and Dream Phase 9 sleep consolidation.

pub mod clock;
pub mod cms;
pub mod curiosity;
pub mod fast_matrix;
pub mod sleep;

pub use clock::{LevelClock, LevelSpec, LevelState, Quadrant, SurpriseGate, TrackType};
pub use cms::{
    ARCH_VERSION_CMS, CMS_BLOCK_PARAMS, CMS_DEFAULT_GRAD_CLIP, CMS_DIM, CMS_HIDDEN_DIM,
    CMS_LEVEL_NAMES, CmsBlock, CmsChain, CmsChunkBuffer, CmsHandle, MODEL_KEY_CMS, gelu_exact_bwd,
    gelu_exact_fwd,
};
pub use curiosity::{
    HomeostaticTuneReport, MAX_IMPULSES_PER_SCAN, ProactiveImpulse, homeostatic_tune,
    scan_proactive_impulses,
};
pub use fast_matrix::{
    DeltaGateParams, FastMatrixHandle, FastMatrixSnapshot, LATENT_DIM, MATRIX_BYTES, MATRIX_LEN,
    delta_step_in_place, frobenius_norm, from_le_bytes, predict_residual, to_le_bytes,
};
pub use sleep::{
    DEFAULT_SLEEP_CONTRACTION_GAMMA, HopeSleepReport, TOP_K_RESIDUAL_PATTERNS,
    contract_fast_matrix_for_sleep, extract_top_energy_patterns, hope_sleep_consolidation,
};
