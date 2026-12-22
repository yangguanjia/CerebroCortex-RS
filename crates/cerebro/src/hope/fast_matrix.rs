#![forbid(unsafe_code)]

//! Wait-free Titans Delta-Rule fast-weight associative memory matrix (`128 × 128`).
//!
//! - Reads are wait-free and lock-free via `arc_swap::ArcSwap<FastMatrixSnapshot>`.
//! - Updates follow the exact Titans Delta-Rule + Momentum + Frobenius closed-ball
//!   projection (`||M_t||_F <= max_norm`), anchored to Mathlib `ContractingWith`
//!   and `Matrix.Normed` Frobenius boundedness.
//! - The 64 KiB weight and momentum buffers stay L2-cache resident.

use std::sync::Arc;

use arc_swap::ArcSwap;
use cerebro_math::vec_ops::dot_f32_8x;
use serde::{Deserialize, Serialize};

use crate::error::{CerebroError, CerebroResult};

pub const LATENT_DIM: usize = 128;
pub const MATRIX_LEN: usize = LATENT_DIM * LATENT_DIM;
pub const MATRIX_BYTES: usize = MATRIX_LEN * core::mem::size_of::<f32>();

/// Immutable 64 KiB fast-weight matrix snapshot published via `ArcSwap`.
#[derive(Debug, Clone)]
pub struct FastMatrixSnapshot {
    pub embed_model_id: String,
    pub proj_version: u32,
    pub weights: Box<[f32; MATRIX_LEN]>,
    pub momentum: Box<[f32; MATRIX_LEN]>,
    pub step_count: u64,
    pub energy_norm: f32,
}

impl FastMatrixSnapshot {
    /// Allocate a zero-initialized snapshot for the given coordinate space.
    #[must_use]
    pub fn zeroed(embed_model_id: String, proj_version: u32) -> Self {
        Self {
            embed_model_id,
            proj_version,
            weights: Box::new([0.0f32; MATRIX_LEN]),
            momentum: Box::new([0.0f32; MATRIX_LEN]),
            step_count: 0,
            energy_norm: 0.0,
        }
    }

    /// Serialize `weights` as 65,536 bytes of little-endian `f32`.
    #[must_use]
    pub fn weights_to_le_bytes(&self) -> Vec<u8> {
        to_le_bytes(&self.weights)
    }

    /// Serialize `momentum` as 65,536 bytes of little-endian `f32`.
    #[must_use]
    pub fn momentum_to_le_bytes(&self) -> Vec<u8> {
        to_le_bytes(&self.momentum)
    }
}

/// Gate hyperparameters for a single Titans Delta-Rule step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeltaGateParams {
    /// Forgetting decay gate `alpha ∈ (0.0, 1.0)`.
    pub alpha: f32,
    /// Learning rate gate `beta ∈ [0.0, 0.5]`.
    pub beta: f32,
    /// Momentum decay gate `eta ∈ [0.0, 0.95]`.
    pub eta: f32,
    /// Hard Frobenius norm upper bound `C_max > 0.0`.
    pub max_norm: f32,
}

impl Default for DeltaGateParams {
    fn default() -> Self {
        Self {
            alpha: 0.95,
            beta: 0.05,
            eta: 0.80,
            max_norm: 8.0,
        }
    }
}

impl DeltaGateParams {
    /// Validate gate bounds before any mutation.
    pub fn validate(&self) -> CerebroResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(CerebroError::InvalidState(format!(
                "invalid delta gate alpha (expected in (0, 1)): {}",
                self.alpha
            )));
        }
        if !self.beta.is_finite() || self.beta < 0.0 || self.beta > 0.5 {
            return Err(CerebroError::InvalidState(format!(
                "invalid delta gate beta (expected in [0, 0.5]): {}",
                self.beta
            )));
        }
        if !self.eta.is_finite() || self.eta < 0.0 || self.eta > 0.95 {
            return Err(CerebroError::InvalidState(format!(
                "invalid delta gate eta (expected in [0, 0.95]): {}",
                self.eta
            )));
        }
        if !self.max_norm.is_finite() || self.max_norm <= 0.0 {
            return Err(CerebroError::InvalidState(format!(
                "invalid delta gate max_norm (expected > 0): {}",
                self.max_norm
            )));
        }
        Ok(())
    }
}

/// Compute `M * key` using SIMD auto-vectorized 8-way dot products.
#[inline]
#[must_use]
pub fn predict_residual(weights: &[f32; MATRIX_LEN], key: &[f32; LATENT_DIM]) -> [f32; LATENT_DIM] {
    let mut out = [0.0f32; LATENT_DIM];
    for (row_idx, slot) in out.iter_mut().enumerate() {
        let start = row_idx * LATENT_DIM;
        let row = &weights[start..start + LATENT_DIM];
        *slot = dot_f32_8x(row, key);
    }
    out
}

/// Compute the Frobenius norm `||M||_F` using 8-way unrolled `f64` accumulation
/// to avoid catastrophic cancellation across 16,384 elements.
#[inline]
#[must_use]
pub fn frobenius_norm(weights: &[f32; MATRIX_LEN]) -> f32 {
    let mut acc = [0.0f64; 8];
    let (chunks, _) = weights.as_chunks::<8>();
    for chunk in chunks {
        acc[0] += f64::from(chunk[0]) * f64::from(chunk[0]);
        acc[1] += f64::from(chunk[1]) * f64::from(chunk[1]);
        acc[2] += f64::from(chunk[2]) * f64::from(chunk[2]);
        acc[3] += f64::from(chunk[3]) * f64::from(chunk[3]);
        acc[4] += f64::from(chunk[4]) * f64::from(chunk[4]);
        acc[5] += f64::from(chunk[5]) * f64::from(chunk[5]);
        acc[6] += f64::from(chunk[6]) * f64::from(chunk[6]);
        acc[7] += f64::from(chunk[7]) * f64::from(chunk[7]);
    }
    let sum_sq = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    #[allow(clippy::cast_possible_truncation)]
    {
        sum_sq.sqrt() as f32
    }
}

/// Execute one Titans Delta-Rule + Momentum + Frobenius closed-ball step in place.
///
/// Equations:
/// - `e_t = target_val - M_{t-1} * key`
/// - `S_t = eta * S_{t-1} + beta * (e_t ⊗ key)`
/// - `M_t = alpha * M_{t-1} + S_t`
/// - If `||M_t||_F > max_norm`, rescale `M_t <- (max_norm / ||M_t||_F) * M_t`.
///
/// Returns the post-projection Frobenius norm `||M_t||_F`.
pub fn delta_step_in_place(
    weights: &mut [f32; MATRIX_LEN],
    momentum: &mut [f32; MATRIX_LEN],
    key: &[f32; LATENT_DIM],
    target_val: &[f32; LATENT_DIM],
    params: DeltaGateParams,
) -> CerebroResult<f32> {
    params.validate()?;
    if !all_finite(key) || !all_finite(target_val) {
        return Err(CerebroError::InvalidVector);
    }

    let pred = predict_residual(weights, key);
    let mut err = [0.0f32; LATENT_DIM];
    for i in 0..LATENT_DIM {
        let diff = target_val[i] - pred[i];
        if !diff.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        err[i] = diff;
    }

    let mut sum_sq = 0.0f64;
    for (i, &ei) in err.iter().enumerate() {
        let start = i * LATENT_DIM;
        let w_row = &mut weights[start..start + LATENT_DIM];
        let m_row = &mut momentum[start..start + LATENT_DIM];
        let beta_ei = params.beta * ei;

        for j in 0..LATENT_DIM {
            let s = params.eta * m_row[j] + beta_ei * key[j];
            let w = params.alpha * w_row[j] + s;
            m_row[j] = s;
            w_row[j] = w;
            let wf = f64::from(w);
            sum_sq += wf * wf;
        }
    }

    let norm_f64 = sum_sq.sqrt();
    if !norm_f64.is_finite() {
        return Err(CerebroError::InvalidVector);
    }

    let max_norm_f64 = f64::from(params.max_norm);
    if norm_f64 > max_norm_f64 {
        #[allow(clippy::cast_possible_truncation)]
        let scale = (max_norm_f64 / norm_f64) as f32;
        for w in weights.iter_mut() {
            *w *= scale;
        }
        Ok(params.max_norm)
    } else {
        #[allow(clippy::cast_possible_truncation)]
        Ok(norm_f64 as f32)
    }
}

/// Serialize a 128 × 128 `f32` matrix into 65,536 little-endian bytes.
#[must_use]
pub fn to_le_bytes(matrix: &[f32; MATRIX_LEN]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(MATRIX_BYTES);
    for &val in matrix.iter() {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    bytes
}

/// Deserialize 65,536 little-endian bytes into a validated finite `128 × 128` matrix.
pub fn from_le_bytes(bytes: &[u8]) -> CerebroResult<Box<[f32; MATRIX_LEN]>> {
    if bytes.len() != MATRIX_BYTES {
        return Err(CerebroError::DimMismatch {
            expected: MATRIX_BYTES,
            actual: bytes.len(),
        });
    }
    let mut out = Box::new([0.0f32; MATRIX_LEN]);
    let (chunks, _) = bytes.as_chunks::<4>();
    for (slot, &chunk) in out.iter_mut().zip(chunks) {
        let val = f32::from_le_bytes(chunk);
        if !val.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        *slot = val;
    }
    Ok(out)
}

/// Wait-free lock-free handle to the live [`FastMatrixSnapshot`].
#[derive(Clone)]
pub struct FastMatrixHandle {
    inner: Arc<ArcSwap<FastMatrixSnapshot>>,
}

impl FastMatrixHandle {
    /// Create a zero-initialized handle for `(embed_model_id, proj_version)`.
    #[must_use]
    pub fn new(embed_model_id: String, proj_version: u32) -> Self {
        Self::from_snapshot(FastMatrixSnapshot::zeroed(embed_model_id, proj_version))
    }

    /// Wrap an existing validated snapshot.
    #[must_use]
    pub fn from_snapshot(snapshot: FastMatrixSnapshot) -> Self {
        Self {
            inner: Arc::new(ArcSwap::from_pointee(snapshot)),
        }
    }

    /// Wait-free snapshot read (never blocks writers or other readers).
    #[must_use]
    pub fn snapshot(&self) -> Arc<FastMatrixSnapshot> {
        self.inner.load_full()
    }

    /// Wait-free residual prediction `M * key`.
    #[must_use]
    pub fn predict(&self, key: &[f32; LATENT_DIM]) -> [f32; LATENT_DIM] {
        let guard = self.inner.load();
        predict_residual(&guard.weights, key)
    }

    /// Atomically apply one Titans Delta-Rule update via copy-on-write CAS loop.
    pub fn update(
        &self,
        key: &[f32; LATENT_DIM],
        target_val: &[f32; LATENT_DIM],
        params: DeltaGateParams,
    ) -> CerebroResult<f32> {
        params.validate()?;
        if !all_finite(key) || !all_finite(target_val) {
            return Err(CerebroError::InvalidVector);
        }

        loop {
            let current = self.inner.load_full();
            let mut next = (*current).clone();
            let new_norm = delta_step_in_place(
                &mut next.weights,
                &mut next.momentum,
                key,
                target_val,
                params,
            )?;
            next.step_count = next.step_count.saturating_add(1);
            next.energy_norm = new_norm;

            let candidate = Arc::new(next);
            let prev = self.inner.compare_and_swap(&current, candidate);
            if Arc::ptr_eq(&prev, &current) {
                return Ok(new_norm);
            }
        }
    }

    /// Reset weights and momentum to zero when the embedding model or projection
    /// version changes, returning the archived previous snapshot.
    #[must_use]
    pub fn reset_on_coordinate_shift(
        &self,
        new_embed_model_id: String,
        new_proj_version: u32,
    ) -> Arc<FastMatrixSnapshot> {
        let fresh = Arc::new(FastMatrixSnapshot::zeroed(
            new_embed_model_id,
            new_proj_version,
        ));
        self.inner.swap(fresh)
    }

    /// Serialize the current snapshot's weights to 65,536 little-endian bytes.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let guard = self.inner.load();
        to_le_bytes(&guard.weights)
    }
}

#[inline]
fn all_finite(v: &[f32; LATENT_DIM]) -> bool {
    v.iter().all(|x| x.is_finite())
}
