#![forbid(unsafe_code)]

//! Unified 384-dim vector substrate pure math kernels.

pub const UNIFIED_EMBEDDING_DIM: u32 = 384;

/// Returns `true` iff `dim` matches the locked 384-dim unified substrate.
#[must_use]
pub const fn valid_embedding_dim(dim: u32) -> bool {
    dim == UNIFIED_EMBEDDING_DIM
}

/// Safe 8-way unrolled dot product (LLVM auto-vectorizes to AVX2 / AVX-512 / NEON).
#[inline]
#[must_use]
pub fn dot_f32_8x(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
        acc[4] += ac[4] * bc[4];
        acc[5] += ac[5] * bc[5];
        acc[6] += ac[6] * bc[6];
        acc[7] += ac[7] * bc[7];
    }
    let rem: f32 = a_rem.iter().zip(b_rem).map(|(x, y)| x * y).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]) + rem
}

/// Clamp a raw cosine value strictly into `[-1.0, 1.0]`, mapping non-finite values to `0.0`.
#[inline]
#[must_use]
pub fn cosine_clamped(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}
