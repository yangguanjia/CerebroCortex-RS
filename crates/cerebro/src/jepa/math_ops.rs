#![forbid(unsafe_code)]

//! Zero-allocation Pure Safe Rust auto-SIMD math micro-kernels for JEPA & HOPE.

pub use cerebro_math::vec_ops::dot_f32_8x;

use crate::error::{CerebroError, CerebroResult};

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;

/// Safe 8-way unrolled AXPY: `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f32_8x(y: &mut [f32], alpha: f32, x: &[f32]) {
    let n = y.len().min(x.len());
    let (y_chunks, y_rem) = y[..n].as_chunks_mut::<8>();
    let (x_chunks, x_rem) = x[..n].as_chunks::<8>();
    for (yc, xc) in y_chunks.iter_mut().zip(x_chunks) {
        yc[0] += alpha * xc[0];
        yc[1] += alpha * xc[1];
        yc[2] += alpha * xc[2];
        yc[3] += alpha * xc[3];
        yc[4] += alpha * xc[4];
        yc[5] += alpha * xc[5];
        yc[6] += alpha * xc[6];
        yc[7] += alpha * xc[7];
    }
    for (yi, &xi) in y_rem.iter_mut().zip(x_rem) {
        *yi += alpha * xi;
    }
}

/// Row-major matrix-vector product with bias: `out[r] = b[r] + dot(w[r, :], x)`.
#[inline]
pub fn matvec_add_bias(w: &[f32], x: &[f32], b: &[f32], out: &mut [f32]) {
    let cols = x.len();
    if cols == 0 {
        for (o, &bi) in out.iter_mut().zip(b.iter()) {
            *o = bi;
        }
        return;
    }
    let rows = out.len().min(b.len()).min(w.len() / cols);
    for ((row, &bi), o) in w
        .chunks_exact(cols)
        .take(rows)
        .zip(b.iter())
        .zip(out.iter_mut())
    {
        *o = bi + dot_f32_8x(row, x);
    }
}

/// Centered two-pass LayerNorm forward pass (zero heap allocations). Returns `inv_std`.
#[inline]
pub fn layernorm_fwd(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
    x_hat: &mut [f32],
) -> f32 {
    let n = x
        .len()
        .min(gamma.len())
        .min(beta.len())
        .min(out.len())
        .min(x_hat.len());
    if n == 0 {
        return 0.0;
    }
    let nf = n as f32;
    let mean = x[..n].iter().copied().sum::<f32>() / nf;
    let var = x[..n].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / nf;
    let inv_std = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        let xh = (x[i] - mean) * inv_std;
        x_hat[i] = xh;
        out[i] = gamma[i] * xh + beta[i];
    }
    inv_std
}

/// Exact 3-term analytical LayerNorm backward pass (zero heap allocations).
#[inline]
pub fn layernorm_bwd(
    dy: &[f32],
    x_hat: &[f32],
    inv_std: f32,
    gamma: &[f32],
    dx: &mut [f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
) {
    let n = dy
        .len()
        .min(x_hat.len())
        .min(gamma.len())
        .min(dx.len())
        .min(d_gamma.len())
        .min(d_beta.len());
    if n == 0 {
        return;
    }
    let nf = n as f32;
    let mut sum_dxh = 0.0f32;
    let mut sum_dxh_xh = 0.0f32;
    for i in 0..n {
        let (dyi, xhi) = (dy[i], x_hat[i]);
        d_gamma[i] += dyi * xhi;
        d_beta[i] += dyi;
        let dxh = dyi * gamma[i];
        sum_dxh += dxh;
        sum_dxh_xh += dxh * xhi;
    }
    let (mean_dxh, mean_dxh_xh) = (sum_dxh / nf, sum_dxh_xh / nf);
    for i in 0..n {
        dx[i] = inv_std * (dy[i] * gamma[i] - mean_dxh - x_hat[i] * mean_dxh_xh);
    }
}

/// Tanh-approximate GELU forward pass matching `torch.nn.GELU(approximate='tanh')`.
#[inline]
#[must_use]
pub fn gelu_tanh_fwd(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)).tanh())
}

/// Exact analytical derivative of `gelu_tanh_fwd` scaled by `dy`.
#[inline]
#[must_use]
pub fn gelu_tanh_bwd(x: f32, dy: f32) -> f32 {
    let x2 = x * x;
    let t = (SQRT_2_OVER_PI * (x + GELU_COEFF * x2 * x)).tanh();
    let d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * x2);
    dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner)
}

/// In-place L2 normalization with finiteness and minimum-norm fail-closed guard.
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32], min_norm: f32) -> CerebroResult<f32> {
    if v.is_empty() || !min_norm.is_finite() || !v.iter().all(|x| x.is_finite()) {
        return Err(CerebroError::InvalidVector);
    }
    let norm = dot_f32_8x(v, v).sqrt();
    if !norm.is_finite() || norm < min_norm || norm <= 0.0 {
        return Err(CerebroError::InvalidVector);
    }
    let inv_norm = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv_norm;
    }
    Ok(norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernels_and_central_diff() {
        let a = [1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, -8.0, 9.0, 10.0];
        let b = [0.5f32, 1.5, -1.0, 2.0, 0.25, -0.5, 1.0, 0.5, -2.0, 3.0];
        let mut y = a;
        axpy_f32_8x(&mut y, 2.5, &b);
        assert!((y[9] - 17.5).abs() < 1e-5);
        let mut mv = [0.0f32; 2];
        matvec_add_bias(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.5, -1.0, 2.0],
            &[0.25, -0.75],
            &mut mv,
        );
        assert!((mv[0] - 4.75).abs() < 1e-5 && (mv[1] - 8.25).abs() < 1e-5);

        let eps = 1e-3f32;
        for &x in &[-2.5f32, -0.7, 0.0, 0.45, 1.8] {
            let num = (gelu_tanh_fwd(x + eps) - gelu_tanh_fwd(x - eps)) / (2.0 * eps);
            assert!((num - gelu_tanh_bwd(x, 1.0)).abs() < 5e-4);
        }

        let (x, g, bt, dy) = (
            [0.3f32, -1.2, 2.1, 0.7],
            [1.1, 0.9, 1.3, 0.8],
            [0.1, -0.2, 0.05, 0.3],
            [0.4, -0.5, 0.2, 1.0],
        );
        let (mut out, mut xh, mut dx, mut dg, mut db) =
            ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
        let inv = layernorm_fwd(&x, &g, &bt, 1e-5, &mut out, &mut xh);
        layernorm_bwd(&dy, &xh, inv, &g, &mut dx, &mut dg, &mut db);
        for i in 0..4 {
            let (mut xp, mut xm, mut op, mut om, mut hp, mut hm) =
                (x, x, [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
            xp[i] += eps;
            xm[i] -= eps;
            layernorm_fwd(&xp, &g, &bt, 1e-5, &mut op, &mut hp);
            layernorm_fwd(&xm, &g, &bt, 1e-5, &mut om, &mut hm);
            let num = (dot_f32_8x(&op, &dy) - dot_f32_8x(&om, &dy)) / (2.0 * eps);
            assert!((num - dx[i]).abs() < 5e-4);
        }

        let mut z = [0.0f32; 3];
        assert!(l2_normalize_in_place(&mut z, 1e-6).is_err());
        let mut v = [3.0f32, 4.0];
        assert!((l2_normalize_in_place(&mut v, 1e-6).unwrap_or(0.0) - 5.0).abs() < 1e-6);
    }
}
