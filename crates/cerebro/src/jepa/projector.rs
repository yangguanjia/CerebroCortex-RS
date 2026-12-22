#![forbid(unsafe_code)]

//! Zero-framework TC-LeWM 384→128 Latent Manifold Projector & Temporally Centered SIGReg.

use std::sync::Arc;

use anyhow::{Result, ensure};
use arc_swap::ArcSwapOption;
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::{
    codec::{decode_cjep, encode_cjep},
    math_ops::{
        axpy_f32_8x, dot_f32_8x, gelu_tanh_bwd, gelu_tanh_fwd, l2_normalize_in_place,
        layernorm_bwd, layernorm_fwd, matvec_add_bias,
    },
    mlp::AdamW,
};
use crate::error::{CerebroError, CerebroResult};

pub const MODEL_KEY_PROJECTOR: &str = "tc_lewm_projector_v1";
pub const MODEL_KEY_PROJECTOR_SHADOW: &str = "tc_lewm_projector_shadow";
pub const ARCH_VERSION_PROJECTOR: u32 = 4;
pub const PROJECTOR_IN_DIM: usize = 384;
pub const PROJECTOR_HIDDEN_DIM: usize = 256;
pub const PROJECTOR_OUT_DIM: usize = 128;
pub const SIGREG_KNOTS: usize = 17;
pub const SIGREG_T_MAX: f32 = 3.0;

const LN_EPS: f32 = 1e-5;
const L2_MIN_NORM: f32 = 1e-6;
const G1: usize = 0;
const BT1: usize = PROJECTOR_IN_DIM;
const W1: usize = BT1 + PROJECTOR_IN_DIM;
const B1: usize = W1 + PROJECTOR_HIDDEN_DIM * PROJECTOR_IN_DIM;
const G2: usize = B1 + PROJECTOR_HIDDEN_DIM;
const BT2: usize = G2 + PROJECTOR_HIDDEN_DIM;
const W2: usize = BT2 + PROJECTOR_HIDDEN_DIM;
const B2: usize = W2 + PROJECTOR_OUT_DIM * PROJECTOR_HIDDEN_DIM;
pub const PROJECTOR_PARAM_COUNT: usize = B2 + PROJECTOR_OUT_DIM;

#[derive(Debug, Clone)]
pub struct ProjectorCache {
    pub x1_hat: [f32; PROJECTOR_IN_DIM],
    pub inv_std1: f32,
    pub n1: [f32; PROJECTOR_IN_DIM],
    pub h1_pre: [f32; PROJECTOR_HIDDEN_DIM],
    pub h1_act: [f32; PROJECTOR_HIDDEN_DIM],
    pub x2_hat: [f32; PROJECTOR_HIDDEN_DIM],
    pub inv_std2: f32,
    pub n2: [f32; PROJECTOR_HIDDEN_DIM],
    pub out_norm: f32,
    pub out: [f32; PROJECTOR_OUT_DIM],
}

/// Pure Safe Rust 384→256→128 TC-LeWM latent projector (`132,736` params, ~518 KiB).
#[derive(Debug, Clone)]
pub struct LatentProjector {
    pub params: Vec<f32>,
}

impl LatentProjector {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut params = vec![0.0f32; PROJECTOR_PARAM_COUNT];
        let mut rng = StdRng::seed_from_u64(seed);
        params[G1..BT1].fill(1.0);
        params[G2..BT2].fill(1.0);
        init_kaiming(&mut rng, &mut params[W1..B1], PROJECTOR_IN_DIM);
        init_kaiming(&mut rng, &mut params[W2..B2], PROJECTOR_HIDDEN_DIM);
        Self { params }
    }

    #[inline]
    pub fn forward(&self, x: &[f32; PROJECTOR_IN_DIM]) -> CerebroResult<[f32; PROJECTOR_OUT_DIM]> {
        Ok(self.forward_with_cache(x)?.out)
    }

    pub fn forward_with_cache(&self, x: &[f32; PROJECTOR_IN_DIM]) -> CerebroResult<ProjectorCache> {
        let p = &self.params;
        if p.len() != PROJECTOR_PARAM_COUNT || !x.iter().all(|v| v.is_finite()) {
            return Err(CerebroError::InvalidVector);
        }
        let (mut x1_hat, mut n1) = ([0.0; PROJECTOR_IN_DIM], [0.0; PROJECTOR_IN_DIM]);
        let inv_std1 = layernorm_fwd(x, &p[G1..BT1], &p[BT1..W1], LN_EPS, &mut n1, &mut x1_hat);
        let (mut h1_pre, mut h1_act) = ([0.0; PROJECTOR_HIDDEN_DIM], [0.0; PROJECTOR_HIDDEN_DIM]);
        matvec_add_bias(&p[W1..B1], &n1, &p[B1..G2], &mut h1_pre);
        for (dst, &src) in h1_act.iter_mut().zip(&h1_pre) {
            *dst = gelu_tanh_fwd(src);
        }
        let (mut x2_hat, mut n2) = ([0.0; PROJECTOR_HIDDEN_DIM], [0.0; PROJECTOR_HIDDEN_DIM]);
        let inv_std2 = layernorm_fwd(
            &h1_act,
            &p[G2..BT2],
            &p[BT2..W2],
            LN_EPS,
            &mut n2,
            &mut x2_hat,
        );
        let mut out = [0.0f32; PROJECTOR_OUT_DIM];
        matvec_add_bias(&p[W2..B2], &n2, &p[B2..], &mut out);
        let out_norm = l2_normalize_in_place(&mut out, L2_MIN_NORM)?;
        Ok(ProjectorCache {
            x1_hat,
            inv_std1,
            n1,
            h1_pre,
            h1_act,
            x2_hat,
            inv_std2,
            n2,
            out_norm,
            out,
        })
    }

    pub fn backward_accumulate(
        &self,
        c: &ProjectorCache,
        d_out: &[f32; PROJECTOR_OUT_DIM],
        g: &mut [f32],
    ) {
        if self.params.len() != PROJECTOR_PARAM_COUNT || g.len() != PROJECTOR_PARAM_COUNT {
            return;
        }
        let (p, dot_go, inv_r) = (&self.params, dot_f32_8x(d_out, &c.out), 1.0 / c.out_norm);
        let mut d_n2 = [0.0f32; PROJECTOR_HIDDEN_DIM];
        for r in 0..PROJECTOR_OUT_DIM {
            let dr = (d_out[r] - dot_go * c.out[r]) * inv_r;
            g[B2 + r] += dr;
            let s = W2 + r * PROJECTOR_HIDDEN_DIM;
            axpy_f32_8x(&mut g[s..s + PROJECTOR_HIDDEN_DIM], dr, &c.n2);
            axpy_f32_8x(&mut d_n2, dr, &p[s..s + PROJECTOR_HIDDEN_DIM]);
        }
        let mut d_h1_act = [0.0f32; PROJECTOR_HIDDEN_DIM];
        let (dg2, r2) = g.split_at_mut(BT2);
        layernorm_bwd(
            &d_n2,
            &c.x2_hat,
            c.inv_std2,
            &p[G2..BT2],
            &mut d_h1_act,
            &mut dg2[G2..BT2],
            &mut r2[..PROJECTOR_HIDDEN_DIM],
        );
        let mut d_n1 = [0.0f32; PROJECTOR_IN_DIM];
        for r in 0..PROJECTOR_HIDDEN_DIM {
            let dr = gelu_tanh_bwd(c.h1_pre[r], d_h1_act[r]);
            g[B1 + r] += dr;
            let s = W1 + r * PROJECTOR_IN_DIM;
            axpy_f32_8x(&mut g[s..s + PROJECTOR_IN_DIM], dr, &c.n1);
            axpy_f32_8x(&mut d_n1, dr, &p[s..s + PROJECTOR_IN_DIM]);
        }
        let mut d_x = [0.0f32; PROJECTOR_IN_DIM];
        let (dg1, r1) = g.split_at_mut(BT1);
        layernorm_bwd(
            &d_n1,
            &c.x1_hat,
            c.inv_std1,
            &p[G1..BT1],
            &mut d_x,
            &mut dg1[G1..BT1],
            &mut r1[..PROJECTOR_IN_DIM],
        );
    }

    #[must_use]
    pub fn decay_mask(&self) -> Vec<bool> {
        (0..PROJECTOR_PARAM_COUNT)
            .map(|i| (W1..B1).contains(&i) || (W2..B2).contains(&i))
            .collect()
    }

    #[must_use]
    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        encode_cjep(
            ARCH_VERSION_PROJECTOR,
            PROJECTOR_IN_DIM as u32,
            PROJECTOR_HIDDEN_DIM as u32,
            1,
            PROJECTOR_OUT_DIM as u32,
            &self.params,
        )
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self> {
        let p = decode_cjep(bytes)?;
        ensure!(
            p.arch_version == ARCH_VERSION_PROJECTOR
                && p.embed_dim as usize == PROJECTOR_IN_DIM
                && p.hidden_dim as usize == PROJECTOR_HIDDEN_DIM
                && p.cond_dim as usize == PROJECTOR_OUT_DIM
                && p.params.len() == PROJECTOR_PARAM_COUNT,
            "projector CJEP header/param_count mismatch"
        );
        Ok(Self { params: p.params })
    }
}

#[derive(Debug, Clone)]
pub struct ProjectorState {
    pub projector: LatentProjector,
    pub embed_model_id: String,
    pub proj_version: u32,
    pub step_count: u64,
    pub ema_loss: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ProjectorHandle(pub Arc<ArcSwapOption<ProjectorState>>);

impl ProjectorHandle {
    #[must_use]
    pub fn empty() -> Self {
        Self(Arc::new(ArcSwapOption::empty()))
    }
    #[must_use]
    pub fn new(state: ProjectorState) -> Self {
        Self(Arc::new(ArcSwapOption::from(Some(Arc::new(state)))))
    }
    #[must_use]
    pub fn load(&self) -> Option<Arc<ProjectorState>> {
        self.0.load_full()
    }
    pub fn store(&self, state: ProjectorState) {
        self.0.store(Some(Arc::new(state)));
    }
    pub fn clear(&self) {
        self.0.store(None);
    }
    pub fn project(
        &self,
        x: &[f32; PROJECTOR_IN_DIM],
    ) -> CerebroResult<Option<[f32; PROJECTOR_OUT_DIM]>> {
        self.load().map(|st| st.projector.forward(x)).transpose()
    }
}

#[must_use]
pub fn sample_sigreg_projections(num_proj: usize, seed: u64) -> Vec<[f32; PROJECTOR_OUT_DIM]> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..num_proj)
        .map(|_| {
            let mut v = [0.0f32; PROJECTOR_OUT_DIM];
            for c in v.as_chunks_mut::<2>().0 {
                let r = (-2.0 * rng.gen_range(1e-7f32..1.0f32).ln()).sqrt();
                let (s, co) = rng.gen_range(0.0f32..std::f32::consts::TAU).sin_cos();
                (c[0], c[1]) = (r * co, r * s);
            }
            let _ = l2_normalize_in_place(&mut v, L2_MIN_NORM);
            v
        })
        .collect()
}

fn center_in_place(rows: &mut [[f32; PROJECTOR_OUT_DIM]], window_size: usize) {
    let n = rows.len();
    if n < 2 {
        return;
    }
    let (w, mut s) = (window_size.max(2).min(n), 0usize);
    while s < n {
        let mut e = (s + w).min(n);
        if n - e == 1 {
            e = n;
        }
        let inv_l = 1.0 / ((e - s) as f32);
        let mut mean = [0.0f32; PROJECTOR_OUT_DIM];
        for r in &rows[s..e] {
            axpy_f32_8x(&mut mean, inv_l, r);
        }
        for r in &mut rows[s..e] {
            axpy_f32_8x(r, -1.0, &mean);
        }
        s = e;
    }
}

/// Center each temporal window: `Z_tilde[t] = Z[t] - mean(Z_win)`.
#[must_use]
pub fn temporal_center(
    z_batch: &[[f32; PROJECTOR_OUT_DIM]],
    window_size: usize,
) -> Vec<[f32; PROJECTOR_OUT_DIM]> {
    let mut out = z_batch.to_vec();
    center_in_place(&mut out, window_size);
    out
}

/// TC-LeWM temporally centered Epps-Pulley SIGReg loss & exact analytical gradient.
#[must_use]
pub fn tc_sigreg_loss_and_grad_with_proj(
    z_batch: &[[f32; PROJECTOR_OUT_DIM]],
    window_size: usize,
    proj_cols: &[[f32; PROJECTOR_OUT_DIM]],
) -> (f32, Vec<[f32; PROJECTOR_OUT_DIM]>) {
    let (b, p_cnt) = (z_batch.len(), proj_cols.len());
    if b < 2 || p_cnt == 0 {
        return (0.0, vec![[0.0; PROJECTOR_OUT_DIM]; b]);
    }
    let z_tilde = temporal_center(z_batch, window_size);
    let dt = SIGREG_T_MAX / ((SIGREG_KNOTS - 1) as f32);
    let (mut knots, mut phi, mut w_phi) = (
        [0.0; SIGREG_KNOTS],
        [0.0; SIGREG_KNOTS],
        [0.0; SIGREG_KNOTS],
    );
    for k in 0..SIGREG_KNOTS {
        let t = dt * (k as f32);
        let ph = (-0.5 * t * t).exp();
        (knots[k], phi[k]) = (t, ph);
        w_phi[k] = (if k == 0 || k + 1 == SIGREG_KNOTS {
            dt
        } else {
            2.0 * dt
        }) * ph;
    }
    let (bf, inv_b, inv_p) = (b as f32, 1.0 / (b as f32), 1.0 / (p_cnt as f32));
    let (mut total_stat, mut d_z, mut u_col) =
        (0.0f32, vec![[0.0; PROJECTOR_OUT_DIM]; b], vec![0.0; b]);
    for a_p in proj_cols {
        for i in 0..b {
            u_col[i] = dot_f32_8x(&z_tilde[i], a_p);
        }
        let (mut c_k, mut s_k) = ([0.0f32; SIGREG_KNOTS], [0.0f32; SIGREG_KNOTS]);
        for &u in &u_col {
            for k in 0..SIGREG_KNOTS {
                let (sv, cv) = (knots[k] * u).sin_cos();
                c_k[k] += cv;
                s_k[k] += sv;
            }
        }
        let mut stat_p = 0.0f32;
        for k in 0..SIGREG_KNOTS {
            (c_k[k], s_k[k]) = (c_k[k] * inv_b, s_k[k] * inv_b);
            let dc = c_k[k] - phi[k];
            stat_p += w_phi[k] * (dc * dc + s_k[k] * s_k[k]);
        }
        total_stat += stat_p * bf;
        for (i, &u) in u_col.iter().enumerate() {
            let mut du = 0.0f32;
            for k in 0..SIGREG_KNOTS {
                let (sv, cv) = (knots[k] * u).sin_cos();
                du += w_phi[k] * knots[k] * (s_k[k] * cv - (c_k[k] - phi[k]) * sv);
            }
            axpy_f32_8x(&mut d_z[i], 2.0 * inv_p * du, a_p);
        }
    }
    center_in_place(&mut d_z, window_size);
    (total_stat * inv_p, d_z)
}

#[must_use]
pub fn tc_sigreg_loss_and_grad(
    z_batch: &[[f32; PROJECTOR_OUT_DIM]],
    window_size: usize,
    num_proj: usize,
    seed: u64,
) -> (f32, Vec<[f32; PROJECTOR_OUT_DIM]>) {
    tc_sigreg_loss_and_grad_with_proj(
        z_batch,
        window_size,
        &sample_sigreg_projections(num_proj, seed),
    )
}

/// Participation-ratio effective rank in basis points (`0..=10_000`) via Gram matrix.
#[must_use]
pub fn effective_rank_bp(z_batch: &[[f32; PROJECTOR_OUT_DIM]]) -> u32 {
    let b = z_batch.len();
    if b < 2 {
        return 0;
    }
    let zc = temporal_center(z_batch, b);
    let (mut tr, mut tr_sq) = (0.0f32, 0.0f32);
    for i in 0..b {
        let gii = dot_f32_8x(&zc[i], &zc[i]);
        (tr, tr_sq) = (tr + gii, tr_sq + gii * gii);
        for j in (i + 1)..b {
            let gij = dot_f32_8x(&zc[i], &zc[j]);
            tr_sq += 2.0 * gij * gij;
        }
    }
    if tr_sq <= 1e-12 || !tr.is_finite() || !tr_sq.is_finite() {
        return 0;
    }
    (((tr * tr) / tr_sq / (b.min(PROJECTOR_OUT_DIM) as f32)).clamp(0.0, 1.0) * 10_000.0).round()
        as u32
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectorTrainSummary {
    pub epochs: usize,
    pub final_loss: f32,
    pub final_cos_loss: f32,
    pub final_sigreg_loss: f32,
    pub effective_rank_bp: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn train_projector_epochs(
    projector: &mut LatentProjector,
    samples: &[[f32; PROJECTOR_IN_DIM]],
    epochs: usize,
    lr: f32,
    weight_decay: f32,
    lambda_sig: f32,
    window_size: usize,
    num_proj: usize,
    seed: u64,
) -> CerebroResult<ProjectorTrainSummary> {
    let b = samples.len();
    if b < 2 || epochs == 0 {
        return Ok(ProjectorTrainSummary::default());
    }
    let mut x_norm = samples.to_vec();
    for x in &mut x_norm {
        l2_normalize_in_place(x, L2_MIN_NORM)?;
    }
    let mut adam = AdamW::new(
        PROJECTOR_PARAM_COUNT,
        projector.decay_mask(),
        lr,
        weight_decay,
    );
    let mut grads = vec![0.0f32; PROJECTOR_PARAM_COUNT];
    let (mut last_cos, mut last_sig, mut last_rank) = (0.0f32, 0.0f32, 0u32);
    for ep in 0..epochs {
        grads.fill(0.0);
        let (mut caches, mut zs) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for x in samples {
            let c = projector.forward_with_cache(x)?;
            zs.push(c.out);
            caches.push(c);
        }
        let (sig_loss, sig_grads) =
            tc_sigreg_loss_and_grad(&zs, window_size, num_proj, seed.wrapping_add(ep as u64));
        let (mut d_z, mut cos_loss, ps) = (
            vec![[0.0; PROJECTOR_OUT_DIM]; b],
            0.0f32,
            1.0 / ((b * (b - 1)) as f32),
        );
        for i in 0..b {
            for j in (i + 1)..b {
                let diff = dot_f32_8x(&zs[i], &zs[j]) - dot_f32_8x(&x_norm[i], &x_norm[j]);
                cos_loss += 2.0 * diff * diff * ps;
                axpy_f32_8x(&mut d_z[i], 4.0 * diff * ps, &zs[j]);
                axpy_f32_8x(&mut d_z[j], 4.0 * diff * ps, &zs[i]);
            }
            axpy_f32_8x(&mut d_z[i], lambda_sig, &sig_grads[i]);
            projector.backward_accumulate(&caches[i], &d_z[i], &mut grads);
        }
        adam.step(&mut projector.params, &mut grads);
        (last_cos, last_sig) = (cos_loss, sig_loss);
        if ep + 1 == epochs {
            last_rank = effective_rank_bp(&zs);
        }
    }
    Ok(ProjectorTrainSummary {
        epochs,
        final_loss: last_cos + lambda_sig * last_sig,
        final_cos_loss: last_cos,
        final_sigreg_loss: last_sig,
        effective_rank_bp: last_rank,
    })
}

fn init_kaiming(rng: &mut StdRng, slice: &mut [f32], fan_in: usize) {
    let bound = (3.0f32 / (fan_in as f32)).sqrt();
    for x in slice.iter_mut() {
        *x = rng.gen_range(-bound..bound);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tc_sigreg_central_diff_grad_check() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut z = vec![[0.0f32; PROJECTOR_OUT_DIM]; 8];
        for r in &mut z {
            for v in r {
                *v = rng.gen_range(-1.0f32..1.0f32);
            }
        }
        let proj = sample_sigreg_projections(32, 7);
        let (loss, grad) = tc_sigreg_loss_and_grad_with_proj(&z, 4, &proj);
        assert!(loss >= 0.0 && loss.is_finite());
        let (eps, mut max_err) = (1e-3f32, 0.0f32);
        for b in [0usize, 3, 7] {
            for d in [0usize, 17, 63, 127] {
                let (mut zp, mut zm) = (z.clone(), z.clone());
                (zp[b][d], zm[b][d]) = (zp[b][d] + eps, zm[b][d] - eps);
                let lp = tc_sigreg_loss_and_grad_with_proj(&zp, 4, &proj).0;
                let lm = tc_sigreg_loss_and_grad_with_proj(&zm, 4, &proj).0;
                max_err = max_err.max(((lp - lm) / (2.0 * eps) - grad[b][d]).abs());
            }
        }
        assert!(max_err < 1e-3, "TC-SIGReg central-diff max_err={max_err}");
    }
}
