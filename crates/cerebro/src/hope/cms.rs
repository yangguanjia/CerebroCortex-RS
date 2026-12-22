#![forbid(unsafe_code)]

//! Continuum Memory System (CMS) multi-frequency residual MLP blocks.
//! Ported 1:1 from `nested_learning/src/nested_learning/cms.py` with wait-free `ArcSwap`.

use std::{collections::BTreeMap, sync::Arc};

use arc_swap::ArcSwap;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::{
    error::{CerebroError, CerebroResult},
    hope::{LATENT_DIM, LevelClock},
    jepa::{
        codec::{decode_cjep, encode_cjep},
        math_ops::{dot_f32_8x, layernorm_bwd, layernorm_fwd, matvec_add_bias},
    },
};

pub const MODEL_KEY_CMS: &str = "hope_cms_v1";
pub const ARCH_VERSION_CMS: u32 = 1;
pub const CMS_DIM: usize = LATENT_DIM;
pub const CMS_HIDDEN_DIM: usize = 256;
pub const CMS_DEFAULT_GRAD_CLIP: f32 = 1.0;
pub const CMS_LN_EPS: f32 = 1e-5;
pub const CMS_LEVEL_NAMES: [&str; 3] = ["fast", "mid", "slow"];
pub const CMS_BLOCK_PARAMS: usize =
    CMS_DIM * 2 + CMS_HIDDEN_DIM * CMS_DIM * 2 + CMS_HIDDEN_DIM + CMS_DIM;

/// One `(input, target)` training pair in 128-dim CMS latent space.
pub type CmsSample = ([f32; CMS_DIM], [f32; CMS_DIM]);

/// Exact GELU matching PyTorch `nn.GELU(approximate='none')` via Abramowitz-Stegun `erf`.
#[inline]
#[must_use]
pub fn gelu_exact_fwd(x: f32) -> f32 {
    let erf_z = erf_approx_f64(f64::from(x) * core::f64::consts::FRAC_1_SQRT_2);
    #[allow(clippy::cast_possible_truncation)]
    {
        (0.5 * f64::from(x) * (1.0 + erf_z)) as f32
    }
}

/// Exact analytical derivative of `gelu_exact_fwd` scaled by `dy`.
#[inline]
#[must_use]
pub fn gelu_exact_bwd(x: f32, dy: f32) -> f32 {
    let xf = f64::from(x);
    let cdf = 0.5 * (1.0 + erf_approx_f64(xf * core::f64::consts::FRAC_1_SQRT_2));
    let pdf = (-0.5 * xf * xf).exp() * 0.398_942_280_401_432_7;
    #[allow(clippy::cast_possible_truncation)]
    {
        dy * (cdf + xf * pdf) as f32
    }
}

#[inline]
fn erf_approx_f64(x: f64) -> f64 {
    let (sign, ax) = (if x < 0.0 { -1.0 } else { 1.0 }, x.abs());
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let p = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - p * (-ax * ax).exp())
}

/// Single CMS residual MLP block (`LN(128)->Linear(128->256)->GELU->Linear(256->128)`).
#[derive(Debug, Clone)]
pub struct CmsBlock {
    pub ln_gamma: [f32; CMS_DIM],
    pub ln_beta: [f32; CMS_DIM],
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub grad_clip: f32,
}

impl CmsBlock {
    #[must_use]
    pub fn new_seeded(seed: u64, grad_clip: f32) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let (s1, s2) = (
            (1.0 / CMS_DIM as f32).sqrt() * 0.1,
            (1.0 / CMS_HIDDEN_DIM as f32).sqrt() * 0.1,
        );
        Self {
            ln_gamma: [1.0; CMS_DIM],
            ln_beta: [0.0; CMS_DIM],
            w1: (0..CMS_HIDDEN_DIM * CMS_DIM)
                .map(|_| rng.gen_range(-s1..s1))
                .collect(),
            b1: vec![0.0; CMS_HIDDEN_DIM],
            w2: (0..CMS_DIM * CMS_HIDDEN_DIM)
                .map(|_| rng.gen_range(-s2..s2))
                .collect(),
            b2: vec![0.0; CMS_DIM],
            grad_clip,
        }
    }

    /// Forward pass matching `CMSBlock.forward(x)` in `cms.py`.
    #[must_use]
    pub fn forward(&self, x: &[f32; CMS_DIM], training: bool) -> [f32; CMS_DIM] {
        let (mut ln_out, mut x_hat) = ([0.0f32; CMS_DIM], [0.0f32; CMS_DIM]);
        layernorm_fwd(
            x,
            &self.ln_gamma,
            &self.ln_beta,
            CMS_LN_EPS,
            &mut ln_out,
            &mut x_hat,
        );
        let (mut h_pre, mut h_act, mut delta) = (
            [0.0f32; CMS_HIDDEN_DIM],
            [0.0f32; CMS_HIDDEN_DIM],
            [0.0f32; CMS_DIM],
        );
        matvec_add_bias(&self.w1, &ln_out, &self.b1, &mut h_pre);
        for i in 0..CMS_HIDDEN_DIM {
            h_act[i] = gelu_exact_fwd(h_pre[i]);
        }
        matvec_add_bias(&self.w2, &h_act, &self.b2, &mut delta);
        if training && self.grad_clip > 0.0 {
            let scale = (dot_f32_8x(&delta, &delta).sqrt() / self.grad_clip).max(1.0);
            if scale > 1.0 && scale.is_finite() {
                let inv = 1.0 / scale;
                for d in &mut delta {
                    *d *= inv;
                }
            }
        }
        let mut out = [0.0f32; CMS_DIM];
        for i in 0..CMS_DIM {
            out[i] = x[i] + delta[i];
        }
        out
    }

    /// Analytical SGD backward pass for a batch of `(input, target)` pairs (MSE loss).
    pub fn train_batch(&mut self, samples: &[([f32; CMS_DIM], [f32; CMS_DIM])], lr: f32) -> f32 {
        if samples.is_empty() || !lr.is_finite() || lr <= 0.0 {
            return 0.0;
        }
        let inv_n = 1.0 / (samples.len() as f32);
        let (mut g_lg, mut g_lb) = ([0.0f32; CMS_DIM], [0.0f32; CMS_DIM]);
        let (mut g_w1, mut g_b1) = (
            vec![0.0f32; CMS_HIDDEN_DIM * CMS_DIM],
            vec![0.0f32; CMS_HIDDEN_DIM],
        );
        let (mut g_w2, mut g_b2) = (
            vec![0.0f32; CMS_DIM * CMS_HIDDEN_DIM],
            vec![0.0f32; CMS_DIM],
        );
        let mut total_loss = 0.0f32;

        for (x, target) in samples {
            let (mut ln_out, mut x_hat) = ([0.0f32; CMS_DIM], [0.0f32; CMS_DIM]);
            let inv_std = layernorm_fwd(
                x,
                &self.ln_gamma,
                &self.ln_beta,
                CMS_LN_EPS,
                &mut ln_out,
                &mut x_hat,
            );
            let (mut h_pre, mut h_act, mut delta) = (
                [0.0f32; CMS_HIDDEN_DIM],
                [0.0f32; CMS_HIDDEN_DIM],
                [0.0f32; CMS_DIM],
            );
            matvec_add_bias(&self.w1, &ln_out, &self.b1, &mut h_pre);
            for i in 0..CMS_HIDDEN_DIM {
                h_act[i] = gelu_exact_fwd(h_pre[i]);
            }
            matvec_add_bias(&self.w2, &h_act, &self.b2, &mut delta);

            let scale = if self.grad_clip > 0.0 {
                (dot_f32_8x(&delta, &delta).sqrt() / self.grad_clip).max(1.0)
            } else {
                1.0
            };
            let inv_scale = if scale.is_finite() && scale > 0.0 {
                1.0 / scale
            } else {
                1.0
            };
            let mut d_delta = [0.0f32; CMS_DIM];
            for i in 0..CMS_DIM {
                let err = (x[i] + delta[i] * inv_scale) - target[i];
                total_loss += 0.5 * err * err;
                d_delta[i] = err * inv_n * inv_scale;
            }
            let mut d_h_act = [0.0f32; CMS_HIDDEN_DIM];
            for r in 0..CMS_DIM {
                let dr = d_delta[r];
                g_b2[r] += dr;
                let off = r * CMS_HIDDEN_DIM;
                for c in 0..CMS_HIDDEN_DIM {
                    g_w2[off + c] += dr * h_act[c];
                    d_h_act[c] += self.w2[off + c] * dr;
                }
            }
            let mut d_ln_out = [0.0f32; CMS_DIM];
            for r in 0..CMS_HIDDEN_DIM {
                let d_pre = gelu_exact_bwd(h_pre[r], d_h_act[r]);
                g_b1[r] += d_pre;
                let off = r * CMS_DIM;
                for c in 0..CMS_DIM {
                    g_w1[off + c] += d_pre * ln_out[c];
                    d_ln_out[c] += self.w1[off + c] * d_pre;
                }
            }
            let mut d_x = [0.0f32; CMS_DIM];
            layernorm_bwd(
                &d_ln_out,
                &x_hat,
                inv_std,
                &self.ln_gamma,
                &mut d_x,
                &mut g_lg,
                &mut g_lb,
            );
        }

        let step = lr.min(0.1);
        for i in 0..CMS_DIM {
            self.ln_gamma[i] -= step * g_lg[i].clamp(-1.0, 1.0);
            self.ln_beta[i] -= step * g_lb[i].clamp(-1.0, 1.0);
            self.b2[i] -= step * g_b2[i].clamp(-1.0, 1.0);
        }
        for (b, g) in self.b1.iter_mut().zip(g_b1.iter()) {
            *b -= step * g.clamp(-1.0, 1.0);
        }
        for (w, g) in self.w1.iter_mut().zip(g_w1.iter()) {
            *w -= step * g.clamp(-1.0, 1.0);
        }
        for (w, g) in self.w2.iter_mut().zip(g_w2.iter()) {
            *w -= step * g.clamp(-1.0, 1.0);
        }
        total_loss * inv_n
    }

    fn write_params(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.ln_gamma);
        out.extend_from_slice(&self.ln_beta);
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.extend_from_slice(&self.b2);
    }

    fn read_params(s: &[f32]) -> CerebroResult<Self> {
        if s.len() != CMS_BLOCK_PARAMS {
            return Err(CerebroError::DimMismatch {
                expected: CMS_BLOCK_PARAMS,
                actual: s.len(),
            });
        }
        let (mut off, mut ln_gamma, mut ln_beta) = (0usize, [0.0f32; CMS_DIM], [0.0f32; CMS_DIM]);
        ln_gamma.copy_from_slice(&s[off..off + CMS_DIM]);
        off += CMS_DIM;
        ln_beta.copy_from_slice(&s[off..off + CMS_DIM]);
        off += CMS_DIM;
        let w1 = s[off..off + CMS_HIDDEN_DIM * CMS_DIM].to_vec();
        off += CMS_HIDDEN_DIM * CMS_DIM;
        let b1 = s[off..off + CMS_HIDDEN_DIM].to_vec();
        off += CMS_HIDDEN_DIM;
        let w2 = s[off..off + CMS_DIM * CMS_HIDDEN_DIM].to_vec();
        off += CMS_DIM * CMS_HIDDEN_DIM;
        let b2 = s[off..off + CMS_DIM].to_vec();
        Ok(Self {
            ln_gamma,
            ln_beta,
            w1,
            b1,
            w2,
            b2,
            grad_clip: CMS_DEFAULT_GRAD_CLIP,
        })
    }
}

/// Multi-frequency `CmsChain` chaining `fast` -> `mid` -> `slow` `CmsBlock`s.
#[derive(Debug, Clone)]
pub struct CmsChain {
    pub levels: Vec<(String, CmsBlock)>,
    pub step_count: u64,
}

impl CmsChain {
    #[must_use]
    pub fn new_default_triad(seed: u64) -> Self {
        let levels = CMS_LEVEL_NAMES
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                (
                    n.to_string(),
                    CmsBlock::new_seeded(seed.wrapping_add(i as u64 * 997), CMS_DEFAULT_GRAD_CLIP),
                )
            })
            .collect();
        Self {
            levels,
            step_count: 0,
        }
    }

    #[must_use]
    pub fn forward(&self, x: &[f32; CMS_DIM], training: bool) -> [f32; CMS_DIM] {
        self.levels
            .iter()
            .fold(*x, |cur, (_, blk)| blk.forward(&cur, training))
    }

    #[must_use]
    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        let mut params = Vec::with_capacity(self.levels.len() * CMS_BLOCK_PARAMS);
        for (_, blk) in &self.levels {
            blk.write_params(&mut params);
        }
        encode_cjep(
            ARCH_VERSION_CMS,
            CMS_DIM as u32,
            CMS_HIDDEN_DIM as u32,
            self.levels.len() as u32,
            0,
            &params,
        )
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> CerebroResult<Self> {
        let p = decode_cjep(bytes)
            .map_err(|e| CerebroError::InvalidState(format!("invalid CMS CJEP: {e}")))?;
        if p.arch_version != ARCH_VERSION_CMS
            || p.embed_dim as usize != CMS_DIM
            || p.hidden_dim as usize != CMS_HIDDEN_DIM
            || p.num_heads as usize != CMS_LEVEL_NAMES.len()
        {
            return Err(CerebroError::InvalidState(
                "CMS CJEP header architecture mismatch".into(),
            ));
        }
        let expected = CMS_LEVEL_NAMES.len() * CMS_BLOCK_PARAMS;
        if p.params.len() != expected {
            return Err(CerebroError::DimMismatch {
                expected,
                actual: p.params.len(),
            });
        }
        let mut levels = Vec::with_capacity(CMS_LEVEL_NAMES.len());
        for (i, &name) in CMS_LEVEL_NAMES.iter().enumerate() {
            let st = i * CMS_BLOCK_PARAMS;
            levels.push((
                name.to_string(),
                CmsBlock::read_params(&p.params[st..st + CMS_BLOCK_PARAMS])?,
            ));
        }
        Ok(Self {
            levels,
            step_count: 0,
        })
    }
}

/// Wait-free lock-free handle to the live [`CmsChain`] via `ArcSwap`.
#[derive(Clone)]
pub struct CmsHandle {
    inner: Arc<ArcSwap<CmsChain>>,
}

impl CmsHandle {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::from_chain(CmsChain::new_default_triad(seed))
    }

    #[must_use]
    pub fn from_chain(chain: CmsChain) -> Self {
        Self {
            inner: Arc::new(ArcSwap::from_pointee(chain)),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> Arc<CmsChain> {
        self.inner.load_full()
    }

    #[must_use]
    pub fn forward(&self, x: &[f32; CMS_DIM]) -> [f32; CMS_DIM] {
        self.inner.load().forward(x, false)
    }

    /// Atomically train one named frequency level (`"fast"`, `"mid"`, `"slow"`) via CAS.
    pub fn train_level_batch(
        &self,
        level_name: &str,
        samples: &[CmsSample],
        lr: f32,
    ) -> CerebroResult<f32> {
        loop {
            let current = self.inner.load_full();
            let mut next = (*current).clone();
            let Some((_, block)) = next.levels.iter_mut().find(|(n, _)| n == level_name) else {
                return Err(CerebroError::InvalidState(format!(
                    "unknown CMS level: {level_name}"
                )));
            };
            let loss = block.train_batch(samples, lr);
            next.step_count = next.step_count.saturating_add(1);
            let prev = self.inner.compare_and_swap(&current, Arc::new(next));
            if Arc::ptr_eq(&prev, &current) {
                return Ok(loss);
            }
        }
    }
}

/// Per-level sample accumulator gated by [`LevelClock::should_update`].
#[derive(Debug, Clone)]
pub struct CmsChunkBuffer {
    buffers: BTreeMap<String, Vec<CmsSample>>,
    min_batch_size: usize,
    max_buffer_size: usize,
}

impl CmsChunkBuffer {
    #[must_use]
    pub fn new(min_batch_size: usize, max_buffer_size: usize) -> Self {
        let min_b = min_batch_size.max(1);
        Self {
            buffers: BTreeMap::new(),
            min_batch_size: min_b,
            max_buffer_size: max_buffer_size.max(min_b),
        }
    }

    pub fn push(&mut self, level: &str, input: [f32; CMS_DIM], target: [f32; CMS_DIM]) {
        let entry = self.buffers.entry(level.to_string()).or_default();
        if entry.len() >= self.max_buffer_size {
            entry.remove(0);
        }
        entry.push((input, target));
    }

    #[must_use]
    pub fn len(&self, level: &str) -> usize {
        self.buffers.get(level).map_or(0, Vec::len)
    }

    /// Drain a ready batch when `clock.should_update(level)` is true and `len >= min_batch_size`.
    pub fn drain_ready(
        &mut self,
        clock: &mut LevelClock,
        level: &str,
    ) -> CerebroResult<Option<Vec<CmsSample>>> {
        if !clock.should_update(level)? {
            return Ok(None);
        }
        let Some(buf) = self.buffers.get_mut(level) else {
            return Ok(None);
        };
        if buf.len() < self.min_batch_size {
            return Ok(None);
        }
        let drained = core::mem::take(buf);
        clock.record_update(level)?;
        Ok(Some(drained))
    }

    /// Force-drain buffered samples for sleep consolidation (bypassing tick period gate).
    pub fn drain_for_sleep(&mut self, level: &str) -> Vec<CmsSample> {
        self.buffers
            .get_mut(level)
            .map(core::mem::take)
            .unwrap_or_default()
    }
}

impl Default for CmsChunkBuffer {
    fn default() -> Self {
        Self::new(4, 128)
    }
}
