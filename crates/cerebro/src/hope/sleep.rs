#![forbid(unsafe_code)]

//! Dream Phase 9: HOPE sleep consolidation (`FastMatrix -> CMS/LongTerm`,
//! contraction `M <- 0.25 * M` with zero momentum, and expired hypothesis purge).
//!
//! Safety invariant: slow/mid CMS consolidation NEVER writes back into
//! `FastMatrixHandle` — fast weights strictly contract (`gamma = 0.25`, `S = 0`)
//! so slow layers never pollute fast associative readout.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    cortex::CerebroCortex,
    hope::{
        DeltaGateParams, FastMatrixHandle, LATENT_DIM, MATRIX_LEN,
        cms::{ARCH_VERSION_CMS, CMS_DIM, MODEL_KEY_CMS},
    },
    jepa::{JepaModelRecord, math_ops::dot_f32_8x},
    storage::{
        ListFilter,
        sqlite::{ClockStateRecord, FastMatrixRecord},
    },
    types::{MemoryLayer, VisibilityScope},
};

pub const DEFAULT_SLEEP_CONTRACTION_GAMMA: f32 = 0.25;
pub const TOP_K_RESIDUAL_PATTERNS: usize = 8;
pub const MIN_PATTERN_ROW_NORM: f32 = 1e-4;
const HOPE_GLOBAL_AGENT: &str = "__global__";

/// Summary report emitted by Dream Phase 9 (`hope_sleep_consolidation`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HopeSleepReport {
    pub patterns_extracted: usize,
    pub cms_levels_updated: Vec<String>,
    pub long_term_promoted: usize,
    pub fast_energy_before: f32,
    pub fast_energy_after: f32,
    pub expired_forks_purged: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homeostatic_tune: Option<crate::hope::HomeostaticTuneReport>,
    pub sleep_at: DateTime<Utc>,
}

/// Extract the top-`top_k` highest-energy residual rows from `FastMatrixSnapshot.weights`
/// as `(unit_basis_input, target_residual_row, row_l2_norm)` tuples for CMS consolidation.
#[must_use]
pub fn extract_top_energy_patterns(
    weights: &[f32; MATRIX_LEN],
    top_k: usize,
) -> Vec<([f32; LATENT_DIM], [f32; LATENT_DIM], f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(LATENT_DIM);
    for row_idx in 0..LATENT_DIM {
        let start = row_idx * LATENT_DIM;
        let row = &weights[start..start + LATENT_DIM];
        let norm = dot_f32_8x(row, row).sqrt();
        if norm.is_finite() && norm >= MIN_PATTERN_ROW_NORM {
            scored.push((row_idx, norm));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);

    let mut out = Vec::with_capacity(scored.len());
    for (row_idx, norm) in scored {
        let mut key = [0.0f32; LATENT_DIM];
        key[row_idx] = 1.0;
        let mut target = [0.0f32; LATENT_DIM];
        let start = row_idx * LATENT_DIM;
        target.copy_from_slice(&weights[start..start + LATENT_DIM]);
        out.push((key, target, norm));
    }
    out
}

/// Atomically contract `FastMatrixHandle` (`M <- gamma * M`, momentum `S <- 0`)
/// using the exact zero-input Titans contraction step (`beta = 0, eta = 0, alpha = gamma`).
///
/// Guarantees slow layers never write into or pollute fast associative readout.
pub fn contract_fast_matrix_for_sleep(
    fast_matrix: &FastMatrixHandle,
    gamma: f32,
    max_norm: f32,
) -> Result<(f32, f32)> {
    let before = fast_matrix.snapshot().energy_norm;
    let clamped_gamma = if gamma.is_finite() {
        gamma.clamp(0.05, 0.95)
    } else {
        DEFAULT_SLEEP_CONTRACTION_GAMMA
    };
    let params = DeltaGateParams {
        alpha: clamped_gamma,
        beta: 0.0,
        eta: 0.0,
        max_norm: max_norm.max(1.0),
    };
    let zero = [0.0f32; LATENT_DIM];
    let after = fast_matrix.update(&zero, &zero, params)?;
    Ok((before, after))
}

/// Execute Dream Phase 9 (`hope_sleep_consolidation`) on `cortex`:
/// 1. Extract top-k high-energy residual patterns from `FastMatrixHandle`.
/// 2. Consolidate them into `CmsChunkBuffer` -> `CmsHandle` (`mid` & `slow` levels) and persist `hope_cms_v1`.
/// 3. Promote high-salience `Working` memories in `scope` to `LongTerm`.
/// 4. Contract `FastMatrixHandle` (`M <- 0.25 * M`, zero momentum `S`) and persist `fast_matrix` + `clock_state`.
/// 5. Expire all `Hypothesis` fork branches with `ttl_expires_at < now`.
pub async fn hope_sleep_consolidation(
    cortex: &CerebroCortex,
    scope: &VisibilityScope,
) -> Result<HopeSleepReport> {
    let now = Utc::now();

    // 1. Extract top-k high-energy residual patterns from fast_matrix.
    let fm_before = cortex.fast_matrix.snapshot();
    let patterns = extract_top_energy_patterns(&fm_before.weights, TOP_K_RESIDUAL_PATTERNS);
    let patterns_extracted = patterns.len();

    // 2. Push into CmsChunkBuffer and consolidate mid/slow CMS levels.
    let mut cms_levels_updated: Vec<String> = Vec::new();
    if !patterns.is_empty() {
        let (mid_batch, slow_batch) = {
            let mut buf = cortex.cms_buffer.lock().unwrap_or_else(|e| e.into_inner());
            for &(k, v, _) in &patterns {
                buf.push("mid", k, v);
                buf.push("slow", k, v);
            }
            (buf.drain_for_sleep("mid"), buf.drain_for_sleep("slow"))
        };

        if !mid_batch.is_empty()
            && cortex
                .cms
                .load()
                .train_level_batch("mid", &mid_batch, 0.02)
                .is_ok()
        {
            cms_levels_updated.push("mid".to_string());
        }
        if !slow_batch.is_empty()
            && cortex
                .cms
                .load()
                .train_level_batch("slow", &slow_batch, 0.01)
                .is_ok()
        {
            cms_levels_updated.push("slow".to_string());
        }

        if !cms_levels_updated.is_empty() {
            let cms_snap = cortex.cms.load().snapshot();
            let rec = JepaModelRecord {
                model_key: MODEL_KEY_CMS.to_string(),
                embed_model_id: cortex.active_embed_model_id(),
                embed_dim: CMS_DIM,
                arch_version: ARCH_VERSION_CMS,
                step_count: cms_snap.step_count,
                ema_loss: 0.0,
                ema_surprise: 0.0,
                var_surprise: 0.0,
                weights_blob: cms_snap.to_cjep_bytes(),
                updated_at: now.to_rfc3339(),
            };
            let storage = cortex.storage.read().await;
            let _ = storage.sqlite.save_jepa_model(&rec).await;
        }
    }

    // 3. Promote high-salience Working memories to LongTerm.
    let mut long_term_promoted = 0usize;
    {
        let storage = cortex.storage.read().await;
        let filter = ListFilter {
            limit: 64,
            ..ListFilter::default()
        };
        if let Ok(working) = storage.sqlite.list_memories_scoped(scope, &filter).await {
            for mut mem in working {
                if mem.layer == MemoryLayer::Working && mem.salience >= 0.70 {
                    mem.layer = MemoryLayer::LongTerm;
                    mem.updated_at = now;
                    if storage.sqlite.update_memory(&mem).await.is_ok() {
                        long_term_promoted += 1;
                    }
                }
            }
        }
    }

    // 4. Contract FastMatrixHandle (M <- 0.25 * M, S <- 0) — slow never pollutes fast readout.
    let max_norm = cortex.hope_delta_params().max_norm;
    let (fast_energy_before, fast_energy_after) = contract_fast_matrix_for_sleep(
        &cortex.fast_matrix,
        DEFAULT_SLEEP_CONTRACTION_GAMMA,
        max_norm,
    )?;

    let fm_after = cortex.fast_matrix.snapshot();
    let clock_json = {
        let mut clock = cortex.hope_clock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = clock.record_update("mid");
        let _ = clock.record_update("slow");
        serde_json::to_string(&*clock)?
    };

    // 5. Persist contracted fast_matrix, updated clock_state (last_sleep_at), and expire TTL forks.
    let expired_forks_purged = {
        let storage = cortex.storage.read().await;
        let fm_rec = FastMatrixRecord {
            agent_id: HOPE_GLOBAL_AGENT.to_string(),
            embed_model_id: fm_after.embed_model_id.clone(),
            proj_version: fm_after.proj_version,
            matrix_blob: fm_after.weights_to_le_bytes(),
            momentum_blob: fm_after.momentum_to_le_bytes(),
            step_count: fm_after.step_count,
            energy_norm: fm_after.energy_norm,
            updated_at: now,
        };
        storage.sqlite.save_fast_matrix(&fm_rec).await?;

        let clock_rec = ClockStateRecord {
            agent_id: HOPE_GLOBAL_AGENT.to_string(),
            active_embed_model_id: cortex.active_embed_model_id(),
            embed_dim: crate::config::EMBEDDING_DIM as u32,
            clock_json,
            last_sleep_at: Some(now),
            updated_at: now,
        };
        storage.sqlite.save_clock_state(&clock_rec).await?;

        storage.sqlite.expire_stale_fork_branches(now).await?
    };

    // 6. Autonomous homeostatic tuning of SurpriseGate thresholds & DeltaGateParams.alpha
    //    (clamped via Anneal-verified `homeostatic_clamp_alpha_bp`, never touching L5 `basal_floor`).
    let homeostatic_tune = Some(cortex.homeostatic_tune_hope().await?);

    Ok(HopeSleepReport {
        patterns_extracted,
        cms_levels_updated,
        long_term_promoted,
        fast_energy_before,
        fast_energy_after,
        expired_forks_purged,
        homeostatic_tune,
        sleep_at: now,
    })
}
