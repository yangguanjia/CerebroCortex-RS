#![forbid(unsafe_code)]

//! Idle-period autonomous curiosity scanning and bounded homeostatic hyperparameter tuning.
//!
//! Safety invariants:
//! - `scan_proactive_impulses` is strictly read-only on `anchor:core` nodes and bounded to
//!   at most `MAX_IMPULSES_PER_SCAN = 3` items per cycle.
//! - `homeostatic_tune` clamps `alpha` through Anneal-verified
//!   `cerebro_math::evolution::homeostatic_clamp_alpha_bp` (`[8500, 9950]` bp = `[0.85, 0.995]`)
//!   and NEVER touches the L5 `basal_floor` anti-hallucination constant.

use cerebro_math::evolution::homeostatic_clamp_alpha_bp;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    activation::retrievability,
    hope::{DeltaGateParams, SurpriseGate},
    models::MemoryNode,
    storage::sqlite::LatentStateRecord,
    types::MemoryId,
};

pub const MAX_IMPULSES_PER_SCAN: usize = 3;
pub const FSRS_AT_RISK_MIN_R: f32 = 0.25;
pub const FSRS_AT_RISK_MAX_R: f32 = 0.45;
pub const FSRS_AT_RISK_MIN_SALIENCE: f32 = 0.60;
pub const BLINDSPOT_MIN_PE: f32 = 0.65;
pub const ANCHOR_CORE_TAG: &str = "anchor:core";

/// A bounded proactive exploration or memory-reinforcement impulse surfaced during idle ticks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProactiveImpulse {
    pub id: String,
    pub kind: String,
    pub memory_id: Option<MemoryId>,
    pub title: String,
    pub detail: String,
    pub priority: f32,
    pub created_at: DateTime<Utc>,
}

/// Audit report emitted by [`homeostatic_tune`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeostaticTuneReport {
    pub old_alpha: f32,
    pub new_alpha: f32,
    pub old_novelty_threshold: f32,
    pub new_novelty_threshold: f32,
    pub old_pe_threshold: f32,
    pub new_pe_threshold: f32,
    pub samples_analyzed: usize,
    pub basal_floor_untouched: f32,
}

/// Scan memories and recent latent-state telemetry for at-risk intentions (`R ∈ [0.25, 0.45]`)
/// and high-PE cognitive blind spots.
///
/// Strictly read-only on `anchor:core` nodes and bounded to `<= MAX_IMPULSES_PER_SCAN` items.
#[must_use]
pub fn scan_proactive_impulses(
    memories: &[MemoryNode],
    recent_latents: &[LatentStateRecord],
    now: DateTime<Utc>,
    max_items: usize,
) -> Vec<ProactiveImpulse> {
    let cap = max_items.min(MAX_IMPULSES_PER_SCAN);
    if cap == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<ProactiveImpulse> = Vec::new();

    // 1. FSRS at-risk high-salience memories with R(t, S) in [0.25, 0.45].
    for mem in memories {
        if mem.salience < FSRS_AT_RISK_MIN_SALIENCE {
            continue;
        }
        let is_anchor = mem.tags.iter().any(|t| t == ANCHOR_CORE_TAG);
        let last_ref = mem.strength.last_review.unwrap_or(mem.updated_at);
        let elapsed_secs = (now - last_ref).num_seconds().max(0) as f32;
        let elapsed_days = elapsed_secs / 86_400.0;
        let r = retrievability(elapsed_days, mem.strength.stability);

        if (FSRS_AT_RISK_MIN_R..=FSRS_AT_RISK_MAX_R).contains(&r) {
            let urgency = (1.0 - r) * mem.salience;
            let snippet = truncate_snippet(&mem.content, 72);
            let title = if is_anchor {
                format!("Read-only review reminder (anchor:core): {snippet}")
            } else {
                format!("At-risk memory decay (R={r:.2}): {snippet}")
            };
            let detail = format!(
                "FSRS retrievability={r:.3} (stability={:.2}d, salience={:.2}{})",
                mem.strength.stability,
                mem.salience,
                if is_anchor {
                    ", anchor:core read-only"
                } else {
                    ""
                }
            );
            candidates.push(ProactiveImpulse {
                id: format!("imp_fsrs_{}", mem.id.0),
                kind: "fsrs_at_risk".to_string(),
                memory_id: Some(mem.id.clone()),
                title,
                detail,
                priority: urgency.clamp(0.0, 1.0),
                created_at: now,
            });
        }
    }

    // 2. High-PE cognitive blind spots from recent `latent_state` telemetry.
    for rec in recent_latents {
        let Some(pe) = rec.pe_score else {
            continue;
        };
        if !pe.is_finite() || pe < BLINDSPOT_MIN_PE {
            continue;
        }
        let priority =
            (0.6 * pe.min(1.0) + 0.4 * rec.novelty_score.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        candidates.push(ProactiveImpulse {
            id: format!("imp_pe_{}", rec.memory_id.0),
            kind: "cognitive_blindspot".to_string(),
            memory_id: Some(rec.memory_id.clone()),
            title: format!("High-PE blind spot (PE={pe:.2}, quadrant={})", rec.quadrant),
            detail: format!(
                "novelty={:.3}, pe={pe:.3}, track={}",
                rec.novelty_score, rec.track_type
            ),
            priority,
            created_at: now,
        });
    }

    candidates.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| a.id.cmp(&b.id))
    });
    candidates.truncate(cap);
    candidates
}

/// Homeostatically tune `SurpriseGate` thresholds (`[0.15, 0.85]`) and `DeltaGateParams.alpha`
/// (`[0.85, 0.995]` via Anneal-verified `homeostatic_clamp_alpha_bp`) from recent latent states.
///
/// L5 `basal_floor` is passed by value for audit reporting only and is NEVER mutated.
#[must_use]
pub fn homeostatic_tune(
    gate: &mut SurpriseGate,
    params: &mut DeltaGateParams,
    recent_latents: &[LatentStateRecord],
    basal_floor: f32,
) -> HomeostaticTuneReport {
    let old_alpha = params.alpha;
    let old_novelty_threshold = gate.novelty_threshold();
    let old_pe_threshold = gate.pe_threshold();

    let mut novelties: Vec<f32> = recent_latents
        .iter()
        .map(|r| r.novelty_score)
        .filter(|v| v.is_finite())
        .collect();
    let mut pes: Vec<f32> = recent_latents
        .iter()
        .filter_map(|r| r.pe_score)
        .filter(|v| v.is_finite())
        .collect();

    if !novelties.is_empty() || !pes.is_empty() {
        let nov_q = quantile_70(&mut novelties).unwrap_or(old_novelty_threshold);
        let pe_q = quantile_70(&mut pes).unwrap_or(old_pe_threshold);
        gate.adapt_thresholds(nov_q, pe_q, 0.20);
    }

    let mean_pe = if pes.is_empty() {
        0.35
    } else {
        pes.iter().sum::<f32>() / (pes.len() as f32)
    };
    // Higher prediction error -> slightly faster decay (lower alpha) for adaptation;
    // lower prediction error -> higher alpha for retention, strictly clamped in [8500, 9950] bp.
    let target_alpha = (0.98 - 0.10 * mean_pe.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let raw_alpha_bp = (target_alpha * 10_000.0).round() as u32;
    let clamped_alpha_bp = homeostatic_clamp_alpha_bp(raw_alpha_bp);
    params.alpha = (clamped_alpha_bp as f32) / 10_000.0;

    HomeostaticTuneReport {
        old_alpha,
        new_alpha: params.alpha,
        old_novelty_threshold,
        new_novelty_threshold: gate.novelty_threshold(),
        old_pe_threshold,
        new_pe_threshold: gate.pe_threshold(),
        samples_analyzed: recent_latents.len(),
        basal_floor_untouched: basal_floor,
    }
}

fn quantile_70(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) * 70) / 100;
    vals.get(idx).copied()
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}
