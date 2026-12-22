#![forbid(unsafe_code)]

//! Counterfactual short-hop latent rollout (`Fork-JEPA`), 128d `PAM Inward`
//! cross-domain analogy search, and Human-in-the-Loop (HITL) adjudication.
//!
//! Safety invariants:
//! - Short-hop rollout is strictly bounded to `ROLLOUT_HORIZON = 3` steps.
//! - Unadjudicated branches carry `BranchStatus::Hypothesis` and a 7-day TTL,
//!   remaining isolated from formal `memories` until explicitly promoted.
//! - Autonomous evolution may NEVER mutate `anchor:core` nodes (enforced by
//!   Anneal-verified `cerebro_math::evolution::can_mutate_anchor_core`).

use std::collections::HashSet;

use cerebro_math::evolution::can_mutate_anchor_core;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    error::{CerebroError, CerebroResult},
    hope::{FastMatrixHandle, LATENT_DIM},
    jepa::{
        codec::fnv1a_32,
        math_ops::{dot_f32_8x, l2_normalize_in_place},
    },
    storage::vec_index::PureVecIndex,
    types::MemoryId,
};

pub const HISTORY_SIZE: usize = 3;
pub const ROLLOUT_HORIZON: usize = 3;
pub const DEFAULT_FORK_TTL_DAYS: i64 = 7;
pub const ANCHOR_CORE_TAG: &str = "anchor:core";
const SURFACE_EXCLUSION_K: usize = 5;

/// Lifecycle state of a counterfactual `ForkBranch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchStatus {
    Hypothesis,
    Promoted,
    Expired,
    RejectedByHitl,
}

impl BranchStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hypothesis => "hypothesis",
            Self::Promoted => "promoted",
            Self::Expired => "expired",
            Self::RejectedByHitl => "rejected_by_hitl",
        }
    }

    #[must_use]
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "promoted" => Self::Promoted,
            "expired" => Self::Expired,
            "rejected_by_hitl" => Self::RejectedByHitl,
            _ => Self::Hypothesis,
        }
    }
}

/// Human-in-the-Loop adjudication action for a counterfactual branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitlDecision {
    Approve,
    Reject,
    Edit(String),
}

/// A single 3-step counterfactual latent rollout branch isolated from long-term memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkBranch {
    pub branch_id: String,
    pub parent_memory_id: MemoryId,
    pub condition_label: String,
    #[serde(with = "serde_vec128")]
    pub predicted_z128: [f32; LATENT_DIM],
    pub expected_value_score: f32,
    pub status: BranchStatus,
    pub created_at: DateTime<Utc>,
    pub ttl_expires_at: DateTime<Utc>,
}

/// Result returned after HITL adjudication of a `ForkBranch`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdjudicateOutcome {
    pub branch: ForkBranch,
    pub promoted_memory_id: Option<MemoryId>,
}

/// Cross-domain analogy hit returned by 128d `PAM Inward` association.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InwardAnalogyHit {
    pub memory_id: MemoryId,
    pub score: f32,
    pub content: String,
    pub tags: Vec<String>,
}

/// Perform a bounded 3-step short-hop counterfactual rollout from `z0` along two
/// mutually distinct condition labels `condition_a` and `condition_b`.
///
/// Produces 2 `Hypothesis` branches with a 7-day TTL, strictly isolated from formal memory.
pub fn rollout_counterfactual(
    parent_memory_id: &MemoryId,
    z0: &[f32; LATENT_DIM],
    fast_matrix: &FastMatrixHandle,
    condition_a: &str,
    condition_b: &str,
    now: DateTime<Utc>,
) -> CerebroResult<Vec<ForkBranch>> {
    let mut base = *z0;
    l2_normalize_in_place(&mut base, 1e-6)?;

    let label_a = sanitize_condition(condition_a, "branch_a");
    let label_b = sanitize_condition(condition_b, "branch_b");
    let u_a = condition_unit_vector(&label_a, 0xA11C_E001);
    let mut u_b = condition_unit_vector(&label_b, 0xB22D_F002);

    // Gram-Schmidt orthogonalize u_b against u_a so the two branches genuinely diverge.
    let proj = dot_f32_8x(&u_b, &u_a);
    for i in 0..LATENT_DIM {
        u_b[i] -= proj * u_a[i];
    }
    if l2_normalize_in_place(&mut u_b, 1e-6).is_err() {
        for i in 0..LATENT_DIM {
            u_b[i] = -u_a[i];
        }
    }

    let ttl_expires_at = now + Duration::days(DEFAULT_FORK_TTL_DAYS);
    let branch_a = rollout_single(
        parent_memory_id,
        &base,
        &u_a,
        &label_a,
        fast_matrix,
        now,
        ttl_expires_at,
    )?;
    let branch_b = rollout_single(
        parent_memory_id,
        &base,
        &u_b,
        &label_b,
        fast_matrix,
        now,
        ttl_expires_at,
    )?;

    Ok(vec![branch_a, branch_b])
}

fn rollout_single(
    parent_memory_id: &MemoryId,
    z0: &[f32; LATENT_DIM],
    u_cond: &[f32; LATENT_DIM],
    label: &str,
    fast_matrix: &FastMatrixHandle,
    now: DateTime<Utc>,
    ttl_expires_at: DateTime<Utc>,
) -> CerebroResult<ForkBranch> {
    let mut z = *z0;
    let mut residual_energy_sum = 0.0f32;

    for _hop in 0..ROLLOUT_HORIZON {
        let delta = fast_matrix.predict(&z);
        let delta_norm = dot_f32_8x(&delta, &delta).sqrt();
        residual_energy_sum += delta_norm.min(2.0);
        for i in 0..LATENT_DIM {
            z[i] = z[i] + 0.35 * delta[i] + 0.18 * u_cond[i];
        }
        l2_normalize_in_place(&mut z, 1e-6)?;
    }

    // Expected value balances coherence with parent (not random noise) and informative novelty.
    let coherence = dot_f32_8x(z0, &z).clamp(-1.0, 1.0);
    let novelty_term = (1.0 - coherence.abs()).clamp(0.0, 1.0);
    let energy_term = (residual_energy_sum / (ROLLOUT_HORIZON as f32 * 2.0)).clamp(0.0, 1.0);
    let expected_value_score =
        (0.45 * ((coherence + 1.0) * 0.5) + 0.30 * novelty_term + 0.25 * energy_term)
            .clamp(0.0, 1.0);

    let branch_id = format!("fork_{}", uuid::Uuid::new_v4().simple());
    Ok(ForkBranch {
        branch_id,
        parent_memory_id: parent_memory_id.clone(),
        condition_label: label.to_string(),
        predicted_z128: z,
        expected_value_score,
        status: BranchStatus::Hypothesis,
        created_at: now,
        ttl_expires_at,
    })
}

/// 128d `PAM Inward` cross-domain analogy search:
/// queries `PureVecIndex::search_latent_topk` along `Norm(z_t - z_hat_t)` while excluding
/// the top-5 surface semantic neighbors of `z_t` (plus any explicit `exclude_ids`).
pub fn inward_associate(
    z_t: &[f32; LATENT_DIM],
    z_hat_t: &[f32; LATENT_DIM],
    vec_index: &PureVecIndex,
    exclude_ids: &[MemoryId],
    top_k: usize,
    allow: impl Fn(&MemoryId) -> bool,
) -> CerebroResult<Vec<(MemoryId, f32)>> {
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let mut delta = [0.0f32; LATENT_DIM];
    for i in 0..LATENT_DIM {
        let d = z_t[i] - z_hat_t[i];
        if !d.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        delta[i] = d;
    }
    if l2_normalize_in_place(&mut delta, 1e-6).is_err() {
        return Ok(Vec::new());
    }

    let mut excluded: HashSet<MemoryId> = exclude_ids.iter().cloned().collect();
    if let Ok(surface_neighbors) = vec_index.search_latent_topk(z_t, SURFACE_EXCLUSION_K, &allow) {
        for (id, _) in surface_neighbors {
            excluded.insert(id);
        }
    }

    vec_index.search_latent_topk(&delta, top_k, |id| !excluded.contains(id) && allow(id))
}

/// Apply a HITL decision to a counterfactual `ForkBranch`.
///
/// Strictly enforces `cerebro_math::evolution::can_mutate_anchor_core` so autonomous
/// evolution (`is_sovereign_actor = false`) can never mutate an `anchor:core` node.
/// Returns `Ok(Some(promoted_label))` on `Approve`/`Edit`, or `Ok(None)` on `Reject`.
pub fn adjudicate_branch(
    branch: &mut ForkBranch,
    decision: &HitlDecision,
    parent_tags: &[String],
    is_sovereign_actor: bool,
) -> CerebroResult<Option<String>> {
    let is_anchor_core = parent_tags.iter().any(|t| t == ANCHOR_CORE_TAG);
    if !can_mutate_anchor_core(is_anchor_core, is_sovereign_actor) {
        return Err(CerebroError::InvalidState(
            "refusing autonomous mutation of anchor:core sovereign node".to_string(),
        ));
    }
    match branch.status {
        BranchStatus::RejectedByHitl => {
            return Err(CerebroError::InvalidState(format!(
                "fork branch {} was permanently rejected by HITL and cannot be revived",
                branch.branch_id
            )));
        }
        BranchStatus::Expired => {
            return Err(CerebroError::InvalidState(format!(
                "fork branch {} has expired past its 7-day TTL",
                branch.branch_id
            )));
        }
        BranchStatus::Promoted => {
            return Err(CerebroError::InvalidState(format!(
                "fork branch {} is already promoted",
                branch.branch_id
            )));
        }
        BranchStatus::Hypothesis => {}
    }

    match decision {
        HitlDecision::Approve => {
            branch.status = BranchStatus::Promoted;
            Ok(Some(branch.condition_label.clone()))
        }
        HitlDecision::Edit(edited) => {
            let trimmed = edited.trim();
            if trimmed.is_empty() {
                return Err(CerebroError::InvalidState(
                    "edited HITL content must not be empty".to_string(),
                ));
            }
            branch.condition_label = trimmed.to_string();
            branch.status = BranchStatus::Promoted;
            Ok(Some(branch.condition_label.clone()))
        }
        HitlDecision::Reject => {
            branch.status = BranchStatus::RejectedByHitl;
            Ok(None)
        }
    }
}

fn sanitize_condition(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn condition_unit_vector(label: &str, salt: u32) -> [f32; LATENT_DIM] {
    let mut state = fnv1a_32(label.as_bytes()) ^ salt;
    if state == 0 {
        state = salt | 1;
    }
    let mut out = [0.0f32; LATENT_DIM];
    for slot in &mut out {
        // Deterministic xorshift32 in [-1.0, 1.0].
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let unit = (state as f32) / (u32::MAX as f32);
        *slot = unit * 2.0 - 1.0;
    }
    let _ = l2_normalize_in_place(&mut out, 1e-6);
    out
}

mod serde_vec128 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    use crate::hope::LATENT_DIM;

    pub fn serialize<S>(v: &[f32; LATENT_DIM], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        v.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[f32; LATENT_DIM], D::Error>
    where
        D: Deserializer<'de>,
    {
        let vec = Vec::<f32>::deserialize(deserializer)?;
        if vec.len() != LATENT_DIM {
            return Err(D::Error::custom(format!(
                "expected {LATENT_DIM} floats for predicted_z128, got {}",
                vec.len()
            )));
        }
        let mut arr = [0.0f32; LATENT_DIM];
        arr.copy_from_slice(&vec);
        Ok(arr)
    }
}
