#![forbid(unsafe_code)]

//! Fail-closed Shadow Gate promotion predicate in basis points.
//!
//! Promotes a shadow model to active iff:
//! 1. L5 hallucination regression has strictly zero false amplifications,
//! 2. Shadow effective rank does not regress (`shadow_rank_bp >= active_rank_bp`),
//! 3. Active prediction error is strictly positive (`active_pe_bp > 0`), and
//! 4. Shadow prediction error achieves at least 2% net reduction:
//!    `(shadow_pe_bp as u64) * 100 <= (active_pe_bp as u64) * 98`.

/// Fail-closed atomic promotion predicate for shadow-to-active model swap.
#[must_use]
pub const fn should_promote_shadow_bp(
    shadow_pe_bp: u32,
    active_pe_bp: u32,
    shadow_rank_bp: u32,
    active_rank_bp: u32,
    l5_false_amplifications: u32,
) -> bool {
    l5_false_amplifications == 0
        && shadow_rank_bp >= active_rank_bp
        && active_pe_bp > 0
        && (shadow_pe_bp as u64) * 100 <= (active_pe_bp as u64) * 98
}
