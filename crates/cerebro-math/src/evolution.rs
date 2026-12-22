#![forbid(unsafe_code)]

//! Autonomous evolution safety & homeostatic invariants (basis-point fixed-point guards).
//!
//! Basis points (`10_000 bp = 1.0`):
//! - `HOMEOSTATIC_MIN_ALPHA_BP = 8_500` (`0.85`)
//! - `HOMEOSTATIC_MAX_ALPHA_BP = 9_950` (`0.995`)

pub const HOMEOSTATIC_MIN_ALPHA_BP: u32 = 8_500;
pub const HOMEOSTATIC_MAX_ALPHA_BP: u32 = 9_950;

/// Clamp the HOPE fast-matrix decay gate `alpha` (in basis points) into `[8500, 9950]`
/// (`[0.85, 0.995]`), preserving contraction stability under homeostatic self-tuning.
#[must_use]
pub const fn homeostatic_clamp_alpha_bp(alpha_bp: u32) -> u32 {
    if alpha_bp < HOMEOSTATIC_MIN_ALPHA_BP {
        HOMEOSTATIC_MIN_ALPHA_BP
    } else if alpha_bp > HOMEOSTATIC_MAX_ALPHA_BP {
        HOMEOSTATIC_MAX_ALPHA_BP
    } else {
        alpha_bp
    }
}

/// Sovereignty invariant: autonomous evolution (`is_sovereign_actor = false`) may NEVER
/// mutate an `anchor:core` node (`is_anchor_core = true`).
#[must_use]
pub const fn can_mutate_anchor_core(is_anchor_core: bool, is_sovereign_actor: bool) -> bool {
    !is_anchor_core || is_sovereign_actor
}
