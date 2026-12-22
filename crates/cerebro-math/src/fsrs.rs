#![forbid(unsafe_code)]

//! FSRS bounded-stability invariants (basis-point fixed-point guards).
//!
//! Basis points (`100 bp = 1.0 day`):
//! - `FSRS_MIN_STABILITY_BP = 10` (`0.1` days)
//! - `FSRS_MAX_STABILITY_BP = 36_500` (`365.0` days)

pub const FSRS_MIN_STABILITY_BP: u32 = 10;
pub const FSRS_MAX_STABILITY_BP: u32 = 36_500;
pub const FSRS_MIN_DIFFICULTY: u32 = 1;
pub const FSRS_MAX_DIFFICULTY: u32 = 10;

/// Clamp a stability value (in basis points) into `[FSRS_MIN_STABILITY_BP, FSRS_MAX_STABILITY_BP]`.
#[must_use]
pub const fn clamp_stability_bp(raw_bp: u32) -> u32 {
    if raw_bp < FSRS_MIN_STABILITY_BP {
        FSRS_MIN_STABILITY_BP
    } else if raw_bp > FSRS_MAX_STABILITY_BP {
        FSRS_MAX_STABILITY_BP
    } else {
        raw_bp
    }
}

/// Clamp FSRS difficulty integer into `[1, 10]`.
#[must_use]
pub const fn clamp_difficulty_int(d: u32) -> u32 {
    if d < FSRS_MIN_DIFFICULTY {
        FSRS_MIN_DIFFICULTY
    } else if d > FSRS_MAX_DIFFICULTY {
        FSRS_MAX_DIFFICULTY
    } else {
        d
    }
}
