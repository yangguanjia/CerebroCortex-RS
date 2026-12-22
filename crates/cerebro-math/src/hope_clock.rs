#![forbid(unsafe_code)]

//! HOPE Novelty × Prediction-Error four-quadrant fixed-point classifier.
//!
//! Basis-point scale (`10_000 bp = 1.0`):
//! - `QUAD_TOPIC_SHIFT = 0`: high novelty (`novelty_bp >= nov_thresh_bp`) and high PE (`pe_bp >= pe_thresh_bp`)
//! - `QUAD_NOVEL_CONSISTENT = 1`: high novelty (`novelty_bp >= nov_thresh_bp`) and low PE (`pe_bp < pe_thresh_bp`)
//! - `QUAD_FAMILIAR_SURPRISE = 2`: low novelty (`novelty_bp < nov_thresh_bp`) and high PE (`pe_bp >= pe_thresh_bp`)
//! - `QUAD_REDUNDANT = 3`: low novelty (`novelty_bp < nov_thresh_bp`) and low PE (`pe_bp < pe_thresh_bp`)

pub const QUAD_TOPIC_SHIFT: u8 = 0;
pub const QUAD_NOVEL_CONSISTENT: u8 = 1;
pub const QUAD_FAMILIAR_SURPRISE: u8 = 2;
pub const QUAD_REDUNDANT: u8 = 3;

/// Exhaustive, mutually exclusive 4-quadrant classifier in basis points.
#[must_use]
pub const fn classify_quadrant_bp(
    novelty_bp: u32,
    pe_bp: u32,
    nov_thresh_bp: u32,
    pe_thresh_bp: u32,
) -> u8 {
    if novelty_bp >= nov_thresh_bp {
        if pe_bp >= pe_thresh_bp {
            QUAD_TOPIC_SHIFT
        } else {
            QUAD_NOVEL_CONSISTENT
        }
    } else if pe_bp >= pe_thresh_bp {
        QUAD_FAMILIAR_SURPRISE
    } else {
        QUAD_REDUNDANT
    }
}
