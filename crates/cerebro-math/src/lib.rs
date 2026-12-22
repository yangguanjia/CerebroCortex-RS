#![forbid(unsafe_code)]
#![no_std]

//! Zero-dependency Pure Safe Rust core verified by `cargo anneal verify`.
//!
//! Houses deterministic truth-table, fixed-point invariant, and pure math
//! kernels re-exported and invoked directly by `crates/cerebro`.

pub mod evolution;
pub mod fsrs;
pub mod hope_clock;
pub mod shadow_gate;
pub mod vec_ops;
pub mod visibility;
