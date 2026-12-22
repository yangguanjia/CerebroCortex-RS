//! Machine-generated Slint UI bindings thin shell (`cerebro-ui-bindings`).
//!
//! Zero handwritten logic lives in this crate. Upstream `slint-build` macros
//! emit `#[allow(unsafe_code)]` for Slint's internal VTable layout, which
//! conflicts with crate-root `#![forbid(unsafe_code)]` (E0453). Isolating
//! `slint::include_modules!()` here keeps 100% of handwritten code in
//! `ui-slint` and all core crates under `#![forbid(unsafe_code)]`.
//! Tracked as an `assumed` third-party UI binding leaf in `anneal-boundary-audit`.

slint::include_modules!();
