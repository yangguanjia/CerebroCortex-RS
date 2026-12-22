#![forbid(unsafe_code)]

//! Single-truth-table visibility access & write-ownership kernels.
//!
//! Written as pure expression-based `match` trees (no early `return` / `never`
//! locals) so `cargo anneal verify` (`Anneal.AiPcc`) discharges exhaustive
//! safety and non-leakage theorems directly over captured MIR.

/// Caller scope: global (sees Shared, Thread, unowned Private; owned Private only if admin).
pub const SCOPE_GLOBAL: u8 = 0;
/// Caller scope: specific agent (sees Shared, own Private, own/matching Thread).
pub const SCOPE_FOR_AGENT: u8 = 1;
/// Caller scope: federation read-only (sees Shared only, never writes).
pub const SCOPE_SHARED_ONLY: u8 = 2;

/// Memory visibility: shared across all agents.
pub const VIS_SHARED: u8 = 0;
/// Memory visibility: private to owning agent.
pub const VIS_PRIVATE: u8 = 1;
/// Memory visibility: scoped to a conversation thread.
pub const VIS_THREAD: u8 = 2;

/// Single-truth-table read-access decision kernel.
///
/// Mirrors `VisibilityScope::can_access_in_thread` and `sql_filter()` 1:1.
/// Unknown scope/visibility tags fail closed (`false`).
#[must_use]
pub const fn can_access_truth_table(
    scope_kind: u8,
    include_private_global: bool,
    visibility: u8,
    owner_matches: bool,
    owner_is_none: bool,
    thread_matches: bool,
) -> bool {
    match scope_kind {
        SCOPE_SHARED_ONLY => visibility == VIS_SHARED,
        SCOPE_GLOBAL => match visibility {
            VIS_SHARED | VIS_THREAD => true,
            VIS_PRIVATE => include_private_global || owner_is_none,
            _ => false,
        },
        SCOPE_FOR_AGENT => match visibility {
            VIS_SHARED => true,
            VIS_PRIVATE => owner_matches,
            VIS_THREAD => owner_matches || thread_matches,
            _ => false,
        },
        _ => false,
    }
}

/// Write-ownership decision kernel (`C-06` / `D5`).
///
/// - `SCOPE_SHARED_ONLY` never writes (`false`).
/// - `SCOPE_GLOBAL` is unrestricted admin write scope (`true`).
/// - `SCOPE_FOR_AGENT` may write iff `owner_matches`.
/// - Unknown scope tags fail closed (`false`).
#[must_use]
pub const fn can_write_truth_table(scope_kind: u8, owner_matches: bool) -> bool {
    match scope_kind {
        SCOPE_GLOBAL => true,
        SCOPE_FOR_AGENT => owner_matches,
        _ => false,
    }
}
