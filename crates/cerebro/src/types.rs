#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Newtype IDs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentId(pub String);

impl MemoryId {
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }
}

impl AgentId {
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }
}

impl Default for MemoryId {
    fn default() -> Self {
        Self::new()
    }
}
impl Default for AgentId {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Core enums — mirrors types.py exactly
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryType {
    Episodic,
    Semantic,
    Procedural,
    Affective,
    Prospective,
    Schematic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkType {
    Temporal,
    Causal,
    Semantic,
    Affective,
    Contextual,
    Contradicts,
    Supports,
    DerivedFrom,
    PartOf,
}

impl LinkType {
    /// Spreading activation conductance weight per link type.
    /// Values mirror Python LINK_TYPE_WEIGHTS exactly.
    pub fn activation_weight(self) -> f32 {
        match self {
            Self::Causal => 0.9,
            Self::Semantic => 0.8,
            Self::Supports => 0.8,
            Self::PartOf => 0.8,
            Self::Contextual => 0.7,
            Self::DerivedFrom => 0.7,
            Self::Temporal => 0.6,
            Self::Affective => 0.5,
            Self::Contradicts => 0.3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLayer {
    Sensory,
    Working,
    LongTerm,
    Cortex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    Private,
    Shared,
    Thread,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmotionalValence {
    Positive,
    Negative,
    Neutral,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaType {
    Text,
    Image,
    Pdf,
    Audio,
    Video,
    Html,
    Csv,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DreamPhase {
    SwsReplay,
    PatternExtraction,
    SchemaFormation,
    SkillDistillation,
    Variation,
    SkillCompetition,
    EmotionalReprocessing,
    Pruning,
    RemRecombination,
}

// ---------------------------------------------------------------------------
// Visibility scoping — every SQL query and graph traversal carries this
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibilityScope {
    pub agent_id: Option<AgentId>,
    /// Restrict to `visibility='shared'` memories ONLY — the scope for
    /// federation / public surfaces (e.g. a mesh peer querying this node).
    /// Strictly NARROWER than `global()`: private and thread memories never
    /// match, whoever owns them.
    pub shared_only: bool,
    /// Explicit admin override allowing `Global` scope (`agent_id: None`) to
    /// read owned `Private` memories. Defaults to `false` so `global()` never
    /// leaks another agent's `Private` memory.
    pub include_private_global: bool,
    /// Optional active thread for `ForAgent` scope: when set, `Thread` memories
    /// matching `thread_id` are accessible in BOTH `can_access_in_thread` and
    /// `sql_filter`.
    pub thread_id: Option<String>,
}

impl VisibilityScope {
    /// Default global scope: sees `Shared`, `Thread`, and unowned `Private`
    /// rows, and NEVER leaks owned `Private` memories.
    pub fn global() -> Self {
        Self {
            agent_id: None,
            shared_only: false,
            include_private_global: false,
            thread_id: None,
        }
    }

    /// Explicit unrestricted admin scope (sees owned `Private` memories too).
    pub fn global_admin() -> Self {
        Self {
            agent_id: None,
            shared_only: false,
            include_private_global: true,
            thread_id: None,
        }
    }

    pub fn for_agent(id: AgentId) -> Self {
        Self {
            agent_id: Some(id),
            shared_only: false,
            include_private_global: false,
            thread_id: None,
        }
    }

    pub fn for_agent_in_thread(id: AgentId, thread_id: impl Into<String>) -> Self {
        Self {
            agent_id: Some(id),
            shared_only: false,
            include_private_global: false,
            thread_id: Some(thread_id.into()),
        }
    }

    /// The federation scope: only `visibility='shared'` memories are visible.
    pub fn shared_only() -> Self {
        Self {
            agent_id: None,
            shared_only: true,
            include_private_global: false,
            thread_id: None,
        }
    }

    /// Single-truth-table read-access predicate (without thread context).
    pub fn can_access(&self, visibility: Visibility, node_agent_id: Option<&AgentId>) -> bool {
        self.can_access_in_thread(visibility, node_agent_id, None)
    }

    /// Single-truth-table read-access predicate, 100% equivalent to `sql_filter()`.
    /// Delegates to the `cargo anneal`-verified kernel in `cerebro_math::visibility`.
    pub fn can_access_in_thread(
        &self,
        visibility: Visibility,
        node_agent_id: Option<&AgentId>,
        node_thread_id: Option<&str>,
    ) -> bool {
        use cerebro_math::visibility::{
            SCOPE_FOR_AGENT, SCOPE_GLOBAL, SCOPE_SHARED_ONLY, VIS_PRIVATE, VIS_SHARED, VIS_THREAD,
            can_access_truth_table,
        };
        let scope_kind = if self.shared_only {
            SCOPE_SHARED_ONLY
        } else if self.agent_id.is_some() {
            SCOPE_FOR_AGENT
        } else {
            SCOPE_GLOBAL
        };
        let vis_tag = match visibility {
            Visibility::Shared => VIS_SHARED,
            Visibility::Private => VIS_PRIVATE,
            Visibility::Thread => VIS_THREAD,
        };
        let owner_matches = match &self.agent_id {
            Some(caller) => node_agent_id == Some(caller),
            None => false,
        };
        let owner_is_none = node_agent_id.is_none();
        let thread_matches = self
            .thread_id
            .as_deref()
            .is_some_and(|tid| node_thread_id == Some(tid));
        can_access_truth_table(
            scope_kind,
            self.include_private_global,
            vis_tag,
            owner_matches,
            owner_is_none,
            thread_matches,
        )
    }

    /// Write-ownership check (`C-06` / `D5`): `shared_only` never writes,
    /// `global()` (`agent_id: None`) is unrestricted admin write scope, and
    /// `for_agent(caller)` may modify only rows owned by `caller`.
    /// Delegates to the `cargo anneal`-verified kernel in `cerebro_math::visibility`.
    pub fn can_write(&self, node_agent_id: Option<&AgentId>) -> bool {
        use cerebro_math::visibility::{
            SCOPE_FOR_AGENT, SCOPE_GLOBAL, SCOPE_SHARED_ONLY, can_write_truth_table,
        };
        let scope_kind = if self.shared_only {
            SCOPE_SHARED_ONLY
        } else if self.agent_id.is_some() {
            SCOPE_FOR_AGENT
        } else {
            SCOPE_GLOBAL
        };
        let owner_matches = match &self.agent_id {
            Some(caller) => node_agent_id == Some(caller),
            None => false,
        };
        can_write_truth_table(scope_kind, owner_matches)
    }

    /// Read-visibility SQL fragment — strictly equivalent to `can_access_in_thread()`.
    pub fn sql_filter(&self) -> (&'static str, Vec<String>) {
        if self.shared_only {
            return ("visibility='shared'", vec![]);
        }
        match (&self.agent_id, &self.thread_id) {
            (None, _) if self.include_private_global => ("1=1", vec![]),
            (None, _) => (
                "(visibility IN ('shared','thread') OR (visibility='private' AND agent_id IS NULL))",
                vec![],
            ),
            (Some(id), None) => (
                "(visibility='shared' OR (visibility IN ('private','thread') AND agent_id=?))",
                vec![id.0.clone()],
            ),
            (Some(id), Some(tid)) => (
                "(visibility='shared' OR (visibility IN ('private','thread') AND agent_id=?) OR (visibility='thread' AND thread_id=?))",
                vec![id.0.clone(), tid.clone()],
            ),
        }
    }

    /// Read-visibility SQL fragment inside an explicit `thread_id` query
    /// (`get_thread_memories`): `visibility='thread'` notes in that thread are
    /// readable alongside `shared` and the caller's own `private` notes.
    pub fn thread_sql_filter(&self) -> (&'static str, Vec<String>) {
        if self.shared_only {
            return ("visibility='shared'", vec![]);
        }
        match &self.agent_id {
            None if self.include_private_global => ("1=1", vec![]),
            None => (
                "(visibility IN ('shared','thread') OR (visibility='private' AND agent_id IS NULL))",
                vec![],
            ),
            Some(id) => (
                "(visibility IN ('shared','thread') OR (visibility='private' AND agent_id=?))",
                vec![id.0.clone()],
            ),
        }
    }

    /// Write-ownership SQL fragment (`C-06` / `D5`): an agent-scoped destructive
    /// or mutating statement touches ONLY rows owned by that `agent_id`.
    pub fn write_sql_filter(&self) -> (&'static str, Vec<String>) {
        if self.shared_only {
            return ("0=1", vec![]);
        }
        match &self.agent_id {
            None => ("1=1", vec![]),
            Some(id) => ("agent_id=?", vec![id.0.clone()]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn vis_str(v: Visibility) -> &'static str {
        match v {
            Visibility::Private => "private",
            Visibility::Shared => "shared",
            Visibility::Thread => "thread",
        }
    }

    fn sql_matches(
        conn: &rusqlite::Connection,
        scope: &VisibilityScope,
        vis: Visibility,
        owner: Option<&AgentId>,
        thread: Option<&str>,
    ) -> bool {
        let (clause, params) = scope.sql_filter();
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM (SELECT ?1 AS visibility, ?2 AS agent_id, ?3 AS thread_id) WHERE {clause})"
        );
        let mut bound: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::Text(vis_str(vis).to_string()),
            match owner {
                Some(a) => rusqlite::types::Value::Text(a.0.clone()),
                None => rusqlite::types::Value::Null,
            },
            match thread {
                Some(t) => rusqlite::types::Value::Text(t.to_string()),
                None => rusqlite::types::Value::Null,
            },
        ];
        for p in params {
            bound.push(rusqlite::types::Value::Text(p));
        }
        // Rewrite bare `?` placeholders in `clause` to positional `?4`, `?5`, ...
        let mut numbered = String::with_capacity(clause.len() + 8);
        let mut next_idx = 4usize;
        for ch in clause.chars() {
            if ch == '?' {
                numbered.push_str(&format!("?{next_idx}"));
                next_idx += 1;
            } else {
                numbered.push(ch);
            }
        }
        let query = format!(
            "SELECT EXISTS(SELECT 1 FROM (SELECT ?1 AS visibility, ?2 AS agent_id, ?3 AS thread_id) WHERE {numbered})"
        );
        let _ = sql;
        let matched: i64 = conn
            .query_row(&query, rusqlite::params_from_iter(bound), |r| r.get(0))
            .unwrap_or(0);
        matched == 1
    }

    fn arb_vis() -> impl Strategy<Value = Visibility> {
        prop_oneof![
            Just(Visibility::Private),
            Just(Visibility::Shared),
            Just(Visibility::Thread),
        ]
    }

    fn arb_opt_agent() -> impl Strategy<Value = Option<AgentId>> {
        prop_oneof![
            Just(None),
            Just(Some(AgentId("alice".into()))),
            Just(Some(AgentId("bob".into()))),
            Just(Some(AgentId("charlie".into()))),
        ]
    }

    fn arb_opt_thread() -> impl Strategy<Value = Option<String>> {
        prop_oneof![Just(None), Just(Some("t1".into())), Just(Some("t2".into())),]
    }

    fn arb_scope() -> impl Strategy<Value = VisibilityScope> {
        (
            arb_opt_agent(),
            any::<bool>(),
            any::<bool>(),
            arb_opt_thread(),
        )
            .prop_map(
                |(agent_id, shared_only, include_private_global, thread_id)| VisibilityScope {
                    agent_id,
                    shared_only,
                    include_private_global,
                    thread_id,
                },
            )
    }

    #[test]
    fn global_never_leaks_owned_private_unless_admin() {
        let alice = AgentId("alice".into());
        let global = VisibilityScope::global();
        assert!(!global.can_access(Visibility::Private, Some(&alice)));
        assert!(global.can_access(Visibility::Private, None));
        assert!(global.can_access(Visibility::Shared, Some(&alice)));
        assert!(global.can_access(Visibility::Thread, Some(&alice)));

        let admin = VisibilityScope::global_admin();
        assert!(admin.can_access(Visibility::Private, Some(&alice)));
    }

    #[test]
    fn for_agent_in_thread_includes_matching_thread_in_both_paths() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        let alice = AgentId("alice".into());
        let bob = AgentId("bob".into());
        let scope = VisibilityScope::for_agent_in_thread(alice.clone(), "t1");

        assert!(scope.can_access_in_thread(Visibility::Thread, Some(&bob), Some("t1")));
        assert!(sql_matches(
            &conn,
            &scope,
            Visibility::Thread,
            Some(&bob),
            Some("t1")
        ));

        assert!(!scope.can_access_in_thread(Visibility::Thread, Some(&bob), Some("t2")));
        assert!(!sql_matches(
            &conn,
            &scope,
            Visibility::Thread,
            Some(&bob),
            Some("t2")
        ));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1024))]
        #[test]
        fn can_access_and_sql_filter_are_100_percent_equivalent(
            scope in arb_scope(),
            vis in arb_vis(),
            owner in arb_opt_agent(),
            thread in arb_opt_thread(),
        ) {
            let conn = rusqlite::Connection::open_in_memory().unwrap();
            let rust_ok = scope.can_access_in_thread(vis, owner.as_ref(), thread.as_deref());
            let sql_ok = sql_matches(&conn, &scope, vis, owner.as_ref(), thread.as_deref());
            prop_assert_eq!(
                rust_ok,
                sql_ok,
                "mismatch for scope={:?} vis={:?} owner={:?} thread={:?}",
                scope,
                vis,
                owner,
                thread
            );
        }
    }
}
