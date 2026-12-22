#![forbid(unsafe_code)]

use chrono::Utc;
use rusqlite::params;
use tempfile::TempDir;

use super::*;
use crate::{
    models::{AssociativeLink, MemoryNode},
    storage::vector::{VectorStore, vec_to_blob},
    types::{AgentId, LinkType, MemoryLayer, MemoryType, Visibility, VisibilityScope},
};

#[tokio::test]
async fn list_missing_embeddings_lists_only_live_vectorless_rows() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut old = MemoryNode::new("oldest, no vector", MemoryType::Semantic);
    old.created_at = Utc::now() - chrono::Duration::hours(2);
    old.updated_at = old.created_at;
    let newer = MemoryNode::new("newer, no vector", MemoryType::Semantic);
    let vectored = MemoryNode::new("has a vector", MemoryType::Semantic);
    let deleted = MemoryNode::new("deleted, no vector", MemoryType::Semantic);
    for n in [&old, &newer, &vectored, &deleted] {
        store.insert_memory(n).await.unwrap();
    }
    {
        let conn = store.conn.lock().await;
        conn.execute(
            "UPDATE memories SET embedding = X'00' WHERE id = ?1",
            params![vectored.id.0],
        )
        .unwrap();
    }
    store
        .delete_memory(&deleted.id, &VisibilityScope::global())
        .await
        .unwrap();

    let missing = store.list_missing_embeddings(10).await.unwrap();
    let ids: Vec<_> = missing.iter().map(|(id, _)| id.0.as_str()).collect();
    assert_eq!(
        ids,
        vec![old.id.0.as_str(), newer.id.0.as_str()],
        "live vector-less rows only, oldest first"
    );
    assert_eq!(missing[0].1, "oldest, no vector");
}

#[tokio::test]
async fn memory_health_reports_graph_fragmentation() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mk = |content: &str| MemoryNode::new(content, MemoryType::Semantic);
    let link = |a: &MemoryNode, b: &MemoryNode, traversed: bool| AssociativeLink {
        source_id: a.id.clone(),
        target_id: b.id.clone(),
        link_type: LinkType::Semantic,
        weight: 0.5,
        created_at: Utc::now(),
        last_traversed: traversed.then(Utc::now),
        traversal_count: i64::from(traversed) as u32,
    };

    let a0 = mk("main component anchor");
    let a1 = mk("main component middle");
    let a2 = mk("main component tail");
    let mut b0 = mk("island member private to bob");
    b0.agent_id = Some(AgentId("bob".into()));
    b0.visibility = Visibility::Private;
    let b1 = mk("island member shared");
    let iso = mk("all alone, no links at all");
    let dead = mk("soft-deleted endpoint");
    for m in [&a0, &a1, &a2, &b0, &b1, &iso, &dead] {
        store.insert_memory(m).await.unwrap();
    }
    store.insert_link(&link(&a0, &a1, true)).await.unwrap();
    store.insert_link(&link(&a1, &a2, false)).await.unwrap();
    store.insert_link(&link(&b0, &b1, false)).await.unwrap();
    store.insert_link(&link(&dead, &a0, false)).await.unwrap();
    store
        .delete_memory(&dead.id, &VisibilityScope::global())
        .await
        .unwrap();

    let health = store
        .memory_health(&VisibilityScope::global())
        .await
        .unwrap();
    let g = &health["graph"];
    assert_eq!(g["live_memories"], 6);
    assert_eq!(g["linked_memories"], 5);
    assert_eq!(g["isolated_memories"], 1);
    assert_eq!(g["live_links"], 3, "dead-endpoint link must not count");
    assert_eq!(g["never_traversed_links_pct"], 66.7);
    assert_eq!(g["components"], 2);
    assert_eq!(g["largest_component"], 3);
    assert_eq!(g["islands_truncated"], false);
    let islands = g["islands"].as_array().unwrap();
    assert_eq!(islands.len(), 1);
    assert_eq!(islands[0]["size"], 2);
    let members = islands[0]["members"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    let by_id_global = |id: &str| members.iter().find(|m| m["id"] == id).unwrap();
    assert!(
        by_id_global(b0.id.0.as_str()).get("preview").is_none(),
        "Global scope must not leak another agent's owned Private preview"
    );
    assert!(by_id_global(b1.id.0.as_str()).get("preview").is_some());

    let bob = VisibilityScope::for_agent(AgentId("bob".into()));
    let bob_scoped = store.memory_health(&bob).await.unwrap();
    let bob_members = bob_scoped["graph"]["islands"][0]["members"]
        .as_array()
        .unwrap();
    assert!(
        bob_members.iter().all(|m| m.get("preview").is_some()),
        "owning agent bob must see previews for both own private and shared island members"
    );

    let alice = VisibilityScope::for_agent(AgentId("alice".into()));
    let scoped = store.memory_health(&alice).await.unwrap();
    let members = scoped["graph"]["islands"][0]["members"].as_array().unwrap();
    let by_id = |id: &str| members.iter().find(|m| m["id"] == id).unwrap();
    assert!(
        by_id(b0.id.0.as_str()).get("preview").is_none(),
        "private member of another agent must not leak content"
    );
    assert!(by_id(b1.id.0.as_str()).get("preview").is_some());
}

#[tokio::test]
async fn close_stale_episodes_closes_only_old_open_ones() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();
    {
        let conn = store.conn.lock().await;
        let old = (Utc::now() - chrono::Duration::hours(48)).to_rfc3339();
        conn.execute(
            "INSERT INTO episodes (id, started_at, memory_ids, metadata) VALUES ('ep_old', ?1, '[]', 'null')",
            params![old],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO episodes (id, started_at, memory_ids, metadata) VALUES ('ep_new', ?1, '[]', 'null')",
            params![Utc::now().to_rfc3339()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO episodes (id, started_at, ended_at, memory_ids, metadata) VALUES ('ep_done', ?1, ?2, '[]', 'null')",
            params![old, Utc::now().to_rfc3339()],
        )
        .unwrap();
    }

    let n = store.close_stale_episodes(24).await.unwrap();
    assert_eq!(n, 1, "only the 48h-old open episode should be closed");

    let old = store.get_episode_raw("ep_old").await.unwrap().unwrap();
    assert!(!old["ended_at"].is_null(), "stale episode should be closed");
    let fresh = store.get_episode_raw("ep_new").await.unwrap().unwrap();
    assert!(fresh["ended_at"].is_null(), "fresh open episode stays open");
}

#[tokio::test]
async fn has_any_live_link_sees_both_directions_and_dead_endpoints() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let a = MemoryNode::new("source node", MemoryType::Semantic);
    let b = MemoryNode::new("target node", MemoryType::Semantic);
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();
    store
        .insert_link(&AssociativeLink {
            source_id: a.id.clone(),
            target_id: b.id.clone(),
            link_type: LinkType::Semantic,
            weight: 0.5,
            created_at: Utc::now(),
            last_traversed: None,
            traversal_count: 0,
        })
        .await
        .unwrap();

    assert!(store.has_any_live_link(&a.id).await.unwrap());
    assert!(store.has_any_live_link(&b.id).await.unwrap());

    store
        .delete_memory(&a.id, &VisibilityScope::global())
        .await
        .unwrap();
    assert!(!store.has_any_live_link(&b.id).await.unwrap());
}

#[tokio::test]
async fn link_reassertion_ratchets_instead_of_wiping() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();
    let a = MemoryNode::new("re-assert source", MemoryType::Semantic);
    let b = MemoryNode::new("re-assert target", MemoryType::Semantic);
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();

    let mk = |w: f32| AssociativeLink {
        source_id: a.id.clone(),
        target_id: b.id.clone(),
        link_type: LinkType::Semantic,
        weight: w,
        created_at: Utc::now(),
        last_traversed: None,
        traversal_count: 0,
    };
    store.insert_link(&mk(0.9)).await.unwrap();
    store.insert_link(&mk(0.2)).await.unwrap();

    let links = store.list_links_from(&a.id).await.unwrap();
    let l = links.iter().find(|l| l.target_id == b.id).unwrap();
    assert!((l.weight - 0.9).abs() < 1e-6);
    assert_eq!(l.traversal_count, 1);
    assert!(l.last_traversed.is_some());
}

/// Regression `C-01` + `H-04` (Wave 0 PureVecIndex): `PureVecIndex` hydrates from
/// `memories.embedding` on open, computes exact cosine similarity (`0.60`), evicts
/// on soft-delete, re-indexes on restore, and enforces read-only `read_conn`.
#[tokio::test]
async fn pure_vec_hydrates_cosine_and_evicts_on_soft_delete() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("pure_vec.db");

    // 1. Seed a DB with a live 384-dim embedding blob in `memories.embedding`.
    let node_id = {
        let store = SqliteStore::open(&db_path).await.unwrap();
        assert!(store.vec_available);
        let node = MemoryNode::new("cosine vector target", MemoryType::Semantic);
        store.insert_memory(&node).await.unwrap();
        let mut v = vec![0.0f32; 384];
        v[0] = 0.6;
        v[1] = 0.8; // unit vector with cos(query=[1,0,...]) == 0.60
        let blob = vec_to_blob(&v);
        {
            let conn = store.conn.lock().await;
            conn.execute(
                "UPDATE memories SET embedding = ?1 WHERE id = ?2",
                params![blob, node.id.0],
            )
            .unwrap();
        }
        node.id
    };

    // 2. Re-open: `PureVecIndex` must hydrate from `memories.embedding` automatically,
    //    and `read_conn` must reject writes (`PRAGMA query_only=ON`).
    let store = SqliteStore::open(&db_path).await.unwrap();
    assert!(store.vec_available);
    assert_eq!(store.vec_index().len(), 1);
    {
        let ro = store.read_conn.lock().await;
        assert!(
            ro.execute("DELETE FROM memories", []).is_err(),
            "read_conn must enforce PRAGMA query_only=ON"
        );
    }

    let vector = VectorStore::new(&store, "").await.unwrap();
    let mut query = vec![0.0f32; 384];
    query[0] = 1.0;
    let (scope_sql, scope_params) = VisibilityScope::global().sql_filter();
    let hits = vector
        .search_by_vector(&query, 5, scope_sql, &scope_params)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, node_id);
    assert!(
        (hits[0].1 - 0.60).abs() < 1e-4,
        "expected true cosine similarity 0.60, got {}",
        hits[0].1
    );

    // 3. Soft-delete must evict the vector from `PureVecIndex` (`H-04`), and
    //    `restore_memory` must re-index it back into `PureVecIndex`.
    assert!(
        store
            .delete_memory(&node_id, &VisibilityScope::global())
            .await
            .unwrap()
    );
    assert_eq!(
        store.vec_index().len(),
        0,
        "soft-delete must evict from PureVecIndex"
    );
    let empty_hits = vector
        .search_by_vector(&query, 5, scope_sql, &scope_params)
        .await
        .unwrap();
    assert!(empty_hits.is_empty());

    assert!(
        store
            .restore_memory(&node_id, &VisibilityScope::global())
            .await
            .unwrap()
    );
    assert_eq!(store.vec_index().len(), 1);
    let restored_hits = vector
        .search_by_vector(&query, 5, scope_sql, &scope_params)
        .await
        .unwrap();
    assert_eq!(restored_hits.len(), 1);
    assert!((restored_hits[0].1 - 0.60).abs() < 1e-4);
}

#[cfg(unix)]
#[tokio::test]
async fn sqlite_open_enforces_owner_only_0600_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new().unwrap();
    let sub = dir.path().join("vault");
    let db_path = sub.join("cerebro.db");
    let _store = SqliteStore::open(&db_path).await.unwrap();

    let dir_mode = std::fs::metadata(&sub).unwrap().permissions().mode() & 0o777;
    let db_mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700, "created data dir must be 0700");
    assert_eq!(db_mode, 0o600, "cerebro.db must be 0600");
}

/// Regression `C-06`: agent-scoped destructive calls must NOT touch another
/// agent's `Shared` memories or trash.
#[tokio::test]
async fn write_ownership_protects_other_agents_shared_memories_and_trash() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut alice_shared = MemoryNode::new("alice shared architecture note", MemoryType::Semantic);
    alice_shared.agent_id = Some(AgentId("alice".into()));
    alice_shared.visibility = Visibility::Shared;
    alice_shared.tags = vec!["rust_core".into(), "shared_tag".into()];
    store.insert_memory(&alice_shared).await.unwrap();

    let alice = VisibilityScope::for_agent(AgentId("alice".into()));
    let bob = VisibilityScope::for_agent(AgentId("bob".into()));

    // Bob CAN read Alice's shared memory...
    assert!(
        store
            .get_memory(&alice_shared.id, &bob)
            .await
            .unwrap()
            .is_some()
    );

    // ...but Bob CANNOT delete, bulk-delete, purge, or rewrite tags on Alice's shared memory!
    assert!(!store.delete_memory(&alice_shared.id, &bob).await.unwrap());
    assert!(
        store
            .bulk_delete(std::slice::from_ref(&alice_shared.id), &bob)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(!store.purge_memory(&alice_shared.id, &bob).await.unwrap());
    assert_eq!(
        store
            .delete_tag_everywhere("shared_tag", &bob)
            .await
            .unwrap(),
        0
    );
    assert_eq!(
        store
            .rename_tag_everywhere("rust_core", "hijacked", &bob)
            .await
            .unwrap(),
        0
    );

    // When Alice soft-deletes her own shared memory, Bob's `purge_all_deleted` leaves Alice's trash intact!
    assert!(store.delete_memory(&alice_shared.id, &alice).await.unwrap());
    assert_eq!(store.purge_all_deleted(&bob).await.unwrap(), 0);
    assert!(
        store
            .restore_memory(&alice_shared.id, &alice)
            .await
            .unwrap()
    );
}

/// Regression `H-06`: `list_prune_candidates` finds low-salience sensory targets
/// even when >1,050 higher-salience memories exist in the store.
#[tokio::test]
async fn list_prune_candidates_is_immune_to_high_salience_starvation() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let old_ts = Utc::now() - chrono::Duration::hours(72);
    let mut target = MemoryNode::new("stale low salience sensory crumb", MemoryType::Episodic);
    target.layer = MemoryLayer::Sensory;
    target.salience = 0.15;
    target.created_at = old_ts;
    target.updated_at = old_ts;
    store.insert_memory(&target).await.unwrap();

    {
        let mut conn = store.conn.lock().await;
        let tx = conn.transaction().unwrap();
        let now = Utc::now().to_rfc3339();
        for i in 0..1050 {
            tx.execute(
                "INSERT INTO memories (id, content, memory_type, layer, salience, tags, visibility, created_at, updated_at) \
                 VALUES (?1, ?2, 'semantic', 'long_term', 0.9, '[]', 'shared', ?3, ?3)",
                params![format!("hi_{i}"), format!("high salience memory {i}"), now],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }

    let cutoff = (Utc::now() - chrono::Duration::hours(48)).to_rfc3339();
    let cands = store
        .list_prune_candidates(&VisibilityScope::global(), &cutoff, 0.3, 100)
        .await
        .unwrap();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].id, target.id);
}

/// Regression `M-04` + `M-14` + `H-08` + `H-15`:
/// - `snake_case` tags and `metadata.concepts` match exact JSON array elements.
/// - `rename_tag_everywhere` deduplicates when merging into an already-present tag.
/// - `add_episode_step(..., None, ...)` auto-increments `step_index` and `episodes.consolidated` filters re-runs.
#[tokio::test]
async fn snake_case_json_matching_tag_merge_dedup_and_episode_watermark() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut a = MemoryNode::new("alpha node with snake_case", MemoryType::Semantic);
    a.tags = vec!["mesh_recall".into(), "ops".into(), "legacy_ops".into()];
    a.metadata = serde_json::json!({ "concepts": ["sqlite_vec", "cosine_sim"] });
    let mut b = MemoryNode::new("beta node decoy", MemoryType::Semantic);
    b.tags = vec!["meshXrecall".into()];
    b.metadata = serde_json::json!({ "other_field": "sqlite_vec", "concepts": ["unrelated"] });
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();

    let probe = MemoryId("probe".into());
    let tag_hits = store
        .find_by_any_tag(
            &probe,
            &["mesh_recall".into()],
            &VisibilityScope::global(),
            10,
        )
        .await
        .unwrap();
    assert_eq!(tag_hits.len(), 1);
    assert_eq!(tag_hits[0].0, a.id);

    let concept_hits = store
        .find_by_any_concept(
            &probe,
            &["sqlite_vec".into()],
            &VisibilityScope::global(),
            10,
        )
        .await
        .unwrap();
    assert_eq!(
        concept_hits.len(),
        1,
        "must not match other_field or wildcard '_'"
    );
    assert_eq!(concept_hits[0].0, a.id);

    // Merging `legacy_ops` into `ops` must deduplicate to `["mesh_recall", "ops"]`.
    store
        .rename_tag_everywhere("legacy_ops", "ops", &VisibilityScope::global())
        .await
        .unwrap();
    let a_after = store
        .get_memory(&a.id, &VisibilityScope::global())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(a_after.tags, vec!["mesh_recall", "ops"]);

    // Auto-incrementing episode steps + consolidated watermark.
    store
        .create_episode("ep_auto", Some("auto steps"), Some("FORGE"), None)
        .await
        .unwrap();
    let s0 = store
        .add_episode_step("ep_auto", None, "first", Some(&a.id.0))
        .await
        .unwrap();
    let s1 = store
        .add_episode_step("ep_auto", None, "second", Some(&b.id.0))
        .await
        .unwrap();
    assert_eq!((s0, s1), (0, 1));

    // Still open -> not yet in unconsolidated closed queue.
    assert!(
        store
            .list_unconsolidated_episodes(Some("FORGE"), 10)
            .await
            .unwrap()
            .is_empty()
    );

    // Closed -> appears once, then disappears after `mark_episodes_consolidated`.
    store.end_episode("ep_auto", Some("done")).await.unwrap();
    let pending = store
        .list_unconsolidated_episodes(Some("FORGE"), 10)
        .await
        .unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(
        store
            .mark_episodes_consolidated(&["ep_auto".to_string()])
            .await
            .unwrap(),
        1
    );
    assert!(
        store
            .list_unconsolidated_episodes(Some("FORGE"), 10)
            .await
            .unwrap()
            .is_empty()
    );
}
