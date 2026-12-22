#![forbid(unsafe_code)]

use cerebro::{
    CerebroCortex,
    config::Config,
    types::{LinkType, MemoryType, VisibilityScope},
};
use tempfile::TempDir;

async fn make_cortex() -> (CerebroCortex, TempDir) {
    let dir = TempDir::new().unwrap();
    let cfg = Config {
        db_path: dir.path().join("bitemporal_wave1.db"),
        anthropic_key: None,
        embed_model: String::new(),
    };
    let cortex = CerebroCortex::new(cfg).await.unwrap();
    (cortex, dir)
}

#[tokio::test]
async fn bitemporal_sovereign_supersede() {
    let (cortex, _dir) = make_cortex().await;
    let scope = VisibilityScope::global();

    // 1. Remember old sovereign fact with `source:` and `anchor:core` tags.
    let old = cortex
        .remember(
            "Muse primary launch target is alpha-datacenter-old-01 with legacy scheduler.",
            Some(MemoryType::Semantic),
            Some(vec![
                "anchor:core".to_string(),
                "source:MEMORY.md#launch-target".to_string(),
                "ephemeral:dropme".to_string(),
            ]),
            Some(0.9),
            scope.clone(),
        )
        .await
        .unwrap();

    assert!(old.valid_to.is_none());
    assert!(old.superseded_by.is_none());

    // 2. Sovereign supersede (`A > C`) with authoritative new fact.
    let new = cortex
        .sovereign_supersede(
            &old.id,
            "Muse primary launch target is beta-datacenter-new-02 with HOPE scheduler.".to_string(),
            Some("Human sovereign correction in MEMORY.md".to_string()),
            &scope,
        )
        .await
        .unwrap();

    assert_ne!(new.id, old.id);
    assert!(new.valid_to.is_none());
    assert!(new.superseded_by.is_none());
    assert!(
        new.tags.iter().any(|t| t == "anchor:core"),
        "must preserve anchor:core tag"
    );
    assert!(
        new.tags
            .iter()
            .any(|t| t == "source:MEMORY.md#launch-target"),
        "must preserve source: provenance tag"
    );

    // 3. Default `recall` MUST return ONLY the new fact (old fact invisible).
    let active_hits = cortex
        .recall("Muse primary launch target", 10, scope.clone())
        .await
        .unwrap();
    let active_ids: Vec<_> = active_hits.iter().map(|(n, _)| n.id.clone()).collect();
    assert!(
        active_ids.contains(&new.id),
        "default recall must contain new sovereign fact"
    );
    assert!(
        !active_ids.contains(&old.id),
        "default recall must hide superseded old fact"
    );

    // Default `recall_readonly` MUST also hide superseded old fact.
    let ro_hits = cortex
        .recall_readonly("Muse primary launch target", 10, scope.clone())
        .await
        .unwrap();
    assert!(
        ro_hits.iter().all(|(n, _, _)| n.id != old.id),
        "recall_readonly must hide superseded old fact"
    );

    // 4. Historical query (`include_superseded = true`) sees old fact with bi-temporal markers.
    let hist_hits = cortex
        .recall_with_history("Muse primary launch target", 10, scope.clone(), true)
        .await
        .unwrap();
    let old_hist = hist_hits
        .iter()
        .find(|(n, _)| n.id == old.id)
        .map(|(n, _)| n)
        .expect("historical recall must expose superseded old fact");
    assert!(
        old_hist.valid_to.is_some(),
        "superseded old fact must have valid_to stamped"
    );
    assert_eq!(
        old_hist.superseded_by.as_ref(),
        Some(&new.id),
        "superseded old fact must point to new_id"
    );

    // 5. Verify `Contradicts` link (`new -> old`, weight 1.0), `audit_log`, `latent_state`, and `clock_state`.
    let storage = cortex.storage.read().await;
    let links = storage.sqlite.list_links_from(&new.id).await.unwrap();
    assert!(
        links.iter().any(|l| {
            l.source_id == new.id
                && l.target_id == old.id
                && l.link_type == LinkType::Contradicts
                && (l.weight - 1.0).abs() < 1e-6
        }),
        "expected Contradicts link new_id -> old_id with weight 1.0, got {links:?}"
    );

    let audit_rows = storage
        .sqlite
        .query_audit(10, None, Some("sovereign_supersede"), None)
        .await
        .unwrap();
    assert!(
        audit_rows
            .iter()
            .any(|row| row["memory_id"].as_str() == Some(new.id.0.as_str())),
        "expected audit_log entry with action='sovereign_supersede' for new_id"
    );

    let latent_rows = storage.sqlite.list_recent_latent_states(10).await.unwrap();
    assert!(
        latent_rows.iter().any(|r| r.memory_id == old.id),
        "expected latent_state bypass row for initial remember"
    );
    assert!(
        latent_rows.iter().any(|r| r.memory_id == new.id),
        "expected latent_state bypass row for sovereign_supersede"
    );

    let clock_row = storage
        .sqlite
        .load_clock_state("__global__")
        .await
        .unwrap()
        .expect("clock_state must be persisted");
    let decoded_clock: cerebro::hope::LevelClock =
        serde_json::from_str(&clock_row.clock_json).unwrap();
    assert!(
        decoded_clock.step() >= 2,
        "expected LevelClock to have ticked at least twice, got {}",
        decoded_clock.step()
    );
}
