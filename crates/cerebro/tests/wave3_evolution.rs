#![forbid(unsafe_code)]

use std::sync::Arc;

use cerebro::{
    config::{Config, HopeRuntimeMode},
    cortex::CerebroCortex,
    hope::{
        CMS_DEFAULT_GRAD_CLIP, CMS_DIM, CmsBlock, CmsChain, CmsChunkBuffer, DeltaGateParams,
        FastMatrixHandle, LATENT_DIM, LevelClock, MATRIX_LEN,
    },
    jepa::{
        ANCHOR_CORE_TAG, BranchStatus, HitlDecision, LatentProjector, ProjectorState,
        inward_associate,
    },
    storage::sqlite::LatentStateRecord,
    types::{MemoryId, MemoryType, VisibilityScope},
};
use chrono::{Duration, Utc};

fn test_config() -> Config {
    Config {
        db_path: ":memory:".into(),
        embed_model: String::new(),
        anthropic_key: None,
    }
}

fn unit_basis_128(idx: usize) -> [f32; LATENT_DIM] {
    let mut v = [0.0f32; LATENT_DIM];
    v[idx % LATENT_DIM] = 1.0;
    v
}

fn unit_basis_384(idx: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[idx % 384] = 1.0;
    v
}

#[tokio::test]
async fn wave3_fork_hitl_and_anchor_core_sovereignty() -> anyhow::Result<()> {
    let cortex = Arc::new(CerebroCortex::new(test_config()).await?);
    cortex.set_hope_mode(HopeRuntimeMode::Active);
    cortex.publish_projector(ProjectorState {
        projector: LatentProjector::new(42),
        embed_model_id: cortex.active_embed_model_id(),
        proj_version: 1,
        step_count: 10,
        ema_loss: 0.1,
    });

    // Seed fast_matrix with a real residual pattern.
    let key = unit_basis_128(3);
    let val = unit_basis_128(7);
    let norm = cortex
        .fast_matrix
        .update(&key, &val, DeltaGateParams::default())?;
    assert!(norm > 0.0);

    let scope = VisibilityScope::global_admin();
    let parent = cortex
        .remember_with_embedding(
            "Retry flaky network calls with exponential backoff and jitter",
            Some(MemoryType::Procedural),
            Some(vec!["ops".to_string()]),
            Some(0.75),
            scope.clone(),
            unit_basis_384(3),
        )
        .await?;

    let count_before = cortex
        .storage
        .read()
        .await
        .sqlite
        .list_memories_scoped(&scope, &cerebro::storage::ListFilter::default())
        .await?
        .len();
    let branches = cortex
        .fork_counterfactual(
            &parent.id,
            "Use bounded exponential backoff with circuit breaker",
            "Fail fast with immediate fallback cache read",
        )
        .await?;
    assert_eq!(branches.len(), 2);
    for b in &branches {
        assert_eq!(b.status, BranchStatus::Hypothesis);
        assert_eq!(b.parent_memory_id, parent.id);
        let ttl_days = (b.ttl_expires_at - b.created_at).num_days();
        assert_eq!(ttl_days, 7);
        assert!((0.0..=1.0).contains(&b.expected_value_score));
    }

    // Strict isolation: unadjudicated hypotheses must NOT enter formal `memories`.
    let count_after_fork = cortex
        .storage
        .read()
        .await
        .sqlite
        .list_memories_scoped(&scope, &cerebro::storage::ListFilter::default())
        .await?
        .len();
    assert_eq!(count_before, count_after_fork);

    let listed = cortex
        .list_forks(Some(BranchStatus::Hypothesis), 10)
        .await?;
    assert_eq!(listed.len(), 2);

    // HITL Approve promotes branch 0 into a formal memory.
    let approved = cortex
        .adjudicate_fork(
            &branches[0].branch_id,
            HitlDecision::Approve,
            false,
            scope.clone(),
        )
        .await?;
    assert_eq!(approved.branch.status, BranchStatus::Promoted);
    assert!(approved.promoted_memory_id.is_some());

    // HITL Reject permanently rejects branch 1; revival must fail closed.
    let rejected = cortex
        .adjudicate_fork(
            &branches[1].branch_id,
            HitlDecision::Reject,
            false,
            scope.clone(),
        )
        .await?;
    assert_eq!(rejected.branch.status, BranchStatus::RejectedByHitl);
    assert!(rejected.promoted_memory_id.is_none());
    assert!(
        cortex
            .adjudicate_fork(
                &branches[1].branch_id,
                HitlDecision::Approve,
                false,
                scope.clone(),
            )
            .await
            .is_err()
    );

    // Sovereignty guard: autonomous actor (is_sovereign_actor = false) CANNOT mutate `anchor:core`.
    let sovereign_node = cortex
        .remember_with_embedding(
            "Core identity axiom: never compromise user privacy or safety",
            Some(MemoryType::Semantic),
            Some(vec![ANCHOR_CORE_TAG.to_string()]),
            Some(0.95),
            scope.clone(),
            unit_basis_384(11),
        )
        .await?;
    let anchor_branches = cortex
        .fork_counterfactual(
            &sovereign_node.id,
            "Relax privacy guard for speed",
            "Keep strict privacy guard with audit trail",
        )
        .await?;
    let blocked = cortex
        .adjudicate_fork(
            &anchor_branches[0].branch_id,
            HitlDecision::Approve,
            false,
            scope.clone(),
        )
        .await;
    assert!(
        blocked.is_err(),
        "autonomous actor must be refused from mutating anchor:core"
    );

    // Sovereign actor (is_sovereign_actor = true) is permitted.
    let allowed = cortex
        .adjudicate_fork(
            &anchor_branches[1].branch_id,
            HitlDecision::Edit("Keep strict privacy guard with immutable audit log".to_string()),
            true,
            scope,
        )
        .await?;
    assert_eq!(allowed.branch.status, BranchStatus::Promoted);
    Ok(())
}

#[tokio::test]
async fn wave3_pam_inward_cross_domain_analogy_excludes_surface_neighbors() -> anyhow::Result<()> {
    let cortex = CerebroCortex::new(test_config()).await?;
    let vec_index = cortex.storage.read().await.sqlite.vec_index();

    // Target latent z_t = e_0, predicted z_hat_t = e_0 - e_1 => delta = Norm(z_t - z_hat_t) = e_1.
    let z_t = unit_basis_128(0);
    let mut z_hat_t = unit_basis_128(0);
    z_hat_t[1] = -1.0;

    // 5 surface semantic neighbors closely aligned with z_t (e_0).
    let mut surface_ids = Vec::new();
    for i in 0..5usize {
        let id = MemoryId(format!("surface_{i}"));
        vec_index.upsert(id.clone(), &unit_basis_384(i))?;
        let mut z = [0.0f32; LATENT_DIM];
        z[0] = 0.99;
        z[2 + i] = 0.05;
        vec_index.upsert_latent(&id, &z)?;
        surface_ids.push(id);
    }

    // 2 cross-domain analogy memories orthogonal to z_t (e_0) but aligned with delta (e_1).
    let analogy_a = MemoryId("analogy_a".to_string());
    let analogy_b = MemoryId("analogy_b".to_string());
    vec_index.upsert(analogy_a.clone(), &unit_basis_384(20))?;
    vec_index.upsert(analogy_b.clone(), &unit_basis_384(21))?;
    let mut za = [0.0f32; LATENT_DIM];
    za[1] = 0.98;
    za[10] = 0.10;
    let mut zb = [0.0f32; LATENT_DIM];
    zb[1] = 0.92;
    zb[11] = 0.25;
    vec_index.upsert_latent(&analogy_a, &za)?;
    vec_index.upsert_latent(&analogy_b, &zb)?;

    let hits = inward_associate(&z_t, &z_hat_t, &vec_index, &[], 3, |_| true)?;
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, analogy_a);
    assert_eq!(hits[1].0, analogy_b);
    for (id, _) in &hits {
        assert!(
            !surface_ids.contains(id),
            "PAM Inward must exclude top-5 surface semantic neighbors"
        );
    }
    Ok(())
}

#[test]
fn wave3_cms_forward_clip_parity_20_seeds_and_cjep_roundtrip() -> anyhow::Result<()> {
    // Verify 20 seeds of CmsBlock forward + delta-norm clipping against exact f64 reference
    // matching `nested_learning/src/nested_learning/cms.py` (`max_abs_error <= 1e-5`).
    for seed in 1u64..=20 {
        let mut block = CmsBlock::new_seeded(seed * 31, CMS_DEFAULT_GRAD_CLIP);
        // Amplify w2 so delta norm exceeds 1.0 and exercises training-mode norm clipping.
        for w in &mut block.w2 {
            *w *= 15.0;
        }
        let mut x = [0.0f32; CMS_DIM];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32 * 0.13 + seed as f32 * 0.37).sin()) * 0.8;
        }

        let out_train = block.forward(&x, true);
        let out_eval = block.forward(&x, false);

        // Compute f64 reference for `CMSBlock.forward(x)` in cms.py.
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / (CMS_DIM as f64);
        let var = x
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (CMS_DIM as f64);
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        let mut ln = [0.0f64; CMS_DIM];
        for i in 0..CMS_DIM {
            ln[i] = f64::from(block.ln_gamma[i]) * ((f64::from(x[i]) - mean) * inv_std)
                + f64::from(block.ln_beta[i]);
        }
        let mut h = [0.0f64; 256];
        for (r, h_slot) in h.iter_mut().enumerate() {
            let mut acc = f64::from(block.b1[r]);
            for (c, &ln_c) in ln.iter().enumerate() {
                acc += f64::from(block.w1[r * CMS_DIM + c]) * ln_c;
            }
            // Exact GELU via erf
            let z = acc * core::f64::consts::FRAC_1_SQRT_2;
            let sign = if z < 0.0 { -1.0 } else { 1.0 };
            let az = z.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * az);
            let poly = t
                * (0.254_829_592
                    + t * (-0.284_496_736
                        + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
            let erf_z = sign * (1.0 - poly * (-az * az).exp());
            *h_slot = 0.5 * acc * (1.0 + erf_z);
        }
        let mut delta = [0.0f64; CMS_DIM];
        let mut norm_sq = 0.0f64;
        for (r, d_slot) in delta.iter_mut().enumerate() {
            let mut acc = f64::from(block.b2[r]);
            for (c, &h_c) in h.iter().enumerate() {
                acc += f64::from(block.w2[r * 256 + c]) * h_c;
            }
            *d_slot = acc;
            norm_sq += acc * acc;
        }
        let norm = norm_sq.sqrt();
        let scale = (norm / f64::from(CMS_DEFAULT_GRAD_CLIP)).max(1.0);

        let mut train_delta_norm_sq = 0.0f64;
        for i in 0..CMS_DIM {
            let ref_eval = f64::from(x[i]) + delta[i];
            let ref_train = f64::from(x[i]) + delta[i] / scale;
            let err_eval = (f64::from(out_eval[i]) - ref_eval).abs();
            let err_train = (f64::from(out_train[i]) - ref_train).abs();
            assert!(
                err_eval <= 1e-5,
                "seed {seed} eval parity exceeded 1e-5: {err_eval}"
            );
            assert!(
                err_train <= 1e-5,
                "seed {seed} train+clip parity exceeded 1e-5: {err_train}"
            );
            let td = f64::from(out_train[i] - x[i]);
            train_delta_norm_sq += td * td;
        }
        assert!(
            train_delta_norm_sq.sqrt() <= 1.0 + 1e-5,
            "seed {seed} training delta norm must be clipped <= 1.0"
        );
    }

    // CJEP codec roundtrip + corruption guard.
    let chain = CmsChain::new_default_triad(777);
    let blob = chain.to_cjep_bytes();
    let restored = CmsChain::from_cjep_bytes(&blob)?;
    let probe = unit_basis_128(5);
    assert_eq!(
        chain.forward(&probe, false),
        restored.forward(&probe, false)
    );

    let mut corrupted = blob.clone();
    corrupted[40] ^= 0x55;
    assert!(CmsChain::from_cjep_bytes(&corrupted).is_err());

    // CmsChunkBuffer clock-gated drain.
    let mut clock = LevelClock::default_hope_triad();
    let mut buf = CmsChunkBuffer::new(2, 16);
    buf.push("fast", probe, probe);
    assert!(buf.drain_ready(&mut clock, "fast")?.is_none());
    buf.push("fast", probe, probe);
    let batch = buf.drain_ready(&mut clock, "fast")?;
    assert_eq!(batch.map(|b| b.len()), Some(2));
    Ok(())
}

#[tokio::test]
async fn wave3_dream_phase9_sleep_contraction_curiosity_and_homeostasis() -> anyhow::Result<()> {
    let cortex = Arc::new(CerebroCortex::new(test_config()).await?);
    let scope = VisibilityScope::global_admin();

    // 1. Seed fast_matrix with strong non-zero weights and momentum.
    let mut k = [0.0f32; LATENT_DIM];
    let mut v = [0.0f32; LATENT_DIM];
    k[0] = 1.0;
    v[1] = 2.0;
    v[2] = -1.5;
    for _ in 0..5 {
        cortex
            .fast_matrix
            .update(&k, &v, DeltaGateParams::default())?;
    }
    let before_snap = cortex.fast_matrix.snapshot();
    assert!(before_snap.energy_norm > 0.1);
    assert!(
        before_snap.momentum.iter().any(|&m| m.abs() > 1e-6),
        "momentum must be non-zero before sleep"
    );

    // 2. Insert a parent memory and two forks: one expired, one still active.
    let mem = cortex
        .remember(
            "Investigate latency spikes during concurrent WAL checkpoints",
            Some(MemoryType::Episodic),
            Some(vec!["perf".to_string()]),
            Some(0.80),
            scope.clone(),
        )
        .await?;

    let mut branches = cortex
        .fork_counterfactual(
            &mem.id,
            "Use passive WAL checkpoint",
            "Batch writes in 64-row chunks",
        )
        .await?;
    // Backdate branch 0 TTL to 1 hour ago so Dream Phase 9 expires it.
    branches[0].ttl_expires_at = Utc::now() - Duration::hours(1);
    cortex
        .storage
        .read()
        .await
        .sqlite
        .upsert_fork_branch(&branches[0])
        .await?;

    // 3. Run Dream Phase 9 sleep consolidation.
    let basal_before = cortex.l5_config.basal_floor;
    let sleep_report = cortex.run_hope_sleep(&scope).await?;
    assert!(sleep_report.patterns_extracted > 0);
    assert!(sleep_report.cms_levels_updated.contains(&"mid".to_string()));
    assert!(
        sleep_report
            .cms_levels_updated
            .contains(&"slow".to_string())
    );
    assert_eq!(sleep_report.expired_forks_purged, 1);
    let sleep_tune = sleep_report
        .homeostatic_tune
        .as_ref()
        .expect("Dream Phase 9 must automatically run homeostatic_tune");
    assert!((0.85..=0.995).contains(&sleep_tune.new_alpha));
    assert!((sleep_tune.basal_floor_untouched - basal_before).abs() < 1e-6);

    // Verify exact 0.25x contraction and zero momentum (slow NEVER pollutes fast readout!).
    let expected_after = 0.25 * sleep_report.fast_energy_before;
    assert!(
        (sleep_report.fast_energy_after - expected_after).abs() < 1e-3,
        "expected fast_energy_after ≈ {expected_after}, got {}",
        sleep_report.fast_energy_after
    );
    let after_snap = cortex.fast_matrix.snapshot();
    assert_eq!(after_snap.momentum.len(), MATRIX_LEN);
    assert!(
        after_snap.momentum.iter().all(|&m| m == 0.0),
        "sleep contraction must zero fast_matrix momentum so slow never pollutes fast readout"
    );

    let expired_branch = cortex
        .storage
        .read()
        .await
        .sqlite
        .get_fork_branch(&branches[0].branch_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("missing branch 0"))?;
    let active_branch = cortex
        .storage
        .read()
        .await
        .sqlite
        .get_fork_branch(&branches[1].branch_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("missing branch 1"))?;
    assert_eq!(expired_branch.status, BranchStatus::Expired);
    assert_eq!(active_branch.status, BranchStatus::Hypothesis);

    // 4. Test bounded curiosity scan (`<= 3` items) with high-PE latent states.
    for i in 0..5 {
        let m = cortex
            .remember(
                format!("High-surprise observation number {i} in autonomous system telemetry"),
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                scope.clone(),
            )
            .await?;
        let rec = LatentStateRecord {
            memory_id: m.id,
            proj_version: 1,
            vec_128: None,
            novelty_score: 0.85,
            pe_score: Some(0.90),
            quadrant: "familiar_surprise".to_string(),
            prev_mem_id: None,
            track_type: "turn_transition".to_string(),
            branch_status: "committed".to_string(),
            created_at: Utc::now(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .upsert_latent_state(&rec)
            .await?;
    }
    let impulses = cortex.scan_curiosity(&scope).await?;
    assert!(!impulses.is_empty());
    assert!(
        impulses.len() <= 3,
        "curiosity impulses must be bounded <= 3"
    );

    // 5. Homeostatic tuning clamps alpha in [0.85, 0.995] and never touches L5 basal_floor.
    let tune = cortex.homeostatic_tune_hope().await?;
    assert!((0.85..=0.995).contains(&tune.new_alpha));
    assert!((tune.basal_floor_untouched - basal_before).abs() < 1e-6);
    assert!((cortex.l5_config.basal_floor - basal_before).abs() < 1e-6);

    // 6. Telemetry JSON contract check.
    let tel = cortex.hope_telemetry().await?;
    assert!(tel.get("active_embed_profile_id").is_some());
    assert!(tel.get("clock").is_some());
    assert!(tel.get("fast_matrix").is_some());
    assert!(tel.get("quadrants").is_some());
    assert!(tel.get("l5").is_some());
    assert!(tel.get("proactive_impulses").is_some());

    // Keep FastMatrixHandle referenced so clippy/dead-code checks stay happy.
    let _fm_check = FastMatrixHandle::new("test".to_string(), 0);
    Ok(())
}

#[tokio::test]
async fn wave3_dream_variation_forks_and_profile_switch_resets_cms() -> anyhow::Result<()> {
    let cortex = Arc::new(CerebroCortex::new(test_config()).await?);
    let scope = VisibilityScope::global_admin();

    // 1. Seed a high-PE latent state so `dream::variation` automatically generates
    //    counterfactual `ForkBranch` hypotheses even without an LLM configured.
    let mem = cortex
        .remember_with_embedding(
            "Recover stalled distributed consensus worker without dropping in-flight leases",
            Some(MemoryType::Procedural),
            Some(vec!["ops".to_string()]),
            Some(0.65),
            scope.clone(),
            unit_basis_384(9),
        )
        .await?;
    let high_pe_rec = LatentStateRecord {
        memory_id: mem.id.clone(),
        proj_version: 1,
        vec_128: None,
        novelty_score: 0.80,
        pe_score: Some(0.92),
        quadrant: "familiar_surprise".to_string(),
        prev_mem_id: None,
        track_type: "action_outcome".to_string(),
        branch_status: "committed".to_string(),
        created_at: Utc::now(),
    };
    cortex
        .storage
        .read()
        .await
        .sqlite
        .upsert_latent_state(&high_pe_rec)
        .await?;

    let report = cortex
        .dream
        .run_cycle(scope.clone(), Arc::clone(&cortex), 0)
        .await?;
    assert!(report.success);
    let forks = cortex
        .list_forks(Some(BranchStatus::Hypothesis), 20)
        .await?;
    assert!(
        forks.iter().any(|b| b.parent_memory_id == mem.id),
        "dream::variation must auto-generate counterfactual ForkBranch hypotheses for high-PE candidates"
    );

    // 2. Train CMS fast block and buffer samples, then switch embedding profile (`none` Tier 0)
    //    with `force = true` and verify both `cms` and `cms_buffer` reset cleanly.
    let k = unit_basis_128(1);
    let v = unit_basis_128(4);
    cortex
        .cms
        .load()
        .train_level_batch("fast", &[(k, v)], 0.02)?;
    assert!(cortex.cms.load().snapshot().step_count > 0);
    {
        let mut buf = cortex.cms_buffer.lock().unwrap_or_else(|e| e.into_inner());
        buf.push("fast", k, v);
        assert_eq!(buf.len("fast"), 1);
    }

    let none_profile = cerebro::config::preset_embedding_profiles()
        .into_iter()
        .find(|p| p.id == "none")
        .ok_or_else(|| anyhow::anyhow!("missing tier-0 'none' embedding profile"))?;
    cortex
        .switch_embedding_profile_with_options(&none_profile, true)
        .await?;

    assert_eq!(
        cortex.cms.load().snapshot().step_count,
        0,
        "switch_embedding_profile must reset CMS chain to fresh step_count == 0"
    );
    let buf_len_after = cortex
        .cms_buffer
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len("fast");
    assert_eq!(
        buf_len_after, 0,
        "switch_embedding_profile must clear cms_buffer"
    );
    Ok(())
}
