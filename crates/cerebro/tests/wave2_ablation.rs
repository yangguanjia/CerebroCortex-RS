#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use cerebro::{
    config::{Config, EMBEDDING_DIM, HopeRuntimeMode, JepaConfig, L5Config},
    cortex::CerebroCortex,
    engines::dream::{evaluate_and_promote_shadow, train_two_stage_with_shadow_gate},
    hope::{DeltaGateParams, LATENT_DIM},
    jepa::{
        LatentProjector, MODEL_KEY_PROJECTOR, MODEL_KEY_PROJECTOR_SHADOW, MicroJepaPredictor,
        PROJECTOR_IN_DIM, ProjectorState, train_projector_epochs,
    },
    storage::vec_index::PureVecIndex,
    types::{AgentId, MemoryId, MemoryType, VisibilityScope},
};
use rand::{Rng, SeedableRng, rngs::StdRng};

fn make_unit_384(rng: &mut StdRng) -> [f32; PROJECTOR_IN_DIM] {
    let mut v = [0.0f32; PROJECTOR_IN_DIM];
    let mut norm_sq = 0.0f64;
    for slot in &mut v {
        let x: f32 = rng.gen_range(-1.0..1.0);
        *slot = x;
        norm_sq += f64::from(x) * f64::from(x);
    }
    let inv = 1.0 / (norm_sq.sqrt() as f32).max(1e-6);
    for slot in &mut v {
        *slot *= inv;
    }
    v
}

fn blend_unit_384(a: &[f32; 384], b: &[f32; 384], alpha: f32) -> [f32; 384] {
    let mut out = [0.0f32; 384];
    let mut norm_sq = 0.0f64;
    for i in 0..384 {
        let val = (1.0 - alpha) * a[i] + alpha * b[i];
        out[i] = val;
        norm_sq += f64::from(val) * f64::from(val);
    }
    let inv = 1.0 / (norm_sq.sqrt() as f32).max(1e-6);
    for slot in &mut out {
        *slot *= inv;
    }
    out
}

async fn make_test_cortex(dir: &tempfile::TempDir) -> Result<Arc<CerebroCortex>> {
    let cfg = Config {
        db_path: dir.path().join("wave2_ablation.db"),
        anthropic_key: None,
        embed_model: String::new(), // Nano/offline mode — deterministic caller-supplied embeddings
    };
    let jepa_cfg = JepaConfig {
        enabled: true,
        min_steps: 4,
        recall_seeds_per_head: 2,
        surprise_gain: 0.18,
        offline_rem: false,
        embed_model_id: "fts5".to_string(),
    };
    let l5_cfg = L5Config {
        enabled: true,
        apical_gain: 0.30,
        basal_floor: 0.22,
        ..L5Config::default()
    };
    Ok(Arc::new(
        CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, l5_cfg).await?,
    ))
}

/// (a) `Bypass` produces bit-identical scores to baseline; `Shadow` records PE telemetry
/// without altering recall ranking.
#[tokio::test]
async fn wave2_bypass_is_bit_identical_and_shadow_is_non_invasive() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cortex = make_test_cortex(&dir).await?;
    let scope = VisibilityScope::for_agent(AgentId("agent_ablation".into()));
    let mut rng = StdRng::seed_from_u64(202601);

    let corpus = [
        "用户偏好在 Rust 项目中严格使用纯 Safe Rust 并禁用 unsafe 代码",
        "部署流程要求所有 Cargo 命令强制携带 -j 3 以保护 6 核 16G 宿主机",
        "CerebroCortex-RS uses PureVecIndex with ArcSwap for wait-free cosine search",
        "Shadow Gate requires at least 2% prediction error reduction and zero L5 regressions",
        "用户昨天决定把主工作站迁移到深圳南山区并启用本地 WAL 定时备份",
    ];
    let mut embs = Vec::new();
    for text in &corpus {
        let e = make_unit_384(&mut rng);
        embs.push(e);
        cortex
            .remember_with_embedding(
                *text,
                Some(MemoryType::Semantic),
                Some(vec!["wave2".into()]),
                Some(0.75),
                scope.clone(),
                e.to_vec(),
            )
            .await?;
    }

    let query_vec = blend_unit_384(&embs[0], &embs[4], 0.35);

    // Clone the SQLite DB (including WAL/SHM sidecars) into 3 fresh instances so baseline,
    // Bypass-with-projector, and Shadow evaluate with identical DB + TrajectoryBuffer state.
    let db_src = dir.path().join("wave2_ablation.db");
    let db_base = dir.path().join("wave2_base_clone.db");
    let db_bypass = dir.path().join("wave2_bypass_clone.db");
    let db_shadow = dir.path().join("wave2_shadow_clone.db");
    for dst in [&db_base, &db_bypass, &db_shadow] {
        std::fs::copy(&db_src, dst)?;
        for suffix in ["-wal", "-shm"] {
            let src_side = std::path::PathBuf::from(format!("{}{suffix}", db_src.display()));
            if src_side.exists() {
                let dst_side = std::path::PathBuf::from(format!("{}{suffix}", dst.display()));
                std::fs::copy(&src_side, &dst_side)?;
            }
        }
    }

    let open_clone = |path: std::path::PathBuf| async move {
        let cfg = Config {
            db_path: path,
            anthropic_key: None,
            embed_model: String::new(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 4,
            recall_seeds_per_head: 2,
            surprise_gain: 0.18,
            offline_rem: false,
            embed_model_id: "fts5".to_string(),
        };
        let l5_cfg = L5Config {
            enabled: true,
            apical_gain: 0.30,
            basal_floor: 0.22,
            ..L5Config::default()
        };
        CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, l5_cfg).await
    };

    // 1. Baseline in Bypass mode BEFORE projector or fast_matrix is populated.
    let cortex_base = open_clone(db_base).await?;
    cortex_base.set_hope_mode(HopeRuntimeMode::Bypass);
    let (baseline_hits, _) = cortex_base
        .recall_with_embedding("Rust Safe 偏好", Some(&query_vec), 5, scope.clone())
        .await?;
    assert!(!baseline_hits.is_empty());

    // 2. Train projector + fast_matrix once.
    let mut proj = LatentProjector::new(42);
    let _ = train_projector_epochs(&mut proj, &embs, 3, 3e-3, 1e-4, 0.05, 4, 32, 42)?;
    let s0 = proj.forward(&embs[0])?;
    let s4 = proj.forward(&embs[4])?;
    let mut delta = [0.0f32; LATENT_DIM];
    for i in 0..LATENT_DIM {
        delta[i] = s4[i] - s0[i];
    }

    // 3. Bypass mode MUST remain bit-identical even with projector + fast_matrix + 128d latents loaded.
    let cortex_byp = open_clone(db_bypass).await?;
    cortex_byp.publish_projector(ProjectorState {
        projector: proj.clone(),
        embed_model_id: cortex_byp.active_embed_model_id(),
        proj_version: 1,
        step_count: 3,
        ema_loss: 0.1,
    });
    cortex_byp
        .fast_matrix
        .update(&s0, &delta, DeltaGateParams::default())?;
    {
        let storage = cortex_byp.storage.read().await;
        let latents: Vec<(MemoryId, [f32; LATENT_DIM])> = baseline_hits
            .iter()
            .enumerate()
            .filter_map(|(i, (node, _))| {
                embs.get(i)
                    .and_then(|e| proj.forward(e).ok())
                    .map(|z| (node.id.clone(), z))
            })
            .collect();
        storage.sqlite.vec_index().hydrate_latents(latents);
    }
    cortex_byp.set_hope_mode(HopeRuntimeMode::Bypass);
    let (bypass_hits, _) = cortex_byp
        .recall_with_embedding("Rust Safe 偏好", Some(&query_vec), 5, scope.clone())
        .await?;
    assert_eq!(baseline_hits.len(), bypass_hits.len());
    for ((n_base, s_base), (n_byp, s_byp)) in baseline_hits.iter().zip(bypass_hits.iter()) {
        assert_eq!(n_base.id, n_byp.id);
        assert_eq!(
            s_base.to_bits(),
            s_byp.to_bits(),
            "Bypass mode score must be bit-identical to zero-residual baseline"
        );
    }

    // 4. Shadow mode computes PE telemetry without changing ranking vs Bypass.
    let cortex_sh = open_clone(db_shadow).await?;
    cortex_sh.publish_projector(ProjectorState {
        projector: proj,
        embed_model_id: cortex_sh.active_embed_model_id(),
        proj_version: 1,
        step_count: 3,
        ema_loss: 0.1,
    });
    cortex_sh
        .fast_matrix
        .update(&s0, &delta, DeltaGateParams::default())?;
    cortex_sh.set_hope_mode(HopeRuntimeMode::Shadow);
    let (shadow_hits, _) = cortex_sh
        .recall_with_embedding("Rust Safe 偏好", Some(&query_vec), 5, scope.clone())
        .await?;
    assert_eq!(shadow_hits.len(), bypass_hits.len());
    for ((n_sh, s_sh), (n_byp, s_byp)) in shadow_hits.iter().zip(bypass_hits.iter()) {
        assert_eq!(n_sh.id, n_byp.id);
        assert_eq!(
            s_sh.to_bits(),
            s_byp.to_bits(),
            "Shadow mode must not alter recall scores"
        );
    }
    let status = cortex_sh.hope_status().await?;
    assert!(
        status["shadow_telemetry"]["shadow_evals"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "Shadow mode must record PE telemetry"
    );
    Ok(())
}

/// (b) `Active` with trained projector + `fast_matrix` improves/matches Recall@5 on
/// Chinese+English multi-turn & superseded-fact dataset while enforcing L5 basal floor.
#[tokio::test]
async fn wave2_active_recall_improves_chinese_multiturn_and_superseded_facts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cortex = make_test_cortex(&dir).await?;
    let scope = VisibilityScope::for_agent(AgentId("agent_cn".into()));
    let mut rng = StdRng::seed_from_u64(202602);

    // 4 multi-turn Chinese+English query->answer/updated-fact pairs + 12 distractors.
    let pairs = [
        (
            "用户早期记录：主要办公地点在上海徐汇区漕河泾园区",
            "用户最新搬迁事实：主要办公地点已更新为深圳南山区科技园",
        ),
        (
            "Database migration plan v1 used single-threaded sync writes",
            "Updated architecture decision: SQLite WAL dual-connection pool with PureVecIndex ArcSwap",
        ),
        (
            "多轮对话上下文：正在排查异步锁争用导致的检索延迟抖动",
            "最终定位根因：将 ONNX 推理移出 RwLock 并在 128d 潜空间使用无锁快照",
        ),
        (
            "部署环境限制：宿主机 CPU 核心有限，需要防止编译期内存溢出",
            "运维铁律：所有 cargo 命令强制加 -j 3 且禁止并发启动多个 Lean 4 进程",
        ),
    ];

    let mut all_embs: Vec<[f32; 384]> = Vec::new();
    let mut pair_records: Vec<([f32; 384], MemoryId, [f32; 384])> = Vec::new();
    let mut stored_nodes: Vec<(MemoryId, [f32; 384])> = Vec::new();

    for (q_text, target_text) in &pairs {
        let q_emb = make_unit_384(&mut rng);
        // Target shares moderate basal overlap (~0.55) with query so it passes L5 basal_floor (0.22),
        // while distractors sit closer to q_emb (~0.72) to stress-test Active residual lift!
        let ortho_target = make_unit_384(&mut rng);
        let t_emb = blend_unit_384(&q_emb, &ortho_target, 0.65);

        let old_node = cortex
            .remember_with_embedding(
                *q_text,
                Some(MemoryType::Episodic),
                Some(vec!["cn_ablation".into()]),
                Some(0.60),
                scope.clone(),
                q_emb.to_vec(),
            )
            .await?;
        let new_node = cortex
            .remember_with_embedding(
                *target_text,
                Some(MemoryType::Semantic),
                Some(vec!["cn_ablation".into(), "updated_fact".into()]),
                Some(0.60),
                scope.clone(),
                t_emb.to_vec(),
            )
            .await?;

        // Add 3 near-query distractors per pair so Bypass struggles to rank `new_node` #1.
        for d_idx in 0..3 {
            let noise = make_unit_384(&mut rng);
            let d_emb = blend_unit_384(&q_emb, &noise, 0.45);
            let d_node = cortex
                .remember_with_embedding(
                    format!("干扰历史笔记 #{d_idx} 关于旧版本背景说明与日志归档"),
                    Some(MemoryType::Episodic),
                    Some(vec!["distractor".into()]),
                    Some(0.65),
                    scope.clone(),
                    d_emb.to_vec(),
                )
                .await?;
            all_embs.push(d_emb);
            stored_nodes.push((d_node.id, d_emb));
        }

        all_embs.push(q_emb);
        all_embs.push(t_emb);
        stored_nodes.push((old_node.id, q_emb));
        stored_nodes.push((new_node.id.clone(), t_emb));
        pair_records.push((q_emb, new_node.id, t_emb));
    }

    // Train TC-LeWM 384->128 projector on the corpus embeddings.
    let mut proj = LatentProjector::new(77);
    let sum = train_projector_epochs(&mut proj, &all_embs, 5, 3e-3, 1e-4, 0.05, 8, 64, 77)?;
    assert!(sum.final_loss.is_finite());

    cortex.publish_projector(ProjectorState {
        projector: proj.clone(),
        embed_model_id: cortex.active_embed_model_id(),
        proj_version: 1,
        step_count: 5,
        ema_loss: sum.final_loss,
    });

    // Hydrate 128d latent index.
    {
        let storage = cortex.storage.read().await;
        let latents: Vec<(MemoryId, [f32; LATENT_DIM])> = stored_nodes
            .iter()
            .filter_map(|(id, e)| proj.forward(e).ok().map(|z| (id.clone(), z)))
            .collect();
        let count = storage.sqlite.vec_index().hydrate_latents(latents);
        assert_eq!(count, stored_nodes.len());
    }

    // Train fast_matrix via Lookahead Value residual updates on the multi-turn / updated-fact pairs.
    for (q_emb, _, t_emb) in &pair_records {
        let s_prev = proj.forward(q_emb)?;
        let s_next = proj.forward(t_emb)?;
        let mut v_t = [0.0f32; LATENT_DIM];
        for i in 0..LATENT_DIM {
            v_t[i] = s_next[i] - s_prev[i];
        }
        for _ in 0..6 {
            cortex
                .fast_matrix
                .update(&s_prev, &v_t, DeltaGateParams::default())?;
        }
    }

    // Evaluate Recall@5 and target score in Bypass vs Active.
    let mut bypass_hits_at_5 = 0usize;
    let mut active_hits_at_5 = 0usize;
    let mut active_score_sum = 0.0f32;
    let mut bypass_score_sum = 0.0f32;

    for (q_emb, target_id, _) in &pair_records {
        cortex.set_hope_mode(HopeRuntimeMode::Bypass);
        let (byp, _) = cortex
            .recall_with_embedding("最新事实更新", Some(q_emb), 5, scope.clone())
            .await?;
        if let Some((_, sc)) = byp.iter().find(|(n, _)| &n.id == target_id) {
            bypass_hits_at_5 += 1;
            bypass_score_sum += *sc;
        }

        cortex.set_hope_mode(HopeRuntimeMode::Active);
        let (act, _) = cortex
            .recall_with_embedding("最新事实更新", Some(q_emb), 5, scope.clone())
            .await?;
        if let Some((_, sc)) = act.iter().find(|(n, _)| &n.id == target_id) {
            active_hits_at_5 += 1;
            active_score_sum += *sc;
        }
    }

    assert!(
        active_hits_at_5 >= bypass_hits_at_5,
        "Active Recall@5 ({active_hits_at_5}) must improve/match Bypass ({bypass_hits_at_5})"
    );
    assert!(
        active_score_sum >= bypass_score_sum,
        "Active target score sum ({active_score_sum:.4}) must improve/match Bypass ({bypass_score_sum:.4})"
    );
    Ok(())
}

/// (c) Shadow Gate promotes a genuinely better shadow (bumping `proj_version`, resetting
/// `fast_matrix`, clearing stale 128d latents) and rejects worse / rank-regressing / L5-violating shadows.
#[tokio::test]
async fn wave2_shadow_gate_atomic_promotion_and_rejection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cortex = make_test_cortex(&dir).await?;
    let scope = VisibilityScope::for_agent(AgentId("agent_sg".into()));
    let mut rng = StdRng::seed_from_u64(202603);

    // Populate chronological trajectories (both turn_transition and action_outcome).
    for i in 0..16 {
        let e = make_unit_384(&mut rng);
        let mtype = if i % 4 == 0 {
            MemoryType::Procedural
        } else {
            MemoryType::Episodic
        };
        cortex
            .remember_with_embedding(
                format!("时间线轨迹记录 #{i}: 中文与 English 混合观测上下文"),
                Some(mtype),
                Some(vec!["traj".into()]),
                Some(0.7),
                scope.clone(),
                e.to_vec(),
            )
            .await?;
    }

    // Install initial active projector v1 + non-zero fast_matrix + hydrated 128d latents.
    let active_proj = LatentProjector::new(10);
    cortex.publish_projector(ProjectorState {
        projector: active_proj.clone(),
        embed_model_id: cortex.active_embed_model_id(),
        proj_version: 1,
        step_count: 10,
        ema_loss: 0.4,
    });
    let key = [0.1f32; LATENT_DIM];
    let val = [0.2f32; LATENT_DIM];
    cortex
        .fast_matrix
        .update(&key, &val, DeltaGateParams::default())?;
    assert_eq!(cortex.fast_matrix.snapshot().step_count, 1);

    let mem_ids = cortex
        .storage
        .read()
        .await
        .sqlite
        .list_training_trajectories_chronological(None, 32)
        .await?;
    assert_eq!(mem_ids.len(), 16);
    // Verify strict chronological ordering (`created_at ASC`).
    for w in mem_ids.windows(2) {
        assert!(w[0].created_at <= w[1].created_at);
    }

    {
        let storage = cortex.storage.read().await;
        let latents: Vec<(MemoryId, [f32; LATENT_DIM])> = mem_ids
            .iter()
            .map(|r| (r.memory_id.clone(), [0.25f32; LATENT_DIM]))
            .collect();
        let hydrated = storage.sqlite.vec_index().hydrate_latents(latents);
        assert!(hydrated > 0);
    }

    let shadow_proj = LatentProjector::new(20);
    let shadow_assoc = MicroJepaPredictor::new_default(20);

    // 1. Reject worse PE (`shadow_pe_bp = 4500 > active_pe_bp = 4000`).
    let rej_pe = evaluate_and_promote_shadow(
        &cortex,
        shadow_proj.clone(),
        0.35,
        12,
        Some(shadow_assoc.clone()),
        0.45,
        12,
        4500,
        4000,
        7000,
        6500,
        0,
        12,
        4,
        8,
        4,
    )
    .await?;
    assert!(!rej_pe.promoted);
    assert_eq!(rej_pe.new_proj_version, 1);
    assert_eq!(cortex.fast_matrix.snapshot().step_count, 1);

    // 2. Reject L5 false amplification (`l5_false_amplifications = 1`).
    let rej_l5 = evaluate_and_promote_shadow(
        &cortex,
        shadow_proj.clone(),
        0.25,
        12,
        Some(shadow_assoc.clone()),
        0.30,
        12,
        3000,
        4000,
        7000,
        6500,
        1,
        12,
        4,
        8,
        4,
    )
    .await?;
    assert!(!rej_l5.promoted);
    assert_eq!(rej_l5.new_proj_version, 1);

    // 3. Reject effective rank regression (`shadow_rank_bp < active_rank_bp`).
    let rej_rank = evaluate_and_promote_shadow(
        &cortex,
        shadow_proj.clone(),
        0.25,
        12,
        Some(shadow_assoc.clone()),
        0.30,
        12,
        3000,
        4000,
        5000,
        6500,
        0,
        12,
        4,
        8,
        4,
    )
    .await?;
    assert!(!rej_rank.promoted);

    // 4. Promote genuinely better shadow (`3500 <= 4000 * 0.98`, rank `7000 >= 6500`, L5 `0`).
    let ok_rep = evaluate_and_promote_shadow(
        &cortex,
        shadow_proj,
        0.20,
        16,
        Some(shadow_assoc),
        0.35,
        16,
        3500,
        4000,
        7000,
        6500,
        0,
        12,
        4,
        8,
        4,
    )
    .await?;
    assert!(ok_rep.promoted);
    assert_eq!(ok_rep.new_proj_version, 2);

    // Verify atomic post-conditions:
    // - fast_matrix reset to step_count == 0 with proj_version == 2
    // - PureVecIndex 128d latents cleared
    // - SQLite jepa_models has active projector promoted and shadow key removed
    let fm_after = cortex.fast_matrix.snapshot();
    assert_eq!(fm_after.step_count, 0);
    assert_eq!(fm_after.proj_version, 2);
    {
        let storage = cortex.storage.read().await;
        assert_eq!(storage.sqlite.vec_index().latent_len(), 0);
        let active_row = storage.sqlite.load_jepa_model(MODEL_KEY_PROJECTOR).await?;
        assert!(active_row.is_some());
        let shadow_row = storage
            .sqlite
            .load_jepa_model(MODEL_KEY_PROJECTOR_SHADOW)
            .await?;
        assert!(shadow_row.is_none());
    }

    // 5. End-to-end two-stage chronological 80/20 training helper executes cleanly without error.
    let e2e = train_two_stage_with_shadow_gate(&scope, &cortex).await?;
    assert!(e2e.is_some());
    Ok(())
}

/// (d) 10k 128d `search_latent_topk` benchmark: must finish well under 5 ms in release.
#[test]
fn wave2_bench_10k_latent_128d_search_under_5ms() -> Result<()> {
    const N: usize = 10_000;
    let mut rng = StdRng::seed_from_u64(202604);

    let base_384 = {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[0] = 1.0;
        v
    };
    let rows_384: Vec<(MemoryId, Vec<f32>)> = (0..N)
        .map(|i| (MemoryId(format!("m_{i:05}")), base_384.clone()))
        .collect();
    let idx = PureVecIndex::hydrate_from_rows(rows_384);

    let mut q128 = [0.0f32; LATENT_DIM];
    q128[0] = 1.0;

    let mut latents = Vec::with_capacity(N);
    for i in 0..N {
        let mut z = [0.0f32; LATENT_DIM];
        if i == 7777 {
            z = q128;
        } else {
            for slot in &mut z {
                *slot = rng.gen_range(-1.0..1.0);
            }
            z[0] = z[0].min(0.2);
        }
        latents.push((MemoryId(format!("m_{i:05}")), z));
    }
    let hydrated = idx.hydrate_latents(latents);
    assert_eq!(hydrated, N);

    // Warm-up
    let warmup = idx.search_latent_topk(&q128, 10, |_| true)?;
    assert_eq!(warmup[0].0, MemoryId("m_07777".into()));

    let start = Instant::now();
    let hits = idx.search_latent_topk(&q128, 10, |_| true)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(hits.len(), 10);
    assert_eq!(hits[0].0, MemoryId("m_07777".into()));
    assert!((hits[0].1 - 1.0).abs() < 1e-5);

    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 5.0,
        "10k 128d search_latent_topk took {elapsed_ms:.3} ms (budget < 5.0 ms)"
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_ms < 50.0,
        "10k 128d search_latent_topk took {elapsed_ms:.3} ms in debug mode"
    );

    println!("10k 128d search_latent_topk: {elapsed_ms:.3} ms");
    Ok(())
}
