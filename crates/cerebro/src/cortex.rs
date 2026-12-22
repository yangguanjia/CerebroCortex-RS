#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
};

use anyhow::Result;
use arc_swap::ArcSwap;
use chrono::Utc;
use petgraph::graph::NodeIndex;
use tokio::sync::RwLock;

use crate::{
    activation::spread_events,
    config::{Config, EmbeddingProfile},
    engines::{
        AffectEngine, DreamEngine, EpisodicEngine, ExecutiveEngine, GatingEngine, LinkEngine,
        ProceduralEngine, SchemaEngine, SemanticEngine,
    },
    models::{AssociativeLink, MemoryNode},
    storage::StorageCoordinator,
    types::{MemoryId, MemoryType, Visibility, VisibilityScope},
};

pub use crate::storage::vector::SwitchProfileReport;

const HOPE_GLOBAL_AGENT: &str = "__global__";

/// In-flight async recall reinforcement snapshot for read-your-own-writes consistency
/// while `record_accesses` commits asynchronously on a background Tokio task.
#[derive(Debug, Clone)]
struct PendingReinforcement {
    access_count: u32,
    access_times: Vec<chrono::DateTime<Utc>>,
    stability: f32,
    difficulty: f32,
    last_review: Option<chrono::DateTime<Utc>>,
}

/// Output of the Wave 2 parallel residual forward pass.
struct ParallelResidual {
    s_t: [f32; crate::hope::LATENT_DIM],
    s_hat_next: [f32; crate::hope::LATENT_DIM],
}

/// Lightweight in-memory telemetry for `HopeRuntimeMode::Shadow` calibration.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct HopeShadowTelemetry {
    pub shadow_evals: u64,
    pub last_pe: f32,
    pub ema_pe: f32,
}

/// Layer-5 apical-basal coincidence burst & anti-hallucination telemetry counters.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct L5TelemetryStats {
    pub total_checks: u64,
    pub bursts: u64,
    pub blocked: u64,
}

#[derive(Default)]
struct AtomicL5TelemetryStats {
    total_checks: AtomicU64,
    bursts: AtomicU64,
    blocked: AtomicU64,
}

impl AtomicL5TelemetryStats {
    #[inline]
    fn record(&self, g_l5: f32, direct: f32, basal_floor: f32) {
        self.total_checks.fetch_add(1, Ordering::Relaxed);
        if g_l5 > 1.05 {
            self.bursts.fetch_add(1, Ordering::Relaxed);
        } else if direct <= basal_floor {
            self.blocked.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn snapshot(&self) -> L5TelemetryStats {
        L5TelemetryStats {
            total_checks: self.total_checks.load(Ordering::Relaxed),
            bursts: self.bursts.load(Ordering::Relaxed),
            blocked: self.blocked.load(Ordering::Relaxed),
        }
    }
}

#[inline]
const fn hope_mode_to_u8(mode: crate::config::HopeRuntimeMode) -> u8 {
    match mode {
        crate::config::HopeRuntimeMode::Bypass => 0,
        crate::config::HopeRuntimeMode::Shadow => 1,
        crate::config::HopeRuntimeMode::Active => 2,
    }
}

#[inline]
const fn hope_mode_from_u8(raw: u8) -> crate::config::HopeRuntimeMode {
    match raw {
        0 => crate::config::HopeRuntimeMode::Bypass,
        2 => crate::config::HopeRuntimeMode::Active,
        _ => crate::config::HopeRuntimeMode::Shadow,
    }
}

/// The observable anatomy of one recall — what the Thought lens animates
/// (Lucida U2). Seeds are hop 0 (vector/FTS similarity); events are every
/// contributing spread walk in firing order (raw amounts, an edge may
/// repeat); `activated` is the post-spread normalized activation per touched
/// memory. Ids serialize as plain strings.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RecallTrace {
    pub seeds: Vec<(MemoryId, f32)>,
    /// Additive sibling list of Micro-JEPA Channel B phantom-hop seeds (`J-S5`:
    /// keeps `seeds` and `activated` strictly 2-tuples for `ui-slint` compatibility).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jepa_seeds: Vec<(MemoryId, f32)>,
    /// Additive sibling list of Layer-5 apical-basal coincidence burst multipliers
    /// (`g_l5 > 1.05`) applied to returned top-k memories (`L1`, `J-S5`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub apical_bursts: Vec<(MemoryId, f32)>,
    pub events: Vec<RecallTraceEvent>,
    pub activated: Vec<(MemoryId, f32)>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RecallTraceEvent {
    pub hop: u8,
    pub source: MemoryId,
    pub target: MemoryId,
    pub amount: f32,
}

/// What to search the visual memory with (search_vision).
pub enum VisionQuery {
    /// A text description → CLIP text tower → ranks images by visual content.
    Text(String),
    /// Raw image bytes → CLIP image tower → finds visually-similar images.
    Image(Vec<u8>),
}

/// One search_vision result: the caption memory, its CLIP similarity, and the
/// source image path (present when CLIP-indexed; None on the caption/FTS fallback).
pub struct VisionHit {
    pub memory: MemoryNode,
    pub score: f32,
    pub image_path: Option<String>,
}

/// CerebroCortex — top-level coordinator.
/// Owns all 9 engines + the storage coordinator.
/// This is what `cerebro-mcp` and `cerebro-api` construct and share via Arc.
pub struct CerebroCortex {
    pub storage: Arc<RwLock<StorageCoordinator>>,
    /// Whether CLIP visual embedding is active (tier-gated on text-embeddings, env
    /// `CEREBRO_VISION_EMBED` override). Off → search_vision uses caption/FTS recall.
    pub vision_embed: bool,
    /// Micro-JEPA runtime configuration (`RFC-JEPA-04` §3).
    pub jepa_config: crate::config::JepaConfig,
    /// Layer-5 pyramidal cortical integration configuration (`L0..L4`, `D16`).
    pub l5_config: crate::config::L5Config,
    /// Lock-free Micro-JEPA model snapshot (`PF-07` — wait-free `ArcSwap`, never held across `.await`).
    pub jepa: ArcSwap<crate::jepa::JepaRegistry>,
    /// Per-agent $W=4$ working trajectory ring buffer for predictive-coding surprise & lookahead (`J3`, `J-M5`).
    pub trajectory: std::sync::Mutex<crate::jepa::TrajectoryBuffer>,
    /// HOPE nested-learning multi-scale clock (`fast` / `mid` / `slow`), persisted to `clock_state`.
    pub hope_clock: std::sync::Mutex<crate::hope::LevelClock>,
    /// HOPE Novelty × PE four-quadrant surprise gate.
    pub surprise_gate: crate::hope::SurpriseGate,
    /// Wait-free Titans Delta-Rule 128×128 fast-weight associative matrix (`ArcSwap`).
    pub fast_matrix: crate::hope::FastMatrixHandle,
    /// Wait-free multi-frequency Continuum Memory System (`ArcSwap<CmsHandle>`).
    pub cms: ArcSwap<crate::hope::CmsHandle>,
    /// Per-level CMS sample accumulator gated by `LevelClock::should_update`.
    pub cms_buffer: std::sync::Mutex<crate::hope::CmsChunkBuffer>,
    /// Live homeostatically tuned Titans Delta-Rule parameters (`alpha ∈ [0.85, 0.995]`).
    hope_delta_params: std::sync::RwLock<crate::hope::DeltaGateParams>,
    /// Live homeostatically tuned `SurpriseGate` thresholds (`[0.15, 0.85]`).
    hope_surprise_gate: std::sync::RwLock<crate::hope::SurpriseGate>,
    /// Lock-free Layer-5 apical-basal coincidence burst & block telemetry counters.
    l5_stats: AtomicL5TelemetryStats,
    /// Wait-free 384→128 TC-LeWM latent projector (`ArcSwapOption`).
    pub projector: crate::jepa::ProjectorHandle,
    /// Wait-free runtime mode for HOPE parallel residual & 128d latent phantom hops (`CEREBRO_HOPE_MODE`).
    hope_mode: AtomicU8,
    /// Last written memory ID per agent key for `latent_state.prev_mem_id`.
    hope_prev_mem: std::sync::Mutex<HashMap<String, MemoryId>>,
    /// Last projected 128d latent vector `s_{t-1}` per agent key for lookahead value updates.
    hope_prev_latent: std::sync::Mutex<HashMap<String, [f32; crate::hope::LATENT_DIM]>>,
    /// Shadow-mode prediction error telemetry (recorded without altering recall ranking).
    hope_shadow_telemetry: std::sync::Mutex<HopeShadowTelemetry>,
    /// Active embedding model identifier for HOPE coordinate-space tracking.
    active_embed_model_id: std::sync::RwLock<String>,
    /// In-flight recall reinforcement overlay for async background DB persistence.
    pending_reinforcements: Arc<std::sync::Mutex<HashMap<MemoryId, PendingReinforcement>>>,
    // Engines
    pub thalamus: GatingEngine,
    pub amygdala: AffectEngine,
    pub temporal: SemanticEngine,
    pub hippocampus: EpisodicEngine,
    pub association: LinkEngine,
    pub cerebellum: ProceduralEngine,
    pub prefrontal: ExecutiveEngine,
    pub neocortex: SchemaEngine,
    pub dream: DreamEngine,
}

impl CerebroCortex {
    pub async fn new(config: Config) -> Result<Self> {
        let jepa_config = crate::config::JepaConfig::from_env(&config.embed_model);
        let l5_config = crate::config::L5Config::from_env(&config.embed_model);
        Self::new_with_jepa_and_l5(config, jepa_config, l5_config).await
    }

    pub async fn new_with_jepa(
        config: Config,
        jepa_config: crate::config::JepaConfig,
    ) -> Result<Self> {
        let l5_config = crate::config::L5Config {
            enabled: jepa_config.enabled,
            ..crate::config::L5Config::default()
        };
        Self::new_with_jepa_and_l5(config, jepa_config, l5_config).await
    }

    pub async fn new_with_jepa_and_l5(
        config: Config,
        jepa_config: crate::config::JepaConfig,
        l5_config: crate::config::L5Config,
    ) -> Result<Self> {
        let vision_embed = vision_embed_enabled(&config);
        let embed_model_id = if config.embed_model.trim().is_empty() {
            "fts5".to_string()
        } else {
            config.embed_model.clone()
        };
        let storage = StorageCoordinator::new(&config).await?;
        let initial_jepa = load_jepa_registry_from_sqlite(&storage.sqlite, &jepa_config).await;
        let initial_clock = load_hope_clock_from_sqlite(&storage.sqlite).await;
        let initial_fast_matrix =
            load_fast_matrix_from_sqlite(&storage.sqlite, &embed_model_id).await;
        let initial_cms = load_cms_from_sqlite(&storage.sqlite, &embed_model_id).await;
        let initial_projector = load_projector_from_sqlite(&storage.sqlite, &embed_model_id).await;
        if let Ok(latents) = storage.sqlite.load_live_latents().await
            && !latents.is_empty()
        {
            let hydrated = storage.sqlite.vec_index().hydrate_latents(latents);
            tracing::info!("hydrated {hydrated} 128d latent vectors into PureVecIndex");
        }
        Ok(Self {
            storage: Arc::new(RwLock::new(storage)),
            vision_embed,
            jepa_config,
            l5_config,
            jepa: ArcSwap::from_pointee(initial_jepa),
            trajectory: std::sync::Mutex::new(crate::jepa::TrajectoryBuffer::new()),
            hope_clock: std::sync::Mutex::new(initial_clock),
            surprise_gate: crate::hope::SurpriseGate::default(),
            fast_matrix: initial_fast_matrix,
            cms: ArcSwap::from_pointee(initial_cms),
            cms_buffer: std::sync::Mutex::new(crate::hope::CmsChunkBuffer::default()),
            hope_delta_params: std::sync::RwLock::new(crate::hope::DeltaGateParams::default()),
            hope_surprise_gate: std::sync::RwLock::new(crate::hope::SurpriseGate::default()),
            l5_stats: AtomicL5TelemetryStats::default(),
            projector: initial_projector,
            hope_mode: AtomicU8::new(hope_mode_to_u8(crate::config::HopeRuntimeMode::from_env())),
            hope_prev_mem: std::sync::Mutex::new(HashMap::new()),
            hope_prev_latent: std::sync::Mutex::new(HashMap::new()),
            hope_shadow_telemetry: std::sync::Mutex::new(HopeShadowTelemetry::default()),
            active_embed_model_id: std::sync::RwLock::new(embed_model_id),
            pending_reinforcements: Arc::new(std::sync::Mutex::new(HashMap::new())),
            thalamus: GatingEngine::new(),
            amygdala: AffectEngine::new(),
            temporal: SemanticEngine::new(),
            hippocampus: EpisodicEngine::new(),
            association: LinkEngine::new(),
            cerebellum: ProceduralEngine::new(),
            prefrontal: ExecutiveEngine::new(),
            neocortex: SchemaEngine::new(),
            dream: DreamEngine::from_env_with_anthropic(config.anthropic_key),
        })
    }

    /// Nanosecond wait-free clone of the current Micro-JEPA registry (`PF-07`).
    pub fn jepa_snapshot(&self) -> Arc<crate::jepa::JepaRegistry> {
        self.jepa.load_full()
    }

    /// Current HOPE runtime mode (`Bypass`, `Shadow`, or `Active`), wait-free.
    pub fn hope_mode(&self) -> crate::config::HopeRuntimeMode {
        hope_mode_from_u8(self.hope_mode.load(Ordering::Relaxed))
    }

    /// Dynamically switch HOPE runtime mode (`Bypass` / `Shadow` / `Active`) in place, wait-free.
    pub fn set_hope_mode(&self, mode: crate::config::HopeRuntimeMode) {
        self.hope_mode
            .store(hope_mode_to_u8(mode), Ordering::Relaxed);
    }

    /// Atomically publish a new 384→128 `ProjectorState` into the wait-free `ProjectorHandle`.
    pub fn publish_projector(&self, state: crate::jepa::ProjectorState) {
        self.projector.store(state);
    }

    /// Active embedding model ID tracked for HOPE coordinate-space versioning.
    pub fn active_embed_model_id(&self) -> String {
        self.active_embed_model_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Current live Titans Delta-Rule gate parameters (homeostatically bounded).
    pub fn hope_delta_params(&self) -> crate::hope::DeltaGateParams {
        *self
            .hope_delta_params
            .read()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Swap a freshly-trained `AssociativeJepaState` into memory after persisting to SQLite.
    pub async fn publish_associative_jepa(&self, state: crate::jepa::AssociativeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_ASSOCIATIVE, step_count);
        let state_arc = Arc::new(state);
        self.jepa.rcu(|current| {
            let mut next = (**current).clone();
            next.enabled = self.jepa_config.enabled;
            next.associative = Some(Arc::clone(&state_arc));
            next
        });
    }

    /// Swap a freshly-trained `CerebellumJepaState` into memory after persisting to SQLite (`J4`).
    pub async fn publish_cerebellum_jepa(&self, state: crate::jepa::CerebellumJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_CEREBELLUM, step_count);
        let state_arc = Arc::new(state);
        self.jepa.rcu(|current| {
            let mut next = (**current).clone();
            next.enabled = self.jepa_config.enabled;
            next.cerebellum = Some(Arc::clone(&state_arc));
            next
        });
    }

    /// Swap a freshly-trained `VisionBridgeJepaState` into memory after persisting to SQLite (`J4`, `PF-09`).
    pub async fn publish_vision_bridge_jepa(&self, state: crate::jepa::VisionBridgeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_VISION_BRIDGE, step_count);
        let state_arc = Arc::new(state);
        self.jepa.rcu(|current| {
            let mut next = (**current).clone();
            next.enabled = self.jepa_config.enabled;
            next.vision_bridge = Some(Arc::clone(&state_arc));
            next
        });
    }

    // -----------------------------------------------------------------------
    // Core operations (build-order step 7)
    // -----------------------------------------------------------------------

    /// Store a new memory through the full cognitive pipeline.
    ///
    /// Pipeline: thalamus gate → amygdala emotion → temporal concepts
    ///           → SQLite insert → vector embed → graph node → auto-link
    ///
    /// Returns Err if thalamus rejects the content (too short / filtered).
    pub async fn remember(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
    ) -> Result<MemoryNode> {
        self.remember_with_visibility(content, memory_type, tags, salience, scope, None)
            .await
    }

    /// `remember` with an explicit visibility. `None` defaults to **Shared**
    /// (Python parity — cortex.py's `visibility=Visibility.SHARED` default,
    /// regardless of agent scope; the port used to force agent-scoped stores
    /// Private, silently breaking cross-agent sharing — R-05). Private without
    /// an owner is refused, mirroring update_memory's orphan guard: such a row
    /// would be visible to no one.
    pub async fn remember_with_visibility(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        visibility: Option<Visibility>,
    ) -> Result<MemoryNode> {
        self.remember_inner(
            content.into(),
            memory_type,
            tags,
            salience,
            scope,
            (visibility, None),
        )
        .await
    }

    /// `remember` with a caller-supplied embedding (offline / deterministic synthetic tests).
    /// Runs the exact same predictive-coding trajectory & surprise pipeline as live `fastembed`.
    pub async fn remember_with_embedding(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        embedding: Vec<f32>,
    ) -> Result<MemoryNode> {
        self.remember_inner(
            content.into(),
            memory_type,
            tags,
            salience,
            scope,
            (None, Some(embedding)),
        )
        .await
    }

    /// Observe `raw_emb` in the agent's $W=4$ working trajectory ring buffer and, when
    /// `associative_v1` is mature, apply predictive-coding surprise modulation (`PF-06`, `J-M5`).
    pub fn observe_trajectory_and_apply_surprise(
        &self,
        node: &mut MemoryNode,
        raw_emb: &[f32],
        explicit_salience: Option<f32>,
        now: chrono::DateTime<Utc>,
    ) -> Option<f32> {
        if !self.jepa_config.enabled {
            return None;
        }
        let dim = crate::config::EMBEDDING_DIM;
        let (s_ctx, s_t) = {
            let mut traj = self.trajectory.lock().unwrap_or_else(|e| e.into_inner());
            let ctx = traj.context_vector(&node.agent_id, now, dim);
            let st = traj.push(node.agent_id.clone(), now, raw_emb);
            (ctx, st)
        };

        let jepa_state = self
            .jepa_snapshot()
            .ready_associative(self.jepa_config.min_steps)?;
        let (ctx_vec, cur_vec) = (s_ctx?, s_t?);
        let (err, z) = crate::jepa::compute_surprise_z(&jepa_state, &ctx_vec, &cur_vec)?;

        self.trajectory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_surprise(z);

        // PF-06: preserve explicit caller salience verbatim; otherwise modulate salience
        // and re-derive initial layer + FSRS stability.
        if explicit_salience.is_none() {
            node.salience = self.thalamus.modulate_salience_with_surprise(
                node.salience,
                z,
                self.jepa_config.surprise_gain,
            );
            node.layer = self.thalamus.assign_layer(node.salience, node.memory_type);
            node.strength.stability = self.thalamus.initial_stability(node.salience);
        }
        node.emotional_intensity = self
            .amygdala
            .modulate_arousal_with_surprise(node.emotional_intensity, z);

        // L3 (`D16`): one-shot BTSP plateau consolidation when super-threshold surprise
        // and high physiological arousal co-occur on auto-salience memories.
        if self.l5_config.enabled
            && explicit_salience.is_none()
            && z >= self.l5_config.btsp_surprise_z
            && node.emotional_intensity >= self.l5_config.btsp_arousal
        {
            self.thalamus.apply_btsp_plateau(node);
        }

        if !node.metadata.is_object() {
            node.metadata = serde_json::json!({});
        }
        if let serde_json::Value::Object(ref mut map) = node.metadata {
            let z_round = (z * 1000.0).round() / 1000.0;
            let e_round = (err * 1000.0).round() / 1000.0;
            map.insert("jepa_surprise_z".to_string(), serde_json::json!(z_round));
            map.insert(
                "jepa_prediction_error".to_string(),
                serde_json::json!(e_round),
            );
        }
        Some(z)
    }

    async fn remember_inner(
        &self,
        content: String,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        opts: (Option<Visibility>, Option<Vec<f32>>),
    ) -> Result<MemoryNode> {
        let (visibility, precomputed_embedding) = opts;

        // Thalamus: gate and initialize parameters
        let visibility = visibility.unwrap_or(Visibility::Shared);
        if visibility == Visibility::Private && scope.agent_id.is_none() {
            anyhow::bail!(
                "refusing to store a private memory with no owner (it would be \
                 visible to no one) — pass agent_id alongside visibility:\"private\""
            );
        }
        let mut node = self
            .thalamus
            .evaluate_input(
                &content,
                memory_type,
                tags,
                salience,
                scope.agent_id.clone(),
                visibility,
            )
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "content rejected by thalamus (under 10 chars, or over the 64 KiB \
                 single-memory cap — one memory is a note, not a document dump; \
                 split it or ingest_file it)"
                )
            })?;

        // Thalamus gate 2 — exact-content dedup (the Python step the port
        // dropped; found via the colony's "install prewarm" fossil islands,
        // 2026-07-28). An identical body in the SAME owner space is a
        // re-encounter, not a new memory: reinforce the existing node's
        // access history and hand it back. Messages are exempt (Python:
        // "messages are always stored") — a repeated "ping" is two events.
        let is_message = node.tags.iter().any(|t| t == "message");
        if !is_message {
            let storage = self.storage.read().await;
            if let Some(id) = storage
                .sqlite
                .find_exact_content(
                    &content,
                    node.agent_id.as_ref().map(|a| a.0.as_str()),
                    visibility,
                )
                .await?
                && let Some(mut existing) = storage.sqlite.get_memory(&id, &scope).await?
            {
                let now = Utc::now();
                existing.record_access(now);
                existing.record_recall_review(now);
                let times = serde_json::to_string(&existing.access_times)
                    .unwrap_or_else(|_| "[]".to_string());
                storage
                    .sqlite
                    .record_accesses(&[(
                        existing.id.clone(),
                        existing.access_count,
                        times,
                        existing.strength.stability,
                        existing.strength.difficulty,
                        existing.strength.last_review.map(|dt| dt.to_rfc3339()),
                    )])
                    .await?;
                return Ok(existing);
            }
        }

        // Amygdala: emotional classification and salience modulation (`M-08` / `PF-06`).
        // Explicit caller `salience` is respected verbatim, while auto-estimated
        // salience re-derives `layer` and initial FSRS `stability` after modulation.
        let explicit_salience = salience.map(|s| s.clamp(0.0, 1.0));
        node = self.amygdala.apply_emotion(node);
        if let Some(caller_sal) = explicit_salience {
            node.salience = caller_sal;
        }
        node.layer = self.thalamus.assign_layer(node.salience, node.memory_type);
        node.strength.stability = self.thalamus.initial_stability(node.salience);

        // Temporal: extract and store semantic concepts in metadata
        node = self.temporal.enrich_node(node);

        // Embed OUTSIDE any storage lock (CB-007): inference is CPU-bound and
        // needs only the embedder Arc — holding the write guard across it
        // serialized every concurrent reader/writer on the embed latency.
        // Failure is non-fatal by design (CB-009): the memory still lands in
        // sqlite + FTS5 + graph, just without a vector.
        let embedding = match precomputed_embedding {
            Some(v) => Some(v),
            None => self.embed_passage_lockfree(&node.content).await,
        };

        // Micro-JEPA predictive-coding trajectory update & surprise modulation (`RFC-JEPA-03` §1, `PF-06`, `J-M5`).
        if let Some(ref vec) = embedding {
            self.observe_trajectory_and_apply_surprise(
                &mut node,
                vec,
                explicit_salience,
                Utc::now(),
            );
        }

        // Persist across all three storage backends. Graph node BEFORE the
        // vector persist (CB-009): add_node is infallible, so a vector-store
        // error can no longer orphan the memory out of spreading activation
        // until the next restart.
        let mut storage = self.storage.write().await;
        storage.sqlite.insert_memory(&node).await?;
        storage.graph.add_node(node.id.clone());
        if let Some(ref vec) = embedding
            && let Err(e) = storage.vector.store_raw_embedding(&node.id, vec).await
        {
            tracing::warn!(id = %node.id.0,
                "embedding persist failed — memory stored without a vector (FTS5 still finds it): {e}");
        }

        // Python remember() step 5, restored: without it every new memory is
        // born isolated and spreading activation can never reach it (the topo
        // exploration found 23% of the store stranded this way). Non-fatal by
        // the same rule as the vector persist.
        let auto_links = match Self::auto_link_locked(&mut storage, &node).await {
            Ok(n) => n,
            Err(e) => {
                tracing::warn!("auto-link failed (non-fatal): {e}");
                0
            }
        };

        // Wave 1 HOPE bypass: self-excluded novelty + LevelClock tick + SurpriseGate quadrant
        // persisted into `latent_state` and `clock_state`.
        if let Err(e) = self
            .record_hope_bypass(&storage.sqlite, &node, embedding.as_deref())
            .await
        {
            tracing::warn!(id = %node.id.0, "HOPE bypass persist failed (non-fatal): {e}");
        }

        tracing::info!(id = %node.id.0, memory_type = ?node.memory_type,
            salience = node.salience, auto_links, "memory stored");
        Ok(node)
    }

    /// Wave 1 `A > C` Sovereign Supersede:
    /// Atomically supersedes `old_id` with `new_content` in a single SQLite transaction
    /// (NO dedup short-circuit), marking `old_id` (`valid_to = now`, `superseded_by = new_id`),
    /// inserting `new_id` (`valid_from = now`, `valid_to = None`, preserving `source:` &
    /// `anchor:core` tags), creating a `Contradicts` link (`new_id -> old_id`, weight `1.0`),
    /// writing `audit_log` (`action = "sovereign_supersede"`), and updating `PureVecIndex`
    /// (removing `old_id`, upserting `new_id`).
    pub async fn sovereign_supersede(
        &self,
        old_id: &MemoryId,
        new_content: String,
        reason: Option<String>,
        scope: &VisibilityScope,
    ) -> Result<MemoryNode> {
        let old_node = {
            let storage = self.storage.read().await;
            storage
                .sqlite
                .get_memory(old_id, scope)
                .await?
                .ok_or_else(|| {
                    anyhow::anyhow!("sovereign_supersede: memory not found: {}", old_id.0)
                })?
        };

        // Inherit sovereign provenance tags (`source:*` and `anchor:core`) verbatim.
        let inherited_tags: Vec<String> = old_node
            .tags
            .iter()
            .filter(|t| t.starts_with("source:") || t.as_str() == "anchor:core")
            .cloned()
            .collect();
        let tags_opt = if inherited_tags.is_empty() {
            None
        } else {
            Some(inherited_tags)
        };
        let owner = old_node.agent_id.clone().or_else(|| scope.agent_id.clone());

        let mut new_node = self
            .thalamus
            .evaluate_input(
                &new_content,
                Some(old_node.memory_type),
                tags_opt,
                Some(old_node.salience),
                owner,
                old_node.visibility,
            )
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "sovereign_supersede: content rejected by thalamus (under 10 chars or over 64 KiB)"
                )
            })?;

        let now = Utc::now();
        new_node = self.amygdala.apply_emotion(new_node);
        new_node.salience = old_node.salience;
        new_node.layer = self
            .thalamus
            .assign_layer(new_node.salience, new_node.memory_type);
        new_node.strength.stability = self.thalamus.initial_stability(new_node.salience);
        new_node = self.temporal.enrich_node(new_node);
        new_node.created_at = now;
        new_node.updated_at = now;
        new_node.valid_from = now;
        new_node.valid_to = None;
        new_node.superseded_by = None;

        // Lock-free passage embedding before taking the write guard.
        let embedding = self.embed_passage_lockfree(&new_node.content).await;
        let details = serde_json::json!({
            "superseded_id": old_id.0,
            "reason": reason,
        })
        .to_string();
        let actor = scope
            .agent_id
            .as_ref()
            .map(|a| a.0.as_str())
            .unwrap_or("host_sovereign");

        let mut storage = self.storage.write().await;
        let link = storage
            .sqlite
            .sovereign_supersede_tx(old_id, &new_node, now, actor, Some(&details), scope)
            .await?;
        storage.graph.add_node(new_node.id.clone());
        if let Err(e) = storage.graph.add_edge(link) {
            tracing::warn!("sovereign_supersede: graph edge mirror failed: {e}");
        }
        if let Some(ref vec) = embedding
            && let Err(e) = storage.vector.store_raw_embedding(&new_node.id, vec).await
        {
            tracing::warn!(
                id = %new_node.id.0,
                "sovereign_supersede: embedding persist failed (non-fatal): {e}"
            );
        }
        if let Err(e) = self
            .record_hope_bypass(&storage.sqlite, &new_node, embedding.as_deref())
            .await
        {
            tracing::warn!(
                id = %new_node.id.0,
                "sovereign_supersede: HOPE bypass persist failed (non-fatal): {e}"
            );
        }

        tracing::info!(
            old_id = %old_id.0,
            new_id = %new_node.id.0,
            "sovereign_supersede committed (A > C)"
        );
        Ok(new_node)
    }

    /// Inspect live HOPE runtime status (`LevelClock`, `FastMatrixHandle`, `ProjectorHandle`, recent `latent_state`s).
    pub async fn hope_status(&self) -> Result<serde_json::Value> {
        let clock_val = {
            let clock = self.hope_clock.lock().unwrap_or_else(|e| e.into_inner());
            serde_json::to_value(&*clock)?
        };
        let fm_snap = self.fast_matrix.snapshot();
        let proj_snap = self.projector.load();
        let shadow_tel = self
            .hope_shadow_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (recent, latent_index_len) = {
            let storage = self.storage.read().await;
            let recent = storage.sqlite.list_recent_latent_states(10).await?;
            let lat_len = storage.sqlite.vec_index().latent_len();
            (recent, lat_len)
        };
        Ok(serde_json::json!({
            "hope_mode": self.hope_mode().as_str(),
            "clock": clock_val,
            "projector": {
                "loaded": proj_snap.is_some(),
                "proj_version": proj_snap.as_ref().map(|p| p.proj_version).unwrap_or(0),
                "step_count": proj_snap.as_ref().map(|p| p.step_count).unwrap_or(0),
            },
            "latent_index_len": latent_index_len,
            "shadow_telemetry": shadow_tel,
            "fast_matrix": {
                "embed_model_id": fm_snap.embed_model_id,
                "proj_version": fm_snap.proj_version,
                "step_count": fm_snap.step_count,
                "energy_norm": fm_snap.energy_norm,
            },
            "recent_latent_states": recent,
        }))
    }

    // -----------------------------------------------------------------------
    // Wave 3: Autonomous Evolution Loop APIs (Fork, PAM Inward, HITL, CMS,
    // Curiosity, Sleep Consolidation, Homeostatic Tuning, and Telemetry)
    // -----------------------------------------------------------------------

    /// Generate 2 short-hop (3-step) counterfactual hypothesis branches from `parent_memory_id`.
    /// Persists both branches to `fork_branches` (isolated from formal `memories` with 7-day TTL).
    pub async fn fork_counterfactual(
        &self,
        parent_memory_id: &MemoryId,
        condition_a: &str,
        condition_b: &str,
    ) -> Result<Vec<crate::jepa::ForkBranch>> {
        let z0 = self.resolve_memory_latent_128(parent_memory_id).await?;
        let now = Utc::now();
        let branches = crate::jepa::rollout_counterfactual(
            parent_memory_id,
            &z0,
            &self.fast_matrix,
            condition_a,
            condition_b,
            now,
        )?;
        let storage = self.storage.read().await;
        for b in &branches {
            storage.sqlite.upsert_fork_branch(b).await?;
        }
        Ok(branches)
    }

    /// 128d `PAM Inward` cross-domain analogy search along `Norm(z_t - z_hat_t)`,
    /// excluding the top-5 surface semantic neighbors of `memory_id`.
    pub async fn inward_associate(
        &self,
        memory_id: &MemoryId,
        top_k: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<crate::jepa::InwardAnalogyHit>> {
        let z_t = self.resolve_memory_latent_128(memory_id).await?;
        let delta_pred = self.fast_matrix.predict(&z_t);
        let mut z_hat_t = [0.0f32; crate::hope::LATENT_DIM];
        for i in 0..crate::hope::LATENT_DIM {
            z_hat_t[i] = z_t[i] - delta_pred[i];
        }
        // If fast_matrix is zeroed, perturb z_hat_t slightly along CMS output so delta is non-degenerate.
        let diff_norm_sq: f32 = z_t
            .iter()
            .zip(z_hat_t.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        if diff_norm_sq < 1e-10 {
            z_hat_t = self.cms.load().forward(&z_t);
        }

        let storage = self.storage.read().await;
        let visible_ids: std::collections::HashSet<MemoryId> = storage
            .sqlite
            .list_memories_scoped(
                scope,
                &crate::storage::ListFilter {
                    limit: 5_000,
                    ..crate::storage::ListFilter::default()
                },
            )
            .await?
            .into_iter()
            .map(|m| m.id)
            .collect();

        let raw_hits = crate::jepa::inward_associate(
            &z_t,
            &z_hat_t,
            &storage.sqlite.vec_index(),
            std::slice::from_ref(memory_id),
            top_k,
            |id| visible_ids.contains(id),
        )?;

        let hit_ids: Vec<MemoryId> = raw_hits.iter().map(|(id, _)| id.clone()).collect();
        let nodes = storage.sqlite.get_memories_by_ids(&hit_ids, scope).await?;
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();

        let mut out = Vec::with_capacity(raw_hits.len());
        for (id, score) in raw_hits {
            if let Some(node) = node_map.get(&id) {
                out.push(crate::jepa::InwardAnalogyHit {
                    memory_id: id,
                    score,
                    content: node.content.clone(),
                    tags: node.tags.clone(),
                });
            }
        }
        Ok(out)
    }

    /// List counterfactual `ForkBranch` rows (newest first), optionally filtered by `BranchStatus`.
    pub async fn list_forks(
        &self,
        status_filter: Option<crate::jepa::BranchStatus>,
        limit: usize,
    ) -> Result<Vec<crate::jepa::ForkBranch>> {
        let storage = self.storage.read().await;
        storage
            .sqlite
            .list_fork_branches(status_filter, limit)
            .await
    }

    /// Adjudicate a `ForkBranch` via HITL (`Approve` / `Reject` / `Edit`).
    ///
    /// Strictly enforces `cerebro_math::evolution::can_mutate_anchor_core` on `anchor:core` parents.
    /// On `Approve`/`Edit`, promotes the hypothesis into a formal memory linked to its parent.
    pub async fn adjudicate_fork(
        &self,
        branch_id: &str,
        decision: crate::jepa::HitlDecision,
        is_sovereign_actor: bool,
        scope: VisibilityScope,
    ) -> Result<crate::jepa::AdjudicateOutcome> {
        let (mut branch, parent_tags) = {
            let storage = self.storage.read().await;
            let branch = storage
                .sqlite
                .get_fork_branch(branch_id)
                .await?
                .ok_or_else(|| anyhow::anyhow!("fork branch not found: {branch_id}"))?;
            let parent_tags = storage
                .sqlite
                .get_memory(&branch.parent_memory_id, &VisibilityScope::global_admin())
                .await?
                .map(|m| m.tags)
                .unwrap_or_default();
            (branch, parent_tags)
        };

        let promoted_label = crate::jepa::adjudicate_branch(
            &mut branch,
            &decision,
            &parent_tags,
            is_sovereign_actor,
        )?;

        let mut promoted_memory_id = None;
        if let Some(label) = promoted_label {
            let content = if label.len() >= 10 {
                label.clone()
            } else {
                format!("Promoted counterfactual branch: {label}")
            };
            let tags = vec![
                "fork:promoted".to_string(),
                format!("fork_parent:{}", branch.parent_memory_id.0),
            ];
            let node = self
                .remember(
                    content,
                    Some(MemoryType::Procedural),
                    Some(tags),
                    Some(0.75),
                    scope.clone(),
                )
                .await?;
            promoted_memory_id = Some(node.id);
        }

        {
            let storage = self.storage.read().await;
            storage
                .sqlite
                .update_fork_branch_status(
                    &branch.branch_id,
                    branch.status,
                    &branch.condition_label,
                )
                .await?;
            let _ = storage
                .sqlite
                .log_audit_event(
                    scope.agent_id.as_ref().map(|a| a.0.as_str()),
                    "hitl_adjudicate_fork",
                    promoted_memory_id
                        .as_ref()
                        .map(|m| m.0.as_str())
                        .or(Some(branch.parent_memory_id.0.as_str())),
                    Some(
                        &serde_json::json!({
                            "branch_id": branch.branch_id,
                            "status": branch.status.as_str(),
                            "is_sovereign_actor": is_sovereign_actor,
                        })
                        .to_string(),
                    ),
                )
                .await;
        }

        Ok(crate::jepa::AdjudicateOutcome {
            branch,
            promoted_memory_id,
        })
    }

    /// Unified HOPE + L5 + Curiosity telemetry payload matching `GET /hope/telemetry` contract.
    pub async fn hope_telemetry(&self) -> Result<serde_json::Value> {
        let (step, fast_updates, mid_updates, slow_updates) = {
            let clock = self.hope_clock.lock().unwrap_or_else(|e| e.into_inner());
            (
                clock.step(),
                clock.state("fast").map_or(0, |s| s.updates),
                clock.state("mid").map_or(0, |s| s.updates),
                clock.state("slow").map_or(0, |s| s.updates),
            )
        };
        let fm_snap = self.fast_matrix.snapshot();
        let delta_params = self.hope_delta_params();
        let l5_stats = self.l5_stats.snapshot();

        let (recent_latents, last_sleep_at, impulses) = {
            let storage = self.storage.read().await;
            let recent = storage.sqlite.list_recent_latent_states(200).await?;
            let last_sleep = storage
                .sqlite
                .load_clock_state(HOPE_GLOBAL_AGENT)
                .await?
                .and_then(|c| c.last_sleep_at)
                .map(|dt| dt.to_rfc3339());
            let memories = storage
                .sqlite
                .list_memories_scoped(
                    &VisibilityScope::global_admin(),
                    &crate::storage::ListFilter {
                        limit: 200,
                        ..crate::storage::ListFilter::default()
                    },
                )
                .await?;
            let imps = crate::hope::scan_proactive_impulses(
                &memories,
                &recent,
                Utc::now(),
                crate::hope::MAX_IMPULSES_PER_SCAN,
            );
            (recent, last_sleep, imps)
        };

        let mut topic_shift = 0u64;
        let mut novel_consistent = 0u64;
        let mut familiar_surprise = 0u64;
        let mut redundant = 0u64;
        let mut recent_points = Vec::with_capacity(recent_latents.len());

        for rec in &recent_latents {
            let norm_q = match rec.quadrant.as_str() {
                "topic_shift_explore" | "topic_shift" => {
                    topic_shift += 1;
                    "topic_shift"
                }
                "novel_consistent" => {
                    novel_consistent += 1;
                    "novel_consistent"
                }
                "familiar_surprise" => {
                    familiar_surprise += 1;
                    "familiar_surprise"
                }
                _ => {
                    redundant += 1;
                    "redundant"
                }
            };
            recent_points.push(serde_json::json!({
                "novelty": rec.novelty_score,
                "pe": rec.pe_score.unwrap_or(0.0),
                "quadrant": norm_q,
            }));
        }

        Ok(serde_json::json!({
            "active_embed_profile_id": self.active_embed_model_id(),
            "hope_mode": self.hope_mode().as_str(),
            "clock": {
                "step": step,
                "fast_updates": fast_updates,
                "mid_updates": mid_updates,
                "slow_updates": slow_updates,
                "last_sleep_at": last_sleep_at,
            },
            "fast_matrix": {
                "step_count": fm_snap.step_count,
                "energy_norm": fm_snap.energy_norm,
                "max_norm": delta_params.max_norm,
                "alpha": delta_params.alpha,
            },
            "quadrants": {
                "topic_shift": topic_shift,
                "novel_consistent": novel_consistent,
                "familiar_surprise": familiar_surprise,
                "redundant": redundant,
                "recent_points": recent_points,
            },
            "l5": {
                "basal_floor": self.l5_config.basal_floor,
                "total_checks": l5_stats.total_checks,
                "bursts": l5_stats.bursts,
                "blocked": l5_stats.blocked,
            },
            "proactive_impulses": impulses,
        }))
    }

    /// Run an idle curiosity scan for FSRS at-risk memories and high-PE cognitive blind spots
    /// (strictly bounded to <= 3 items, read-only on `anchor:core`).
    pub async fn scan_curiosity(
        &self,
        scope: &VisibilityScope,
    ) -> Result<Vec<crate::hope::ProactiveImpulse>> {
        let storage = self.storage.read().await;
        let memories = storage
            .sqlite
            .list_memories_scoped(
                scope,
                &crate::storage::ListFilter {
                    limit: 256,
                    ..crate::storage::ListFilter::default()
                },
            )
            .await?;
        let recent_latents = storage.sqlite.list_recent_latent_states(100).await?;
        Ok(crate::hope::scan_proactive_impulses(
            &memories,
            &recent_latents,
            Utc::now(),
            crate::hope::MAX_IMPULSES_PER_SCAN,
        ))
    }

    /// Execute Dream Phase 9 HOPE sleep consolidation directly.
    pub async fn run_hope_sleep(
        &self,
        scope: &VisibilityScope,
    ) -> Result<crate::hope::HopeSleepReport> {
        crate::hope::hope_sleep_consolidation(self, scope).await
    }

    /// Run bounded homeostatic tuning of `SurpriseGate` thresholds and `DeltaGateParams.alpha`
    /// (`[0.85, 0.995]` via Anneal-verified `homeostatic_clamp_alpha_bp`), never touching L5 `basal_floor`.
    pub async fn homeostatic_tune_hope(&self) -> Result<crate::hope::HomeostaticTuneReport> {
        let storage = self.storage.read().await;
        self.homeostatic_tune_with_sqlite(&storage.sqlite).await
    }

    async fn homeostatic_tune_with_sqlite(
        &self,
        sqlite: &crate::storage::SqliteStore,
    ) -> Result<crate::hope::HomeostaticTuneReport> {
        let recent_latents = sqlite.list_recent_latent_states(200).await?;
        let mut gate = self
            .hope_surprise_gate
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut params = self
            .hope_delta_params
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let report = crate::hope::curiosity::homeostatic_tune(
            &mut gate,
            &mut params,
            &recent_latents,
            self.l5_config.basal_floor,
        );
        Ok(report)
    }

    /// Resolve a 128d latent vector for `memory_id` from `latent_state`, live `ProjectorHandle`,
    /// or deterministic 384->128 folding of `memories.embedding` (fail-closed if memory missing).
    pub(crate) async fn resolve_memory_latent_128(
        &self,
        memory_id: &MemoryId,
    ) -> Result<[f32; crate::hope::LATENT_DIM]> {
        let storage = self.storage.read().await;
        // 1. Check persisted `latent_state.vec_128`
        let recent = storage.sqlite.list_recent_latent_states(512).await?;
        if let Some(rec) = recent.into_iter().find(|r| r.memory_id == *memory_id)
            && let Some(ref blob) = rec.vec_128
            && blob.len() == crate::hope::LATENT_DIM * 4
        {
            let mut z = [0.0f32; crate::hope::LATENT_DIM];
            let mut all_ok = true;
            let (chunks, _) = blob.as_chunks::<4>();
            for (dst, &chunk) in z.iter_mut().zip(chunks) {
                let val = f32::from_le_bytes(chunk);
                if !val.is_finite() {
                    all_ok = false;
                    break;
                }
                *dst = val;
            }
            if all_ok {
                return Ok(z);
            }
        }
        // 2. Fallback: load 384d embedding and project (or fold 3x128)
        let embs = storage
            .sqlite
            .get_embeddings_by_ids(
                std::slice::from_ref(memory_id),
                crate::config::EMBEDDING_DIM,
            )
            .await?;
        if let Some(raw) = embs.get(memory_id) {
            if let Ok(arr384) = <[f32; crate::jepa::PROJECTOR_IN_DIM]>::try_from(raw.as_slice())
                && let Ok(Some(z)) = self.projector.project(&arr384)
            {
                return Ok(z);
            }
            let mut folded = [0.0f32; crate::hope::LATENT_DIM];
            for (i, &val) in raw.iter().enumerate() {
                if val.is_finite() {
                    folded[i % crate::hope::LATENT_DIM] += val;
                }
            }
            if crate::jepa::math_ops::l2_normalize_in_place(&mut folded, 1e-6).is_ok() {
                return Ok(folded);
            }
        }
        // 3. Last resort: deterministic unit vector from memory content (if memory exists)
        let mem = storage
            .sqlite
            .get_memory(memory_id, &VisibilityScope::global_admin())
            .await?
            .ok_or_else(|| anyhow::anyhow!("memory not found: {}", memory_id.0))?;
        let mut z = [0.0f32; crate::hope::LATENT_DIM];
        let mut h = crate::jepa::codec::fnv1a_32(mem.content.as_bytes()) | 1;
        for slot in &mut z {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            *slot = (h as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        }
        crate::jepa::math_ops::l2_normalize_in_place(&mut z, 1e-6)?;
        Ok(z)
    }

    /// Compute the Wave 2 parallel residual equation:
    /// `s_hat_next = Norm(s_t + delta_pred + g * M_{t-1} s_t)`.
    fn compute_parallel_residual(
        &self,
        qv_384: &[f32],
        cond: crate::jepa::TransitionCondition,
    ) -> Option<ParallelResidual> {
        let arr384: [f32; crate::jepa::PROJECTOR_IN_DIM] = qv_384.try_into().ok()?;
        let s_t = self.projector.project(&arr384).ok()??;

        let mut delta_pred = [0.0f32; crate::hope::LATENT_DIM];
        let mut maturity = 0.0f32;
        if let Some(st) = self
            .jepa_snapshot()
            .ready_associative(self.jepa_config.min_steps)
            && st.predictor.embed_dim == crate::jepa::PROJECTOR_IN_DIM
        {
            maturity = st.maturity_gamma();
            if let Some(head0) = st.predictor.predict(qv_384, cond).into_iter().next()
                && let Ok(head_arr) =
                    <[f32; crate::jepa::PROJECTOR_IN_DIM]>::try_from(head0.as_slice())
                && let Ok(Some(s_pred)) = self.projector.project(&head_arr)
            {
                for i in 0..crate::hope::LATENT_DIM {
                    delta_pred[i] = s_pred[i] - s_t[i];
                }
            }
        }

        let fm_snap = self.fast_matrix.snapshot();
        let m_k = crate::hope::predict_residual(&fm_snap.weights, &s_t);
        let step_ramp = if fm_snap.step_count > 0 {
            (1.0 - (-(fm_snap.step_count as f32) / 5.0).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gate_g = (0.35 * step_ramp.max(maturity * 0.5)).clamp(0.0, 0.35);

        let cms_out = self.cms.load().forward(&s_t);
        const CMS_RESIDUAL_WEIGHT: f32 = 0.15;

        let mut s_hat_next = [0.0f32; crate::hope::LATENT_DIM];
        for i in 0..crate::hope::LATENT_DIM {
            let cms_delta = cms_out[i] - s_t[i];
            s_hat_next[i] =
                s_t[i] + delta_pred[i] + gate_g * m_k[i] + CMS_RESIDUAL_WEIGHT * cms_delta;
        }
        crate::jepa::math_ops::l2_normalize_in_place(&mut s_hat_next, 1e-6).ok()?;
        Some(ParallelResidual { s_t, s_hat_next })
    }

    fn record_shadow_pe(
        &self,
        s_t: &[f32; crate::hope::LATENT_DIM],
        s_hat_next: &[f32; crate::hope::LATENT_DIM],
    ) {
        let sim = crate::jepa::math_ops::dot_f32_8x(s_t, s_hat_next).clamp(-1.0, 1.0);
        let pe = (1.0 - sim).clamp(0.0, 2.0);
        let mut tel = self
            .hope_shadow_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tel.shadow_evals = tel.shadow_evals.saturating_add(1);
        tel.last_pe = pe;
        tel.ema_pe = if tel.shadow_evals == 1 {
            pe
        } else {
            0.9 * tel.ema_pe + 0.1 * pe
        };
    }

    async fn record_hope_bypass(
        &self,
        sqlite: &crate::storage::SqliteStore,
        node: &MemoryNode,
        embedding: Option<&[f32]>,
    ) -> Result<()> {
        let max_sim = if let Some(vec) = embedding {
            sqlite
                .vec_index()
                .search_topk(vec, 1, |id| id != &node.id)
                .ok()
                .and_then(|hits| hits.first().map(|(_, s)| *s))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let novelty = (1.0 - max_sim).clamp(0.0, 1.0);
        let pe_score = node
            .metadata
            .get("jepa_prediction_error")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let quadrant = self
            .hope_surprise_gate
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .classify(novelty, pe_score.unwrap_or(0.0));
        let track_type = if node.memory_type == MemoryType::Procedural {
            crate::hope::TrackType::ActionOutcome
        } else {
            crate::hope::TrackType::TurnTransition
        };

        let agent_key = node
            .agent_id
            .as_ref()
            .map(|a| a.0.clone())
            .unwrap_or_else(|| HOPE_GLOBAL_AGENT.to_string());
        let prev_mem_id = {
            let mut map = self.hope_prev_mem.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(agent_key.clone(), node.id.clone())
        };

        // Project 384d -> 128d latent vector when projector is loaded, persist to `latent_state`
        // + `PureVecIndex`, and perform Lookahead Value fast_matrix update on `FamiliarSurprise`.
        let mut proj_version = 0u32;
        let mut vec_128_blob: Option<Vec<u8>> = None;
        if let Some(raw_vec) = embedding
            && let Ok(arr384) = <[f32; crate::jepa::PROJECTOR_IN_DIM]>::try_from(raw_vec)
            && let Some(proj_st) = self.projector.load()
            && let Ok(s_t) = proj_st.projector.forward(&arr384)
        {
            proj_version = proj_st.proj_version;
            let mut blob = Vec::with_capacity(crate::hope::LATENT_DIM * 4);
            for &x in &s_t {
                blob.extend_from_slice(&x.to_le_bytes());
            }
            vec_128_blob = Some(blob);
            let _ = sqlite.vec_index().upsert_latent(&node.id, &s_t);

            let prev_s = {
                let mut lat_map = self
                    .hope_prev_latent
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                lat_map.insert(agent_key, s_t)
            };

            if let Some(s_prev) = prev_s {
                let mut buf = self.cms_buffer.lock().unwrap_or_else(|e| e.into_inner());
                buf.push("fast", s_prev, s_t);
            }

            let mode = self.hope_mode();
            if mode != crate::config::HopeRuntimeMode::Bypass
                && quadrant == crate::hope::Quadrant::FamiliarSurprise
                && let Some(s_prev) = prev_s
            {
                let mut delta_pred = [0.0f32; crate::hope::LATENT_DIM];
                if let Some(jepa_st) = self
                    .jepa_snapshot()
                    .ready_associative(self.jepa_config.min_steps)
                    && jepa_st.predictor.embed_dim == crate::jepa::PROJECTOR_IN_DIM
                    && let Some(head0) = jepa_st
                        .predictor
                        .predict(raw_vec, crate::jepa::TransitionCondition::TemporalNext)
                        .into_iter()
                        .next()
                    && let Ok(head_arr) =
                        <[f32; crate::jepa::PROJECTOR_IN_DIM]>::try_from(head0.as_slice())
                    && let Ok(s_pred) = proj_st.projector.forward(&head_arr)
                {
                    for i in 0..crate::hope::LATENT_DIM {
                        delta_pred[i] = s_pred[i] - s_prev[i];
                    }
                }
                let mut v_t = [0.0f32; crate::hope::LATENT_DIM];
                for i in 0..crate::hope::LATENT_DIM {
                    v_t[i] = (s_t[i] - s_prev[i]) - delta_pred[i];
                }
                if let Err(e) = self
                    .fast_matrix
                    .update(&s_prev, &v_t, self.hope_delta_params())
                {
                    tracing::warn!(id = %node.id.0, "fast_matrix lookahead update skipped: {e}");
                }
            }
            // Note: `Quadrant::TopicShiftExplore` intentionally NEVER penalizes `fast_matrix`.
        }

        let (clock_json, fast_cms_batch, mid_due) = {
            let mut clock = self.hope_clock.lock().unwrap_or_else(|e| e.into_inner());
            clock.tick();
            let fast_batch = {
                let mut buf = self.cms_buffer.lock().unwrap_or_else(|e| e.into_inner());
                buf.drain_ready(&mut clock, "fast").ok().flatten()
            };
            if fast_batch.is_none() && clock.should_update("fast").unwrap_or(false) {
                let _ = clock.record_update("fast");
            }
            let mid_due = clock.should_update("mid").unwrap_or(false);
            if mid_due {
                let _ = clock.record_update("mid");
            }
            (serde_json::to_string(&*clock)?, fast_batch, mid_due)
        };

        if let Some(batch) = fast_cms_batch
            && let Err(e) = self.cms.load().train_level_batch("fast", &batch, 0.02)
        {
            tracing::warn!("fast CMS online batch update skipped: {e}");
        }

        let now = Utc::now();
        let latent_rec = crate::storage::sqlite::LatentStateRecord {
            memory_id: node.id.clone(),
            proj_version,
            vec_128: vec_128_blob,
            novelty_score: novelty,
            pe_score,
            quadrant: quadrant.as_str().to_string(),
            prev_mem_id,
            track_type: track_type.as_str().to_string(),
            branch_status: "committed".to_string(),
            created_at: now,
        };
        sqlite.upsert_latent_state(&latent_rec).await?;

        if mid_due && let Err(e) = self.homeostatic_tune_with_sqlite(sqlite).await {
            tracing::warn!("mid-tick homeostatic tuning skipped: {e}");
        }

        let active_model = self
            .active_embed_model_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let clock_rec = crate::storage::sqlite::ClockStateRecord {
            agent_id: HOPE_GLOBAL_AGENT.to_string(),
            active_embed_model_id: active_model,
            embed_dim: crate::config::EMBEDDING_DIM as u32,
            clock_json,
            last_sleep_at: None,
            updated_at: now,
        };
        sqlite.save_clock_state(&clock_rec).await?;
        Ok(())
    }

    /// Encoding-time auto-link (own write guard) — the retrofit entry point
    /// for memories stored before the pass existed (`cerebro autolink`).
    pub async fn auto_link(&self, node: &MemoryNode) -> Result<usize> {
        let mut storage = self.storage.write().await;
        Self::auto_link_locked(&mut storage, node).await
    }

    /// Port of Python's encoding-time link passes (`auto_link_on_store` tag
    /// links + `create_semantic_links` concept links + `create_affective_links`),
    /// folded into one call under the caller's write guard. Scope is derived
    /// from the node's owner exactly like Python (`_scope_sql(agent_id)`), so
    /// another agent's private memories never become link partners.
    ///
    /// Deliberate deviations, both documented in FINDINGS-1: bookkeeping tags
    /// (`session_note`, `priority:*`, …) never link — Python linked on ALL
    /// tags, which is how its 269 session notes inter-linked into a hairball;
    /// and concept candidates come from one combined query taking the
    /// strongest overlaps instead of Python's per-concept LIMIT loop (same
    /// weight formula, deterministic). Weights are Python's exactly:
    /// tags min(0.3 + 0.1·overlap, 0.8); concepts min(0.3 + 0.15·overlap, 0.9);
    /// affect max(0.3, 0.7 − |Δintensity|·0.5), top-salience partners, ≤3.
    async fn auto_link_locked(
        storage: &mut StorageCoordinator,
        node: &MemoryNode,
    ) -> Result<usize> {
        use crate::engines::dream::is_structural_tag;

        // H-11: an ownerless `Shared` memory must link only to `Shared` memories,
        // never to any agent's `Private` or `Thread` rows.
        let scope = match &node.agent_id {
            Some(a) => VisibilityScope::for_agent(a.clone()),
            None => VisibilityScope::shared_only(),
        };
        let now = Utc::now();
        let mut created = 0usize;
        let mut semantic_partners: std::collections::HashSet<MemoryId> =
            std::collections::HashSet::new();

        let push_link = |storage_links: &mut Vec<AssociativeLink>,
                         target: MemoryId,
                         link_type: crate::types::LinkType,
                         weight: f32| {
            storage_links.push(AssociativeLink {
                source_id: node.id.clone(),
                target_id: target,
                link_type,
                weight,
                created_at: now,
                last_traversed: None,
                traversal_count: 0,
            });
        };
        let mut links: Vec<AssociativeLink> = Vec::new();

        // Pass 1 — shared topical tags → semantic (Python weight formula).
        let topical: Vec<String> = node
            .tags
            .iter()
            .filter(|t| !is_structural_tag(t))
            .cloned()
            .collect();
        if !topical.is_empty() {
            let tag_set: std::collections::HashSet<&str> =
                topical.iter().map(String::as_str).collect();
            for (id, other_tags) in storage
                .sqlite
                .find_by_any_tag(&node.id, &topical, &scope, 5)
                .await?
            {
                let overlap = other_tags
                    .iter()
                    .filter(|t| tag_set.contains(t.as_str()))
                    .count();
                if overlap > 0 && semantic_partners.insert(id.clone()) {
                    let weight = (0.3 + 0.1 * overlap as f32).min(0.8);
                    push_link(&mut links, id, crate::types::LinkType::Semantic, weight);
                }
            }
        }

        // Pass 2 — shared concepts → semantic; strongest overlaps win the
        // (bounded) slots, pairs already tag-linked are skipped (Python's
        // ensure_link first-wins).
        let concepts: Vec<String> = node
            .metadata
            .get("concepts")
            .and_then(|c| serde_json::from_value(c.clone()).ok())
            .unwrap_or_default();
        if !concepts.is_empty() {
            let concept_set: std::collections::HashSet<&str> =
                concepts.iter().map(String::as_str).collect();
            let mut scored: Vec<(MemoryId, usize)> = storage
                .sqlite
                .find_by_any_concept(&node.id, &concepts, &scope, 15)
                .await?
                .into_iter()
                .filter(|(id, _)| !semantic_partners.contains(id))
                .map(|(id, other)| {
                    let overlap = other
                        .iter()
                        .filter(|c| concept_set.contains(c.as_str()))
                        .count();
                    (id, overlap)
                })
                .filter(|(_, overlap)| *overlap > 0)
                .collect();
            scored.sort_by_key(|(_, overlap)| std::cmp::Reverse(*overlap));
            for (id, overlap) in scored.into_iter().take(5) {
                if semantic_partners.insert(id.clone()) {
                    let weight = (0.3 + 0.15 * overlap as f32).min(0.9);
                    push_link(&mut links, id, crate::types::LinkType::Semantic, weight);
                }
            }
        }

        // Pass 3 — same emotional valence → affective, top-salience partners.
        // Skip `Neutral` so multilingual / neutral text is never falsely linked
        // into 0.7-weight affective hairballs.
        if let Some(valence) = &node.emotional_valence
            && *valence != crate::types::EmotionalValence::Neutral
        {
            let valence_str = serde_json::to_value(valence)?
                .as_str()
                .map(str::to_string)
                .unwrap_or_default();
            for (id, intensity) in storage
                .sqlite
                .find_same_valence(&node.id, &valence_str, &scope, 3)
                .await?
            {
                let weight = (0.7 - (node.emotional_intensity - intensity).abs() * 0.5).max(0.3);
                push_link(&mut links, id, crate::types::LinkType::Affective, weight);
            }
        }

        for link in links {
            storage.sqlite.insert_link(&link).await?;
            if let Err(e) = storage.graph.add_edge(link.clone()) {
                tracing::warn!("auto-link graph mirror failed (rebuild heals): {e}");
            }
            created += 1;
        }
        Ok(created)
    }

    /// Atomically hot-swap the active embedding profile via the 4-step `VectorStore`
    /// protocol (`GAP-1`): loads the new model, backs up SQLite (`VACUUM INTO`), clears
    /// `PureVecIndex` + stale `jepa_models`, swaps `ArcSwapOption`, re-embeds all live
    /// memories in batches of 64, and resets in-memory JEPA/trajectory state when switched.
    pub async fn switch_embedding_profile(
        &self,
        profile: &EmbeddingProfile,
    ) -> Result<SwitchProfileReport> {
        self.switch_embedding_profile_with_options(profile, false)
            .await
    }

    /// Same as `switch_embedding_profile`, with an explicit `force` flag.
    pub async fn switch_embedding_profile_with_options(
        &self,
        profile: &EmbeddingProfile,
        force: bool,
    ) -> Result<SwitchProfileReport> {
        let report = if profile.tier == 0 || profile.id.eq_ignore_ascii_case("none") {
            let old_profile_id = Some(self.active_embed_model_id());
            if force || old_profile_id.as_deref() != Some(profile.id.as_str()) {
                let storage = self.storage.read().await;
                storage.sqlite.vec_index().clear_all();
            }
            SwitchProfileReport {
                old_profile_id,
                new_profile_id: profile.id.clone(),
                reembedded_count: 0,
                backup_path: None,
            }
        } else {
            let storage = self.storage.read().await;
            storage
                .vector
                .switch_embedding_profile_with_options(&storage.sqlite, profile, force)
                .await?
        };

        let switched = force || report.old_profile_id.as_deref() != Some(profile.id.as_str());
        if switched {
            self.jepa.store(Arc::new(crate::jepa::JepaRegistry {
                enabled: self.jepa_config.enabled,
                associative: None,
                cerebellum: None,
                vision_bridge: None,
            }));
            {
                let mut traj = self.trajectory.lock().unwrap_or_else(|e| e.into_inner());
                *traj = crate::jepa::TrajectoryBuffer::new();
            }
            let _archived = self
                .fast_matrix
                .reset_on_coordinate_shift(profile.id.clone(), 0);
            self.projector.clear();
            let cms_seed = u64::from(crate::jepa::codec::fnv1a_32(profile.id.as_bytes())) ^ 2026;
            self.cms
                .store(Arc::new(crate::hope::CmsHandle::new(cms_seed)));
            {
                let mut buf = self.cms_buffer.lock().unwrap_or_else(|e| e.into_inner());
                *buf = crate::hope::CmsChunkBuffer::default();
            }
            {
                let mut lat_map = self
                    .hope_prev_latent
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                lat_map.clear();
            }
            {
                let mut active = self
                    .active_embed_model_id
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                *active = profile.id.clone();
            }
            let snap = self.fast_matrix.snapshot();
            let now = Utc::now();
            let fm_rec = crate::storage::sqlite::FastMatrixRecord {
                agent_id: HOPE_GLOBAL_AGENT.to_string(),
                embed_model_id: snap.embed_model_id.clone(),
                proj_version: snap.proj_version,
                matrix_blob: snap.weights_to_le_bytes(),
                momentum_blob: snap.momentum_to_le_bytes(),
                step_count: snap.step_count,
                energy_norm: snap.energy_norm,
                updated_at: now,
            };
            let clock_json = {
                let clock = self.hope_clock.lock().unwrap_or_else(|e| e.into_inner());
                serde_json::to_string(&*clock)?
            };
            let clock_rec = crate::storage::sqlite::ClockStateRecord {
                agent_id: HOPE_GLOBAL_AGENT.to_string(),
                active_embed_model_id: profile.id.clone(),
                embed_dim: profile.target_dim as u32,
                clock_json,
                last_sleep_at: None,
                updated_at: now,
            };
            let storage = self.storage.read().await;
            storage.sqlite.save_fast_matrix(&fm_rec).await?;
            storage.sqlite.save_clock_state(&clock_rec).await?;
        }

        Ok(report)
    }

    /// Compute a query embedding with NO storage lock held (CB-007/CB-019): clone
    /// the embedder handle under a brief read guard, run `embed_query` lock-free
    /// (applying asymmetric `query: ` prefixes for E5 profiles).
    /// `None` = no embedder (Nano tier) or a failed embed — logged, non-fatal;
    /// callers degrade to FTS5/vector-less behaviour.
    pub(crate) async fn embed_query_lockfree(&self, text: &str) -> Option<Vec<f32>> {
        let embedder = self.storage.read().await.vector.embedder_handle()?;
        match embedder.embed_query(text).await {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::warn!("query embedding failed (non-fatal): {e}");
                None
            }
        }
    }

    /// Compute a passage embedding with NO storage lock held (CB-007/CB-019): clone
    /// the embedder handle under a brief read guard, run `embed_passage` lock-free
    /// (applying asymmetric `passage: ` prefixes for E5 profiles).
    /// `None` = no embedder (Nano tier) or a failed embed — logged, non-fatal.
    pub(crate) async fn embed_passage_lockfree(&self, text: &str) -> Option<Vec<f32>> {
        let embedder = self.storage.read().await.vector.embedder_handle()?;
        match embedder.embed_passage(text).await {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::warn!("passage embedding failed (non-fatal): {e}");
                None
            }
        }
    }

    /// Refresh the in-memory graph if ANOTHER process committed to the shared
    /// database since it was last built (CB-003 — cerebro-mcp and cerebro-api
    /// each hold their own graph over one SQLite file). Two-phase: a cheap
    /// `PRAGMA data_version` check under the read guard; only when stale do we
    /// take the write guard and rebuild (which re-checks, so a racing caller
    /// that already refreshed makes it a no-op). Own-process writes never
    /// trigger this — the pragma only moves on foreign commits, and own writes
    /// maintain the graph incrementally.
    pub async fn refresh_graph_if_stale(&self) -> Result<()> {
        let stale = self.storage.read().await.graph_is_stale().await?;
        if stale {
            let pending_jepa = {
                let mut storage = self.storage.write().await;
                storage.refresh_graph().await?;
                storage.take_pending_jepa_reload()
            };
            if self.jepa_config.enabled && !pending_jepa.is_empty() {
                let fresh = {
                    let storage = self.storage.read().await;
                    load_jepa_registry_from_sqlite(&storage.sqlite, &self.jepa_config).await
                };
                self.jepa.store(Arc::new(fresh));
            }
        }
        Ok(())
    }

    /// Recall memories matching a query string (excludes superseded `valid_to IS NOT NULL` rows).
    ///
    /// Pipeline: vector/FTS5 search → spreading activation → bulk SQLite load
    ///           → prefrontal ranking → top-k return
    pub async fn recall(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32)>> {
        Ok(self.recall_traced(query, k, scope).await?.0)
    }

    /// Recall memories with explicit bi-temporal history control (`include_superseded`).
    /// When `include_superseded == false`, behaves identically to `recall()` (`valid_to IS NULL`).
    /// When `include_superseded == true`, returns both current and superseded historical facts.
    pub async fn recall_with_history(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
        include_superseded: bool,
    ) -> Result<Vec<(MemoryNode, f32)>> {
        Ok(self
            .recall_traced_with_options(query, k, scope, include_superseded)
            .await?
            .0)
    }

    /// `recall` plus the observable anatomy of the act (Lucida U2, the
    /// Thought lens): the search seeds with their similarities, every
    /// contributing spread walk in firing order, and the post-spread
    /// activation map. The trace is a RECORDING, not a different pipeline —
    /// same math, same reinforcement writes (watching a thought is still
    /// thinking it: the top-k are ACT-R/FSRS-reinforced and walked links are
    /// stamped, exactly as in a plain recall).
    pub async fn recall_traced(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        self.recall_traced_with_options(query, k, scope, false)
            .await
    }

    /// `recall_traced` with explicit bi-temporal `include_superseded` toggle.
    pub async fn recall_traced_with_options(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
        include_superseded: bool,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        if k == 0 {
            return Ok((vec![], RecallTrace::default()));
        }
        self.refresh_graph_if_stale().await?;
        let query_vec = self.embed_query_lockfree(query).await;
        self.recall_with_embedding_opts(query, query_vec.as_deref(), k, scope, include_superseded)
            .await
    }

    /// Dual-channel recall given an optional pre-computed query vector (`RFC-JEPA-02` §1).
    ///
    /// Combines Channel A (direct vector/FTS5 seeds) with Channel B (Micro-JEPA
    /// multi-head `CausalLink` phantom-hop seeds discounted by $\gamma_{\text{mat}}$,
    /// `J-S2`/`J-S3`) under the exact same `VisibilityScope` SQL & spreading gates (`D5`).
    pub async fn recall_with_embedding(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        self.recall_with_embedding_opts(query, query_vec, k, scope, false)
            .await
    }

    async fn recall_with_embedding_opts(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        k: usize,
        scope: VisibilityScope,
        include_superseded: bool,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        if k == 0 {
            return Ok((vec![], RecallTrace::default()));
        }
        let k = k.min(200);
        self.refresh_graph_if_stale().await?;

        // Lock-free Micro-JEPA & HOPE parallel residual forward pass before acquiring `storage.read()` (`PF-07`).
        let hope_mode = self.hope_mode();
        let qv_norm = query_vec.and_then(crate::jepa::l2_normalize_checked);
        let hope_residual = if hope_mode != crate::config::HopeRuntimeMode::Bypass {
            qv_norm.as_deref().and_then(|qv| {
                self.compute_parallel_residual(qv, crate::jepa::TransitionCondition::CausalLink)
            })
        } else {
            None
        };
        if hope_mode == crate::config::HopeRuntimeMode::Shadow
            && let Some(ref res) = hope_residual
        {
            self.record_shadow_pe(&res.s_t, &res.s_hat_next);
        }
        let jepa_pred = qv_norm.as_ref().and_then(|qv| {
            let st = self
                .jepa_snapshot()
                .ready_associative(self.jepa_config.min_steps)?;
            if st.predictor.embed_dim != qv.len() {
                return None;
            }
            let gamma = st.maturity_gamma();
            if gamma <= 0.0 {
                return None;
            }
            let heads = st
                .predictor
                .predict(qv, crate::jepa::TransitionCondition::CausalLink);
            Some((heads, gamma, st.predictor.embed_dim))
        });

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();

        // 1a. Channel A — direct semantic / FTS5 candidates
        let mut candidates = storage
            .vector
            .search_seeded(
                query,
                k.saturating_mul(5),
                scope_sql,
                &scope_params,
                query_vec,
            )
            .await?;
        // For historical queries, also merge FTS5 hits so superseded memories (evicted from
        // active `PureVecIndex`) remain directly discoverable by keyword even when embeddings are on.
        if include_superseded && query_vec.is_some() {
            let fts_hits = storage
                .vector
                .search_seeded(query, k.saturating_mul(5), scope_sql, &scope_params, None)
                .await?;
            let seen: std::collections::HashSet<MemoryId> =
                candidates.iter().map(|(id, _)| id.clone()).collect();
            for (id, score) in fts_hits {
                if !seen.contains(&id) {
                    candidates.push((id, score));
                }
            }
        }

        // 1b. Channel B — JEPA phantom-hop seeds (`PF-05`, `J-S2`)
        let mut jepa_seed_map: HashMap<MemoryId, f32> = HashMap::new();
        if storage.vector.is_vec_available()
            && let Some((ref pred_heads, gamma, _)) = jepa_pred
        {
            let per_head = self.jepa_config.recall_seeds_per_head;
            for head_vec in pred_heads {
                let hits = storage
                    .vector
                    .search_by_vector(head_vec, per_head, scope_sql, &scope_params)
                    .await?;
                for (mid, sim) in hits {
                    let discounted = (gamma * sim).clamp(0.0, 1.0);
                    if discounted >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                        let entry = jepa_seed_map.entry(mid).or_insert(0.0);
                        if discounted > *entry {
                            *entry = discounted;
                        }
                    }
                }
            }
        }

        // 1c. Wave 2 Active 128d latent phantom-hop candidates (strictly skipped in Bypass/Shadow).
        let mut latent_phantom_map: HashMap<MemoryId, f32> = HashMap::new();
        if hope_mode == crate::config::HopeRuntimeMode::Active
            && let Some(ref res) = hope_residual
            && let Ok(lat_hits) = storage.sqlite.vec_index().search_latent_topk(
                &res.s_hat_next,
                k.saturating_mul(2).max(4),
                |_| true,
            )
        {
            for (mid, lat_sim) in lat_hits {
                if lat_sim >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                    let entry = latent_phantom_map.entry(mid).or_insert(0.0);
                    if lat_sim > *entry {
                        *entry = lat_sim;
                    }
                }
            }
        }

        if candidates.is_empty() && jepa_seed_map.is_empty() && latent_phantom_map.is_empty() {
            return Ok((vec![], RecallTrace::default()));
        }

        // 2. Unified spreading activation frontier (Channel A + gamma-discounted Channel B, `J-S2`).
        // Exclude sub-threshold (`< 0.05`) `vec0` KNN tail entries from `seeds` so `0.0`-similarity
        // neighbors don't pre-occupy `activated` as Hop-0 seeds and block Hop-2 `next_frontier` spread!
        let mut seed_weights_by_idx: HashMap<NodeIndex, f32> = HashMap::new();
        for (id, sim) in &candidates {
            if *sim < crate::config::SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *sim > *e {
                    *e = *sim;
                }
            }
        }
        for (id, disc_sim) in &jepa_seed_map {
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *disc_sim > *e {
                    *e = *disc_sim;
                }
            }
        }
        let mut seeds: Vec<(NodeIndex, f32)> = seed_weights_by_idx.into_iter().collect();
        seeds.sort_by_key(|&(idx, _)| idx.index());

        // Scope-visibility map (C-RS-003 / H-11), bounded to the reachable frontier (CB-008).
        let frontier = crate::activation::reachable_frontier(&storage.graph.graph, &seeds);
        let visible_nodes: HashMap<NodeIndex, bool> =
            if scope.agent_id.is_none() && !scope.shared_only && scope.include_private_global {
                frontier.iter().map(|&idx| (idx, true)).collect()
            } else {
                let frontier_ids: Vec<MemoryId> = frontier
                    .iter()
                    .filter_map(|&idx| storage.graph.graph.node_weight(idx).cloned())
                    .collect();
                let vis_meta = storage.sqlite.get_visibility_meta(&frontier_ids).await?;
                frontier
                    .iter()
                    .map(|&idx| {
                        let visible = match storage
                            .graph
                            .graph
                            .node_weight(idx)
                            .and_then(|id| vis_meta.get(id))
                        {
                            Some((vis, owner)) => scope.can_access(*vis, owner.as_ref()),
                            None => false,
                        };
                        (idx, visible)
                    })
                    .collect()
            };
        let (activated, events) = spread_events(&storage.graph.graph, &seeds, &visible_nodes);

        // Wire-ready trace filtered strictly to `visible_nodes` (`H-11`, `J-S5`).
        // Note (`L2`, `MSG-003` #1): traversal stamping & waking spine-head LTP are deferred
        // until AFTER `top-k` selection below so 2-hop BFS splash never prematurely increments
        // `traversal_count` on non-contributing nascent REM spines!
        let is_vis = |idx: NodeIndex| visible_nodes.get(&idx).copied().unwrap_or(false);
        let id_of = |idx: NodeIndex| storage.graph.graph.node_weight(idx).cloned();
        let trace_events: Vec<RecallTraceEvent> = events
            .iter()
            .filter(|e| is_vis(e.source) && is_vis(e.target))
            .filter_map(|e| {
                Some(RecallTraceEvent {
                    hop: e.hop,
                    source: id_of(e.source)?,
                    target: id_of(e.target)?,
                    amount: e.amount,
                })
            })
            .collect();

        // 3. Build score maps and union ID set
        let trace_seeds: Vec<(MemoryId, f32)> = candidates.clone();
        let mut trace_jepa_seeds: Vec<(MemoryId, f32)> = jepa_seed_map
            .iter()
            .map(|(id, &s)| (id.clone(), s))
            .collect();
        trace_jepa_seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));

        let mut sims_map: HashMap<MemoryId, f32> = candidates.into_iter().collect();
        for (id, disc_sim) in jepa_seed_map {
            let e = sims_map.entry(id).or_insert(0.0);
            if disc_sim > *e {
                *e = disc_sim;
            }
        }
        let assoc_map: HashMap<MemoryId, f32> = activated
            .into_iter()
            .filter(|&(idx, _)| is_vis(idx))
            .filter_map(|(idx, score)| {
                storage
                    .graph
                    .graph
                    .node_weight(idx)
                    .map(|id| (id.clone(), score))
            })
            .collect();
        let mut trace = RecallTrace {
            seeds: trace_seeds,
            jepa_seeds: trace_jepa_seeds,
            apical_bursts: Vec::new(),
            events: trace_events,
            activated: assoc_map.iter().map(|(id, s)| (id.clone(), *s)).collect(),
        };

        let mut all_ids: Vec<MemoryId> = sims_map.keys().cloned().collect();
        for id in assoc_map.keys() {
            if !sims_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }
        for id in latent_phantom_map.keys() {
            if !sims_map.contains_key(id) && !assoc_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }

        let apical_tuft = self.assemble_apical_tuft(&storage.sqlite, &scope).await?;
        let emb_map = if qv_norm.is_some() || apical_tuft.is_some() {
            storage
                .sqlite
                .get_embeddings_by_ids(&all_ids, crate::config::EMBEDDING_DIM)
                .await?
        } else {
            HashMap::new()
        };

        // Confidence-discounted `effective_vector_sim` across all candidates (`RFC-JEPA-02` §1, `PF-05`).
        if let Some(ref qv) = qv_norm {
            for id in &all_ids {
                if let Some(raw_m) = emb_map.get(id)
                    && let Some(sm) = crate::jepa::l2_normalize_checked(raw_m)
                {
                    let base = sims_map.get(id).copied().unwrap_or(0.0);
                    let direct = crate::storage::vector::cosine(qv, &sm)
                        .clamp(0.0, 1.0)
                        .max(base);
                    let mut eff = if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                        let jepa_best = pred_heads
                            .iter()
                            .map(|h| crate::storage::vector::cosine(h, &sm))
                            .fold(0.0f32, f32::max)
                            .clamp(0.0, 1.0);
                        direct.max(gamma * jepa_best)
                    } else {
                        direct
                    };
                    // Wave 2 Active 128d residual fusion gated strictly through Layer-5
                    // apical-basal coincidence floor (`basal <= basal_floor => mult == 1.0`).
                    if hope_mode == crate::config::HopeRuntimeMode::Active
                        && let Some(&lat_sim) = latent_phantom_map.get(id)
                    {
                        let g_l5 = crate::activation::apical_burst_multiplier(
                            direct,
                            lat_sim,
                            self.l5_config.apical_gain,
                            self.l5_config.basal_floor,
                        );
                        self.l5_stats
                            .record(g_l5, direct, self.l5_config.basal_floor);
                        if g_l5 > 1.0 {
                            eff = (eff * g_l5).clamp(0.0, 1.0);
                        }
                    }
                    sims_map.insert(id.clone(), eff);
                }
            }
        }

        // 4. Bulk-load full nodes (default bi-temporal gate: hide `valid_to IS NOT NULL`)
        let mut nodes = storage.sqlite.get_memories_by_ids(&all_ids, &scope).await?;
        if !include_superseded {
            nodes.retain(|n| n.valid_to.is_none());
        }
        // Apply any in-flight async recall reinforcements for read-your-own-writes consistency.
        {
            let pending = self
                .pending_reinforcements
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for node in &mut nodes {
                    if let Some(p) = pending.get(&node.id)
                        && p.access_count > node.access_count
                    {
                        node.access_count = p.access_count;
                        node.access_times = p.access_times.clone();
                        node.strength.stability = p.stability;
                        node.strength.difficulty = p.difficulty;
                        node.strength.last_review = p.last_review;
                    }
                }
            }
        }

        // 5. Base prefrontal ranking + Layer-5 apical-basal coincidence amplification (`L1`, `D16`).
        let base_ranked = self
            .prefrontal
            .rank_results(&nodes, Some(&sims_map), Some(&assoc_map));
        let (ranked_l5, bursts) =
            self.apply_l5_apical_ranking(base_ranked, &sims_map, &emb_map, apical_tuft.as_ref());
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();

        let mut results: Vec<(MemoryNode, f32)> = Vec::with_capacity(k.min(ranked_l5.len()));
        for (id, wire_score) in ranked_l5.into_iter().take(k) {
            if let Some(n) = node_map.get(&id) {
                if let Some(&g_l5) = bursts.get(&id)
                    && g_l5 > 1.05
                {
                    trace.apical_bursts.push((id.clone(), g_l5));
                }
                results.push((n.clone(), wire_score));
            }
        }

        // Reinforcement (ACT-R + FSRS) on returned top-k.
        let now = Utc::now();
        for (node, _) in results.iter_mut() {
            node.record_access(now);
            node.record_recall_review(now);
        }
        let reinforcements: Vec<(MemoryId, u32, String, f32, f32, Option<String>)> = results
            .iter()
            .map(|(n, _)| {
                let times =
                    serde_json::to_string(&n.access_times).unwrap_or_else(|_| "[]".to_string());
                (
                    n.id.clone(),
                    n.access_count,
                    times,
                    n.strength.stability,
                    n.strength.difficulty,
                    n.strength.last_review.map(|dt| dt.to_rfc3339()),
                )
            })
            .collect();
        if !reinforcements.is_empty() {
            {
                let mut pending = self
                    .pending_reinforcements
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for (n, _) in &results {
                    let should_insert = pending
                        .get(&n.id)
                        .is_none_or(|prev| n.access_count >= prev.access_count);
                    if should_insert {
                        pending.insert(
                            n.id.clone(),
                            PendingReinforcement {
                                access_count: n.access_count,
                                access_times: n.access_times.clone(),
                                stability: n.strength.stability,
                                difficulty: n.strength.difficulty,
                                last_review: n.strength.last_review,
                            },
                        );
                    }
                }
            }
            let storage_bg = Arc::clone(&self.storage);
            let pending_bg = Arc::clone(&self.pending_reinforcements);
            tokio::spawn(async move {
                let res = {
                    let storage = storage_bg.read().await;
                    storage.sqlite.record_accesses(&reinforcements).await
                };
                if let Err(e) = res {
                    tracing::warn!("background recall reinforcement failed: {e}");
                } else {
                    let mut pending = pending_bg.lock().unwrap_or_else(|e| e.into_inner());
                    for (id, count, ..) in &reinforcements {
                        if pending.get(id).is_some_and(|p| p.access_count <= *count) {
                            pending.remove(id);
                        }
                    }
                }
            });
        }

        // 6. Layer-5 Waking Spine-Head Maturation (LTP) & BFS-Splash-Safe Traversal Stamping
        // (`L2`, `MSG-003` #1, `MSG-004` Guard #1):
        // - Up to 4 walked edges that directly reach `top-k` OR act as a Hop-1 bridge into a
        //   Hop-2 `top-k` hit (`seed --e1--> mid --e2--> hit`) receive LTP maturation.
        // - Non-`top-k` nascent REM spines (`is_nascent_spine()`) are NOT traversal-bumped by
        //   incidental BFS splash so unused bridges remain eligible for 7-day pruning.
        let (ltp_updates, plain_traversals) = {
            let top_k_scores: HashMap<MemoryId, f32> =
                results.iter().map(|(n, s)| (n.id.clone(), *s)).collect();

            // Map `mid` NodeIndex -> best downstream top-k score reached on Hop 2.
            let mut hop2_assist_scores: HashMap<NodeIndex, f32> = HashMap::new();
            for e in &events {
                if e.hop == 2
                    && is_vis(e.source)
                    && is_vis(e.target)
                    && let Some(tid) = id_of(e.target)
                    && let Some(&sc) = top_k_scores.get(&tid)
                {
                    let entry = hop2_assist_scores.entry(e.source).or_insert(0.0);
                    if sc > *entry {
                        *entry = sc;
                    }
                }
            }

            // Collect best `(tier, score)` per contributing walked EdgeIndex (`tier 0` = direct, `tier 1` = hop-1 assist).
            let mut contrib_by_edge: HashMap<petgraph::graph::EdgeIndex, (u8, f32)> =
                HashMap::new();
            if self.l5_config.enabled {
                for e in &events {
                    if !is_vis(e.source) || !is_vis(e.target) {
                        continue;
                    }
                    let direct_hit = id_of(e.target)
                        .and_then(|tid| top_k_scores.get(&tid).copied())
                        .map(|sc| (0u8, sc));
                    let hop1_assist = if e.hop == 1 {
                        hop2_assist_scores
                            .get(&e.target)
                            .copied()
                            .map(|sc| (1u8, sc))
                    } else {
                        None
                    };
                    let candidate = match (direct_hit, hop1_assist) {
                        (Some(d), _) => Some(d),
                        (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                    if let Some((tier, sc)) = candidate {
                        let cur = contrib_by_edge.entry(e.edge).or_insert((u8::MAX, -1.0));
                        if tier < cur.0 || (tier == cur.0 && sc > cur.1) {
                            *cur = (tier, sc);
                        }
                    }
                }
            }

            let mut ranked_edges: Vec<(petgraph::graph::EdgeIndex, u8, f32)> = contrib_by_edge
                .into_iter()
                .map(|(eidx, (tier, sc))| (eidx, tier, sc))
                .collect();
            ranked_edges.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.index().cmp(&b.0.index()))
            });
            let ltp_set: std::collections::HashSet<petgraph::graph::EdgeIndex> = ranked_edges
                .into_iter()
                .take(4)
                .map(|(eidx, _, _)| eidx)
                .collect();

            let mut seen_edges: std::collections::HashSet<petgraph::graph::EdgeIndex> =
                std::collections::HashSet::new();
            let mut ltp_out = Vec::new();
            let mut plain_out = Vec::new();
            for e in &events {
                if !seen_edges.insert(e.edge) {
                    continue;
                }
                let Some(link) = storage.graph.graph.edge_weight(e.edge) else {
                    continue;
                };
                if self.l5_config.enabled && ltp_set.contains(&e.edge) {
                    let nascent = link.is_nascent_spine();
                    let new_weight = if nascent {
                        (link.weight + self.l5_config.spine_ltp_delta).min(0.85)
                    } else {
                        (link.weight + 0.02).min(0.95)
                    };
                    ltp_out.push(crate::storage::WakingLtpUpdate {
                        source_id: link.source_id.clone(),
                        target_id: link.target_id.clone(),
                        link_type: link.link_type,
                        new_weight,
                        graduated_nascent: nascent,
                    });
                } else if self.l5_config.enabled && link.is_nascent_spine() {
                    // BFS-splash guard: non-top-k nascent REM spine stays `traversal_count == 0`.
                    continue;
                } else {
                    plain_out.push((
                        link.source_id.clone(),
                        link.target_id.clone(),
                        link.link_type,
                    ));
                }
            }
            (ltp_out, plain_out)
        };
        drop(storage);

        if !ltp_updates.is_empty() || !plain_traversals.is_empty() {
            let mut storage_w = self.storage.write().await;
            storage_w
                .apply_waking_edge_updates(
                    &ltp_updates,
                    &plain_traversals,
                    scope.agent_id.as_ref().map(|a| a.0.as_str()),
                    now,
                )
                .await?;
        }

        Ok((results, trace))
    }

    /// Read-only recall candidate ranking (`H-13`, `M-11`).
    ///
    /// Runs the exact same vector/FTS5 + spreading activation + prefrontal ranking
    /// pipeline as `recall()`, returning `(node, combined_score, raw_seed_similarity)`
    /// **without** mutating ACT-R `access_count`, FSRS `stability`/`last_review`,
    /// or `links.last_traversed`. Used by `cognitive_bootstrap` (so session boots
    /// don't create a reinforcement loop) and by filtered over-fetch callers
    /// (`session_recall`, `find_relevant_procedures`, `search_vision` fallback)
    /// which reinforce only their surviving post-filter top-`k`.
    pub async fn recall_readonly(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32, f32)>> {
        if k == 0 {
            return Ok(vec![]);
        }
        let k = k.min(200);
        self.refresh_graph_if_stale().await?;
        let query_vec = self.embed_query_lockfree(query).await;
        let hope_mode = self.hope_mode();
        let qv_norm = query_vec
            .as_deref()
            .and_then(crate::jepa::l2_normalize_checked);
        let hope_residual = if hope_mode != crate::config::HopeRuntimeMode::Bypass {
            qv_norm.as_deref().and_then(|qv| {
                self.compute_parallel_residual(qv, crate::jepa::TransitionCondition::CausalLink)
            })
        } else {
            None
        };
        if hope_mode == crate::config::HopeRuntimeMode::Shadow
            && let Some(ref res) = hope_residual
        {
            self.record_shadow_pe(&res.s_t, &res.s_hat_next);
        }
        let jepa_pred = qv_norm.as_ref().and_then(|qv| {
            let st = self
                .jepa_snapshot()
                .ready_associative(self.jepa_config.min_steps)?;
            if st.predictor.embed_dim != qv.len() {
                return None;
            }
            let gamma = st.maturity_gamma();
            (gamma > 0.0).then(|| {
                (
                    st.predictor
                        .predict(qv, crate::jepa::TransitionCondition::CausalLink),
                    gamma,
                    st.predictor.embed_dim,
                )
            })
        });

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let candidates = storage
            .vector
            .search_seeded(
                query,
                k.saturating_mul(5),
                scope_sql,
                &scope_params,
                query_vec.as_deref(),
            )
            .await?;

        let mut jepa_seed_map: HashMap<MemoryId, f32> = HashMap::new();
        if storage.vector.is_vec_available()
            && let Some((ref pred_heads, gamma, _)) = jepa_pred
        {
            let per_head = self.jepa_config.recall_seeds_per_head;
            for head_vec in pred_heads {
                let hits = storage
                    .vector
                    .search_by_vector(head_vec, per_head, scope_sql, &scope_params)
                    .await?;
                for (mid, sim) in hits {
                    let disc = (gamma * sim).clamp(0.0, 1.0);
                    if disc >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                        let e = jepa_seed_map.entry(mid).or_insert(0.0);
                        if disc > *e {
                            *e = disc;
                        }
                    }
                }
            }
        }

        let mut latent_phantom_map: HashMap<MemoryId, f32> = HashMap::new();
        if hope_mode == crate::config::HopeRuntimeMode::Active
            && let Some(ref res) = hope_residual
            && let Ok(lat_hits) = storage.sqlite.vec_index().search_latent_topk(
                &res.s_hat_next,
                k.saturating_mul(2).max(4),
                |_| true,
            )
        {
            for (mid, lat_sim) in lat_hits {
                if lat_sim >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                    let entry = latent_phantom_map.entry(mid).or_insert(0.0);
                    if lat_sim > *entry {
                        *entry = lat_sim;
                    }
                }
            }
        }

        if candidates.is_empty() && jepa_seed_map.is_empty() && latent_phantom_map.is_empty() {
            return Ok(vec![]);
        }

        // Exclude sub-threshold (`< 0.05`) `vec0` KNN tail entries from `seeds` so `0.0`-similarity
        // neighbors don't pre-occupy `activated` as Hop-0 seeds and block Hop-2 `next_frontier` spread!
        let mut seed_weights_by_idx: HashMap<NodeIndex, f32> = HashMap::new();
        for (id, sim) in &candidates {
            if *sim < crate::config::SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *sim > *e {
                    *e = *sim;
                }
            }
        }
        for (id, disc_sim) in &jepa_seed_map {
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *disc_sim > *e {
                    *e = *disc_sim;
                }
            }
        }
        let mut seeds: Vec<(NodeIndex, f32)> = seed_weights_by_idx.into_iter().collect();
        seeds.sort_by_key(|&(idx, _)| idx.index());

        let frontier = crate::activation::reachable_frontier(&storage.graph.graph, &seeds);
        let visible_nodes: HashMap<NodeIndex, bool> =
            if scope.agent_id.is_none() && !scope.shared_only && scope.include_private_global {
                frontier.iter().map(|&idx| (idx, true)).collect()
            } else {
                let frontier_ids: Vec<MemoryId> = frontier
                    .iter()
                    .filter_map(|&idx| storage.graph.graph.node_weight(idx).cloned())
                    .collect();
                let vis_meta = storage.sqlite.get_visibility_meta(&frontier_ids).await?;
                frontier
                    .iter()
                    .map(|&idx| {
                        let visible = match storage
                            .graph
                            .graph
                            .node_weight(idx)
                            .and_then(|id| vis_meta.get(id))
                        {
                            Some((vis, owner)) => scope.can_access(*vis, owner.as_ref()),
                            None => false,
                        };
                        (idx, visible)
                    })
                    .collect()
            };
        let (activated, _events) = spread_events(&storage.graph.graph, &seeds, &visible_nodes);
        let is_vis = |idx: NodeIndex| visible_nodes.get(&idx).copied().unwrap_or(false);

        let mut sims_map: HashMap<MemoryId, f32> = candidates.into_iter().collect();
        for (id, disc_sim) in jepa_seed_map {
            let e = sims_map.entry(id).or_insert(0.0);
            if disc_sim > *e {
                *e = disc_sim;
            }
        }
        let assoc_map: HashMap<MemoryId, f32> = activated
            .into_iter()
            .filter(|&(idx, _)| is_vis(idx))
            .filter_map(|(idx, score)| {
                storage
                    .graph
                    .graph
                    .node_weight(idx)
                    .map(|id| (id.clone(), score))
            })
            .collect();

        let mut all_ids: Vec<MemoryId> = sims_map.keys().cloned().collect();
        for id in assoc_map.keys() {
            if !sims_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }
        for id in latent_phantom_map.keys() {
            if !sims_map.contains_key(id) && !assoc_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }

        let apical_tuft = self.assemble_apical_tuft(&storage.sqlite, &scope).await?;
        let emb_map = if qv_norm.is_some() || apical_tuft.is_some() {
            storage
                .sqlite
                .get_embeddings_by_ids(&all_ids, crate::config::EMBEDDING_DIM)
                .await?
        } else {
            HashMap::new()
        };

        if let Some(ref qv) = qv_norm {
            for id in &all_ids {
                if let Some(raw_m) = emb_map.get(id)
                    && let Some(sm) = crate::jepa::l2_normalize_checked(raw_m)
                {
                    let base = sims_map.get(id).copied().unwrap_or(0.0);
                    let direct = crate::storage::vector::cosine(qv, &sm)
                        .clamp(0.0, 1.0)
                        .max(base);
                    let mut eff = if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                        let jepa_best = pred_heads
                            .iter()
                            .map(|h| crate::storage::vector::cosine(h, &sm))
                            .fold(0.0f32, f32::max)
                            .clamp(0.0, 1.0);
                        direct.max(gamma * jepa_best)
                    } else {
                        direct
                    };
                    if hope_mode == crate::config::HopeRuntimeMode::Active
                        && let Some(&lat_sim) = latent_phantom_map.get(id)
                    {
                        let g_l5 = crate::activation::apical_burst_multiplier(
                            direct,
                            lat_sim,
                            self.l5_config.apical_gain,
                            self.l5_config.basal_floor,
                        );
                        self.l5_stats
                            .record(g_l5, direct, self.l5_config.basal_floor);
                        if g_l5 > 1.0 {
                            eff = (eff * g_l5).clamp(0.0, 1.0);
                        }
                    }
                    sims_map.insert(id.clone(), eff);
                }
            }
        }

        let mut nodes = storage.sqlite.get_memories_by_ids(&all_ids, &scope).await?;
        nodes.retain(|n| n.valid_to.is_none());
        let base_ranked = self
            .prefrontal
            .rank_results(&nodes, Some(&sims_map), Some(&assoc_map));
        let (ranked_l5, _bursts) =
            self.apply_l5_apical_ranking(base_ranked, &sims_map, &emb_map, apical_tuft.as_ref());
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();

        Ok(ranked_l5
            .into_iter()
            .take(k)
            .filter_map(|(id, score)| {
                let raw_sim = sims_map.get(&id).copied().unwrap_or(0.0);
                node_map.get(&id).map(|n| (n.clone(), score, raw_sim))
            })
            .collect())
    }

    /// Assemble the Layer-5 apical tuft context bundle (`L1`, `D16`):
    /// - Agent's live working trajectory $\bar{s}_{\text{ctx}}$ (scoped `agent_id.is_some()` calls only!)
    ///   plus 1-step `TemporalNext` JEPA lookahead when `associative_v1` has $\gamma_{\text{mat}} > 0$.
    /// - Up to 4 active unresolved `Prospective` intention embeddings in `scope`.
    async fn assemble_apical_tuft(
        &self,
        sqlite: &crate::storage::SqliteStore,
        scope: &VisibilityScope,
    ) -> Result<Option<crate::activation::ApicalTuftContext>> {
        if !self.l5_config.enabled || self.l5_config.apical_gain <= 0.0 {
            return Ok(None);
        }
        let dim = crate::config::EMBEDDING_DIM;

        // Multi-agent guard (`MSG-002` §1 L1): never share an anonymous trajectory bucket across
        // unscoped (`agent_id == None`) calls or global tests.
        let traj_ctx = if scope.agent_id.is_some() {
            self.trajectory
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .peek_context_vector(&scope.agent_id, Utc::now(), dim)
        } else {
            None
        };

        let (traj_pred_heads, gamma_mat) = match traj_ctx {
            Some(ref ctx) if self.jepa_config.enabled => {
                if let Some(st) = self
                    .jepa_snapshot()
                    .ready_associative(self.jepa_config.min_steps)
                {
                    let g = st.maturity_gamma();
                    if g > 0.0 && st.predictor.embed_dim == ctx.len() {
                        let heads = st
                            .predictor
                            .predict(ctx, crate::jepa::TransitionCondition::TemporalNext);
                        (heads, g)
                    } else {
                        (Vec::new(), 0.0)
                    }
                } else {
                    (Vec::new(), 0.0)
                }
            }
            _ => (Vec::new(), 0.0),
        };

        let goal_vecs = if scope.agent_id.is_some() {
            sqlite.get_open_intention_embeddings(scope, dim, 4).await?
        } else {
            Vec::new()
        };

        let tuft = crate::activation::ApicalTuftContext {
            traj_ctx,
            traj_pred_heads,
            gamma_mat,
            goal_vecs,
        };
        if tuft.is_active() {
            Ok(Some(tuft))
        } else {
            Ok(None)
        }
    }

    /// Multiply `base_ranked` scores by $g_{\text{L5}}(B_m, A_m)$, sort by the unclamped
    /// product so tie-breaking stays strictly monotonic above `1.0`, and clamp emitted
    /// wire scores to `[0.0, 1.0]` (`MSG-003` Refinement #2).
    fn apply_l5_apical_ranking(
        &self,
        base_ranked: Vec<(MemoryId, f32)>,
        sims_map: &HashMap<MemoryId, f32>,
        emb_map: &HashMap<MemoryId, Vec<f32>>,
        apical_tuft: Option<&crate::activation::ApicalTuftContext>,
    ) -> (Vec<(MemoryId, f32)>, HashMap<MemoryId, f32>) {
        let Some(tuft) = apical_tuft else {
            return (base_ranked, HashMap::new());
        };
        let gain = self.l5_config.apical_gain;
        let floor = self.l5_config.basal_floor;
        let mut bursts: HashMap<MemoryId, f32> = HashMap::new();
        let mut rescored: Vec<(usize, MemoryId, f32, f32)> = base_ranked
            .into_iter()
            .enumerate()
            .map(|(orig_idx, (id, base_score))| {
                let basal = sims_map.get(&id).copied().unwrap_or(0.0);
                let g_l5 = emb_map
                    .get(&id)
                    .and_then(|raw| crate::jepa::l2_normalize_checked(raw))
                    .map(|sm| {
                        let apical = tuft.apical_signal(&sm);
                        crate::activation::apical_burst_multiplier(basal, apical, gain, floor)
                    })
                    .unwrap_or(1.0);
                if g_l5 > 1.0 {
                    bursts.insert(id.clone(), g_l5);
                }
                let raw_score = base_score * g_l5;
                (orig_idx, id, raw_score, raw_score.clamp(0.0, 1.0))
            })
            .collect();

        rescored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let ranked = rescored
            .into_iter()
            .map(|(_, id, _, wire)| (id, wire))
            .collect();
        (ranked, bursts)
    }

    /// Apply ACT-R + FSRS recall reinforcement to a chosen slice of mutable `MemoryNode`s
    /// and persist in one batched SQLite transaction (`M-11`).
    pub async fn reinforce_nodes_mut(&self, nodes: &mut [&mut MemoryNode]) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        let now = Utc::now();
        let mut updates = Vec::with_capacity(nodes.len());
        for node in nodes.iter_mut() {
            node.record_access(now);
            node.record_recall_review(now);
            let times =
                serde_json::to_string(&node.access_times).unwrap_or_else(|_| "[]".to_string());
            updates.push((
                node.id.clone(),
                node.access_count,
                times,
                node.strength.stability,
                node.strength.difficulty,
                node.strength.last_review.map(|dt| dt.to_rfc3339()),
            ));
        }
        self.storage
            .read()
            .await
            .sqlite
            .record_accesses(&updates)
            .await
    }

    // -----------------------------------------------------------------------
    // Visual recall (search_vision) — CLIP image/text shared embedding space
    // -----------------------------------------------------------------------

    /// Index an image's CLIP embedding against its caption `memory_id`, so visual
    /// recall can rank it later. No-op (`Ok(false)`) when visual embedding is off
    /// (Nano tier / opt-out) or the CLIP tower can't load — describe_image still
    /// stored the caption, so the loop degrades, never breaks.
    pub async fn index_image(
        &self,
        memory_id: &MemoryId,
        image_bytes: Vec<u8>,
        image_path: Option<String>,
    ) -> Result<bool> {
        if !self.vision_embed {
            return Ok(false);
        }
        let vec = match crate::vision::clip_embed_image(image_bytes).await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    "index_image: CLIP embed failed ({e}) — caption stored, image not indexed"
                );
                return Ok(false);
            }
        };
        let storage = self.storage.read().await;
        storage
            .vector
            .store_vision_embedding(memory_id, &vec, image_path.as_deref())
            .await?;
        Ok(true)
    }

    /// Visual recall: rank stored images by a text or image query in CLIP's shared
    /// space, scope-filtered. Falls back to caption/FTS recall over `vision`-tagged
    /// memories when visual embedding is off or no images are indexed yet (a text
    /// query only — an image query has no text to keyword-search).
    pub async fn search_vision(
        &self,
        query: VisionQuery,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<VisionHit>> {
        if k == 0 {
            return Ok(vec![]);
        }
        let k = k.min(200);
        if self.vision_embed {
            let qvec = match &query {
                VisionQuery::Text(t) => crate::vision::clip_embed_text(t.clone()).await,
                VisionQuery::Image(b) => crate::vision::clip_embed_image(b.clone()).await,
            };
            match qvec {
                Ok(qvec) => {
                    let storage = self.storage.read().await;
                    let (scope_sql, scope_params) = scope.sql_filter();
                    let cands = storage
                        .vector
                        .vision_search(&qvec, k.saturating_mul(3), scope_sql, &scope_params)
                        .await?;
                    if !cands.is_empty() {
                        let ids: Vec<MemoryId> =
                            cands.iter().map(|(id, _, _)| id.clone()).collect();
                        let nodes = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
                        let node_map: HashMap<MemoryId, MemoryNode> =
                            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
                        // cands are already similarity-sorted; keep that order, drop
                        // out-of-scope ids, take k.
                        let mut hits: Vec<VisionHit> = cands
                            .into_iter()
                            .filter_map(|(id, sim, path)| {
                                node_map.get(&id).map(|n| VisionHit {
                                    memory: n.clone(),
                                    score: sim,
                                    image_path: path,
                                })
                            })
                            .collect();
                        hits.truncate(k);
                        return Ok(hits);
                    }
                    // No images indexed yet → fall through to caption recall.
                }
                Err(e) => {
                    tracing::warn!("search_vision: CLIP embed failed ({e}) — caption fallback")
                }
            }
        }

        // PF-09 (`J4`): when CLIP text ONNX is disabled or unavailable, project the
        // 384-dim BGE text query embedding into 512-dim CLIP space via `vision_bridge_v1`.
        if let VisionQuery::Text(ref t) = query
            && let Some(text_emb) = self.embed_query_lockfree(t).await
        {
            let bridged = self
                .search_vision_with_text_embedding(&text_emb, k, &scope)
                .await?;
            if !bridged.is_empty() {
                return Ok(bridged);
            }
        }

        // Fallback: semantic recall over vision-tagged captions (text query only).
        // M-11: use `recall_readonly` for the over-fetch and reinforce ONLY the
        // `vision`-tagged hits actually returned.
        let qtext = match query {
            VisionQuery::Text(t) => t,
            VisionQuery::Image(_) => return Ok(vec![]),
        };
        let recalled = self
            .recall_readonly(&qtext, k.saturating_mul(3), scope)
            .await?;
        let mut hits: Vec<VisionHit> = recalled
            .into_iter()
            .filter(|(n, _, _)| n.tags.iter().any(|t| t == "vision"))
            .take(k)
            .map(|(n, score, _)| VisionHit {
                memory: n,
                score,
                image_path: None,
            })
            .collect();
        if !hits.is_empty() {
            let mut refs: Vec<&mut MemoryNode> = hits.iter_mut().map(|h| &mut h.memory).collect();
            self.reinforce_nodes_mut(&mut refs).await?;
        }
        Ok(hits)
    }

    /// Project a 384-dim BGE text vector into 512-dim CLIP space via `vision_bridge_v1`
    /// and rank stored `vision_embeddings` within `scope` (`PF-09`, `J4`).
    pub async fn search_vision_with_text_embedding(
        &self,
        raw_text_emb: &[f32],
        k: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<VisionHit>> {
        if k == 0 || !self.jepa_config.enabled {
            return Ok(vec![]);
        }
        let Some(bridge_st) = self.jepa_snapshot().ready_vision_bridge(4) else {
            return Ok(vec![]);
        };
        if raw_text_emb.len() != bridge_st.predictor.in_dim {
            return Ok(vec![]);
        }
        let Some(unit_text) = crate::jepa::l2_normalize_checked(raw_text_emb) else {
            return Ok(vec![]);
        };
        let clip_query = bridge_st.predictor.project(&unit_text);

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let cands = storage
            .vector
            .vision_search(&clip_query, k.saturating_mul(3), scope_sql, &scope_params)
            .await?;
        if cands.is_empty() {
            return Ok(vec![]);
        }
        let ids: Vec<MemoryId> = cands.iter().map(|(id, _, _)| id.clone()).collect();
        let nodes = storage.sqlite.get_memories_by_ids(&ids, scope).await?;
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
        let mut hits: Vec<VisionHit> = cands
            .into_iter()
            .filter_map(|(id, sim, path)| {
                node_map.get(&id).map(|n| VisionHit {
                    memory: n.clone(),
                    score: sim,
                    image_path: path,
                })
            })
            .collect();
        hits.truncate(k);
        Ok(hits)
    }

    /// Backfill vector embeddings for memories that have none (`M-02` lock-free).
    ///
    /// Releases `storage.read()` before running ONNX batch inference on `spawn_blocking`
    /// so concurrent writers are never starved across a multi-thousand-row backfill.
    pub async fn backfill_embeddings(&self, limit: usize) -> Result<(usize, usize)> {
        let (embedder, missing) = {
            let storage = self.storage.read().await;
            let Some(emb) = storage.vector.embedder_handle() else {
                anyhow::bail!(
                    "no embedder loaded — backfill requires embeddings enabled \
                     (CEREBRO_EMBED_MODEL must not be empty)"
                );
            };
            let list = storage.sqlite.list_missing_embeddings(limit).await?;
            (emb, list)
        };

        let found = missing.len();
        let mut embedded = 0usize;
        const BATCH: usize = 16;

        for chunk in missing.chunks(BATCH) {
            let texts: Vec<String> = chunk.iter().map(|(_, c)| c.clone()).collect();
            let vectors = match embedder.embed_batch(texts).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("backfill batch embed failed: {e}");
                    continue;
                }
            };

            let storage = self.storage.read().await;
            for ((id, _), vec) in chunk.iter().zip(vectors) {
                if vec.is_empty() {
                    tracing::warn!("backfill: empty vector produced for {}", id.0);
                    continue;
                }
                match storage.vector.store_raw_embedding(id, &vec).await {
                    Ok(()) => {
                        embedded += 1;
                        if embedded.is_multiple_of(50) {
                            tracing::info!("backfill: {embedded}/{found} embedded");
                        }
                    }
                    Err(e) => tracing::warn!("backfill: persist failed for {}: {e}", id.0),
                }
            }
        }
        Ok((embedded, found))
    }

    /// Associate two existing memories with a typed link.
    ///
    /// Writes to SQLite first (source of truth), then mirrors into the graph.
    pub async fn associate(
        &self,
        _source: MemoryId,
        _target: MemoryId,
        link: AssociativeLink,
    ) -> Result<()> {
        if link.source_id == link.target_id {
            anyhow::bail!("associate: self-loop refused ({})", link.source_id.0);
        }
        let mut storage = self.storage.write().await;
        // Cross-process graph freshness (CB-003): without this, an id the
        // OTHER front-end just committed fails the existence guard below with
        // a false "memory does not exist". Already under the write guard, so
        // refresh directly (no-op when nothing foreign was committed).
        storage.refresh_graph().await?;

        // C-RS-010: validate both endpoints exist (and are live) BEFORE writing,
        // so a typo'd/nonexistent id can't leave a dangling orphan row in `links`
        // that the graph silently skips. The graph index is rebuilt from
        // non-deleted memories, so membership there == exists & not soft-deleted.
        if !storage.graph.index.contains_key(&link.source_id) {
            anyhow::bail!(
                "associate: source memory does not exist: {}",
                link.source_id.0
            );
        }
        if !storage.graph.index.contains_key(&link.target_id) {
            anyhow::bail!(
                "associate: target memory does not exist: {}",
                link.target_id.0
            );
        }

        storage.sqlite.insert_link(&link).await?;
        if let Err(e) = storage.graph.add_edge(link) {
            tracing::warn!("associate: graph edge not added — {e}");
        }
        Ok(())
    }
}

/// Whether CLIP visual embedding is active. Default (env unset / `auto`): follow
/// text-embeddings — on for Micro+ (`CEREBRO_EMBED_MODEL` set), off for Nano
/// (empty), keeping the tier ladder automatic and CLIP's ~350 MB model off the
/// smallest boards. `CEREBRO_VISION_EMBED=off` force-disables; any other value
/// (`on` / a model name) force-enables. The model itself lazy-loads on first use,
/// so an enabled node that never does visual recall pays nothing.
fn vision_embed_enabled(config: &Config) -> bool {
    match std::env::var("CEREBRO_VISION_EMBED") {
        Err(_) => !config.embed_model.is_empty(),
        Ok(v) => match v.trim().to_lowercase().as_str() {
            "" | "off" | "0" | "false" | "no" => false,
            "auto" => !config.embed_model.is_empty(),
            _ => true,
        },
    }
}

async fn load_jepa_registry_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
    jepa_config: &crate::config::JepaConfig,
) -> crate::jepa::JepaRegistry {
    if !jepa_config.enabled {
        return crate::jepa::JepaRegistry::disabled();
    }
    let mut reg = crate::jepa::JepaRegistry {
        enabled: true,
        associative: None,
        cerebellum: None,
        vision_bridge: None,
    };
    match sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_ASSOCIATIVE)
        .await
    {
        Ok(Some(rec)) => {
            if rec.embed_model_id != jepa_config.embed_model_id {
                tracing::warn!(
                    "jepa_models '{}' embed_model_id '{}' != active '{}' — ignoring stale weights until next Dream training",
                    rec.model_key,
                    rec.embed_model_id,
                    jepa_config.embed_model_id
                );
            } else {
                match crate::jepa::AssociativeJepaState::from_record(&rec) {
                    Ok(state) => reg.associative = Some(Arc::new(state)),
                    Err(e) => {
                        tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key)
                    }
                }
            }
        }
        Ok(None) => {}
        Err(e) => tracing::warn!("failed to query jepa_models: {e}"),
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_CEREBELLUM)
        .await
        && rec.embed_model_id == jepa_config.embed_model_id
    {
        match crate::jepa::CerebellumJepaState::from_record(&rec) {
            Ok(state) => reg.cerebellum = Some(Arc::new(state)),
            Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
        }
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_VISION_BRIDGE)
        .await
        && rec.embed_model_id == jepa_config.embed_model_id
    {
        match crate::jepa::VisionBridgeJepaState::from_record(&rec) {
            Ok(state) => reg.vision_bridge = Some(Arc::new(state)),
            Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
        }
    }
    reg
}

async fn load_hope_clock_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
) -> crate::hope::LevelClock {
    match sqlite.load_clock_state(HOPE_GLOBAL_AGENT).await {
        Ok(Some(rec)) => match serde_json::from_str::<crate::hope::LevelClock>(&rec.clock_json) {
            Ok(clock) => clock,
            Err(e) => {
                tracing::warn!("failed to decode clock_state JSON (resetting to triad): {e}");
                crate::hope::LevelClock::default_hope_triad()
            }
        },
        Ok(None) => crate::hope::LevelClock::default_hope_triad(),
        Err(e) => {
            tracing::warn!("failed to query clock_state (using default triad): {e}");
            crate::hope::LevelClock::default_hope_triad()
        }
    }
}

async fn load_fast_matrix_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
    embed_model_id: &str,
) -> crate::hope::FastMatrixHandle {
    match sqlite.load_fast_matrix(HOPE_GLOBAL_AGENT).await {
        Ok(Some(rec)) if rec.embed_model_id == embed_model_id => {
            match (
                crate::hope::from_le_bytes(&rec.matrix_blob),
                crate::hope::from_le_bytes(&rec.momentum_blob),
            ) {
                (Ok(weights), Ok(momentum)) => {
                    crate::hope::FastMatrixHandle::from_snapshot(crate::hope::FastMatrixSnapshot {
                        embed_model_id: rec.embed_model_id,
                        proj_version: rec.proj_version,
                        weights,
                        momentum,
                        step_count: rec.step_count,
                        energy_norm: rec.energy_norm,
                    })
                }
                (Err(e), _) | (_, Err(e)) => {
                    tracing::warn!("failed to decode fast_matrix blobs (zeroing): {e}");
                    crate::hope::FastMatrixHandle::new(embed_model_id.to_string(), 0)
                }
            }
        }
        Ok(Some(rec)) => {
            tracing::info!(
                "fast_matrix embed_model_id '{}' != active '{}' — resetting fast_matrix",
                rec.embed_model_id,
                embed_model_id
            );
            crate::hope::FastMatrixHandle::new(embed_model_id.to_string(), 0)
        }
        Ok(None) => crate::hope::FastMatrixHandle::new(embed_model_id.to_string(), 0),
        Err(e) => {
            tracing::warn!("failed to query fast_matrix (zeroing): {e}");
            crate::hope::FastMatrixHandle::new(embed_model_id.to_string(), 0)
        }
    }
}

async fn load_projector_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
    embed_model_id: &str,
) -> crate::jepa::ProjectorHandle {
    match sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_PROJECTOR)
        .await
    {
        Ok(Some(rec)) if rec.embed_model_id == embed_model_id => {
            match crate::jepa::LatentProjector::from_cjep_bytes(&rec.weights_blob) {
                Ok(projector) => crate::jepa::ProjectorHandle::new(crate::jepa::ProjectorState {
                    projector,
                    embed_model_id: rec.embed_model_id,
                    proj_version: rec.arch_version,
                    step_count: rec.step_count,
                    ema_loss: rec.ema_loss,
                }),
                Err(e) => {
                    tracing::warn!("failed to decode tc_lewm_projector_v1 blob: {e}");
                    crate::jepa::ProjectorHandle::empty()
                }
            }
        }
        Ok(Some(rec)) => {
            tracing::info!(
                "tc_lewm_projector_v1 embed_model_id '{}' != active '{}' — ignoring stale projector",
                rec.embed_model_id,
                embed_model_id
            );
            crate::jepa::ProjectorHandle::empty()
        }
        Ok(None) => crate::jepa::ProjectorHandle::empty(),
        Err(e) => {
            tracing::warn!("failed to query tc_lewm_projector_v1: {e}");
            crate::jepa::ProjectorHandle::empty()
        }
    }
}

async fn load_cms_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
    embed_model_id: &str,
) -> crate::hope::CmsHandle {
    match sqlite.load_jepa_model(crate::hope::MODEL_KEY_CMS).await {
        Ok(Some(rec)) if rec.embed_model_id == embed_model_id => {
            match crate::hope::CmsChain::from_cjep_bytes(&rec.weights_blob) {
                Ok(mut chain) => {
                    chain.step_count = rec.step_count;
                    crate::hope::CmsHandle::from_chain(chain)
                }
                Err(e) => {
                    tracing::warn!("failed to decode hope_cms_v1 blob (re-initializing): {e}");
                    crate::hope::CmsHandle::new(2026)
                }
            }
        }
        Ok(Some(_)) | Ok(None) => crate::hope::CmsHandle::new(2026),
        Err(e) => {
            tracing::warn!("failed to query hope_cms_v1 (re-initializing): {e}");
            crate::hope::CmsHandle::new(2026)
        }
    }
}
