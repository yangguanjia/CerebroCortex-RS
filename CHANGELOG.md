# Changelog

All notable changes in **CerebroCortex-RS `v0.1.0`** (built atop the pure-Rust CerebroCortex foundation).

---

## `v0.1.0` — Pure Safe Rust, Lock-Free Vector Substrate, 384d Multilingual Hot-Swap, HOPE × TC-LeWM × Fork-JEPA, and Formal Verification

### 1. Pure Safe Rust & Lock-Free Hot Path
- **Edition 2024 & `#![forbid(unsafe_code)]`**: Upgraded the entire workspace to Rust Edition 2024; eliminated the sole `unsafe` block (`sqlite3_auto_extension` / `sqlite-vec` C FFI) and removed all production `.unwrap()` / `.expect()` / `panic!()` calls in favor of typed `CerebroError` (`thiserror`).
- **Wait-Free `PureVecIndex` (`crates/cerebro/src/storage/vec_index.rs`)**: Replaced `sqlite-vec` with a pure Safe Rust Struct-of-Arrays (SoA) contiguous cosine index backed by `arc_swap::ArcSwap`, using 8-way unrolled auto-vectorized dot products (`dot_f32_8x`) for both 384-dim semantic vectors (`p95 = 3.41 ms` @ 10k) and 128-dim latent vectors (`1.40 ms` @ 10k).
- **Lock-Free Recall & SQLite Read/Write Separation**: Separated `read_conn` (`SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only=ON`) across all SQLite read modules; moved `hope_mode` (`AtomicU8`), `jepa` (`ArcSwap`), `l5_stats` (`AtomicU64`), `FastMatrixHandle` (`ArcSwap`), `ProjectorHandle` (`ArcSwapOption`), `CmsHandle` (`ArcSwap`), and `VectorStore.embedder` (`ArcSwapOption`) off locks; offloaded recall access reinforcement (`record_accesses`) to async background tasks with read-your-own-writes monotonicity.

### 2. Unified 384-dim Multilingual Embedding Substrate & Live Hot-Swap
- **`EmbeddingProfile` & 17+ Model Registry (`config.rs`, `storage/embedder.rs`)**: Supports native 384-dim and MRL-truncated 384-dim (+ L2 norm) models with explicit `PoolingMode::{Cls, Mean}` and `PromptMode::{None, E5QueryPassage}` (`query:` / `passage:` separation across all recall/remember paths).
  - Default preferred: `ibm-granite/granite-embedding-97m-multilingual-r2` (INT8, 384d, CLS, 32K context, Apache-2.0).
  - Fallback: `intfloat/multilingual-e5-small` (INT8, 384d, Mean, 100+ languages).
- **4-Step Anti-Corruption Live Hot-Swap (`switch_embedding_profile`)**: Fingerprint check → SQLite WAL checkpoint + `VACUUM INTO` backup → reset `PureVecIndex`, `jepa_models`, `FastMatrix`, and `CMS` → atomic embedder swap + batched re-embedding.
- **Cross-Arch Model Puller (`scripts/pull-model.sh`)**: Auto-detects `x86_64` vs `ARM64`, downloads into `config.rs::models_dir()`, verifies exact SHA-256 checksums (fail-closed), with automatic `hf-mirror.com` fallback.
- **Multilingual / CJK & Markdown Ingestion (`ingest.rs`)**: Replaced whitespace-only splitting with code-fence-aware Markdown and multilingual sentence (`。！？.!?\n`) dynamic token chunking.

### 3. HOPE Online Plasticity, CMS & Dream Phase 9
- **`hope/clock.rs`**: Deterministic 3-tier `LevelClock` (`fast=1`, `mid=24`, `slow=168`) + Novelty×PE 4-quadrant `SurpriseGate` (`TopicShiftExplore`, `NovelConsistent`, `FamiliarSurprise`, `RedundantReinforce`), 20-seed parity verified against `nested_learning/levels.py`.
- **`hope/fast_matrix.rs`**: Wait-free 64 KiB `128×128` Titans Delta-Rule + Momentum + Frobenius closed-ball clamp (`predict = 2.37 µs`, `delta_step = 25.28 µs`), 20-seed parity verified (`max_abs_error <= 1e-5`) + 500-case `proptest`.
- **`hope/cms.rs`**: 3-frequency Continuum Memory System (`CmsBlock` + `CmsChain` + `CmsChunkBuffer`, `CJEP` codec, 20-seed `cms.py` parity `<= 1e-5`) wired online on `remember`, fused into `recall`, trained during sleep, and reset on model swap.
- **`hope/curiosity.rs` & `hope/sleep.rs`**: Idle-time FSRS at-risk & high-PE blind-spot scanner emitting bounded `ProactiveImpulse`s; automatic `homeostatic_tune` in Dream Phase 9 & `mid` ticks (never mutating L5 `basal_floor`); **Dream Phase 9 (`hope_sleep_consolidation`)** consolidating high-energy fast-matrix patterns into CMS/`LongTerm`, contracting `FastMatrix` (`M ← 0.25M`, momentum zeroed), and expiring stale hypotheses.

### 4. TC-LeWM, Fork-JEPA, Shadow Gate & Bi-Temporal Sovereignty
- **`jepa/math_ops.rs` & `jepa/projector.rs`**: Zero-framework `384→256→128` MLP projector (`< 50 µs` forward) trained with **Temporally Centered SIGReg** (17 Epps-Pulley knots, 20-seed parity `<= 1e-5`), preserving residual variance for `FastMatrix`.
- **Chronological 80/20 Two-Stage Training & Shadow Gate**: Strict time-ordered split preventing data leakage, promoting shadow models atomically only when `should_promote_shadow_bp` passes (PE drop, non-decreasing effective rank, zero L5 false amplifications).
- **`jepa/fork.rs`**: 3-step short-hop counterfactual rollouts (`ForkBranch`, 7-day TTL, `Hypothesis` isolation) wired into `DreamEngine::variation` + REST/MCP/CLI; 128-dim **PAM Inward** cross-domain analogy; HITL adjudication (`Approve` / `Reject` / `Edit`) with `anchor:core` write protection.
- **Bi-Temporal Validity & `sovereign_supersede`**: Added `valid_from`, `valid_to`, `superseded_by` to `memories`; atomic supersession writes `Contradicts` link + `audit_log` and hides superseded facts from default `recall` while preserving full history (`include_superseded`).
- **Core Correctness Fixes**: Bounded FSRS-4.5 recall growth + wired `lapse`; unified `VisibilityScope::can_access` & `sql_filter` (1,024-case live SQLite `proptest`); deterministic `BTreeSet` spreading; explicit HTTP timeouts (`30s` non-SSE / `900s` Gemini SSE) and true LLM budget accounting in `dream.rs`.

### 5. Formal Verification (`crates/cerebro-math`)
- Extracted zero-dependency `#![no_std]` `#![forbid(unsafe_code)]` crate `crates/cerebro-math` (11/11 public functions wired directly into `crates/cerebro/src/`).
- Verified **9/9 scalar functions** with universal `∀` `cargo anneal verify` Receipt Schema v3 proofs (`linux_bwrap ExecSeal Tier 1`, `0 sorry`, `taint=[]`, standard Lean axioms `[propext]` / `[Quot.sound]` only): `can_access_truth_table`, `can_write_truth_table`, `clamp_stability_bp`, `clamp_difficulty_int`, `valid_embedding_dim`, `classify_quadrant_bp`, `should_promote_shadow_bp`, `homeostatic_clamp_alpha_bp`, `can_mutate_anchor_core`.

### 6. Brainstem Surfaces, 6-Lens Observatory & CI/CD
- **72 MCP Tools** (added `sovereign_supersede`, `hope_status`, `fork_counterfactual`, `hitl_adjudicate`, `inward_associate`).
- **REST & SSE (`cerebro-api`)**: Extended `GET /events` with `hope_tick` & `proactive_impulse`; added `GET /hope/telemetry`, `GET /jepa/forks`, `POST /hitl/adjudicate`, `POST /model/switch`, `POST /memories/{id}/supersede`, `GET /hope/status`.
- **CLI (`cerebro-cli`)**: Added `model list|switch|verify`, `hope status|sleep|tune`, `hitl list|approve|reject`, `supersede`, `ingest`, `forget`.
- **6-Lens `ui-slint` Observatory**: Isolated generated Slint macros in `ui-slint/bindings` (keeping `#![forbid(unsafe_code)]` on all handwritten UI code and preserving the D8 license boundary); added **Heartbeat**, **Quadrant + L5**, and **Fork + HITL** lenses + live SSE `/events` subscriber.
- **Cross-Platform CI & Release**: Added `.github/workflows/ci.yml` and `.github/workflows/release.yml` (Linux x86_64/ARM64, macOS ARM64, Windows x86_64, Nano no-ONNX builds, isolated `cerebro-ui`, and `SHA256SUMS.txt`) + `DEPLOY.md`.
