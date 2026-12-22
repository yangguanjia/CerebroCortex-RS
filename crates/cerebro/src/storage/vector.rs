#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwapOption;
use rusqlite::params;
use tokio::sync::Mutex;

pub use crate::storage::embedder::EmbedderHandle;
use crate::{
    config::EmbeddingProfile,
    storage::{SqliteStore, vec_index::PureVecIndex},
    types::MemoryId,
};

/// Result of an atomic 4-step embedding profile hot-swap (`GAP-1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SwitchProfileReport {
    pub old_profile_id: Option<String>,
    pub new_profile_id: String,
    pub reembedded_count: usize,
    pub backup_path: Option<PathBuf>,
}

/// Vector similarity search via Pure Safe Rust `PureVecIndex` + FTS5 keyword fallback.
///
/// `PureVecIndex` is hydrated from `memories.embedding` on `SqliteStore::open` and
/// kept in sync on every write/delete/restore. Searches run wait-free over contiguous
/// SoA L2-normalized 384-dim vectors with zero C extensions and zero write-lock contention.
pub struct VectorStore {
    conn: Arc<Mutex<rusqlite::Connection>>,
    read_conn: Arc<Mutex<rusqlite::Connection>>,
    vec_index: PureVecIndex,
    embedder: Arc<ArcSwapOption<EmbedderHandle>>,
    pub vec_available: bool,
}

impl VectorStore {
    pub async fn new(sqlite: &SqliteStore, embed_model: &str) -> Result<Self> {
        let conn = sqlite.shared_conn();
        let read_conn = sqlite.shared_read_conn();
        let vec_index = sqlite.vec_index();
        let vec_available = sqlite.vec_available;

        // Initialize embedder unless embed_model is empty (skipped in tests)
        // or the crate was built without the `embeddings` feature (`M-18`).
        #[cfg(feature = "embeddings")]
        let embedder = if embed_model.trim().is_empty() || embed_model.eq_ignore_ascii_case("none")
        {
            None
        } else {
            let model_str = embed_model.to_string();
            match tokio::task::spawn_blocking(move || EmbedderHandle::from_model_name(&model_str))
                .await
            {
                Ok(Ok(handle)) => {
                    tracing::info!(
                        "embedder loaded: {} (dim={}, ctx={})",
                        handle.profile().id,
                        handle.profile().target_dim,
                        handle.profile().max_tokens
                    );
                    Some(handle)
                }
                Ok(Err(e)) => {
                    tracing::warn!("embedder init failed ({e}) — embedding disabled, FTS5 only");
                    None
                }
                Err(e) => {
                    tracing::warn!("embedder spawn_blocking failed ({e}) — FTS5 only");
                    None
                }
            }
        };

        #[cfg(not(feature = "embeddings"))]
        let embedder = {
            if !embed_model.is_empty() {
                tracing::info!(
                    "cerebro compiled without `embeddings` feature — degrading to FTS5-only"
                );
            }
            None
        };

        Ok(Self {
            conn,
            read_conn,
            vec_index,
            embedder: Arc::new(ArcSwapOption::new(embedder.map(Arc::new))),
            vec_available,
        })
    }

    /// Access the underlying lock-free `PureVecIndex`.
    pub fn vec_index(&self) -> &PureVecIndex {
        &self.vec_index
    }

    /// Return the currently active embedding profile ID, if an embedder is loaded.
    pub fn active_profile_id(&self) -> Option<String> {
        self.embedder
            .load()
            .as_ref()
            .map(|e| e.profile().id.clone())
    }

    /// Atomically hot-swap the active embedding profile via a 4-step protocol:
    /// 1. Load the new `EmbedderHandle::from_profile(profile)` in `spawn_blocking`
    ///    (short-circuiting if `profile.id` is already active).
    /// 2. Create a consistent SQLite WAL backup (`VACUUM INTO <db>.pre-switch-<ts>.bak`)
    ///    when file-backed (cleanly skipped for `:memory:` databases).
    /// 3. Clear `PureVecIndex` and delete incompatible `jepa_models` rows so old
    ///    coordinate spaces never pollute the new embedding space.
    /// 4. Atomically publish the new embedder into `ArcSwapOption`, then re-embed all
    ///    non-deleted memories in batches of 64 using `embed_passages` and update both
    ///    `memories.embedding` and `PureVecIndex`.
    pub async fn switch_embedding_profile(
        &self,
        sqlite: &SqliteStore,
        profile: &EmbeddingProfile,
    ) -> Result<SwitchProfileReport> {
        self.switch_embedding_profile_with_options(sqlite, profile, false)
            .await
    }

    /// Same as `switch_embedding_profile`, with an explicit `force` flag to re-embed
    /// even when `profile.id` matches the currently active profile.
    pub async fn switch_embedding_profile_with_options(
        &self,
        sqlite: &SqliteStore,
        profile: &EmbeddingProfile,
        force: bool,
    ) -> Result<SwitchProfileReport> {
        const REEMBED_BATCH_SIZE: usize = 64;

        // Step 1: Check active profile & load new embedder off-thread (fail-closed before mutation).
        let old_profile_id = self.active_profile_id();
        if !force && old_profile_id.as_deref() == Some(profile.id.as_str()) {
            return Ok(SwitchProfileReport {
                old_profile_id,
                new_profile_id: profile.id.clone(),
                reembedded_count: 0,
                backup_path: None,
            });
        }

        let target_profile = profile.clone();
        let new_embedder =
            tokio::task::spawn_blocking(move || EmbedderHandle::from_profile(&target_profile))
                .await
                .map_err(|e| anyhow::anyhow!("switch_embedding_profile join error: {e}"))??;

        let write_conn = sqlite.shared_conn();
        let read_conn = sqlite.shared_read_conn();

        // Step 2: SQLite WAL safe checkpoint + `VACUUM INTO` backup for file-backed DBs.
        let backup_path = {
            let conn = write_conn.lock().await;
            let db_file = main_database_file(&conn)?;
            if let Some(path) = db_file {
                let ts = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ");
                let mut os = path.as_os_str().to_os_string();
                os.push(format!(".pre-switch-{ts}.bak"));
                let bak = PathBuf::from(os);
                let bak_str = bak.to_string_lossy().into_owned();
                let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
                conn.execute("VACUUM INTO ?1", params![bak_str])?;
                tighten_backup_permissions(&bak);
                Some(bak)
            } else {
                None
            }
        };

        // Step 3: Clear PureVecIndex and purge incompatible `jepa_models` rows.
        self.vec_index.clear_all();
        {
            let conn = write_conn.lock().await;
            conn.execute(
                "DELETE FROM jepa_models WHERE embed_model_id != ?1",
                params![profile.id],
            )?;
        }

        // Step 4: Atomically publish the new embedder and re-embed all live memories in batches of 64.
        self.embedder.store(Some(Arc::new(new_embedder.clone())));

        let mut reembedded_count = 0usize;
        let mut last_rowid: i64 = 0;

        loop {
            let batch: Vec<(i64, MemoryId, String)> = {
                let conn = read_conn.lock().await;
                let mut stmt = conn.prepare(
                    "SELECT rowid, id, content FROM memories \
                     WHERE deleted_at IS NULL AND rowid > ?1 \
                     ORDER BY rowid ASC LIMIT ?2",
                )?;
                let rows =
                    stmt.query_map(params![last_rowid, REEMBED_BATCH_SIZE as i64], |row| {
                        Ok((
                            row.get::<_, i64>(0)?,
                            MemoryId(row.get::<_, String>(1)?),
                            row.get::<_, String>(2)?,
                        ))
                    })?;
                let mut out = Vec::with_capacity(REEMBED_BATCH_SIZE);
                for r in rows {
                    out.push(r?);
                }
                out
            };

            if batch.is_empty() {
                break;
            }
            if let Some((max_rowid, _, _)) = batch.last() {
                last_rowid = *max_rowid;
            }

            let texts: Vec<String> = batch.iter().map(|(_, _, c)| c.clone()).collect();
            let vectors = new_embedder.embed_passages(&texts).await?;
            if vectors.len() != batch.len() {
                anyhow::bail!(
                    "switch_embedding_profile: embedder returned {} vectors for {} passages",
                    vectors.len(),
                    batch.len()
                );
            }

            let mut updated_pairs: Vec<(MemoryId, Vec<f32>)> = Vec::with_capacity(batch.len());
            {
                let mut conn = write_conn.lock().await;
                let tx = conn.transaction()?;
                for ((_, id, _), vec) in batch.into_iter().zip(vectors) {
                    let blob = vec_to_blob(&vec);
                    let changed = tx.execute(
                        "UPDATE memories SET embedding = ?1 WHERE id = ?2 AND deleted_at IS NULL",
                        params![blob, id.0],
                    )?;
                    if changed > 0 {
                        updated_pairs.push((id, vec));
                    }
                }
                tx.commit()?;
            }

            for (id, vec) in updated_pairs {
                if self.vec_available {
                    self.vec_index.upsert(id, &vec)?;
                }
                reembedded_count += 1;
            }
        }

        tracing::info!(
            old_profile = ?old_profile_id,
            new_profile = %profile.id,
            reembedded_count,
            backup_path = ?backup_path,
            "embedding profile hot-swapped"
        );

        Ok(SwitchProfileReport {
            old_profile_id,
            new_profile_id: profile.id.clone(),
            reembedded_count,
            backup_path,
        })
    }

    /// Embed content as a passage and persist the 384-dim vector.
    ///
    /// Persists the embedding as a BLOB in `memories.embedding` (single source of truth)
    /// and updates `PureVecIndex` atomically after commit. Returns an empty vec if no
    /// embedder is loaded.
    pub async fn embed_and_store(&self, memory_id: &MemoryId, content: &str) -> Result<Vec<f32>> {
        let Some(embedder) = self.embedder.load_full() else {
            return Ok(vec![]);
        };

        let embedding = embedder.embed_passage(content).await?;
        self.store_raw_embedding(memory_id, &embedding).await?;
        Ok(embedding)
    }

    /// Store a pre-computed 384-dim embedding (for testing / offline ingestion / lock-free embed).
    pub async fn store_raw_embedding(&self, memory_id: &MemoryId, embedding: &[f32]) -> Result<()> {
        let blob = vec_to_blob(embedding);
        let changed = {
            let mut conn = self.conn.lock().await;
            let tx = conn.transaction()?;
            let n = tx.execute(
                "UPDATE memories SET embedding = ?1 WHERE id = ?2 AND deleted_at IS NULL",
                params![blob, memory_id.0],
            )?;
            tx.commit()?;
            n
        };
        if changed > 0 && self.vec_available {
            self.vec_index.upsert(memory_id.clone(), embedding)?;
        }
        Ok(())
    }

    // ── CLIP visual recall (search_vision) ──────────────────────────────────
    // A separate 512-dim CLIP image-vector space (distinct from the 384-dim text
    // store above). Stored in the plain `vision_embeddings` row table; recall
    // is brute-force cosine in Rust (image counts are modest).

    /// Persist (or replace) a memory's CLIP image embedding + source path.
    pub async fn store_vision_embedding(
        &self,
        memory_id: &MemoryId,
        embedding: &[f32],
        image_path: Option<&str>,
    ) -> Result<()> {
        let blob = vec_to_blob(embedding);
        let now = chrono::Utc::now().to_rfc3339();
        let path = image_path.map(|s| s.to_string());
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO vision_embeddings (memory_id, embedding, image_path, created_at) \
             VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(memory_id) DO UPDATE SET embedding=?2, image_path=?3, created_at=?4",
            params![memory_id.0, blob, path, now],
        )?;
        Ok(())
    }

    /// Brute-force cosine search over stored CLIP image vectors, joined against
    /// `memories` so soft-deleted and out-of-scope images never starve `k` (`H-04` / `PF-09`).
    pub async fn vision_search(
        &self,
        query: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32, Option<String>)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let conn = self.read_conn.lock().await;
        let sql = format!(
            "SELECT ve.memory_id, ve.embedding, ve.image_path \
             FROM vision_embeddings ve \
             JOIN memories m ON m.id = ve.memory_id \
             WHERE {scope_sql} AND m.deleted_at IS NULL"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |row| {
            let id: String = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            let path: Option<String> = row.get(2)?;
            Ok((id, blob, path))
        })?;
        let mut scored: Vec<(MemoryId, f32, Option<String>)> = Vec::new();
        for r in rows {
            let (id, blob, path) = r?;
            let sim = cosine(query, &blob_to_vec(&blob));
            scored.push((MemoryId(id), sim, path));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Direct cosine KNN over `PureVecIndex` given an already-computed 384-dim
    /// vector (`PF-05` — also powers Micro-JEPA latent phantom-hop queries in `J2`).
    pub async fn search_by_vector(
        &self,
        query_vec: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if !self.vec_available || k == 0 {
            return Ok(Vec::new());
        }
        self.vec_search_blob(query_vec, k, scope_sql, scope_params)
            .await
    }

    /// Return top-k most similar memory IDs.
    ///
    /// Runs cosine KNN via lock-free `PureVecIndex` when the embedder is initialized,
    /// falling back to FTS5 BM25 keyword search when no vectors match or no embedder is loaded.
    pub async fn search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if self.vec_available
            && let Some(embedder) = self.embedder.load_full()
        {
            let results = self
                .vec_search(query, k, scope_sql, scope_params, (*embedder).clone())
                .await?;
            if !results.is_empty() {
                return Ok(results);
            }
        }
        self.fts5_search(query, k, scope_sql, scope_params).await
    }

    /// `search` with a caller-supplied query embedding (CB-019): this method
    /// NEVER embeds — the caller computes the vector lock-free *before* taking
    /// the storage guard. `None` → straight to FTS5.
    pub async fn search_seeded(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
        query_vec: Option<&[f32]>,
    ) -> Result<Vec<(MemoryId, f32)>> {
        if self.vec_available
            && let Some(qv) = query_vec
        {
            let results = self.vec_search_blob(qv, k, scope_sql, scope_params).await?;
            if !results.is_empty() {
                return Ok(results);
            }
        }
        self.fts5_search(query, k, scope_sql, scope_params).await
    }

    /// Clone of the embedder handle so callers can run inference WITHOUT any
    /// storage lock held (CB-007/CB-019). `None` on the FTS5-only tier.
    pub fn embedder_handle(&self) -> Option<EmbedderHandle> {
        self.embedder.load_full().map(|arc| (*arc).clone())
    }

    pub fn is_vec_available(&self) -> bool {
        self.vec_available
    }

    pub fn is_embedder_loaded(&self) -> bool {
        self.embedder.load().is_some()
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    async fn vec_search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
        embedder: EmbedderHandle,
    ) -> Result<Vec<(MemoryId, f32)>> {
        let query_vec = embedder.embed_query(query).await?;
        self.vec_search_blob(&query_vec, k, scope_sql, scope_params)
            .await
    }

    /// Scope-filtered cosine KNN via wait-free `PureVecIndex` (zero `vec0` SQL,
    /// zero DB lock held during the SIMD vector scan).
    async fn vec_search_blob(
        &self,
        query_vec: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if k == 0 || self.vec_index.is_empty() {
            return Ok(Vec::new());
        }

        // Resolve visible live IDs on the dedicated read-only WAL connection,
        // then drop the lock immediately before scanning `PureVecIndex`.
        let allowed: HashSet<MemoryId> = {
            let conn = self.read_conn.lock().await;
            let sql = format!(
                "SELECT id FROM memories WHERE {scope_sql} AND deleted_at IS NULL \
                 AND embedding IS NOT NULL"
            );
            let dyn_params: Vec<&dyn rusqlite::ToSql> = scope_params
                .iter()
                .map(|s| s as &dyn rusqlite::ToSql)
                .collect();
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(dyn_params.as_slice(), |row| row.get::<_, String>(0))?;
            let mut set = HashSet::new();
            for row in rows {
                set.insert(MemoryId(row?));
            }
            set
        };

        if allowed.is_empty() {
            return Ok(Vec::new());
        }

        let hits = self
            .vec_index
            .search_topk(query_vec, k, |id| allowed.contains(id))?;
        Ok(hits
            .into_iter()
            .map(|(id, score)| (id, score.clamp(0.0, 1.0)))
            .collect())
    }

    async fn fts5_search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        let safe_query: String = query
            .split_whitespace()
            .filter_map(|w| {
                let clean = w.replace('\0', "");
                if clean.is_empty() {
                    None
                } else {
                    Some(format!("\"{}\"", clean.replace('"', "\"\"")))
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        if safe_query.is_empty() {
            return Ok(Vec::new());
        }
        let k_i64 = k as i64;

        let sql = format!(
            "SELECT m.id, bm25(memories_fts) FROM memories_fts \
             JOIN memories m ON m.id = memories_fts.id \
             WHERE memories_fts MATCH ? AND {scope_sql} AND m.deleted_at IS NULL \
             ORDER BY rank LIMIT ?"
        );

        let conn = self.read_conn.lock().await;
        let mut all_params: Vec<&dyn rusqlite::ToSql> = vec![&safe_query];
        for s in scope_params {
            all_params.push(s);
        }
        all_params.push(&k_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(all_params.as_slice(), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
        })?;

        let mut results = Vec::new();
        for row in rows {
            let (id, bm25) = row?;
            let relevance = (1.0 / (1.0 + (bm25 as f32).exp())).clamp(0.0, 1.0);
            results.push((MemoryId(id), relevance));
        }
        Ok(results)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Return the on-disk path for SQLite's `main` database, or `None` for `:memory:` / temp DBs.
fn main_database_file(conn: &rusqlite::Connection) -> Result<Option<PathBuf>> {
    let mut stmt = conn.prepare("PRAGMA database_list")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(1)?, row.get::<_, String>(2)?))
    })?;
    for r in rows {
        let (name, file) = r?;
        if name == "main" {
            let trimmed = file.trim();
            if trimmed.is_empty() || trimmed == ":memory:" {
                return Ok(None);
            }
            return Ok(Some(PathBuf::from(trimmed)));
        }
    }
    Ok(None)
}

#[cfg(unix)]
fn tighten_backup_permissions(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    if path.exists()
        && let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
    {
        tracing::warn!(
            "failed to enforce 0600 permissions on backup {}: {e}",
            path.display()
        );
    }
}

#[cfg(not(unix))]
fn tighten_backup_permissions(_path: &std::path::Path) {}

/// Serialize a f32 slice as little-endian bytes for `memories.embedding` BLOB storage.
pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deserialize little-endian bytes back to f32 slice.
pub fn blob_to_vec(blob: &[u8]) -> Vec<f32> {
    blob.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

/// Cosine similarity in [-1, 1]; 0 for a zero/empty or length-mismatched vector.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::MemoryNode;
    use crate::types::MemoryType;

    async fn fresh_store() -> Result<(SqliteStore, VectorStore, tempfile::TempDir)> {
        let dir = tempfile::tempdir()?;
        let sqlite = SqliteStore::open(&dir.path().join("t.db")).await?;
        let vector = VectorStore::new(&sqlite, "").await?; // "" → no embedder
        Ok((sqlite, vector, dir))
    }

    /// Regression (CB-005 / Wave 0 PureVecIndex): re-embedding an existing memory
    /// updates both SQLite `memories.embedding` and `PureVecIndex` cleanly.
    #[tokio::test]
    async fn reembedding_an_existing_memory_succeeds() -> Result<()> {
        let (sqlite, vector, _dir) = fresh_store().await?;
        assert!(vector.vec_available);

        let node = MemoryNode::new("a thermal frame caption", MemoryType::Episodic);
        sqlite.insert_memory(&node).await?;

        let mut v1 = vec![0.0f32; 384];
        v1[0] = 1.0;
        let mut v2 = vec![0.0f32; 384];
        v2[1] = 1.0;

        vector.store_raw_embedding(&node.id, &v1).await?;
        vector.store_raw_embedding(&node.id, &v2).await?;
        assert_eq!(vector.vec_index().len(), 1);

        let (scope_sql, scope_params) = crate::types::VisibilityScope::global().sql_filter();
        let hits = vector
            .search_by_vector(&v2, 5, scope_sql, &scope_params)
            .await?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, node.id);
        assert!((hits[0].1 - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn cosine_basics() {
        assert!(
            (cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6,
            "identical → 1"
        );
        assert!(
            cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6,
            "orthogonal → 0"
        );
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0, "length mismatch → 0");
        assert_eq!(cosine(&[], &[]), 0.0, "empty → 0");
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0, "zero vector → 0");
    }

    #[tokio::test]
    async fn vision_store_and_search_ranks_by_cosine() -> Result<()> {
        use crate::types::{AgentId, Visibility, VisibilityScope};

        let (sqlite, vector, _dir) = fresh_store().await?;
        let a = MemoryNode::new("a red bicycle", MemoryType::Episodic);
        let b = MemoryNode::new("a blue car", MemoryType::Episodic);
        let mut priv_other = MemoryNode::new("alice private diagram", MemoryType::Episodic);
        priv_other.agent_id = Some(AgentId("alice".into()));
        priv_other.visibility = Visibility::Private;

        sqlite.insert_memory(&a).await?;
        sqlite.insert_memory(&b).await?;
        sqlite.insert_memory(&priv_other).await?;

        vector
            .store_vision_embedding(&a.id, &[1.0, 0.0, 0.0, 0.0], Some("imgs/a.png"))
            .await?;
        vector
            .store_vision_embedding(&b.id, &[0.0, 1.0, 0.0, 0.0], None)
            .await?;
        vector
            .store_vision_embedding(&priv_other.id, &[1.0, 0.0, 0.0, 0.0], Some("imgs/priv.png"))
            .await?;

        let bob = VisibilityScope::for_agent(AgentId("bob".into()));
        let (bob_sql, bob_params) = bob.sql_filter();
        let hits = vector
            .vision_search(&[0.9, 0.1, 0.0, 0.0], 5, bob_sql, &bob_params)
            .await?;
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, a.id, "nearest vector ranks first");
        assert_eq!(
            hits[0].2.as_deref(),
            Some("imgs/a.png"),
            "image_path returned"
        );
        assert!(hits[0].1 > hits[1].1, "cosine descending");

        vector
            .store_vision_embedding(&a.id, &[0.0, 0.0, 1.0, 0.0], Some("imgs/a2.png"))
            .await?;
        let hits2 = vector
            .vision_search(&[0.0, 0.0, 1.0, 0.0], 1, bob_sql, &bob_params)
            .await?;
        assert_eq!(hits2[0].0, a.id);
        assert_eq!(
            hits2[0].2.as_deref(),
            Some("imgs/a2.png"),
            "path updated on conflict"
        );

        sqlite
            .delete_memory(&a.id, &VisibilityScope::global())
            .await?;
        let hits3 = vector
            .vision_search(&[0.0, 0.0, 1.0, 0.0], 5, bob_sql, &bob_params)
            .await?;
        assert!(hits3.iter().all(|(id, _, _)| *id != a.id));
        Ok(())
    }
}
