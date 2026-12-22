#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use tokio::sync::Mutex;

use crate::{
    config::EMBEDDING_DIM,
    models::AssociativeLink,
    storage::{vec_index::PureVecIndex, vector::blob_to_vec},
    types::{MemoryId, MemoryType},
};

mod analytics;
mod collections;
mod episodes;
mod hope;
mod jepa;
mod layout;
mod lifecycle;
mod links;
mod memories;
mod row;
mod schema;

#[cfg(test)]
mod tests;

pub use hope::{ClockStateRecord, FastMatrixRecord, LatentStateRecord};
pub use links::WakingLtpUpdate;

/// Restrict data directory (`0700`) and SQLite/WAL/SHM files (`0600`) to the
/// owning Unix user (`H-14` / `D10`). Best-effort on parent dirs when pointing
/// at shared temp/system roots so `/tmp/*.db` tests never fail with `EPERM`.
#[cfg(unix)]
fn tighten_db_permissions(path: &Path, created_parent: bool) {
    use std::os::unix::fs::PermissionsExt;

    if created_parent
        && let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && parent != std::env::temp_dir()
        && let Err(e) = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
    {
        tracing::debug!("skipping chmod 0700 on {}: {e}", parent.display());
    }

    for suffix in ["", "-wal", "-shm"] {
        let candidate = if suffix.is_empty() {
            path.to_path_buf()
        } else {
            let mut os = path.as_os_str().to_os_string();
            os.push(suffix);
            std::path::PathBuf::from(os)
        };
        if candidate.exists()
            && let Err(e) =
                std::fs::set_permissions(&candidate, std::fs::Permissions::from_mode(0o600))
        {
            tracing::warn!(
                "failed to enforce 0600 permissions on {}: {e}",
                candidate.display()
            );
        }
    }
}

#[cfg(not(unix))]
fn tighten_db_permissions(_path: &Path, _created_parent: bool) {}

/// SQLite backend — single source of truth for all persistent state.
/// Graph and vector index are derived from this; never written independently.
pub struct SqliteStore {
    pub(super) conn: Arc<Mutex<Connection>>,
    /// Dedicated read-only connection (`SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only=ON`)
    /// for file-backed DBs so WAL readers never contend with the writer mutex.
    /// Falls back to `conn` for `:memory:` databases.
    pub(super) read_conn: Arc<Mutex<Connection>>,
    /// In-memory Pure Safe Rust cosine index hydrated from `memories.embedding`.
    pub(super) vec_index: PureVecIndex,
    /// Always `true`: Pure Safe Rust `PureVecIndex` requires no C extension.
    pub vec_available: bool,
}

/// Filters for `list_memories_scoped`.
pub struct ListFilter {
    pub memory_type: Option<MemoryType>,
    pub limit: usize,
    pub offset: usize,
    pub include_deleted: bool,
}

impl Default for ListFilter {
    fn default() -> Self {
        Self {
            memory_type: None,
            limit: 50,
            offset: 0,
            include_deleted: false,
        }
    }
}

impl SqliteStore {
    pub async fn open(path: &Path) -> Result<Self> {
        let mut created_parent = false;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            std::fs::create_dir_all(parent)?;
            created_parent = true;
        }

        let mut conn = Connection::open(path)?;
        // CB-002: two daemons (cerebro-mcp + cerebro-api) share one DB file.
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA synchronous=NORMAL;",
        )?;

        // Base schema (no vec0 dependency)
        conn.execute_batch(schema::SCHEMA_SQL)?;

        // One-time migration from Python CerebroCortex schema (if `memory_nodes` is present).
        schema::migrate_from_python(&mut conn)?;

        // Heal legacy Python-migrated databases: ghost FK on `memory_versions`,
        // stranded orphan tables (`memory_nodes_fts`, `attachments`, `dream_log`, empty `tags`),
        // FTS insert trigger guard, and `episodes.consolidated` watermark column.
        schema::repair_ghost_fk_memory_versions(&conn)?;
        schema::reap_legacy_orphan_tables(&conn)?;
        schema::ensure_fts_triggers(&conn)?;
        schema::ensure_episodes_consolidated_column(&conn)?;
        schema::drop_legacy_vec0_table(&conn);
        schema::ensure_wave1_bitemporal_and_hope_tables(&conn)?;

        // Hydrate Pure Safe Rust cosine index from `memories.embedding` (single source of truth).
        let vec_index = hydrate_vec_index_from_conn(&conn)?;

        tighten_db_permissions(path, created_parent);

        let conn_arc = Arc::new(Mutex::new(conn));
        let is_memory = path.as_os_str().is_empty() || path.to_str() == Some(":memory:");
        let read_conn = if is_memory {
            conn_arc.clone()
        } else {
            let ro = Connection::open_with_flags(
                path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            ro.busy_timeout(std::time::Duration::from_secs(5))?;
            ro.execute_batch("PRAGMA query_only=ON;")?;
            Arc::new(Mutex::new(ro))
        };

        Ok(Self {
            conn: conn_arc,
            read_conn,
            vec_index,
            vec_available: true,
        })
    }

    /// Clone the shared write connection `Arc` — used by `VectorStore`.
    pub fn shared_conn(&self) -> Arc<Mutex<Connection>> {
        self.conn.clone()
    }

    /// Clone the shared read-only connection `Arc` — used by `VectorStore` for
    /// non-blocking WAL scope queries, FTS5, and vision scans.
    pub fn shared_read_conn(&self) -> Arc<Mutex<Connection>> {
        self.read_conn.clone()
    }

    /// Clone the shared lock-free `PureVecIndex` handle.
    pub fn vec_index(&self) -> PureVecIndex {
        self.vec_index.clone()
    }

    /// Re-hydrate `PureVecIndex` from live `memories.embedding` rows (e.g. after
    /// a foreign process commit detected via `PRAGMA data_version`).
    pub async fn hydrate_vec_index(&self) -> Result<usize> {
        let conn = self.read_conn.lock().await;
        let rows = load_live_embeddings(&conn)?;
        drop(conn);
        Ok(self.vec_index.replace_from_rows(rows))
    }

    /// SQLite's cross-connection change counter (`PRAGMA data_version`).
    /// Moves only when ANOTHER connection commits (`CB-003`).
    pub async fn data_version(&self) -> Result<i64> {
        let conn = self.conn.lock().await;
        Ok(conn.query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }

    /// Atomically snapshot `(data_version, live_memory_ids, live_links)` inside a
    /// single read transaction under one connection lock (`M-06`), preventing torn
    /// node/edge views during cross-process commits.
    pub async fn load_graph_snapshot(&self) -> Result<(i64, Vec<MemoryId>, Vec<AssociativeLink>)> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let version: i64 = tx.query_row("PRAGMA data_version", [], |r| r.get(0))?;

        let mut ids = Vec::new();
        {
            let mut stmt = tx.prepare("SELECT id FROM memories WHERE deleted_at IS NULL")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            for r in rows {
                ids.push(MemoryId(r?));
            }
        }

        let mut links = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT l.source_id, l.target_id, l.link_type, l.weight, \
                        l.created_at, l.last_traversed, l.traversal_count \
                 FROM links l \
                 JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
                 JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL",
            )?;
            let rows = stmt.query_map([], row::row_to_raw_link)?;
            for r in rows {
                links.push(r?.into_link()?);
            }
        }

        Ok((version, ids, links))
    }
}

fn load_live_embeddings(conn: &Connection) -> Result<Vec<(MemoryId, Vec<f32>)>> {
    let expected_bytes = (EMBEDDING_DIM * std::mem::size_of::<f32>()) as i64;
    let mut stmt = conn.prepare(
        "SELECT id, embedding FROM memories \
         WHERE deleted_at IS NULL AND valid_to IS NULL \
           AND embedding IS NOT NULL AND length(embedding) = ?1",
    )?;
    let rows = stmt.query_map([expected_bytes], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (id, blob) = row?;
        out.push((MemoryId(id), blob_to_vec(&blob)));
    }
    Ok(out)
}

fn hydrate_vec_index_from_conn(conn: &Connection) -> Result<PureVecIndex> {
    let rows = load_live_embeddings(conn)?;
    let idx = PureVecIndex::hydrate_from_rows(rows);
    tracing::info!(
        "PureVecIndex hydrated ({} live 384-dim vectors, pure Safe Rust)",
        idx.len()
    );
    Ok(idx)
}
