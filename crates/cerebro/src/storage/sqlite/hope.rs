#![forbid(unsafe_code)]

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use super::SqliteStore;
use crate::{
    hope::LATENT_DIM,
    jepa::{BranchStatus, ForkBranch, JepaModelRecord},
    types::MemoryId,
};

/// Byte length of a serialized 128-dim `f32` latent vector (`128 * 4 = 512`).
pub const VEC_128_BYTES: usize = LATENT_DIM * core::mem::size_of::<f32>();

/// Encode a 128-dim `f32` latent vector into 512 little-endian bytes.
#[must_use]
pub fn vec128_to_le_bytes(v: &[f32; LATENT_DIM]) -> Vec<u8> {
    let mut out = Vec::with_capacity(VEC_128_BYTES);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decode 512 little-endian bytes into a finite 128-dim `f32` latent vector.
pub fn vec128_from_le_bytes(bytes: &[u8]) -> Option<[f32; LATENT_DIM]> {
    if bytes.len() != VEC_128_BYTES {
        return None;
    }
    let mut out = [0.0f32; LATENT_DIM];
    let (chunks, _) = bytes.as_chunks::<4>();
    for (dst, &chunk) in out.iter_mut().zip(chunks) {
        let val = f32::from_le_bytes(chunk);
        if !val.is_finite() {
            return None;
        }
        *dst = val;
    }
    Some(out)
}

/// Bypass observation row stored in `latent_state` on every memory write.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentStateRecord {
    pub memory_id: MemoryId,
    pub proj_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vec_128: Option<Vec<u8>>,
    pub novelty_score: f32,
    pub pe_score: Option<f32>,
    pub quadrant: String,
    pub prev_mem_id: Option<MemoryId>,
    pub track_type: String,
    pub branch_status: String,
    pub created_at: DateTime<Utc>,
}

/// Persisted 128×128 HOPE fast-memory associative matrix row (`fast_matrix`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastMatrixRecord {
    pub agent_id: String,
    pub embed_model_id: String,
    pub proj_version: u32,
    pub matrix_blob: Vec<u8>,
    pub momentum_blob: Vec<u8>,
    pub step_count: u64,
    pub energy_norm: f32,
    pub updated_at: DateTime<Utc>,
}

/// Persisted HOPE multi-scale `LevelClock` state row (`clock_state`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClockStateRecord {
    pub agent_id: String,
    pub active_embed_model_id: String,
    pub embed_dim: u32,
    pub clock_json: String,
    pub last_sleep_at: Option<DateTime<Utc>>,
    pub updated_at: DateTime<Utc>,
}

fn parse_rfc3339_utc(raw: &str) -> Result<DateTime<Utc>> {
    Ok(DateTime::parse_from_rfc3339(raw)?.with_timezone(&Utc))
}

impl SqliteStore {
    /// Insert or update a `latent_state` bypass record (write connection).
    pub async fn upsert_latent_state(&self, rec: &LatentStateRecord) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO latent_state \
             (memory_id, proj_version, vec_128, novelty_score, pe_score, quadrant, \
              prev_mem_id, track_type, branch_status, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
             ON CONFLICT(memory_id) DO UPDATE SET \
               proj_version = excluded.proj_version, vec_128 = excluded.vec_128, \
               novelty_score = excluded.novelty_score, pe_score = excluded.pe_score, \
               quadrant = excluded.quadrant, prev_mem_id = excluded.prev_mem_id, \
               track_type = excluded.track_type, branch_status = excluded.branch_status, \
               created_at = excluded.created_at",
            params![
                rec.memory_id.0,
                rec.proj_version as i64,
                rec.vec_128.as_deref(),
                rec.novelty_score as f64,
                rec.pe_score.map(|v| v as f64),
                rec.quadrant,
                rec.prev_mem_id.as_ref().map(|m| m.0.as_str()),
                rec.track_type,
                rec.branch_status,
                rec.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// List the most recent `latent_state` records, newest first (read-only WAL connection).
    pub async fn list_recent_latent_states(&self, limit: usize) -> Result<Vec<LatentStateRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.read_conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT memory_id, proj_version, vec_128, novelty_score, pe_score, quadrant, \
                    prev_mem_id, track_type, branch_status, created_at \
             FROM latent_state ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<Vec<u8>>>(2)?,
                r.get::<_, f64>(3)?,
                r.get::<_, Option<f64>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, pv, vec_128, nov, pe, quad, prev, track, status, ts) = row?;
            out.push(LatentStateRecord {
                memory_id: MemoryId(id),
                proj_version: pv.max(0) as u32,
                vec_128,
                novelty_score: nov as f32,
                pe_score: pe.map(|v| v as f32),
                quadrant: quad,
                prev_mem_id: prev.map(MemoryId),
                track_type: track,
                branch_status: status,
                created_at: parse_rfc3339_utc(&ts)?,
            });
        }
        Ok(out)
    }

    /// Load all live (non-deleted, non-superseded) 128-dim latent vectors from `latent_state`
    /// for startup hydration into `PureVecIndex` (read-only WAL connection).
    pub async fn load_live_latents(&self) -> Result<Vec<(MemoryId, [f32; LATENT_DIM])>> {
        let conn = self.read_conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT l.memory_id, l.vec_128 \
             FROM latent_state l \
             JOIN memories m ON m.id = l.memory_id \
             WHERE m.deleted_at IS NULL AND m.valid_to IS NULL AND l.vec_128 IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, blob) = row?;
            if let Some(vec) = vec128_from_le_bytes(&blob) {
                out.push((MemoryId(id), vec));
            }
        }
        Ok(out)
    }

    /// Update `vec_128` and `proj_version` for an existing `latent_state` row (write connection).
    pub async fn update_latent_vec_128(
        &self,
        memory_id: &MemoryId,
        proj_version: u32,
        z128: &[f32; LATENT_DIM],
    ) -> Result<()> {
        let blob = vec128_to_le_bytes(z128);
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE latent_state SET vec_128 = ?1, proj_version = ?2 WHERE memory_id = ?3",
            params![blob, proj_version as i64, memory_id.0],
        )?;
        Ok(())
    }

    /// List `latent_state` training trajectories in strict chronological order (`created_at ASC`)
    /// so offline 80/20 splits never leak future observations into the training set (read-only WAL connection).
    pub async fn list_training_trajectories_chronological(
        &self,
        track_type: Option<&str>,
        limit: usize,
    ) -> Result<Vec<LatentStateRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.read_conn.lock().await;
        let map_row = |r: &rusqlite::Row<'_>| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<Vec<u8>>>(2)?,
                r.get::<_, f64>(3)?,
                r.get::<_, Option<f64>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
            ))
        };

        let raw_rows: Vec<_> = if let Some(track) = track_type {
            let mut stmt = conn.prepare(
                "SELECT memory_id, proj_version, vec_128, novelty_score, pe_score, quadrant, \
                        prev_mem_id, track_type, branch_status, created_at \
                 FROM latent_state \
                 WHERE track_type = ?1 \
                 ORDER BY created_at ASC, memory_id ASC LIMIT ?2",
            )?;
            stmt.query_map(params![track, limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            let mut stmt = conn.prepare(
                "SELECT memory_id, proj_version, vec_128, novelty_score, pe_score, quadrant, \
                        prev_mem_id, track_type, branch_status, created_at \
                 FROM latent_state \
                 ORDER BY created_at ASC, memory_id ASC LIMIT ?1",
            )?;
            stmt.query_map(params![limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut out = Vec::with_capacity(raw_rows.len());
        for (id, pv, vec_128, nov, pe, quad, prev, track, status, ts) in raw_rows {
            out.push(LatentStateRecord {
                memory_id: MemoryId(id),
                proj_version: pv.max(0) as u32,
                vec_128,
                novelty_score: nov as f32,
                pe_score: pe.map(|v| v as f32),
                quadrant: quad,
                prev_mem_id: prev.map(MemoryId),
                track_type: track,
                branch_status: status,
                created_at: parse_rfc3339_utc(&ts)?,
            });
        }
        Ok(out)
    }

    /// Atomically promote shadow models to active in a single SQLite transaction,
    /// remove promoted shadow keys, and invalidate stale `latent_state.vec_128` rows.
    pub async fn promote_shadow_models_tx(
        &self,
        active_records: &[JepaModelRecord],
        shadow_keys_to_delete: &[&str],
    ) -> Result<()> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        for rec in active_records {
            let now = if rec.updated_at.is_empty() {
                Utc::now().to_rfc3339()
            } else {
                rec.updated_at.clone()
            };
            tx.execute(
                "INSERT INTO jepa_models \
                 (model_key, embed_model_id, embed_dim, arch_version, step_count, \
                  ema_loss, ema_surprise, var_surprise, weights_blob, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
                 ON CONFLICT(model_key) DO UPDATE SET \
                     embed_model_id = excluded.embed_model_id, \
                     embed_dim      = excluded.embed_dim, \
                     arch_version   = excluded.arch_version, \
                     step_count     = excluded.step_count, \
                     ema_loss       = excluded.ema_loss, \
                     ema_surprise   = excluded.ema_surprise, \
                     var_surprise   = excluded.var_surprise, \
                     weights_blob   = excluded.weights_blob, \
                     updated_at     = excluded.updated_at",
                params![
                    rec.model_key,
                    rec.embed_model_id,
                    rec.embed_dim as i64,
                    rec.arch_version as i64,
                    rec.step_count as i64,
                    rec.ema_loss as f64,
                    rec.ema_surprise as f64,
                    rec.var_surprise as f64,
                    rec.weights_blob,
                    now,
                ],
            )?;
        }
        for key in shadow_keys_to_delete {
            tx.execute("DELETE FROM jepa_models WHERE model_key = ?1", params![key])?;
        }
        tx.execute("UPDATE latent_state SET vec_128 = NULL", [])?;
        tx.commit()?;
        Ok(())
    }

    /// Load a persisted `fast_matrix` row for `agent_id` (read-only WAL connection).
    pub async fn load_fast_matrix(&self, agent_id: &str) -> Result<Option<FastMatrixRecord>> {
        let conn = self.read_conn.lock().await;
        let raw = conn
            .query_row(
                "SELECT agent_id, embed_model_id, proj_version, matrix_blob, momentum_blob, \
                        step_count, energy_norm, updated_at \
                 FROM fast_matrix WHERE agent_id = ?1",
                params![agent_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                        r.get::<_, Vec<u8>>(4)?,
                        r.get::<_, i64>(5)?,
                        r.get::<_, f64>(6)?,
                        r.get::<_, String>(7)?,
                    ))
                },
            )
            .optional()?;
        match raw {
            None => Ok(None),
            Some((aid, model, pv, mat, mom, steps, norm, ts)) => Ok(Some(FastMatrixRecord {
                agent_id: aid,
                embed_model_id: model,
                proj_version: pv.max(0) as u32,
                matrix_blob: mat,
                momentum_blob: mom,
                step_count: steps.max(0) as u64,
                energy_norm: norm as f32,
                updated_at: parse_rfc3339_utc(&ts)?,
            })),
        }
    }

    /// Persist a `fast_matrix` snapshot row (write connection).
    pub async fn save_fast_matrix(&self, rec: &FastMatrixRecord) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO fast_matrix \
             (agent_id, embed_model_id, proj_version, matrix_blob, momentum_blob, \
              step_count, energy_norm, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
             ON CONFLICT(agent_id) DO UPDATE SET \
               embed_model_id = excluded.embed_model_id, proj_version = excluded.proj_version, \
               matrix_blob = excluded.matrix_blob, momentum_blob = excluded.momentum_blob, \
               step_count = excluded.step_count, energy_norm = excluded.energy_norm, \
               updated_at = excluded.updated_at",
            params![
                rec.agent_id,
                rec.embed_model_id,
                rec.proj_version as i64,
                rec.matrix_blob,
                rec.momentum_blob,
                rec.step_count as i64,
                rec.energy_norm as f64,
                rec.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Load a persisted `clock_state` row for `agent_id` (read-only WAL connection).
    pub async fn load_clock_state(&self, agent_id: &str) -> Result<Option<ClockStateRecord>> {
        let conn = self.read_conn.lock().await;
        let raw = conn
            .query_row(
                "SELECT agent_id, active_embed_model_id, embed_dim, clock_json, \
                        last_sleep_at, updated_at \
                 FROM clock_state WHERE agent_id = ?1",
                params![agent_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Option<String>>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                },
            )
            .optional()?;
        match raw {
            None => Ok(None),
            Some((aid, model, dim, clock_json, last_sleep, ts)) => Ok(Some(ClockStateRecord {
                agent_id: aid,
                active_embed_model_id: model,
                embed_dim: dim.max(0) as u32,
                clock_json,
                last_sleep_at: last_sleep.as_deref().map(parse_rfc3339_utc).transpose()?,
                updated_at: parse_rfc3339_utc(&ts)?,
            })),
        }
    }

    /// Persist a `clock_state` row (write connection).
    pub async fn save_clock_state(&self, rec: &ClockStateRecord) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO clock_state \
             (agent_id, active_embed_model_id, embed_dim, clock_json, last_sleep_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT(agent_id) DO UPDATE SET \
               active_embed_model_id = excluded.active_embed_model_id, \
               embed_dim = excluded.embed_dim, clock_json = excluded.clock_json, \
               last_sleep_at = excluded.last_sleep_at, updated_at = excluded.updated_at",
            params![
                rec.agent_id,
                rec.active_embed_model_id,
                rec.embed_dim as i64,
                rec.clock_json,
                rec.last_sleep_at.map(|dt| dt.to_rfc3339()),
                rec.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Insert or replace a counterfactual `ForkBranch` row (write connection).
    pub async fn upsert_fork_branch(&self, branch: &ForkBranch) -> Result<()> {
        let blob = vec128_to_le_bytes(&branch.predicted_z128);
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO fork_branches \
             (branch_id, parent_memory_id, condition_label, predicted_z128, \
              expected_value_score, status, created_at, ttl_expires_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
             ON CONFLICT(branch_id) DO UPDATE SET \
               condition_label = excluded.condition_label, \
               predicted_z128 = excluded.predicted_z128, \
               expected_value_score = excluded.expected_value_score, \
               status = excluded.status, \
               ttl_expires_at = excluded.ttl_expires_at",
            params![
                branch.branch_id,
                branch.parent_memory_id.0,
                branch.condition_label,
                blob,
                branch.expected_value_score as f64,
                branch.status.as_str(),
                branch.created_at.to_rfc3339(),
                branch.ttl_expires_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Fetch a single `ForkBranch` by `branch_id` (read-only WAL connection).
    pub async fn get_fork_branch(&self, branch_id: &str) -> Result<Option<ForkBranch>> {
        let conn = self.read_conn.lock().await;
        let raw = conn
            .query_row(
                "SELECT branch_id, parent_memory_id, condition_label, predicted_z128, \
                        expected_value_score, status, created_at, ttl_expires_at \
                 FROM fork_branches WHERE branch_id = ?1",
                params![branch_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                        r.get::<_, f64>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                    ))
                },
            )
            .optional()?;
        match raw {
            None => Ok(None),
            Some((bid, pid, label, blob, score, status, created, ttl)) => {
                let z128 = vec128_from_le_bytes(&blob).ok_or_else(|| {
                    anyhow::anyhow!("corrupt predicted_z128 blob in fork_branches")
                })?;
                Ok(Some(ForkBranch {
                    branch_id: bid,
                    parent_memory_id: MemoryId(pid),
                    condition_label: label,
                    predicted_z128: z128,
                    expected_value_score: score as f32,
                    status: BranchStatus::from_str_lossy(&status),
                    created_at: parse_rfc3339_utc(&created)?,
                    ttl_expires_at: parse_rfc3339_utc(&ttl)?,
                }))
            }
        }
    }

    /// List `ForkBranch` rows, optionally filtered by `BranchStatus`, newest first (read-only WAL connection).
    pub async fn list_fork_branches(
        &self,
        status_filter: Option<BranchStatus>,
        limit: usize,
    ) -> Result<Vec<ForkBranch>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.read_conn.lock().await;
        let map_row = |r: &rusqlite::Row<'_>| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
                r.get::<_, f64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
            ))
        };
        let raw_rows: Vec<_> = if let Some(st) = status_filter {
            let mut stmt = conn.prepare(
                "SELECT branch_id, parent_memory_id, condition_label, predicted_z128, \
                        expected_value_score, status, created_at, ttl_expires_at \
                 FROM fork_branches WHERE status = ?1 \
                 ORDER BY created_at DESC, branch_id ASC LIMIT ?2",
            )?;
            stmt.query_map(params![st.as_str(), limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            let mut stmt = conn.prepare(
                "SELECT branch_id, parent_memory_id, condition_label, predicted_z128, \
                        expected_value_score, status, created_at, ttl_expires_at \
                 FROM fork_branches \
                 ORDER BY created_at DESC, branch_id ASC LIMIT ?1",
            )?;
            stmt.query_map(params![limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut out = Vec::with_capacity(raw_rows.len());
        for (bid, pid, label, blob, score, status, created, ttl) in raw_rows {
            if let Some(z128) = vec128_from_le_bytes(&blob) {
                out.push(ForkBranch {
                    branch_id: bid,
                    parent_memory_id: MemoryId(pid),
                    condition_label: label,
                    predicted_z128: z128,
                    expected_value_score: score as f32,
                    status: BranchStatus::from_str_lossy(&status),
                    created_at: parse_rfc3339_utc(&created)?,
                    ttl_expires_at: parse_rfc3339_utc(&ttl)?,
                });
            }
        }
        Ok(out)
    }

    /// Update a `ForkBranch` status and condition label after HITL adjudication (write connection).
    pub async fn update_fork_branch_status(
        &self,
        branch_id: &str,
        status: BranchStatus,
        condition_label: &str,
    ) -> Result<bool> {
        let conn = self.conn.lock().await;
        let changed = conn.execute(
            "UPDATE fork_branches SET status = ?1, condition_label = ?2 WHERE branch_id = ?3",
            params![status.as_str(), condition_label, branch_id],
        )?;
        Ok(changed > 0)
    }

    /// Mark all `hypothesis` branches with `ttl_expires_at < now` as `expired` (write connection).
    pub async fn expire_stale_fork_branches(&self, now: DateTime<Utc>) -> Result<usize> {
        let conn = self.conn.lock().await;
        let changed = conn.execute(
            "UPDATE fork_branches SET status = 'expired' \
             WHERE status = 'hypothesis' AND ttl_expires_at < ?1",
            params![now.to_rfc3339()],
        )?;
        Ok(changed)
    }
}
