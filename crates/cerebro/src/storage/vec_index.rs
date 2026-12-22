#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;
pub use cerebro_math::vec_ops::dot_f32_8x;

use crate::{
    config::EMBEDDING_DIM,
    error::{CerebroError, CerebroResult},
    hope::LATENT_DIM,
    types::MemoryId,
};

/// Minimum L2 norm accepted for a non-zero semantic embedding vector.
pub const MIN_VECTOR_NORM: f32 = 1e-6;

/// SoA contiguous snapshot of L2-normalized 384-dim semantic vectors and
/// optional 128-dim TC-LeWM latent vectors (512 B/memory = 5.1 MB for 10k).
/// Immutable once published into `ArcSwap` for wait-free concurrent reads.
#[derive(Debug, Clone, Default)]
pub struct PureVecSnapshot {
    pub ids: Vec<MemoryId>,
    pub id_to_slot: HashMap<MemoryId, usize>,
    /// Contiguous flat L2-normalized 384-dim vectors (`len == ids.len() * EMBEDDING_DIM`).
    pub vecs_384: Vec<f32>,
    /// Contiguous flat L2-normalized 128-dim latent vectors (`len == ids.len() * LATENT_DIM`).
    pub vecs_128: Vec<f32>,
    /// Presence flags for `vecs_128` (`len == ids.len()`).
    pub has_latent: Vec<bool>,
    /// Tombstone flags (`true` = live, `false` = soft-deleted; compacted when > 20%).
    pub alive: Vec<bool>,
    pub live_count: usize,
}

impl PureVecSnapshot {
    fn compact_if_needed(&mut self) {
        let total = self.ids.len();
        if total == 0 || total.saturating_sub(self.live_count).saturating_mul(5) <= total {
            return;
        }
        let mut new_ids = Vec::with_capacity(self.live_count);
        let mut new_map = HashMap::with_capacity(self.live_count);
        let mut new_vecs = Vec::with_capacity(self.live_count * EMBEDDING_DIM);
        let mut new_vecs_128 = Vec::with_capacity(self.live_count * LATENT_DIM);
        let mut new_has_latent = Vec::with_capacity(self.live_count);
        let mut new_alive = Vec::with_capacity(self.live_count);

        for (slot, is_alive) in self.alive.iter().copied().enumerate() {
            if !is_alive {
                continue;
            }
            let new_slot = new_ids.len();
            let id = self.ids[slot].clone();
            new_map.insert(id.clone(), new_slot);
            new_ids.push(id);
            let start = slot * EMBEDDING_DIM;
            new_vecs.extend_from_slice(&self.vecs_384[start..start + EMBEDDING_DIM]);
            let start_128 = slot * LATENT_DIM;
            new_vecs_128.extend_from_slice(&self.vecs_128[start_128..start_128 + LATENT_DIM]);
            new_has_latent.push(self.has_latent[slot]);
            new_alive.push(true);
        }

        self.live_count = new_ids.len();
        self.ids = new_ids;
        self.id_to_slot = new_map;
        self.vecs_384 = new_vecs;
        self.vecs_128 = new_vecs_128;
        self.has_latent = new_has_latent;
        self.alive = new_alive;
    }

    fn upsert_normalized(&mut self, id: MemoryId, unit: &[f32; EMBEDDING_DIM]) {
        if let Some(&slot) = self.id_to_slot.get(&id) {
            let start = slot * EMBEDDING_DIM;
            self.vecs_384[start..start + EMBEDDING_DIM].copy_from_slice(unit);
            if !self.alive[slot] {
                self.alive[slot] = true;
                self.has_latent[slot] = false;
                let start_128 = slot * LATENT_DIM;
                self.vecs_128[start_128..start_128 + LATENT_DIM].fill(0.0);
                self.live_count += 1;
            }
        } else {
            let slot = self.ids.len();
            self.id_to_slot.insert(id.clone(), slot);
            self.ids.push(id);
            self.vecs_384.extend_from_slice(unit);
            self.vecs_128.extend_from_slice(&[0.0f32; LATENT_DIM]);
            self.has_latent.push(false);
            self.alive.push(true);
            self.live_count += 1;
        }
    }

    fn upsert_latent_normalized(&mut self, id: &MemoryId, unit_128: &[f32; LATENT_DIM]) -> bool {
        if let Some(&slot) = self.id_to_slot.get(id)
            && self.alive[slot]
        {
            let start = slot * LATENT_DIM;
            self.vecs_128[start..start + LATENT_DIM].copy_from_slice(unit_128);
            self.has_latent[slot] = true;
            return true;
        }
        false
    }

    fn remove_one(&mut self, id: &MemoryId) -> bool {
        if let Some(slot) = self.id_to_slot.remove(id)
            && self.alive[slot]
        {
            self.alive[slot] = false;
            self.has_latent[slot] = false;
            self.live_count = self.live_count.saturating_sub(1);
            return true;
        }
        false
    }
}

/// Lock-free (wait-free read) Pure Safe Rust cosine vector index.
#[derive(Clone)]
pub struct PureVecIndex {
    snap: Arc<ArcSwap<PureVecSnapshot>>,
    write_lock: Arc<Mutex<()>>,
}

impl Default for PureVecIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PureVecIndex {
    pub fn new() -> Self {
        Self {
            snap: Arc::new(ArcSwap::from_pointee(PureVecSnapshot::default())),
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn hydrate_from_rows(rows: impl IntoIterator<Item = (MemoryId, Vec<f32>)>) -> Self {
        let idx = Self::new();
        idx.replace_from_rows(rows);
        idx
    }

    pub fn replace_from_rows(&self, rows: impl IntoIterator<Item = (MemoryId, Vec<f32>)>) -> usize {
        let mut next = PureVecSnapshot::default();
        for (id, raw) in rows {
            if let Ok(unit) = l2_normalize_384(&raw) {
                next.upsert_normalized(id, &unit);
            }
        }
        let count = next.live_count;
        let _guard = self.lock_writers();
        self.snap.store(Arc::new(next));
        count
    }

    /// Validate, L2-normalize, and atomically upsert a 384-dim vector.
    pub fn upsert(&self, id: MemoryId, raw: &[f32]) -> CerebroResult<()> {
        let unit = l2_normalize_384(raw)?;
        let _guard = self.lock_writers();
        let mut next = (**self.snap.load()).clone();
        next.upsert_normalized(id, &unit);
        self.snap.store(Arc::new(next));
        Ok(())
    }

    /// Soft-delete a single vector by ID; compacts if tombstone ratio exceeds 20%.
    pub fn remove(&self, id: &MemoryId) -> bool {
        self.remove_batch(std::slice::from_ref(id)) > 0
    }

    /// Soft-delete a batch of vector IDs in one atomic snapshot swap.
    pub fn remove_batch(&self, ids: &[MemoryId]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let _guard = self.lock_writers();
        let current = self.snap.load();
        if !ids.iter().any(|id| current.id_to_slot.contains_key(id)) {
            return 0;
        }
        let mut next = (**current).clone();
        let mut removed = 0usize;
        for id in ids {
            if next.remove_one(id) {
                removed += 1;
            }
        }
        if removed > 0 {
            next.compact_if_needed();
            self.snap.store(Arc::new(next));
        }
        removed
    }

    /// Clear all indexed vectors (used during embedding model hot-swap).
    pub fn clear_all(&self) {
        let _guard = self.lock_writers();
        self.snap.store(Arc::new(PureVecSnapshot::default()));
    }

    pub fn len(&self) -> usize {
        self.snap.load().live_count
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Wait-free top-k cosine similarity search with deterministic `(score DESC, id ASC)` order.
    pub fn search_topk(
        &self,
        query_raw: &[f32],
        k: usize,
        allow: impl Fn(&MemoryId) -> bool,
    ) -> CerebroResult<Vec<(MemoryId, f32)>> {
        let query = l2_normalize_384(query_raw)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let snap = self.snap.load();
        let mut scored = Vec::with_capacity(snap.live_count.min(k.saturating_mul(4).max(64)));

        for (slot, is_alive) in snap.alive.iter().copied().enumerate() {
            if !is_alive {
                continue;
            }
            let id = &snap.ids[slot];
            if !allow(id) {
                continue;
            }
            let start = slot * EMBEDDING_DIM;
            let score = cerebro_math::vec_ops::cosine_clamped(dot_f32_8x(
                &query,
                &snap.vecs_384[start..start + EMBEDDING_DIM],
            ));
            scored.push((id.clone(), score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Validate, L2-normalize, and atomically upsert a 128-dim latent vector for an indexed memory.
    pub fn upsert_latent(&self, id: &MemoryId, z128: &[f32; LATENT_DIM]) -> CerebroResult<()> {
        let unit = l2_normalize_128(z128)?;
        let _guard = self.lock_writers();
        let current = self.snap.load();
        if !current.id_to_slot.contains_key(id) {
            return Ok(());
        }
        let mut next = (**current).clone();
        if next.upsert_latent_normalized(id, &unit) {
            self.snap.store(Arc::new(next));
        }
        Ok(())
    }

    /// Bulk-hydrate 128-dim latent vectors into existing live slots in one atomic snapshot swap.
    pub fn hydrate_latents(
        &self,
        rows: impl IntoIterator<Item = (MemoryId, [f32; LATENT_DIM])>,
    ) -> usize {
        let _guard = self.lock_writers();
        let mut next = (**self.snap.load()).clone();
        let mut hydrated = 0usize;
        for (id, raw) in rows {
            if let Ok(unit) = l2_normalize_128(&raw)
                && next.upsert_latent_normalized(&id, &unit)
            {
                hydrated += 1;
            }
        }
        if hydrated > 0 {
            self.snap.store(Arc::new(next));
        }
        hydrated
    }

    /// Clear all 128-dim latent vectors (used on projector coordinate-space shift / promotion).
    pub fn clear_latents(&self) {
        let _guard = self.lock_writers();
        let mut next = (**self.snap.load()).clone();
        next.vecs_128.fill(0.0);
        next.has_latent.fill(false);
        self.snap.store(Arc::new(next));
    }

    /// Number of live memories currently carrying a hydrated 128-dim latent vector.
    pub fn latent_len(&self) -> usize {
        let snap = self.snap.load();
        snap.alive
            .iter()
            .zip(snap.has_latent.iter())
            .filter(|&(&a, &h)| a && h)
            .count()
    }

    /// Wait-free top-k cosine similarity search in the 128-dim latent space
    /// with deterministic `(score DESC, id ASC)` order.
    pub fn search_latent_topk(
        &self,
        q128: &[f32; LATENT_DIM],
        k: usize,
        allow: impl Fn(&MemoryId) -> bool,
    ) -> CerebroResult<Vec<(MemoryId, f32)>> {
        let query = l2_normalize_128(q128)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let snap = self.snap.load();
        let mut scored = Vec::with_capacity(snap.live_count.min(k.saturating_mul(4).max(64)));

        for (slot, (&is_alive, &has_lat)) in
            snap.alive.iter().zip(snap.has_latent.iter()).enumerate()
        {
            if !is_alive || !has_lat {
                continue;
            }
            let id = &snap.ids[slot];
            if !allow(id) {
                continue;
            }
            let start = slot * LATENT_DIM;
            let score = cerebro_math::vec_ops::cosine_clamped(dot_f32_8x(
                &query,
                &snap.vecs_128[start..start + LATENT_DIM],
            ));
            scored.push((id.clone(), score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.0.cmp(&b.0.0)));
        scored.truncate(k);
        Ok(scored)
    }

    fn lock_writers(&self) -> std::sync::MutexGuard<'_, ()> {
        match self.write_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// Strict L2 normalization guard for 384-dim vectors (rejects dim!=384, NaN/Inf, norm<1e-6).
pub fn l2_normalize_384(raw: &[f32]) -> CerebroResult<[f32; EMBEDDING_DIM]> {
    if raw.len() > u32::MAX as usize
        || !cerebro_math::vec_ops::valid_embedding_dim(raw.len() as u32)
    {
        return Err(CerebroError::DimMismatch {
            expected: EMBEDDING_DIM,
            actual: raw.len(),
        });
    }
    let mut norm_sq = 0.0f64;
    for &x in raw {
        if !x.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        norm_sq += f64::from(x) * f64::from(x);
    }
    let norm = norm_sq.sqrt() as f32;
    if !norm_sq.is_finite() || !norm.is_finite() || norm < MIN_VECTOR_NORM {
        return Err(CerebroError::InvalidVector);
    }
    let inv_norm = 1.0f32 / norm;
    let mut out = [0.0f32; EMBEDDING_DIM];
    for (dst, &src) in out.iter_mut().zip(raw.iter()) {
        *dst = src * inv_norm;
    }
    Ok(out)
}

/// Strict L2 normalization guard for 128-dim latent vectors (rejects NaN/Inf, norm<1e-6).
pub fn l2_normalize_128(raw: &[f32; LATENT_DIM]) -> CerebroResult<[f32; LATENT_DIM]> {
    let mut norm_sq = 0.0f64;
    for &x in raw {
        if !x.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        norm_sq += f64::from(x) * f64::from(x);
    }
    let norm = norm_sq.sqrt() as f32;
    if !norm_sq.is_finite() || !norm.is_finite() || norm < MIN_VECTOR_NORM {
        return Err(CerebroError::InvalidVector);
    }
    let inv_norm = 1.0f32 / norm;
    let mut out = [0.0f32; LATENT_DIM];
    for (dst, &src) in out.iter_mut().zip(raw.iter()) {
        *dst = src * inv_norm;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basis(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[axis] = 1.0;
        v
    }

    #[test]
    fn dot_and_l2_guards() {
        let a: Vec<f32> = (0..EMBEDDING_DIM).map(|i| (i as f32) * 0.01).collect();
        let b: Vec<f32> = (0..EMBEDDING_DIM).map(|i| ((i % 7) as f32) - 3.0).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((naive - dot_f32_8x(&a, &b)).abs() < 1e-3);

        assert!(matches!(
            l2_normalize_384(&[1.0; 10]),
            Err(CerebroError::DimMismatch { .. })
        ));
        let mut nan_v = basis(0);
        nan_v[5] = f32::NAN;
        let mut inf_v = basis(0);
        inf_v[5] = f32::INFINITY;
        let mut tiny = vec![0.0f32; EMBEDDING_DIM];
        tiny[0] = 1e-7;
        for bad in [&[0.0; EMBEDDING_DIM][..], &nan_v, &inf_v, &tiny] {
            assert!(matches!(
                l2_normalize_384(bad),
                Err(CerebroError::InvalidVector)
            ));
        }
    }

    #[test]
    fn hydrate_upsert_search_tiebreak_and_compaction() -> CerebroResult<()> {
        let mut v_mid = vec![0.0f32; EMBEDDING_DIM];
        (v_mid[0], v_mid[1]) = (0.6, 0.8);
        let idx = PureVecIndex::hydrate_from_rows([
            (MemoryId("b".into()), basis(0)),
            (MemoryId("a".into()), basis(0)),
            (MemoryId("c".into()), v_mid),
            (MemoryId("bad".into()), vec![0.0; 12]),
        ]);
        assert_eq!(idx.len(), 3);

        let hits = idx.search_topk(&basis(0), 3, |_| true)?;
        assert_eq!(hits[0].0, MemoryId("a".into()));
        assert_eq!(hits[1].0, MemoryId("b".into()));
        assert_eq!(hits[2].0, MemoryId("c".into()));
        assert!((hits[0].1 - 1.0).abs() < 1e-5 && (hits[2].1 - 0.6).abs() < 1e-5);

        let filtered = idx.search_topk(&basis(0), 5, |id| id.0 != "a")?;
        assert_eq!((filtered.len(), &filtered[0].0), (2, &MemoryId("b".into())));

        idx.upsert(MemoryId("b".into()), &basis(1))?;
        let top = idx.search_topk(&basis(1), 1, |_| true)?;
        assert_eq!(top[0].0, MemoryId("b".into()));

        let idx2 = PureVecIndex::new();
        for i in 0..10 {
            idx2.upsert(MemoryId(format!("m{i}")), &basis(i))?;
        }
        assert!(idx2.remove(&MemoryId("m0".into())) && idx2.remove(&MemoryId("m1".into())));
        assert_eq!(idx2.snap.load().ids.len(), 10);
        let dropped = idx2.remove_batch(&[MemoryId("m2".into()), MemoryId("none".into())]);
        assert_eq!((dropped, idx2.len(), idx2.snap.load().ids.len()), (1, 7, 7));
        idx2.clear_all();
        assert!(idx2.is_empty() && idx2.snap.load().ids.is_empty());
        Ok(())
    }

    #[test]
    fn latent_128d_upsert_hydrate_search_and_clear() -> CerebroResult<()> {
        let idx = PureVecIndex::new();
        idx.upsert(MemoryId("m1".into()), &basis(0))?;
        idx.upsert(MemoryId("m2".into()), &basis(1))?;
        idx.upsert(MemoryId("m3".into()), &basis(2))?;
        assert_eq!(idx.latent_len(), 0);

        let mut z1 = [0.0f32; LATENT_DIM];
        z1[0] = 3.0;
        let mut z2 = [0.0f32; LATENT_DIM];
        z2[0] = 0.6;
        z2[1] = 0.8;
        let mut z3 = [0.0f32; LATENT_DIM];
        z3[1] = 2.0;

        idx.upsert_latent(&MemoryId("m1".into()), &z1)?;
        let hydrated = idx.hydrate_latents([
            (MemoryId("m2".into()), z2),
            (MemoryId("m3".into()), z3),
            (MemoryId("ghost".into()), z1),
        ]);
        assert_eq!(hydrated, 2);
        assert_eq!(idx.latent_len(), 3);

        let mut q = [0.0f32; LATENT_DIM];
        q[0] = 1.0;
        let hits = idx.search_latent_topk(&q, 3, |_| true)?;
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, MemoryId("m1".into()));
        assert_eq!(hits[1].0, MemoryId("m2".into()));
        assert!((hits[0].1 - 1.0).abs() < 1e-5);
        assert!((hits[1].1 - 0.6).abs() < 1e-5);

        let filtered = idx.search_latent_topk(&q, 3, |id| id.0 != "m1")?;
        assert_eq!(filtered[0].0, MemoryId("m2".into()));

        idx.clear_latents();
        assert_eq!(idx.latent_len(), 0);
        assert!(idx.search_latent_topk(&q, 3, |_| true)?.is_empty());
        Ok(())
    }
}
