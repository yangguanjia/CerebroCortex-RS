#![forbid(unsafe_code)]

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::types::{AgentId, EmotionalValence, MemoryId, MemoryLayer, MemoryType, Visibility};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNode {
    pub id: MemoryId,
    pub content: String,
    pub memory_type: MemoryType,
    pub layer: MemoryLayer,
    pub salience: f32,
    pub tags: Vec<String>,
    pub agent_id: Option<AgentId>,
    pub visibility: Visibility,
    pub thread_id: Option<String>,
    pub emotional_valence: Option<EmotionalValence>,
    pub emotional_intensity: f32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub access_count: u32,
    /// ACT-R timestamps — capped at MAX_STORED_TIMESTAMPS (50)
    pub access_times: Vec<DateTime<Utc>>,
    pub strength: StrengthState,
    pub metadata: serde_json::Value,
    /// Bi-temporal validity start (`valid_from`). Defaults to `Utc::now()` when deserializing legacy JSON.
    #[serde(default = "default_valid_from")]
    pub valid_from: DateTime<Utc>,
    /// Bi-temporal validity end (`None` = active; `Some(ts)` = superseded/expired).
    #[serde(default)]
    pub valid_to: Option<DateTime<Utc>>,
    /// Pointer to the newer `MemoryId` that superseded this memory (`A > C` sovereign overwrite).
    #[serde(default)]
    pub superseded_by: Option<MemoryId>,
}

fn default_valid_from() -> DateTime<Utc> {
    Utc::now()
}

impl MemoryNode {
    pub fn new(content: impl Into<String>, memory_type: MemoryType) -> Self {
        let now = Utc::now();
        Self {
            id: MemoryId::new(),
            content: content.into(),
            memory_type,
            layer: MemoryLayer::Working,
            salience: 0.5,
            tags: vec![],
            agent_id: None,
            visibility: Visibility::Shared,
            thread_id: None,
            emotional_valence: None,
            emotional_intensity: 0.0,
            created_at: now,
            updated_at: now,
            access_count: 0,
            access_times: vec![now],
            strength: StrengthState::default(),
            metadata: serde_json::Value::Null,
            valid_from: now,
            valid_to: None,
            superseded_by: None,
        }
    }

    /// Record an access at `at`, bumping `access_count` and appending to
    /// `access_times` while enforcing the `MAX_STORED_TIMESTAMPS` cap (CB-030).
    ///
    /// The vec is the ACT-R retrieval history; keeping only the most-recent N
    /// entries bounds per-row growth on the recall hot path without changing the
    /// base-level-activation estimate (the oldest traces contribute least).
    pub fn record_access(&mut self, at: DateTime<Utc>) {
        self.access_count = self.access_count.saturating_add(1);
        self.access_times.push(at);
        let cap = crate::config::MAX_STORED_TIMESTAMPS;
        if self.access_times.len() > cap {
            // Drop the oldest, keep the `cap` most-recent timestamps.
            let drop = self.access_times.len() - cap;
            self.access_times.drain(0..drop);
        }
    }

    /// Record an FSRS review on recall: recompute stability + difficulty from
    /// the current retrievability and stamp `last_review = at`.
    /// When retrievability has decayed below the lapse floor (`R < 0.2`), the
    /// review is treated as a re-learning lapse (`update_stability_on_lapse`)
    /// rather than a smooth recall; otherwise `update_stability_on_recall`
    /// grows stability gradually.
    pub fn record_recall_review(&mut self, at: DateTime<Utc>) {
        use crate::activation::fsrs;
        let since = self.strength.last_review.unwrap_or(self.created_at);
        let elapsed_days = ((at - since).num_seconds() as f32 / 86_400.0).max(0.0);
        let r = fsrs::retrievability(elapsed_days, self.strength.stability);
        if r < 0.2 {
            self.strength.stability =
                fsrs::update_stability_on_lapse(self.strength.stability, self.strength.difficulty);
        } else {
            self.strength.stability = fsrs::update_stability_on_recall(
                self.strength.stability,
                self.strength.difficulty,
                r,
            );
        }
        self.strength.difficulty = fsrs::update_difficulty_on_recall(self.strength.difficulty, r);
        self.strength.last_review = Some(at);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrengthState {
    pub stability: f32,  // FSRS S parameter
    pub difficulty: f32, // FSRS D parameter
    pub last_review: Option<DateTime<Utc>>,
}

impl Default for StrengthState {
    fn default() -> Self {
        Self {
            stability: crate::config::FSRS_INITIAL_STABILITY,
            difficulty: crate::config::FSRS_INITIAL_DIFFICULTY,
            last_review: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MAX_STORED_TIMESTAMPS;

    #[test]
    fn record_access_caps_timestamps_and_keeps_most_recent() {
        let mut node = MemoryNode::new("hi", MemoryType::Semantic);
        // starts with a single creation timestamp
        assert_eq!(node.access_times.len(), 1);

        // push well past the cap with strictly-increasing timestamps
        let base = Utc::now();
        let total = MAX_STORED_TIMESTAMPS + 25;
        for i in 0..total {
            node.record_access(base + chrono::Duration::seconds(i as i64));
        }

        // access_count counts every recorded access (initial seed not counted)
        assert_eq!(node.access_count as usize, total);
        // the vec never exceeds the cap
        assert_eq!(node.access_times.len(), MAX_STORED_TIMESTAMPS);
        // and it retained the most-recent entries (last pushed is preserved)
        let last = base + chrono::Duration::seconds((total - 1) as i64);
        assert_eq!(*node.access_times.last().unwrap(), last);
        // the oldest retained entry is exactly cap-1 back from the last
        let oldest_kept = base + chrono::Duration::seconds((total - MAX_STORED_TIMESTAMPS) as i64);
        assert_eq!(node.access_times[0], oldest_kept);
    }

    #[test]
    fn record_access_below_cap_appends() {
        let mut node = MemoryNode::new("hi", MemoryType::Semantic);
        node.record_access(Utc::now());
        assert_eq!(node.access_times.len(), 2);
        assert_eq!(node.access_count, 1);
    }

    #[test]
    fn record_recall_review_sets_last_review_and_grows_stability() {
        let mut node = MemoryNode::new("hi", MemoryType::Semantic);
        // Before any recall, last_review is unset — which is exactly why
        // activation_at_risk (WHERE fsrs_last_review IS NOT NULL) was always empty.
        assert!(node.strength.last_review.is_none());
        let s0 = node.strength.stability;

        let later = node.created_at + chrono::Duration::days(3);
        node.record_recall_review(later);

        // last_review is now stamped → the row becomes visible to activation_at_risk.
        assert_eq!(node.strength.last_review, Some(later));
        // A successful recall sharpens the memory: stability rises.
        assert!(
            node.strength.stability > s0,
            "stability should grow on recall: {s0} → {}",
            node.strength.stability
        );
        // Difficulty stays within the FSRS-valid range.
        assert!((1.0..=10.0).contains(&node.strength.difficulty));
    }

    #[test]
    fn record_recall_review_lapses_on_severely_forgotten_memory() {
        let mut node = MemoryNode::new("stale memory", MemoryType::Semantic);
        node.strength.stability = 1.0;
        node.strength.difficulty = 5.0;
        // 100 days elapsed with S=1.0 → R = 1/(1 + 100/9) ≈ 0.082 < 0.2 → lapse
        let much_later = node.created_at + chrono::Duration::days(100);
        node.record_recall_review(much_later);
        assert!(
            node.strength.stability < 1.0,
            "severely decayed memory should lapse: got {}",
            node.strength.stability
        );
        assert!(
            node.strength.difficulty > 5.0,
            "low-R review should increase difficulty: got {}",
            node.strength.difficulty
        );
    }
}
