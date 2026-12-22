#![forbid(unsafe_code)]

//! Deterministic nested-learning level clock and Novelty × PE surprise gate.
//!
//! Ported 1:1 from `nested_learning/src/nested_learning/levels.py` and backed
//! in production by Anneal-verified `cerebro_math::hope_clock::classify_quadrant_bp`.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use cerebro_math::hope_clock::{
    QUAD_FAMILIAR_SURPRISE, QUAD_NOVEL_CONSISTENT, QUAD_TOPIC_SHIFT, classify_quadrant_bp,
};
use serde::{Deserialize, Serialize};

use crate::error::{CerebroError, CerebroResult};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelSpec {
    pub name: String,
    pub update_period: NonZeroU64,
    pub warmup_steps: u64,
    pub jitter: u64,
}

impl LevelSpec {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        update_period: NonZeroU64,
        warmup_steps: u64,
        jitter: u64,
    ) -> Self {
        Self {
            name: name.into(),
            update_period,
            warmup_steps,
            jitter,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelState {
    pub last_step: Option<u64>,
    pub updates: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelClock {
    specs: BTreeMap<String, LevelSpec>,
    states: BTreeMap<String, LevelState>,
    step: u64,
}

impl LevelClock {
    pub fn new(specs: Vec<LevelSpec>) -> CerebroResult<Self> {
        let mut spec_map = BTreeMap::new();
        let mut state_map = BTreeMap::new();
        for spec in specs {
            if spec_map.contains_key(&spec.name) {
                return Err(CerebroError::InvalidState(format!(
                    "duplicate level name in LevelClock: {}",
                    spec.name
                )));
            }
            let name = spec.name.clone();
            spec_map.insert(name.clone(), spec);
            state_map.insert(name, LevelState::default());
        }
        Ok(Self {
            specs: spec_map,
            states: state_map,
            step: 0,
        })
    }

    /// Default HOPE triad: `fast` (1), `mid` (24), `slow` (168).
    #[must_use]
    pub fn default_hope_triad() -> Self {
        let fast = NonZeroU64::MIN;
        let mid = NonZeroU64::MIN.saturating_add(23);
        let slow = NonZeroU64::MIN.saturating_add(167);
        let mut specs = BTreeMap::new();
        let mut states = BTreeMap::new();
        for (name, period) in [("fast", fast), ("mid", mid), ("slow", slow)] {
            let key = name.to_string();
            specs.insert(key.clone(), LevelSpec::new(key.clone(), period, 0, 0));
            states.insert(key, LevelState::default());
        }
        Self {
            specs,
            states,
            step: 0,
        }
    }

    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    pub fn tick(&mut self) {
        self.step = self.step.saturating_add(1);
    }

    pub fn should_update(&self, name: &str) -> CerebroResult<bool> {
        let spec = self
            .specs
            .get(name)
            .ok_or_else(|| CerebroError::InvalidState(format!("unknown level: {name}")))?;
        let state = self.states.get(name).ok_or_else(|| {
            CerebroError::InvalidState(format!("missing state for level: {name}"))
        })?;
        if self.step < spec.warmup_steps {
            return Ok(false);
        }
        let jitter_offset = if spec.jitter > 0 {
            self.step % spec.jitter.saturating_add(1)
        } else {
            0
        };
        let period = spec.update_period.get().saturating_add(jitter_offset);
        match state.last_step {
            None => Ok(true),
            Some(last) => Ok(self.step.saturating_sub(last) >= period),
        }
    }

    pub fn record_update(&mut self, name: &str) -> CerebroResult<()> {
        let state = self
            .states
            .get_mut(name)
            .ok_or_else(|| CerebroError::InvalidState(format!("unknown level: {name}")))?;
        state.last_step = Some(self.step);
        state.updates = state.updates.saturating_add(1);
        Ok(())
    }

    #[must_use]
    pub const fn specs(&self) -> &BTreeMap<String, LevelSpec> {
        &self.specs
    }

    #[must_use]
    pub const fn states(&self) -> &BTreeMap<String, LevelState> {
        &self.states
    }

    #[must_use]
    pub fn state(&self, name: &str) -> Option<LevelState> {
        self.states.get(name).copied()
    }

    #[must_use]
    pub fn levels_in_frequency_order(&self) -> Vec<&LevelSpec> {
        let mut ordered: Vec<&LevelSpec> = self.specs.values().collect();
        ordered.sort_by_key(|spec| (spec.update_period.get(), spec.name.as_str()));
        ordered
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quadrant {
    TopicShiftExplore,
    NovelConsistent,
    FamiliarSurprise,
    RedundantReinforce,
}

impl Quadrant {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TopicShiftExplore => "topic_shift_explore",
            Self::NovelConsistent => "novel_consistent",
            Self::FamiliarSurprise => "familiar_surprise",
            Self::RedundantReinforce => "redundant_reinforce",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackType {
    TurnTransition,
    ActionOutcome,
}

impl TrackType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnTransition => "turn_transition",
            Self::ActionOutcome => "action_outcome",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurpriseGate {
    novelty_threshold: f32,
    pe_threshold: f32,
}

impl SurpriseGate {
    pub const MIN_THRESHOLD: f32 = 0.15;
    pub const MAX_THRESHOLD: f32 = 0.85;
    pub const DEFAULT_THRESHOLD: f32 = 0.70;

    #[must_use]
    pub fn new(novelty_threshold: f32, pe_threshold: f32) -> Self {
        Self {
            novelty_threshold: clamp_threshold(novelty_threshold),
            pe_threshold: clamp_threshold(pe_threshold),
        }
    }

    #[must_use]
    pub const fn novelty_threshold(&self) -> f32 {
        self.novelty_threshold
    }

    #[must_use]
    pub const fn pe_threshold(&self) -> f32 {
        self.pe_threshold
    }

    pub fn set_thresholds(&mut self, novelty_threshold: f32, pe_threshold: f32) {
        self.novelty_threshold = clamp_threshold(novelty_threshold);
        self.pe_threshold = clamp_threshold(pe_threshold);
    }

    pub fn adapt_thresholds(&mut self, novelty_quantile: f32, pe_quantile: f32, ema_alpha: f32) {
        let a = if ema_alpha.is_finite() {
            ema_alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if novelty_quantile.is_finite() {
            self.novelty_threshold =
                clamp_threshold((1.0 - a) * self.novelty_threshold + a * novelty_quantile);
        }
        if pe_quantile.is_finite() {
            self.pe_threshold = clamp_threshold((1.0 - a) * self.pe_threshold + a * pe_quantile);
        }
    }

    #[must_use]
    pub fn classify(&self, novelty: f32, pe: f32) -> Quadrant {
        match classify_quadrant_bp(
            unit_to_bp(novelty),
            unit_to_bp(pe),
            unit_to_bp(self.novelty_threshold),
            unit_to_bp(self.pe_threshold),
        ) {
            QUAD_TOPIC_SHIFT => Quadrant::TopicShiftExplore,
            QUAD_NOVEL_CONSISTENT => Quadrant::NovelConsistent,
            QUAD_FAMILIAR_SURPRISE => Quadrant::FamiliarSurprise,
            _ => Quadrant::RedundantReinforce,
        }
    }
}

impl Default for SurpriseGate {
    fn default() -> Self {
        Self {
            novelty_threshold: Self::DEFAULT_THRESHOLD,
            pe_threshold: Self::DEFAULT_THRESHOLD,
        }
    }
}

#[inline]
fn clamp_threshold(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(SurpriseGate::MIN_THRESHOLD, SurpriseGate::MAX_THRESHOLD)
    } else {
        SurpriseGate::DEFAULT_THRESHOLD
    }
}

#[inline]
fn unit_to_bp(raw: f32) -> u32 {
    if raw.is_finite() {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (raw.clamp(0.0, 1.0) * 10_000.0).round() as u32
        }
    } else {
        0
    }
}
