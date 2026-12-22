#![forbid(unsafe_code)]

use std::{env, path::PathBuf};

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

pub fn data_dir() -> PathBuf {
    if let Ok(v) = env::var("CEREBRO_DATA_DIR") {
        PathBuf::from(v)
    } else {
        dirs_next::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join(".cerebro-cortex")
    }
}

pub fn sqlite_db() -> PathBuf {
    data_dir().join("cerebro.db")
}
pub fn export_dir() -> PathBuf {
    data_dir().join("exports")
}

/// Directory containing locally downloaded ONNX embedding models.
///
/// Resolution order:
/// 1. `CEREBRO_MODELS_DIR` env var (when set and non-empty)
/// 2. Relative `../models`, `models`, or `../../../models` (workspace / test cwd)
/// 3. `~/.cerebro-cortex/models` (`data_dir().join("models")`)
pub fn models_dir() -> PathBuf {
    if let Ok(v) = env::var("CEREBRO_MODELS_DIR") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    for candidate in [
        PathBuf::from("../models"),
        PathBuf::from("models"),
        PathBuf::from("../../../models"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    data_dir().join("models")
}

// ---------------------------------------------------------------------------
// Embedding & 384-dim Unified Sensory Profiles (Tier 0–4)
// ---------------------------------------------------------------------------
pub const EMBED_MODEL: &str = "ibm-granite/granite-embedding-97m-multilingual-r2";
pub const FALLBACK_EMBED_MODEL: &str = "intfloat/multilingual-e5-small";
pub const EMBEDDING_DIM: usize = cerebro_math::vec_ops::UNIFIED_EMBEDDING_DIM as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PoolingMode {
    Cls,
    Mean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PromptMode {
    None,
    /// E5 family required asymmetric prefixes: `query: {text}` / `passage: {text}`.
    E5QueryPassage,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbeddingProfile {
    pub id: String,
    pub tier: u8,
    pub native_dim: usize,
    pub target_dim: usize,
    pub max_tokens: usize,
    pub pooling: PoolingMode,
    pub prompt_mode: PromptMode,
    pub local_dir: Option<PathBuf>,
    pub onnx_filename: Option<String>,
}

/// Preset registry of all 17 Tier 0–4 embedding profiles.
///
/// - Default primary (Tier 1): `ibm-granite/granite-embedding-97m-multilingual-r2`
/// - Zero-config fallback (Tier 1): `intfloat/multilingual-e5-small`
/// - Higher-dimensional models (768d / 1024d) unify to `EMBEDDING_DIM` (384) via MRL + L2 norm.
pub fn preset_embedding_profiles() -> Vec<EmbeddingProfile> {
    let root = models_dir();
    vec![
        // Tier 0: Zero-model Nano (FTS5 + Graph only)
        EmbeddingProfile {
            id: "none".to_string(),
            tier: 0,
            native_dim: 0,
            target_dim: 0,
            max_tokens: 0,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: None,
            onnx_filename: None,
        },
        // Tier 1: Ultra-light edge (<150M)
        EmbeddingProfile {
            id: EMBED_MODEL.to_string(),
            tier: 1,
            native_dim: 384,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("granite-embedding-97m-multilingual-r2")),
            onnx_filename: Some("model_quint8_avx2.onnx".to_string()),
        },
        EmbeddingProfile {
            id: FALLBACK_EMBED_MODEL.to_string(),
            tier: 1,
            native_dim: 384,
            target_dim: EMBEDDING_DIM,
            max_tokens: 512,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::E5QueryPassage,
            local_dir: Some(root.join("multilingual-e5-small")),
            onnx_filename: Some("model_qint8_avx512_vnni.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "jhu-clsp/mmbert-small".to_string(),
            tier: 1,
            native_dim: 384,
            target_dim: EMBEDDING_DIM,
            max_tokens: 8_192,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("mmbert-small")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "BAAI/bge-small-en-v1.5".to_string(),
            tier: 1,
            native_dim: 384,
            target_dim: EMBEDDING_DIM,
            max_tokens: 512,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: None,
            onnx_filename: None,
        },
        // Tier 2: Mid-weight edge/desktop (230M–315M, MRL -> 384)
        EmbeddingProfile {
            id: "jinaai/jina-embeddings-v5-text-nano".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("jina-embeddings-v5-text-nano")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "microsoft/harrier-oss-v1-270m".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("harrier-oss-v1-270m")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "google/embeddinggemma-300m".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 2_048,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("embeddinggemma-300m")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "ibm-granite/granite-embedding-311m-multilingual-r2".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("granite-embedding-311m-multilingual-r2")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "Snowflake/snowflake-arctic-embed-m-v2.0".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 8_192,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("snowflake-arctic-embed-m-v2.0")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "nomic-ai/nomic-embed-text-v2-moe".to_string(),
            tier: 2,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 512,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("nomic-embed-text-v2-moe")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        // Tier 3: Workstation flagship (560M–680M, MRL -> 384)
        EmbeddingProfile {
            id: "Qwen/Qwen3-Embedding-0.6B".to_string(),
            tier: 3,
            native_dim: 1_024,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("Qwen3-Embedding-0.6B")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "microsoft/harrier-oss-v1-0.6b".to_string(),
            tier: 3,
            native_dim: 1_024,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("harrier-oss-v1-0.6b")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "perplexity-ai/pplx-embed-v1-0.6b".to_string(),
            tier: 3,
            native_dim: 1_024,
            target_dim: EMBEDDING_DIM,
            max_tokens: 8_192,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("pplx-embed-v1-0.6b")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "BAAI/bge-m3".to_string(),
            tier: 3,
            native_dim: 1_024,
            target_dim: EMBEDDING_DIM,
            max_tokens: 8_192,
            pooling: PoolingMode::Cls,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("bge-m3")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        // Tier 4: Multimodal sensory membrane (MRL -> 384)
        EmbeddingProfile {
            id: "google/EmbeddingGemma-2".to_string(),
            tier: 4,
            native_dim: 768,
            target_dim: EMBEDDING_DIM,
            max_tokens: 8_192,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("EmbeddingGemma-2")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
        EmbeddingProfile {
            id: "jinaai/jina-embeddings-v4".to_string(),
            tier: 4,
            native_dim: 2_048,
            target_dim: EMBEDDING_DIM,
            max_tokens: 32_768,
            pooling: PoolingMode::Mean,
            prompt_mode: PromptMode::None,
            local_dir: Some(root.join("jina-embeddings-v4")),
            onnx_filename: Some("model_quantized.onnx".to_string()),
        },
    ]
}

/// Default primary embedding profile (`ibm-granite/granite-embedding-97m-multilingual-r2`).
pub fn default_embedding_profile() -> EmbeddingProfile {
    resolve_embedding_profile(EMBED_MODEL).unwrap_or_else(|| EmbeddingProfile {
        id: EMBED_MODEL.to_string(),
        tier: 1,
        native_dim: EMBEDDING_DIM,
        target_dim: EMBEDDING_DIM,
        max_tokens: 32_768,
        pooling: PoolingMode::Cls,
        prompt_mode: PromptMode::None,
        local_dir: Some(models_dir().join("granite-embedding-97m-multilingual-r2")),
        onnx_filename: Some("model_quint8_avx2.onnx".to_string()),
    })
}

/// Fallback embedding profile (`intfloat/multilingual-e5-small`).
pub fn fallback_embedding_profile() -> EmbeddingProfile {
    resolve_embedding_profile(FALLBACK_EMBED_MODEL).unwrap_or_else(|| EmbeddingProfile {
        id: FALLBACK_EMBED_MODEL.to_string(),
        tier: 1,
        native_dim: EMBEDDING_DIM,
        target_dim: EMBEDDING_DIM,
        max_tokens: 512,
        pooling: PoolingMode::Mean,
        prompt_mode: PromptMode::E5QueryPassage,
        local_dir: Some(models_dir().join("multilingual-e5-small")),
        onnx_filename: Some("model_qint8_avx512_vnni.onnx".to_string()),
    })
}

/// Resolve an embedding profile by full HuggingFace ID or short alias.
/// Applies `CEREBRO_EMBED_ONNX_DIR` override to `local_dir` if set.
pub fn resolve_embedding_profile(model_id: &str) -> Option<EmbeddingProfile> {
    let key = model_id.trim();
    let canonical = match key {
        "" | "none" | "disabled" => "none",
        "granite-97m-multilingual-r2" | "granite-embedding-97m-multilingual-r2" => EMBED_MODEL,
        "multilingual-e5-small" | "e5-small" => FALLBACK_EMBED_MODEL,
        "bge-small-en-v1.5" => "BAAI/bge-small-en-v1.5",
        "granite-311m-r2" | "granite-311m-multilingual-r2" => {
            "ibm-granite/granite-embedding-311m-multilingual-r2"
        }
        "jina-v5-nano" => "jinaai/jina-embeddings-v5-text-nano",
        "harrier-270m" => "microsoft/harrier-oss-v1-270m",
        "qwen3-0.6b" => "Qwen/Qwen3-Embedding-0.6B",
        other => other,
    };

    let mut profile = preset_embedding_profiles()
        .into_iter()
        .find(|p| p.id.eq_ignore_ascii_case(canonical))?;

    if let Ok(override_dir) = env::var("CEREBRO_EMBED_ONNX_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            profile.local_dir = Some(PathBuf::from(trimmed));
        }
    }
    Some(profile)
}

// ---------------------------------------------------------------------------
// ACT-R parameters — mirrors Python config.py exactly
// ---------------------------------------------------------------------------
pub const ACTR_DECAY_RATE: f32 = 0.5;
pub const ACTR_MIN_TIME_SECONDS: f32 = 1.0;
pub const ACTR_RETRIEVAL_THRESHOLD: f32 = 0.0;
pub const ACTR_NOISE: f32 = 0.4;
pub const MAX_STORED_TIMESTAMPS: usize = 50;

// ---------------------------------------------------------------------------
// FSRS parameters
// ---------------------------------------------------------------------------
pub const FSRS_INITIAL_STABILITY: f32 = 1.0;
pub const FSRS_INITIAL_DIFFICULTY: f32 = 5.0;
pub const FSRS_MIN_STABILITY: f32 = 0.1;
pub const FSRS_MAX_STABILITY: f32 = 365.0;

// ---------------------------------------------------------------------------
// Recall scoring weights
// ---------------------------------------------------------------------------
pub const SCORE_WEIGHT_VECTOR: f32 = 0.35;
pub const SCORE_WEIGHT_ACTIVATION: f32 = 0.30;
pub const SCORE_WEIGHT_RETRIEVABILITY: f32 = 0.20;
pub const SCORE_WEIGHT_SALIENCE: f32 = 0.15;

// ---------------------------------------------------------------------------
// Spreading activation
// ---------------------------------------------------------------------------
pub const SPREADING_MAX_HOPS: u8 = 2;
pub const SPREADING_DECAY_PER_HOP: f32 = 0.6;
pub const SPREADING_ACTIVATION_THRESHOLD: f32 = 0.05;
pub const SPREADING_MAX_ACTIVATED: usize = 50;
pub const LINK_DECAY_HALFLIFE_DAYS: f32 = 30.0;

// ---------------------------------------------------------------------------
// Dream engine
// ---------------------------------------------------------------------------
pub const DREAM_MAX_LLM_CALLS: usize = 20;

// ---------------------------------------------------------------------------
// Exo-evolution — competence selection (docs/evolutionary-layer.md)
// ---------------------------------------------------------------------------
/// A procedure whose salience decays to (or below) this floor is tagged
/// `prune_candidate` — selection pressure made concrete, so dream's pruning
/// phase can retire it. Reached by repeated failure (`record_procedure_outcome`,
/// −0.15 each) or by repeatedly losing a niche competition (the new
/// `skill_competition` dream phase). Shared by `cerebro-mcp`'s dispatch and the
/// dream engine so the demote floor can't drift between the two writers.
pub const PRUNE_CANDIDATE_SALIENCE: f32 = 0.25;

// ---------------------------------------------------------------------------
// Wave 2 HOPE Runtime Mode Switch (`CEREBRO_HOPE_MODE`)
// ---------------------------------------------------------------------------

/// Runtime mode for HOPE parallel residual & 128d TC-LeWM latent phantom hops.
///
/// - `Bypass`: 100% zero-residual baseline (skips `fast_matrix` and 128d phantom hop).
/// - `Shadow`: computes `s_t`, predicted residual `s_hat_next`, and records PE telemetry
///   without altering recall ranking (safe production calibration default).
/// - `Active`: fuses 384d primary candidates with 128d latent phantom-hop candidates,
///   gating all modulation through Layer-5 apical-basal coincidence detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HopeRuntimeMode {
    Bypass,
    #[default]
    Shadow,
    Active,
}

impl HopeRuntimeMode {
    /// Parse `bypass` / `shadow` / `active` (case-insensitive); defaults to `Shadow`.
    #[must_use]
    pub fn parse_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bypass" | "off" | "0" => Self::Bypass,
            "active" | "on" | "1" => Self::Active,
            _ => Self::Shadow,
        }
    }

    /// Read from `CEREBRO_HOPE_MODE` (defaults to `Shadow`).
    #[must_use]
    pub fn from_env() -> Self {
        match env::var("CEREBRO_HOPE_MODE") {
            Ok(v) => Self::parse_lossy(&v),
            Err(_) => Self::Shadow,
        }
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Bypass => "bypass",
            Self::Shadow => "shadow",
            Self::Active => "active",
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime config (from env)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct Config {
    pub db_path: PathBuf,
    pub anthropic_key: Option<String>,
    pub embed_model: String,
}

impl Config {
    pub fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            db_path: sqlite_db(),
            anthropic_key: env::var("ANTHROPIC_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            embed_model: env::var("CEREBRO_EMBED_MODEL")
                .unwrap_or_else(|_| EMBED_MODEL.to_string()),
        })
    }
}

// ---------------------------------------------------------------------------
// Micro-JEPA predictive layer config (`RFC-JEPA-04` §3, `docs/jepa/GROUNDING_MAP.md`)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct JepaConfig {
    /// Master toggle (`CEREBRO_JEPA_ENABLED`, default `true` when embeddings active).
    pub enabled: bool,
    /// Minimum training steps before JEPA predictions modulate recall/REM (`CEREBRO_JEPA_MIN_STEPS`, default `32`).
    pub min_steps: u64,
    /// Phantom-hop `VectorStore` seeds per head (`CEREBRO_JEPA_RECALL_SEEDS`, default `2`).
    pub recall_seeds_per_head: usize,
    /// Predictive-coding salience modulation gain $\kappa_{\text{sal}}$ (`CEREBRO_JEPA_SURPRISE_GAIN`, default `0.18`).
    pub surprise_gain: f32,
    /// Zero-LLM Dream Phase 8 REM latent rollouts (`CEREBRO_JEPA_OFFLINE_REM`, default `true`).
    pub offline_rem: bool,
    /// Active text embedding model ID (`embed_model`, empty -> FTS5-only).
    pub embed_model_id: String,
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_steps: 32,
            recall_seeds_per_head: 2,
            surprise_gain: 0.18,
            offline_rem: true,
            embed_model_id: EMBED_MODEL.to_string(),
        }
    }
}

impl JepaConfig {
    pub fn from_env(embed_model: &str) -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    false
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    true
                }
                _ => default,
            }
        };

        let enabled = !embed_model.trim().is_empty() && parse_bool("CEREBRO_JEPA_ENABLED", true);
        let min_steps = env::var("CEREBRO_JEPA_MIN_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(32)
            .max(1);
        let recall_seeds_per_head = env::var("CEREBRO_JEPA_RECALL_SEEDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 16);
        let surprise_gain = env::var("CEREBRO_JEPA_SURPRISE_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.18)
            .clamp(0.0, 0.5);
        let offline_rem = parse_bool("CEREBRO_JEPA_OFFLINE_REM", true);

        Self {
            enabled,
            min_steps,
            recall_seeds_per_head,
            surprise_gain,
            offline_rem,
            embed_model_id: if embed_model.trim().is_empty() {
                EMBED_MODEL.to_string()
            } else {
                embed_model.trim().to_string()
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Layer-5 (L5) pyramidal cortical integration config (`L0..L4`, `D16`)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct L5Config {
    /// Master toggle (`CEREBRO_L5_ENABLED`, default `true` when embeddings active).
    pub enabled: bool,
    /// Top-down apical coincidence gain $\gamma_{\text{apical}}$ (`CEREBRO_L5_APICAL_GAIN`, default `0.30`).
    pub apical_gain: f32,
    /// Bottom-up basal evidence floor $\theta_B$ (`CEREBRO_L5_BASAL_FLOOR`, default `0.22`).
    pub basal_floor: f32,
    /// Nascent REM spine TTL in days before pruning (`CEREBRO_L5_NASCENT_TTL_DAYS`, default `7.0`).
    pub nascent_ttl_days: f32,
    /// Waking spine-head LTP maturation delta (`CEREBRO_L5_SPINE_LTP_DELTA`, default `0.22`).
    pub spine_ltp_delta: f32,
    /// Minimum JEPA surprise $z$-score for one-shot BTSP plateau (`CEREBRO_L5_BTSP_SURPRISE_Z`, default `2.5`).
    pub btsp_surprise_z: f32,
    /// Minimum amygdala arousal for one-shot BTSP plateau (`CEREBRO_L5_BTSP_AROUSAL`, default `0.65`).
    pub btsp_arousal: f32,
}

impl Default for L5Config {
    fn default() -> Self {
        Self {
            enabled: true,
            apical_gain: 0.30,
            basal_floor: 0.22,
            nascent_ttl_days: 7.0,
            spine_ltp_delta: 0.22,
            btsp_surprise_z: 2.5,
            btsp_arousal: 0.65,
        }
    }
}

impl L5Config {
    pub fn from_env(embed_model: &str) -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    false
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    true
                }
                _ => default,
            }
        };
        let parse_f32 = |key: &str, default: f32, lo: f32, hi: f32| -> f32 {
            env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(default)
                .clamp(lo, hi)
        };

        Self {
            enabled: !embed_model.trim().is_empty() && parse_bool("CEREBRO_L5_ENABLED", true),
            apical_gain: parse_f32("CEREBRO_L5_APICAL_GAIN", 0.30, 0.0, 1.0),
            basal_floor: parse_f32("CEREBRO_L5_BASAL_FLOOR", 0.22, 0.05, 0.60),
            nascent_ttl_days: parse_f32("CEREBRO_L5_NASCENT_TTL_DAYS", 7.0, 0.1, 365.0),
            spine_ltp_delta: parse_f32("CEREBRO_L5_SPINE_LTP_DELTA", 0.22, 0.0, 0.75),
            btsp_surprise_z: parse_f32("CEREBRO_L5_BTSP_SURPRISE_Z", 2.5, 0.5, 3.0),
            btsp_arousal: parse_f32("CEREBRO_L5_BTSP_AROUSAL", 0.65, 0.1, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_profiles_register_all_17_tiers() {
        let profiles = preset_embedding_profiles();
        assert_eq!(profiles.len(), 17);
        assert_eq!(default_embedding_profile().id, EMBED_MODEL);
        assert_eq!(fallback_embedding_profile().id, FALLBACK_EMBED_MODEL);
        assert!(profiles.iter().any(|p| p.tier == 0));
        assert!(profiles.iter().any(|p| p.tier == 1));
        assert!(profiles.iter().any(|p| p.tier == 2));
        assert!(profiles.iter().any(|p| p.tier == 3));
        assert!(profiles.iter().any(|p| p.tier == 4));
    }

    #[test]
    fn resolve_aliases_work() {
        let g = resolve_embedding_profile("granite-97m-multilingual-r2");
        assert_eq!(g.as_ref().map(|p| p.id.as_str()), Some(EMBED_MODEL));
        let e5 = resolve_embedding_profile("multilingual-e5-small");
        assert_eq!(
            e5.as_ref().map(|p| p.prompt_mode),
            Some(PromptMode::E5QueryPassage)
        );
    }

    #[test]
    fn hope_runtime_mode_parsing() {
        assert_eq!(HopeRuntimeMode::default(), HopeRuntimeMode::Shadow);
        assert_eq!(
            HopeRuntimeMode::parse_lossy("bypass"),
            HopeRuntimeMode::Bypass
        );
        assert_eq!(
            HopeRuntimeMode::parse_lossy("  BYPASS "),
            HopeRuntimeMode::Bypass
        );
        assert_eq!(
            HopeRuntimeMode::parse_lossy("shadow"),
            HopeRuntimeMode::Shadow
        );
        assert_eq!(
            HopeRuntimeMode::parse_lossy("ACTIVE"),
            HopeRuntimeMode::Active
        );
        assert_eq!(
            HopeRuntimeMode::parse_lossy("unknown"),
            HopeRuntimeMode::Shadow
        );
        assert_eq!(HopeRuntimeMode::Bypass.as_str(), "bypass");
        assert_eq!(HopeRuntimeMode::Shadow.as_str(), "shadow");
        assert_eq!(HopeRuntimeMode::Active.as_str(), "active");
    }
}
