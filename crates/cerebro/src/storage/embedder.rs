#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use crate::{
    config::{
        EMBEDDING_DIM, EmbeddingProfile, FALLBACK_EMBED_MODEL, PoolingMode, PromptMode,
        default_embedding_profile, fallback_embedding_profile, resolve_embedding_profile,
    },
    error::{CerebroError, CerebroResult},
};

const MIN_NORM: f64 = 1e-6;

/// Truncate a raw embedding vector to `target_dim` (MRL) and L2-normalize.
/// Rejects `target_dim == 0`, `raw.len() < target_dim`, non-finite values, or norm `< 1e-6`.
pub fn mrl_truncate_and_l2_norm(raw: &[f32], target_dim: usize) -> CerebroResult<Vec<f32>> {
    if target_dim == 0 || raw.len() < target_dim {
        return Err(CerebroError::DimMismatch {
            expected: target_dim,
            actual: raw.len(),
        });
    }
    let slice = &raw[..target_dim];
    let mut norm_sq = 0.0_f64;
    for &x in slice {
        if !x.is_finite() {
            return Err(CerebroError::InvalidVector);
        }
        let xf = f64::from(x);
        norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm < MIN_NORM {
        return Err(CerebroError::InvalidVector);
    }
    Ok(slice
        .iter()
        .map(|&x| (f64::from(x) / norm) as f32)
        .collect())
}

/// Lock-free, hot-swappable text embedder handle backed by local ONNX or `fastembed`.
#[derive(Clone)]
pub struct EmbedderHandle {
    profile: EmbeddingProfile,
    #[cfg(feature = "embeddings")]
    inner: Arc<fastembed::TextEmbedding>,
}

impl EmbedderHandle {
    /// Load an embedder directly from an `EmbeddingProfile` (local ONNX first, E5/BGE built-in fallback).
    pub fn from_profile(profile: &EmbeddingProfile) -> CerebroResult<Self> {
        #[cfg(feature = "embeddings")]
        {
            if profile.id == "none" || profile.target_dim == 0 {
                return Err(CerebroError::Embedder(
                    "embedding disabled by profile 'none'".to_string(),
                ));
            }
            let engine = load_fastembed_engine(profile)?;
            Ok(Self {
                profile: profile.clone(),
                inner: Arc::new(engine),
            })
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = profile;
            Err(CerebroError::Embedder(
                "compiled without `embeddings` feature".to_string(),
            ))
        }
    }

    /// Resolve a model name/alias to an `EmbeddingProfile`, falling back to `multilingual-e5-small`.
    pub fn from_model_name(model_name: &str) -> CerebroResult<Self> {
        let trimmed = model_name.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
            return Err(CerebroError::Embedder("embedding disabled".into()));
        }
        let primary = resolve_embedding_profile(trimmed).unwrap_or_else(|| {
            tracing::warn!("unknown embed profile '{trimmed}', using default");
            default_embedding_profile()
        });
        match Self::from_profile(&primary) {
            Ok(handle) => Ok(handle),
            Err(primary_err) if primary.id != FALLBACK_EMBED_MODEL => {
                tracing::warn!(
                    "primary '{}' failed ({primary_err}); falling back to '{FALLBACK_EMBED_MODEL}'",
                    primary.id
                );
                let fallback = fallback_embedding_profile();
                Self::from_profile(&fallback).map_err(|fb_err| {
                    CerebroError::Embedder(format!("primary: {primary_err}; fallback: {fb_err}"))
                })
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile(&self) -> &EmbeddingProfile {
        &self.profile
    }

    pub async fn embed_query(&self, text: &str) -> CerebroResult<Vec<f32>> {
        let formatted = format_with_prompt(self.profile.prompt_mode, PromptRole::Query, text);
        self.embed_single_formatted(formatted).await
    }

    pub async fn embed_passage(&self, text: &str) -> CerebroResult<Vec<f32>> {
        let formatted = format_with_prompt(self.profile.prompt_mode, PromptRole::Passage, text);
        self.embed_single_formatted(formatted).await
    }

    pub async fn embed_passages(&self, texts: &[String]) -> CerebroResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let formatted: Vec<String> = texts
            .iter()
            .map(|t| format_with_prompt(self.profile.prompt_mode, PromptRole::Passage, t))
            .collect();
        self.embed_batch_formatted(formatted).await
    }

    /// Backward-compatible single-text wrapper (passage role).
    pub async fn embed_one(&self, text: String) -> CerebroResult<Vec<f32>> {
        self.embed_passage(&text).await
    }

    /// Backward-compatible batched wrapper (passage role).
    pub async fn embed_batch(&self, texts: Vec<String>) -> CerebroResult<Vec<Vec<f32>>> {
        self.embed_passages(&texts).await
    }

    async fn embed_single_formatted(&self, text: String) -> CerebroResult<Vec<f32>> {
        let mut batch = self.embed_batch_formatted(vec![text]).await?;
        batch
            .pop()
            .ok_or_else(|| CerebroError::Embedder("embedder returned empty batch".to_string()))
    }

    async fn embed_batch_formatted(&self, texts: Vec<String>) -> CerebroResult<Vec<Vec<f32>>> {
        #[cfg(feature = "embeddings")]
        {
            let inner = Arc::clone(&self.inner);
            let target_dim = if self.profile.target_dim == 0 {
                EMBEDDING_DIM
            } else {
                self.profile.target_dim
            };
            let raw_vecs = tokio::task::spawn_blocking(move || inner.embed(texts, None))
                .await
                .map_err(|e| CerebroError::Embedder(format!("embed task join error: {e}")))?
                .map_err(|e| CerebroError::Embedder(format!("embed inference failed: {e}")))?;

            let mut out = Vec::with_capacity(raw_vecs.len());
            for raw in raw_vecs {
                out.push(mrl_truncate_and_l2_norm(&raw, target_dim)?);
            }
            Ok(out)
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = texts;
            Err(CerebroError::Embedder(
                "compiled without `embeddings` feature".to_string(),
            ))
        }
    }
}

#[derive(Clone, Copy)]
enum PromptRole {
    Query,
    Passage,
}

fn format_with_prompt(mode: PromptMode, role: PromptRole, text: &str) -> String {
    match mode {
        PromptMode::None => text.to_string(),
        PromptMode::E5QueryPassage => match role {
            PromptRole::Query if text.starts_with("query: ") => text.to_string(),
            PromptRole::Query => format!("query: {text}"),
            PromptRole::Passage if text.starts_with("passage: ") => text.to_string(),
            PromptRole::Passage => format!("passage: {text}"),
        },
    }
}

#[cfg(feature = "embeddings")]
fn resolve_local_onnx_path(dir: &Path, preferred: Option<&str>) -> Option<std::path::PathBuf> {
    if let Some(name) = preferred {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    #[cfg(target_arch = "aarch64")]
    const FALLBACKS: &[&str] = &[
        "model_qint8_arm64.onnx",
        "model_quantized.onnx",
        "model_int8.onnx",
        "model_uint8.onnx",
        "model_quint8_avx2.onnx",
        "model_qint8_avx512_vnni.onnx",
        "model.onnx",
    ];
    #[cfg(not(target_arch = "aarch64"))]
    const FALLBACKS: &[&str] = &[
        "model_quint8_avx2.onnx",
        "model_qint8_avx512_vnni.onnx",
        "model_quantized.onnx",
        "model_int8.onnx",
        "model_uint8.onnx",
        "model.onnx",
    ];
    for name in FALLBACKS {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

#[cfg(feature = "embeddings")]
fn load_fastembed_engine(profile: &EmbeddingProfile) -> CerebroResult<fastembed::TextEmbedding> {
    use fastembed::{
        EmbeddingModel, InitOptions, InitOptionsUserDefined, Pooling, QuantizationMode,
        TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel,
    };

    if let Some(dir) = &profile.local_dir
        && let Some(onnx_path) = resolve_local_onnx_path(dir, profile.onnx_filename.as_deref())
    {
        let onnx_file = read_model_file(&onnx_path)?;
        let tokenizer_files = TokenizerFiles {
            tokenizer_file: read_model_file(&dir.join("tokenizer.json"))?,
            config_file: read_model_file(&dir.join("config.json"))?,
            special_tokens_map_file: read_model_file(&dir.join("special_tokens_map.json"))?,
            tokenizer_config_file: read_model_file(&dir.join("tokenizer_config.json"))?,
        };
        let pooling = match profile.pooling {
            PoolingMode::Cls => Pooling::Cls,
            PoolingMode::Mean => Pooling::Mean,
        };
        let user_model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files)
            .with_pooling(pooling)
            .with_quantization(QuantizationMode::None);
        let options = InitOptionsUserDefined::new().with_max_length(profile.max_tokens.max(1));
        return TextEmbedding::try_new_from_user_defined(user_model, options).map_err(|e| {
            CerebroError::Embedder(format!(
                "failed to load local ONNX '{}' from {}: {e}",
                profile.id,
                onnx_path.display()
            ))
        });
    }

    let model = match profile.id.as_str() {
        FALLBACK_EMBED_MODEL => EmbeddingModel::MultilingualE5Small,
        "BAAI/bge-small-en-v1.5" => EmbeddingModel::BGESmallENV15,
        _ => {
            return Err(CerebroError::Embedder(format!(
                "local ONNX files missing for '{}'",
                profile.id
            )));
        }
    };
    TextEmbedding::try_new(InitOptions::new(model))
        .map_err(|e| CerebroError::Embedder(format!("fastembed '{}' failed: {e}", profile.id)))
}

#[cfg(feature = "embeddings")]
fn read_model_file(path: &Path) -> CerebroResult<Vec<u8>> {
    std::fs::read(path).map_err(|e| {
        CerebroError::Embedder(format!("failed to read model file {}: {e}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn mrl_truncate_and_l2_norm_enforces_dim_and_unit_norm() -> CerebroResult<()> {
        let mut raw = vec![0.0_f32; 768];
        raw[0] = 3.0;
        raw[1] = 4.0;
        raw[500] = 100.0;

        let normed = mrl_truncate_and_l2_norm(&raw, EMBEDDING_DIM)?;
        assert_eq!(normed.len(), EMBEDDING_DIM);
        assert!((normed[0] - 0.6).abs() < 1e-6);
        assert!((normed[1] - 0.8).abs() < 1e-6);
        assert!((dot(&normed, &normed).sqrt() - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn mrl_rejects_short_zero_and_non_finite() {
        assert!(matches!(
            mrl_truncate_and_l2_norm(&[1.0; 10], EMBEDDING_DIM),
            Err(CerebroError::DimMismatch {
                expected: 384,
                actual: 10
            })
        ));
        assert!(matches!(
            mrl_truncate_and_l2_norm(&[0.0; 384], EMBEDDING_DIM),
            Err(CerebroError::InvalidVector)
        ));
        let mut bad = vec![1.0_f32; 384];
        bad[17] = f32::NAN;
        assert!(matches!(
            mrl_truncate_and_l2_norm(&bad, EMBEDDING_DIM),
            Err(CerebroError::InvalidVector)
        ));
    }

    #[test]
    fn e5_prompt_formatting_is_asymmetric_and_idempotent() {
        assert_eq!(
            format_with_prompt(PromptMode::E5QueryPassage, PromptRole::Query, "记忆检索"),
            "query: 记忆检索"
        );
        assert_eq!(
            format_with_prompt(
                PromptMode::E5QueryPassage,
                PromptRole::Passage,
                "海马体巩固"
            ),
            "passage: 海马体巩固"
        );
        assert_eq!(
            format_with_prompt(PromptMode::E5QueryPassage, PromptRole::Query, "query: ok"),
            "query: ok"
        );
        assert_eq!(
            format_with_prompt(PromptMode::None, PromptRole::Query, "raw text"),
            "raw text"
        );
    }

    #[cfg(feature = "embeddings")]
    #[tokio::test]
    #[ignore = "requires locally downloaded ONNX models in ../models"]
    async fn test_granite_and_e5_hot_swap() -> CerebroResult<()> {
        let profiles = [default_embedding_profile(), fallback_embedding_profile()];
        let zh = (
            "海马体睡眠记忆巩固与神经可塑性",
            "在深度睡眠期间，海马体会将短期情景记忆重放并巩固到新皮层长期存储中。",
            "今天下午需要去超市买两个红富士苹果和一盒纯牛奶。",
        );
        let en = (
            "memory consolidation during sleep in hippocampus",
            "Hippocampal replay transfers episodic memories to neocortex during slow-wave sleep.",
            "Compile the Rust workspace using cargo nextest with three worker threads.",
        );
        for profile in &profiles {
            let h = EmbedderHandle::from_profile(profile)?;
            assert_eq!(h.profile().id, profile.id);
            for (q, pos, neg) in [zh, en] {
                let (vq, vp, vn) = (
                    h.embed_query(q).await?,
                    h.embed_passage(pos).await?,
                    h.embed_passage(neg).await?,
                );
                for v in [&vq, &vp, &vn] {
                    assert_eq!(v.len(), EMBEDDING_DIM);
                    assert!((dot(v, v).sqrt() - 1.0).abs() < 1e-4);
                }
                assert!(dot(&vq, &vp) > dot(&vq, &vn));
            }
        }
        Ok(())
    }

    #[cfg(feature = "embeddings")]
    #[tokio::test]
    #[ignore = "requires locally downloaded ONNX models in ../models"]
    async fn test_live_cortex_granite_to_e5_hot_swap() -> anyhow::Result<()> {
        use crate::{
            config::{Config, EMBED_MODEL},
            cortex::CerebroCortex,
            types::{MemoryType, VisibilityScope},
        };

        let dir = tempfile::tempdir()?;
        let cortex = CerebroCortex::new(Config {
            db_path: dir.path().join("hotswap.db"),
            anthropic_key: None,
            embed_model: EMBED_MODEL.to_string(),
        })
        .await?;

        let scope = VisibilityScope::global();
        let zh_target = cortex
            .remember(
                "在深度睡眠期间，海马体会将短期情景记忆重放并巩固到新皮层长期存储中。",
                Some(MemoryType::Semantic),
                None,
                Some(0.7),
                scope.clone(),
            )
            .await?;
        let _zh_distractor = cortex
            .remember(
                "今天下午需要去超市买两个红富士苹果和一盒纯牛奶。",
                Some(MemoryType::Episodic),
                None,
                Some(0.7),
                scope.clone(),
            )
            .await?;
        let en_target = cortex
            .remember(
                "Lock-free Rust vector index uses ArcSwap snapshots and 8-way unrolled SIMD dot products for wait-free cosine search.",
                Some(MemoryType::Semantic),
                None,
                Some(0.7),
                scope.clone(),
            )
            .await?;
        let _en_distractor = cortex
            .remember(
                "Bake sourdough bread at 230 degrees Celsius in a preheated Dutch oven for forty minutes.",
                Some(MemoryType::Procedural),
                None,
                Some(0.7),
                scope.clone(),
            )
            .await?;

        let zh_query = "海马体睡眠记忆巩固与神经可塑性";
        let en_query = "wait-free Rust SIMD cosine similarity search with ArcSwap";

        // Before hot-swap (Granite 97M): verify Chinese & English recall rank the right memory #1.
        let zh_before = cortex.recall(zh_query, 3, scope.clone()).await?;
        assert_eq!(
            zh_before.first().map(|(n, _)| &n.id),
            Some(&zh_target.id),
            "Granite ZH recall must rank target #1"
        );
        let en_before = cortex.recall(en_query, 3, scope.clone()).await?;
        assert_eq!(
            en_before.first().map(|(n, _)| &n.id),
            Some(&en_target.id),
            "Granite EN recall must rank target #1"
        );

        // Live 4-step hot-swap to Multilingual-E5-Small (with E5 query:/passage: prefixes).
        let e5_profile = fallback_embedding_profile();
        let report = cortex.switch_embedding_profile(&e5_profile).await?;
        assert_eq!(report.old_profile_id.as_deref(), Some(EMBED_MODEL));
        assert_eq!(report.new_profile_id, FALLBACK_EMBED_MODEL);
        assert!(
            report.reembedded_count >= 4,
            "expected >= 4 reembedded memories, got {}",
            report.reembedded_count
        );
        assert!(
            report.backup_path.as_ref().is_some_and(|p| p.is_file()),
            "expected SQLite pre-switch backup file on disk: {:?}",
            report.backup_path
        );

        // After hot-swap (E5-small): verify Chinese & English recall STILL rank the right memory #1!
        let zh_after = cortex.recall(zh_query, 3, scope.clone()).await?;
        assert_eq!(
            zh_after.first().map(|(n, _)| &n.id),
            Some(&zh_target.id),
            "E5 ZH recall after hot-swap must still rank target #1"
        );
        let en_after = cortex.recall(en_query, 3, scope.clone()).await?;
        assert_eq!(
            en_after.first().map(|(n, _)| &n.id),
            Some(&en_target.id),
            "E5 EN recall after hot-swap must still rank target #1"
        );

        // Idempotent re-switch without `force` should skip cleanly.
        let noop = cortex.switch_embedding_profile(&e5_profile).await?;
        assert_eq!(noop.reembedded_count, 0);
        assert!(noop.backup_path.is_none());

        Ok(())
    }
}
