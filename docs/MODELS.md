# Embedding Model Catalog & 384-Dim Live Hot-Swap (`v0.1.0`)

`CerebroCortex-RS` standardizes its entire cognitive substrate — lock-free SoA `PureVecIndex` (384d + 128d), Micro-JEPA (`associative_v1`, `cerebellum_v1`), TC-LeWM (`384 → 128`), HOPE `FastMatrix`, and Layer-5 pyramidal gating — on a **unified 384-dimensional L2-normalized cosine space** (`cerebro_math::vec_ops::UNIFIED_EMBEDDING_DIM = 384`).

Any native 384-dim model or higher-dimensional **Matryoshka Representation Learning (MRL)** model (`768d`, `1024d`, `2048d` → truncated & L2-normalized to `384d`) can be hot-swapped at runtime with zero SQLite schema changes.

---

## 1. Built-In 17-Profile Registry (`Tier 0 – Tier 4`)

Inspect the live registry anytime via `cerebro model list`.

| Tier | Profile ID | Native → Target Dim | Max Tokens | Pooling | Prompt Mode | Local Directory (`<models_dir>/...`) | Notes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **0** | `none` | `0 → 0` | — | — | `None` | — | **Nano tier**: FTS5 BM25 + 2-hop graph spreading (~23 MB RSS, zero ONNX) |
| **1** | `ibm-granite/granite-embedding-97m-multilingual-r2` *(default)* | `384 → 384` | `32,768` | `CLS` | `None` | `granite-embedding-97m-multilingual-r2/` | **Recommended primary**: 32K long context, multilingual, INT8 (~94–118 MB) |
| **1** | `intfloat/multilingual-e5-small` *(fallback)* | `384 → 384` | `512` | `Mean` | `E5QueryPassage` | `multilingual-e5-small/` | **Zero-config fallback**: automatic `query:` / `passage:` prefixing (~113–135 MB) |
| **1** | `jhu-clsp/mmbert-small` | `384 → 384` | `8,192` | `Mean` | `None` | `mmbert-small/` | Ultra-lightweight 8K multilingual encoder |
| **1** | `BAAI/bge-small-en-v1.5` | `384 → 384` | `512` | `CLS` | `None` | *(fastembed cache)* | Legacy English baseline for backward compatibility |
| **2** | `jinaai/jina-embeddings-v5-text-nano` | `768 → 384` | `32,768` | `Mean` | `None` | `jina-embeddings-v5-text-nano/` | 230M-class MRL multilingual long-context |
| **2** | `microsoft/harrier-oss-v1-270m` | `768 → 384` | `32,768` | `Mean` | `None` | `harrier-oss-v1-270m/` | 270M MRL multilingual encoder |
| **2** | `google/embeddinggemma-300m` | `768 → 384` | `2,048` | `Mean` | `None` | `embeddinggemma-300m/` | 300M on-device MRL multilingual |
| **2** | `ibm-granite/granite-embedding-311m-multilingual-r2` | `768 → 384` | `32,768` | `CLS` | `None` | `granite-embedding-311m-multilingual-r2/` | Higher-capacity Granite R2 with 32K context |
| **2** | `Snowflake/snowflake-arctic-embed-m-v2.0` | `768 → 384` | `8,192` | `CLS` | `None` | `snowflake-arctic-embed-m-v2.0/` | Strong retrieval precision, 8K context |
| **2** | `nomic-ai/nomic-embed-text-v2-moe` | `768 → 384` | `512` | `Mean` | `None` | `nomic-embed-text-v2-moe/` | MoE multilingual retrieval encoder |
| **3** | `Qwen/Qwen3-Embedding-0.6B` | `1024 → 384` | `32,768` | `Mean` | `None` | `Qwen3-Embedding-0.6B/` | Workstation flagship, strong CJK + code + 32K context |
| **3** | `microsoft/harrier-oss-v1-0.6b` | `1024 → 384` | `32,768` | `Mean` | `None` | `harrier-oss-v1-0.6b/` | 0.6B MRL multilingual flagship |
| **3** | `perplexity-ai/pplx-embed-v1-0.6b` | `1024 → 384` | `8,192` | `Mean` | `None` | `pplx-embed-v1-0.6b/` | 0.6B web & technical retrieval |
| **3** | `BAAI/bge-m3` | `1024 → 384` | `8,192` | `CLS` | `None` | `bge-m3/` | Classic 100+ language dense retrieval |
| **4** | `google/EmbeddingGemma-2` | `768 → 384` | `8,192` | `Mean` | `None` | `EmbeddingGemma-2/` | Multimodal MRL sensory membrane |
| **4** | `jinaai/jina-embeddings-v4` | `2048 → 384` | `32,768` | `Mean` | `None` | `jina-embeddings-v4/` | Multimodal text + visual document MRL |

---

## 2. Pulling Verified Models (`x86_64` & `ARM64`)

Pre-verified ONNX downloads are handled by [`scripts/pull-model.sh`](../scripts/pull-model.sh). The script detects CPU architecture automatically (`x86_64` vs `arm64`/`aarch64`), writes to `~/.cerebro-cortex/models/` (or `$CEREBRO_MODELS_DIR`), verifies SHA-256 digests, and falls back to `hf-mirror.com` if Hugging Face is unreachable:

```bash
# Recommended default: Granite 97M Multilingual R2 (32K context)
./scripts/pull-model.sh granite

# Lightweight fallback: Multilingual E5 Small (512 context)
./scripts/pull-model.sh e5

# Pull both
./scripts/pull-model.sh both
```

### Model Directory Resolution Order
`CerebroCortex-RS` searches for local ONNX directories in this order (`crates/cerebro/src/config.rs::models_dir`):
1. `CEREBRO_MODELS_DIR` environment variable (if set)
2. Local relative paths: `../models`, `./models`, `../../../models`
3. Default user directory: `$CEREBRO_DATA_DIR/models` (defaults to `~/.cerebro-cortex/models`)

Inside a model folder, `resolve_local_onnx_path` selects the optimal quantized ONNX file for your CPU automatically:
- **`x86_64`**: `model_quint8_avx2.onnx` → `model_qint8_avx512_vnni.onnx` → `model_quantized.onnx` → `model_int8.onnx` → `model_uint8.onnx` → `model.onnx`
- **`aarch64` / ARM64**: `model_qint8_arm64.onnx` → `model_quantized.onnx` → `model_int8.onnx` → `model_uint8.onnx` → `model.onnx`

Each local model directory must contain the `.onnx` weights plus four tokenizer files: `tokenizer.json`, `config.json`, `special_tokens_map.json`, and `tokenizer_config.json`.

---

## 3. Adding Any Tier 2–4 ONNX Model

To use any other profile from the table above (e.g., `Qwen/Qwen3-Embedding-0.6B`), place its ONNX export and tokenizer files in `<models_dir>/<local_dir>/` (for example `~/.cerebro-cortex/models/Qwen3-Embedding-0.6B/model_quantized.onnx`), then switch live:

```bash
# Inspect available profiles
cerebro model list

# Switch at runtime (triggers 4-step anti-corruption protocol)
cerebro model switch Qwen/Qwen3-Embedding-0.6B

# Or via REST API
curl -X POST http://127.0.0.1:8765/model/switch \
  -H "Content-Type: application/json" \
  -d '{"model_id": "intfloat/multilingual-e5-small"}'
```

---

## 4. Four-Step Anti-Corruption Live Hot-Swap Protocol

Mixing vectors from two different embedding coordinate spaces silently destroys cosine retrieval and JEPA predictors. `switch_embedding_profile` enforces a strict 4-step atomic protocol:

1. **Fingerprint Check**: Compares the target `EmbeddingProfile` against the active profile (`id`, `target_dim`, `pooling`, `prompt_mode`). No-op if identical.
2. **WAL Checkpoint + Snapshot**: Executes SQLite `WAL` checkpoint and `VACUUM INTO` a timestamped backup capsule before mutating any vectors.
3. **Coordinate-Space Quarantine**: Clears incompatible `PureVecIndex` (384d + 128d), resets HOPE `FastMatrix` / `CmsHandle` / `cms_buffer`, and invalidates stale `jepa_models` trained in the old coordinate space.
4. **Atomic Swap + Batched Re-Embedding**: Atomically swaps the lock-free `ArcSwapOption<EmbedderHandle>` and re-embeds all active memories in 64-item batches into the new 384-dim space.
