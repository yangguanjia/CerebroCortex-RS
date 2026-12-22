# CerebroCortex-RS Universal Deployment Guide (`v0.1.0`)

Pure Safe Rust (`#![forbid(unsafe_code)]`, Edition 2024), zero Python runtime, zero external SQLite/OpenSSL install, lock-free 384-dim unified embedding substrate (`PureVecIndex` + `JEPA` + `HOPE` + 9/9 universal `cargo anneal` formal proofs).

---

## 1. System Requirements

| Edition | Binaries | OS / Runtime Requirements | Hardware Budget |
|---|---|---|---|
| **Core Headless (Recommended)** | `cerebro`, `cerebro-mcp`, `cerebro-api` | Linux (`glibc >= 2.35`, e.g. Ubuntu 22.04+, Debian 12+, Rocky 9+) with `libstdc++`; macOS 13+; Windows 10/11 | ≥ 1 CPU core, ≥ 512 MB RAM (1 GB recommended with INT8 model), ≥ 300 MB disk |
| **Nano (No-ONNX / FTS5-only)** | `cerebro`, `cerebro-mcp`, `cerebro-api` | Same OS (no ONNX Runtime required) | ≥ 1 CPU core, ≥ 64 MB RAM, ≥ 50 MB disk |
| **Desktop Observatory (`ui-slint`, D8 isolated)** | `cerebro-ui` | Linux desktop (X11/Wayland + OpenGL/Vulkan), macOS, Windows | Connects over HTTP/SSE to `cerebro-api` |

> Zero Python, zero CUDA/GPU, zero external database daemon required.

---

## 2. Pull an Embedding Model (User-Chosen, Verified Path & SHA-256)

Release tarballs ship **binaries only** (~15 MB compressed). Model directory resolution matches `crates/cerebro/src/config.rs::models_dir()` 1:1:

1. `CEREBRO_MODELS_DIR` (if set)
2. `./models` or `../models` (if present in working directory)
3. `${CEREBRO_DATA_DIR:-$HOME/.cerebro-cortex}/models` (default)

Exact expected layout:
- Preferred default (`ibm-granite/granite-embedding-97m-multilingual-r2`): `<models_dir>/granite-embedding-97m-multilingual-r2/model_quint8_avx2.onnx` (+ tokenizer/config/pooling files, **all 6 files SHA-256 verified**)
- Fallback (`intfloat/multilingual-e5-small`): `<models_dir>/multilingual-e5-small/model_qint8_avx512_vnni.onnx` (+ tokenizer/sentencepiece/config/pooling files, **all 7 files SHA-256 verified**)

```bash
# Default preferred: IBM Granite 97M Multilingual R2 (INT8, ~118 MB, 32K ctx, Apache-2.0)
./scripts/pull-model.sh granite-97m-r2

# China mirror acceleration:
HF_ENDPOINT=https://hf-mirror.com ./scripts/pull-model.sh granite-97m-r2

# Alternative fallback: intfloat/multilingual-e5-small (INT8, ~135 MB, 100+ languages)
./scripts/pull-model.sh multilingual-e5-small

# Verify loaded model & 384-dim embedding health:
./cerebro model verify
```

> Fail-closed integrity: `pull-model.sh` verifies exact SHA-256 checksums for every downloaded file against the latest verified release snapshot (`2026-12-22`) and aborts on mismatch (pass `--allow-newer` only if intentionally adopting a newer upstream commit).

List all supported profiles or hot-swap live at runtime:

```bash
./cerebro model list
./cerebro model switch intfloat/multilingual-e5-small
```

---

## 3. Quick Start

```bash
export CEREBRO_DATA_DIR="$HOME/.cerebro-cortex"
export CEREBRO_MODELS_DIR="$HOME/.cerebro-cortex/models"
export CEREBRO_EMBED_MODEL="ibm-granite/granite-embedding-97m-multilingual-r2"

# HOPE runtime mode:
#   shadow (default): runs full HOPE/JEPA/CMS telemetry safely without altering recall ranking during cold start
#   active:           enables full parallel residual + 128d latent phantom-hop + CMS modulation (L5-gated)
#   bypass:           zero-residual 384d baseline fallback
export CEREBRO_HOPE_MODE="shadow"

# 1. CLI smoke test
./cerebro remember "User prefers concise technical updates in Chinese." --tag anchor:core
./cerebro recall "User preferences"

# 2. MCP stdio server (72 tools) for AI Agents
./cerebro-mcp

# 3. REST + SSE server (default 127.0.0.1:8765)
./cerebro-api

# 4. Optional Desktop 6-Lens Observatory (separate D8 binary)
./cerebro-ui
```

---

## 4. Building from Source

```bash
# Headless MIT core (generic portable target; do NOT add -Ctarget-cpu=native for redistribution)
cargo build --release --locked -p cerebro-cli -p cerebro-mcp -p cerebro-api

# Nano (no ONNX)
cargo build --release --locked --no-default-features -p cerebro-cli -p cerebro-mcp -p cerebro-api

# Desktop Observatory (D8 isolated)
cargo build --release --locked -p ui-slint
```
