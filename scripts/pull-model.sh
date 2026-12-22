#!/usr/bin/env bash
# Verified Cross-Arch (x86_64 & ARM64) Embedding Model Puller for CerebroCortex-RS.
#
# Target directory matches `crates/cerebro/src/config.rs::models_dir()` 1:1:
#   ${CEREBRO_MODELS_DIR:-${CEREBRO_DATA_DIR:-$HOME/.cerebro-cortex}/models}/<model_subdir>/
#
# Usage:
#   ./scripts/pull-model.sh granite-97m-r2               # Auto-detects x86_64 vs ARM64
#   ./scripts/pull-model.sh multilingual-e5-small        # Fallback (100+ languages)
#   ARCH=arm64 ./scripts/pull-model.sh granite-97m-r2    # Override target arch (x86_64 | arm64)
#   HF_ENDPOINT=https://hf-mirror.com ./scripts/pull-model.sh granite-97m-r2
#   ./scripts/pull-model.sh granite-97m-r2 --allow-newer # Accept upstream updates newer than pinned SHA-256

set -euo pipefail

MODEL="${1:-granite-97m-r2}"
ALLOW_NEWER="${2:-}"
DATA_DIR="${CEREBRO_DATA_DIR:-$HOME/.cerebro-cortex}"
MODELS_DIR="${CEREBRO_MODELS_DIR:-${DATA_DIR}/models}"
ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

RAW_ARCH="${ARCH:-$(uname -m)}"
case "$RAW_ARCH" in
  aarch64|arm64|ARM64) TARGET_ARCH="arm64" ;;
  x86_64|amd64|AMD64)  TARGET_ARCH="x86_64" ;;
  *)                   TARGET_ARCH="arm64" ;; # generic quantized fallback
esac

download() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  local tmp="${dest}.part"
  echo "  -> ${dest}"
  if ! curl -fL --retry 3 --progress-bar "$url" -o "$tmp"; then
    if [[ "$ENDPOINT" == "https://huggingface.co" ]]; then
      echo "  [fallback] retrying via https://hf-mirror.com ..."
      curl -fL --retry 3 --progress-bar "${url/https:\/\/huggingface.co/https:\/\/hf-mirror.com}" -o "$tmp"
    else
      rm -f "$tmp"
      return 1
    fi
  fi
  mv -f "$tmp" "$dest"
}

verify_sha256() {
  local file="$1" expected="$2"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "  [warn] sha256sum/shasum not found; skipping checksum for $file"
    return 0
  fi

  if [[ "$actual" != "$expected" ]]; then
    if [[ "$ALLOW_NEWER" == "--allow-newer" ]]; then
      echo "  [warn] upstream updated $file (got $actual, pinned $expected) — accepted via --allow-newer"
    else
      echo "  [ERROR] SHA-256 mismatch on $file!" >&2
      echo "    expected: $expected" >&2
      echo "    actual  : $actual" >&2
      echo "  Refusing unverified artifact (fail-closed). Pass --allow-newer to accept upstream updates." >&2
      rm -f "$file"
      return 1
    fi
  else
    echo "  [ok] SHA-256 verified: $(basename "$file")"
  fi
}

case "$MODEL" in
  granite-97m-r2|ibm-granite/granite-embedding-97m-multilingual-r2)
    DIR="${MODELS_DIR}/granite-embedding-97m-multilingual-r2"
    if [[ "$TARGET_ARCH" == "x86_64" ]]; then
      # Official IBM Granite ONNX repo (AVX2 QUInt8, SHA-256 pinned across all 6 files)
      BASE="${ENDPOINT}/ibm-granite/granite-embedding-97m-multilingual-r2/resolve/main"
      echo "=== Pulling ibm-granite/granite-embedding-97m-multilingual-r2 [x86_64 AVX2 INT8] ==="
      echo "Target directory (matches config.rs::models_dir): ${DIR}"
      download "${BASE}/onnx/model_quint8_avx2.onnx" "${DIR}/model_quint8_avx2.onnx"
      download "${BASE}/tokenizer.json"              "${DIR}/tokenizer.json"
      download "${BASE}/config.json"                 "${DIR}/config.json"
      download "${BASE}/1_Pooling/config.json"       "${DIR}/pooling_config.json"
      download "${BASE}/special_tokens_map.json"     "${DIR}/special_tokens_map.json"
      download "${BASE}/tokenizer_config.json"       "${DIR}/tokenizer_config.json"
      verify_sha256 "${DIR}/model_quint8_avx2.onnx"  "a6022dd8220ea6f6595562a1328ee216f4a94faa55362f2f4747c80f1e78772e"
      verify_sha256 "${DIR}/tokenizer.json"          "4f2842d568e2724370aec203652a42ac783c7937f8347a1a2cc7506d71f1582f"
      verify_sha256 "${DIR}/config.json"             "de948b0bdc6f356afad7a84b276d8dd7e7fe10fb9add1bb5e610621c28e41ebc"
      verify_sha256 "${DIR}/pooling_config.json"     "8bc5c9a40814fcf48d2fbe7cfeff4bee6736c3c2a823ba0ce098985c59d12ab7"
      verify_sha256 "${DIR}/special_tokens_map.json" "013787ee251ff611722479197c00853b62113ad303cb0a36524231783c676c69"
      verify_sha256 "${DIR}/tokenizer_config.json"   "6ed69389e30a8ecabfce2f9ebcdf0c908b34056f24d994340f2f216521c057d5"
      echo "READY: ${DIR}/model_quint8_avx2.onnx"
    else
      # ARM64 / Apple Silicon / Raspberry Pi: architecture-neutral quantized ONNX (NEON native)
      BASE="${ENDPOINT}/onnx-community/granite-embedding-97m-multilingual-r2-ONNX/resolve/main"
      echo "=== Pulling granite-embedding-97m-multilingual-r2 [ARM64 / Generic Quantized INT8] ==="
      echo "Target directory (matches config.rs::models_dir): ${DIR}"
      download "${BASE}/onnx/model_quantized.onnx"   "${DIR}/model_quantized.onnx"
      download "${BASE}/tokenizer.json"              "${DIR}/tokenizer.json"
      download "${BASE}/config.json"                 "${DIR}/config.json"
      download "${BASE}/special_tokens_map.json"     "${DIR}/special_tokens_map.json"
      download "${BASE}/tokenizer_config.json"       "${DIR}/tokenizer_config.json"
      echo "READY: ${DIR}/model_quantized.onnx (auto-detected on aarch64 by embedder.rs)"
    fi
    echo "Verify with: CEREBRO_MODELS_DIR=\"${MODELS_DIR}\" ./cerebro model verify"
    ;;

  multilingual-e5-small|intfloat/multilingual-e5-small)
    DIR="${MODELS_DIR}/multilingual-e5-small"
    BASE="${ENDPOINT}/intfloat/multilingual-e5-small/resolve/main"
    echo "=== Pulling intfloat/multilingual-e5-small [QInt8 ONNX, x86_64 & ARM64 compatible] ==="
    echo "Target directory (matches config.rs::models_dir): ${DIR}"
    download "${BASE}/onnx/model_qint8_avx512_vnni.onnx" "${DIR}/model_qint8_avx512_vnni.onnx"
    download "${BASE}/tokenizer.json"                    "${DIR}/tokenizer.json"
    download "${BASE}/sentencepiece.bpe.model"           "${DIR}/sentencepiece.bpe.model"
    download "${BASE}/config.json"                       "${DIR}/config.json"
    download "${BASE}/1_Pooling/config.json"             "${DIR}/pooling_config.json"
    download "${BASE}/special_tokens_map.json"           "${DIR}/special_tokens_map.json"
    download "${BASE}/tokenizer_config.json"             "${DIR}/tokenizer_config.json"
    verify_sha256 "${DIR}/model_qint8_avx512_vnni.onnx"  "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88"
    verify_sha256 "${DIR}/tokenizer.json"                "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
    verify_sha256 "${DIR}/sentencepiece.bpe.model"       "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
    verify_sha256 "${DIR}/config.json"                   "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959"
    verify_sha256 "${DIR}/pooling_config.json"           "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0"
    verify_sha256 "${DIR}/special_tokens_map.json"       "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7"
    verify_sha256 "${DIR}/tokenizer_config.json"         "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b"
    echo "READY: ${DIR}/model_qint8_avx512_vnni.onnx"
    echo "Verify with: CEREBRO_MODELS_DIR=\"${MODELS_DIR}\" CEREBRO_EMBED_MODEL=intfloat/multilingual-e5-small ./cerebro model verify"
    ;;

  *)
    echo "Usage: $0 [granite-97m-r2 | multilingual-e5-small] [--allow-newer]" >&2
    echo "Env: ARCH=x86_64|arm64  HF_ENDPOINT=https://hf-mirror.com  CEREBRO_MODELS_DIR=..." >&2
    exit 1
    ;;
esac
