#!/usr/bin/env bash
# vector-unmask — gradient-guided (GCG-style) embedding inversion against BAAI/bge-m3.
#
# Reads the target sentence from input.txt, builds the container image if it
# doesn't exist yet, runs a single inversion pass inside a throwaway container
# (--rm, torn down automatically when the process exits), and prints the
# reconstruction. No long-running service, no daemon left behind.
#
# Usage: ./run.sh [extra invert.py args, e.g. --iters 500 --length 18]
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo "[vector-unmask] created .env from .env.example (edit it to customize)"
fi
[ -f .env ] && { set -a; source .env; set +a; }

IMAGE="${IMAGE:-localhost/vector-unmask:latest}"
MODEL="${BGE_MODEL:-BAAI/bge-m3}"
MAX_ITERS="${MAX_ITERS:-2000}"
LENGTH="${CANDIDATE_LENGTH:-}"
TARGET_COS_SIM="${TARGET_COS_SIM:-0.90}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
INPUT_FILE="${INPUT_FILE:-input.txt}"

if [ ! -f "$INPUT_FILE" ]; then
  echo "Error: $INPUT_FILE not found. Put your target sentence in it first." >&2
  exit 1
fi
TARGET_TEXT="$(tr -d '\n' < "$INPUT_FILE")"
if [ -z "$TARGET_TEXT" ]; then
  echo "Error: $INPUT_FILE is empty." >&2
  exit 1
fi

if command -v podman >/dev/null 2>&1; then
  ENGINE=podman
elif command -v docker >/dev/null 2>&1; then
  ENGINE=docker
else
  echo "Error: neither podman nor docker found in PATH." >&2
  exit 1
fi
echo "[vector-unmask] container engine: $ENGINE"

GPU_FLAGS=()
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  if [ "$ENGINE" = "podman" ]; then
    GPU_FLAGS=(--device nvidia.com/gpu=all)
  else
    GPU_FLAGS=(--gpus all)
  fi
  echo "[vector-unmask] GPU detected, running on GPU"
else
  echo "[vector-unmask] no GPU detected, starting on CPU (this will be much slower — consider a lower MAX_ITERS/CANDIDATE_LENGTH)"
fi

if ! "$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "[vector-unmask] image $IMAGE not found, building ..."
  "$ENGINE" build -t "$IMAGE" .
else
  echo "[vector-unmask] using existing image $IMAGE"
fi

LENGTH_ARGS=()
if [ -n "$LENGTH" ]; then
  LENGTH_ARGS=(--length "$LENGTH")
fi

mkdir -p data
echo "[vector-unmask] running inversion (model=$MODEL, max_iters=$MAX_ITERS, target_cos_sim=$TARGET_COS_SIM, length=${LENGTH:-auto})"
echo "[vector-unmask] target: ${TARGET_TEXT}"

"$ENGINE" run --rm "${GPU_FLAGS[@]}" \
  -v "${HF_CACHE}:/root/.cache/huggingface:Z" \
  -v "$(pwd)/scripts:/scripts:Z" \
  -v "$(pwd)/data:/data:Z" \
  "$IMAGE" python3 -u /scripts/invert.py \
    --model "$MODEL" \
    --target-text "$TARGET_TEXT" \
    "${LENGTH_ARGS[@]}" \
    --iters "$MAX_ITERS" \
    --target-cos-sim "$TARGET_COS_SIM" \
    --results-dir /data \
    "$@"

echo "[vector-unmask] progress log + reconstruction saved under ./data/result_*.json"

echo "[vector-unmask] done — container removed (--rm), no service left running."
