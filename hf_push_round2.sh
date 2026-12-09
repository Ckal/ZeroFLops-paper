#!/usr/bin/env bash
# Push the round-10..17 checkpoints and their shared tables to Hugging Face.
#
# Every file here is an ADD. Nothing is deleted on either side.
#   * HF_HUB_DISABLE_XET=1  - the xet upload path fails on this Windows host
#     with "I/O error: Das System kann den angegebenen Pfad nicht finden";
#     the plain LFS path works.
#
# Usage: bash hf_push_round2.sh <file-in-repo> <local-path> [<file-in-repo> <local-path> ...]
set -u

REPO="Chris4K/zeroflops-enwik8-lm"
TOKEN="$(tr -d '\r\n' < ~/.cache/huggingface/token)"
export HF_HUB_DISABLE_XET=1

while [ "$#" -ge 2 ]; do
  NAME="$1"; SRC="$2"; shift 2
  if [ ! -f "$SRC" ]; then
    echo "SKIP (missing): $NAME <- $SRC"
    continue
  fi
  echo "=== uploading $NAME ($(du -m "$SRC" | cut -f1) MB) ==="
  hf upload "$REPO" "$SRC" "$NAME" --token "$TOKEN" 2>&1 | tail -1
done
echo "=== hf push round 2 done ==="
