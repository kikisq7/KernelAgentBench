#!/usr/bin/env bash
# Fetch NVlabs Kernel Design Agents (KDA) at pinned commits for the `scaffold: kda`
# model arm. KDA is a prompt (prompts/basic-flow.md) plus two Claude Code skills
# (KernelWiki, ncu-report-skill); it is not a model. Nothing here is committed:
# the checkout lives under .kernel-agent-bench/tools/kda (gitignored).
# Override the location with KAB_KDA_DIR when running trials.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${KAB_KDA_DIR:-$ROOT/.kernel-agent-bench/tools/kda}"

KDA_URL=https://github.com/NVlabs/kda.git
KDA_REV=acdd79343c5e9d0c7cb96289f26fd3f1051ce785

checkout() {  # url rev dir
  local url=$1 rev=$2 dir=$3
  if [ ! -d "$dir/.git" ]; then
    rm -rf "$dir"
    git clone --quiet "$url" "$dir"
  fi
  git -C "$dir" fetch --quiet origin
  git -C "$dir" -c advice.detachedHead=false checkout --quiet "$rev"
}

checkout "$KDA_URL" "$KDA_REV" "$DEST"
# Submodules at the commits KDA itself pins (KernelWiki, ncu-report-skill).
git -C "$DEST" submodule update --init --quiet
git -C "$DEST" rev-parse HEAD
git -C "$DEST" submodule status
