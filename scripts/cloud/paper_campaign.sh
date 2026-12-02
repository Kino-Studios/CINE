#!/usr/bin/env bash
# Flies the paper campaign on Modal and builds the paired claim tables from it.
#
# Usage: scripts/cloud/paper_campaign.sh NAME [SEEDS] [FIRST_SEED] [CRUISE_SPEEDS]
#
# Every scenario is flown by CINE and by the EGO-Planner baseline once per seed and cruise speed
# (CRUISE_SPEEDS, space-separated m/s, default "0.83 1.5"). Seeds run in blocks of three at one
# speed, one Modal batch per block, because a block of 18 runs has a ceiling cost of $17.73 and
# each batch must stay under the $20 per-batch cap; 21 seeds at two speeds is fourteen blocks,
# typically about $95. Blocks run one after another, so stopping the script stops the
# spend. Each block's batch label is appended to eval/runs/campaigns/NAME/labels.txt, and the
# tables are rebuilt into that folder after every block, so a stopped campaign still has
# tables for what finished. PYTHON overrides the cloud runner's interpreter.
set -euo pipefail

name="${1:?usage: paper_campaign.sh NAME [SEEDS] [FIRST_SEED]}"
seeds="${2:-21}"
first_seed="${3:-0}"
read -r -a cruise_speeds <<<"${4:-0.83 1.5}"
block=3
scenarios=(living_room office hall)

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x scripts/cloud/.venv/Scripts/python.exe ]]; then
    PYTHON=scripts/cloud/.venv/Scripts/python.exe
  else
    PYTHON=scripts/cloud/.venv/bin/python
  fi
fi

campaign_directory="eval/runs/campaigns/$name"
mkdir -p "$campaign_directory"
labels_file="$campaign_directory/labels.txt"
touch "$labels_file"

for speed in "${cruise_speeds[@]}"; do
  for ((start = first_seed; start < first_seed + seeds; start += block)); do
    repeats=$((first_seed + seeds - start < block ? first_seed + seeds - start : block))
    log="$campaign_directory/block_cruise${speed}_seed${start}.log"
    echo "block: cruise $speed m/s, seeds $start..$((start + repeats - 1)), log $log"
    "$PYTHON" scripts/cloud/run_sim_batch.py \
      --max-spend-usd 20 \
      --scenarios "${scenarios[@]}" \
      --methods cine baseline \
      --cruise-speeds "$speed" \
      --repeats "$repeats" \
      --first-seed "$start" \
      --confirm-spend >"$log" 2>&1
    # Run ids end in _LABEL-NN; the first run of the batch carries -00.
    label="$(grep -o '_[0-9a-f]\{4\}-00\b' "$log" | head -n 1 | cut -c2-5)"
    if [[ -z "$label" ]]; then
      echo "no batch label in $log; stopping" >&2
      exit 1
    fi
    echo "$label" >>"$labels_file"

    patterns=()
    while read -r known_label; do
      patterns+=("eval/runs/modal/*_${known_label}-*")
    done <"$labels_file"
    PYTHONPATH=cine_eval python -m cine_eval.claims "${patterns[@]}" --out-dir "$campaign_directory"
  done
done
