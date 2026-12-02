#!/usr/bin/env bash
# Compile one batch set of Modal runs into a downloadable result folder and zip in ~/Downloads.
#
#   bash tools/paper_data.sh NAME --logs DIR        # batch labels read from run_sim_batch logs
#   bash tools/paper_data.sh NAME LABEL [LABEL...]  # batch labels given directly (e.g. 5d65)
#   add --partial to export before every run in the batches is scored
#   add --note TEXT to put a run-selection note in the README
#
# Writes ~/Downloads/cine_results_NAME/ and .zip (see tools/export_results.py for contents).
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  sed -n 4,7p "$0"
  exit 2
}
[[ $# -ge 2 ]] || usage
name=$1
shift
partial=no
note=''
labels=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --partial) partial=yes ;;
    --note)
      shift
      note=${1:-}
      ;;
    --logs)
      shift
      [[ -d ${1:-} ]] || {
        echo "no log directory: ${1:-}"
        exit 2
      }
      mapfile -t -O "${#labels[@]}" labels < <(
        grep -ho '_[0-9a-f]\{4\}-00\b' "$1"/*.log | cut -c2-5 | sort -u
      )
      ;;
    *) labels+=("$1") ;;
  esac
  shift
done
[[ ${#labels[@]} -gt 0 ]] || {
  echo "no batch labels found"
  exit 2
}

shopt -s nullglob
run_globs=()
total=0
scored=0
for label in "${labels[@]}"; do
  run_globs+=("eval/runs/modal/*_${label}-*")
  directories=(eval/runs/modal/*_"${label}"-*/)
  score_files=(eval/runs/modal/*_"${label}"-*/eval/score.json)
  echo "batch $label: ${#score_files[@]} of ${#directories[@]} runs scored"
  total=$((total + ${#directories[@]}))
  scored=$((scored + ${#score_files[@]}))
done
shopt -u nullglob
echo "${#labels[@]} batches, $scored of $total runs scored"
if [[ $partial == no && ($scored -eq 0 || $scored -ne $total) ]]; then
  echo "not every run is scored yet; pass --partial for an interim export"
  exit 1
fi

python tools/export_results.py "$name" --overwrite --runs "${run_globs[@]}" \
  --note "${note:+$note }Batches ${labels[*]}: $scored runs scored at export time."
