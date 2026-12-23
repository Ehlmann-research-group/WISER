#!/usr/bin/env bash
# Decides whether release.yml should send the macOS builds to sign-macos.yml again.
#
# GitHub cancels a job it cannot find a runner for after about 15 minutes, annotating it
# "The job was not acquired by Runner of type hosted even after multiple attempts". macOS
# arm64 runners hit this often. A signing job that ran no step, for that or any other
# reason, signed nothing, so queueing it again is always safe; a job that failed after
# starting is a real failure and is not retried.
#
# Reads REPO, RUN_ID, RUN_ATTEMPT and PREFIX (the caller job id of the latest macOS
# signing attempt, e.g. macos-retry-1), and writes retry=true or retry=false to
# $GITHUB_OUTPUT.
set -euo pipefail

line="$(gh api --paginate "repos/${REPO}/actions/runs/${RUN_ID}/attempts/${RUN_ATTEMPT}/jobs?per_page=100" \
  --jq '.jobs[] | [.id, .name, (.conclusion // "none"), (.steps | length)] | @tsv' |
  awk -F'\t' -v name="${PREFIX} / sign" '$2 == name' | tail -n 1)"

if [ -z "$line" ]; then
  echo "::warning::No job named '${PREFIX} / sign' in this run; not retrying."
  echo "retry=false" >> "$GITHUB_OUTPUT"
  exit 0
fi

IFS=$'\t' read -r job_id name conclusion steps <<< "$line"
if [ "$conclusion" = "success" ]; then
  echo "${name}: signed."
  echo "retry=false" >> "$GITHUB_OUTPUT"
elif [ "$steps" = "0" ] ||
    gh api "repos/${REPO}/check-runs/${job_id}/annotations" --jq '.[].message' |
    grep -q "was not acquired by Runner"; then
  echo "${name}: never started (no runner was available); retrying."
  echo "retry=true" >> "$GITHUB_OUTPUT"
else
  echo "${name}: ${conclusion} after starting, a real failure; not retrying."
  echo "retry=false" >> "$GITHUB_OUTPUT"
fi
