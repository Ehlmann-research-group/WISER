#!/usr/bin/env bash
# Decides which macOS builds release.yml should send to sign-macos.yml again.
#
# GitHub cancels a job it cannot find a runner for after about 15 minutes, annotating it
# "The job was not acquired by Runner of type hosted even after multiple attempts". macOS
# arm64 runners hit this often. A job that ran no step, for that or any other reason,
# signed nothing, so queueing it again is always safe; a job that failed after starting
# is a real failure and is not retried.
#
# Reads REPO, RUN_ID, RUN_ATTEMPT and PREFIXES (the caller job ids of the macOS signing
# attempts so far, oldest first, space-separated), and writes arch=<both|arm64|x64|> to
# $GITHUB_OUTPUT. An empty arch means stop: every build is signed, or one failed for a
# reason other than runner capacity.
set -euo pipefail

jobs="$(gh api --paginate "repos/${REPO}/actions/runs/${RUN_ID}/attempts/${RUN_ATTEMPT}/jobs?per_page=100" \
  --jq '.jobs[] | [.id, .name, (.conclusion // "none"), (.steps | length)] | @tsv')"

retry=()
for arch in arm64 x64; do
  latest=""
  signed=false
  for prefix in ${PREFIXES}; do
    line="$(awk -F'\t' -v name="${prefix} / sign (${arch})" '$2 == name' <<< "$jobs" | tail -n 1)"
    [ -n "$line" ] || continue
    latest="$line"
    [ "$(cut -f3 <<< "$line")" = "success" ] && signed=true
  done

  if $signed; then
    echo "${arch}: signed."
    continue
  fi
  if [ -z "$latest" ]; then
    echo "::warning::No macOS signing job for ${arch} found; not retrying."
    echo "arch=" >> "$GITHUB_OUTPUT"
    exit 0
  fi

  job_id="$(cut -f1 <<< "$latest")"
  if [ "$(cut -f4 <<< "$latest")" = "0" ] ||
      gh api "repos/${REPO}/check-runs/${job_id}/annotations" --jq '.[].message' |
      grep -q "was not acquired by Runner"; then
    echo "${arch}: never started (no runner was available); retrying."
    retry+=("$arch")
  else
    echo "${arch}: failed for a reason other than runner capacity ($(cut -f2,3 <<< "$latest")); not retrying."
    echo "arch=" >> "$GITHUB_OUTPUT"
    exit 0
  fi
done

case "${#retry[@]}" in
  0) echo "arch=" >> "$GITHUB_OUTPUT" ;;
  1) echo "arch=${retry[0]}" >> "$GITHUB_OUTPUT" ;;
  *) echo "arch=both" >> "$GITHUB_OUTPUT" ;;
esac
