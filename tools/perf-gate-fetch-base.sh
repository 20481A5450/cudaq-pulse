#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Usage: perf-gate-fetch-base.sh DIR ARTIFACT [SECONDS]
#
# The perf gate's --fetch-base in CI: waits for the artifact ARTIFACT of this
# workflow run (the perf-gate-base job's base, measured while the gate
# measured the tree) and unpacks it into DIR. Gives up, with status 1, when
# the job that makes it has finished without it or after SECONDS (900);
# the gate then measures the base itself. Needs GH_TOKEN with actions: read.
set -u
dir="$1"
name="$2"
deadline=$(($(date +%s) + ${3:-900}))
api="repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"

fetch() {
    id="$(gh api "$api/artifacts?name=$name" --jq '.artifacts[0].id // empty')" || return 1
    [ -n "$id" ] || return 1
    zip="$(mktemp)"
    gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$id/zip" > "$zip" \
        && mkdir -p "$dir" && python3 -m zipfile -e "$zip" "$dir"
}

while :; do
    if fetch; then
        echo "fetched $name"
        exit 0
    fi
    status="$(gh api "$api/attempts/$GITHUB_RUN_ATTEMPT/jobs" --paginate \
        --jq '.jobs[] | select(.name | startswith("perf gate base")) | .status')"
    if [ "$status" = completed ]; then
        fetch && exit 0
        echo "the perf-gate-base job finished without $name"
        exit 1
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "no $name after waiting"
        exit 1
    fi
    sleep 15
done
