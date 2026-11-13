#!/usr/bin/env bash
# run_sharded.sh K "COMMAND"  - run one grid command as K parallel shards (--shard k/K).
# A shard that stops because the backbone is unavailable (exit 3: rate limit, outage) is retried
# up to 6 times, 2 minutes apart; resume skips finished questions. Console output: results/console/.
K="$1"; CMD="$2"
LOGDIR="${LOGDIR:-results/console}"; mkdir -p "$LOGDIR"
TAG=$(echo "$CMD" | sed -E 's/.*--backbone ([^ ]+).*--data data\/([^ ]+) --mode ([^ ]+)( --catfish ([^ ]+))?.*/\1__\2__\3__\5/')
for k in $(seq 1 "$K"); do
  (
    for attempt in 1 2 3 4 5 6; do
      sh -c "$CMD --shard $k/$K" >> "$LOGDIR/${TAG}__shard${k}of${K}.txt" 2>&1; rc=$?
      [ "$rc" -eq 3 ] || break
      sleep 120
    done
    echo "[run_sharded] exit $rc after attempt $attempt" >> "$LOGDIR/${TAG}__shard${k}of${K}.txt"
  ) &
done
wait
