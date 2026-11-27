#!/usr/bin/env bash
# Run every model in goat/sweep_models.txt through the Modal pipeline, 6 at a time.
# Skips models whose output npz already exists. Logs: out/sweep_logs/<model>.log
cd "$(dirname "$0")/.."
mkdir -p out/sweep_logs out/pipeline
grep -vE '^\s*(#|$)' goat/sweep_models.txt | while read -r m g; do
  n=$(echo "$m" | tr / _)
  [ -f "out/pipeline/$n.npz" ] && continue
  echo "$m $g"
done | xargs -P 6 -L 1 sh -c 'n=$(echo "$0" | tr / _); PYTHONIOENCODING=utf-8 .venv/Scripts/modal run goat/modal_pipeline.py --model "$0" --gpu "$1" > "out/sweep_logs/$n.log" 2>&1; if [ -f "out/pipeline/$n.npz" ]; then echo "DONE $0"; else echo "FAILED $0"; fi'
echo SWEEP_FINISHED
