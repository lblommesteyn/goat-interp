#!/usr/bin/env bash
cd "$(dirname "$0")/.."
grep -vE '^\s*(#|$)' goat/deep_models.txt | while read -r m g; do n=$(echo "$m" | tr / _); [ -f "out/deep/$n.json" ] || echo "$m $g"; done |
xargs -P 3 -L 1 sh -c 'n=$(echo "$0" | tr / _); PYTHONIOENCODING=utf-8 .venv/Scripts/modal run goat/modal_deep.py --model "$0" --gpu "$1" > "out/deep_logs/$n.log" 2>&1; if [ -f "out/deep/$n.json" ]; then echo "DEEP_DONE $0"; else echo "DEEP_FAILED $0"; fi'
echo DEEP_FINISHED
