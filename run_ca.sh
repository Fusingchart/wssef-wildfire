#!/bin/bash
cd /Users/rishabh/wssef-wildfire
while pgrep -f "viirs_cache.py" > /dev/null; do sleep 30; done
echo "=== CA cache complete: $(ls data/viirs_cache_CA/*.npz | wc -l | tr -d ' ') days ==="
./.venv/bin/python src/run_season.py 2024-10-01 2024-10-31 CA
