#!/bin/bash
cd /Users/rishabh/wssef-wildfire
# 2021-09-30 is the last day of the 2021 season window
until [ -f data/viirs_cache/2021-09-30.npz ]; do sleep 60; done
echo "=== 2021 season cached; running FEDS validation ==="
./.venv/bin/python src/validate_against_feds.py 2018 2019 2020 2021
