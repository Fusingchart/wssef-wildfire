#!/bin/bash
cd /Users/rishabh/wssef-wildfire
for Y in 2018 2019 2020 2021 2022 2023 2024; do
  echo "=== season $Y ==="
  ./.venv/bin/python src/viirs_cache.py ${Y}-06-01 ${Y}-09-30
done
echo "ALL SEASONS DONE"
