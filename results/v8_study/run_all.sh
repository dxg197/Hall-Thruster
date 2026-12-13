#!/bin/bash
# Final v8 evidence: all three reconstructions, unchanged inputs/tolerances.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=${PY:-python}
$PY scripts/study_boundaries_v7.py --suite manufactured --preset standard --output results/v8_study/standard --timeout-s 300 --budget-s 3600 > results/v8_study/manufactured.log 2>&1
$PY scripts/study_boundaries_v7.py --suite device --preset standard --output results/v8_study/standard --timeout-s 300 --budget-s 3600 > results/v8_study/device.log 2>&1
$PY scripts/study_compatible_v8.py --output results/v8_study/compatible_sensitivity > results/v8_study/sensitivity.log 2>&1
echo done
