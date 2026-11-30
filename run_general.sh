#!/bin/sh
# Same leakage grid on winter temperature, summer wind speed and summer precipitation.
# Waits for fetch2.py's files, so it can start before the download ends.
cd "$(dirname "$0")"
PY=${PY:-python}
OUT_DIR=${1:-results2}
mkdir -p "$OUT_DIR" || exit 1
for v in t2m_01 ws_07 tp_07; do
  until [ -f data/aux_$v.npy ] && [ -f data/target_$v.npy ]; do sleep 30; done
  Q="--qlo 0.02 --qhi 0.98"
  # precipitation is zero most of the time: query the wet tail instead
  [ "$v" = tp_07 ] && Q="--qlo 0.80 --qhi 0.999"
  $PY -I -W ignore run_real.py "$OUT_DIR/general_$v.jsonl" --var $v \
      --target data/target_$v.npy --aux data/aux_$v.npy \
      --orders 120 --gaps 0,16,250,4000,15625 --seeds 2 --nq 20,100 $Q
done
