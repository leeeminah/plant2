#!/usr/bin/env bash
# no-route(ego+target only) 체크포인트 스윕: infer_noroute.py(route=0)로 폐루프.
# 대개 미완주(route 없어 실패) 예상. 집계: SWEEP_OUT=results/sweep_<ADDON> python aggregate_sweep.py
#
# 사용: CKDIR=checkpoints_dagger2_noroute bash sweep_noroute.sh dagger2_noroute_mult2_0825 1
set -u
cd /workspace/plant2/PlanT
ADDON=${1:-dagger2_noroute_mult2_0825}
REPEATS=${2:-1}
CKDIR=${CKDIR:-checkpoints_dagger2_noroute}
OUT=results/sweep_${ADDON}
mkdir -p "$OUT"
shopt -s nullglob
cks=("$CKDIR"/epoch=*_${ADDON}_*.ckpt)
if [ ${#cks[@]} -eq 0 ]; then echo "❌ 체크포인트 없음: $CKDIR/epoch=*_${ADDON}_*.ckpt"; exit 1; fi
echo "스윕(no-route, infer_noroute): ${#cks[@]} ckpt × ${REPEATS}회 → $OUT/"
for ck in "${cks[@]}"; do
  ep=$(basename "$ck" | grep -oP 'epoch=\K[0-9]+')
  for i in $(seq 1 "$REPEATS"); do
    out="$OUT/ep${ep}_run${i}.json"
    if [ -f "$out" ]; then echo "skip ep$ep run$i"; continue; fi
    echo "▶ epoch $ep run $i (no-route)"
    python infer_noroute.py --checkpoint "$ck" --fast --no_plot \
      --max_steps 1500 --log_out "$out" 2>&1 | grep -E "위반|이탈|완주|랩|미완주|Error|error" | tail -6 \
      || echo "  ⚠️ ep$ep run$i 실패"
  done
done
echo ""
echo "스윕 완료 → 집계: SWEEP_OUT=$OUT python aggregate_sweep.py"
