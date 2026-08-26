#!/usr/bin/env bash
# dagger2(오버샘플) 체크포인트 스윕: 각 ckpt 폐루프 추론 → ay/box/friction 위반 로깅.
# 집계: SWEEP_OUT=results/sweep_<ADDON> python aggregate_sweep.py
#
# 사용:
#   bash sweep_dagger2.sh                          # route-only 오버샘플 (dagger2_mult2_0824), 각 1회
#   bash sweep_dagger2.sh dagger2_mult2_0824 3     # 각 3회 (폐루프 변동 반영)
#   bash sweep_dagger2.sh dagger2_frenet_mult2_0824 1   # frenet 오버샘플 버전
# 주의: CARLA 서버가 떠 있어야 함. --fast=빠른 스크리닝, --max_steps로 발산런 bound.
set -u
cd /workspace/plant2/PlanT
ADDON=${1:-dagger2_mult2_0824}
REPEATS=${2:-1}
CKDIR=${CKDIR:-checkpoints}        # env로 오버라이드: CKDIR=checkpoints_dagger2_routeonly bash sweep_dagger2.sh ...
OUT=results/sweep_${ADDON}
mkdir -p "$OUT"
shopt -s nullglob
cks=("$CKDIR"/epoch=*_${ADDON}_*.ckpt)
if [ ${#cks[@]} -eq 0 ]; then
  echo "❌ ${CKDIR}/epoch=*_${ADDON}_*.ckpt 없음. 체크포인트 이름 확인:"; ls "$CKDIR" | grep "$ADDON" | head; exit 1
fi
echo "스윕: ${#cks[@]} ckpt × ${REPEATS}회 → $OUT/"
for ck in "${cks[@]}"; do
  ep=$(basename "$ck" | grep -oP 'epoch=\K[0-9]+')
  for i in $(seq 1 "$REPEATS"); do
    out="$OUT/ep${ep}_run${i}.json"
    if [ -f "$out" ]; then echo "skip ep$ep run$i (이미 있음)"; continue; fi
    echo "▶ epoch $ep  run $i  ($(basename "$ck"))"
    python racetrack_agent_AMG.py --checkpoint "$ck" --fast --no_plot \
      --max_steps 1500 --log_out "$out" 2>&1 | grep -E "위반|이탈|완주|랩|미완주|VIOL|Error|error" | tail -6 \
      || echo "  ⚠️ ep$ep run$i 실패"
  done
done
echo ""
echo "스윕 완료 → 집계: SWEEP_OUT=$OUT python aggregate_sweep.py"
