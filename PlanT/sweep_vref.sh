#!/usr/bin/env bash
# v_ref 입력 checkpoint 전체 스윕 (checkpoints/epoch=*_dagger_vref_*.ckpt).
# agent가 route_emb dim=3 자동감지 → v_ref 먹임. 수정 agent = 정확 box_over.
# 사용: bash sweep_vref.sh [REPEATS]   집계: SWEEP_OUT=results/sweep_vref python aggregate_sweep.py
set -u
cd /workspace/plant2/PlanT
OUT=results/sweep_vref
REPEATS=${1:-1}
mkdir -p "$OUT"
N=$(ls checkpoints/epoch=*_dagger_vref_*.ckpt 2>/dev/null | wc -l)
echo "v_ref 스윕: ${N} ckpt × ${REPEATS}회 → $OUT/"
for ck in checkpoints/epoch=*_dagger_vref_*.ckpt; do
  ep=$(basename "$ck" | grep -oP 'epoch=\K[0-9]+')
  for i in $(seq 1 "$REPEATS"); do
    out="$OUT/ep${ep}_run${i}.json"
    if [ -f "$out" ]; then echo "skip ep$ep run$i (이미 있음)"; continue; fi
    echo "▶ vref epoch $ep  run $i"
    python racetrack_agent_AMG.py --checkpoint "$ck" --fast --no_plot \
      --max_steps 1500 --log_out "$out" 2>&1 | grep -E "위반|이탈|완주|box|route input" | tail -5 \
      || echo "  ⚠️ ep$ep run$i 실패"
  done
done
echo ""
echo "스윕 완료 → 집계: SWEEP_OUT=results/sweep_vref python aggregate_sweep.py"
