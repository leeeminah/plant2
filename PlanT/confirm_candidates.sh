#!/usr/bin/env bash
# 후보 ckpt 5회 확정 (run1은 sweep서 이미 있음 → run2~5 추가). 수정 agent = 정확 box_over 로깅.
# 사용: bash confirm_candidates.sh ["021 033 034"]
set -u
cd /workspace/plant2/PlanT
CANDS="${1:-021 033 034}"
OUT=results/sweep_routeonly
echo "5회 확정: [$CANDS] × run2~5"
for ep in $CANDS; do
  ck=$(ls "checkpoints_dagger_routeonly0820/epoch=${ep}_dagger_routeonly_0820_"*.ckpt 2>/dev/null | head -1)
  [ -z "$ck" ] && { echo "⚠️ ep$ep ckpt 없음"; continue; }
  for i in 2 3 4 5; do
    out="$OUT/ep${ep}_run${i}.json"
    [ -f "$out" ] && { echo "skip ep$ep run$i (이미 있음)"; continue; }
    echo "▶ epoch $ep  run $i"
    python racetrack_agent_AMG.py --checkpoint "$ck" --fast --no_plot \
      --max_steps 1500 --log_out "$out" 2>&1 | grep -E "위반|이탈|완주|box" | tail -4 \
      || echo "  ⚠️ ep$ep run$i 실패"
  done
done
echo ""
echo "확정 완료 → python aggregate_sweep.py (후보 5회 mean±std)"
