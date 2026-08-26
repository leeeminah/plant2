"""통합 timing log을 'lap' 필드 기준으로 랩별 JSON으로 분리. (기존 파일 무수정)
   사용: python split_laps.py results/mpc_timing_log_ellipse_10lap.json
   → results/mpc_timing_log_ellipse_10lap_lap0.json, _lap1.json, ...  생성"""
import json, sys, os
from collections import defaultdict

log = sys.argv[1] if len(sys.argv) > 1 else 'results/mpc_timing_log_ellipse_10lap.json'
d = json.load(open(log))
base = os.path.splitext(log)[0]

bylap = defaultdict(list)
for r in d:
    bylap[int(r.get('lap', 0))].append(r)

print(f'총 {len(d)}프레임, {len(bylap)}개 랩')
for lap, rows in sorted(bylap.items()):
    out = f'{base}_lap{lap}.json'
    json.dump(rows, open(out, 'w'))
    print(f'  lap {lap}: {len(rows):5d} frames → {out}')
