"""학생(BERT) 주행 로그(inference_log.json)에서 ay 위반 s 구간 추출 → targeted DAgger 수집용.
사용: python extract_violation_regions.py <log.json> [gap_m] [pre_m] [post_m] [approach_m]
  gap_m      : 위반 프레임 s 병합 간격 (기본 40m)
  pre_m/post_m: 저장 구간 = 위반 s [start-pre, end+post] (기본 80, 30)
  approach_m : spawn = 위반 start - approach (기본 200m, 150~250 권장)
출력: results/violation_regions.json (수집 스크립트가 읽음)
"""
import json, sys, os
import numpy as np

log = sys.argv[1] if len(sys.argv) > 1 else '/workspace/plant2/PlanT/results/inference_log.json'
gap   = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
pre   = float(sys.argv[3]) if len(sys.argv) > 3 else 80.0
post  = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
appr  = float(sys.argv[5]) if len(sys.argv) > 5 else 200.0

d = json.load(open(log))
s    = np.array([p['s'] for p in d])
ay   = np.array([p['ay_kin'] for p in d])
ridx = np.array([p['route_idx'] for p in d])
aymax = d[0]['ay_max']
viol = np.abs(ay) > aymax   # 양/음 both (좌/우 코너 모두)

print(f'로그: {log}')
print(f'  {len(d)}프레임 | route_idx {ridx.min()}~{ridx.max()} | s {s.min():.0f}~{s.max():.0f}m')
print(f'  ay 위반: {int(viol.sum())}/{len(d)} ({100*viol.mean():.1f}%)  기준 {aymax}')
if not viol.any():
    print('위반 없음 → 종료'); sys.exit()

# 위반 s 를 gap 기준으로 구간 병합
sv = np.sort(s[viol])
regions = []
a = sv[0]; p = sv[0]
for x in sv[1:]:
    if x - p > gap:
        regions.append((a, p)); a = x
    p = x
regions.append((a, p))

print(f'\n위반 구간 {len(regions)}개 (병합 gap={gap}m):')
out = []
for i, (lo, hi) in enumerate(regions):
    n_in = int(((s[viol] >= lo) & (s[viol] <= hi)).sum())
    ri_lo = int(ridx[np.argmin(np.abs(s - lo))])
    ri_hi = int(ridx[np.argmin(np.abs(s - hi))])
    save_lo = lo - pre; save_hi = hi + post
    spawn_s = lo - appr
    spawn_idx = int(ridx[np.argmin(np.abs(s - spawn_s))])   # 스폰 raceline idx (frenet s→idx)
    out.append({
        'id': i, 'viol_s': [float(lo), float(hi)], 'n_viol': n_in,
        'route_idx': [ri_lo, ri_hi],
        'save_s': [float(save_lo), float(save_hi)],   # 저장 구간 (vehicle frenet s로 필터)
        'spawn_s': float(spawn_s), 'spawn_idx': spawn_idx,   # 스폰 (150~250m 전)
    })
    print(f'  #{i}: 위반 s=[{lo:.0f},{hi:.0f}]m ({n_in}프레임, route_idx~{ri_lo}-{ri_hi})')
    print(f'       → spawn s≈{spawn_s:.0f} | 저장구간 s=[{save_lo:.0f},{save_hi:.0f}]')

os.makedirs('results', exist_ok=True)
with open('results/violation_regions.json', 'w') as f:
    json.dump({'source_log': log, 'ay_max': aymax, 'params': {'gap': gap, 'pre': pre, 'post': post, 'appr': appr},
               'regions': out}, f, indent=2)
print(f'\n저장 → results/violation_regions.json ({len(out)}구간)')
