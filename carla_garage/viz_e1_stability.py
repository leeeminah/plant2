"""e1(횡오차) 안정성 비교 — frenet 발산 vs 오버샘플 vs route-only. (기존 파일 무수정)
   트랙 위치(route_idx)별 |e1| 겹쳐그리기 → error-state 입력의 조건부 불안정 시각화."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = [
    ('results/dagger1_frenet_ep39_check.json', 'frenet, no oversample (DIVERGES)', 'tab:red', 1.6),
    ('results/sweep_dagger2_frenet_mult2_0824/ep039_run1.json', 'frenet + oversample (stable)', 'tab:orange', 1.2),
    ('results_dagger2_routeonly/ep14_rep1.json', 'route-only (no e1 input)', 'tab:blue', 1.2),
]
BASE = '/workspace/plant2/PlanT'

fig, ax = plt.subplots(figsize=(12, 4.2))
for rel, label, col, lw in RUNS:
    d = json.load(open(f'{BASE}/{rel}'))
    r = d if isinstance(d, list) else d.get('log', d)
    e1 = np.abs(np.array([x.get('e1_frenet', x.get('e1', np.nan)) for x in r], float))
    ri = np.array([x.get('route_idx', np.nan) for x in r], float)
    ax.plot(ri, e1, color=col, lw=lw, alpha=0.9, label=label)

ax.axhline(5.0, ls='--', color='0.4', lw=1.0, label='instability threshold (~5m)')
ax.set_xlabel('track position (route index)')
ax.set_ylabel('|lateral error e1|  [m]')
ax.set_title('Closed-loop lateral error — error-state input causes conditional instability')
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.25)
ax.set_ylim(0, 30)
fig.tight_layout()
out = f'{BASE}/results/e1_stability_comparison.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print(f'저장 → {out}')
