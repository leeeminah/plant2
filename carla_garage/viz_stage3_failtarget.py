"""Stage 3 — 실패-타겟: 위반구간(색칠) + 전방 at-speed 스폰. (별표 없음)"""
import os; os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pickle, json
import matplotlib.pyplot as plt

bd = pickle.load(open('routes/track01_boundary_only.pkl', 'rb'))
L, R = np.array(bd['left']), np.array(bd['right'])
rl = pickle.load(open('routes/track01_centerline_mincurv_0814.pkl', 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])
ryaw = np.array([w['yaw'] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])  # 누적거리(pkl 's'=0이라 직접계산)
N = len(rl)
def s2idx(s): return int(np.argmin(np.abs(rs - s)))

regions = json.load(open('results/violation_regions.json'))['regions']
colors = plt.cm.tab10(np.linspace(0, 1, 10))

fig, ax = plt.subplots(figsize=(13, 13))
ax.plot(L[:, 0], L[:, 1], 'k-', lw=0.7)
ax.plot(R[:, 0], R[:, 1], 'k-', lw=0.7, label='track wall')
ax.plot(rxy[:, 0], rxy[:, 1], color='0.72', lw=0.7, alpha=0.7, label='raceline')

for reg in regions:
    rid = reg['id']; col = colors[rid % 10]
    slo, shi = s2idx(reg['save_s'][0]), s2idx(reg['save_s'][1])
    vlo, vhi = s2idx(reg['viol_s'][0]), s2idx(reg['viol_s'][1])
    si = int(reg['spawn_idx']) % N
    # save 구간(수집 저장 범위) = 색칠
    ax.plot(rxy[slo:shi + 1, 0], rxy[slo:shi + 1, 1], color=col, lw=7, alpha=0.45,
            solid_capstyle='round', zorder=2,
            label=f"region {rid}: save span" if rid == 0 else None)
    # 위반 코너 = 빨강 (색칠 위에)
    ax.plot(rxy[vlo:vhi + 1, 0], rxy[vlo:vhi + 1, 1], color='red', lw=4, alpha=0.95,
            zorder=3, label='violation corner' if rid == 0 else None)
    # 스폰 지점(전방) = 점 + 진행방향 화살표 (별표 없음)
    ax.scatter([rxy[si, 0]], [rxy[si, 1]], c=[col], s=70, edgecolor='k', linewidth=0.8,
               zorder=5, label='spawn (before region)' if rid == 0 else None)
    ax.annotate('', xy=(rxy[(si + 12) % N, 0], rxy[(si + 12) % N, 1]),
                xytext=(rxy[si, 0], rxy[si, 1]),
                arrowprops=dict(arrowstyle='-|>', color=col, lw=2), zorder=5)
    # 구간 번호 라벨
    ax.text(rxy[(slo + shi) // 2, 0], rxy[(slo + shi) // 2, 1], f'{rid}',
            fontsize=12, color=col, weight='bold', zorder=6,
            ha='center', va='center',
            bbox=dict(boxstyle='circle,pad=0.2', fc='white', ec=col, lw=1.5))

ax.set_aspect('equal'); ax.legend(loc='best', fontsize=11); ax.grid(alpha=0.3)
ax.invert_xaxis()   # 좌우 반전 (CARLA 좌표계 → 실제 트랙 방향)
ax.set_title('Stage 3 — Failure-targeted: spawn before each violation region → at-speed entry\n'
             'colored = save span (collected), red = violation corner, arrow = spawn heading',
             fontsize=13)
plt.savefig('/workspace/plant2/PlanT/results/stage3_failtarget.png', dpi=110, bbox_inches='tight')
print('저장 → results/stage3_failtarget.png (regions:', len(regions), ')')
