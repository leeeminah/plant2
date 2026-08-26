"""Stage 2 — 공간 커버리지: 전구간 다양 스폰(offset/heading, v=0) 시각화."""
import os; os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pickle, gzip, json, glob
import matplotlib.pyplot as plt

bd = pickle.load(open('routes/track01_boundary_only.pkl', 'rb'))
L, R = np.array(bd['left']), np.array(bd['right'])
rl = pickle.load(open('routes/track01_centerline_mincurv_0814.pkl', 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])

# diverse 스폰 = 각 route 첫 프레임 (x, y, theta)
sx, sy, sh = [], [], []
for r in sorted(glob.glob('mpc_frenet_dataset_diverse/route_*')):
    mf = sorted(glob.glob(f'{r}/measurements/*.json.gz'))
    if not mf:
        continue
    m = json.load(gzip.open(mf[0]))
    sx.append(m['pos_global'][0]); sy.append(m['pos_global'][1]); sh.append(m['theta'])
sx, sy, sh = np.array(sx), np.array(sy), np.array(sh)

fig, ax = plt.subplots(figsize=(13, 13))
ax.plot(L[:, 0], L[:, 1], 'k-', lw=0.7)
ax.plot(R[:, 0], R[:, 1], 'k-', lw=0.7, label='track wall')
ax.plot(rxy[:, 0], rxy[:, 1], color='0.65', lw=0.7, alpha=0.7, label='raceline')
ax.scatter(sx, sy, c='tab:blue', s=22, alpha=0.55, edgecolor='none', zorder=4,
           label=f'spawn (v=0), N={len(sx)}')
ax.quiver(sx, sy, np.cos(sh), np.sin(sh), color='tab:blue', scale=45, width=0.0016,
          alpha=0.5, zorder=3)
ax.set_aspect('equal'); ax.legend(loc='best', fontsize=12); ax.grid(alpha=0.3)
ax.invert_xaxis()   # 좌우 반전 (CARLA 좌표계 → 실제 트랙 방향)
ax.set_title('Stage 2 — Spatial coverage: whole-track spawns (lateral offset + heading, v=0)\n'
             f'N = {len(sx)} routes, expert drives each back onto the line',
             fontsize=13)
plt.savefig('/workspace/plant2/PlanT/results/stage2_coverage.png', dpi=110, bbox_inches='tight')
print('저장 → results/stage2_coverage.png (spawns:', len(sx), ')')
