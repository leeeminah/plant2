"""diverse+dagger 전체 스폰포인트(각 route 첫 프레임) 점으로 시각화. (기존 파일 무수정)
   색상 없이 단순 점."""
import os, gzip, json, glob, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '/workspace/plant2/carla_garage'
SRC = f'{BASE}/mpc_frenet_dataset_diverse_dagger'

bd = pickle.load(open(f'{BASE}/routes/track01_boundary_only.pkl', 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])

pts = []
for route in sorted(glob.glob(f'{SRC}/route_*')):
    mdir = f'{route}/measurements'
    if not os.path.isdir(mdir):
        continue
    fn = sorted(os.listdir(mdir))[0]        # 첫 프레임 = 스폰
    try:
        m = json.load(gzip.open(f'{mdir}/{fn}'))
        p = m.get('pos_global') or m.get('ego_matrix')
        if p:
            pts.append(p[:2])
    except Exception:
        pass
pts = np.array(pts)

fig, ax = plt.subplots(figsize=(11, 13))
ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
        np.concatenate([left[:, 1], right[::-1, 1]]), color='0.93', zorder=0)
ax.plot(left[:, 0], left[:, 1], color='0.55', lw=0.9, zorder=1)
ax.plot(right[:, 0], right[:, 1], color='0.55', lw=0.9, zorder=1)
ax.scatter(pts[:, 0], pts[:, 1], s=30, color='crimson', edgecolor='k',
           linewidth=0.4, alpha=0.85, zorder=3)

mx = np.concatenate([left[:, 0], right[:, 0]]); my = np.concatenate([left[:, 1], right[:, 1]])
px = 0.04 * (mx.max() - mx.min()); py = 0.04 * (my.max() - my.min())
ax.set_xlim(mx.min() - px, mx.max() + px); ax.set_ylim(my.min() - py, my.max() + py)
ax.invert_xaxis()   # 좌우반전
ax.set_aspect('equal'); ax.axis('off')
ax.set_title(f'{len(pts)} spawn points',
             fontsize=16, fontweight='bold')
out = f'{BASE}/results/spawns_all.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print(f'{len(pts)} spawns -> {out}')
