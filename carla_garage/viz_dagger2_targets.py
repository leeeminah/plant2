"""DAgger2 타겟 코너 BEV 시각화. (기존 파일 무수정)
   - 트랙 노면(left/right boundary) + raceline
   - raceline을 expert 마찰이용률(ell)로 컬러 → binding 코너가 hot
   - DAgger2 타겟 6코너(binding) 굵게 표시 + 라벨
사용: python viz_dagger2_targets.py"""
import json, pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

AX = AY = 20.6
L = 2.6324
BASE = '/workspace/plant2/carla_garage'
RACELINE = f'{BASE}/routes/track01_centerline_mincurv_0814.pkl'
BOUNDARY = f'{BASE}/routes/track01_boundary_only.pkl'
EXPERT_LOG = f'{BASE}/results/mpc_timing_log_ellipse.json'

# DAgger2 타겟 = binding 코너 + 브레이킹/탈출 여유 (곡률기반 진입-정점-탈출, s [m])
TARGETS = [('C1', 186, 482), ('C2', 1199, 1299), ('C3', 1649, 1749),
           ('C4', 1879, 1979), ('C5', 2311, 2411), ('C6', 2529, 2757)]

# ── 트랙 ──
bd = pickle.load(open(BOUNDARY, 'rb'))
left, right = np.array(bd['left']), np.array(bd['right'])
rl = pickle.load(open(RACELINE, 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])

# ── expert ell을 raceline idx에 매핑 ──
d = json.load(open(EXPERT_LOG))
recs = d if isinstance(d, list) else d.get('log', d)
s_e, ell_e = [], []
for r in recs:
    v = r.get('speed', (r.get('speed_kmh', 0) / 3.6) if r.get('speed_kmh') is not None else np.nan)
    dl = r.get('delta', np.radians(r['delta_deg']) if r.get('delta_deg') is not None else np.nan)
    a = r.get('a_cmd', r.get('a', np.nan))
    ss = r.get('s', np.nan)
    if not np.isfinite(ss):
        ri = r.get('route_idx', None)
        ss = rs[ri] if ri is not None else np.nan
    if np.isfinite(v) and np.isfinite(dl) and np.isfinite(a) and np.isfinite(ss):
        ay = v ** 2 * np.tan(dl) / L
        s_e.append(ss); ell_e.append((a / AX) ** 2 + (ay / AY) ** 2)
s_e, ell_e = np.array(s_e), np.array(ell_e)
# raceline 각 점 → 최근접 expert s의 ell (구간 최대)
ell_rl = np.zeros(len(rs))
for i, s in enumerate(rs):
    m = np.abs(s_e - s) < 5.0
    ell_rl[i] = ell_e[m].max() if m.any() else 0.0

# ── 플롯 ──
fig, ax = plt.subplots(figsize=(13, 11))
# 노면
ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
        np.concatenate([left[:, 1], right[::-1, 1]]),
        color='0.90', zorder=0)
ax.plot(left[:, 0], left[:, 1], color='0.5', lw=1, zorder=1)
ax.plot(right[:, 0], right[:, 1], color='0.5', lw=1, zorder=1)

# raceline을 ell 컬러로
pts = rxy.reshape(-1, 1, 2)
segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs, cmap='YlOrRd', norm=plt.Normalize(0.3, 1.0), zorder=2)
lc.set_array(ell_rl[:-1]); lc.set_linewidth(3.5)
ax.add_collection(lc)
cb = fig.colorbar(lc, ax=ax, shrink=0.55, pad=0.01)
cb.set_label('expert friction usage  (a/ax)^2+(ay/ay_max)^2   (1.0=limit)', fontsize=11)

# 타겟 6코너 강조 + 라벨
cols = plt.cm.tab10(np.linspace(0, 1, 10))
for k, (name, lo, hi) in enumerate(TARGETS):
    m = (rs >= lo) & (rs <= hi)
    ax.plot(rxy[m, 0], rxy[m, 1], color=cols[k], lw=8, alpha=0.55, zorder=3,
            solid_capstyle='round')
    mid = rxy[m][len(rxy[m]) // 2]
    ax.annotate(f'{name}\ns{lo}-{hi}', mid, fontsize=11, fontweight='bold',
                color='white', ha='center', va='center', zorder=5,
                bbox=dict(boxstyle='round,pad=0.3', fc=cols[k], ec='none', alpha=0.95))

# 시작점
ax.plot(rxy[0, 0], rxy[0, 1], 'k^', ms=13, zorder=6)
ax.annotate('start/s=0', rxy[0], fontsize=9, xytext=(10, 10),
            textcoords='offset points')

ax.set_aspect('equal'); ax.axis('off')
ax.set_title('DAgger2 collection targets - expert friction-limited binding corners (entry-apex-exit, BEV)',
             fontsize=14, fontweight='bold')
ax.text(0.01, 0.01, 'C1/C2/C3 = existing DAgger corners  |   C4=shifted violation  |  C5/C6 = un-augmented binding',
        transform=ax.transAxes, fontsize=9, va='bottom')
fig.tight_layout()
out = f'{BASE}/results/dagger2_targets_bev.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print('저장:', out)
