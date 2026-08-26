"""GG-Diagram (g-g diagram) — friction ellipse 제약 만족 시각화.
   NMPC가 제약하는 값: 종=a_cmd, 횡=kinematic ay(v²tanδ/L). 점들이 ellipse 안 = 제약 만족.
   사용: python viz_gg_diagram.py <log.json> <out.png> [title]"""
import os; os.environ.setdefault('MPLBACKEND', 'Agg')
import json, sys
import numpy as np
import matplotlib.pyplot as plt

log = sys.argv[1] if len(sys.argv) > 1 else 'results/mpc_timing_log_ellipse_1lap.json'
out = sys.argv[2] if len(sys.argv) > 2 else '/workspace/plant2/PlanT/results/gg_diagram.png'
title = sys.argv[3] if len(sys.argv) > 3 else 'NMPC Expert'

d = json.load(open(log))
L, AXF, AYM, G = 2.6324, 20.6, 20.6, 9.81

v = np.array([r['speed_kmh'] for r in d]) / 3.6
dlt = np.radians(np.array([r['delta_deg'] for r in d]))
a_cmd = np.array([r['a_cmd'] for r in d])
ay_kin = v**2 * np.tan(dlt) / L
ax_g, ay_g = a_cmd / G, ay_kin / G

ell = (a_cmd / AXF)**2 + (ay_kin / AYM)**2
n_viol = int((ell > 1.0 + 0.05).sum())

fig, ax = plt.subplots(figsize=(8, 8))
# friction 원 (ax_fric=ay_max=20.6 → 반경 2.1g) — 흐릿·연하게
th = np.linspace(0, 2 * np.pi, 600)
ax.plot((AYM / G) * np.cos(th), (AXF / G) * np.sin(th), '--', color='0.4', lw=1.4,
        alpha=0.8, label='friction circle (2.1g)')
sc = ax.scatter(ay_g, ax_g, c=v * 3.6, s=7, cmap='viridis', alpha=0.6, edgecolor='none')
cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04); cb.set_label('speed (km/h)')
ax.axhline(0, color='gray', lw=0.5); ax.axvline(0, color='gray', lw=0.5)
ax.set_xlabel(r'$a_y$ [g]  (lateral)'); ax.set_ylabel(r'$a_x$ [g]  (longitudinal)')
ax.set_aspect('equal'); ax.grid(alpha=0.25)
ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)   # 원(±2.1g) 다 들어오게
ax.set_title(f'GG-Diagram — {title}')

# 통계 박스 (레퍼런스 표 형식)
def st(arr): return f'{np.mean(np.abs(arr)):.3f} / {np.abs(arr).max():.3f}'
# txt = (f'ellipse violation: {n_viol}/{len(d)} ({100*n_viol/len(d):.1f}%)\n'
#        f'(mean/max, g)\n'
#        f'longitudinal |a_x|: {st(ax_g)}\n'
#        f'lateral      |a_y|: {st(ay_g)}\n'
#        f'net |a|:           {st(np.hypot(ax_g, ay_g))}')
# ax.text(0.02, 0.98, txt, transform=ax.transAxes, va='top', ha='left', fontsize=9,
#         family='monospace', bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
# ax.legend(loc='lower right', fontsize=7, framealpha=0.7)
fig.savefig(out, dpi=120, bbox_inches='tight')
print(f'저장 → {out}')
print(f'  ellipse 위반 {n_viol}/{len(d)} | max a_x {np.abs(ax_g).max():.2f}g | max a_y {np.abs(ay_g).max():.2f}g')
