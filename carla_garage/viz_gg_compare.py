"""GG 다이어그램 나란히 비교 (제약 유무 / 여러 구성). (기존 파일 무수정)
   좌: 제약 없음(unconstrained) / 우: 제약 있음(BC student ep14). 동일 축·마찰원."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AX, AY, G, L = 20.6, 20.6, 9.81, 2.6324
PANELS = [
    ('results_noconst/mpc_timing_log_ggv17unc.json', 'NMPC no-constraint'),
    ('/workspace/plant2/PlanT/results_dagger2_routeonly/ep14_rep1.json', 'BC student route-only ep14'),
]
OUT = 'results_noconst/gg_compare_unc_vs_ep14.png'


def cols(path):
    d = json.load(open(path)); r = d if isinstance(d, list) else d.get('log', d)
    v = np.array([x.get('speed', (x.get('speed_kmh', 0) / 3.6) if x.get('speed_kmh') is not None else np.nan) for x in r])
    dl = np.array([x.get('delta', np.radians(x['delta_deg']) if x.get('delta_deg') is not None else np.nan) for x in r])
    a = np.array([x.get('a_cmd', x.get('a', np.nan)) for x in r])
    ay = v ** 2 * np.tan(dl) / L
    ell = (a / AX) ** 2 + (ay / AY) ** 2
    nviol = int(np.nansum(ell > 1.05))
    return ay / G, a / G, v * 3.6, nviol, len(r)


fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
th = np.linspace(0, 2 * np.pi, 200)
for ax, (path, title) in zip(axes, PANELS):
    ayg, axg, spd, nviol, n = cols(path)
    sc = ax.scatter(ayg, axg, c=spd, cmap='viridis', s=8, alpha=0.7, vmin=0, vmax=180)
    ax.plot((AY / G) * np.cos(th), (AX / G) * np.sin(th), '--', color='0.4', lw=1.4)
    ax.axhline(0, color='0.7', lw=0.6); ax.axvline(0, color='0.7', lw=0.6)
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_aspect('equal')
    ax.set_xlabel('$a_y$ [g]  (lateral)')
    ax.set_title(f'{title}\nfriction viol. {nviol}/{n}', fontsize=12)
axes[0].set_ylabel('$a_x$ [g]  (longitudinal)')
cb = fig.colorbar(sc, ax=axes, shrink=0.7, pad=0.02)
cb.set_label('speed (km/h)')
fig.suptitle('GG-Diagram — constraint OFF vs constrained-inherited BC', fontsize=14, fontweight='bold')
fig.savefig(OUT, dpi=135, bbox_inches='tight')
print(f'저장 → {OUT}')
