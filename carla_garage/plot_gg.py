#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""g-g diagram — friction ellipse constraint 시각화.
friction_ratio = (a/ax_limit)^2 + (ay/ay_limit)^2 ≤ 1 이면 제약만족 (마찰원 안).
box run vs ellipse run 비교. (라벨은 폰트 때문에 영어)"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

L = 2.6324
AX_LIM = 20.6; AY_LIM = 20.6          # friction limits (대칭 원)
BOX_A_MAX, BOX_A_MIN = 13.0, -20.6      # 입력 box bound


def load(p):
    d = json.load(open(p))
    v = np.array([r.get('speed_kmh', np.nan) for r in d], float) / 3.6
    dl = np.deg2rad(np.array([r.get('delta_deg', np.nan) for r in d], float))
    a = np.array([r.get('a_cmd', np.nan) for r in d], float)
    ay = v**2 * np.tan(dl) / L                                  # kinematic ay
    fr = (a/AX_LIM)**2 + (ay/AY_LIM)**2                          # friction_ratio (≤1 만족)
    return a, ay, fr


runs = [('ellipse OFF (baseline)', 'results/mpc_timing_log.json'),
        ('ellipse ON', 'results/mpc_timing_log_ellipse.json')]
th = np.linspace(0, 2*np.pi, 200)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
for (nm, p), ax in zip(runs, axes):
    try:
        a, ay, fr = load(p)
    except Exception:
        ax.set_title(f'{nm} (no log)'); continue
    ax.add_patch(plt.Rectangle((BOX_A_MIN, -AY_LIM), BOX_A_MAX-BOX_A_MIN, 2*AY_LIM,
                               fill=False, ec='0.6', ls='--', lw=1.2, label='input box bound'))
    ax.plot(AX_LIM*np.cos(th), AY_LIM*np.sin(th), 'r-', lw=1.8, label='friction circle (=1)')
    over = fr > 1.001                              # tolerance: fr=1.0 binding은 위반 아님(부동소수점)
    ax.scatter(a[~over], ay[~over], s=6, c='tab:blue', alpha=.4, label='satisfied (fr≤1)')
    if over.any():
        ax.scatter(a[over], ay[over], s=16, c='red', zorder=5, label=f'violation fr>1.001 ({int(over.sum())})')
    ax.axhline(0, color='k', lw=.4); ax.axvline(0, color='k', lw=.4)
    ax.set_xlabel('a  (longitudinal cmd, m/s²)'); ax.set_ylabel('a_y  (lateral kinematic, m/s²)')
    ax.set_title(f'{nm}  —  max friction_ratio {np.nanmax(fr):.2f},  fr>1: {int(over.sum())}/{len(fr)}', fontsize=10)
    ax.set_aspect('equal'); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(-24, 24); ax.set_ylim(-24, 24)
fig.suptitle('g-g diagram — friction ellipse constraint:  (a/20.6)² + (a_y/20.6)² ≤ 1 ?',
             fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig('results/gg_diagram.png', dpi=130); plt.close(fig)
print('✅ results/gg_diagram.png')
for nm, p in runs:
    try:
        a, ay, fr = load(p); print(f'  {nm:12s}: max friction_ratio {np.nanmax(fr):.3f}, binding(fr≈1) {int(((fr>0.999)&(fr<=1.001)).sum())}, violation(fr>1.001) {int((fr>1.001).sum())}/{len(fr)}')
    except Exception:
        pass
