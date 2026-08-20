#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mpc_timing_log.json 연산시간 시각화 — 시계열 + 트랙 위치."""
import json, pickle, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

LOG = sys.argv[1] if len(sys.argv) > 1 else '/workspace/plant2/carla_garage/results/mpc_timing_log.json'
d = json.load(open(LOG))
t = np.array([r['sim_time_s'] for r in d])
sm = np.array([r.get('mpc_time_ms', r.get('solve_ms', np.nan)) for r in d], float)  # MPC solve(로그 요약과 동일)
x = np.array([r['x'] for r in d]); y = np.array([r['y'] for r in d])
mn, med, p95, mx = np.nanmean(sm), np.nanmedian(sm), np.nanpercentile(sm, 95), np.nanmax(sm)
miss = sm > 100.0

fig, ax = plt.subplots(1, 2, figsize=(16, 6.2))
# ① 시계열
ax[0].semilogy(t, sm, 'b', lw=0.8, label='MPC solve time')
ax[0].axhline(mn, color='g', ls='--', lw=1.5, label=f'mean {mn:.1f}ms')
ax[0].axhline(med, color='0.5', ls=':', lw=1.1, label=f'median {med:.1f}ms')
ax[0].axhline(100, color='r', ls='--', lw=1.3, label='deadline 100ms')
if miss.any():
    ax[0].scatter(t[miss], sm[miss], c='red', s=35, zorder=6, label=f'deadline miss ({int(miss.sum())})')
ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('MPC solve time (ms, log)')
ax[0].set_title(f'NMPC solve time — mean {mn:.1f}, median {med:.1f}, max {mx:.0f}ms  (deadline miss {int(miss.sum())}/{len(d)})',
                fontsize=11, fontweight='bold')
ax[0].legend(fontsize=9, loc='upper right'); ax[0].grid(alpha=.3, which='both')

# ② 트랙 위 위치 (스파이크 어디서)
try:
    bd = pickle.load(open('/workspace/plant2/carla_garage/routes/track01_boundary_only.pkl', 'rb'))
    Lw = np.asarray(bd['left'], float); Rw = np.asarray(bd['right'], float)
    ax[1].plot(Lw[:, 0], Lw[:, 1], 'k--', lw=0.8, dashes=(4, 3))
    ax[1].plot(Rw[:, 0], Rw[:, 1], 'k--', lw=0.8, dashes=(4, 3))
except Exception:
    pass
sc = ax[1].scatter(x, y, c=sm, s=10, cmap='viridis', norm=LogNorm(vmin=4, vmax=max(mx, 100)), zorder=3)
if miss.any():
    ax[1].scatter(x[miss], y[miss], facecolors='none', edgecolors='red', s=70, lw=1.8, zorder=6,
                  label=f'deadline miss ({int(miss.sum())})')
    ax[1].legend(fontsize=9, loc='upper right')
plt.colorbar(sc, ax=ax[1], fraction=0.035, pad=0.02, label='solve time (ms, log)')
ax[1].set_aspect('equal'); ax[1].invert_xaxis(); ax[1].grid(alpha=.3)
ax[1].set_xlabel('X (m)'); ax[1].set_ylabel('Y (m)')
ax[1].set_title('solve time on track (spike locations)', fontsize=11, fontweight='bold')

fig.tight_layout()
out = '/workspace/plant2/carla_garage/results/timing_plot.png'
fig.savefig(out, dpi=130); plt.close(fig)
print(f'✅ {out}')
