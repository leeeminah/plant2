"""
drive_log.json → 주행 지표 그래프 출력

Usage:
    python plot_drive_log.py [drive_log.json]
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

LOG_PATH = sys.argv[1] if len(sys.argv) > 1 else 'drive_log.json'

with open(LOG_PATH) as f:
    log = json.load(f)

steps       = np.array([r['step']          for r in log])
progress    = np.array([r['progress']       for r in log])
speed       = np.array([r['speed_kmh']      for r in log])
accel       = np.array([r['acceleration']   for r in log])
delta       = np.array([r['delta_rad']      for r in log])
kappa       = np.array([r['kappa']          for r in log])
ay          = np.array([r['ay']             for r in log])
ay_max      = log[0]['ay_max']
kappa_max   = np.array([r['kappa_max']      for r in log])
lat_err     = np.array([r['lateral_error']  for r in log])
ay_viol     = np.array([r['ay_violation']   for r in log], dtype=bool)
kap_viol    = np.array([r['kappa_violation'] for r in log], dtype=bool)

x = progress   # x축: 진행률 (%)

# ── 위반율 계산 ────────────────────────────────────────────────────────
n = len(log)
ay_rate  = ay_viol.sum()  / n * 100
kap_rate = kap_viol.sum() / n * 100

fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=True)
fig.suptitle(f'Driving Constraint Analysis\n'
             f'ay violation: {ay_rate:.1f}%  |  κ violation: {kap_rate:.1f}%',
             fontsize=13, fontweight='bold')

# ── 1. 속도 ────────────────────────────────────────────────────────────
ax = axes[0]
ax.plot(x, speed, color='steelblue', linewidth=1.2, label='Speed')
tgt = [r['target_speed_kmh'] for r in log]
if any(t is not None for t in tgt):
    tgt = np.array([t if t is not None else np.nan for t in tgt])
    ax.plot(x, tgt, color='orange', linewidth=1.0, linestyle='--',
            alpha=0.7, label='Target speed')
ax.set_ylabel('Speed (km/h)')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# ── 2. 조향각 δ ────────────────────────────────────────────────────────
ax = axes[1]
ax.plot(x, np.rad2deg(delta), color='darkorange', linewidth=1.0)
ax.set_ylabel('δ (deg)')
ax.axhline(0, color='gray', linewidth=0.5)
ax.grid(True, alpha=0.3)

# ── 3. 횡가속도 ay (위반 구간 음영) ────────────────────────────────────
ax = axes[2]
ax.plot(x, ay, color='crimson', linewidth=1.0, label='ay (m/s²)')
ax.axhline(ay_max, color='black', linewidth=1.2, linestyle='--',
           label=f'ay_max = {ay_max:.0f} m/s²')
# 위반 구간 음영
for i in range(len(x)):
    if ay_viol[i]:
        ax.axvspan(x[i], x[min(i + 1, len(x) - 1)],
                   alpha=0.25, color='red', linewidth=0)
ax.set_ylabel('Lateral accel (m/s²)')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

viol_patch = mpatches.Patch(color='red', alpha=0.4,
                             label=f'Violation ({ay_rate:.1f}%)')
ax.legend(handles=[
    plt.Line2D([0], [0], color='crimson', label='ay'),
    plt.Line2D([0], [0], color='black', linestyle='--',
               label=f'ay_max={ay_max:.0f}'),
    viol_patch,
], fontsize=8, loc='upper right')

# ── 4. 곡률 κ (위반 구간 음영) ─────────────────────────────────────────
ax = axes[3]
ax.plot(x, np.abs(kappa), color='purple', linewidth=1.0, label='|κ| (1/m)')
ax.plot(x, kappa_max, color='black', linewidth=1.0, linestyle='--',
        alpha=0.7, label='κ_max(v)')
for i in range(len(x)):
    if kap_viol[i]:
        ax.axvspan(x[i], x[min(i + 1, len(x) - 1)],
                   alpha=0.25, color='purple', linewidth=0)
ax.set_ylabel('|κ| (1/m)')
viol_patch2 = mpatches.Patch(color='purple', alpha=0.4,
                              label=f'Violation ({kap_rate:.1f}%)')
ax.legend(handles=[
    plt.Line2D([0], [0], color='purple', label='|κ|'),
    plt.Line2D([0], [0], color='black', linestyle='--', label='κ_max(v)'),
    viol_patch2,
], fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

# ── 5. 횡방향 오차 ─────────────────────────────────────────────────────
ax = axes[4]
ax.plot(x, lat_err, color='teal', linewidth=1.0)
ax.axhline(np.mean(lat_err), color='gray', linewidth=1.0, linestyle=':',
           label=f'mean={np.mean(lat_err):.2f}m')
ax.set_ylabel('Lateral error (m)')
ax.set_xlabel('Track progress (%)')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out = LOG_PATH.replace('.json', '_plot.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved → {out}")
plt.show()
