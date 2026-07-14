"""
NMPC vs NN — 제어 타이밍 + 제약 조건 비교 시각화

Usage:
    python plot_timing_log.py
    python plot_timing_log.py mpc_timing_log.json nn_timing_log.json
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt

MPC_PATH = sys.argv[1] if len(sys.argv) > 1 else 'mpc_timing_log.json'
NN_PATH  = sys.argv[2] if len(sys.argv) > 2 else 'nn_timing_log.json'

def load_log(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"  (not found: {path})")
        return None

mpc_log = load_log(MPC_PATH)
nn_log  = load_log(NN_PATH)

if mpc_log is None and nn_log is None:
    print("로그 파일을 찾을 수 없습니다.")
    exit()

def extract(log):
    return {
        'sim_time':  np.array([r['sim_time_s']   for r in log]),
        'calc_time': np.array([r['calc_time_ms'] for r in log]),
        'deadline':  log[0]['deadline_ms'],
        'speed':     np.array([r['speed_kmh']    for r in log]),
        'ref_vel':   np.array([r['ref_vel_kmh']  for r in log]),
        'delta':     np.array([r['delta_deg']    for r in log]),
        'ay':        np.array([r['ay_ms2']       for r in log]),
        'ay_max':    log[0]['ay_max'],
    }

mpc = extract(mpc_log) if mpc_log else None
nn  = extract(nn_log)  if nn_log  else None

deadline = (mpc or nn)['deadline']
ay_max   = (mpc or nn)['ay_max']

# ── 타이틀 ────────────────────────────────────────────────
title_parts = []
if mpc:
    miss = (mpc['calc_time'] > deadline).sum() / len(mpc['calc_time']) * 100
    title_parts.append(
        f"NMPC  mean={mpc['calc_time'].mean():.1f}ms  "
        f"max={mpc['calc_time'].max():.1f}ms  miss={miss:.1f}%"
    )
if nn:
    miss = (nn['calc_time'] > deadline).sum() / len(nn['calc_time']) * 100
    title_parts.append(
        f"NN  mean={nn['calc_time'].mean():.1f}ms  "
        f"max={nn['calc_time'].max():.1f}ms  miss={miss:.1f}%"
    )

fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
fig.suptitle("NMPC vs NN — Control Timing & Constraint Analysis\n" +
             "  |  ".join(title_parts), fontsize=11, fontweight='bold')

# ── 1. Calculation Time ───────────────────────────────────
ax = axes[0]
if mpc:
    ax.plot(mpc['sim_time'], mpc['calc_time'],
            color='steelblue', linewidth=0.8, alpha=0.85, label='NMPC calc time')
if nn:
    ax.plot(nn['sim_time'], nn['calc_time'],
            color='seagreen', linewidth=0.8, alpha=0.85, label='NN calc time')

ax.axhline(deadline, color='black', linewidth=1.5, linestyle='--',
           label=f'Deadline = {deadline:.0f} ms')
if mpc:
    ax.axhline(mpc['calc_time'].mean(), color='steelblue', linewidth=1.0,
               linestyle=':', alpha=0.7, label=f'NMPC mean={mpc["calc_time"].mean():.1f}ms')
if nn:
    ax.axhline(nn['calc_time'].mean(), color='seagreen', linewidth=1.0,
               linestyle=':', alpha=0.7, label=f'NN mean={nn["calc_time"].mean():.1f}ms')

ax.set_ylabel('Calculation Time (ms)')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_ylim(bottom=0)

# ── 2. Speed vs Ref Vel ───────────────────────────────────
ax = axes[1]
if mpc:
    ax.plot(mpc['sim_time'], mpc['ref_vel'], color='black', linewidth=1.2,
            linestyle='--', alpha=0.5, label='Ref velocity')
    ax.plot(mpc['sim_time'], mpc['speed'],
            color='steelblue', linewidth=1.2, label='NMPC speed')
if nn:
    ax.plot(nn['sim_time'], nn['speed'],
            color='seagreen', linewidth=1.2, alpha=0.85, label='NN speed')

ax.set_ylabel('Speed (km/h)')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

# ── 3. Lateral Acceleration ───────────────────────────────
ax = axes[2]
if mpc:
    ax.plot(mpc['sim_time'], np.abs(mpc['ay']),
            color='steelblue', linewidth=1.0, label='NMPC |ay|')
if nn:
    ax.plot(nn['sim_time'], np.abs(nn['ay']),
            color='seagreen', linewidth=1.0, alpha=0.85, label='NN |ay|')

ax.axhline(ay_max, color='black', linewidth=1.5, linestyle='--',
           label=f'ay_max = {ay_max:.0f} m/s²')
ax.set_ylabel('|ay| (m/s²)')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

# ── 4. Steering Angle δ ───────────────────────────────────
ax = axes[3]
if mpc:
    ax.plot(mpc['sim_time'], mpc['delta'],
            color='steelblue', linewidth=1.0, label='NMPC δ')
if nn:
    ax.plot(nn['sim_time'], nn['delta'],
            color='seagreen', linewidth=1.0, alpha=0.85, label='NN δ')

ax.axhline(0, color='gray', linewidth=0.5)
ax.set_ylabel('δ (deg)')
ax.set_xlabel('Simulation Time (s)')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_plot.png', dpi=150, bbox_inches='tight')
print("Saved → comparison_plot.png")
plt.show()
