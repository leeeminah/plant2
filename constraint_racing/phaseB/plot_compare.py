#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: CARLA measured vs 3모델(kinematic/improved/dynamic) 비교 — 4그래프.
  ① velocity  ② yaw rate  ③ lateral accel(a_y)  ④ trajectory
CARLA=검정(ground truth), kinematic=파랑, improved=초록, dynamic=주황."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import models

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
LOGP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, 'step_steer_carla.json')
COL = {'kinematic': 'tab:blue', 'improved': 'tab:green', 'dynamic': 'tab:orange'}


def to_start_frame(x, y, x0, y0, yaw0):
    dx, dy = np.asarray(x)-x0, np.asarray(y)-y0
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    return c*dx - s*dy, s*dx + c*dy   # 종(longitudinal), 횡(lateral)


def main():
    if not os.path.exists(LOGP):
        print(f"CARLA 로그 없음: {LOGP}\n  → CARLA 띄우고 collect_step_steer.py 먼저 실행"); return
    log = json.load(open(LOGP)); P = models.load_params(RES)
    # 공력+구름 drag 식별: 직진(step 전) 구간 감속 ax_body = −k·v²  → 3모델 공통 주입
    pre = [r for r in log if r['delta_rad'] == 0.0]
    if len(pre) >= 3:
        axm = np.mean([r['ax_body'] for r in pre]); vm = np.mean([r['v'] for r in pre])
        P['drag_k'] = float(max(0.0, -axm / max(vm, 1)**2))
        print(f"  공력drag 식별: k={P['drag_k']:.2e} /m (직진감속 {axm:.2f} m/s² @ {vm:.0f}m/s)")
    t = np.array([r['t'] for r in log])
    cv = np.array([r['v'] for r in log]); cr = np.array([r['yaw_rate'] for r in log])
    cay = np.array([r['ay_body'] for r in log]); caykin = np.array([r['ay_kin'] for r in log])
    cx = np.array([r['x'] for r in log]); cy = np.array([r['y'] for r in log])
    x0, y0, yaw0 = log[0]['x'], log[0]['y'], log[0]['yaw']
    preds = {nm: fn(log, P) for nm, fn in models.MODELS.items()}
    tstep = next((r['t'] for r in log if r['delta_rad'] != 0), 0.1)

    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    # ① velocity
    a = ax[0, 0]; a.plot(t, cv, 'k', lw=2.4, label='CARLA (measured)')
    for nm, s in preds.items(): a.plot(s['t'], s['v'], color=COL[nm], lw=1.6, label=nm)
    a.set_title('① Velocity'); a.set_ylabel('v (m/s)'); a.set_xlabel('t (s)')
    # ② yaw rate
    a = ax[0, 1]; a.plot(t, cr, 'k', lw=2.4, label='CARLA (measured)')
    for nm, s in preds.items(): a.plot(s['t'], s['yaw_rate'], color=COL[nm], lw=1.6, label=nm)
    a.set_title('② Yaw rate'); a.set_ylabel('r (rad/s)'); a.set_xlabel('t (s)')
    # ③ lateral accel
    a = ax[1, 0]; a.plot(t, cay, 'k', lw=2.4, label='CARLA (measured)')
    for nm, s in preds.items(): a.plot(s['t'], s['ay'], color=COL[nm], lw=1.6, label=nm)
    a.set_title('③ Lateral acceleration'); a.set_ylabel('a_y (m/s²)'); a.set_xlabel('t (s)')
    # ④ trajectory (시작점 정렬: 종=전방, 횡=측방)
    a = ax[1, 1]
    lon_c, lat_c = to_start_frame(cx, cy, x0, y0, yaw0)
    a.plot(lon_c, lat_c, 'k', lw=2.4, label='CARLA (measured)')
    for nm, s in preds.items():
        lon, lat = to_start_frame(s['x'], s['y'], x0, y0, yaw0)
        a.plot(lon, lat, color=COL[nm], lw=1.6, label=nm)
    a.set_title('④ Trajectory (start-aligned)'); a.set_xlabel('longitudinal (m)'); a.set_ylabel('lateral (m)')
    a.set_aspect('equal')

    for a in ax.flat:
        a.grid(alpha=.3); a.legend(fontsize=9)
        if a is not ax[1, 1]: a.axvline(tstep, color='gray', ls='--', lw=0.8, alpha=.6)
    fig.suptitle(f'High-speed step-steer: CARLA vs kinematic / improved / dynamic\n'
                 f'v0={cv[0]:.0f} m/s, δ-step={max(r["delta_rad"] for r in log):.3f} rad @ t={tstep:.2f}s'
                 f'  |  Cf={P["Cf"]/1e3:.0f} Cr={P["Cr"]/1e3:.0f} kN/rad,  drag k={P.get("drag_k",0):.1e}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(RES, 'compare_step_steer.png')
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"  ✅ {out}")
    # 요약 수치
    print(f"  최종값(t={t[-1]:.1f}s):  CARLA v={cv[-1]:.1f} r={cr[-1]:.3f} ay={cay[-1]:.1f}")
    for nm, s in preds.items():
        print(f"    {nm:10s} v={s['v'][-1]:.1f} r={s['yaw_rate'][-1]:.3f} ay={s['ay'][-1]:.1f}")


if __name__ == '__main__':
    main()
