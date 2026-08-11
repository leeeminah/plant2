#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: 논문 2장 스타일 3개 개별 plot — velocity / turn rate / trajectory.
모델명(참고논문 매칭): dynamic→'Bicycle model'(파랑점선), kinematic→'Kinematic model'(검정점선),
improved→'Improved model'(빨강실선). CARLA 측정=검정실선(ground truth, --no_carla로 제외)."""
import json, os, sys, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import models

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
NAME = {'dynamic': 'Bicycle model', 'kinematic': 'Kinematic model', 'improved': 'Improved model'}
STY  = {'Bicycle model':   dict(color='tab:blue', ls='--', lw=2.0, zorder=3),
        'Kinematic model': dict(color='k',        ls=':',  lw=2.4, zorder=6),   # 맨위(improved와 겹쳐도 보이게)
        'Improved model':  dict(color='r',        ls='-',  lw=2.0, zorder=4),
        'CARLA (measured)':dict(color='k',        ls='-',  lw=2.6, zorder=5)}
ORDER = ['Bicycle model', 'Kinematic model', 'Improved model']   # 참고논문 범례순


def to_start_frame(x, y, x0, y0, yaw0):
    dx, dy = np.asarray(x)-x0, np.asarray(y)-y0
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    return c*dx - s*dy, s*dx + c*dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default=os.path.join(RES, 'step_steer_carla.json'))
    ap.add_argument('--no_carla', action='store_true', help='CARLA 측정곡선 제외 (모델만, 참고논문과 동일)')
    ap.add_argument('--no_drag', action='store_true', help='공력drag 제거 → Kinematic 평평(참고논문 2.6 정확 재현)')
    args = ap.parse_args()
    if not os.path.exists(args.log):
        print(f"CARLA 로그 없음: {args.log}"); return
    log = json.load(open(args.log)); P = models.load_params(RES)
    pre = [r for r in log if r['delta_rad'] == 0.0]
    if len(pre) >= 3 and not args.no_drag:
        axm = np.mean([r['ax_body'] for r in pre]); vm = np.mean([r['v'] for r in pre])
        P['drag_k'] = float(max(0.0, -axm / max(vm, 1)**2))
    preds = {NAME[nm]: fn(log, P) for nm, fn in models.MODELS.items()}
    t = np.array([r['t'] for r in log])
    cv = np.array([r['v'] for r in log]); cr = np.array([r['yaw_rate'] for r in log])
    cx = np.array([r['x'] for r in log]); cy = np.array([r['y'] for r in log])
    x0, y0, yaw0 = log[0]['x'], log[0]['y'], log[0]['yaw']

    def finish(ax, title, xl, yl, out):
        ax.set_title(title, fontsize=12); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(alpha=.35); ax.legend(fontsize=10, loc='best')
        ax.figure.tight_layout(); ax.figure.savefig(os.path.join(RES, out), dpi=140)
        plt.close(ax.figure); print(f"  ✅ results/{out}")

    # ① velocity
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for nm in ORDER: ax.plot(preds[nm]['t'], preds[nm]['v'], label=nm, **STY[nm])
    if not args.no_carla: ax.plot(t, cv, label='CARLA (measured)', **STY['CARLA (measured)'])
    finish(ax, 'Velocity comparison by vehicle model\n(Bicycle vs Kinematic vs Improved model)',
           'time (s)', 'velocity (m/s)', 'velocity_compare.png')

    # ② turn rate
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for nm in ORDER: ax.plot(preds[nm]['t'], preds[nm]['yaw_rate'], label=nm, **STY[nm])
    if not args.no_carla: ax.plot(t, cr, label='CARLA (measured)', **STY['CARLA (measured)'])
    finish(ax, 'Turn rate comparison by vehicle model\n(Bicycle vs Kinematic vs Improved model)',
           'time (s)', 'vehicle turn rate (radian/s)', 'turnrate_compare.png')

    # ③ trajectory (시작점 정렬)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for nm in ORDER:
        lon, lat = to_start_frame(preds[nm]['x'], preds[nm]['y'], x0, y0, yaw0)
        ax.plot(lon, lat, label=nm, **STY[nm])
    if not args.no_carla:
        lon, lat = to_start_frame(cx, cy, x0, y0, yaw0)
        ax.plot(lon, lat, label='CARLA (measured)', **STY['CARLA (measured)'])
    ax.set_aspect('equal')
    finish(ax, 'Trajectory comparison by vehicle model\n(Bicycle & Kinematic & Improved model)',
           'X (meter)', 'Y (meter)', 'trajectory_compare.png')


if __name__ == '__main__':
    main()
