#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_violations_bev.py — kinematic ay 위반 코너를 BEV 트랙에 마킹.
사용: python plot_violations_bev.py results/inference_054.json --out results/violations_bev.png"""
import json, argparse, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

AY_MAX = 20.6; WB = 2.6324
RACELINE = '/workspace/plant2/carla_garage/routes/track01_centerline_mincurv_latest_ggv17.pkl'
BOUNDARY = '/workspace/plant2/carla_garage/routes/track01_boundary_only.pkl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--out', default='results/violations_bev.png')
    ap.add_argument('--gap', type=int, default=3, help='연속 위반 병합 간격(프레임)')
    args = ap.parse_args()

    L = json.load(open(args.log))
    if isinstance(L, dict): L = L.get('log', L)
    x = np.array([r['x'] for r in L]); y = np.array([r['y'] for r in L])
    v = np.array([r['speed'] for r in L]); dr = np.array([r['delta'] for r in L])
    vref = np.array([r.get('target_speed', np.nan) for r in L])
    t = np.array([r.get('sim_time_s', i * 0.1) for i, r in enumerate(L)])
    ayk = v ** 2 * np.tan(dr) / WB
    idx = np.where(np.abs(ayk) > AY_MAX)[0]
    if not len(idx):
        print('위반 없음'); return

    # 연속 위반 → 코너 이벤트 클러스터
    clusters = []; cur = [idx[0]]
    for a, b in zip(idx, idx[1:]):
        if b - a <= args.gap:
            cur.append(b)
        else:
            clusters.append(cur); cur = [b]
    clusters.append(cur)

    # 트랙 벽 + raceline
    bd = pickle.load(open(BOUNDARY, 'rb'))
    Lw = np.asarray(bd['left']); Rw = np.asarray(bd['right'])
    rl = pickle.load(open(RACELINE, 'rb'))['raceline']
    rx = np.array([w['x'] for w in rl]); ry = np.array([w['y'] for w in rl])

    fig, ax = plt.subplots(figsize=(11, 10))
    ax.plot(Lw[:, 0], Lw[:, 1], 'k-', lw=1.2, label='track wall')
    ax.plot(Rw[:, 0], Rw[:, 1], 'k-', lw=1.2)
    ax.plot(rx, ry, '--', color='0.6', lw=0.8, label='raceline')
    ax.plot(x, y, '-', color='tab:blue', lw=0.8, alpha=0.85, label='ego trajectory')
    ax.plot(x[0], y[0], 'gs', ms=11, label='start/finish')

    print(f"{'#':>2s} {'t(s)':>6s} {'v':>5s} {'v/vref':>6s} {'δ°':>6s} {'초과 m/s²':>9s} {'(x,y)':>16s}")
    for k, c in enumerate(clusters):
        ci = c[len(c) // 2]                       # 대표(중앙) 프레임
        over = float(np.max(np.abs(ayk[c])) - AY_MAX)
        ms = 8 + 4 * over                          # 마커 크기 ∝ 초과량
        ax.plot(x[ci], y[ci], 'o', color='red', ms=ms, zorder=5, mec='darkred')
        ax.annotate(str(k + 1), (x[ci], y[ci]), fontsize=9, fontweight='bold',
                    color='white', ha='center', va='center', zorder=6)
        ax.annotate(f'#{k+1} +{over:.1f}', (x[ci], y[ci]), textcoords='offset points',
                    xytext=(11, 7), fontsize=8, color='darkred', fontweight='bold')
        print(f"{k+1:>2d} {t[ci]:6.1f} {v[ci]:5.1f} {v[ci]/vref[ci]:6.2f} "
              f"{np.rad2deg(dr[ci]):+6.1f} {over:9.1f} ({x[ci]:+7.1f},{y[ci]:+6.1f})")

    ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend(loc='upper right', fontsize=9)
    ax.set_title(f'kinematic a_y violation corners — {len(idx)} frames → {len(clusters)} events '
                 f'(marker size ∝ overshoot)\n{args.log.split("/")[-1]}')
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    fig.tight_layout(); fig.savefig(args.out, dpi=130)
    print(f'\n저장: {args.out}  ({len(idx)} 위반프레임 → {len(clusters)} 코너 이벤트)')


if __name__ == '__main__':
    main()
