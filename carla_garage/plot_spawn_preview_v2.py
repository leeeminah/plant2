#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cd /workspace/plant2/carla_garage

# 기본 (collect 기본값과 동일)
plot_spawn_preview.py — 수집 전 스폰 위치 미리보기 (collect_frenet과 동일 생성기)

# 옵션 조절 (collect_frenet과 같은 인자)
python plot_spawn_preview.py --scenarios 100 --lat_max 3 --pos_jitter 5 --seed 0

# 기준점 한 지점 집중 (제일 타이트)
python plot_spawn_preview.py --pos_jitter 0

================================================================================
generate_spawns()를 그대로 호출 → 실제 수집될 스폰과 100% 일치.
실제 벽(boundary pkl) 위에 스폰 포즈를 그리고, 트랙 밖 개수를 검증 출력.

사용:
  python plot_spawn_preview.py                         # 기본(collect 기본값과 동일)
  python plot_spawn_preview.py --scenarios 100 --lat_max 3 --pos_jitter 5 --seed 0
  python plot_spawn_preview.py --pos_jitter 0          # 기준점 한 지점 집중
================================================================================
"""
import argparse, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import collect_frenet_ggv17_ellipse_v2 as CF
from collect_frenet_ggv17_ellipse_v2 import generate_spawns, spawn_xy, FROZEN_CONFIG, SPAWN_XY, RACELINE
import mpc_race_controller_track_AMG as AMG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', type=int, default=100)
    ap.add_argument('--lat_max', type=float, default=3.0)
    ap.add_argument('--pos_jitter', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--half_width', type=float, default=1.0)
    ap.add_argument('--out', default='spawn_preview.png')
    args = ap.parse_args()

    rl, _ = AMG.load_raceline(RACELINE, v_max=70.0)
    rx = np.array([w['x'] for w in rl]); ry = np.array([w['y'] for w in rl])
    bd = pickle.load(open(FROZEN_CONFIG['boundary_pkl'], 'rb'))
    Lw = np.array(bd['left']); Rw = np.array(bd['right'])
    cen = np.array(bd['center']); wl = np.array(bd['width_left']); wr = np.array(bd['width_right'])
    base_idx = int(np.argmin(np.hypot(rx - SPAWN_XY[0], ry - SPAWN_XY[1])))

    # 실제 수집과 동일한 스폰
    scs = generate_spawns(rl, FROZEN_CONFIG, args.scenarios, base_idx,
                          half_width=args.half_width, lat_max=args.lat_max,
                          pos_jitter=args.pos_jitter, seed=args.seed)
    XY = np.array([spawn_xy(s, rl) for s in scs])

    # 독립 검증: 각 스폰 차체가 트랙폭 안인지
    n_out = 0
    for (sx, sy) in XY:
        j = int(np.argmin((cen[:, 0] - sx) ** 2 + (cen[:, 1] - sy) ** 2))
        clr = min(float(wl[j]), float(wr[j])) - np.hypot(cen[j, 0] - sx, cen[j, 1] - sy) - args.half_width
        if clr < 0:
            n_out += 1
    lats = np.array([s['lateral_offset'] for s in scs])
    print(f"스폰 {len(scs)}개 | lateral {lats.min():+.2f}~{lats.max():+.2f}m | "
          f"좌(+){int((lats>0.05).sum())} 우(-){int((lats<-0.05).sum())} | 트랙밖 {n_out}/{len(scs)}")

    pad = 8
    xlo, xhi = XY[:, 0].min() - pad, XY[:, 0].max() + pad
    ylo, yhi = XY[:, 1].min() - pad, XY[:, 1].max() + pad
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8))
    for ax, fit in [(a1, False), (a2, True)]:
        ax.plot(Lw[:, 0], Lw[:, 1], '-', color='0.25', lw=1.4, label='real wall')
        ax.plot(Rw[:, 0], Rw[:, 1], '-', color='0.25', lw=1.4)
        ax.plot(rx, ry, '--', color='c', lw=1, alpha=0.8, label='raceline')
        for s, (sx, sy) in zip(scs, XY):
            th = rl[s['start_idx']]['yaw']; lat = s['lateral_offset']
            c = 'tab:blue' if lat > 0.05 else ('tab:orange' if lat < -0.05 else 'k')
            ax.plot(sx, sy, 'o', color=c, ms=4, zorder=5)
            ax.arrow(sx, sy, 1.8 * np.cos(th), 1.8 * np.sin(th),
                     head_width=0.45, fc=c, ec=c, alpha=0.5)
        ax.set_aspect('equal'); ax.grid(alpha=0.3)
        ax.invert_xaxis()   # 좌우반전 (예전 코너맵/BEV와 동일 방향)
        if fit:
            ax.set_xlim(xhi, xlo); ax.set_ylim(ylo, yhi)   # xhi→xlo = 반전 유지
            ax.set_title(f'spawn zoom (blue=+lat, orange=-lat) | out {n_out}/{len(scs)}')
        else:
            ax.set_title('full track'); ax.legend(fontsize=8)
    fig.suptitle(f'SPAWN preview n={len(scs)} lat_max={args.lat_max} pos_jitter={args.pos_jitter} '
                 f'seed={args.seed} | lateral {lats.min():+.1f}~{lats.max():+.1f}m')
    fig.tight_layout(); fig.savefig(args.out, dpi=115, bbox_inches='tight')
    print(f'✅ 저장: {args.out}')


if __name__ == '__main__':
    main()
