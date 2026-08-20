#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_friction_circle.py
mpc_timing_log.json 을 읽어 마찰원(g-g diagram) + fc_usage 시계열을 그린다.

  g-g diagram: x=a_lat/a_lat_max, y=a_long/a_max.  단위원 안 = 그립 여유, 밖 = 마찰한계 초과(스핀 위험)
  fc_usage:    sqrt((a_long/a_max)²+(a_lat/a_lat_max)²).  1.0 초과 = 위반

사용:
  # 단일 로그
  python plot_friction_circle.py --log mpc_timing_log.json --out fyf_plots/friction.png

  # 두 로그 비교 (예: 패널티 0 vs 1000)
  python plot_friction_circle.py --log fp0.json --log2 fp1000.json \
         --label1 "penalty=0" --label2 "penalty=1000" --out fyf_plots/friction_cmp.png
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path, a_max, a_lat_max):
    d = json.load(open(path))
    ax = np.array([r['ax_ms2'] for r in d])
    ay = np.array([r['ay_ms2'] for r in d])
    t  = np.array([r.get('sim_time_s', i) for i, r in enumerate(d)])
    spd = np.array([r.get('speed_kmh', 0.0) for r in d])
    nx = ax / a_max          # 종방향 정규화
    ny = ay / a_lat_max      # 횡방향 정규화
    fc = np.sqrt(nx**2 + ny**2)
    return dict(ax=ax, ay=ay, t=t, spd=spd, nx=nx, ny=ny, fc=fc)


def draw_circle(ax):
    th = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), 'k-', lw=2, label='friction limit (=1)')
    ax.axhline(0, color='gray', lw=0.5); ax.axvline(0, color='gray', lw=0.5)
    ax.set_xlabel('lateral  a_lat / a_lat_max')
    ax.set_ylabel('longitudinal  a_long / a_max')
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='mpc_timing_log.json')
    ap.add_argument('--log2', default=None, help='비교용 두 번째 로그')
    ap.add_argument('--label1', default='log1')
    ap.add_argument('--label2', default='log2')
    ap.add_argument('--a_max', type=float, default=20.0,
                    help='종방향 그립 한계 (a_long_max, 엔진 한계 아님). MPC와 일치시킬 것')
    ap.add_argument('--a_lat_max', type=float, default=20.0)
    ap.add_argument('--out', default='friction_circle.png')
    args = ap.parse_args()

    d1 = load(args.log, args.a_max, args.a_lat_max)

    if args.log2 is None:
        # ── 단일 로그: g-g diagram + fc 시계열 ──
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        draw_circle(ax[0])
        inside = d1['fc'] <= 1.0
        sc = ax[0].scatter(d1['ny'][inside], d1['nx'][inside], c=d1['spd'][inside],
                           s=10, cmap='viridis', alpha=0.6)
        ax[0].scatter(d1['ny'][~inside], d1['nx'][~inside], c='red', s=18,
                      alpha=0.8, label=f'violation ({int((~inside).sum())}pts)')
        plt.colorbar(sc, ax=ax[0], label='speed km/h')
        ax[0].legend(loc='upper right')
        ax[0].set_title('Friction circle (g-g diagram)')

        ax[1].plot(d1['t'], d1['fc'], lw=0.8, color='steelblue')
        ax[1].axhline(1.0, color='red', ls='--', label='limit = 1.0')
        ax[1].fill_between(d1['t'], 1.0, d1['fc'], where=d1['fc'] > 1.0,
                           color='red', alpha=0.3)
        ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('fc_usage')
        ax[1].set_title('Tire usage over time'); ax[1].legend(); ax[1].grid(alpha=0.3)
    else:
        # ── 두 로그 비교: g-g diagram 나란히 ──
        d2 = load(args.log2, args.a_max, args.a_lat_max)
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        for a, d, lab in [(ax[0], d1, args.label1), (ax[1], d2, args.label2)]:
            draw_circle(a)
            inside = d['fc'] <= 1.0
            a.scatter(d['ny'][inside], d['nx'][inside], c='steelblue', s=8, alpha=0.5)
            a.scatter(d['ny'][~inside], d['nx'][~inside], c='red', s=16, alpha=0.8)
            viol = int((~inside).sum())
            a.set_title(f'{lab}\nviolations: {viol}/{len(d["fc"])} ({100*viol/len(d["fc"]):.1f}%),  max fc={d["fc"].max():.2f}')

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"✅ 저장 → {args.out}")

    # 요약
    print(f"[{args.log}] fc max={d1['fc'].max():.2f}, 위반 {int((d1['fc']>1).sum())}/{len(d1['fc'])}스텝 "
          f"({100*(d1['fc']>1).mean():.1f}%)")
    if args.log2:
        print(f"[{args.log2}] fc max={d2['fc'].max():.2f}, 위반 {int((d2['fc']>1).sum())}/{len(d2['fc'])}스텝 "
              f"({100*(d2['fc']>1).mean():.1f}%)")


if __name__ == '__main__':
    main()
