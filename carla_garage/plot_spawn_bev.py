#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_spawn_bev.py — 수집 시나리오 스폰 위치/자세 BEV 시각화
================================================================================
각 route의 첫 프레임(스폰 자세)을 트랙 BEV 위에 화살표로 표시.
왼쪽=전체 트랙, 오른쪽=스폰 구역 확대 (교란별 색상).

사용:  python plot_spawn_bev.py --data test_ds
================================================================================
"""
import json, gzip, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def category(desc):
    d = desc.lower()
    if d.startswith('normal'):   return 'Normal', 'k'
    if d.startswith('left'):     return 'Left (toward R-wall)', 'tab:red'
    if d.startswith('right'):    return 'Right (toward L-wall)', 'tab:blue'
    if d.startswith('yaw'):      return 'Yaw', 'tab:green'
    if d.startswith('forward'):  return 'Forward', 'tab:orange'
    if d.startswith('backward'): return 'Backward', 'tab:purple'
    return 'etc', 'gray'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='test_ds')
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest_ggv17.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    ap.add_argument('--out', default='spawn_bev.png')
    ap.add_argument('--zoom', type=float, default=25.0, help='확대뷰 반경(m)')
    args = ap.parse_args()

    from mpc_race_controller_track_AMG import load_raceline
    from boundary_dist import compute_dlr
    rl, _ = load_raceline(args.raceline, v_max=70.0)
    rx = np.array([w['x'] for w in rl]); ry = np.array([w['y'] for w in rl])
    ryaw = np.array([w['yaw'] for w in rl])
    dL, dR = compute_dlr(rl, args.boundary)
    # 벽 = raceline ± d·좌법선(-sinψ,cosψ)
    Lwx = rx - dL * np.sin(ryaw); Lwy = ry + dL * np.cos(ryaw)
    Rwx = rx + dR * np.sin(ryaw); Rwy = ry - dR * np.cos(ryaw)

    # 스폰 자세 수집 (각 route 첫 프레임)
    spawns = []
    for rt in sorted(Path(args.data).glob('route_*')):
        f0 = rt / 'measurements' / '0000.json.gz'
        if not f0.exists():
            continue
        M = json.load(gzip.open(f0))
        spawns.append((M['pos_global'][0], M['pos_global'][1],
                       M.get('theta', 0.0), M.get('scenario', '?')))
    if not spawns:
        print('스폰 데이터 없음'); return
    sx = np.array([s[0] for s in spawns]); sy = np.array([s[1] for s in spawns])
    cx, cy = sx.mean(), sy.mean()

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(16, 8))

    for ax, zoom in [(axA, None), (axB, args.zoom)]:
        ax.plot(Lwx, Lwy, '-', color='0.4', lw=1.2, label='L wall')
        ax.plot(Rwx, Rwy, '-', color='0.4', lw=1.2, label='R wall')
        ax.plot(rx, ry, '--', color='tab:cyan', lw=1.0, alpha=0.8, label='raceline')
        seen = set()
        for x, y, th, desc in spawns:
            lab, col = category(desc)
            L = 3.0
            ax.arrow(x, y, L * np.cos(th), L * np.sin(th),
                     head_width=1.3, head_length=1.3, fc=col, ec=col,
                     length_includes_head=True,
                     label=(lab if lab not in seen else None), zorder=5)
            seen.add(lab)
            if zoom:   # 확대뷰엔 시나리오명
                ax.annotate(desc, (x, y), fontsize=6, alpha=0.7,
                            xytext=(3, 3), textcoords='offset points')
        ax.set_aspect('equal'); ax.grid(alpha=0.3)
        if zoom:
            ax.set_xlim(cx - zoom, cx + zoom); ax.set_ylim(cy - zoom, cy + zoom)
            ax.set_title(f'Spawn zone zoom (+/-{zoom:.0f}m) - {len(spawns)} scenarios')
        else:
            ax.set_title('Full track + spawn poses')
            ax.legend(loc='best', fontsize=8)

    fig.suptitle(f'Spawn BEV - {args.data}', fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120, bbox_inches='tight')
    print(f'✅ 저장: {args.out}  ({len(spawns)}개 스폰)')


if __name__ == '__main__':
    main()
